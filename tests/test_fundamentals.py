"""Tests for the SEC EDGAR fundamentals slice and the two styles it feeds.

Nothing here touches the network: ``fetch_json`` is monkeypatched to serve the
two fixture documents under ``tests/fixtures/`` (a cut-down company-facts
document and a submissions document), which is also what makes the fixtures
worth reading — they are the shape of the real responses, with the traps left
in: a concept reported in a unit we do not want, a filing that restates an
earlier period, a 4-for-1 split, and a book-equity fact that only the wider
noncontrolling-interest concept carries.

Three layers are covered, in the order the data flows through them:

``TestExtraction``       one company's JSON -> point-in-time series by *filed*
                         date, the right units, the equity fallback, the SIC.
``TestSplitAdjustment``  share counts moved onto the price panel's split basis.
``TestDownload``         the assembly of the long frame, and the health tables.
``TestFundamentalStyles``  ``size`` / ``value`` as exposure columns: computed at
                         each date from the latest filing on or before it,
                         standardized, and 0 for a name with no filing.
``TestPriceLevelsInThePanelKey``  a price-only change (returns and filings as
                         they were) re-keys the panels of the styles that read
                         prices, and only those (audit A17-R4).
``TestNameNormalisation`` / ``TestFilingSpan`` / ``TestIdentityResolution`` /
``TestIdentityInTheDownloadedFrame`` / ``TestPointInTimeJoin``
                         point-in-time identity: a recycled symbol must resolve
                         to the company that held it *then*, or to nothing.
``TestIdentityChains`` / ``TestFindReorganisations``
                         one ticker, several filers over time: each filer's rows
                         inside its link, one share basis across a one-for-one
                         exchange, and a detector that accepts only a single
                         confirmed predecessor.
``TestShareClasses``     a multi-class filer's count summed from its cover pages
                         (Berkshire's A at 1,500 B), the weighted-average
                         fallback, and the ``shares_source`` label.
"""
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from pipeline.data import fundamentals as fmod
from pipeline.data.fundamentals import (
    download_fundamentals,
    extract_book_equity,
    extract_shares,
    extract_sic,
    fundamentals_coverage,
    fundamentals_health,
    split_adjust_shares,
)
from pipeline.estimation import characteristics as cmod
from pipeline.estimation.characteristic_panel import compute_panel, fundamentals_digest
from pipeline.estimation.characteristics import (
    FUNDAMENTAL_STYLES,
    MAX_FILING_AGE_DAYS,
    weekly_fundamental_values,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def facts():
    return json.loads((FIXTURES / "edgar_companyfacts.json").read_text())


@pytest.fixture
def submissions():
    return json.loads((FIXTURES / "edgar_submissions.json").read_text())


# ---------------------------------------------------------------------------
# One company's JSON -> series
# ---------------------------------------------------------------------------

class TestExtraction:
    def test_shares_are_keyed_by_filing_date_not_period_end(self, facts):
        """The whole point of the slice: a number is known when it is *filed*."""
        shares = extract_shares(facts)
        assert list(shares.index) == [pd.Timestamp("2020-02-14"),
                                      pd.Timestamp("2020-05-08"),
                                      pd.Timestamp("2020-08-07")]
        # ...and not under the period ends 2019-12-31 / 2020-03-31 / 2020-06-30.
        assert pd.Timestamp("2019-12-31") not in shares.index

    def test_shares_take_the_units_shares_block_only(self, facts):
        """The fixture also reports the concept in 'pure'; it must be ignored."""
        shares = extract_shares(facts)
        assert set(shares.values) == {1_000_000.0, 4_000_000.0}
        assert 123_456_789.0 not in set(shares.values)

    def test_equity_takes_usd_and_the_latest_period_of_each_filing(self, facts):
        """The 10-K restates 2018 as well as 2019; the filing is about 2019."""
        equity = extract_book_equity(facts)
        assert equity[pd.Timestamp("2020-02-14")] == 50_000_000.0
        assert 40_000_000.0 not in set(equity.values)   # the restated 2018 figure
        assert 999_999_999.0 not in set(equity.values)  # the EUR-denominated one

    def test_equity_falls_back_to_the_wider_concept_only_where_needed(self, facts):
        """2020-08-07 has no parent-only equity, so the wider tag fills it."""
        equity = extract_book_equity(facts)
        assert equity[pd.Timestamp("2020-08-07")] == 60_000_000.0
        # ...but where both exist, the narrow one wins: the wider tag reports
        # 51m for the 10-K and the parent-only figure is 50m.
        assert equity[pd.Timestamp("2020-02-14")] == 50_000_000.0

    def test_placeholder_share_counts_are_dropped(self):
        """EDGAR cover pages carry stand-ins; Fox Corporation's only fact is 1."""
        facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {
            "shares": [
                {"end": "2019-03-18", "val": 1, "filed": "2019-03-18"},
                {"end": "2019-06-30", "val": 550_000_000, "filed": "2019-08-07"},
                {"end": "2019-09-30", "val": 12345, "filed": "2019-11-06"},
            ]}}}}}
        shares = extract_shares(facts)
        assert list(shares.index) == [pd.Timestamp("2019-08-07")]
        assert shares.iloc[0] == 550_000_000.0

    def test_a_missing_concept_is_an_empty_series_not_an_error(self):
        assert extract_shares({"facts": {}}).empty
        assert extract_book_equity({"facts": {"us-gaap": {}}}).empty

    def test_sic_is_an_int(self, submissions):
        assert extract_sic(submissions) == 3674
        assert extract_sic({}) is None
        assert extract_sic({"sic": ""}) is None


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

class TestSplitAdjustment:
    def test_a_four_for_one_lifts_every_earlier_count(self):
        """The price panel is split-adjusted; the share counts must match it."""
        shares = pd.Series([1_000_000.0, 1_000_000.0, 4_000_000.0],
                           index=pd.to_datetime(["2020-02-14", "2020-05-08",
                                                 "2020-08-07"]))
        out = split_adjust_shares(shares)
        np.testing.assert_allclose(out.to_numpy(),
                                   [4_000_000.0, 4_000_000.0, 4_000_000.0])

    def test_a_reverse_split_works_the_same_way(self):
        shares = pd.Series([1_000_000.0, 100_000.0],
                           index=pd.to_datetime(["2020-02-14", "2020-05-08"]))
        # 1-for-10: the earlier count is divided by ten to reach today's basis.
        out = split_adjust_shares(shares)
        np.testing.assert_allclose(out.to_numpy(), [100_000.0, 100_000.0])

    def test_ordinary_issuance_is_not_mistaken_for_a_split(self):
        """A 6% buyback and a 12% raise are nowhere near a round split ratio."""
        shares = pd.Series([1_000_000.0, 940_000.0, 1_050_000.0],
                           index=pd.to_datetime(["2020-02-14", "2020-05-08",
                                                 "2020-08-07"]))
        pd.testing.assert_series_equal(split_adjust_shares(shares), shares)

    def test_a_one_filing_cover_page_error_is_repaired(self):
        """HP, NetApp and Zoetis all have one: a 10x typo between good filings.

        The step down and the step back up are both recognised, their factors
        cancel outside the bad filing, and the bad filing itself is multiplied
        back onto the right scale.
        """
        shares = pd.Series([1_670_254_371.0, 165_228_387.0, 1_641_373_766.0],
                           index=pd.to_datetime(["2017-08-31", "2017-12-15",
                                                 "2018-03-01"]))
        out = split_adjust_shares(shares)
        assert out.iloc[0] == pytest.approx(1_670_254_371.0)     # untouched
        assert out.iloc[1] == pytest.approx(1_652_283_870.0)     # 10x repaired
        assert out.iloc[2] == pytest.approx(1_641_373_766.0)     # untouched

    def test_a_single_filing_is_returned_unchanged(self):
        shares = pd.Series([5.0], index=pd.to_datetime(["2020-02-14"]))
        pd.testing.assert_series_equal(split_adjust_shares(shares), shares)


# ---------------------------------------------------------------------------
# SIC -> sector
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The long frame and its health tables
# ---------------------------------------------------------------------------

def _patch_edgar(monkeypatch, facts, submissions, known=("FIX",)):
    """Serve the fixtures instead of the network, for the tickers in ``known``."""
    monkeypatch.setattr(fmod, "ticker_to_cik",
                        lambda cache_dir, timeout=30: {t: 9999999 for t in known})

    def fake_fetch(url, cache_path, max_age_days, timeout=30, missing_ok=False):
        return facts if "companyfacts" in url else submissions

    monkeypatch.setattr(fmod, "fetch_json", fake_fetch)


class TestDownload:
    def test_long_frame_shape_and_columns(self, tmp_path, monkeypatch,
                                          facts, submissions):
        _patch_edgar(monkeypatch, facts, submissions)
        out = download_fundamentals(["FIX"], tmp_path, verbose=False)

        assert list(out.columns) == fmod.COLUMNS
        assert list(out["ticker"].unique()) == ["FIX"]
        assert list(out["filed"]) == [pd.Timestamp("2020-02-14"),
                                      pd.Timestamp("2020-05-08"),
                                      pd.Timestamp("2020-08-07")]
        # shares arrive already on the latest filing's split basis
        np.testing.assert_allclose(out["shares"].to_numpy(), [4e6, 4e6, 4e6])
        assert (out["sic"] == 3674).all()

    def test_a_ticker_edgar_does_not_know_contributes_no_rows(
            self, tmp_path, monkeypatch, facts, submissions):
        _patch_edgar(monkeypatch, facts, submissions, known=("FIX",))
        out = download_fundamentals(["FIX", "GONE"], tmp_path, verbose=False)
        assert set(out["ticker"]) == {"FIX"}

    def test_health_flags_the_missing_names(self, tmp_path, monkeypatch,
                                            facts, submissions):
        _patch_edgar(monkeypatch, facts, submissions)
        out = download_fundamentals(["FIX", "GONE"], tmp_path, verbose=False)
        health = fundamentals_health(out, ["FIX", "GONE"])

        assert health.loc["FIX", "n_filings"] == 3
        assert bool(health.loc["FIX", "has_shares"])
        assert bool(health.loc["FIX", "has_equity"])
        assert bool(health.loc["FIX", "has_sic"])
        assert not bool(health.loc["FIX", "missing"])
        assert bool(health.loc["GONE", "missing"])
        assert health.loc["GONE", "n_filings"] == 0

    def test_coverage_is_by_date_and_point_in_time(self, tmp_path, monkeypatch,
                                                   facts, submissions):
        _patch_edgar(monkeypatch, facts, submissions)
        out = download_fundamentals(["FIX"], tmp_path, verbose=False)
        dates = pd.to_datetime(["2020-01-31", "2020-02-28"])

        coverage = fundamentals_coverage(out, dates, members=["FIX", "GONE"])
        # Nothing had been filed on 2020-01-31; the 10-K landed on 2020-02-14.
        assert coverage.loc[dates[0], "shares_coverage"] == 0.0
        assert coverage.loc[dates[1], "shares_coverage"] == 0.5
        assert coverage.loc[dates[1], "n_names"] == 2

    def test_the_two_ticker_files_are_merged(self, tmp_path, monkeypatch):
        """Neither SEC ticker file is complete; reading one alone loses names."""
        monkeypatch.setattr(
            fmod, "fetch_text",
            lambda url, cache_path, max_age_days, timeout=30: "aapl\t320193\navb\t915912\n")
        monkeypatch.setattr(
            fmod, "fetch_json",
            lambda url, cache_path, max_age_days, timeout=30, missing_ok=False: {
                "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                "1": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
            })

        out = fmod.ticker_to_cik(tmp_path)

        # AVB comes only from ticker.txt, NVDA only from the JSON, and the
        # txt file's lower-case symbols are upper-cased on the way in.
        assert out == {"AAPL": 320193, "AVB": 915912, "NVDA": 1045810}

    def test_a_user_agent_is_required(self, monkeypatch):
        monkeypatch.delenv(fmod.USER_AGENT_ENV, raising=False)
        with pytest.raises(RuntimeError, match=fmod.USER_AGENT_ENV):
            fmod._headers()


# ---------------------------------------------------------------------------
# size and value as exposure columns
# ---------------------------------------------------------------------------

N_TICKERS = 12
TICKERS = [f"T{i:02d}" for i in range(N_TICKERS)]
WEEKS = 80


def _returns_panel(seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-01-04", periods=WEEKS, freq="W-FRI")
    return pd.DataFrame(rng.normal(0.0, 0.02, (WEEKS, N_TICKERS)),
                        index=index, columns=TICKERS)


def _prices_panel(weekly_index):
    """A flat, distinct price per name — so market cap ranks by share count."""
    daily = pd.date_range(weekly_index[0] - pd.Timedelta(days=7),
                          weekly_index[-1], freq="B")
    return pd.DataFrame({t: 10.0 + i for i, t in enumerate(TICKERS)}, index=daily)


def _fundamentals(tickers, filed=None, shares_base=1e6, equity=5e6):
    """Filings for ``tickers`` with a spread of share counts across names.

    ``filed`` is one date (one filing each, the case the point-in-time tests
    want); ``None`` files every thirteenth week of the return panel, which is
    what a real quarterly filer looks like and what keeps every date inside
    ``MAX_FILING_AGE_DAYS`` of a filing.
    """
    dates = [pd.Timestamp(filed)] if filed is not None \
        else list(_returns_panel().index[::13])
    rows = []
    for date in dates:
        for i, ticker in enumerate(tickers):
            rows.append({"ticker": ticker, "filed": date,
                         "shares": shares_base * (i + 1),
                         "book_equity": equity * (i + 1), "sic": 3674})
    frame = pd.DataFrame(rows)
    frame["sic"] = frame["sic"].astype("Int64")
    return frame


def _constituents(tickers, sector="Information Technology"):
    return pd.DataFrame({"ticker": list(tickers), "name": list(tickers),
                         "sector": [sector] * len(tickers),
                         "industry": [None] * len(tickers)})


class TestFundamentalStyles:
    def test_size_and_value_are_the_stated_formulas(self):
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        values = weekly_fundamental_values(_fundamentals(TICKERS), prices, weekly.index)

        date = weekly.index[-1]
        cap = (10.0 + 3) * 4e6                      # T03: price 13, 4m shares
        assert values["size"].loc[date, "T03"] == pytest.approx(np.log(cap))
        assert values["value"].loc[date, "T03"] == pytest.approx(4 * 5e6 / cap)

    def test_a_filing_is_invisible_before_it_is_filed(self):
        """The point-in-time rule, on the panel rather than on one series."""
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        filed = weekly.index[40]
        values = weekly_fundamental_values(
            _fundamentals(TICKERS, filed=filed), prices, weekly.index)

        size = values["size"]["T00"]
        assert size.loc[:filed].iloc[:-1].isna().all()
        # ...and visible from the filing until it goes stale, which on this
        # panel is the rest of it.
        assert size.loc[filed:].notna().all()

    def test_a_stale_filing_stops_counting(self):
        """A company that has not filed in over a year is missing, not stale."""
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        values = weekly_fundamental_values(
            _fundamentals(TICKERS, filed=weekly.index[0]), prices, weekly.index)

        age = (weekly.index - weekly.index[0]).days
        assert age.max() > MAX_FILING_AGE_DAYS    # the panel outlives the filing
        size = values["size"]["T00"]
        assert size[age <= MAX_FILING_AGE_DAYS].notna().all()
        assert size[age > MAX_FILING_AGE_DAYS].isna().all()

    def test_the_exposure_column_is_standardized_like_every_other_style(self):
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        date = weekly.index[-1]
        values = weekly_fundamental_values(_fundamentals(TICKERS), prices, weekly.index)

        panel = compute_panel(date, weekly, weekly, weekly["T00"],
                              _constituents(TICKERS),
                              styles=["size", "value"],
                              fundamental_values=values)

        assert list(panel.X.columns[-2:]) == ["size", "value"]
        for style in ["size", "value"]:
            column = panel.X[style].to_numpy()
            assert column.mean() == pytest.approx(0.0, abs=1e-10)
            assert column.std() == pytest.approx(1.0, abs=1e-10)
        # ...and bigger names really do load higher on size
        assert panel.X.loc["T11", "size"] > panel.X.loc["T00", "size"]

    def test_a_name_without_fundamentals_gets_the_mean_exposure(self):
        """Missing -> the cross-sectional median -> exactly 0 after standardizing."""
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        date = weekly.index[-1]
        values = weekly_fundamental_values(_fundamentals(TICKERS[:-1]), prices,
                                           weekly.index)

        panel = compute_panel(date, weekly, weekly, weekly["T00"],
                              _constituents(TICKERS),
                              styles=["size", "value"],
                              fundamental_values=values)

        assert panel.X.loc["T11", "size"] == pytest.approx(0.0, abs=1e-12)
        assert panel.X.loc["T11", "value"] == pytest.approx(0.0, abs=1e-12)
        assert panel.X.loc["T00", "size"] != pytest.approx(0.0, abs=1e-6)

    def test_asking_for_the_style_without_the_panel_raises_about_the_spec(self):
        weekly = _returns_panel()
        with pytest.raises(ValueError, match="fundamentals"):
            weekly_fundamental_values(pd.DataFrame(), _prices_panel(weekly.index),
                                      weekly.index)

    def test_the_digest_moves_only_when_the_frame_does(self):
        frame = _fundamentals(TICKERS)
        assert fundamentals_digest(frame) == fundamentals_digest(frame.copy())
        assert fundamentals_digest(pd.DataFrame()) == ""

        changed = frame.copy()
        changed.loc[0, "shares"] = 123.0
        assert fundamentals_digest(changed) != fundamentals_digest(frame)


def _model_data(fundamentals):
    weekly = _returns_panel()
    return {"weekly_ret": weekly, "daily_ret": weekly,
            "prices": _prices_panel(weekly.index),
            "benchmark_weekly_ret": weekly[["T00"]].rename(columns={"T00": "SPY"}),
            "constituents": _constituents(TICKERS), "fundamentals": fundamentals,
            "universe": TICKERS}


def _prepared(data, cache, styles, timing):
    from pipeline.estimation.factor_models import CharacteristicFactorModel
    model = CharacteristicFactorModel(n_factors=0, styles=styles, industries=False,
                                      exposure_timing=timing)
    model.prepare(data, cache=cache)
    return model


class TestPriceLevelsInThePanelKey:
    """Audit A17-R4: the fundamental styles read price *levels*, not returns.

    Doubling one name's prices leaves its returns and its filings exactly as
    they were, so neither the return digest nor the filings digest moves --
    yet its market cap doubles, and with it ``size`` and every price ratio.
    The key has to carry the values themselves, or a warm cache serves the
    exposures of the old prices.
    """

    @pytest.mark.parametrize("styles", [["size", "value"],
                                        ["earnings_yield", "payout"]])
    @pytest.mark.parametrize("timing", ["contemporaneous", "lagged"])
    def test_a_price_only_change_is_seen_through_a_warm_cache(
            self, tmp_path, styles, timing):
        from pipeline import run_manifest as rm
        data = _model_data(_annual_fundamentals(TICKERS))
        date = data["weekly_ret"].index[-1]
        shared = rm.fit_cache(tmp_path / "warm")
        old = _prepared(data, shared, styles, timing)
        old_X = old._panel(date).X.copy()

        changed = {**data, "prices": data["prices"].copy()}
        changed["prices"]["T00"] *= 2.0
        assert changed["prices"].pct_change().iloc[1:].equals(
            data["prices"].pct_change().iloc[1:])          # returns unchanged
        warm = _prepared(changed, shared, styles, timing)
        cold = _prepared(changed, rm.fit_cache(tmp_path / "cold"), styles, timing)

        assert warm.panel_key(date, timing=timing) != old.panel_key(date, timing=timing)
        warm_X, cold_X = warm._panel(date).X, cold._panel(date).X
        np.testing.assert_allclose(warm_X, cold_X, rtol=1e-12, atol=1e-12)
        assert not np.allclose(warm_X, old_X)

    @pytest.mark.parametrize("timing", ["contemporaneous", "lagged"])
    def test_a_model_without_fundamental_styles_keeps_its_keys(self, timing):
        """No needless eviction: prices are not an input of the return styles."""
        data = _model_data(_fundamentals(TICKERS))
        changed = {**data, "prices": data["prices"] * 2.0}
        styles = ["beta", "momentum", "reversal", "volatility"]
        date = data["weekly_ret"].index[-1]
        before = _prepared(data, None, styles, timing)
        after = _prepared(changed, None, styles, timing)
        assert before.panel_key(date, timing=timing) == \
            after.panel_key(date, timing=timing)

    def test_a_price_change_after_the_date_does_not_rekey_it(self):
        """Only the values the date reads are hashed, not the whole price file."""
        data = _model_data(_fundamentals(TICKERS))
        date = data["weekly_ret"].index[-2]
        changed = {**data, "prices": data["prices"].copy()}
        changed["prices"].loc[changed["prices"].index > date, "T00"] *= 2.0
        before = _prepared(data, None, ["size", "value"], "lagged")
        after = _prepared(changed, None, ["size", "value"], "lagged")
        assert before.panel_key(date, timing="lagged") == \
            after.panel_key(date, timing="lagged")
        last = data["weekly_ret"].index[-1]
        assert before.panel_key(last) != after.panel_key(last)

    def test_the_lagged_key_covers_the_previous_dates_values(self):
        """A lagged panel carries t-1's exposures, so t-1's prices re-key it."""
        data = _model_data(_fundamentals(TICKERS))
        index = data["weekly_ret"].index
        date, previous = index[-1], index[-2]
        changed = {**data, "prices": data["prices"].copy()}
        week = (changed["prices"].index > index[-3]) & \
            (changed["prices"].index <= previous)
        changed["prices"].loc[week, "T00"] *= 2.0
        before = _prepared(data, None, ["size", "value"], "lagged")
        after = _prepared(changed, None, ["size", "value"], "lagged")
        assert before.panel_key(date) == after.panel_key(date)       # t's own values
        assert before.panel_key(date, timing="lagged") != \
            after.panel_key(date, timing="lagged")



# ---------------------------------------------------------------------------
# Point-in-time identity: who held this ticker *then*?
# ---------------------------------------------------------------------------
#
# The bug these cover: ``ticker_to_cik`` answers "who holds this symbol today",
# and for a recycled symbol that is a different company from the index member.
# The fixtures are two filers who both held "RCY": an index member that filed
# from 1994 to 2011, and an unrelated company that first filed in 2019.

OLD_HOLDER = {
    "cik": "111111",
    "name": "NEWCO HOLDINGS INC",
    "sic": "6022",
    "formerNames": [{"name": "Old Bank Corp /GA/",
                     "from": "1994-03-01T00:00:00.000Z",
                     "to": "2009-06-30T00:00:00.000Z"}],
    "filings": {"recent": {"filingDate": ["2011-02-01", "2010-05-03"]},
                "files": [{"filingFrom": "1994-03-01", "filingTo": "2010-04-01"}]},
}

NEW_HOLDER = {
    "cik": "222222",
    "name": "Recycle Therapeutics, Inc.",
    "sic": "2834",
    "formerNames": [],
    "filings": {"recent": {"filingDate": ["2019-07-01", "2024-01-05"]}, "files": []},
}

WINDOW = (pd.Timestamp("2006-10-31"), pd.Timestamp("2010-11-30"))


def _loader(by_cik):
    return lambda cik: by_cik.get(int(cik))


class TestNameNormalisation:
    def test_punctuation_case_and_suffixes_all_fall_away(self):
        assert fmod.normalize_company_name("SunTrust Banks, Inc.") == "SUNTRUST BANKS"
        assert fmod.normalize_company_name("SUNTRUST BANKS INC /GA/") == "SUNTRUST BANKS"
        assert fmod.normalize_company_name("Ashland Global Holdings Inc") == "ASHLAND GLOBAL"

    def test_two_different_companies_do_not_collide(self):
        """The near-miss the fallback must never make: Beam Inc vs Beam Therapeutics."""
        assert (fmod.normalize_company_name("Beam Inc")
                != fmod.normalize_company_name("Beam Therapeutics Inc."))

    def test_missing_names_are_the_empty_string_not_an_error(self):
        assert fmod.normalize_company_name(None) == ""
        assert fmod.normalize_company_name(float("nan")) == ""


class TestFilingSpan:
    def test_the_span_reads_the_older_pages_not_just_the_recent_block(self):
        """The inline block starts in 2010; the filer has been filing since 1994."""
        first, last = fmod.filing_span(OLD_HOLDER)
        assert first == pd.Timestamp("1994-03-01")
        assert last == pd.Timestamp("2011-02-01")

    def test_a_document_with_no_filings_is_not_evidence(self):
        assert all(pd.isna(x) for x in fmod.filing_span({"filings": {}}))
        assert all(pd.isna(x) for x in fmod.filing_span(None))

    def test_name_at_returns_the_name_in_force_on_the_date(self):
        assert fmod.name_at(OLD_HOLDER, "2008-01-01") == "OLD BANK"
        assert fmod.name_at(OLD_HOLDER, "2011-01-01") == "NEWCO"


class TestIdentityResolution:
    def test_a_recycled_ticker_is_unresolved_rather_than_wrong(self):
        """The whole fix: today's holder first filed in 2019, so it is not it."""
        identity = fmod.resolve_identity(
            "RCY", WINDOW, {"RCY": 222222}, _loader({222222: NEW_HOLDER}))
        assert identity is None

    def test_a_ticker_whose_holder_covers_the_window_is_kept(self):
        identity = fmod.resolve_identity(
            "RCY", WINDOW, {"RCY": 111111}, _loader({111111: OLD_HOLDER}))
        assert identity["cik"] == 111111
        assert identity["how"] == "current holder"
        # ...and with no validity bounds: this identity owns the symbol outright
        assert pd.isna(identity["valid_from"]) and pd.isna(identity["valid_to"])

    def test_a_matching_name_resolves_it_even_without_the_filing_dates(self):
        """A current constituent's name corroborates; note the *former* name matches."""
        bare = dict(OLD_HOLDER, filings={})
        identity = fmod.resolve_identity(
            "RCY", WINDOW, {"RCY": 111111}, _loader({111111: bare}),
            constituent_name="Old Bank Corporation")
        assert identity["how"] == "name"

    def test_a_name_that_matches_outside_the_window_does_not_count(self):
        """"NEWCO" is the name from 2009; the window closed before... it did not."""
        identity = fmod.resolve_identity(
            "RCY", (pd.Timestamp("1995-01-01"), pd.Timestamp("1996-01-01")),
            {"RCY": 222222}, _loader({222222: NEW_HOLDER}),
            constituent_name="Recycle Therapeutics")
        assert identity is None

    def test_a_successor_reincorporation_is_kept_for_the_whole_sample(self):
        """Ashland Global really is Ashland, even though its CIK starts in 2016."""
        successor = {
            "cik": "333333", "name": "ASHLAND INC.", "sic": "5160",
            "formerNames": [{"name": "ASHLAND GLOBAL HOLDINGS INC",
                             "from": "2016-05-31T00:00:00.000Z",
                             "to": "2022-07-28T00:00:00.000Z"}],
            "filings": {"recent": {"filingDate": ["2016-05-31", "2026-01-01"]},
                        "files": []},
        }
        overrides = {("ASH", "2006-10-31", "2008-10-31"):
                     (333333, "Ashland", "successor", True)}
        with mock.patch.object(fmod, "TICKER_CIK_OVERRIDES", overrides):
            identity = fmod.resolve_identity(
                "ASH", (pd.Timestamp("2006-10-31"), pd.Timestamp("2008-10-31")),
                {"ASH": 333333}, _loader({333333: successor}))
        assert identity["how"] == "successor"
        assert pd.isna(identity["valid_from"])          # continuous business

    def test_a_verified_override_wins_and_is_stamped_with_its_window(self):
        overrides = {("RCY", "2006-10-31", "2010-11-30"):
                     (111111, "Old Bank Corp", "former", True)}
        with mock.patch.object(fmod, "TICKER_CIK_OVERRIDES", overrides):
            identity = fmod.resolve_identity(
                "RCY", WINDOW, {"RCY": 222222},
                _loader({111111: OLD_HOLDER, 222222: NEW_HOLDER}))
        assert identity["cik"] == 111111                 # not today's holder
        assert identity["valid_from"] == WINDOW[0]
        assert identity["valid_to"] == WINDOW[1]

    def test_an_unverified_override_is_not_applied_and_says_so(self):
        """An unchecked CIK would swap one wrong company for another."""
        overrides = {("RCY", "2006-10-31", "2010-11-30"):
                     (111111, "Old Bank Corp", "former", False)}
        with mock.patch.object(fmod, "TICKER_CIK_OVERRIDES", overrides):
            with pytest.warns(UserWarning, match="not confirmed"):
                identity = fmod.resolve_identity(
                    "RCY", WINDOW, {"RCY": 222222},
                    _loader({111111: OLD_HOLDER, 222222: NEW_HOLDER}))
        assert identity is None

    def test_an_override_whose_cik_does_not_back_the_claim_is_refused(self):
        overrides = {("RCY", "2006-10-31", "2010-11-30"):
                     (222222, "Old Bank Corp", "former", True)}
        with mock.patch.object(fmod, "TICKER_CIK_OVERRIDES", overrides):
            with pytest.warns(UserWarning, match="not confirmed"):
                identity = fmod.resolve_identity(
                    "RCY", WINDOW, {"RCY": 222222}, _loader({222222: NEW_HOLDER}))
        assert identity is None

    def test_membership_windows_are_the_outer_bounds_of_the_snapshots(self):
        hist = pd.DataFrame({
            "date": pd.to_datetime(["2010-01-29", "2010-02-26", "2012-05-31",
                                    "2026-09-24"]),
            "ticker": ["RCY", "RCY", "RCY", "NOW"]})
        window = fmod.membership_windows(hist).set_index("ticker").loc["RCY"]
        assert window["first_in"] == pd.Timestamp("2010-01-29")
        assert window["last_in"] == pd.Timestamp("2012-05-31")

    def test_a_ticker_in_the_latest_snapshot_has_an_open_window(self):
        """Casey's: added 2026-09-24, last filed 2026-09-08, name spelt differently."""
        hist = pd.DataFrame({
            "date": pd.to_datetime(["2012-05-31", "2026-09-24", "2026-09-24"]),
            "ticker": ["OLD", "OLD", "NEW"]})
        windows = fmod.membership_windows(hist).set_index("ticker")
        assert pd.isna(windows.loc["NEW", "last_in"])
        caseys = {"cik": "726958", "name": "CASEYS GENERAL STORES INC",
                  "formerNames": [],
                  "filings": {"recent": {"filingDate": ["1994-01-12", "2026-09-08"]},
                              "files": []}}
        identity = fmod.resolve_identity(
            "NEW", tuple(windows.loc["NEW"]), {"NEW": 726958},
            _loader({726958: caseys}), constituent_name="Casey's")
        assert identity["cik"] == 726958

    def test_every_shipped_override_is_confirmed(self):
        """An unconfirmed entry is never applied, so it should not stay in the table."""
        assert all(verified for *_, verified in fmod.TICKER_CIK_OVERRIDES.values())


class TestIdentityInTheDownloadedFrame:
    def _patch(self, monkeypatch, facts, by_cik, cik_map):
        monkeypatch.setattr(fmod, "ticker_to_cik",
                            lambda cache_dir, timeout=30: dict(cik_map))

        def fake_fetch(url, cache_path, max_age_days, timeout=30, missing_ok=False):
            if "companyfacts" in url:
                return facts
            cik = int(url.rsplit("CIK", 1)[1].split(".")[0])
            return by_cik.get(cik)

        monkeypatch.setattr(fmod, "fetch_json", fake_fetch)

    def test_the_frame_carries_the_cik_and_the_name_it_filed_under(
            self, tmp_path, monkeypatch, facts):
        self._patch(monkeypatch, facts, {111111: OLD_HOLDER}, {"RCY": 111111})
        out = download_fundamentals(["RCY"], tmp_path, verbose=False,
                                    windows={"RCY": WINDOW})
        assert list(out.columns) == fmod.COLUMNS
        assert (out["cik"] == 111111).all()
        # the fixture's filings are 2020, by which time the filer was NEWCO
        assert set(out["name_at_time"]) == {"NEWCO"}
        assert (out["sic"] == 6022).all()

    def test_a_recycled_ticker_contributes_no_rows_and_no_sic(
            self, tmp_path, monkeypatch, facts):
        """Not the wrong company's numbers: none at all."""
        self._patch(monkeypatch, facts, {222222: NEW_HOLDER}, {"RCY": 222222})
        with pytest.warns(UserWarning, match="no fundamentals"):
            out = download_fundamentals(["RCY"], tmp_path, verbose=False,
                                        windows={"RCY": WINDOW})
        assert out.empty
        assert list(out.columns) == fmod.COLUMNS

    def test_without_a_window_the_old_ticker_only_behaviour_is_unchanged(
            self, tmp_path, monkeypatch, facts):
        """No membership window means no evidence, so today's holder stands."""
        self._patch(monkeypatch, facts, {222222: NEW_HOLDER}, {"RCY": 222222})
        out = download_fundamentals(["RCY"], tmp_path, verbose=False)
        assert set(out["ticker"]) == {"RCY"}


class TestPointInTimeJoin:
    """``_asof_panel`` must not carry an identity outside the window it owns."""

    def _frame(self):
        """RCY: the index member to 2010-11-30, someone else after."""
        return pd.DataFrame({
            "ticker": ["RCY", "RCY"],
            "cik": pd.array([111111, 111111], dtype="Int64"),
            "name_at_time": ["OLD BANK", "OLD BANK"],
            "filed": pd.to_datetime(["2010-02-05", "2010-08-06"]),
            "shares": [1e8, 1.1e8],
            "book_equity": [5e8, 5.5e8],
            "sic": pd.array([6022, 6022], dtype="Int64"),
            "valid_from": pd.to_datetime(["2006-10-31"] * 2),
            "valid_to": pd.to_datetime(["2010-11-30"] * 2),
        })

    def test_inside_the_window_the_right_companys_shares_come_back(self):
        weekly = pd.to_datetime(["2010-09-03"])
        panel = cmod._asof_panel(self._frame(), "shares", pd.DatetimeIndex(weekly))
        assert panel.loc[weekly[0], "RCY"] == 1.1e8

    def test_after_the_window_closes_the_column_is_empty_not_carried_forward(self):
        """The forward fill would otherwise hand the next company this balance sheet."""
        weekly = pd.to_datetime(["2010-09-03", "2010-12-31"])
        panel = cmod._asof_panel(self._frame(), "shares", pd.DatetimeIndex(weekly))
        assert panel.loc[weekly[0], "RCY"] == 1.1e8
        assert pd.isna(panel.loc[weekly[1], "RCY"])

    def test_a_ticker_with_no_validity_bounds_is_untouched(self):
        frame = self._frame()
        frame[["valid_from", "valid_to"]] = pd.NaT
        weekly = pd.DatetimeIndex(pd.to_datetime(["2010-12-31"]))
        panel = cmod._asof_panel(frame, "shares", weekly)
        assert panel.loc[weekly[0], "RCY"] == 1.1e8

    def test_a_frame_written_before_the_identity_columns_still_reads(self):
        frame = self._frame().drop(columns=["valid_from", "valid_to"])
        weekly = pd.DatetimeIndex(pd.to_datetime(["2010-12-31"]))
        panel = cmod._asof_panel(frame, "shares", weekly)
        assert panel.loc[weekly[0], "RCY"] == 1.1e8


# ---------------------------------------------------------------------------
# The annual (10-K) columns and the six Stage C styles they feed
# ---------------------------------------------------------------------------

@pytest.fixture
def annual_facts():
    """A calendar-year filer with four 10-Ks and every trap the extraction must skip.

    FY2018 10-K (2019-02-21): assets only.
    FY2019 10-K (2020-02-20): everything; a three-month Q4 operating-income fact
        sharing the year's end date; a EUR net income; no comparative assets
        (so asset growth falls back to the FY2018 10-K's own number).
    FY2020 10-K (2021-02-18): no operating income (falls back to net income, a
        loss); a *restated* comparative 2019 balance sheet; no LongTermDebt
        (falls back to the noncurrent tag); buybacks but no dividends.
    FY2021 10-K (2022-02-17): negative equity; total assets a unit error
        (5,000 dollars); no payouts at all.
    Plus a 10-Q (ignored) and a 10-K/A amending FY2020 net income (ignored).
    """
    return json.loads((FIXTURES / "edgar_annual_companyfacts.json").read_text())


K19, K20, K21 = (pd.Timestamp(d) for d in ("2020-02-20", "2021-02-18", "2022-02-17"))


class TestAnnualExtraction:
    def test_one_row_per_10k_keyed_by_its_filing_date(self, annual_facts):
        """Point-in-time by ``filed``; no 10-Q row, no 10-K/A row, no empty row."""
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert list(out.index) == [K19, K20, K21]
        assert list(out.columns) == fmod.ANNUAL_COLUMNS

    def test_profitability_is_operating_income_over_equity(self, annual_facts):
        """The Q4 three-month fact shares the year's end and must not be picked."""
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "profitability"] == pytest.approx(200e6 / 800e6)

    def test_profitability_falls_back_to_net_income(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K20, "profitability"] == pytest.approx(-40e6 / 700e6)

    def test_profitability_is_missing_on_negative_equity(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert np.isnan(out.loc[K21, "profitability"])

    def test_investment_is_log_asset_growth_and_signed_by_growth(self, annual_facts):
        """FY2019 has no comparative, so last year comes from the FY2018 10-K;
        FY2020 uses its own restated comparative (1.9bn), not the 2.0bn the
        FY2019 10-K reported — the like-for-like number public on that date."""
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "investment"] == pytest.approx(np.log(2.0 / 1.6))
        assert out.loc[K19, "investment"] > 0           # the assets grew
        assert out.loc[K20, "investment"] == pytest.approx(np.log(1.8 / 1.9))
        assert out.loc[K20, "investment"] < 0           # the assets shrank

    def test_accruals_are_earnings_not_backed_by_cash(self, annual_facts):
        """Positive when net income exceeds operating cash flow."""
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "accruals"] == pytest.approx((120e6 - 100e6) / 2.0e9)
        assert out.loc[K19, "accruals"] > 0
        assert out.loc[K20, "accruals"] == pytest.approx((-40e6 - 60e6) / 1.8e9)

    def test_leverage_prefers_long_term_debt_and_falls_back(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "leverage"] == pytest.approx(500e6 / 2.0e9)
        assert out.loc[K20, "leverage"] == pytest.approx(450e6 / 1.8e9)

    def test_implausible_assets_blank_every_ratio_they_divide(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        for column in ("investment", "accruals", "leverage"):
            assert np.isnan(out.loc[K21, column])
        # ...but a number that does not divide by assets survives
        assert out.loc[K21, "net_income"] == pytest.approx(250e6)

    def test_net_income_is_usd_and_ignores_the_amendment(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "net_income"] == pytest.approx(120e6)       # not EUR 7m
        assert out.loc[K20, "net_income"] == pytest.approx(-40e6)       # not the 10-K/A

    def test_payout_treats_one_missing_leg_as_zero_and_both_as_nan(self, annual_facts):
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "payout_amount"] == pytest.approx(30e6 + 50e6)
        assert out.loc[K20, "payout_amount"] == pytest.approx(20e6)     # no dividends
        assert np.isnan(out.loc[K21, "payout_amount"])                  # neither

    def test_dividends_fall_back_to_the_wider_tag(self, annual_facts):
        """``PaymentsOfDividends`` fills only a 10-K without the common-stock line.

        FY2020 has buybacks and no ``PaymentsOfDividendsCommonStock``, so the
        wider tag's 15m joins the 20m of buybacks. FY2019 reports both tags and
        keeps the common-stock 30m. A quarterly fact of the wider tag in the
        FY2021 10-K is not a fiscal year and still leaves that year NaN.
        """
        def fact(start, end, val, filed):
            return {"start": start, "end": end, "val": val, "fy": 2020,
                    "fp": "FY", "form": "10-K", "filed": filed}
        annual_facts["facts"]["us-gaap"]["PaymentsOfDividends"] = {"units": {"USD": [
            fact("2019-01-01", "2019-12-31", 99e6, "2020-02-20"),
            fact("2020-01-01", "2020-12-31", 15e6, "2021-02-18"),
            fact("2021-10-01", "2021-12-31", 4e6, "2022-02-17"),
        ]}}
        out = fmod.extract_annual_fundamentals(annual_facts)
        assert out.loc[K19, "payout_amount"] == pytest.approx(30e6 + 50e6)
        assert out.loc[K20, "payout_amount"] == pytest.approx(15e6 + 20e6)
        assert np.isnan(out.loc[K21, "payout_amount"])

    def test_a_filer_without_10k_facts_gives_an_empty_frame(self, facts):
        """The shares/equity fixture has no 10-K flows; nothing is invented."""
        stripped = {"facts": {"us-gaap": {}}}
        out = fmod.extract_annual_fundamentals(stripped)
        assert out.empty and list(out.columns) == fmod.ANNUAL_COLUMNS

    def test_the_long_frame_carries_the_annual_columns(
            self, tmp_path, monkeypatch, annual_facts, submissions):
        """A 10-K row carries them; a 10-Q-only filing date leaves them NaN."""
        def fake_fetch(url, cache_path, max_age_days, timeout=30, missing_ok=False):
            if "companyfacts" in url:
                return annual_facts
            return submissions
        monkeypatch.setattr(fmod, "fetch_json", fake_fetch)
        monkeypatch.setattr(fmod, "ticker_to_cik", lambda *a, **k: {"ANN": 9999999})
        # No share count at all reads as a multi-class filer; no cover pages here.
        monkeypatch.setattr(fmod, "fetch_cover_shares", lambda *a, **k: None)
        out = download_fundamentals(["ANN"], tmp_path, verbose=False)
        assert list(out.columns) == fmod.COLUMNS
        row = out.set_index("filed").loc[K20]
        assert row["payout_amount"] == pytest.approx(20e6)
        assert row["book_equity"] == pytest.approx(700e6)


def _annual_fundamentals(tickers, filed=None):
    """``_fundamentals`` plus the six annual columns, spread across names.

    Drawn at random per name (fixed seed, the same number in every filing) so
    that no two columns are collinear across the cross-section — a linear
    ramp in the ticker index would make them all one column after the
    Gram-Schmidt step, and the test of that step would be testing nothing.
    """
    frame = _fundamentals(tickers, filed=filed)
    rng = np.random.default_rng(7)
    draws = pd.DataFrame(rng.normal(size=(len(tickers), 6)), index=list(tickers),
                         columns=fmod.ANNUAL_COLUMNS)
    scale = {"profitability": (0.12, 0.05), "investment": (0.06, 0.08),
             "accruals": (-0.03, 0.03), "leverage": (0.25, 0.08),
             "net_income": (5e5, 2e5), "payout_amount": (3e5, 1e5)}
    for column, (mean, sd) in scale.items():
        frame[column] = frame["ticker"].map(mean + sd * draws[column])
    return frame


class TestAnnualStyles:
    def test_the_yields_divide_by_the_same_market_cap_as_size(self):
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        frame = _annual_fundamentals(TICKERS)
        values = weekly_fundamental_values(frame, prices, weekly.index,
                                           styles=cmod.ANNUAL_STYLES + ["size"])
        date = weekly.index[-1]
        cap = (10.0 + 3) * 4e6                      # T03: price 13, 4m shares
        row = frame[frame["ticker"] == "T03"].iloc[-1]
        assert values["size"].loc[date, "T03"] == pytest.approx(np.log(cap))
        assert values["earnings_yield"].loc[date, "T03"] == \
            pytest.approx(row["net_income"] / cap)
        assert values["payout"].loc[date, "T03"] == \
            pytest.approx(row["payout_amount"] / cap)
        for style in ("profitability", "investment", "accruals", "leverage"):
            assert values[style].loc[date, "T03"] == pytest.approx(row[style])

    def test_only_the_named_styles_are_built(self):
        weekly = _returns_panel()
        values = weekly_fundamental_values(
            _annual_fundamentals(TICKERS), _prices_panel(weekly.index),
            weekly.index, styles=["accruals"])
        assert set(values) == {"accruals"}

    def test_an_annual_value_is_invisible_before_its_10k_is_filed(self):
        weekly = _returns_panel()
        filed = weekly.index[40]
        values = weekly_fundamental_values(
            _annual_fundamentals(TICKERS, filed=filed),
            _prices_panel(weekly.index), weekly.index, styles=["profitability"])
        column = values["profitability"]["T00"]
        assert column.loc[:filed].iloc[:-1].isna().all()
        assert column.loc[filed:].notna().all()

    def test_a_parquet_without_the_annual_columns_raises_about_the_repull(self):
        """``size`` and ``value`` still read from it; an annual style says why not."""
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        old = _fundamentals(TICKERS)
        assert set(weekly_fundamental_values(old, prices, weekly.index)) == \
            {"size", "value"}
        with pytest.raises(ValueError, match="Re-pull"):
            weekly_fundamental_values(old, prices, weekly.index, styles=["payout"])

    def test_the_six_are_standardized_and_orthogonalized_like_the_rest(self):
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        date = weekly.index[-1]
        styles = ["beta", "momentum", "reversal", "volatility"] + cmod.ANNUAL_STYLES
        values = weekly_fundamental_values(_annual_fundamentals(TICKERS), prices,
                                           weekly.index, styles=cmod.ANNUAL_STYLES)
        panel = compute_panel(date, weekly, weekly, weekly["T00"],
                              _constituents(TICKERS), styles=styles,
                              fundamental_values=values)
        assert list(panel.X.columns[-6:]) == cmod.ANNUAL_STYLES
        block = panel.X[styles].to_numpy()
        for j, style in enumerate(styles):
            column = block[:, j]
            if column.std() == 0:           # a column the earlier ones spanned
                continue
            assert column.mean() == pytest.approx(0.0, abs=1e-10)
            assert column.std() == pytest.approx(1.0, abs=1e-10)
            for k in range(j):              # Gram-Schmidt against its predecessors
                assert column @ block[:, k] == pytest.approx(0.0, abs=1e-8)

    def test_a_name_without_a_10k_gets_the_mean_exposure(self):
        weekly = _returns_panel()
        prices = _prices_panel(weekly.index)
        date = weekly.index[-1]
        frame = _annual_fundamentals(TICKERS)
        frame.loc[frame["ticker"] == "T11", fmod.ANNUAL_COLUMNS] = np.nan
        values = weekly_fundamental_values(frame, prices, weekly.index,
                                           styles=["accruals"])
        panel = compute_panel(date, weekly, weekly, weekly["T00"],
                              _constituents(TICKERS), styles=["accruals"],
                              fundamental_values=values)
        assert panel.X.loc["T11", "accruals"] == pytest.approx(0.0, abs=1e-12)
        assert panel.X.loc["T00", "accruals"] != pytest.approx(0.0, abs=1e-6)

    def test_the_digest_covers_the_annual_columns(self):
        """The panel cache key must move when only an annual number does."""
        frame = _annual_fundamentals(TICKERS)
        changed = frame.copy()
        changed.loc[0, "accruals"] = 0.5
        assert fundamentals_digest(changed) != fundamentals_digest(frame)

    def test_every_annual_style_is_a_named_style_for_the_premia(self):
        from pipeline.returns.factor_history import factor_group
        for style in cmod.ANNUAL_STYLES:
            assert style in cmod.STYLE_ORDER and style in FUNDAMENTAL_STYLES
            assert factor_group(style) == "style"
        assert cmod.DEFAULT_STYLES == ["beta", "momentum", "reversal",
                                       "volatility", "rate_beta"]


# ---------------------------------------------------------------------------
# Identity chains: one ticker, several filers over time
# ---------------------------------------------------------------------------
#
# The case these cover is a holding-company reorganisation (XOM, 2026-07-01):
# the old registrant files up to the switch *and after it*, as a subsidiary;
# the new one files a shell report before the switch, then takes over. The
# ticker is one business throughout, so the frame must carry the old filer's
# rows to the switch and the new filer's after it, never interleaved.

def _facts(shares=None, equity=None):
    """A company-facts document from ``{filed: value}`` share and equity dicts."""
    def entries(values, unit):
        return [{"end": filed, "val": value, "filed": filed, "form": "10-Q",
                 "fp": "Q1", "accn": f"acc-{filed}"}
                for filed, value in (values or {}).items()]
    return {"facts": {
        "dei": {"EntityCommonStockSharesOutstanding":
                {"units": {"shares": entries(shares, "shares")}}},
        "us-gaap": {"StockholdersEquity": {"units": {"USD": entries(equity, "USD")}}},
    }}


def _subs(cik, name, first, last, former=(), forms=None):
    """A submissions document: the name, former names, and a filing span."""
    dates = [first, last]
    return {"cik": str(cik), "name": name, "sic": "2911",
            "formerNames": [{"name": n, "from": a, "to": b} for n, a, b in former],
            "filings": {"recent": {"filingDate": dates,
                                   "form": list(forms or ["10-Q", "10-Q"])},
                        "files": []}}


OLD_FILER = _subs(1001, "Oldco Corp", "1995-01-01", "2026-09-01")
NEW_FILER = _subs(2002, "Oldco Holdings Corp", "2021-06-01", "2026-09-01")

CHAIN = {"OLD": [
    fmod.Link(1001, "Oldco Corp", None, "2021-06-30", "first", True, "test"),
    fmod.Link(2002, "Oldco Holdings Corp", "2021-07-01", None, "exchange", True, "test"),
]}


class TestIdentityChains:
    def _download(self, monkeypatch, tmp_path, chains, old_facts, new_facts):
        by_cik = {1001: (OLD_FILER, old_facts), 2002: (NEW_FILER, new_facts)}
        monkeypatch.setattr(fmod, "ticker_to_cik",
                            lambda cache_dir, timeout=30: {"OLD": 2002})

        def fake_fetch(url, cache_path, max_age_days, timeout=30, missing_ok=False):
            subs, facts = by_cik[int(url.rsplit("CIK", 1)[1].split(".")[0])]
            return facts if "companyfacts" in url else subs

        monkeypatch.setattr(fmod, "fetch_json", fake_fetch)
        self.report = {}
        with mock.patch.object(fmod, "TICKER_CIK_CHAINS", chains):
            return download_fundamentals(["OLD"], tmp_path, verbose=False,
                                         report=self.report)

    def test_each_filer_is_kept_inside_its_link_and_the_rows_are_in_date_order(
            self, monkeypatch, tmp_path):
        old = _facts(shares={"2021-02-01": 1e8, "2021-05-01": 1e8,
                             "2021-08-01": 9e7},            # a subsidiary filing
                     equity={"2021-02-01": 5e8, "2021-05-01": 5e8, "2021-08-01": 1e6})
        new = _facts(shares={"2021-06-15": 1e3 * 1e3,         # the pre-switch shell
                             "2021-08-02": 1e8, "2021-11-01": 1e8},
                     equity={"2021-06-15": 1.0, "2021-08-02": 5e8, "2021-11-01": 5e8})
        out = self._download(monkeypatch, tmp_path, CHAIN, old, new)

        assert list(out["filed"]) == list(pd.to_datetime(
            ["2021-02-01", "2021-05-01", "2021-08-02", "2021-11-01"]))
        assert list(out["cik"]) == [1001, 1001, 2002, 2002]
        assert list(out["name_at_time"]) == ["OLDCO", "OLDCO", "OLDCO", "OLDCO"]
        assert (out.loc[out["cik"] == 1001, "valid_to"] == pd.Timestamp("2021-06-30")).all()
        assert (out.loc[out["cik"] == 2002, "valid_from"] == pd.Timestamp("2021-07-01")).all()
        report = self.report["chain_links"]
        assert report.iloc[0]["share_ratio"] == pytest.approx(1.0)
        assert (report.iloc[0]["filings_before"], report.iloc[0]["filings_after"]) == (2, 2)

    def test_a_later_split_restates_the_old_filer_but_the_link_is_not_a_split(
            self, monkeypatch, tmp_path):
        """An exchange: one basis. The 2x jump at the link is a merger and stays."""
        old = _facts(shares={"2021-02-01": 1e8, "2021-05-01": 1e8})
        new = _facts(shares={"2021-08-02": 2e8, "2022-02-01": 8e8})   # 4-for-1 later
        out = self._download(monkeypatch, tmp_path, CHAIN, old, new)
        np.testing.assert_allclose(out["shares"], [4e8, 4e8, 8e8, 8e8])

    def test_a_handover_keeps_each_filer_on_its_own_basis(self, monkeypatch, tmp_path):
        chain = {"OLD": [CHAIN["OLD"][0], CHAIN["OLD"][1]._replace(via="handover")]}
        old = _facts(shares={"2021-02-01": 1e8, "2021-05-01": 1e8})
        new = _facts(shares={"2021-08-02": 2e8, "2022-02-01": 8e8})
        out = self._download(monkeypatch, tmp_path, chain, old, new)
        np.testing.assert_allclose(out["shares"], [1e8, 1e8, 8e8, 8e8])

    def test_a_ratio_link_restates_the_old_counts_into_new_shares_and_nothing_else(
            self, monkeypatch, tmp_path):
        """DD's case: 1.5 new per old here, then a 4-for-1 later; equity untouched."""
        chain = {"OLD": [CHAIN["OLD"][0],
                         CHAIN["OLD"][1]._replace(via="ratio", ratio=1.5)]}
        old = _facts(shares={"2021-02-01": 1e8, "2021-05-01": 1e8},
                     equity={"2021-02-01": 5e8, "2021-05-01": 5e8})
        new = _facts(shares={"2021-08-02": 2e8, "2022-02-01": 8e8},
                     equity={"2021-08-02": 9e8, "2022-02-01": 9e8})
        out = self._download(monkeypatch, tmp_path, chain, old, new)
        np.testing.assert_allclose(out["shares"], [6e8, 6e8, 8e8, 8e8])
        np.testing.assert_allclose(out["book_equity"], [5e8, 5e8, 9e8, 9e8])

    def test_dd_is_dow_chemical_before_the_merger_and_dow_is_dow_inc_alone(self):
        """The DD column is Dow Chemical's security before 2017-09 (``config.SYMBOL_MOVES``)."""
        dd = fmod.TICKER_CIK_CHAINS["DD"]
        assert [(l.cik, l.via, l.ratio) for l in dd] == [(29915, "first", 1.0),
                                                        (1666700, "exchange", 1.0)]
        dow = fmod.TICKER_CIK_CHAINS["DOW"]
        assert [(l.cik, l.valid_from, l.valid_to) for l in dow] == \
            [(1751788, "2019-04-01", None)]

    def test_tt_is_ingersoll_rand_throughout_and_ir_is_ingersoll_rand_inc_alone(self):
        """The chains follow the price columns (``config.SYMBOL_MOVES``)."""
        tt = fmod.TICKER_CIK_CHAINS["TT"]
        assert [(l.cik, l.valid_from, l.valid_to, l.via) for l in tt] == \
            [(1160497, None, "2009-06-30", "first"), (1466258, "2009-07-01", None, "exchange")]
        ir = fmod.TICKER_CIK_CHAINS["IR"]
        assert [(l.cik, l.valid_from, l.valid_to, l.via) for l in ir] == \
            [(1699150, "2020-03-02", None, "first")]

    def test_lin_is_praxair_before_the_combination(self):
        """PX is relabelled LIN (``config.SYMBOL_MOVES``), so LIN's chain starts with Praxair."""
        lin = fmod.TICKER_CIK_CHAINS["LIN"]
        assert [(l.cik, l.valid_from, l.valid_to, l.via) for l in lin] == \
            [(884905, None, "2018-10-30", "first"), (1707925, "2018-10-31", None, "exchange")]

    def test_dino_is_hollyfrontier_before_the_reorganization(self):
        """HFC is relabelled DINO (``config.SYMBOL_MOVES``), so DINO's chain starts with HollyFrontier."""
        dino = fmod.TICKER_CIK_CHAINS["DINO"]
        assert [(l.cik, l.valid_from, l.valid_to, l.via) for l in dino] == \
            [(48039, None, "2022-03-13", "first"), (1915657, "2022-03-14", None, "exchange")]

    def test_the_join_carries_the_ticker_across_the_switch(self):
        """Two windows for one ticker: the union is kept, not the first one."""
        frame = pd.DataFrame({
            "ticker": ["OLD", "OLD"], "filed": pd.to_datetime(["2021-05-01", "2021-08-02"]),
            "shares": [1e8, 1.1e8],
            "valid_from": [pd.NaT, pd.Timestamp("2021-07-01")],
            "valid_to": [pd.Timestamp("2021-06-30"), pd.NaT]})
        weekly = pd.DatetimeIndex(pd.to_datetime(["2021-07-02", "2021-08-06"]))
        panel = cmod._asof_panel(frame, "shares", weekly)
        assert panel.loc[weekly[0], "OLD"] == 1e8        # old filer, carried forward
        assert panel.loc[weekly[1], "OLD"] == 1.1e8

    def test_every_shipped_chain_link_is_confirmed_and_contiguous_in_order(self):
        for ticker, links in fmod.TICKER_CIK_CHAINS.items():
            assert all(link.verified for link in links), ticker
            assert links[0].via == "first" and all(l.via != "first" for l in links[1:])
            for link in links:
                assert (link.ratio != 1.0) == (link.via == "ratio") and link.ratio > 0, ticker
            for before, after in zip(links, links[1:]):
                assert pd.Timestamp(before.valid_to) < pd.Timestamp(after.valid_from), ticker

    def test_no_ticker_is_in_both_tables(self):
        chained = set(fmod.TICKER_CIK_CHAINS)
        assert not chained & {t for t, _, _ in fmod.TICKER_CIK_OVERRIDES}


class TestFindReorganisations:
    """The detector: accept exactly one confirmed predecessor, never guess."""

    NEW = _subs(2002, "Oldco Holdings Corp", "2021-07-01", "2026-09-01",
                forms=["8-K12B", "10-Q"])
    MEMBERS = {"OLD": (2002, pd.Timestamp("2006-10-31"))}

    def _run(self, by_cik, index):
        return fmod.find_reorganisations(self.MEMBERS, lambda cik: by_cik.get(int(cik)),
                                         index)

    def test_one_candidate_passing_is_accepted_as_an_exchange(self):
        predecessor = _subs(1001, "OLDCO CORP /NJ/", "1995-01-01", "2021-05-10")
        stranger = _subs(3003, "Oldco Inc", "1995-01-01", "2003-01-01")   # died in 2003
        accepted, report = self._run({2002: self.NEW, 1001: predecessor, 3003: stranger},
                                     {"OLDCO": {1001, 2002, 3003}})
        links = accepted["OLD"]
        assert [l.cik for l in links] == [1001, 2002]
        assert [l.via for l in links] == ["first", "exchange"]
        assert links[1].valid_from == "2021-07-01" and links[0].valid_to == "2021-06-30"
        verdicts = dict(zip(report["candidate"], report["verdict"]))
        assert verdicts[1001] == "passes"
        assert verdicts[3003].startswith("last 10-K/10-Q")

    def test_two_candidates_passing_are_both_rejected_as_ambiguous(self):
        one = _subs(1001, "Oldco Corp", "1995-01-01", "2021-05-10")
        two = _subs(3003, "Oldco Co", "1999-01-01", "2021-06-20")
        accepted, report = self._run({2002: self.NEW, 1001: one, 3003: two},
                                     {"OLDCO": {1001, 2002, 3003}})
        assert accepted == {}
        assert set(report["verdict"]) == {"passes, but ambiguous"}

    def test_a_filer_that_renamed_into_the_ticker_is_not_a_reorganisation(self):
        """Trane Technologies was Ingersoll-Rand plc at its first filing."""
        renamed = _subs(2002, "Newname plc", "2009-07-01", "2026-09-01",
                        former=[("Oldco plc", "2009-07-01", "2020-02-24")])
        predecessor = _subs(1001, "Oldco Co Ltd", "1995-01-01", "2009-05-08")
        accepted, report = fmod.find_reorganisations(
            {"TT": (2002, pd.Timestamp("2007-11-30"))},
            lambda cik: {2002: renamed, 1001: predecessor}.get(int(cik)),
            {"OLDCO": {1001, 2002}})
        assert accepted == {}
        assert report["verdict"].iloc[0] == "names differ at the switch"

    def test_a_filer_old_enough_for_its_window_is_not_looked_at(self):
        """The forty-megabyte lookup is not even built."""
        def never():
            raise AssertionError("lookup built for no candidate")
        accepted, report = fmod.find_reorganisations(
            {"OLD": (1001, pd.Timestamp("2006-10-31"))},
            lambda cik: _subs(1001, "Oldco Corp", "1995-01-01", "2026-09-01"), never)
        assert accepted == {} and report.empty

    def test_the_lookup_file_is_read_by_name_stem(self):
        index = fmod.cik_lookup_index(
            "EXXON MOBIL CORP:0000034088:\nEXXONMOBIL HOLDINGS CORP:0002115436:\n"
            ":0001003197:\n")
        assert index["EXXONMOBIL"] == {34088, 2115436}


# ---------------------------------------------------------------------------
# Share classes: the cover page when the undimensioned total is missing
# ---------------------------------------------------------------------------

def _instance(classes, total=None, cover="2026-07-15", stale=None):
    """A cut-down XBRL instance: per-class cover counts, optionally a total."""
    ctx, facts = [], []
    for i, (member, value) in enumerate(classes.items()):
        ctx.append(f"""<xbrli:context id="c{i}"><xbrli:entity>
          <xbrli:identifier scheme="http://www.sec.gov/CIK">0000000001</xbrli:identifier>
          <xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis"
            >{member}</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
          <xbrli:period><xbrli:instant>{cover}</xbrli:instant></xbrli:period></xbrli:context>""")
        facts.append(f'<dei:EntityCommonStockSharesOutstanding contextRef="c{i}" '
                     f'unitRef="shares" decimals="INF">{value}</dei:EntityCommonStockSharesOutstanding>')
    if stale:        # an older date's class count in the same filing: not the cover
        ctx.append("""<xbrli:context id="old"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier>
          <xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis"
            >us-gaap:CommonClassAMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
          <xbrli:period><xbrli:instant>2025-01-01</xbrli:instant></xbrli:period></xbrli:context>""")
        facts.append(f'<dei:EntityCommonStockSharesOutstanding contextRef="old" '
                     f'unitRef="shares">{stale}</dei:EntityCommonStockSharesOutstanding>')
    if total is not None:
        ctx.append("""<xbrli:context id="t"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier>
          </xbrli:entity><xbrli:period><xbrli:instant>2026-07-15</xbrli:instant></xbrli:period></xbrli:context>""")
        facts.append(f'<dei:EntityCommonStockSharesOutstanding contextRef="t" '
                     f'unitRef="shares">{total}</dei:EntityCommonStockSharesOutstanding>')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
            xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
            xmlns:dei="http://xbrl.sec.gov/dei/2024"
            xmlns:us-gaap="http://fasb.org/us-gaap/2024">
{''.join(ctx)}{''.join(facts)}</xbrli:xbrl>""".encode()


def _no_total_facts(cik_filed, weighted=None):
    """Company facts for a filer with equity on every filing and no share total."""
    equity = [{"end": d, "val": 1e9, "filed": d, "form": "10-Q", "fp": "Q2",
               "accn": f"acc-{d}"} for d in cik_filed]
    wab = [{"start": s, "end": e, "val": v, "filed": d, "form": "10-Q", "accn": f"acc-{d}"}
           for d, s, e, v in (weighted or [])]
    return {"facts": {"us-gaap": {
        "StockholdersEquity": {"units": {"USD": equity}},
        "WeightedAverageNumberOfSharesOutstandingBasic": {"units": {"shares": wab}}}}}


class TestShareClasses:
    def test_the_classes_at_the_cover_date_are_read_and_summed(self):
        xml = _instance({"us-gaap:CommonClassAMember": 5_868_000_000,
                         "goog:CapitalClassCMember": 5_527_000_000},
                        stale=1_000_000)
        cover = fmod.parse_cover_shares(xml)
        assert cover["cover_date"] == "2026-07-15"
        assert cover["total"] is None
        assert cover["classes"] == {"CommonClassAMember": 5.868e9,
                                    "CapitalClassCMember": 5.527e9}
        assert fmod.class_sum(cover["classes"], cik=1) == pytest.approx(11.395e9)

    def test_berkshire_counts_a_class_a_share_as_1500_b_shares(self):
        classes = fmod.parse_cover_shares(_instance(
            {"us-gaap:CommonClassAMember": 488_450,
             "us-gaap:CommonClassBMember": 1_408_035_161}))["classes"]
        assert fmod.class_sum(classes, cik=1067983) == pytest.approx(
            488_450 * 1500 + 1_408_035_161)
        assert fmod.class_sum(classes, cik=1) == pytest.approx(488_450 + 1_408_035_161)

    def test_a_multi_class_filer_is_read_and_labelled(self):
        filed = ["2021-04-28", "2021-07-28", "2022-10-25"]
        covers = {"acc-2021-04-28": {"classes": {"A": 3.0e8, "C": 3.7e8}},
                  "acc-2021-07-28": {"classes": {"A": 3.0e8, "C": 3.6e8}},
                  "acc-2022-10-25": {"classes": {"A": 6.0e9, "C": 7.2e9}}}   # after 20:1
        shares, source = fmod.fill_share_counts(
            pd.to_datetime(filed), _no_total_facts(filed), 1,
            lambda cik, accn: covers[accn])
        assert list(source) == ["dei_class_sum"] * 3
        assert shares.iloc[0] == pytest.approx(6.7e8)
        # the combined series still split-adjusts: 6.6e8 -> 13.2e9 is a 20-for-1
        adjusted = split_adjust_shares(shares)
        assert adjusted.iloc[0] == pytest.approx(6.7e8 * 20)

    def test_where_no_class_parses_the_weighted_average_stands_in(self):
        filed = ["2021-04-28", "2021-07-28"]
        facts = _no_total_facts(filed, weighted=[
            ("2021-04-28", "2020-04-01", "2021-03-31", 9.9e8),   # the year to date...
            ("2021-04-28", "2021-01-01", "2021-03-31", 1.0e9),   # ...and the quarter
            ("2021-07-28", "2021-04-01", "2021-06-30", 1.1e9)])
        shares, source = fmod.fill_share_counts(pd.to_datetime(filed), facts, 1,
                                                lambda cik, accn: None)
        assert list(source) == ["weighted_basic", "weighted_basic"]
        assert list(shares) == [1.0e9, 1.1e9]                    # the quarter, not the YTD

    def test_berkshire_before_the_2010_split_uses_the_weighted_average_in_b_shares(self):
        filed = ["2009-11-06", "2010-05-07"]
        facts = _no_total_facts(filed, weighted=[
            ("2009-11-06", "2009-07-01", "2009-09-30", 1_550_000)])
        read = mock.Mock(return_value={"classes": {"CommonClassAMember": 9.4e5,
                                                   "CommonClassBMember": 1.1e9}})
        shares, source = fmod.fill_share_counts(pd.to_datetime(filed), facts, 1067983, read)
        assert list(source) == ["weighted_basic", "dei_class_sum"]
        assert shares.iloc[0] == pytest.approx(1_550_000 * 1500)
        assert read.call_count == 1                              # 2009 was never read

    def test_a_filer_with_a_total_on_most_filings_is_not_read(self):
        filed = pd.to_datetime(["2020-02-14", "2020-05-08", "2020-08-07"])
        facts = _facts(shares={"2020-02-14": 1e8, "2020-05-08": 1e8},
                       equity={d: 1e9 for d in ("2020-02-14", "2020-05-08", "2020-08-07")})
        read = mock.Mock()
        shares, source = fmod.fill_share_counts(filed, facts, 1, read)
        read.assert_not_called()
        assert list(source) == ["dei_total", "dei_total", None]

    def test_the_instance_is_picked_from_the_filing_index(self):
        listing = {"directory": {"item": [{"name": n} for n in (
            "FilingSummary.xml", "goog-20260630_cal.xml", "goog-20260630_htm.xml",
            "goog-20260630_lab.xml", "goog-20260630.htm")]}}
        assert fmod._instance_name(listing) == "goog-20260630_htm.xml"
        old = {"directory": {"item": [{"name": "goog-20150930.xml"},
                                      {"name": "goog-20150930_pre.xml"}]}}
        assert fmod._instance_name(old) == "goog-20150930.xml"
        assert fmod._instance_name({"directory": {"item": [{"name": "a.htm"}]}}) is None
