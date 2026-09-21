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
``TestSicMap``           SIC code -> one of the eleven GICS sectors.
``TestDownload``         the assembly of the long frame, and the health tables.
``TestFundamentalStyles``  ``size`` / ``value`` as exposure columns: computed at
                         each date from the latest filing on or before it,
                         standardized, and 0 for a name with no filing.
``TestSectorFallback``   ``sector_fallback: sic`` pulling a name out of the
                         ``Unknown`` sector dummy.
"""
import json
from pathlib import Path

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
    sic_to_sector,
    split_adjust_shares,
)
from pipeline.estimation.characteristic_panel import compute_panel, fundamentals_digest
from pipeline.estimation.characteristics import (
    FUNDAMENTAL_STYLES,
    MAX_FILING_AGE_DAYS,
    SECTOR_COLUMNS,
    UNKNOWN_SECTOR,
    apply_sector_fallback,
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

class TestSicMap:
    @pytest.mark.parametrize("sic,sector", [
        (3674, "Information Technology"),     # semiconductors
        (2834, "Health Care"),                # pharmaceutical preparations
        (2860, "Materials"),                  # industrial organic chemicals
        (2840, "Consumer Staples"),           # soap and detergents
        (1311, "Energy"),                     # crude petroleum and natural gas
        (4911, "Utilities"),                  # electric services
        (4813, "Communication Services"),     # telephone communications
        (6022, "Financials"),                 # state commercial banks
        (6798, "Real Estate"),                # REITs
        (6770, "Financials"),                 # blank checks / holding offices
        (5812, "Consumer Discretionary"),     # eating places
        (7372, "Information Technology"),     # prepackaged software
        (3721, "Industrials"),                # aircraft
        (5912, "Consumer Staples"),           # drug stores
    ])
    def test_known_codes(self, sic, sector):
        assert sic_to_sector(sic) == sector

    def test_every_mapped_sector_is_a_real_column(self):
        """A SIC map that invented a sector would make ``sector_dummies`` raise."""
        for _, _, sector in fmod.SIC_SECTOR_RANGES:
            assert sector in SECTOR_COLUMNS
            assert sector != UNKNOWN_SECTOR

    def test_unmapped_and_unparseable_codes_are_none(self):
        assert sic_to_sector(9995) is None        # non-classifiable
        assert sic_to_sector(None) is None
        assert sic_to_sector("") is None
        assert sic_to_sector(np.nan) is None

    def test_the_narrow_ranges_win_over_the_wide_ones_they_sit_in(self):
        """2833-2836 is inside 2800-2899; drugs must not come back Materials."""
        assert sic_to_sector(2833) == "Health Care"
        assert sic_to_sector(2836) == "Health Care"
        assert sic_to_sector(2837) == "Materials"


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

        assert list(out.columns) == ["ticker", "filed", "shares", "book_equity", "sic"]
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
        for style in FUNDAMENTAL_STYLES:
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


# ---------------------------------------------------------------------------
# The Unknown sector bucket
# ---------------------------------------------------------------------------

class TestSectorFallback:
    def test_none_is_a_no_op(self):
        constituents = _constituents(TICKERS[:2])
        out, n = apply_sector_fallback(constituents, _fundamentals(TICKERS), "none")
        assert n == 0
        assert out is constituents

    def test_sic_resolves_a_name_out_of_the_unknown_bucket(self):
        """``T02`` is not in ``constituents``, so it is Unknown — until SIC."""
        constituents = _constituents(TICKERS[:2])
        out, n = apply_sector_fallback(constituents, _fundamentals(TICKERS[:3]), "sic")

        assert n == 1
        row = out[out["ticker"] == "T02"].iloc[0]
        assert row["sector"] == "Information Technology"   # SIC 3674
        # ...and no sub-industry, which is what keeps it out of the industry block
        assert pd.isna(row["industry"])

    def test_a_classified_name_is_never_overwritten(self):
        constituents = _constituents(TICKERS[:2], sector="Utilities")
        out, n = apply_sector_fallback(constituents, _fundamentals(TICKERS[:2]), "sic")
        assert n == 0
        assert set(out.loc[out["ticker"].isin(TICKERS[:2]), "sector"]) == {"Utilities"}

    def test_an_unmappable_sic_stays_unknown(self):
        frame = _fundamentals(TICKERS[:3])
        frame["sic"] = pd.array([9995] * len(frame), dtype="Int64")
        out, n = apply_sector_fallback(_constituents(TICKERS[:2]), frame, "sic")
        assert n == 0

    def test_it_changes_the_sector_dummy_a_name_lands_in(self):
        """End to end: the resolved name leaves the Unknown column."""
        weekly = _returns_panel()
        date = weekly.index[-1]
        constituents = _constituents(TICKERS[:-1])
        resolved, n = apply_sector_fallback(constituents, _fundamentals(TICKERS), "sic")
        assert n == 1

        before = compute_panel(date, weekly, weekly, weekly["T00"], constituents,
                               styles=["beta"])
        after = compute_panel(date, weekly, weekly, weekly["T00"], resolved,
                              styles=["beta"])

        unknown = f"sector_{UNKNOWN_SECTOR}"
        assert before.X.loc["T11", unknown] == 1.0
        assert after.X.loc["T11", unknown] == 0.0
        assert after.X.loc["T11", "sector_Information Technology"] == 1.0

    def test_sic_without_the_edgar_slice_raises_about_the_spec(self):
        with pytest.raises(ValueError, match="sector_fallback"):
            apply_sector_fallback(_constituents(TICKERS), pd.DataFrame(), "sic")

    def test_an_unknown_method_raises(self):
        with pytest.raises(ValueError, match="sector_fallback"):
            apply_sector_fallback(_constituents(TICKERS), pd.DataFrame(), "gics")
