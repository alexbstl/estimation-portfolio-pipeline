"""Tests for the data layer: returns, universe filter, constituent masks,
price-source merging, and the incremental update path.

Everything here runs on synthetic frames — no network access (one check reads
the cached panel when it is there, and skips otherwise). The
``update_data`` tests monkeypatch every download function in
``pipeline.data.store``.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from pipeline.data import (
    DataConfig,
    compute_returns,
    eligible_at,
    get_clean_universe,
    get_constituent_mask,
    load_data,
    macro_health,
    merge_price_sources,
    update_data,
)
from pipeline.data.prices import (
    apply_price_rescales,
    drop_thin_price_days,
    thin_price_days,
    flag_price_discontinuities,
    mask_price_discontinuities,
    price_adjustment_report,
    price_discontinuity_mask,
)
from pipeline.data import constituents as constituents_mod
from pipeline.data import fundamentals as fundamentals_module
from pipeline.data import macro as macro_mod
from pipeline.data import store as store_mod
from pipeline.data import universe as universe_mod
from pipeline.data.config import SYMBOL_MOVES, SymbolMove
from pipeline.data.constituents import (
    _build_superset_tickers,
    current_snapshot,
    extend_membership,
)
from pipeline.data.universe import (last_valid_date, rename_tickers, splice_renamed_columns,
                                    splice_renamed_panels)


# ---------------------------------------------------------------------------
# compute_returns
# ---------------------------------------------------------------------------

class TestComputeReturns:
    def test_daily_shape_and_values(self):
        idx = pd.date_range("2020-01-01", periods=4, freq="D")
        prices = pd.DataFrame({"AAA": [100.0, 110.0, 99.0, 99.0],
                               "BBB": [10.0, 10.0, 20.0, 10.0]}, index=idx)
        daily, _ = compute_returns(prices)
        # first row is dropped (all-NaN pct_change)
        assert daily.shape == (3, 2)
        assert list(daily.index) == list(idx[1:])
        np.testing.assert_allclose(daily["AAA"].values, [0.1, -0.1, 0.0])
        np.testing.assert_allclose(daily["BBB"].values, [0.0, 1.0, -0.5])

    def test_weekly_is_wfri_last(self):
        # 3 full weeks of business days starting Mon 2020-01-06
        idx = pd.bdate_range("2020-01-06", periods=15)
        prices = pd.DataFrame({"AAA": np.arange(1, 16, dtype=float)}, index=idx)
        _, weekly = compute_returns(prices)
        fridays = pd.date_range("2020-01-10", periods=3, freq="W-FRI")
        # first Friday's pct_change is NaN and dropped
        assert list(weekly.index) == list(fridays[1:])
        # Friday closes are 5, 10, 15
        np.testing.assert_allclose(weekly["AAA"].values, [10 / 5 - 1, 15 / 10 - 1])

    def test_nan_columns_preserved(self):
        idx = pd.date_range("2020-01-01", periods=3, freq="D")
        prices = pd.DataFrame({"AAA": [1.0, 2.0, 3.0],
                               "DEAD": [np.nan, np.nan, np.nan]}, index=idx)
        daily, _ = compute_returns(prices)
        assert "DEAD" in daily.columns
        assert daily["DEAD"].isna().all()


# ---------------------------------------------------------------------------
# get_clean_universe
# ---------------------------------------------------------------------------

def _weekly_with_counts(counts, n_weeks=20):
    """Weekly return frame where column i has `counts[i]` non-NaN values."""
    idx = pd.date_range("2020-01-03", periods=n_weeks, freq="W-FRI")
    data = {}
    for name, c in counts.items():
        col = np.full(n_weeks, np.nan)
        col[:c] = 0.01
        data[name] = col
    return pd.DataFrame(data, index=idx)


def _eligible(prices, weekly, date=None, min_history_weeks=10, max_missing=0.2,
              min_price=1.0):
    """``eligible_at`` at ``date`` (default: the last price date), as a sorted list."""
    date = prices.index[-1] if date is None else date
    flags = eligible_at(date, prices, weekly, min_history_weeks=min_history_weeks,
                        max_missing=max_missing, min_price=min_price)
    return sorted(flags.index[flags])


class TestEligibleAt:
    """The stock-level eligibility rule, judged on data up to the date (audit A09)."""

    def test_min_history_filter(self):
        weekly = _weekly_with_counts({"KEEP": 20, "SHORT": 5})
        prices = pd.DataFrame({"KEEP": [50.0], "SHORT": [50.0]},
                              index=pd.date_range("2020-01-03", periods=1))
        assert _eligible(prices, weekly, date=weekly.index[-1]) == ["KEEP"]

    def test_history_is_counted_up_to_the_date(self):
        """20 weeks by the end, 8 by week 8: eligible later, not earlier."""
        weekly = _weekly_with_counts({"A": 20})
        prices = pd.DataFrame({"A": 50.0}, index=weekly.index)
        assert _eligible(prices, weekly, date=weekly.index[7]) == []
        assert _eligible(prices, weekly, date=weekly.index[9]) == ["A"]

    def test_min_price_filter(self):
        weekly = _weekly_with_counts({"RICH": 20, "PENNY": 20})
        prices = pd.DataFrame({"RICH": [50.0, 60.0], "PENNY": [0.4, 0.6]},
                              index=pd.date_range("2020-01-03", periods=2))
        assert _eligible(prices, weekly, date=weekly.index[-1]) == ["RICH"]

    def test_min_price_off_keeps_the_penny_stock(self):
        weekly = _weekly_with_counts({"RICH": 20, "PENNY": 20})
        prices = pd.DataFrame({"RICH": [50.0], "PENNY": [0.4]},
                              index=pd.date_range("2020-01-03", periods=1))
        for off in (None, 0.0):
            assert _eligible(prices, weekly, date=weekly.index[-1],
                             min_price=off) == ["PENNY", "RICH"]

    def test_median_price_ignores_nans(self):
        weekly = _weekly_with_counts({"LATE": 20})
        prices = pd.DataFrame({"LATE": [np.nan, np.nan, 5.0, 7.0]},
                              index=pd.date_range("2020-01-03", periods=4))
        assert _eligible(prices, weekly, date=weekly.index[-1]) == ["LATE"]

    def test_never_priced_is_ineligible(self):
        weekly = _weekly_with_counts({"A": 20, "B": 20})
        prices = pd.DataFrame({"A": [50.0] * 4, "B": [np.nan] * 4},
                              index=pd.date_range("2020-01-03", periods=4))
        assert _eligible(prices, weekly, date=weekly.index[-1], min_price=None) == ["A"]

    def test_max_missing_drops_ticker_with_internal_gaps(self):
        """Gaps inside the listed span count against ``max_missing``."""
        weekly = _weekly_with_counts({"GAPPY": 20, "CLEAN": 20})
        idx = pd.date_range("2020-01-03", periods=10)
        gappy = [50.0, np.nan, np.nan, np.nan, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        prices = pd.DataFrame({"GAPPY": gappy, "CLEAN": [50.0] * 10}, index=idx)
        date = weekly.index[-1]
        # GAPPY spans all 10 rows with 3 missing -> 0.30 > 0.20
        assert _eligible(prices, weekly, date=date) == ["CLEAN"]
        assert _eligible(prices, weekly, date=date, max_missing=0.4) == ["CLEAN", "GAPPY"]
        assert _eligible(prices, weekly, date=date, max_missing=1.0) == ["CLEAN", "GAPPY"]

    def test_max_missing_keeps_late_listing_ticker(self):
        """NaNs before a ticker's first price are outside its span, so ignored."""
        weekly = _weekly_with_counts({"LATE": 20})
        idx = pd.date_range("2020-01-03", periods=10)
        prices = pd.DataFrame({"LATE": [np.nan] * 5 + [50.0] * 5}, index=idx)
        assert _eligible(prices, weekly, date=weekly.index[-1]) == ["LATE"]

    def test_max_missing_ignores_post_delisting_nans(self):
        """NaNs after a ticker's last price are outside its span too."""
        weekly = _weekly_with_counts({"DELISTED": 20})
        idx = pd.date_range("2020-01-03", periods=10)
        prices = pd.DataFrame({"DELISTED": [50.0] * 4 + [np.nan] * 6}, index=idx)
        assert _eligible(prices, weekly, date=weekly.index[-1]) == ["DELISTED"]

    def test_gaps_after_the_date_do_not_count(self):
        """A clean first half, a gappy second: eligible in the first half."""
        idx = pd.bdate_range("2020-01-01", periods=40)
        prices = pd.DataFrame({"A": [50.0] * 20 + [50.0, np.nan] * 10}, index=idx)
        _, weekly = compute_returns(prices)
        assert _eligible(prices, weekly, date=idx[19], min_history_weeks=1) == ["A"]
        assert _eligible(prices, weekly, date=idx[-1], min_history_weeks=1) == []

    def test_future_only_price_changes_do_not_change_past_universe(self):
        """The audit's A09 shape: two panels identical for 30 days, then one
        collapses below the floor. As of day 30 both say the same thing; the
        full-sample median used to drop A from the collapsed panel's history."""
        dates = pd.bdate_range("2020-01-01", periods=100)
        p1 = pd.DataFrame(10.0, index=dates, columns=["A"])
        p2 = p1.copy()
        p2.iloc[30:] = 0.5
        _, w1 = compute_returns(p1)
        _, w2 = compute_returns(p2)
        as_of = dates[29]
        u1 = _eligible(p1, w1, date=as_of, min_history_weeks=1, max_missing=1.0,
                       min_price=1.0)
        u2 = _eligible(p2, w2, date=as_of, min_history_weeks=1, max_missing=1.0,
                       min_price=1.0)
        assert u1 == u2 == ["A"]
        # And the superset keeps it: the full-sample step is vendor defects only.
        assert list(get_clean_universe(p2, max_discontinuities=None)) == ["A"]


class TestCleanUniverseSuperset:
    def test_only_names_the_vendor_never_priced_are_left_out(self):
        idx = pd.date_range("2020-01-03", periods=3)
        prices = pd.DataFrame({"ZZZ": [50.0] * 3, "AAA": [0.1] * 3, "NONE": [np.nan] * 3,
                               "SHORT": [np.nan, np.nan, 5.0]}, index=idx)
        assert list(get_clean_universe(prices, max_discontinuities=None)) == [
            "AAA", "SHORT", "ZZZ"]


# ---------------------------------------------------------------------------
# flag_price_discontinuities
# ---------------------------------------------------------------------------

def _daily_index(n):
    return pd.bdate_range("2015-01-01", periods=n)


def _clean_series(n, start=50.0, drift=0.0005):
    """A well-behaved price path: no jumps, but not a constant either."""
    rng = np.random.default_rng(0)
    steps = 1.0 + drift + 0.01 * rng.standard_normal(n)
    return start * np.cumprod(steps)


class TestFlagPriceDiscontinuities:
    def test_clean_panel_is_unflagged(self):
        idx = _daily_index(250)
        prices = pd.DataFrame({"AAA": _clean_series(250),
                               "BBB": _clean_series(250, start=8.0)}, index=idx)
        report = flag_price_discontinuities(prices)
        assert report.empty

    def test_trending_series_is_unflagged(self):
        """A name that quadruples over a year is a market move, not a splice."""
        idx = _daily_index(250)
        prices = pd.DataFrame({"RUNUP": 10.0 * np.linspace(1.0, 4.0, 250)}, index=idx)
        assert flag_price_discontinuities(prices).empty

    def test_single_bad_print_is_a_spike(self):
        idx = _daily_index(120)
        values = _clean_series(120)
        values[60] = values[60] * 100.0      # one close from nowhere
        prices = pd.DataFrame({"PRINT": values}, index=idx)
        report = flag_price_discontinuities(prices)
        assert list(report.index) == ["PRINT"]
        row = report.loc["PRINT"]
        assert row["n_flags"] == 1
        assert row["kind"] == "spike"
        assert row["n_spike"] == 1 and row["n_shift"] == 0
        assert row["first_flag"] == idx[60] == row["last_flag"]
        assert row["max_ratio"] > 50

    def test_level_shift_is_a_shift(self):
        """A 10x split that the vendor never applied to the old bars."""
        idx = _daily_index(200)
        values = _clean_series(200)
        values[100:] = values[100:] / 10.0
        prices = pd.DataFrame({"SPLIT": values}, index=idx)
        report = flag_price_discontinuities(prices)
        assert list(report.index) == ["SPLIT"]
        row = report.loc["SPLIT"]
        assert row["kind"] == "shift"
        assert row["n_shift"] == row["n_flags"] >= 1
        # A shift of factor r registers as (r + 1) / 2, not r: the window
        # straddles the boundary, so the reference median sits halfway between
        # the two levels. 10x -> 5.5x, which is why ratio=5 is the practical
        # limit for catching unadjusted splits (9:1 and up).
        assert 5.0 < row["max_ratio"] < 6.0

    def test_shift_detection_limit(self):
        """Below ~9:1 a level shift stops clearing the default threshold."""
        idx = _daily_index(200)
        for factor, caught in [(4.0, False), (20.0, True)]:
            values = _clean_series(200)
            values[100:] /= factor
            prices = pd.DataFrame({"SPLIT": values}, index=idx)
            assert flag_price_discontinuities(prices).empty is not caught

    def test_interleaved_listings_are_flagged_many_times(self):
        """Two companies in one column: a $3 stock with $16,000 closes in it."""
        idx = _daily_index(400)
        values = _clean_series(400, start=3.0)
        other = np.arange(0, 400, 7)            # ~14% of the closes
        values[other] = 16_000.0
        prices = pd.DataFrame({"RECYCLED": values,
                               "CLEAN": _clean_series(400)}, index=idx)
        report = flag_price_discontinuities(prices)
        assert list(report.index) == ["RECYCLED"]
        row = report.loc["RECYCLED"]
        assert row["n_flags"] >= len(other) - 2
        assert row["max_ratio"] > 1000
        assert row["flag_fraction"] > 0.10

    def test_gaps_shift_the_window_rather_than_emptying_it(self):
        """A halt is missing days, not a discontinuity."""
        idx = _daily_index(120)
        values = _clean_series(120)
        series = pd.Series(values, index=idx)
        series.iloc[40:70] = np.nan
        assert flag_price_discontinuities(series.to_frame("HALTED")).empty

    def test_ratio_threshold_is_respected(self):
        idx = _daily_index(120)
        values = _clean_series(120)
        values[60] *= 4.0
        prices = pd.DataFrame({"JUMPY": values}, index=idx)
        assert flag_price_discontinuities(prices, ratio=5.0).empty
        assert not flag_price_discontinuities(prices, ratio=3.0).empty

    def test_short_series_are_skipped(self):
        idx = _daily_index(4)
        prices = pd.DataFrame({"NEW": [1.0, 1.0, 1000.0, 1.0]}, index=idx)
        assert flag_price_discontinuities(prices).empty

    def test_mask_marks_the_same_days(self):
        idx = _daily_index(120)
        values = _clean_series(120)
        values[60] *= 100.0
        prices = pd.DataFrame({"PRINT": values}, index=idx)
        mask = price_discontinuity_mask(prices)
        assert mask["PRINT"].sum() == 1
        assert mask.loc[idx[60], "PRINT"]


class TestMaskPriceDiscontinuities:
    def test_spikes_are_blanked(self):
        idx = _daily_index(200)
        values = _clean_series(200)
        for i in (40, 90, 150):
            values[i] *= 100.0
        prices = pd.DataFrame({"PRINT": values}, index=idx)
        cleaned = mask_price_discontinuities(prices)
        assert cleaned["PRINT"].isna().sum() == 3
        assert flag_price_discontinuities(cleaned).empty
        assert prices["PRINT"].notna().all()      # input untouched

    def test_level_shift_is_left_alone(self):
        """Blanking the boundary day would only move the boundary."""
        idx = _daily_index(200)
        values = _clean_series(200)
        values[100:] /= 10.0
        prices = pd.DataFrame({"SPLIT": values}, index=idx)
        cleaned = mask_price_discontinuities(prices)
        pd.testing.assert_frame_equal(cleaned, prices)

    def test_wholesale_interleaving_is_left_alone(self):
        """Past ``max_fraction`` there is no majority listing left to keep."""
        idx = _daily_index(400)
        values = _clean_series(400, start=3.0)
        values[np.arange(0, 400, 4)] = 16_000.0     # 25% of the closes
        prices = pd.DataFrame({"RECYCLED": values}, index=idx)
        cleaned = mask_price_discontinuities(prices, max_fraction=0.05)
        pd.testing.assert_frame_equal(cleaned, prices)


# ---------------------------------------------------------------------------
# get_clean_universe: the discontinuity filter
# ---------------------------------------------------------------------------

def _panel_with_defects():
    """Four tickers: clean, one bad print, a splice, and two listings in one."""
    idx = _daily_index(400)
    clean = _clean_series(400)
    print_ = _clean_series(400, start=30.0)
    print_[200] *= 100.0
    splice = _clean_series(400, start=20.0)
    splice[200:] /= 10.0
    recycled = _clean_series(400, start=3.0)
    recycled[np.arange(0, 400, 7)] = 16_000.0
    return pd.DataFrame({"CLEAN": clean, "PRINT": print_,
                         "SPLICE": splice, "RECYCLED": recycled}, index=idx)


class TestCleanUniverseDiscontinuities:
    def _weekly(self, prices):
        _, weekly = compute_returns(prices)
        return weekly

    def test_default_drops_every_flagged_ticker(self):
        prices = _panel_with_defects()
        universe = get_clean_universe(prices)
        assert list(universe) == ["CLEAN"]

    def test_none_turns_the_check_off(self):
        prices = _panel_with_defects()
        universe = get_clean_universe(prices, max_discontinuities=None)
        assert list(universe) == ["CLEAN", "PRINT", "RECYCLED", "SPLICE"]

    def test_threshold_tolerates_a_lone_flag(self):
        prices = _panel_with_defects()
        universe = get_clean_universe(prices, max_discontinuities=1)
        assert "PRINT" in universe          # one flagged close, allowed
        assert "RECYCLED" not in universe   # dozens

    def test_mask_days_repairs_the_bad_print_and_still_drops_the_rest(self):
        prices = _panel_with_defects()
        universe = get_clean_universe(prices, discontinuity_action="mask_days")
        assert list(universe) == ["CLEAN", "PRINT"]

    def test_mask_days_still_drops_a_splice(self):
        """A shift is not repairable by blanking, whatever the fraction."""
        prices = _panel_with_defects()
        universe = get_clean_universe(prices, discontinuity_action="mask_days",
                                      discontinuity_repair_max_fraction=1.0)
        assert "SPLICE" not in universe

    def test_report_says_what_was_dropped(self):
        prices = _panel_with_defects()
        universe, report = get_clean_universe(
            prices, return_report=True)
        assert set(report.index) == {"PRINT", "SPLICE", "RECYCLED"}
        assert report["dropped"].all()
        assert set(universe) == {"CLEAN"}

    def test_report_is_empty_when_the_check_is_off(self):
        prices = _panel_with_defects()
        _, report = get_clean_universe(
            prices, max_discontinuities=None, return_report=True)
        assert report.empty

    def test_unknown_action_is_rejected(self):
        prices = _panel_with_defects()
        with pytest.raises(ValueError, match="discontinuity_action"):
            get_clean_universe(prices, discontinuity_action="repair_somehow")

    def test_verbose_prints_the_report(self, capsys):
        prices = _panel_with_defects()
        get_clean_universe(prices, verbose=True)
        out = capsys.readouterr().out
        assert "Price discontinuities" in out
        assert "RECYCLED" in out


# ---------------------------------------------------------------------------
# get_constituent_mask
# ---------------------------------------------------------------------------

@pytest.fixture
def hist_constituents():
    rows = [
        ("2020-01-03", "AAA"), ("2020-01-03", "BBB"),
        ("2020-02-07", "BBB"), ("2020-02-07", "CCC"),
    ]
    return pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]),
                         "ticker": [r[1] for r in rows]})


@pytest.fixture(autouse=True)
def _reset_stale_warnings():
    constituents_mod._stale_snapshot_warned.clear()
    yield
    constituents_mod._stale_snapshot_warned.clear()


class TestGetConstituentMask:
    universe = pd.Index(["AAA", "BBB", "CCC"])

    def test_uses_most_recent_snapshot_at_or_before_date(self, hist_constituents):
        mask = get_constituent_mask(pd.Timestamp("2020-01-10"), self.universe,
                                    hist_constituents)
        np.testing.assert_array_equal(mask, [True, True, False])

    def test_membership_changes_over_time(self, hist_constituents):
        mask = get_constituent_mask(pd.Timestamp("2020-02-14"), self.universe,
                                    hist_constituents)
        # AAA dropped out, CCC joined
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_snapshot_date_itself_is_included(self, hist_constituents):
        mask = get_constituent_mask(pd.Timestamp("2020-02-07"), self.universe,
                                    hist_constituents)
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_before_first_snapshot_is_all_true(self, hist_constituents):
        mask = get_constituent_mask(pd.Timestamp("2019-06-01"), self.universe,
                                    hist_constituents)
        assert mask.all()

    def test_none_hist_is_all_true(self):
        mask = get_constituent_mask(pd.Timestamp("2020-01-10"), self.universe, None)
        assert mask.all() and mask.shape == (3,)
        assert mask.dtype == bool

    def test_stale_snapshot_warns_but_uses_it(self, hist_constituents):
        with pytest.warns(UserWarning, match="constituent snapshot"):
            mask = get_constituent_mask(pd.Timestamp("2021-01-01"), self.universe,
                                        hist_constituents)
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_stale_fallback_returns_all_true(self, hist_constituents):
        with pytest.warns(UserWarning, match="Falling back to all-True"):
            mask = get_constituent_mask(pd.Timestamp("2021-01-01"), self.universe,
                                        hist_constituents, stale_action="fallback")
        assert mask.all()

    def test_universe_ticker_not_in_any_snapshot(self, hist_constituents):
        universe = pd.Index(["AAA", "ZZZ"])
        mask = get_constituent_mask(pd.Timestamp("2020-01-10"), universe,
                                    hist_constituents)
        np.testing.assert_array_equal(mask, [True, False])


# ---------------------------------------------------------------------------
# _build_superset_tickers
# ---------------------------------------------------------------------------

class TestBuildSupersetTickers:
    def test_union_sorted(self, hist_constituents):
        out = _build_superset_tickers(["BBB", "ZZZ"], hist_constituents, verbose=False)
        assert out == ["AAA", "BBB", "CCC", "ZZZ"]

    def test_none_hist_returns_current_sorted(self):
        out = _build_superset_tickers(["ZZZ", "AAA"], None, verbose=False)
        assert out == ["AAA", "ZZZ"]

    def test_deduplicates(self, hist_constituents):
        out = _build_superset_tickers(["AAA", "AAA", "BBB"], hist_constituents,
                                      verbose=False)
        assert out == ["AAA", "BBB", "CCC"]


# ---------------------------------------------------------------------------
# merge_price_sources
# ---------------------------------------------------------------------------

class TestMergePriceSources:
    def test_overlay_wins_where_present(self):
        idx = pd.date_range("2020-01-01", periods=4, freq="D")
        base = pd.DataFrame({"AAA": [1.0, 2.0, 3.0, 4.0]}, index=idx)
        overlay = pd.DataFrame({"AAA": [30.0, 40.0]}, index=idx[2:])
        out = merge_price_sources(base, overlay)
        np.testing.assert_allclose(out["AAA"].values, [1.0, 2.0, 30.0, 40.0])

    def test_base_fills_overlay_nan_gaps(self):
        idx = pd.date_range("2020-01-01", periods=4, freq="D")
        base = pd.DataFrame({"AAA": [1.0, 2.0, 3.0, 4.0]}, index=idx)
        overlay = pd.DataFrame({"AAA": [np.nan, 20.0, np.nan, 40.0]}, index=idx)
        out = merge_price_sources(base, overlay)
        np.testing.assert_allclose(out["AAA"].values, [1.0, 20.0, 3.0, 40.0])

    def test_column_union(self):
        idx = pd.date_range("2020-01-01", periods=3, freq="D")
        base = pd.DataFrame({"AAA": [1.0, 2.0, 3.0]}, index=idx)
        overlay = pd.DataFrame({"BBB": [10.0, 20.0, 30.0]}, index=idx)
        out = merge_price_sources(base, overlay)
        assert list(out.columns) == ["AAA", "BBB"]
        np.testing.assert_allclose(out["AAA"].values, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out["BBB"].values, [10.0, 20.0, 30.0])

    def test_index_comes_from_base(self):
        base = pd.DataFrame({"AAA": [1.0, 2.0]},
                            index=pd.date_range("2020-01-01", periods=2, freq="D"))
        overlay = pd.DataFrame({"AAA": [9.0, 9.0]},
                               index=pd.date_range("2020-01-02", periods=2, freq="D"))
        out = merge_price_sources(base, overlay)
        assert list(out.index) == list(base.index)
        np.testing.assert_allclose(out["AAA"].values, [1.0, 9.0])

    def test_empty_inputs(self):
        idx = pd.date_range("2020-01-01", periods=2, freq="D")
        base = pd.DataFrame({"AAA": [1.0, 2.0]}, index=idx)
        pd.testing.assert_frame_equal(merge_price_sources(base, pd.DataFrame()), base)
        pd.testing.assert_frame_equal(merge_price_sources(pd.DataFrame(), base), base)

    def test_base_unmodified(self):
        idx = pd.date_range("2020-01-01", periods=2, freq="D")
        base = pd.DataFrame({"AAA": [1.0, 2.0]}, index=idx)
        before = base.copy()
        merge_price_sources(base, pd.DataFrame({"AAA": [9.0, 9.0]}, index=idx))
        pd.testing.assert_frame_equal(base, before)


# ---------------------------------------------------------------------------
# price_adjustment_report / apply_price_rescales
# ---------------------------------------------------------------------------

def _cached_panel(n=10, level=100.0):
    idx = pd.bdate_range("2026-03-02", periods=n)
    return pd.DataFrame({"AAA": level + np.arange(n, dtype=float),
                         "BBB": 50.0 + np.arange(n, dtype=float)}, index=idx)


class TestPriceAdjustmentReport:
    def test_identical_overlap_reports_nothing(self):
        cached = _cached_panel()
        fresh = cached.iloc[5:] * 1.0
        assert price_adjustment_report(cached, fresh).empty

    def test_constant_factor_is_a_rescale(self):
        cached = _cached_panel()
        fresh = cached.iloc[5:].copy()
        fresh["AAA"] = fresh["AAA"] / 25.0          # a 25:1 split
        report = price_adjustment_report(cached, fresh)

        assert list(report.index) == ["AAA"]
        assert report.loc["AAA", "action"] == "rescale"
        assert report.loc["AAA", "factor"] == pytest.approx(1 / 25)
        assert report.loc["AAA", "n_overlap"] == 5
        assert report.loc["AAA", "through"] == cached.index[-1]

    def test_dividend_sized_factor_is_caught_too(self):
        cached = _cached_panel()
        fresh = cached.iloc[5:].copy()
        fresh["BBB"] = fresh["BBB"] * 0.994         # one ex-dividend
        report = price_adjustment_report(cached, fresh)
        assert list(report.index) == ["BBB"]
        assert report.loc["BBB", "action"] == "rescale"
        assert report.loc["BBB", "factor"] == pytest.approx(0.994)

    def test_inconsistent_ratio_asks_for_a_redownload(self):
        """The action fell *inside* the cache: no one factor repairs it."""
        cached = _cached_panel()
        fresh = cached.iloc[5:].copy()
        fresh.iloc[:2, fresh.columns.get_loc("AAA")] /= 25.0
        report = price_adjustment_report(cached, fresh)
        assert report.loc["AAA", "action"] == "redownload"

    def test_too_few_comparable_days_is_reported_not_repaired(self):
        cached = _cached_panel()
        fresh = cached.iloc[-2:].copy() / 25.0
        report = price_adjustment_report(cached, fresh)
        assert set(report["action"]) == {"insufficient_overlap"}

    def test_no_overlap_and_empty_frames(self):
        cached = _cached_panel()
        later = cached.copy()
        later.index = later.index + pd.Timedelta(days=365)
        assert price_adjustment_report(cached, later / 25.0).empty
        assert price_adjustment_report(cached, pd.DataFrame()).empty
        assert price_adjustment_report(pd.DataFrame(), cached).empty

    def test_rescale_is_applied_to_the_whole_column_and_copies(self):
        cached = _cached_panel()
        before = cached.copy()
        fresh = cached.iloc[5:].copy()
        fresh["AAA"] = fresh["AAA"] / 25.0
        out = apply_price_rescales(cached, price_adjustment_report(cached, fresh))

        np.testing.assert_allclose(out["AAA"].values, before["AAA"].values / 25.0)
        np.testing.assert_allclose(out["BBB"].values, before["BBB"].values)
        pd.testing.assert_frame_equal(cached, before)

    def test_only_rescale_rows_touch_the_frame(self):
        cached = _cached_panel()
        fresh = cached.iloc[5:].copy()
        fresh.iloc[:2, fresh.columns.get_loc("AAA")] /= 25.0
        out = apply_price_rescales(cached, price_adjustment_report(cached, fresh))
        pd.testing.assert_frame_equal(out, cached)


# ---------------------------------------------------------------------------
# DataConfig.fred_series
# ---------------------------------------------------------------------------

class TestFredSeriesConfig:
    # FRED id -> panel column, for the Cboe implied-vol block added for the
    # risk side (per-factor VIX gammas, sector implied-vol regressors).
    # (EVZCLS/evz belongs to this block but is discontinued — see config.py.)
    IMPLIED_VOL = {
        "VXNCLS": "vxn",
        "RVXCLS": "rvx",
        "VXVCLS": "vix3m",
        "GVZCLS": "gvz",
    }

    def test_implied_vol_series_present(self):
        series = DataConfig().fred_series
        for series_id, name in self.IMPLIED_VOL.items():
            assert series.get(series_id) == name

    def test_column_names_are_unique(self):
        names = list(DataConfig().fred_series.values())
        assert len(names) == len(set(names))

    def test_implied_vol_series_are_not_alpha_columns(self):
        """They are risk-side regressors; the alpha estimators must not see them."""
        from pipeline.returns import DEFAULT_MACRO_COLS

        for name in self.IMPLIED_VOL.values():
            assert name not in DEFAULT_MACRO_COLS


# ---------------------------------------------------------------------------
# download_macro — retry, validation, health
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._json


class TestDownloadMacro:
    def test_retries_after_429_then_succeeds(self, monkeypatch):
        calls = {"n": 0}

        def fake_get(url, params=None, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResponse(status_code=429)
            return _FakeResponse(json_data={"observations": [
                {"date": "2020-01-01", "value": "1.23"},
                {"date": "2020-01-02", "value": "1.25"},
            ]})

        monkeypatch.setattr(macro_mod.requests, "get", fake_get)
        monkeypatch.setattr(macro_mod.time, "sleep", lambda s: None)

        macro = macro_mod.download_macro({"AAA": "series_a"}, "2020-01-01", "fake_key")

        assert calls["n"] == 2
        assert list(macro["series_a"].values) == [1.23, 1.25]

    def test_series_always_fails_warns_and_leaves_others_intact(self, monkeypatch):
        def fake_get(url, params=None, timeout=None):
            if params["series_id"] == "BAD":
                return _FakeResponse(status_code=500)
            return _FakeResponse(json_data={"observations": [
                {"date": "2020-01-01", "value": "1.0"},
            ]})

        monkeypatch.setattr(macro_mod.requests, "get", fake_get)
        monkeypatch.setattr(macro_mod.time, "sleep", lambda s: None)

        # two warnings: the per-series retry warning (names the FRED id) and
        # the post-assembly all-null warning (names the column). Both say
        # "no observations"; matching both keeps pytest from re-emitting one.
        with pytest.warns(UserWarning, match="no observations") as rec:
            macro = macro_mod.download_macro(
                {"BAD": "bad_series", "OK": "ok_series"}, "2020-01-01", "fake_key")

        messages = [str(w.message) for w in rec]
        assert any("BAD" in m for m in messages)
        assert any("bad_series" in m for m in messages)
        assert "ok_series" in macro.columns
        assert macro["ok_series"].notna().all()
        assert macro["bad_series"].isna().all()
        assert macro["bad_series"].dtype == float

    def test_macro_health_flags_all_null_and_stale(self):
        idx = pd.date_range("2024-01-01", periods=200, freq="D")
        macro = pd.DataFrame({
            "fresh": np.linspace(1, 2, len(idx)),
            "stale": [1.0] * 50 + [np.nan] * (len(idx) - 50),
            "dead": [np.nan] * len(idx),
        }, index=idx)

        health = macro_health(macro, stale_after_days=90)

        assert not health.loc["fresh", "all_null"]
        assert not health.loc["fresh", "stale"]
        assert health.loc["dead", "all_null"]
        assert not health.loc["stale", "all_null"]
        assert health.loc["stale", "stale"]


# ---------------------------------------------------------------------------
# update_data — new-ticker backfill
# ---------------------------------------------------------------------------

EXISTING = ["OLD1", "OLD2"]
NEW_TICKER = "NEW1"


def _seed_output_dir(tmp_path, last_date):
    """Write a minimal parquet store and return (output_dir, prices)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    idx = pd.bdate_range(end=last_date, periods=30)
    prices = pd.DataFrame(
        {t: np.linspace(100.0, 130.0, len(idx)) + i for i, t in enumerate(EXISTING)},
        index=idx)
    prices.index.name = "Date"
    prices.to_parquet(data_dir / "prices.parquet")
    daily, weekly = compute_returns(prices)
    daily.to_parquet(data_dir / "returns_daily.parquet")
    weekly.to_parquet(data_dir / "returns_weekly.parquet")
    pd.DataFrame({"vix": [20.0, 21.0]},
                 index=pd.date_range("2020-01-01", periods=2)).to_parquet(
        data_dir / "macro.parquet")
    pd.DataFrame({"ticker": EXISTING, "name": EXISTING,
                  "sector": ["S"] * 2, "industry": ["I"] * 2}).to_parquet(
        data_dir / "constituents.parquet")
    return tmp_path, prices


def _patch_downloads(monkeypatch, tmp_path, new_rows=None, calls=None):
    """Patch every network call in pipeline.data.store.

    ``new_rows`` is an optional frame of fresh bars for the existing tickers.
    """
    calls = calls if calls is not None else {}

    def fake_sp500():
        calls["sp500"] = calls.get("sp500", 0) + 1
        tickers = EXISTING + [NEW_TICKER]
        return pd.DataFrame({"ticker": tickers, "name": tickers,
                             "sector": ["S"] * 3, "industry": ["I"] * 3})

    def fake_hist(data_dir, verbose=True, max_age_days=30):
        calls["hist"] = calls.get("hist", 0) + 1
        calls["hist_max_age"] = max_age_days
        return None

    def fake_download(cfg, tickers, start, verbose=True):
        calls.setdefault("downloads", []).append((sorted(tickers), start))
        if NEW_TICKER in tickers:
            idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=400)
            return pd.DataFrame({NEW_TICKER: np.linspace(10.0, 50.0, len(idx))},
                                index=idx)
        if new_rows is None:
            return pd.DataFrame()
        return new_rows

    def fake_macro(series_dict, start, api_key):
        calls["macro"] = calls.get("macro", 0) + 1
        return pd.DataFrame({"vix": [20.0, 21.0]},
                            index=pd.date_range("2020-01-01", periods=2))

    def fake_etf(tickers, start, verbose=True):
        calls["etf"] = calls.get("etf", 0) + 1
        return pd.DataFrame()

    def fake_fundamentals(tickers, cache_dir, verbose=True, **kwargs):
        calls["fundamentals"] = calls.get("fundamentals", 0) + 1
        calls["fundamental_tickers"] = sorted(tickers)
        return pd.DataFrame({
            "ticker": EXISTING[:1],
            "filed": [pd.Timestamp("2020-02-01")],
            "shares": [1.0e9],
            "book_equity": [5.0e9],
            "sic": pd.array([3674], dtype="Int64"),
        })

    monkeypatch.setattr(store_mod, "get_sp500_tickers", fake_sp500)
    monkeypatch.setattr(store_mod, "download_historical_constituents", fake_hist)
    monkeypatch.setattr(store_mod, "download_configured_prices", fake_download)
    monkeypatch.setattr(store_mod, "download_macro", fake_macro)
    monkeypatch.setattr(store_mod, "download_etf_prices", fake_etf)
    monkeypatch.setattr(store_mod, "download_fundamentals", fake_fundamentals)
    # A placeholder, not a key: the fake download never sends it, but without
    # one `update_data` skips the macro step (TestUpdateDataWithoutFredKey).
    # Read by DataConfig at construction, so set before the test builds one.
    monkeypatch.setenv("FRED_API_KEY", "placeholder")
    return calls


class TestUpdateDataNewTickers:
    def test_adds_new_ticker_when_prices_are_current(self, tmp_path, monkeypatch):
        """Even with no new bars to fetch, a newly-added constituent backfills."""
        output_dir, prices0 = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=True)

        out = update_data(cfg, output_dir, verbose=False)

        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert NEW_TICKER in on_disk.columns
        assert list(on_disk.columns) == EXISTING + [NEW_TICKER]
        # existing columns untouched, index unchanged
        pd.testing.assert_frame_equal(on_disk[EXISTING], prices0[EXISTING],
                                      check_freq=False)
        assert list(on_disk.index) == list(prices0.index)
        assert on_disk[NEW_TICKER].notna().all()
        # returns parquets were rewritten with the new column
        daily = pd.read_parquet(output_dir / "data" / "returns_daily.parquet")
        weekly = pd.read_parquet(output_dir / "data" / "returns_weekly.parquet")
        assert NEW_TICKER in daily.columns and NEW_TICKER in weekly.columns
        assert NEW_TICKER in out["prices"].columns
        assert NEW_TICKER in out["daily_ret"].columns

    def test_refreshes_constituents_parquet(self, tmp_path, monkeypatch):
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=True)

        out = update_data(cfg, output_dir, verbose=False)

        cons = pd.read_parquet(output_dir / "data" / "constituents.parquet")
        assert list(cons["ticker"]) == EXISTING + [NEW_TICKER]
        assert calls["sp500"] == 1
        # historical constituents refreshed through the 30-day cache gate
        assert calls["hist"] == 1
        assert calls["hist_max_age"] == 30
        assert list(out["constituents"]["ticker"]) == EXISTING + [NEW_TICKER]

    def test_hist_download_skipped_when_flag_off(self, tmp_path, monkeypatch):
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=False)

        update_data(cfg, output_dir, verbose=False)

        assert "hist" not in calls

    def test_appends_rows_and_new_ticker(self, tmp_path, monkeypatch):
        last_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
        output_dir, prices0 = _seed_output_dir(tmp_path, last_date)
        new_idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=3)
        new_rows = pd.DataFrame({t: [200.0, 201.0, 202.0] for t in EXISTING},
                                index=new_idx)
        calls = _patch_downloads(monkeypatch, tmp_path, new_rows=new_rows)
        cfg = DataConfig(use_historical_constituents=True)

        out = update_data(cfg, output_dir, verbose=False)

        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert len(on_disk) == len(prices0) + 3
        assert NEW_TICKER in on_disk.columns
        # old rows for old tickers unchanged
        pd.testing.assert_frame_equal(on_disk.loc[prices0.index, EXISTING],
                                      prices0[EXISTING], check_freq=False)
        np.testing.assert_allclose(on_disk.loc[new_idx, "OLD1"].values,
                                   [200.0, 201.0, 202.0])
        # the new ticker is populated on the appended rows too, because the
        # backfill happens after the append
        assert on_disk.loc[new_idx, NEW_TICKER].notna().all()
        # incremental fetch first, then the new-ticker backfill from start_date
        assert len(calls["downloads"]) == 2
        assert calls["downloads"][0][0] == sorted(EXISTING)
        assert calls["downloads"][1][0] == [NEW_TICKER]
        assert calls["downloads"][1][1] == cfg.start_date
        assert calls["macro"] == 1
        daily = pd.read_parquet(output_dir / "data" / "returns_daily.parquet")
        assert NEW_TICKER in daily.columns
        assert daily.index[-1] == new_idx[-1]
        assert NEW_TICKER in out["universe"]

    def test_no_new_tickers_leaves_prices_alone(self, tmp_path, monkeypatch):
        output_dir, prices0 = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        monkeypatch.setattr(
            store_mod, "get_sp500_tickers",
            lambda: pd.DataFrame({"ticker": EXISTING, "name": EXISTING,
                                  "sector": ["S"] * 2, "industry": ["I"] * 2}))
        cfg = DataConfig(use_historical_constituents=True)

        update_data(cfg, output_dir, verbose=False)

        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        pd.testing.assert_frame_equal(on_disk, prices0, check_freq=False)
        assert "downloads" not in calls

    def test_missing_prices_falls_back_to_collect(self, tmp_path, monkeypatch):
        sentinel = {"called": False}

        def fake_collect(cfg, output_dir, verbose=True):
            sentinel["called"] = True
            return {}

        monkeypatch.setattr(store_mod, "collect_data", fake_collect)
        (tmp_path / "data").mkdir()
        assert update_data(DataConfig(), tmp_path, verbose=False) == {}
        assert sentinel["called"]


# ---------------------------------------------------------------------------
# Partial vendor days: the per-day coverage rule
# ---------------------------------------------------------------------------

def _panel_with_partial_days(n_days=40, n_tickers=10):
    """A full panel with two partial days: 3 of 10 priced mid-way, 1 of 10 at the end."""
    idx = pd.bdate_range("2026-01-05", periods=n_days)
    prices = pd.DataFrame(
        {f"T{i}": np.linspace(50.0, 60.0, n_days) + i for i in range(n_tickers)},
        index=idx)
    prices.index.name = "Date"
    prices.iloc[25, 3:] = np.nan          # 3 of 10 priced
    prices.iloc[-1, 1:] = np.nan          # a lone print on the last row
    return prices


class TestThinPriceDays:
    def test_partial_days_are_found_with_their_counts(self):
        prices = _panel_with_partial_days()
        report = thin_price_days(prices)
        assert list(report.index) == [prices.index[25], prices.index[-1]]
        assert list(report["count"]) == [3, 1]
        assert list(report["reference"]) == [10.0, 10.0]

    def test_a_few_missing_names_are_not_a_partial_day(self):
        prices = _panel_with_partial_days()
        prices.iloc[10, :4] = np.nan      # 6 of 10: above half
        assert prices.index[10] not in thin_price_days(prices).index

    def test_threshold_and_off_switch(self):
        prices = _panel_with_partial_days()
        assert len(thin_price_days(prices, min_coverage=0.2)) == 1   # only 1 < 2
        assert thin_price_days(prices, min_coverage=None).empty

    def test_drop_removes_the_rows_and_nothing_else(self):
        prices = _panel_with_partial_days()
        kept, report = drop_thin_price_days(prices)
        assert len(kept) == len(prices) - 2
        assert kept.index.intersection(report.index).empty
        pd.testing.assert_frame_equal(kept, prices.drop(index=report.index))

    def test_a_partial_day_does_not_vote_for_itself(self):
        """The reference is the days before: a panel's first row is never judged."""
        prices = _panel_with_partial_days()
        prices.iloc[0, 1:] = np.nan
        assert prices.index[0] not in thin_price_days(prices).index


def _seed_store_with_partial_days(tmp_path):
    """A cached store whose price panel carries the two partial days above."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    prices = _panel_with_partial_days()
    prices.to_parquet(data_dir / "prices.parquet")
    daily, weekly = compute_returns(prices)
    daily.to_parquet(data_dir / "returns_daily.parquet")
    weekly.to_parquet(data_dir / "returns_weekly.parquet")
    pd.DataFrame({"vix": [20.0, 21.0]},
                 index=pd.date_range("2020-01-01", periods=2)).to_parquet(
        data_dir / "macro.parquet")
    tickers = list(prices.columns)
    pd.DataFrame({"ticker": tickers, "name": tickers, "sector": ["S"] * len(tickers),
                  "industry": ["I"] * len(tickers)}).to_parquet(
        data_dir / "constituents.parquet")
    return tmp_path, prices


class TestPartialDaysInTheStore:
    def test_load_repairs_the_cached_panel_once(self, tmp_path, capsys):
        output_dir, prices = _seed_store_with_partial_days(tmp_path)
        cfg = DataConfig()

        data = load_data(output_dir, cfg)

        expected = prices.drop(index=[prices.index[25], prices.index[-1]])
        assert list(data["prices"].index) == list(expected.index)
        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert list(on_disk.index) == list(expected.index)
        daily = pd.read_parquet(output_dir / "data" / "returns_daily.parquet")
        assert prices.index[25] not in daily.index
        assert daily.index[-1] == expected.index[-1]
        out = capsys.readouterr().out
        assert "Dropped 2 partial vendor day(s)" in out
        assert f"{prices.index[25].date()} (3 of 10)" in out

        load_data(output_dir, cfg)       # already repaired: nothing to say
        assert "partial vendor day" not in capsys.readouterr().out

    def test_off_switch_keeps_the_cache(self, tmp_path):
        output_dir, prices = _seed_store_with_partial_days(tmp_path)
        data = load_data(output_dir, DataConfig(min_day_coverage=None))
        assert len(data["prices"]) == len(prices)

    def test_update_drops_a_partial_new_day_and_asks_for_it_again(
            self, tmp_path, monkeypatch):
        """A day served with too few prices is not appended; the next update gets it."""
        last_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
        output_dir, prices0 = _seed_output_dir(tmp_path, last_date)
        calls = _patch_downloads(monkeypatch, tmp_path)
        monkeypatch.setattr(
            store_mod, "get_sp500_tickers",
            lambda: pd.DataFrame({"ticker": EXISTING, "name": EXISTING,
                                  "sector": ["S"] * 2, "industry": ["I"] * 2}))
        new_idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=3)
        full = pd.DataFrame({t: [200.0, 201.0, 202.0] for t in EXISTING}, index=new_idx)
        served = {"bars": full.copy()}
        served["bars"].iloc[2] = np.nan   # the vendor has nothing yet for the last day

        def fake_download(cfg, tickers, start, verbose=True):
            calls.setdefault("starts", []).append(pd.Timestamp(start))
            cached = pd.read_parquet(output_dir / "data" / "prices.parquet")
            return pd.concat([cached.loc[pd.Timestamp(start):], served["bars"]])

        monkeypatch.setattr(store_mod, "download_configured_prices", fake_download)
        cfg = DataConfig(use_historical_constituents=False, max_discontinuities=None)

        update_data(cfg, output_dir, verbose=False)
        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert on_disk.index[-1] == new_idx[1]

        served["bars"] = full                # the vendor catches up
        update_data(cfg, output_dir, verbose=False)
        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert on_disk.index[-1] == new_idx[2]
        np.testing.assert_allclose(on_disk.loc[new_idx[2], EXISTING].values, 202.0)


# ---------------------------------------------------------------------------
# update_data — vendor re-adjustment over the download overlap
# ---------------------------------------------------------------------------

def _readjustment_setup(tmp_path, monkeypatch, responder, calls=None):
    """Seed a stale store whose price download is ``responder``.

    ``responder(tickers, start)`` stands in for the vendor: the update path
    calls it once for the overlapping window and again, per ticker, for any
    full re-download. Membership is frozen at the cached tickers so nothing
    but the adjustment logic moves.
    """
    last_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
    output_dir, prices0 = _seed_output_dir(tmp_path, last_date)
    calls = _patch_downloads(monkeypatch, tmp_path, calls=calls)
    monkeypatch.setattr(
        store_mod, "get_sp500_tickers",
        lambda: pd.DataFrame({"ticker": EXISTING, "name": EXISTING,
                              "sector": ["S"] * 2, "industry": ["I"] * 2}))

    def fake_download(cfg, tickers, start, verbose=True):
        calls.setdefault("downloads", []).append((sorted(tickers), start))
        return responder(list(tickers), start)

    monkeypatch.setattr(store_mod, "download_configured_prices", fake_download)
    cfg = DataConfig(use_historical_constituents=False, max_discontinuities=None)
    return output_dir, prices0, cfg, calls


def _new_rows(prices0, scale=1.0, n=3):
    """``n`` fresh bars after the cached history, at ``scale`` of its level."""
    idx = pd.bdate_range(start=prices0.index[-1] + pd.Timedelta(days=1), periods=n)
    last = prices0.iloc[-1]
    return pd.DataFrame({t: [float(last[t]) * scale] * n for t in prices0.columns},
                        index=idx)


class TestUpdateDataReadjustment:
    def test_unchanged_overlap_appends_as_before(self, tmp_path, monkeypatch):
        def responder(tickers, start):
            return pd.concat([prices0.loc[pd.Timestamp(start):],
                              _new_rows(prices0)])

        output_dir, prices0, cfg, calls = _readjustment_setup(
            tmp_path, monkeypatch, lambda t, s: responder(t, s))

        out = update_data(cfg, output_dir, verbose=False)

        assert out["price_adjustments"].empty
        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        pd.testing.assert_frame_equal(on_disk.loc[prices0.index], prices0,
                                      check_freq=False)
        assert len(on_disk) == len(prices0) + 3
        # one download only: the overlap window, no full re-download
        assert len(calls["downloads"]) == 1

    def test_constant_factor_rescales_the_cached_history(self, tmp_path, monkeypatch):
        """A 25:1 split after the cache was built — BKNG's defect, in miniature."""
        def responder(tickers, start):
            fresh = prices0.loc[pd.Timestamp(start):].copy()
            fresh["OLD1"] = fresh["OLD1"] / 25.0
            return pd.concat([fresh, _new_rows(prices0)
                              .assign(OLD1=float(prices0["OLD1"].iloc[-1]) / 25.0)])

        output_dir, prices0, cfg, calls = _readjustment_setup(
            tmp_path, monkeypatch, lambda t, s: responder(t, s))

        out = update_data(cfg, output_dir, verbose=False)

        report = out["price_adjustments"]
        assert list(report.index) == ["OLD1"]
        assert report.loc["OLD1", "action"] == "rescaled"
        assert report.loc["OLD1", "factor"] == pytest.approx(1 / 25)

        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        np.testing.assert_allclose(on_disk.loc[prices0.index, "OLD1"].values,
                                   prices0["OLD1"].values / 25.0)
        np.testing.assert_allclose(on_disk.loc[prices0.index, "OLD2"].values,
                                   prices0["OLD2"].values)
        # and the step across the split date is gone from the returns
        daily = pd.read_parquet(output_dir / "data" / "returns_daily.parquet")
        assert daily["OLD1"].abs().max() < 0.1
        assert len(calls["downloads"]) == 1

    def test_inconsistent_overlap_redownloads_the_column(self, tmp_path, monkeypatch):
        """Two scales already inside the cache: only a full history repairs it."""
        full_history = {}

        def responder(tickers, start):
            if tickers == ["OLD1"]:                 # the full re-download
                idx = prices0.index.union(_new_rows(prices0).index)
                frame = pd.DataFrame({"OLD1": np.linspace(7.0, 8.0, len(idx))},
                                     index=idx)
                full_history["frame"] = frame
                return frame
            fresh = prices0.loc[pd.Timestamp(start):].copy()
            # only the *second half* of the overlap was re-adjusted
            fresh.iloc[: len(fresh) // 2, fresh.columns.get_loc("OLD1")] /= 25.0
            return pd.concat([fresh, _new_rows(prices0)])

        output_dir, prices0, cfg, calls = _readjustment_setup(
            tmp_path, monkeypatch, lambda t, s: responder(t, s))

        with pytest.warns(UserWarning, match="two adjustment scales"):
            out = update_data(cfg, output_dir, verbose=False)

        report = out["price_adjustments"]
        assert report.loc["OLD1", "action"] == "redownloaded"
        assert calls["downloads"][-1] == (["OLD1"], cfg.start_date)

        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        np.testing.assert_allclose(
            on_disk.loc[prices0.index, "OLD1"].values,
            full_history["frame"].loc[prices0.index, "OLD1"].values)
        np.testing.assert_allclose(on_disk.loc[prices0.index, "OLD2"].values,
                                   prices0["OLD2"].values)

    def test_the_overlap_is_downloaded_from_before_the_last_cached_date(
            self, tmp_path, monkeypatch):
        output_dir, prices0, cfg, calls = _readjustment_setup(
            tmp_path, monkeypatch,
            lambda tickers, start: pd.concat([prices0.loc[pd.Timestamp(start):],
                                              _new_rows(prices0)]))

        update_data(cfg, output_dir, verbose=False)

        start = pd.Timestamp(calls["downloads"][0][1])
        assert start < prices0.index[-1]
        assert start == prices0.index[-min(store_mod.PRICE_OVERLAP_DAYS,
                                           len(prices0))]


# ---------------------------------------------------------------------------
# load_data — benchmark files
# ---------------------------------------------------------------------------

class TestUpdateDataFundamentals:
    """The EDGAR slice is written and loaded like every other parquet."""

    def test_update_writes_the_parquet_and_returns_it(self, tmp_path, monkeypatch):
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=True)

        out = update_data(cfg, output_dir, verbose=False)

        on_disk = pd.read_parquet(output_dir / "data" / "fundamentals.parquet")
        assert list(on_disk.columns) == ["ticker", "filed", "shares",
                                         "book_equity", "sic"]
        assert calls["fundamentals"] == 1
        pd.testing.assert_frame_equal(out["fundamentals"], on_disk)

    def test_it_is_asked_for_the_superset_not_just_the_priced_tickers(
            self, tmp_path, monkeypatch):
        """A name that has left the index keeps the fundamentals it had."""
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=True)

        update_data(cfg, output_dir, verbose=False)

        assert calls["fundamental_tickers"] == sorted(EXISTING + [NEW_TICKER])

    def test_edgar_windows_use_the_panel_spelling(self, tmp_path, monkeypatch):
        """``BRKB`` in the history is ``BRK-B``: one ticker with the full window.

        Built from the raw history the window would be the last snapshot only,
        and the frame would be keyed ``BRKB``, a symbol the price panel lacks.
        """
        seen = {}

        def fake_fundamentals(tickers, cache_dir, verbose=True, windows=None,
                              names=None, **kwargs):
            seen.update(tickers=sorted(tickers), windows=windows, names=names)
            return pd.DataFrame(columns=fundamentals_module.COLUMNS)

        monkeypatch.setattr(store_mod, "download_fundamentals", fake_fundamentals)
        dates = pd.to_datetime(["2010-02-26", "2018-06-29", "2026-09-24"])
        hist = pd.DataFrame({"date": dates, "ticker": ["BRKB", "BRKB", "BRK-B"]})
        current = pd.DataFrame({"ticker": ["BRK-B"], "name": ["Berkshire Hathaway"]})
        (tmp_path / "data").mkdir()

        store_mod._refresh_fundamentals(
            DataConfig(), ["BRKB", "BRK-B"], tmp_path, verbose=False,
            hist_constituents=hist, constituents=current)

        assert seen["tickers"] == ["BRK-B"]
        first_in, last_in = seen["windows"]["BRK-B"]
        assert list(seen["windows"]) == ["BRK-B"]
        assert first_in == dates[0]
        assert pd.isna(last_in)                  # still in the index: open
        assert seen["names"] == {"BRK-B": "Berkshire Hathaway"}

    def test_a_symbol_relabelled_on_every_row_gets_no_filings_of_its_own(
            self, tmp_path, monkeypatch):
        """ANTM is ELV on every row (``config.SYMBOL_MOVES``): only ELV is asked for,
        with ANTM's window. IR keeps rows after its move, so it is still asked for."""
        seen = {}

        def fake_fundamentals(tickers, cache_dir, verbose=True, windows=None,
                              names=None, **kwargs):
            seen.update(tickers=sorted(tickers), windows=windows)
            return pd.DataFrame(columns=fundamentals_module.COLUMNS)

        monkeypatch.setattr(store_mod, "download_fundamentals", fake_fundamentals)
        dates = pd.to_datetime(["2012-06-29", "2019-06-28", "2022-06-30", "2026-09-24"])
        hist = pd.DataFrame({"date": dates, "ticker": ["ANTM", "IR", "ELV", "IR"]})
        (tmp_path / "data").mkdir()

        store_mod._refresh_fundamentals(
            DataConfig(), ["ANTM", "ELV", "IR"], tmp_path, verbose=False,
            hist_constituents=hist, constituents=None)

        assert seen["tickers"] == ["ELV", "IR"]
        assert seen["windows"]["ELV"][0] == dates[0]

    def test_the_flag_turns_it_off_without_touching_the_cache(
            self, tmp_path, monkeypatch):
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        calls = _patch_downloads(monkeypatch, tmp_path)
        cfg = DataConfig(use_historical_constituents=True, fundamentals=False)

        out = update_data(cfg, output_dir, verbose=False)

        assert "fundamentals" not in calls
        assert not (output_dir / "data" / "fundamentals.parquet").exists()
        assert out["fundamentals"].empty

    def test_load_data_without_the_file_gives_an_empty_frame(self, tmp_path,
                                                             monkeypatch):
        """Every installation from before 2026-09-20 looks like this."""
        output_dir, _ = _seed_output_dir(tmp_path, pd.Timestamp.now().normalize())
        cfg = DataConfig()

        out = load_data(output_dir, cfg)

        assert out["fundamentals"].empty
        assert list(out["fundamentals"].columns) == fundamentals_module.COLUMNS


class TestUpdateDataMacroFallback:
    def test_keeps_cached_column_when_fresh_download_is_null(self, tmp_path, monkeypatch):
        # prices must be stale so update_data takes the full path (which is
        # the only one that re-downloads macro)
        last_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
        output_dir, _ = _seed_output_dir(tmp_path, last_date)
        data_dir = output_dir / "data"
        cached_idx = pd.date_range("2020-01-01", periods=5)
        pd.DataFrame({
            "vix": [20.0, 21.0, 22.0, 23.0, 24.0],
            "treasury_3m": [1.0, 1.1, 1.2, 1.3, 1.4],
        }, index=cached_idx).to_parquet(data_dir / "macro.parquet")

        new_idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=3)
        new_rows = pd.DataFrame({t: [200.0, 201.0, 202.0] for t in EXISTING},
                                index=new_idx)
        calls = _patch_downloads(monkeypatch, tmp_path, new_rows=new_rows)

        def fake_macro(series_dict, start, api_key):
            calls["macro"] = calls.get("macro", 0) + 1
            idx = pd.date_range("2020-01-01", periods=5)
            return pd.DataFrame({
                "vix": [25.0, 26.0, 27.0, 28.0, 29.0],
                "treasury_3m": [np.nan] * 5,
            }, index=idx)

        monkeypatch.setattr(store_mod, "download_macro", fake_macro)
        cfg = DataConfig(use_historical_constituents=True)

        with pytest.warns(UserWarning, match="treasury_3m"):
            out = update_data(cfg, output_dir, verbose=False)

        on_disk = pd.read_parquet(data_dir / "macro.parquet")
        np.testing.assert_allclose(on_disk["treasury_3m"].values,
                                   [1.0, 1.1, 1.2, 1.3, 1.4])
        np.testing.assert_allclose(on_disk["vix"].values,
                                   [25.0, 26.0, 27.0, 28.0, 29.0])
        assert "treasury_3m" in out["macro"].columns


class TestMacroFallbackTruncatedHistory:
    """FRED can stop serving old history (the ICE BofA OAS series were cut to a
    rolling three-year window in 2026-09). The cached file must fill it back."""

    def test_cached_history_survives_truncated_download(self, tmp_path):
        macro_path = tmp_path / "macro.parquet"
        cached_idx = pd.date_range("2020-01-01", periods=60)
        hy_cached = np.linspace(5.0, 6.0, 60)
        vix_cached = np.linspace(20.0, 30.0, 60)
        pd.DataFrame({"hy_oas": hy_cached, "vix": vix_cached, "ted_spread": 0.3},
                     index=cached_idx).to_parquet(macro_path)

        # Fresh download: hy_oas only for the last two dates (truncated window),
        # vix complete except one value FRED now reports missing, ted_spread gone.
        hy_fresh = np.full(60, np.nan); hy_fresh[-2:] = [7.0, 7.1]
        vix_fresh = vix_cached + 1.0; vix_fresh[10] = np.nan
        fresh = pd.DataFrame({"hy_oas": hy_fresh, "vix": vix_fresh}, index=cached_idx)

        with pytest.warns(UserWarning, match="truncated"):
            merged = store_mod._apply_macro_fallback(fresh, macro_path)

        expected_hy = hy_cached.copy(); expected_hy[-2:] = [7.0, 7.1]
        expected_vix = vix_fresh.copy(); expected_vix[10] = vix_cached[10]
        np.testing.assert_allclose(merged["hy_oas"].values, expected_hy)
        np.testing.assert_allclose(merged["vix"].values, expected_vix)
        assert list(merged.columns) == ["hy_oas", "vix"]

    def test_no_cache_is_a_no_op(self, tmp_path):
        fresh = pd.DataFrame({"vix": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
        out = store_mod._apply_macro_fallback(fresh, tmp_path / "missing.parquet")
        pd.testing.assert_frame_equal(out, fresh)


class TestLoadDataBenchmarks:
    """The benchmark parquets are optional; load_data must work either way."""

    def _seed_benchmarks(self, tmp_path):
        idx = pd.bdate_range("2020-01-01", periods=40)
        prices = pd.DataFrame({"SPY": np.linspace(300.0, 340.0, len(idx)),
                               "QQQ": np.linspace(200.0, 260.0, len(idx))}, index=idx)
        daily, weekly = compute_returns(prices)
        data_dir = tmp_path / "data"
        prices.to_parquet(data_dir / "benchmark_prices.parquet")
        daily.to_parquet(data_dir / "benchmark_returns_daily.parquet")
        weekly.to_parquet(data_dir / "benchmark_returns_weekly.parquet")
        return prices, daily, weekly

    def test_round_trip(self, tmp_path):
        _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        prices, daily, weekly = self._seed_benchmarks(tmp_path)

        data = load_data(tmp_path, DataConfig())
        # freq is not preserved through parquet; the values are what matter.
        pd.testing.assert_frame_equal(data["benchmark_prices"], prices, check_freq=False)
        pd.testing.assert_frame_equal(data["benchmark_daily_ret"], daily, check_freq=False)
        pd.testing.assert_frame_equal(data["benchmark_weekly_ret"], weekly,
                                      check_freq=False)

    def test_absent_files_give_empty_frames(self, tmp_path):
        _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        data = load_data(tmp_path, DataConfig())
        for key in ("benchmark_prices", "benchmark_daily_ret", "benchmark_weekly_ret"):
            assert data[key].empty

    def test_benchmarks_stay_out_of_the_etf_factor_block(self, tmp_path):
        """FWL turns every etf_weekly_ret column into a factor — SPY as a
        benchmark must not add one."""
        _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        self._seed_benchmarks(tmp_path)
        data = load_data(tmp_path, DataConfig())
        assert data["etf_weekly_ret"].empty


# ---------------------------------------------------------------------------
# Ticker changes, the membership history's tail, and the last price date
# ---------------------------------------------------------------------------

class TestTickerRenames:
    """``config.TICKER_RENAMES``: one column per company across a ticker change."""

    RENAMES = {"OLD": "NEW"}

    def _frame(self, with_new):
        idx = pd.bdate_range("2024-01-01", periods=6)
        frame = pd.DataFrame({"A": np.arange(6.0),
                              "OLD": [1., 2., 3., np.nan, np.nan, np.nan]}, index=idx)
        if with_new:
            frame["NEW"] = [np.nan, np.nan, np.nan, 4., 5., 6.]
        return frame

    def test_old_history_fills_the_new_column(self):
        out = splice_renamed_columns(self._frame(with_new=True), self.RENAMES)
        assert list(out.columns) == ["A", "NEW"]
        assert list(out["NEW"]) == [1., 2., 3., 4., 5., 6.]

    def test_the_new_column_wins_where_both_have_a_value(self):
        frame = self._frame(with_new=True)
        frame.loc[frame.index[2], "NEW"] = 30.
        assert splice_renamed_columns(frame, self.RENAMES)["NEW"].iloc[2] == 30.

    def test_without_the_new_column_it_is_a_rename(self):
        frame = self._frame(with_new=False)
        out = splice_renamed_columns(frame, self.RENAMES)
        assert list(out.columns) == ["A", "NEW"]
        pd.testing.assert_series_equal(out["NEW"], frame["OLD"], check_names=False)

    def test_spliced_returns_match_the_spliced_price_history(self):
        """OLD at 100, then NEW at 110 and 121: the 10% across the change is kept (audit R03)."""
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        prices = pd.DataFrame({"A": [1., 1., 1.], "OLD": [100., np.nan, np.nan],
                               "NEW": [np.nan, 110., 121.]}, index=dates)
        daily, weekly = compute_returns(prices)
        spliced, daily, weekly = splice_renamed_panels(prices, daily, weekly, self.RENAMES)
        expected_daily, expected_weekly = compute_returns(spliced)
        assert "OLD" not in daily.columns and "OLD" not in weekly.columns
        assert daily.loc[dates[1], "NEW"] == pytest.approx(.1)
        pd.testing.assert_frame_equal(daily[expected_daily.columns], expected_daily)
        pd.testing.assert_frame_equal(weekly[expected_weekly.columns], expected_weekly)

    def test_panels_without_a_rename_pass_through(self):
        prices = self._frame(with_new=False).drop(columns="OLD")
        daily, weekly = compute_returns(prices)
        out = splice_renamed_panels(prices, daily, weekly, self.RENAMES)
        assert out[1] is daily and out[2] is weekly

    def test_membership_tables_are_mapped_and_deduplicated(self):
        date = pd.Timestamp("2024-01-05")
        hist = pd.DataFrame({"date": [date] * 3, "ticker": ["A", "OLD", "NEW"]})
        out = rename_tickers(hist, self.RENAMES)
        assert sorted(out["ticker"]) == ["A", "NEW"]
        current = pd.DataFrame({"ticker": ["OLD", "A"], "sector": ["F", "T"]})
        assert list(rename_tickers(current, self.RENAMES)["ticker"]) == ["NEW", "A"]
        assert rename_tickers(None, self.RENAMES) is None

    def test_load_data_splices_the_configured_renames(self, tmp_path, monkeypatch):
        monkeypatch.setattr(universe_mod, "TICKER_RENAMES", {"OLD1": "NEWNAME"})
        _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        data = load_data(tmp_path, DataConfig())
        assert "OLD1" not in data["prices"].columns
        assert "NEWNAME" in data["prices"].columns
        assert "NEWNAME" in set(data["constituents"]["ticker"])


class TestTickerAliases:
    """``config.TICKER_ALIASES``: the membership history's spelling of a share class."""

    def test_default_map_carries_the_aliases_and_the_renames(self):
        date = pd.Timestamp("2015-01-02")
        hist = pd.DataFrame({"date": [date] * 4, "ticker": ["BRKB", "BFB", "BK", "A"]})
        assert sorted(rename_tickers(hist)["ticker"]) == ["A", "BF-B", "BNY", "BRK-B"]

    def test_both_spellings_in_one_snapshot_become_one_row(self):
        date = pd.Timestamp("2020-01-03")
        hist = pd.DataFrame({"date": [date, date], "ticker": ["BFB", "BF-B"]})
        assert list(rename_tickers(hist)["ticker"]) == ["BF-B"]

    def test_load_data_maps_the_history(self, tmp_path):
        output_dir, prices = _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        hist = pd.DataFrame({"date": [prices.index[0]] * 2, "ticker": ["OLD1", "BRKB"]})
        hist.to_parquet(tmp_path / "data" / "sp500_historical_constituents.parquet")
        data = load_data(output_dir, DataConfig(use_historical_constituents=True))
        assert sorted(data["hist_constituents"]["ticker"]) == ["BRK-B", "OLD1"]


class TestSymbolMoves:
    """``config.SYMBOL_MOVES``: a symbol that passed to another company, relabelled by date."""

    # The IR/TT shape: OLDCO traded as SYM until MOVE, then as NEWSYM; a second
    # company took SYM on MOVE. The vendor keeps OLDCO in the NEWSYM column.
    MOVES = [SymbolMove("SYM", "2020-03-02", "NEWSYM", "synthetic")]

    def _hist(self):
        dates = pd.to_datetime(["2019-12-31", "2020-01-31", "2020-02-28",
                                "2020-03-31", "2020-04-30"])
        snapshots = [["SYM", "A"], ["SYM", "NEWSYM", "A"], ["NEWSYM", "A"],
                     ["SYM", "NEWSYM", "A"], ["SYM", "NEWSYM", "A"]]
        return pd.DataFrame([(d, t) for d, names in zip(dates, snapshots) for t in names],
                            columns=["date", "ticker"])

    def _members(self, table, ticker):
        return sorted(table.loc[table["ticker"] == ticker, "date"].dt.strftime("%Y-%m-%d"))

    def test_rows_before_the_move_are_relabelled_and_after_it_are_not(self):
        out = rename_tickers(self._hist(), {}, self.MOVES)
        assert self._members(out, "NEWSYM") == ["2019-12-31", "2020-01-31", "2020-02-28",
                                                "2020-03-31", "2020-04-30"]
        assert self._members(out, "SYM") == ["2020-03-31", "2020-04-30"]
        assert self._members(out, "A") == self._members(self._hist(), "A")

    def test_a_snapshot_naming_the_column_twice_keeps_one_row(self):
        out = rename_tickers(self._hist(), {}, self.MOVES)
        assert not out.duplicated(["date", "ticker"]).any()
        assert len(out[out["date"] == "2020-01-31"]) == 2          # NEWSYM, A

    def test_the_current_list_has_no_dates_and_is_left_alone(self):
        current = pd.DataFrame({"ticker": ["SYM", "NEWSYM"]})
        assert list(rename_tickers(current, {}, self.MOVES)["ticker"]) == ["SYM", "NEWSYM"]

    def test_the_windows_follow_the_relabel(self):
        """The EDGAR resolver's windows: SYM starts at the move, NEWSYM at the start."""
        windows = fundamentals_module.membership_windows(
            rename_tickers(self._hist(), {}, self.MOVES)).set_index("ticker")
        assert windows.loc["SYM", "first_in"] == pd.Timestamp("2020-03-31")
        assert windows.loc["NEWSYM", "first_in"] == pd.Timestamp("2019-12-31")

    def test_the_new_holders_column_is_not_a_member_before_the_move(self):
        """Gardner Denver's IR column 2017-2020: priced, but not in the index."""
        hist = rename_tickers(self._hist(), {}, self.MOVES)
        universe = ["SYM", "NEWSYM", "A"]
        before = get_constituent_mask(pd.Timestamp("2020-02-07"), universe, hist)
        after = get_constituent_mask(pd.Timestamp("2020-04-03"), universe, hist)
        assert list(before) == [False, True, True]
        assert list(after) == [True, True, True]

    def test_every_shipped_move_lands_on_a_price_column(self):
        """Each entry's column is a panel column and not its own symbol; an entry
        with no column drops the row."""
        for move in SYMBOL_MOVES:
            assert move.column != move.symbol and move.why
            day_before = pd.Timestamp(move.before) - pd.Timedelta(days=1)
            hist = pd.DataFrame({"date": [day_before], "ticker": [move.symbol]})
            landed = list(rename_tickers(hist)["ticker"])
            assert landed == ([] if move.column is None else [move.column])
            on_the_day = hist.assign(date=pd.Timestamp(move.before))
            assert list(rename_tickers(on_the_day)["ticker"]) == [move.symbol]

    def test_ir_before_the_spin_off_is_tt(self):
        hist = pd.DataFrame({"date": pd.to_datetime(["2015-01-30", "2020-01-31",
                                                     "2020-03-31", "2020-03-31"]),
                             "ticker": ["IR", "IR", "IR", "TT"]})
        assert list(rename_tickers(hist)["ticker"]) == ["TT", "TT", "IR", "TT"]

    def test_anthem_is_priced_from_elv_under_every_old_symbol(self):
        """WellPoint (WLP), Anthem (ANTM) and Elevance (ELV): one company, the ELV column."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2012-06-29", "2014-11-28",
                                                     "2018-06-29", "2022-06-30"]),
                             "ticker": ["ANTM", "WLP", "ANTM", "ELV"]})
        assert list(rename_tickers(hist)["ticker"]) == ["ELV"] * 4

    def test_a_relabel_that_names_the_column_twice_keeps_one_row(self):
        """A snapshot listing the old and the new symbol of one company keeps one row."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2022-05-31"] * 3),
                             "ticker": ["ANTM", "ELV", "A"]})
        out = rename_tickers(hist)
        assert sorted(out["ticker"]) == ["A", "ELV"]

    def test_an_ishares_code_that_is_another_companys_symbol_is_relabelled(self):
        """MTZ in the 2010-2014 files is M&T Bank, not MasTec; from 2014-03-31 it would be MasTec."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2012-06-29", "2014-03-31"]),
                             "ticker": ["MTZ", "MTZ"]})
        assert list(rename_tickers(hist)["ticker"]) == ["MTB", "MTZ"]

    def test_a_renamed_company_whose_new_column_was_fetched_is_relabelled(self):
        """Gap as GPS and DeVry as DV were unpriced members: GAP had no column, and
        the DV column is DoubleVerify's (2021 IPO). Both now name the column fetched
        for today's symbol; Adtalem, DeVry's next name, is Covista (CVSA) since 2026-01."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2011-06-30", "2015-06-30", "2019-06-28"]),
                             "ticker": ["DV", "GPS", "HFC"]})
        assert list(rename_tickers(hist)["ticker"]) == ["CVSA", "GAP", "DINO"]

    def test_a_collision_prices_the_company_the_column_holds(self):
        """Before the 2016-09 merger the JCI column is Tyco's security. The history's
        TYC is priced from it; its JCI (Johnson Controls Inc, served by no column) is
        dropped, not priced as Tyco, also where no TYC row folds into it (2010-07)."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2010-07-30", "2012-06-29", "2012-06-29",
                                                     "2016-09-30"]),
                             "ticker": ["JCI", "JCI", "TYC", "JCI"]})
        out = rename_tickers(hist)
        assert list(zip(out["date"].dt.strftime("%Y-%m"), out["ticker"])) == \
            [("2012-06", "JCI"), ("2016-09", "JCI")]

    def test_dow_chemical_is_the_dd_column_before_dowdupont(self):
        """DD before 2017-09 is DuPont, whose column is gone; the DD column is Dow's."""
        hist = pd.DataFrame({"date": pd.to_datetime(["2015-06-30"] * 2 + ["2019-06-28"] * 2),
                             "ticker": ["DD", "DOW", "DD", "DOW"]})
        assert sorted(zip(rename_tickers(hist)["date"].dt.year, rename_tickers(hist)["ticker"])) \
            == [(2015, "DD"), (2019, "DD"), (2019, "DOW")]

    def test_the_moves_read_the_symbol_the_history_wrote(self):
        """TYC -> JCI and JCI -> dropped in one table: the order of the entries does
        not matter, a relabelled row is not moved again."""
        moves = [SymbolMove("TYC", "2016-09-30", "JCI", "t"),
                 SymbolMove("JCI", "2016-09-30", None, "j")]
        hist = pd.DataFrame({"date": pd.to_datetime(["2012-06-29"] * 2),
                             "ticker": ["JCI", "TYC"]})
        for order in (moves, moves[::-1]):
            assert list(rename_tickers(hist, moves=order)["ticker"]) == ["JCI"]

    def test_every_moves_column_is_priced_across_its_window_in_the_cached_panel(self):
        """The data check behind each entry: wherever the history names the old symbol
        (from 2010, where the panel starts), the target column has a price within two
        weeks. Skipped on a checkout without the cached data."""
        root = Path(__file__).resolve().parents[1] / "output" / "data"
        prices_path = root / "prices.parquet"
        hist_path = root / "sp500_historical_constituents.parquet"
        if not (prices_path.exists() and hist_path.exists()):
            pytest.skip("no cached price panel / membership history")
        prices = pd.read_parquet(prices_path)
        hist = pd.read_parquet(hist_path)
        hist = hist[hist["date"] >= "2010-01-15"]
        for move in SYMBOL_MOVES:
            rows = hist.loc[(hist["ticker"] == move.symbol)
                            & (hist["date"] < pd.Timestamp(move.before)), "date"]
            assert len(rows), move.symbol
            if move.column is None:            # dropped: no column holds the member
                continue
            column = prices[move.column].dropna()
            for date in rows:
                window = column.loc[date - pd.Timedelta(days=14): date]
                assert len(window), (move.symbol, move.column, date)


class TestIsharesMembership:
    """The holdings files list some members under another listing's code until 2014."""

    @staticmethod
    def _file(rows):
        return pd.DataFrame(rows, columns=["symbol", "ISIN", "asset_class"])

    def test_a_coded_member_is_kept_under_the_us_symbol_its_isin_carries(self):
        """AAPL* (Mexican listing), AG4 (German code) and 8686 (Tokyo code) were
        dropped; each is the symbol the files write for its ISIN, nearest in time."""
        from pipeline.data.constituents import ishares_membership
        early = self._file([("AAPL*", "US0378331005", "Equity"),
                            ("AG4", "US0184901025", "Equity"),
                            ("8686", "US0010551028", "Equity"),
                            ("MMM", "US88579Y1010", "Equity")])
        later = self._file([("AAPL", "US0378331005", "Equity"),
                            ("AGN", "US0184901025", "Equity"),
                            ("AFL", "US0010551028", "Equity"),
                            ("MMM", "US88579Y1010", "Equity")])
        out = ishares_membership({pd.Timestamp("2012-06-29"): early,
                                  pd.Timestamp("2014-03-31"): later})
        first = out[out["date"] == "2012-06-29"]
        assert sorted(first["ticker"]) == ["AAPL", "AFL", "AGN", "MMM"]
        assert not out.duplicated(["date", "ticker"]).any()

    def test_what_no_us_symbol_carries_is_left_out(self):
        """A warrant, a code never seen under a US symbol, cash and a placeholder row."""
        from pipeline.data.constituents import ishares_membership
        snap = self._file([("KMI WS", "US49456B1199", "Equity"),
                           ("UNS1", "US46612J5074", "Equity"),
                           ("USD", "-", "Cash"),
                           ("-", "-", "Equity"),
                           ("KMI", "US49456B1017", "Equity")])
        out = ishares_membership({pd.Timestamp("2012-05-31"): snap})
        assert list(out["ticker"]) == ["KMI", "USD"]     # plain symbols kept as before

    def test_the_nearest_file_decides_for_an_isin_that_changed_symbol(self):
        """FB* in 2013 is FB (2014-2022), not META (2022 on)."""
        from pipeline.data.constituents import ishares_membership
        isin = "US30303M1027"
        out = ishares_membership({
            pd.Timestamp("2013-12-31"): self._file([("FB*", isin, "Equity")]),
            pd.Timestamp("2014-03-31"): self._file([("FB", isin, "Equity")]),
            pd.Timestamp("2022-06-30"): self._file([("META", isin, "Equity")])})
        assert list(out.loc[out["date"] == "2013-12-31", "ticker"]) == ["FB"]

    def test_the_cached_history_holds_apple_before_2014(self):
        """The rebuilt history (2026-12-14) has Apple, Wells Fargo and Aflac in 2012 and
        Citigroup (0R01) in 2010, and no snapshot lists a ticker twice. Skipped on a
        checkout without the cached data."""
        path = Path(__file__).resolve().parents[1] / "output" / "data" / \
            "sp500_historical_constituents.parquet"
        if not path.exists():
            pytest.skip("no cached membership history")
        hist = pd.read_parquet(path)
        assert {"AAPL", "WFC", "AFL"} <= set(hist.loc[hist["date"] == "2012-06-29", "ticker"])
        assert "C" in set(hist.loc[hist["date"] == "2010-06-30", "ticker"])
        assert not hist.duplicated(["date", "ticker"]).any()


class TestMembershipTail:
    """The history keeps moving after the GitHub source stops."""

    def _hist(self):
        return pd.DataFrame({"date": pd.to_datetime(["2026-03-13"] * 2 + ["2026-03-17"] * 2),
                             "ticker": ["A", "B", "A", "B"]})

    def test_a_later_snapshot_is_appended(self):
        today = current_snapshot(pd.DataFrame({"ticker": ["A", "C"]}), "2026-09-24 15:00")
        out = extend_membership(self._hist(), today)
        assert out["date"].max() == pd.Timestamp("2026-09-24")
        assert sorted(out.loc[out["date"] == out["date"].max(), "ticker"]) == ["A", "C"]
        assert len(out) == 6

    def test_rows_the_source_already_covers_are_ignored(self):
        old = pd.DataFrame({"date": pd.to_datetime(["2026-03-17", "2026-01-02"]),
                            "ticker": ["Z", "Z"]})
        pd.testing.assert_frame_equal(extend_membership(self._hist(), old), self._hist())

    def test_appending_twice_adds_nothing(self):
        today = current_snapshot(pd.DataFrame({"ticker": ["A", "C"]}), "2026-09-24")
        once = extend_membership(self._hist(), today)
        pd.testing.assert_frame_equal(extend_membership(once, today), once)

    def test_refresh_appends_the_current_list_and_saves_it(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        hist = self._hist()
        monkeypatch.setattr(store_mod, "get_sp500_tickers",
                            lambda: pd.DataFrame({"ticker": ["A", "C"], "name": ["a", "c"],
                                                  "sector": ["S", "S"],
                                                  "industry": ["I", "I"]}))
        monkeypatch.setattr(store_mod, "download_historical_constituents",
                            lambda data_dir, verbose=True, max_age_days=30: hist)
        cfg = DataConfig(use_historical_constituents=True)
        _, out = store_mod._refresh_constituents(cfg, data_dir, verbose=False)
        today = pd.Timestamp.now().normalize()
        assert sorted(out.loc[out["date"] == today, "ticker"]) == ["A", "C"]
        saved = pd.read_parquet(data_dir / "sp500_historical_constituents.parquet")
        assert saved["date"].max() == today

    def test_a_redownload_keeps_the_appended_snapshots(self, tmp_path, monkeypatch):
        cached = extend_membership(
            self._hist(), current_snapshot(pd.DataFrame({"ticker": ["A", "C"]}), "2026-09-24"))
        cached.to_parquet(tmp_path / "sp500_historical_constituents.parquet")
        monkeypatch.setattr(constituents_mod, "_download_hanshof_constituents",
                            lambda verbose=True: self._hist())
        monkeypatch.setattr(constituents_mod, "_download_riazarbi_constituents",
                            lambda verbose=True: None)
        out = constituents_mod.download_historical_constituents(tmp_path, verbose=False,
                                                                max_age_days=-1)
        assert out["date"].max() == pd.Timestamp("2026-09-24")


class TestLastPriceDate:
    def test_last_valid_date_per_column(self):
        idx = pd.bdate_range("2024-01-01", periods=4)
        frame = pd.DataFrame({"A": [1., 2., 3., 4.], "B": [1., 2., np.nan, np.nan],
                              "C": [np.nan] * 4}, index=idx)
        out = last_valid_date(frame)
        assert out["A"] == idx[3] and out["B"] == idx[1] and pd.isna(out["C"])

    def test_load_data_exposes_it(self, tmp_path):
        _, prices = _seed_output_dir(tmp_path, pd.Timestamp("2024-01-05"))
        data = load_data(tmp_path, DataConfig())
        assert (data["last_price_date"] == prices.index[-1]).all()


# ---------------------------------------------------------------------------
# Publication lags (audit R04)
# ---------------------------------------------------------------------------

class TestMacroAvailability:
    """``available_macro``: the daily market series are read the next business day."""

    @staticmethod
    def _macro():
        days = pd.bdate_range("2020-01-06", "2020-01-17")          # Mon .. Fri, two weeks
        return pd.DataFrame({"treasury_10y": np.arange(len(days), dtype=float),
                             "vix": 10. + np.arange(len(days)),
                             "jobless_claims": 1e5 + np.arange(len(days))}, index=days)

    def test_a_friday_reader_sees_thursdays_value(self):
        from pipeline.data import available_macro
        macro = self._macro()
        friday, thursday = pd.Timestamp("2020-01-17"), pd.Timestamp("2020-01-16")
        out = available_macro(macro, ["treasury_10y", "vix"])
        assert out.loc[:friday].iloc[-1].tolist() == macro.loc[thursday, ["treasury_10y", "vix"]].tolist()
        # Friday's own observation is readable on the next business day:
        # Tuesday, since Monday 2020-01-20 is Martin Luther King Day.
        assert out.index[-1] == pd.Timestamp("2020-01-21")

    def test_the_weekly_rate_change_is_thursday_to_thursday(self):
        from pipeline.data import available_macro
        from pipeline.estimation.characteristics import weekly_rate_changes
        macro = self._macro()
        fridays = pd.DatetimeIndex(["2020-01-10", "2020-01-17"])
        changes = weekly_rate_changes(available_macro(macro, ["treasury_10y"]), fridays)
        thursdays = macro.loc[["2020-01-09", "2020-01-16"], "treasury_10y"]
        assert changes.iloc[-1] == pytest.approx(thursdays.diff().iloc[-1])

    def test_without_the_lag_the_observation_dates_are_kept(self):
        from pipeline.data import available_macro
        macro = self._macro()
        pd.testing.assert_frame_equal(available_macro(macro, ["vix"], lag=False), macro[["vix"]])

    def test_a_series_with_no_release_rule_is_refused(self):
        from pipeline.data import available_macro
        macro = self._macro().rename(columns={"jobless_claims": "mystery"})
        with pytest.raises(ValueError, match="mystery"):
            available_macro(macro, ["vix", "mystery"])
        # The explicit opt-out reads it as before.
        assert "mystery" in available_macro(macro, ["mystery"], lag=False)

    def test_every_downloaded_series_has_a_release_rule(self):
        from pipeline.data import RELEASE_RULES
        from pipeline.data.config import DataConfig
        from pipeline.estimation.characteristics import RATE_COLUMN
        from pipeline.returns.macro_cols import DEFAULT_MACRO_COLS
        assert set(DataConfig().fred_series.values()) <= set(RELEASE_RULES)
        assert set(DEFAULT_MACRO_COLS) <= set(RELEASE_RULES)
        assert RELEASE_RULES["vix"] == RELEASE_RULES[RATE_COLUMN]


class TestReleaseRules:
    """``RELEASE_RULES``: observation date -> the first day the value is readable.

    One test per rule type, on synthetic dates; each release day is the one
    FRED's vintage history (ALFRED) shows for real observations of the kind.
    """

    @staticmethod
    def _first(col, *dates):
        from pipeline.data import RELEASE_RULES
        out = RELEASE_RULES[col].first_available(pd.DatetimeIndex(dates))
        return [d.strftime("%Y-%m-%d") for d in out]

    def test_daily_series_are_readable_the_next_business_day(self):
        # Thu -> Fri, Fri -> Mon, a Saturday counts from its Friday.
        assert self._first("vix", "2024-09-12", "2024-09-13", "2024-09-14") == \
            ["2024-09-13", "2024-09-16", "2024-09-16"]
        # Over a federal holiday: Friday before Labor Day -> Tuesday.
        assert self._first("treasury_10y", "2024-08-30") == ["2024-09-03"]

    def test_initial_claims_are_the_thursday_after_the_week_ending_saturday(self):
        assert self._first("jobless_claims", "2026-09-05") == ["2026-09-10"]
        # Thanksgiving week: DOL publishes Wednesday; taking Friday is late, not early.
        assert self._first("jobless_claims", "2019-11-23") == ["2019-11-29"]

    def test_continued_claims_lag_a_week_more(self):
        assert self._first("continued_claims", "2026-09-12") == ["2026-09-24"]

    def test_the_fed_balance_sheet_is_wednesdays_released_thursday(self):
        assert self._first("fed_balance_sheet", "2026-09-16") == ["2026-09-17"]

    def test_h10_rates_are_released_the_monday_after_their_week(self):
        # Every weekday of one week is published the following Monday...
        assert set(self._first("usdeur", *pd.bdate_range("2026-09-07", "2026-09-11"))) \
            == {"2026-09-14"}
        # ... and on the Tuesday when that Monday is a federal holiday.
        assert self._first("jpyusd", "2026-09-04") == ["2026-09-08"]

    def test_eia_spot_prices_are_released_wednesday_through_tuesday(self):
        assert self._first("wti_oil", "2026-09-15", "2026-09-16") == \
            ["2026-09-16", "2026-09-23"]

    def test_cpi_is_read_a_conservative_23_business_days_after_its_month(self):
        # August 2026 (released September 11) -> October 2.
        assert self._first("cpi", "2026-08-01") == ["2026-10-02"]
        # September 2013, delayed by the shutdown to October 30: still not early.
        assert self._first("cpi", "2013-09-01") >= ["2013-10-30"]

    def test_the_2025_shutdown_backlog_is_not_read_on_schedule(self):
        from pipeline.data.macro import first_available
        out = first_available("jobless_claims",
                              pd.DatetimeIndex(["2025-09-13", "2025-10-04", "2025-12-06"]))
        # Before the outage, inside it (held to the catch-up date), after it.
        assert [d.strftime("%Y-%m-%d") for d in out] == \
            ["2025-09-18", "2025-12-15", "2025-12-11"]

    def test_a_week_of_daily_values_released_at_once_reads_as_the_last(self):
        from pipeline.data import available_macro
        days = pd.bdate_range("2026-09-07", "2026-09-11")
        macro = pd.DataFrame({"usdeur": np.arange(5.0)}, index=days)
        out = available_macro(macro, ["usdeur"])
        assert out.index.tolist() == [pd.Timestamp("2026-09-14")]
        assert out["usdeur"].iloc[0] == 4.0
        # A Friday reader of that week sees none of it.
        assert out.loc[:"2026-09-11"].empty


class TestUpdateDataWithoutFredKey:
    """No FRED key: prices, membership and fundamentals refresh; macro is skipped."""

    def test_skips_macro_with_one_warning_and_keeps_the_cache(self, tmp_path, monkeypatch):
        last_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
        output_dir, prices0 = _seed_output_dir(tmp_path, last_date)
        new_idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=3)
        new_rows = pd.DataFrame({t: [200.0, 201.0, 202.0] for t in EXISTING},
                                index=new_idx)
        calls = _patch_downloads(monkeypatch, tmp_path, new_rows=new_rows)
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        cached = pd.read_parquet(output_dir / "data" / "macro.parquet")
        cfg = DataConfig(use_historical_constituents=True)

        with pytest.warns(UserWarning, match="FRED_API_KEY is not set"):
            out = update_data(cfg, output_dir, verbose=False)

        assert "macro" not in calls
        pd.testing.assert_frame_equal(out["macro"], cached, check_freq=False)
        on_disk = pd.read_parquet(output_dir / "data" / "prices.parquet")
        assert len(on_disk) == len(prices0) + 3          # prices still refreshed
        assert calls["fundamentals"] == 1                # and fundamentals

    def test_no_key_and_no_cache_still_raises(self, tmp_path, monkeypatch):
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        (tmp_path / "data").mkdir()
        with pytest.raises(RuntimeError, match="FRED_API_KEY"):
            store_mod._refresh_macro(DataConfig(), tmp_path / "data", verbose=False)


# ---------------------------------------------------------------------------
# The partial-week bar (audit A10)
# ---------------------------------------------------------------------------

class TestIncompleteWeek:
    def test_weekly_returns_do_not_include_unfinished_bar(self):
        """The audit's shape: prices end on a Thursday."""
        dates = pd.bdate_range("2019-12-30", "2020-01-16")          # Thursday
        prices = pd.DataFrame(np.arange(len(dates)) + 100., index=dates, columns=["A"])
        daily, weekly = compute_returns(prices)
        assert weekly.index.max() <= dates[-1]
        assert weekly.index.max() == pd.Timestamp("2020-01-10")
        assert daily.index.max() == dates[-1]                        # the days are kept

    def test_a_friday_close_is_a_finished_week(self):
        dates = pd.bdate_range("2020-01-06", "2020-01-17")          # Friday
        prices = pd.DataFrame(np.arange(len(dates)) + 100., index=dates, columns=["A"])
        _, weekly = compute_returns(prices)
        assert weekly.index.max() == pd.Timestamp("2020-01-17")

    def test_thursday_before_good_friday_is_a_finished_week(self):
        from pipeline.data.trading_calendar import incomplete_week
        dates = pd.bdate_range("2020-04-06", "2020-04-09")          # Good Friday 04-10
        assert incomplete_week(dates) is None
        assert incomplete_week(pd.bdate_range("2020-04-13", "2020-04-16")) == \
            pd.Timestamp("2020-04-17")

    @pytest.mark.parametrize("day, trading", [
        ("2020-04-10", False),   # Good Friday
        ("2020-07-03", False),   # Independence Day observed on the Friday
        ("2021-12-24", False),   # Christmas observed
        ("2021-12-31", True),    # a Saturday New Year's Day is not observed on Friday
        ("2023-06-19", False),   # Juneteenth
        ("2020-11-27", True),    # the day after Thanksgiving trades
        ("2020-01-11", False),   # a Saturday
    ])
    def test_the_calendar(self, day, trading):
        from pipeline.data.trading_calendar import is_trading_day
        assert is_trading_day(day) is trading

    def test_a_cached_partial_row_is_dropped_on_load_and_flagged(self):
        from pipeline.data.store import _data_bundle
        days = pd.bdate_range("2019-12-30", "2020-01-16")
        prices = pd.DataFrame(100. + np.arange(len(days)), index=days, columns=["A"])
        stale_weekly = prices.resample("W-FRI").last().pct_change().dropna()  # old rule
        assert stale_weekly.index[-1] == pd.Timestamp("2020-01-17")
        bundle = _data_bundle(pd.DataFrame({"ticker": ["A"]}), prices, prices.pct_change(),
                              stale_weekly, pd.DataFrame(), pd.Index(["A"]), None,
                              pd.DataFrame(), pd.DataFrame(), stale_weekly.copy())
        assert bundle["incomplete_week"] == pd.Timestamp("2020-01-17")
        assert bundle["weekly_ret"].index[-1] == pd.Timestamp("2020-01-10")
        assert bundle["etf_weekly_ret"].index[-1] == pd.Timestamp("2020-01-10")


class TestPriceCorrections:
    """A dated vendor-factor correction, applied on load (DD 2019-06-03)."""

    @staticmethod
    def _panel():
        days = pd.bdate_range("2019-05-28", "2019-06-07")
        dd = [71.09, 71.83, 72.01, 70.51, 83.07, 80.90, 81.72, 79.32, 80.39]
        return pd.DataFrame({"DD": dd, "XLB": np.linspace(55, 57, len(days))}, index=days)

    def test_every_close_before_the_date_is_rescaled_and_returns_recomputed(self):
        from pipeline.data.prices import PriceCorrection
        from pipeline.data.universe import compute_returns, correct_price_panels
        prices = self._panel()
        daily, weekly = compute_returns(prices)
        fix = [PriceCorrection("DD", "2019-06-03", 1.069, 83.07 / 70.51, "test")]
        p2, d2, w2 = correct_price_panels(prices, daily, weekly, fix)
        before = prices.index < "2019-06-03"
        np.testing.assert_allclose(p2.loc[before, "DD"], prices.loc[before, "DD"] * 1.069)
        np.testing.assert_allclose(p2.loc[~before, "DD"], prices.loc[~before, "DD"])
        assert d2.loc["2019-06-03", "DD"] == pytest.approx(83.07 / (70.51 * 1.069) - 1)
        # Only the corrected column's returns change.
        pd.testing.assert_series_equal(d2["XLB"], daily["XLB"])
        assert w2.loc["2019-06-07", "DD"] == pytest.approx(80.39 / (70.51 * 1.069) - 1)

    def test_a_panel_the_vendor_has_readjusted_is_left_alone(self):
        from pipeline.data.prices import PriceCorrection, apply_price_corrections
        prices = self._panel()
        prices.loc[:"2019-05-31", "DD"] *= 1.069           # the vendor fixed it
        fix = [PriceCorrection("DD", "2019-06-03", 1.069, 83.07 / 70.51, "test")]
        with pytest.warns(UserWarning, match="skipped"):
            out, corrected = apply_price_corrections(prices, fix)
        assert corrected == [] and out.equals(prices)

    def test_the_dd_entry_is_the_documented_factor(self):
        from pipeline.data.prices import PRICE_CORRECTIONS
        (dd,) = [c for c in PRICE_CORRECTIONS if c.ticker == "DD"]
        right, vendor = 3 * 76.10 / (76.10 + 24.81), 1 / 0.4725
        assert dd.multiplier == pytest.approx(right / vendor, abs=1e-4)


class TestRecycledPriceColumns:
    """A recycled symbol's column holding another company's prices is blanked."""

    @staticmethod
    def _holders():
        return pd.DataFrame({
            "ticker": ["OLD", "GONE", "REAL"],
            "holder": ["Old Co", "Gone Co", "Real Co"],
            "window_start": pd.to_datetime(["2006-10-31", "2006-10-31", "2010-01-01"]),
            "window_end": pd.to_datetime(["2009-06-30", "2010-06-30", "2012-06-30"]),
            "last_report": pd.to_datetime(["2009-12-31", "2011-02-14", "2012-12-31"]),
        })

    @staticmethod
    def _prices():
        days = pd.bdate_range("2010-01-04", "2016-12-30")
        prices = pd.DataFrame(100.0, index=days, columns=["OLD", "GONE", "REAL", "XOM"])
        prices.loc[:"2017-12-31", "OLD"] = np.nan
        prices.loc["2015-01-01":, "OLD"] = 50.0        # a new company from 2015
        prices.loc["2012-09-28":, "REAL"] = np.nan     # stopped when the company did
        return prices

    def test_the_verdicts(self):
        from pipeline.data.universe import recycled_price_columns
        report = recycled_price_columns(self._prices(), self._holders()).set_index("ticker")
        # No price inside its window; trading years after its holder was gone;
        # inside the window and stopping with its holder.
        assert report["other_company"].to_dict() == {"OLD": True, "GONE": True,
                                                     "REAL": False}
        assert report.loc["GONE", "in_window"] > 0

    def test_the_holders_last_report_is_its_last_10k_or_10q(self, tmp_path):
        """El Paso was acquired in 2012-05 but its CIK files debt reports to 2026:
        the last 10-Q, not the last filing, says when the company stopped, so
        the EP column (Empire Petroleum, trading to 2026) is someone else's."""
        from pipeline.data.fundamentals import _write_cache, former_holders
        _write_cache(tmp_path / "submissions" / "CIK0001066107.json.gz", {"filings": {"recent": {
            "form": ["8-K", "15-12B", "10-Q", "10-K"],
            "filingDate": ["2026-07-29", "2012-06-06", "2012-05-04", "2012-02-27"]}}})
        holders = former_holders(tmp_path).set_index("ticker")
        assert holders.loc["EP", "last_report"] == pd.Timestamp("2012-05-04")
        days = pd.bdate_range("2010-01-04", "2026-09-24")
        prices = pd.DataFrame(10.0, index=days, columns=["EP"])
        from pipeline.data.universe import recycled_price_columns
        report = recycled_price_columns(prices, holders.reset_index())
        assert report.set_index("ticker").loc["EP", "other_company"]

    def test_masked_everywhere_prices_and_returns(self):
        from pipeline.data.universe import compute_returns, mask_recycled_columns
        prices = self._prices()
        daily, weekly = compute_returns(prices)
        p2, d2, w2, _ = mask_recycled_columns(prices, daily, weekly, self._holders())
        for frame in (p2, d2, w2):
            assert frame[["OLD", "GONE"]].isna().all().all()
        pd.testing.assert_series_equal(p2["REAL"], prices["REAL"])
        pd.testing.assert_series_equal(d2["XOM"], daily["XOM"])
