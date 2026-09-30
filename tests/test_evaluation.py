"""Tests for the benchmark-relative evaluation layer.

Everything runs on synthetic weekly series whose answers are known by
construction: a strategy that is the benchmark plus a constant has zero
tracking error, one that is twice the benchmark has beta 2 and 200% capture in
both directions.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from pipeline.evaluation import (
    FULL,
    HOLDOUT,
    SELECTION,
    benchmark_series,
    evaluate,
    evaluate_windows,
    relative_groups,
    relative_metrics,
    risk_free_weekly,
)
from pipeline.metrics import performance_metrics
from pipeline.specs import EvaluationSpec

N_WEEKS = 160
WEEKS = pd.date_range("2018-01-05", periods=N_WEEKS, freq="W-FRI")


@pytest.fixture
def bench_returns():
    rng = np.random.RandomState(3)
    return pd.Series(rng.randn(N_WEEKS) * 0.02 + 0.001, index=WEEKS, name="SPY")


def _data(macro=None, benchmark_weekly=None):
    """The subset of the data bundle the evaluation layer reads."""
    return {"macro": macro if macro is not None else pd.DataFrame(),
            "benchmark_weekly_ret": (benchmark_weekly if benchmark_weekly is not None
                                     else pd.DataFrame())}


# ---------------------------------------------------------------------------
# risk_free_weekly
# ---------------------------------------------------------------------------

class TestRiskFreeWeekly:
    def test_annualised_percent_becomes_weekly_return(self):
        idx = pd.date_range("2020-01-01", periods=60, freq="B")
        macro = pd.DataFrame({"treasury_3m": 5.2}, index=idx)
        rf = risk_free_weekly(macro, "treasury_3m")
        assert isinstance(rf.index, pd.DatetimeIndex)
        assert set(rf.index.dayofweek) == {4}          # W-FRI
        np.testing.assert_allclose(rf.values, 5.2 / 100 / 52)

    def test_the_yield_is_read_as_published(self):
        """H.15 posts a day late: the week ending Friday earns Thursday's yield."""
        idx = pd.bdate_range("2020-01-06", "2020-01-10")          # Mon .. Fri
        macro = pd.DataFrame({"treasury_3m": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
        rf = risk_free_weekly(macro, "treasury_3m")
        assert rf.loc["2020-01-10"] == pytest.approx(4.0 / 100 / 52)
        assert risk_free_weekly(macro, "treasury_3m", lag=False).loc["2020-01-10"] == \
            pytest.approx(5.0 / 100 / 52)

    def test_gaps_are_forward_filled(self):
        idx = pd.DatetimeIndex(["2020-01-03", "2020-01-31"])   # three weeks missing
        macro = pd.DataFrame({"treasury_3m": [2.0, 3.0]}, index=idx)
        rf = risk_free_weekly(macro, "treasury_3m")
        assert len(rf) == 5
        np.testing.assert_allclose(rf.iloc[:4].values, 2.0 / 100 / 52)
        np.testing.assert_allclose(rf.iloc[4], 3.0 / 100 / 52)

    def test_non_numeric_entries_are_ignored(self):
        idx = pd.date_range("2020-01-03", periods=15, freq="B")
        values = [2.0] * 15
        values[-1] = None                              # FRED sends "." for holidays
        macro = pd.DataFrame({"treasury_3m": values}, index=idx, dtype=object)
        rf = risk_free_weekly(macro, "treasury_3m")
        np.testing.assert_allclose(rf.values, 2.0 / 100 / 52)

    def test_empty_column_is_zero_without_warning(self):
        idx = pd.date_range("2020-01-01", periods=20, freq="B")
        macro = pd.DataFrame({"treasury_3m": 5.2}, index=idx)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rf = risk_free_weekly(macro, "")
        assert (rf == 0).all()

    def test_missing_column_warns_and_is_zero(self):
        idx = pd.date_range("2020-01-01", periods=20, freq="B")
        macro = pd.DataFrame({"vix": 15.0}, index=idx)
        with pytest.warns(UserWarning, match="treasury_3m"):
            rf = risk_free_weekly(macro, "treasury_3m")
        assert (rf == 0).all()

    def test_all_null_column_warns_and_is_zero(self):
        idx = pd.date_range("2020-01-01", periods=20, freq="B")
        macro = pd.DataFrame({"treasury_3m": [None] * 20}, index=idx, dtype=object)
        with pytest.warns(UserWarning, match="no numeric values"):
            rf = risk_free_weekly(macro, "treasury_3m")
        assert (rf == 0).all()

    def test_no_macro_at_all(self):
        assert len(risk_free_weekly(pd.DataFrame(), "")) == 0


# ---------------------------------------------------------------------------
# benchmark_series
# ---------------------------------------------------------------------------

class TestBenchmarkSeries:
    @pytest.fixture
    def all_returns(self):
        return pd.DataFrame({"Alpha": 0.01, "EW Benchmark": 0.002,
                             "RP Benchmark": 0.003}, index=WEEKS)

    @pytest.fixture
    def bench_frame(self):
        return pd.DataFrame({"SPY": 0.004, "QQQ": 0.005}, index=WEEKS)

    def test_spy_is_case_insensitive(self, all_returns, bench_frame):
        s = benchmark_series("spy", all_returns, _data(benchmark_weekly=bench_frame))
        assert s.name == "SPY"
        np.testing.assert_allclose(s.values, 0.004)

    def test_qqq(self, all_returns, bench_frame):
        assert benchmark_series("QQQ", all_returns,
                                _data(benchmark_weekly=bench_frame)).name == "QQQ"

    def test_equal(self, all_returns, bench_frame):
        s = benchmark_series("equal", all_returns, _data(benchmark_weekly=bench_frame))
        assert s.name == "EW Benchmark"

    def test_risk_parity(self, all_returns, bench_frame):
        s = benchmark_series("risk_parity", all_returns,
                             _data(benchmark_weekly=bench_frame))
        assert s.name == "RP Benchmark"

    def test_strategy_name(self, all_returns, bench_frame):
        s = benchmark_series("Alpha", all_returns, _data(benchmark_weekly=bench_frame))
        assert s.name == "Alpha"

    def test_spy_without_benchmark_data_lists_tickers(self, all_returns):
        with pytest.raises(KeyError, match="benchmark data"):
            benchmark_series("spy", all_returns, _data())

    def test_unknown_name_lists_strategies(self, all_returns, bench_frame):
        with pytest.raises(KeyError, match="Alpha"):
            benchmark_series("Nope", all_returns, _data(benchmark_weekly=bench_frame))

    def test_equal_without_the_column(self, bench_frame):
        only_strategy = pd.DataFrame({"Alpha": 0.01}, index=WEEKS)
        with pytest.raises(KeyError, match="EW Benchmark"):
            benchmark_series("equal", only_strategy,
                             _data(benchmark_weekly=bench_frame))


# ---------------------------------------------------------------------------
# relative_metrics
# ---------------------------------------------------------------------------

class TestRelativeMetrics:
    def test_constant_offset_has_no_tracking_error(self, bench_returns):
        strategy = bench_returns + 0.001
        m = relative_metrics(strategy, bench_returns)
        assert m["Tracking Err"] == 0.0
        assert np.isnan(m["Info Ratio"])          # 0/0, not infinitely good
        assert m["Active Ret"] == round(0.001 * 52 * 100, 2)
        assert m["Active Hit %"] == 100.0
        assert m["Beta"] == 1.0
        assert m["Corr"] == 1.0
        assert m["Max Rel DD"] == 0.0

    def test_double_the_benchmark(self, bench_returns):
        m = relative_metrics(2 * bench_returns, bench_returns)
        assert m["Beta"] == 2.0
        assert m["Corr"] == 1.0
        assert m["Up Capture"] == 200.0
        assert m["Down Capture"] == 200.0

    def test_alpha_matches_a_least_squares_fit(self, bench_returns):
        rng = np.random.RandomState(11)
        strategy = 0.8 * bench_returns + pd.Series(rng.randn(N_WEEKS) * 0.005,
                                                   index=WEEKS)
        m = relative_metrics(strategy, bench_returns)
        beta, intercept = np.polyfit(bench_returns.values, strategy.values, 1)
        assert m["Beta"] == round(beta, 3)
        assert m["Alpha"] == round(intercept * 52 * 100, 2)

    def test_risk_free_moves_alpha_not_active_return(self, bench_returns):
        strategy = 0.5 * bench_returns + 0.002
        rf = pd.Series(0.001, index=WEEKS)
        plain = relative_metrics(strategy, bench_returns)
        with_rf = relative_metrics(strategy, bench_returns, rf=rf)
        assert with_rf["Active Ret"] == plain["Active Ret"]
        assert with_rf["Tracking Err"] == plain["Tracking Err"]
        assert with_rf["Beta"] == plain["Beta"]       # rf is constant: beta is unchanged
        assert with_rf["Alpha"] != plain["Alpha"]

    def test_only_the_shared_dates_count(self, bench_returns):
        strategy = (bench_returns + 0.001).iloc[20:]
        m = relative_metrics(strategy, bench_returns)
        full = relative_metrics(strategy, bench_returns.iloc[20:])
        assert m["Active Ret"] == full["Active Ret"]
        assert m["Tracking Err"] == full["Tracking Err"]

    def test_relative_drawdown_is_negative_when_the_strategy_lags(self, bench_returns):
        strategy = bench_returns - 0.002
        assert relative_metrics(strategy, bench_returns)["Max Rel DD"] < 0


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

@pytest.fixture
def experiment_returns():
    """Three strategies whose information ratios are known to be ordered."""
    rng = np.random.RandomState(5)
    bench = pd.Series(rng.randn(N_WEEKS) * 0.02 + 0.001, index=WEEKS)
    noise = rng.randn(N_WEEKS) * 0.004
    return pd.DataFrame({
        "Good": bench + 0.002 + noise,
        "Flat": bench + noise,
        "Bad": bench - 0.002 + noise,
        "EW Benchmark": bench,
    })


@pytest.fixture
def macro_frame():
    idx = pd.date_range(WEEKS[0], WEEKS[-1], freq="B")
    return pd.DataFrame({"treasury_3m": 2.0}, index=idx)


class TestEvaluate:
    def test_sorted_by_rank_by(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        absolute, relative, _ = evaluate(experiment_returns, spec, _data())

        assert list(relative.index) == ["Good", "Flat", "Bad"]
        assert relative["Info Ratio"].is_monotonic_decreasing
        # The absolute table has no Info Ratio of its own; it follows the same order.
        assert list(absolute.index) == ["Good", "Flat", "Bad", "EW Benchmark"]

    def test_rank_by_an_absolute_column(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Ann. Return", risk_free="")
        absolute, _, _ = evaluate(experiment_returns, spec, _data())
        assert absolute["Ann. Return"].is_monotonic_decreasing

    def test_unknown_rank_by_warns(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Nope", risk_free="")
        with pytest.warns(UserWarning, match="rank_by"):
            evaluate(experiment_returns, spec, _data())

    def test_benchmark_row_dropped_and_named(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        absolute, relative, _ = evaluate(experiment_returns, spec, _data())
        assert "EW Benchmark" not in relative.index
        assert "EW Benchmark" in absolute.index       # still scored on its own
        assert (relative["Benchmark"] == "EW Benchmark").all()

    def test_absolute_columns_match_performance_metrics(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        absolute, _, _ = evaluate(experiment_returns, spec, _data())

        plain = performance_metrics(experiment_returns["Good"])
        expected = list(plain.index)
        at = expected.index("Sharpe") + 1
        expected[at:at] = ["Excess Sharpe", "Gross Sharpe", "Cost %/yr", "Break-even bps"]
        assert list(absolute.columns) == expected
        pd.testing.assert_series_equal(absolute.loc["Good", plain.index].astype(float),
                                       plain.astype(float), check_names=False)

    def test_risk_free_changes_excess_sharpe_only(self, experiment_returns, macro_frame):
        zero_rf = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        with_rf = EvaluationSpec(benchmark="equal", rank_by="Info Ratio",
                                 risk_free="treasury_3m")
        flat, _, _ = evaluate(experiment_returns, zero_rf, _data(macro=macro_frame))
        raised, _, _ = evaluate(experiment_returns, with_rf, _data(macro=macro_frame))

        assert (flat["Sharpe"] == raised["Sharpe"]).all()
        assert (flat["Excess Sharpe"] == flat["Sharpe"]).all()   # zero rate
        assert (raised["Excess Sharpe"] < raised["Sharpe"]).all()

    def test_external_benchmark_keeps_every_strategy_row(self, experiment_returns):
        bench_frame = pd.DataFrame({"SPY": experiment_returns["EW Benchmark"]})
        spec = EvaluationSpec(benchmark="spy", rank_by="Info Ratio", risk_free="")
        _, relative, _ = evaluate(experiment_returns, spec,
                                  _data(benchmark_weekly=bench_frame))
        assert set(relative.index) == set(experiment_returns.columns)
        assert (relative["Benchmark"] == "SPY").all()

    def test_weights_reach_performance_metrics(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        weights = pd.DataFrame({"A": 0.5, "B": 0.5}, index=WEEKS)
        absolute, _, _ = evaluate(experiment_returns, spec, _data(),
                                  weights_by_strategy={"Good": weights})
        assert absolute.loc["Good", "Avg Turnover"] == 0.0
        assert np.isnan(absolute.loc["Flat", "Avg Turnover"])


# ---------------------------------------------------------------------------
# Extra benchmarks
# ---------------------------------------------------------------------------

RELATIVE_COLUMNS = ["Active Ret", "Tracking Err", "Info Ratio", "Beta", "Alpha",
                    "Corr", "Up Capture", "Down Capture", "Active Hit %",
                    "Max Rel DD"]


def _spec(**overrides):
    """An EvaluationSpec whose primary benchmark is the experiment's own EW column."""
    return EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="",
                          **overrides)


class TestExtraBenchmarks:
    """A second benchmark asks a second question of the same returns — e.g. does
    the alpha process earn its risk over the minvar portfolio from the same risk
    model, not just over SPY."""

    def test_a_strategy_benchmark_adds_a_suffixed_group(self, experiment_returns):
        _, relative, _ = evaluate(experiment_returns, _spec(extra_benchmarks=["Flat"]),
                                  _data())

        assert ([c for c in relative.columns if " vs " in str(c)]
                == [f"{m} vs Flat" for m in RELATIVE_COLUMNS])
        # Good is Flat plus 0.002 a week and Bad is Flat minus 0.002.
        assert relative.loc["Good", "Active Ret vs Flat"] > 0
        assert relative.loc["Bad", "Active Ret vs Flat"] < 0

    def test_the_extra_benchmarks_own_row_is_nan_not_zero(self, experiment_returns):
        _, relative, _ = evaluate(experiment_returns, _spec(extra_benchmarks=["Flat"]),
                                  _data())

        own = relative.loc["Flat", [f"{m} vs Flat" for m in RELATIVE_COLUMNS]]
        assert own.isna().all()
        # The self-comparison it replaces would have read as a real score: zero
        # active return, zero tracking error, beta one.
        degenerate = relative_metrics(experiment_returns["Flat"],
                                      experiment_returns["Flat"])
        assert degenerate["Active Ret"] == 0.0
        assert degenerate["Beta"] == 1.0

    def test_a_ticker_extra_benchmark_scores_every_row(self, experiment_returns):
        bench_frame = pd.DataFrame({"SPY": experiment_returns["EW Benchmark"] * 0.5})
        _, relative, _ = evaluate(experiment_returns, _spec(extra_benchmarks=["spy"]),
                                  _data(benchmark_weekly=bench_frame))

        assert "Info Ratio vs SPY" in relative.columns
        assert relative["Info Ratio vs SPY"].notna().all()
        assert list(relative.index) == ["Good", "Flat", "Bad"]   # EW is the primary

    def test_several_extra_benchmarks_each_get_a_group(self, experiment_returns):
        bench_frame = pd.DataFrame({"SPY": experiment_returns["EW Benchmark"] * 0.5})
        _, relative, _ = evaluate(experiment_returns,
                                  _spec(extra_benchmarks=["Flat", "spy"]),
                                  _data(benchmark_weekly=bench_frame))
        _, groups = relative_groups(relative)
        assert list(groups) == ["Flat", "SPY"]
        assert all(list(g.columns) == RELATIVE_COLUMNS for g in groups.values())

    def test_a_missing_strategy_warns_and_is_skipped(self, experiment_returns):
        spec = _spec(extra_benchmarks=["Not A Strategy", "Flat"])
        with pytest.warns(UserWarning, match="Not A Strategy"):
            _, relative, _ = evaluate(experiment_returns, spec, _data())
        # The run goes on, and the extra benchmark that does exist is still there.
        assert "Info Ratio vs Flat" in relative.columns
        assert not any("Not A Strategy" in str(c) for c in relative.columns)

    def test_the_primary_group_and_the_ranking_are_unchanged(self, experiment_returns):
        plain_abs, plain_rel, _ = evaluate(experiment_returns, _spec(), _data())
        extra_abs, extra_rel, _ = evaluate(experiment_returns,
                                           _spec(extra_benchmarks=["Flat"]), _data())

        pd.testing.assert_frame_equal(plain_rel, extra_rel[plain_rel.columns])
        pd.testing.assert_frame_equal(plain_abs, extra_abs)
        assert list(extra_rel.index) == list(plain_rel.index)

    def test_relative_groups_splits_the_saved_table(self, experiment_returns):
        _, relative, _ = evaluate(experiment_returns, _spec(extra_benchmarks=["Flat"]),
                                  _data())
        primary, groups = relative_groups(relative)

        assert list(primary.columns) == RELATIVE_COLUMNS + ["Benchmark"]
        assert list(groups) == ["Flat"]
        assert list(groups["Flat"].index) == list(relative.index)


# ---------------------------------------------------------------------------
# The risk-forecast table
# ---------------------------------------------------------------------------

def _risk_diag(rebalance_freq=4, pred_var=0.0004, n_factors=2):
    """Per-step risk diagnostics on every ``rebalance_freq``-th week of WEEKS."""
    dates = WEEKS[::rebalance_freq]
    frame = pd.DataFrame({"step": np.arange(len(dates)),
                          "n_active": 40,
                          "pred_var_port": pred_var,
                          "pred_var_ew": pred_var}, index=dates)
    frame.index.name = "date"
    for k in range(1, n_factors + 1):
        frame[f"pred_var_factor_{k}"] = pred_var
        frame[f"realized_var_factor_{k}"] = pred_var
    return frame


class TestEvaluateRiskTable:
    def test_empty_without_risk_diagnostics(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        _, _, risk = evaluate(experiment_returns, spec, _data())
        assert risk.empty

    def test_only_strategies_with_diagnostics_get_a_row(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        _, _, risk = evaluate(experiment_returns, spec, _data(),
                              risk_diag_by_strategy={"Good": _risk_diag(),
                                                     "Bad": _risk_diag()},
                              rebalance_freq_by_strategy={"Good": 4, "Bad": 4})
        assert list(risk.index) == ["Good", "Bad"]        # rank_by order, not dict order
        assert list(risk.columns) == ["Vol Bias", "QLIKE", "Log Var Ratio", "MZ Slope",
                                      "MZ Intercept", "Pred Vol", "Realized Vol", "n",
                                      "Factor Bias Min", "Factor Bias Max",
                                      "Factor Bias Median",
                                      "Roll Bias Last", "Roll Bias Min",
                                      "Roll Bias Max", "% Out [0.8,1.25]"]
        # every rebalance date here is followed by at least one week
        assert risk.loc["Good", "n"] == len(WEEKS[::4])
        assert risk.loc["Good", "Factor Bias Median"] == 1.0

    def test_rows_follow_the_absolute_table_order(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Ann. Return", risk_free="")
        absolute, _, risk = evaluate(
            experiment_returns, spec, _data(),
            risk_diag_by_strategy={label: _risk_diag()
                                   for label in ("Bad", "Good", "Flat")},
            rebalance_freq_by_strategy={label: 4 for label in ("Bad", "Good", "Flat")})
        assert list(risk.index) == [i for i in absolute.index if i in set(risk.index)]

    def test_predicted_vol_is_annualised_from_the_weekly_variance(self, experiment_returns):
        spec = EvaluationSpec(benchmark="equal", rank_by="Info Ratio", risk_free="")
        _, _, risk = evaluate(experiment_returns, spec, _data(),
                              risk_diag_by_strategy={"Good": _risk_diag(pred_var=0.0004)},
                              rebalance_freq_by_strategy={"Good": 4})
        assert risk.loc["Good", "Pred Vol"] == round(0.02 * np.sqrt(52) * 100, 2)


# ---------------------------------------------------------------------------
# Selection / holdout windows
# ---------------------------------------------------------------------------

# Halfway through WEEKS, so both windows are 80 weeks long.
HOLDOUT_START = WEEKS[80]


def _holdout_spec(**overrides):
    """The extra-benchmark spec with a holdout date on the EW benchmark."""
    params = dict(benchmark="equal", rank_by="Info Ratio", risk_free="",
                  holdout_start=str(HOLDOUT_START.date()))
    params.update(overrides)
    return EvaluationSpec(**params)


@pytest.fixture
def split_returns():
    """Two strategies that swap places at the cut.

    ``Early`` beats the benchmark by 0.3% a week before ``HOLDOUT_START`` and
    lags it by as much after; ``Late`` is its mirror image. So the selection
    window ranks ``Early`` first and the holdout window ranks ``Late`` first,
    which is what makes it visible which window the ranking came from.
    """
    rng = np.random.RandomState(11)
    bench = pd.Series(rng.randn(N_WEEKS) * 0.02 + 0.001, index=WEEKS)
    edge = np.where(WEEKS < HOLDOUT_START, 0.003, -0.003)
    return pd.DataFrame({
        "Early": bench + rng.randn(N_WEEKS) * 0.004 + edge,
        "Late": bench + rng.randn(N_WEEKS) * 0.004 - edge,
        "EW Benchmark": bench,
    })


class TestHoldoutWindows:
    def test_no_holdout_date_is_a_single_full_window(self, experiment_returns):
        windows = evaluate_windows(experiment_returns, _holdout_spec(holdout_start=None),
                                   _data())
        assert list(windows) == [FULL]

    def test_full_tables_are_unchanged_by_setting_a_holdout(self, split_returns):
        plain = evaluate(split_returns, _holdout_spec(holdout_start=None), _data())
        split = evaluate(split_returns, _holdout_spec(), _data())
        # Same numbers for every row; only the row order is the selection
        # window's rather than the full sample's.
        for without, with_holdout in zip(plain, split):
            pd.testing.assert_frame_equal(without.reindex(with_holdout.index),
                                          with_holdout)

    def test_each_window_scores_exactly_its_own_weeks(self, split_returns):
        windows = evaluate_windows(split_returns, _holdout_spec(), _data())
        plain = _holdout_spec(holdout_start=None)
        for window, weeks in ((SELECTION, split_returns.index < HOLDOUT_START),
                              (HOLDOUT, split_returns.index >= HOLDOUT_START)):
            expected_abs, expected_rel, _ = evaluate(split_returns[weeks], plain, _data())
            absolute, relative, _ = windows[window]
            pd.testing.assert_frame_equal(expected_abs.reindex(absolute.index), absolute)
            pd.testing.assert_frame_equal(expected_rel.reindex(relative.index), relative)

    def test_ranking_uses_the_selection_window(self, split_returns):
        windows = evaluate_windows(split_returns, _holdout_spec(), _data())
        selection, holdout, full = (windows[w][1] for w in (SELECTION, HOLDOUT, FULL))

        assert selection.loc["Early", "Info Ratio"] > selection.loc["Late", "Info Ratio"]
        assert holdout.loc["Late", "Info Ratio"] > holdout.loc["Early", "Info Ratio"]
        # Every table reads top-to-bottom in the selection window's order, the
        # holdout one included — it is scored, never ranked on.
        for table in (selection, holdout, full):
            assert list(table.index) == ["Early", "Late"]

    def test_risk_diagnostics_are_split_too(self, split_returns):
        windows = evaluate_windows(
            split_returns, _holdout_spec(), _data(),
            risk_diag_by_strategy={"Early": _risk_diag()},
            rebalance_freq_by_strategy={"Early": 4})
        counts = {window: windows[window][2].loc["Early", "n"]
                  for window in (SELECTION, HOLDOUT, FULL)}
        assert counts[SELECTION] > 0 and counts[HOLDOUT] > 0
        assert counts[SELECTION] + counts[HOLDOUT] == counts[FULL]

    def test_a_date_outside_the_sample_is_an_error(self, split_returns):
        with pytest.raises(ValueError, match="holds no weeks"):
            evaluate(split_returns, _holdout_spec(holdout_start="2099-01-01"), _data())
