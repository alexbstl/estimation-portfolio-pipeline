"""Tests for the experiment runner's per-strategy worker.

A tiny synthetic parquet data directory plus a two-strategy spec is written
under ``tmp_path``; the worker then runs both strategies sequentially and again
through ``joblib.Parallel``. The two must produce identical weights — that is
the whole promise of ``--jobs``.
"""
import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed

import run_experiment
from pipeline.data.universe import compute_returns
from pipeline.evaluation import FULL, HOLDOUT, SELECTION
from run_experiment import run_strategy

N_TICKERS = 30
N_WEEKS = 180
STRATEGIES = ["macro", "risk_only"]

SPEC_YAML = """
experiment:
  name: worker_test
  output_subdir: worker_test

  data:
    source: sp500
    start_date: "2018-01-01"
    use_historical_constituents: false

  defaults:
    covariance:
      method: pca_kalman
      factor_model: { n_factors: 3 }
      idiosyncratic: { method: sample }
    returns:
      method: macro_kalman
      frequency: weekly
      params: { burn_in: 10, macro_cols: [vix, treasury_10y] }
    backtest:
      strategy: meanvar
      window_weeks: 60
      rebalance_freq: 8
      risk_aversion: 3.0
      warmup_weeks: 0
      constraints: { long_only: true, max_position: 0.2 }

  strategies:
    macro: {}
    risk_only:
      returns: { method: risk_only, params: {} }
"""


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """A synthetic ``output/data`` parquet directory + the spec that reads it."""
    root = tmp_path_factory.mktemp("experiment")
    output_dir = root / "output"
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True)

    rng = np.random.RandomState(7)
    tickers = [f"T{i:02d}" for i in range(N_TICKERS)]
    daily_idx = pd.date_range("2018-01-01", periods=N_WEEKS * 5, freq="B")

    beta = rng.randn(N_TICKERS, 3) * 0.8
    daily_ret = (rng.randn(len(daily_idx), 3) * 0.008 @ beta.T
                 + rng.randn(len(daily_idx), N_TICKERS) * 0.004)
    prices = pd.DataFrame(100 * np.cumprod(1 + daily_ret, axis=0),
                          index=daily_idx, columns=tickers)
    daily, weekly = compute_returns(prices)

    prices.to_parquet(data_dir / "prices.parquet")
    daily.to_parquet(data_dir / "returns_daily.parquet")
    weekly.to_parquet(data_dir / "returns_weekly.parquet")
    pd.DataFrame({"vix": 15 + np.abs(np.cumsum(rng.randn(len(daily_idx)) * 0.05)),
                  "treasury_10y": 2 + np.cumsum(rng.randn(len(daily_idx)) * 0.01)},
                 index=daily_idx).to_parquet(data_dir / "macro.parquet")
    pd.DataFrame({"ticker": tickers,
                  "sector": ["Information Technology"] * N_TICKERS}
                 ).to_parquet(data_dir / "constituents.parquet")

    spec_path = root / "worker_test.yaml"
    spec_path.write_text(SPEC_YAML)

    flags = {"cache_dir": output_dir / "cache", "garch_jobs": 1,
             "verbose": False}
    return spec_path, output_dir, flags


def _weights(output_dir, name):
    return pd.read_parquet(output_dir / "backtest_compare" / "worker_test"
                           / name / "backtest" / "oos_weights.parquet")


class TestWorker:
    def test_sequential_and_parallel_agree(self, experiment):
        spec_path, output_dir, flags = experiment

        sequential = [run_strategy(spec_path, name, output_dir, flags)
                      for name in STRATEGIES]
        seq_weights = {name: _weights(output_dir, name) for name in STRATEGIES}

        parallel = Parallel(n_jobs=2, backend="loky")(
            delayed(run_strategy)(spec_path, name, output_dir, flags)
            for name in STRATEGIES)

        assert [r["name"] for r in parallel] == STRATEGIES
        for seq, par in zip(sequential, parallel):
            pd.testing.assert_series_equal(seq["returns"], par["returns"])
            pd.testing.assert_series_equal(seq["ew_bench"], par["ew_bench"])
            pd.testing.assert_frame_equal(seq_weights[par["name"]],
                                          _weights(output_dir, par["name"]))

    def test_worker_result_shape(self, experiment):
        spec_path, output_dir, flags = experiment
        result = run_strategy(spec_path, "macro", output_dir, flags)

        assert result["name"] == "macro"
        assert result["returns"].name == "macro"
        assert len(result["returns"]) > 0
        assert result["ew_bench"].name == "EW Benchmark"
        assert result["elapsed"] > 0

        weights = _weights(output_dir, "macro")
        assert weights.shape[1] == N_TICKERS
        assert not weights.isna().any().any()

    def test_worker_accepts_a_preloaded_data_dict(self, experiment):
        """The sequential path passes data in; results must not depend on that."""
        from pipeline.data import DataConfig, load_data

        spec_path, output_dir, flags = experiment
        data = load_data(output_dir, DataConfig(start_date="2018-01-01"))

        loaded = run_strategy(spec_path, "risk_only", output_dir, flags, data=data)
        reloaded = run_strategy(spec_path, "risk_only", output_dir, flags)
        pd.testing.assert_series_equal(loaded["returns"], reloaded["returns"])


# ---------------------------------------------------------------------------
# The selection / holdout print block
# ---------------------------------------------------------------------------

class TestWindowSummary:
    """``_window_summary`` reads three tables that do not share an index.

    The benchmark columns have no relative row and only strategies with risk
    diagnostics have a risk row, so letting pandas align the columns itself
    produces a *sorted* union index — which silently replaces the ranking with
    alphabetical order. These tests pin the ranked order instead.
    """

    @staticmethod
    def _tables():
        ranked = ["Zulu", "Alpha", "Mike"]                    # deliberately not sorted
        absolute = pd.DataFrame({"Sharpe": [0.9, 0.8, 0.7],
                                 "Max Drawdown": [-10.0, -20.0, -30.0],
                                 "Avg Turnover": [25.0, 26.0, 27.0]}, index=ranked)
        # No row for "Mike": a benchmark column gets no relative row.
        relative = pd.DataFrame({"Info Ratio": [0.5, 0.4],
                                 "Info Ratio vs Floor": [0.3, 0.2]},
                                index=["Zulu", "Alpha"])
        # Only one row: benchmarks write no risk diagnostics.
        risk = pd.DataFrame({"Vol Bias": [1.02]}, index=["Alpha"])
        return absolute, relative, risk

    def test_rows_keep_the_ranked_order(self):
        summary = run_experiment._window_summary(self._tables(), "Floor")
        assert list(summary.index) == ["Zulu", "Alpha", "Mike"]

    def test_missing_rows_are_nan_not_dropped(self):
        summary = run_experiment._window_summary(self._tables(), "Floor")
        assert np.isnan(summary.loc["Mike", "IR"])           # no relative row
        assert np.isnan(summary.loc["Zulu", "VolBias"])      # no risk row
        assert summary.loc["Alpha", "VolBias"] == 1.02
        assert summary.loc["Zulu", "IR/floor"] == 0.3

    def test_columns_are_the_six_in_order(self):
        summary = run_experiment._window_summary(self._tables(), "Floor")
        assert list(summary.columns) == ["Sharpe", "IR", "IR/floor",
                                         "VolBias", "MaxDD", "Turn"]

    def test_no_extra_benchmark_drops_only_that_column(self):
        summary = run_experiment._window_summary(self._tables(), "")
        assert "IR/floor" not in summary.columns
        assert list(summary.index) == ["Zulu", "Alpha", "Mike"]

    def test_nothing_printed_without_both_windows(self, capsys):
        """A spec with no holdout date has one window and no block to print."""
        run_experiment._print_windows({FULL: self._tables()})
        assert capsys.readouterr().out == ""

    def test_both_windows_print_side_by_side(self, capsys):
        windows = {SELECTION: self._tables(), HOLDOUT: self._tables(),
                   FULL: self._tables()}
        run_experiment._print_windows(windows)
        printed = capsys.readouterr().out
        assert "SELECTION vs HOLDOUT" in printed
        assert "ranked on the selection window only" in printed
        # The ranked order survives into the printed table.
        assert printed.index("Zulu") < printed.index("Alpha") < printed.index("Mike")
