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

from pipeline.data.universe import compute_returns
from run_experiment import run_strategy

N_TICKERS = 30
N_WEEKS = 180
STRATEGIES = ["bl", "risk_only"]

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
      exposure: { burn_in: 0 }
      idiosyncratic: { method: sample }
    returns:
      method: bl
      frequency: weekly
    backtest:
      strategy: meanvar
      window_weeks: 60
      rebalance_freq: 8
      risk_aversion: 3.0
      constraints: { long_only: true, max_position: 0.2 }

  strategies:
    bl: {}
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

    flags = {"cache_dir": output_dir / "cache" / "garch", "garch_jobs": 1,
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
        result = run_strategy(spec_path, "bl", output_dir, flags)

        assert result["name"] == "bl"
        assert result["returns"].name == "bl"
        assert len(result["returns"]) > 0
        assert result["ew_bench"].name == "EW Benchmark"
        assert result["elapsed"] > 0

        weights = _weights(output_dir, "bl")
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
