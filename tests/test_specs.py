"""Tests for the specs module: schema + loader."""
import json
import tempfile
from pathlib import Path

import pytest
import yaml

from pipeline.specs import (
    BacktestSpec,
    CovarianceSpec,
    DataSpec,
    ExperimentSpec,
    ReturnSpec,
    deep_merge,
    load_spec,
    load_spec_from_dict,
    resolve_strategy,
)


# ---------------------------------------------------------------------------
# deep_merge
# ---------------------------------------------------------------------------

class TestDeepMerge:
    def test_flat(self):
        assert deep_merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}

    def test_override(self):
        assert deep_merge({"a": 1}, {"a": 2}) == {"a": 2}

    def test_nested(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        over = {"a": {"y": 99}}
        result = deep_merge(base, over)
        assert result == {"a": {"x": 1, "y": 99}, "b": 3}

    def test_no_mutation(self):
        base = {"a": {"x": 1}}
        over = {"a": {"y": 2}}
        deep_merge(base, over)
        assert base == {"a": {"x": 1}}


# ---------------------------------------------------------------------------
# Schema defaults
# ---------------------------------------------------------------------------

class TestSchemaDefaults:
    def test_data_spec_defaults(self):
        d = DataSpec()
        assert d.source == "sp500"
        assert d.start_date == "2010-01-01"
        assert d.min_price == 1.0

    def test_covariance_spec_defaults(self):
        c = CovarianceSpec()
        assert c.method == "data_factor_model"
        assert c.factors.n_factors == 10
        assert c.exposure.method == "kalman"
        assert c.idiosyncratic.method == "garch"
        assert c.shrinkage.jse_pc1 is False

    def test_return_spec_defaults(self):
        r = ReturnSpec()
        assert r.method == "bl"
        assert r.frequency == "weekly"
        assert r.params == {}

    def test_backtest_spec_defaults(self):
        b = BacktestSpec()
        assert b.strategy == "meanvar"
        assert b.risk_aversion == 3.0
        assert b.constraints.long_only is True


# ---------------------------------------------------------------------------
# Loader: YAML
# ---------------------------------------------------------------------------

SAMPLE_YAML = """
experiment:
  name: test_experiment
  output_subdir: test_out

  data:
    source: sp500
    start_date: "2010-01-01"
    use_historical_constituents: true
    min_price: 1.0

  defaults:
    covariance:
      method: data_factor_model
      factors:
        n_factors: 10
        var_threshold: 0.80
      exposure:
        method: kalman
        burn_in: 104
      idiosyncratic:
        method: garch
        p: 1
        o: 1
        q: 1
        refit_freq: 13
    returns:
      method: robust_kalman
      frequency: daily
      params:
        q_scale: 1.0e-6
        a_diag: 0.99
        burn_in: 26
        df: 3
    backtest:
      strategy: meanvar
      window_weeks: 104
      rebalance_freq: 2
      risk_aversion: 15.0
      tc_penalty: 0.0002
      constraints:
        long_only: true
        max_position: 0.03
        turnover_limit: 0.30

  strategies:
    "Baseline":
      {}

    "RA18":
      backtest:
        risk_aversion: 18.0

    "3yr window":
      covariance:
        exposure:
          burn_in: 78
      returns:
        params:
          burn_in: 39
      backtest:
        window_weeks: 156
"""


class TestLoadYAML:
    @pytest.fixture
    def spec_path(self, tmp_path):
        p = tmp_path / "test.yaml"
        p.write_text(SAMPLE_YAML)
        return p

    def test_load_basic(self, spec_path):
        spec = load_spec(spec_path)
        assert isinstance(spec, ExperimentSpec)
        assert spec.name == "test_experiment"
        assert spec.output_subdir == "test_out"

    def test_data(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.data.source == "sp500"
        assert spec.data.use_historical_constituents is True

    def test_covariance_defaults(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.covariance.method == "data_factor_model"
        assert spec.covariance.factors.n_factors == 10
        assert spec.covariance.exposure.burn_in == 104

    def test_return_defaults(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.returns.method == "robust_kalman"
        assert spec.returns.frequency == "daily"
        assert spec.returns.params["df"] == 3

    def test_backtest_defaults(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.backtest.window_weeks == 104
        assert spec.backtest.risk_aversion == 15.0
        assert spec.backtest.constraints.max_position == 0.03

    def test_strategies_present(self, spec_path):
        spec = load_spec(spec_path)
        assert "Baseline" in spec.strategies
        assert "RA18" in spec.strategies
        assert "3yr window" in spec.strategies


# ---------------------------------------------------------------------------
# resolve_strategy
# ---------------------------------------------------------------------------

class TestResolveStrategy:
    @pytest.fixture
    def spec(self, tmp_path):
        p = tmp_path / "test.yaml"
        p.write_text(SAMPLE_YAML)
        return load_spec(p)

    def test_baseline_inherits_defaults(self, spec):
        cov, ret, bt = resolve_strategy(spec, "Baseline")
        assert cov.exposure.burn_in == 104
        assert ret.params["df"] == 3
        assert bt.risk_aversion == 15.0

    def test_ra18_override(self, spec):
        cov, ret, bt = resolve_strategy(spec, "RA18")
        assert bt.risk_aversion == 18.0
        # Other defaults preserved
        assert bt.window_weeks == 104
        assert ret.method == "robust_kalman"

    def test_3yr_deep_merge(self, spec):
        cov, ret, bt = resolve_strategy(spec, "3yr window")
        # Overridden
        assert cov.exposure.burn_in == 78
        assert ret.params["burn_in"] == 39
        assert bt.window_weeks == 156
        # Defaults preserved
        assert cov.exposure.method == "kalman"
        assert ret.params["df"] == 3
        assert bt.risk_aversion == 15.0


# ---------------------------------------------------------------------------
# Loader: JSON
# ---------------------------------------------------------------------------

class TestLoadJSON:
    def test_json_round_trip(self, tmp_path):
        d = {
            "experiment": {
                "name": "json_test",
                "data": {"source": "parquet_dir", "path": "./data"},
                "defaults": {
                    "returns": {"method": "bl"},
                    "backtest": {"risk_aversion": 5.0},
                },
                "strategies": {"Only": {}},
            }
        }
        p = tmp_path / "test.json"
        p.write_text(json.dumps(d))
        spec = load_spec(p)
        assert spec.name == "json_test"
        assert spec.data.source == "parquet_dir"
        assert spec.returns.method == "bl"
        assert spec.backtest.risk_aversion == 5.0


# ---------------------------------------------------------------------------
# load_spec_from_dict
# ---------------------------------------------------------------------------

class TestLoadFromDict:
    def test_from_dict(self):
        d = {
            "name": "dict_test",
            "defaults": {
                "covariance": {"method": "sample_covariance"},
                "returns": {"method": "risk_only"},
            },
            "strategies": {"A": {}},
        }
        spec = load_spec_from_dict(d)
        assert spec.covariance.method == "sample_covariance"
        assert spec.returns.method == "risk_only"
