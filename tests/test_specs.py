"""Tests for the specs module: schema + loader (including legacy key mapping)."""
import json
from dataclasses import replace

import pytest

from pipeline.estimation.factor_cov import build_factor_cov
from pipeline.specs import (
    BacktestSpec,
    CalibrationSpec,
    ConstraintsSpec,
    CovarianceSpec,
    DataSpec,
    EvaluationSpec,
    ExperimentSpec,
    FactorModelSpec,
    FrameSpec,
    IdiosyncraticSpec,
    ReturnSpec,
    deep_merge,
    load_spec,
    load_spec_from_dict,
    resolve_strategy,
)
from pipeline.specs.loader import _build_return_spec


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
        assert d.price_source == "yfinance"
        assert not hasattr(d, "ibkr_base_url")


    def test_evaluation_spec_defaults(self):
        e = EvaluationSpec()
        assert e.benchmark == "spy"
        assert e.extra_benchmarks == []
        assert e.rank_by == "Info Ratio"
        assert e.risk_free == "treasury_3m"

    def test_extra_benchmarks_are_not_shared_between_specs(self):
        first = EvaluationSpec()
        first.extra_benchmarks.append("LO minvar tradable")
        assert EvaluationSpec().extra_benchmarks == []

    def test_experiment_spec_has_an_evaluation_block(self):
        assert ExperimentSpec().evaluation == EvaluationSpec()


# ---------------------------------------------------------------------------
# Loader: the evaluation block
# ---------------------------------------------------------------------------

class TestEvaluationBlock:
    def test_absent_block_gives_defaults(self, tmp_path):
        p = tmp_path / "test.yaml"
        p.write_text(SAMPLE_YAML)
        assert load_spec(p).evaluation == EvaluationSpec()

    def test_round_trip_from_yaml(self, tmp_path):
        p = tmp_path / "eval.yaml"
        p.write_text("""
experiment:
  name: eval_test
  evaluation:
    benchmark: qqq
    rank_by: Sharpe
    risk_free: ""
  strategies:
    Only: {}
""")
        evaluation = load_spec(p).evaluation
        assert evaluation.benchmark == "qqq"
        assert evaluation.rank_by == "Sharpe"
        assert evaluation.risk_free == ""

    def test_extra_benchmarks_list_survives_the_loader(self, tmp_path):
        p = tmp_path / "extra.yaml"
        p.write_text("""
experiment:
  name: extra_test
  evaluation:
    extra_benchmarks: ["LO minvar tradable", "qqq"]
  strategies:
    Only: {}
""")
        evaluation = load_spec(p).evaluation
        assert evaluation.extra_benchmarks == ["LO minvar tradable", "qqq"]
        assert evaluation.benchmark == "spy"        # the primary one is untouched

    def test_partial_block_keeps_the_other_defaults(self):
        spec = load_spec_from_dict({"name": "t", "evaluation": {"benchmark": "equal"}})
        assert spec.evaluation.benchmark == "equal"
        assert spec.evaluation.rank_by == "Info Ratio"

    def test_unknown_keys_are_dropped(self):
        spec = load_spec_from_dict({"name": "t",
                                    "evaluation": {"benchmark": "equal", "nope": 1}})
        assert spec.evaluation.benchmark == "equal"
        assert not hasattr(spec.evaluation, "nope")


class TestLegacyPriceSource:
    def test_ibkr_maps_to_yfinance_with_warning(self):
        with pytest.warns(UserWarning, match="ibkr"):
            spec = load_spec_from_dict(
                {"data": {"price_source": "ibkr",
                          "ibkr_base_url": "https://localhost:5001/v1/api"}})
        assert spec.data.price_source == "yfinance"

    def test_alpaca_is_untouched(self):
        spec = load_spec_from_dict({"data": {"price_source": "alpaca"}})
        assert spec.data.price_source == "alpaca"

    def test_covariance_spec_defaults(self):
        c = CovarianceSpec()
        assert c.method == "characteristic"
        assert c.factor_model.method == "pca"
        assert c.factor_model.n_factors == 5
        assert c.factor_model.jse_pc1 is False
        assert c.factor_model.half_life is None
        assert c.exposure.method == "raw"
        assert not hasattr(c.exposure, "burn_in")
        assert c.factor_cov.method == "vix"
        assert c.factor_cov.ledoit_wolf is False
        # None on the factor covariance means "the estimator's own default" — 26
        # weeks for ewma/ogarch/dcc, and no decay at all (a plain sample F) for vix.
        assert c.factor_cov.half_life is None
        # One exponent per block of F since 2026-09-18 — the named
        # characteristic block and the residual PCA block. ``gamma`` is what a
        # model with no blocks (plain PCA) falls back to.
        assert c.factor_cov.gamma == 1.0
        assert (c.factor_cov.gamma_named, c.factor_cov.gamma_pca) == (1.25, 0.75)
        # Telling the market column apart from the sector / style tilts is an
        # instrument and is NOT part of the default: all three `*_market`
        # fields are None, which is "inherit the named block".
        assert (c.factor_cov.gamma_market, c.factor_cov.gamma_calm_market,
                c.factor_cov.gamma_tail_market) == (None, None, None)
        # Nor is giving the sub-industry block its own body exponent: null
        # means "inherit ``gamma_named``", which is what those 38 columns took
        # before the field existed.
        assert c.factor_cov.gamma_industry is None
        assert c.factor_cov.gamma_tail is None       # the convex option is off
        assert (c.factor_cov.gamma_tail_named, c.factor_cov.gamma_tail_industry,
                c.factor_cov.gamma_tail_pca) == (None, None, None)
        # The "simple model", the default since 2026-09-20: a steeper VIX
        # response below the calm knot over the NAMED block only, the named
        # block's correlations pulled 0.15 toward the identity, its
        # eigenvalues nonlinearly shrunk, and the residual PCA block's
        # variances debiased. `gamma_calm_industry` and `gamma_calm_pca` stay
        # None, which means no calm term at all on those two blocks — the
        # sub-industries are under-forecast in calm weeks where the market is
        # over-forecast, and the residual PCA block asks for no steepening.
        assert c.factor_cov.gamma_calm is None       # the per-block ones carry it
        assert c.factor_cov.gamma_calm_named == 2.5
        assert (c.factor_cov.gamma_calm_industry, c.factor_cov.gamma_calm_pca) == (None, None)
        assert (c.factor_cov.knot_calm, c.factor_cov.width_calm) == (1.0, None)
        assert c.factor_cov.corr_shrink == 0.15
        assert c.factor_cov.eig_shrink == "nonlinear"
        # The per-direction version of `corr_shrink` is an instrument and is
        # NOT part of the default: off, and exempting R's leading eigenvalue
        # when it is turned on.
        assert c.factor_cov.corr_eig_shrink == "none"
        assert c.factor_cov.corr_eig_exempt_leading is True
        assert c.factor_model.pca_variance == "debiased"
        # `half_life: None` above is no decay at all for `vix` — a plain
        # sample base F. It is a hand-set constant wherever it is set and has
        # never been fitted; the EWMA base was scored and rejected.
        assert c.factor_cov.half_life is None
        assert (c.factor_cov.p, c.factor_cov.o, c.factor_cov.q) == (1, 1, 1)
        assert c.factor_cov.refit_freq == 13
        assert c.idiosyncratic.method == "garch"
        assert c.idiosyncratic.refit_freq == 13
        # None on both = measure the daily -> weekly variance scale on the
        # window; a number would pin it (5.0 is the i.i.d. convention).
        assert c.factor_cov.weekly_scale is None
        assert c.idiosyncratic.weekly_scale is None
        assert c.residual.method == "none"
        assert c.calibration.method == "none"
        assert c.sector_stress.enabled is False

    def test_covariance_sub_specs_are_independent(self):
        a, b = CovarianceSpec(), CovarianceSpec()
        a.factor_model.n_factors = 3
        assert b.factor_model.n_factors == 5

    def test_return_spec_defaults(self):
        r = ReturnSpec()
        assert r.method == "bl"
        assert r.frequency == "weekly"
        assert r.params == {}

    def test_backtest_spec_defaults(self):
        b = BacktestSpec()
        assert b.strategy == "meanvar"
        assert b.risk_aversion == 3.0
        assert b.warmup_weeks == 104
        assert b.constraints.long_only is True
        # None (off) by default: meaningless for a factor model with a market
        # intercept column (||B'w||_inf >= sum(w) = 1), still available and
        # useful for PCA-family models by setting it explicitly.
        assert b.constraints.factor_exp_limit is None
        assert ConstraintsSpec().factor_exp_limit is None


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
      method: pca_kalman
      factor_model:
        n_factors: 10
      exposure:
        method: kalman
      factor_cov:
        method: sample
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
      warmup_weeks: 90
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
        assert spec.covariance.method == "pca_kalman"
        assert spec.covariance.factor_model.n_factors == 10
        assert spec.covariance.factor_cov.method == "sample"

    def test_return_defaults(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.returns.method == "robust_kalman"
        assert spec.returns.frequency == "daily"
        assert spec.returns.params["df"] == 3

    def test_backtest_defaults(self, spec_path):
        spec = load_spec(spec_path)
        assert spec.backtest.window_weeks == 104
        assert spec.backtest.risk_aversion == 15.0
        assert spec.backtest.warmup_weeks == 90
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
        assert bt.warmup_weeks == 90
        assert ret.params["df"] == 3
        assert bt.risk_aversion == 15.0

    def test_ra18_override(self, spec):
        cov, ret, bt = resolve_strategy(spec, "RA18")
        assert bt.risk_aversion == 18.0
        # Other defaults preserved
        assert bt.window_weeks == 104
        assert ret.method == "robust_kalman"

    def test_3yr_deep_merge(self, spec):
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            cov, ret, bt = resolve_strategy(spec, "3yr window")
        # Overridden
        assert bt.warmup_weeks == 78              # legacy exposure.burn_in override
        assert ret.params["burn_in"] == 39
        assert bt.window_weeks == 156
        # Defaults preserved
        assert cov.exposure.method == "kalman"
        assert cov.factor_model.n_factors == 10
        assert ret.params["df"] == 3
        assert bt.risk_aversion == 15.0


# ---------------------------------------------------------------------------
# Legacy key mapping (old experiment YAMLs must keep working)
# ---------------------------------------------------------------------------

def _cov_from(d: dict) -> CovarianceSpec:
    spec = load_spec_from_dict({"name": "t", "defaults": {"covariance": d},
                                "strategies": {"A": {}}})
    return spec.covariance


class TestLegacyCovarianceKeys:
    def test_factors_n_factors(self):
        cov = _cov_from({"factors": {"n_factors": 5}})
        assert cov.factor_model.n_factors == 5
        assert cov.factor_model.method == "pca"

    def test_shrinkage_split_across_sub_specs(self):
        cov = _cov_from({"shrinkage": {"jse_pc1": True, "ledoit_wolf": True,
                                       "shrink_all_pcs": True, "lw_alpha": 0.3}})
        assert cov.factor_model.jse_pc1 is True
        assert cov.factor_model.shrink_all_pcs is True
        assert cov.factor_cov.ledoit_wolf is True
        assert cov.factor_cov.lw_alpha == 0.3

    def test_data_factor_model_alias(self):
        assert _cov_from({"method": "data_factor_model"}).method == "pca"

    def test_poet_flat_keys(self):
        cov = _cov_from({"method": "poet", "poet_C": 0.25, "poet_n_resid_factors": 10})
        assert cov.method == "poet"
        assert cov.residual.C == 0.25
        assert cov.residual.n_factors == 10

    def test_exposure_pca_raw_alias(self):
        assert _cov_from({"exposure": {"method": "pca_raw"}}).exposure.method == "raw"

    def test_unknown_keys_go_to_params(self):
        cov = _cov_from({"method": "my_custom", "widget_size": 7})
        assert cov.method == "my_custom"
        assert cov.params["widget_size"] == 7

    def test_sector_stress_bare_true(self):
        assert _cov_from({"sector_stress": True}).sector_stress.enabled is True

    def test_legacy_override_deep_merged_over_new_defaults(self):
        """A strategy override written with legacy keys must still resolve when the
        defaults are written in the new sub-spec style."""
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            spec = load_spec_from_dict({
                "name": "t",
                "defaults": {
                    "covariance": {
                        "method": "pca_kalman",
                        "factor_model": {"n_factors": 10},
                        "exposure": {"method": "kalman", "burn_in": 104},
                    },
                },
                "strategies": {
                    "legacy": {"covariance": {
                        "method": "poet",
                        "factors": {"n_factors": 4},
                        "poet_C": 0.25,
                        "exposure": {"method": "pca_raw"},
                        "shrinkage": {"ledoit_wolf": True},
                    }},
                },
            })
        cov, _, bt = resolve_strategy(spec, "legacy")
        assert cov.method == "poet"
        assert cov.factor_model.n_factors == 4     # legacy key wins over the default
        assert cov.exposure.method == "raw"
        assert bt.warmup_weeks == 104              # default preserved (lifted from exposure.burn_in)
        assert cov.residual.C == 0.25
        assert cov.factor_cov.ledoit_wolf is True


# ---------------------------------------------------------------------------
# Legacy exposure.burn_in -> backtest.warmup_weeks
# ---------------------------------------------------------------------------

class TestLegacyWarmupWeeks:
    def test_defaults_level_warns_and_maps(self):
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            spec = load_spec_from_dict({
                "name": "t",
                "defaults": {"covariance": {"exposure": {"burn_in": 78}}},
            })
        assert spec.backtest.warmup_weeks == 78

    def test_strategy_override_warns_and_maps(self):
        spec = load_spec_from_dict({
            "name": "t",
            "strategies": {"legacy": {"covariance": {"exposure": {"burn_in": 78}}}},
        })
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            _, _, bt = resolve_strategy(spec, "legacy")
        assert bt.warmup_weeks == 78

    def test_explicit_warmup_weeks_wins_over_legacy_at_defaults_level(self):
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            spec = load_spec_from_dict({
                "name": "t",
                "defaults": {
                    "covariance": {"exposure": {"burn_in": 78}},
                    "backtest": {"warmup_weeks": 50},
                },
            })
        assert spec.backtest.warmup_weeks == 50

    def test_explicit_warmup_weeks_wins_over_legacy_in_override(self):
        spec = load_spec_from_dict({
            "name": "t",
            "strategies": {"legacy": {
                "covariance": {"exposure": {"burn_in": 78}},
                "backtest": {"warmup_weeks": 50},
            }},
        })
        with pytest.warns(UserWarning, match="exposure.burn_in"):
            _, _, bt = resolve_strategy(spec, "legacy")
        assert bt.warmup_weeks == 50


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


# ---------------------------------------------------------------------------
# Component params pass-through (undeclared keys reach custom implementations)
# ---------------------------------------------------------------------------

class TestComponentParams:
    def test_undeclared_key_goes_to_component_params(self):
        cov = _cov_from({"factor_cov": {"method": "my_method", "lam": 0.5}})
        assert cov.factor_cov.method == "my_method"
        assert cov.factor_cov.params == {"lam": 0.5}

    def test_explicit_params_mapping_merges_with_undeclared_keys(self):
        cov = _cov_from({"factor_cov": {"method": "my_method",
                                        "params": {"lam": 0.5},
                                        "halflife": 12}})
        assert cov.factor_cov.params == {"lam": 0.5, "halflife": 12}

    def test_declared_fields_stay_out_of_params(self):
        cov = _cov_from({"factor_cov": {"method": "sample", "ledoit_wolf": True}})
        assert cov.factor_cov.ledoit_wolf is True
        assert cov.factor_cov.params == {}

    def test_eig_shrink_is_a_declared_field_defaulting_on(self):
        """On since 2026-09-20, and a spec can still pin it back off."""
        assert _cov_from({}).factor_cov.eig_shrink == "nonlinear"
        cov = _cov_from({"factor_cov": {"method": "vix", "eig_shrink": "none"}})
        assert cov.factor_cov.eig_shrink == "none"
        assert cov.factor_cov.params == {}

    def test_corr_shrink_is_a_declared_field_defaulting_on(self):
        assert _cov_from({}).factor_cov.corr_shrink == 0.15
        cov = _cov_from({"factor_cov": {"method": "vix", "corr_shrink": 0.0}})
        assert cov.factor_cov.corr_shrink == 0.0
        assert cov.factor_cov.params == {}

    def test_corr_eig_shrink_is_a_declared_field_defaulting_off(self):
        """The instrument: off unless a spec asks for it, with its own exemption."""
        assert _cov_from({}).factor_cov.corr_eig_shrink == "none"
        assert _cov_from({}).factor_cov.corr_eig_exempt_leading is True
        fc = _cov_from({"factor_cov": {"method": "vix",
                                       "corr_eig_shrink": "nonlinear",
                                       "corr_eig_exempt_leading": False}}).factor_cov
        assert fc.corr_eig_shrink == "nonlinear"
        assert fc.corr_eig_exempt_leading is False
        assert fc.params == {}

    def test_pca_variance_is_a_declared_field_defaulting_on(self):
        assert _cov_from({}).factor_model.pca_variance == "debiased"
        cov = _cov_from({"factor_model": {"pca_variance": "sample"}})
        assert cov.factor_model.pca_variance == "sample"
        assert cov.factor_model.params == {}

    def test_exposure_timing_is_a_declared_field_defaulting_to_lagged(self):
        """Since 2026-09-21 the default is the honest regression, r_t on X_{t-1}.

        ``contemporaneous`` stays reachable because every comparison spec
        scored before the flip pins it; ``lagged_styles``, the third value
        that existed for the length of that comparison, does not.
        """
        assert _cov_from({}).factor_model.exposure_timing == "lagged"
        for timing in ("lagged", "contemporaneous"):
            cov = _cov_from({"factor_model": {"exposure_timing": timing}})
            assert cov.factor_model.exposure_timing == timing
            assert cov.factor_model.params == {}     # declared, not a params key

    def test_lagged_styles_is_no_longer_a_value(self):
        """Removed with the flip; a spec that still names it fails loudly.

        The loader does not police ``Literal`` annotations -- the estimator
        does, when the spec reaches it -- so this asks the same question the
        run would.
        """
        from pipeline.estimation.base import build_covariance_estimator

        cov = _cov_from({"method": "characteristic",
                         "factor_model": {"exposure_timing": "lagged_styles"}})
        with pytest.raises(ValueError, match="exposure_timing"):
            build_covariance_estimator(cov)

    def test_exposure_timing_reaches_the_characteristic_model(self):
        """The spec field and the constructor argument are the same setting."""
        from pipeline.estimation.base import build_covariance_estimator

        cov = _cov_from({"method": "characteristic",
                         "factor_model": {"exposure_timing": "lagged"}})
        est = build_covariance_estimator(cov)
        assert est.factor_model.exposure_timing == "lagged"

    def test_calm_exponents_are_declared_fields(self):
        """Per block, and the named block is the only one on by default."""
        cov = _cov_from({"factor_cov": {"method": "vix", "gamma_calm_named": 2.0,
                                        "gamma_calm_industry": 1.5,
                                        "gamma_calm_pca": 1.0, "knot_calm": 0.9,
                                        "width_calm": 0.05}})
        fc = cov.factor_cov
        assert (fc.gamma_calm_named, fc.gamma_calm_industry,
                fc.gamma_calm_pca) == (2.0, 1.5, 1.0)
        assert (fc.knot_calm, fc.width_calm) == (0.9, 0.05)
        assert fc.params == {}

        off = _cov_from({"factor_cov": {"method": "vix",
                                        "gamma_calm_named": None}}).factor_cov
        assert off.gamma_calm_named is None          # a spec can pin it back off

    def test_market_exponents_are_declared_fields_and_reach_the_estimator(self):
        """`gamma_market` and its two hinge variants round-trip and are off by default."""
        from pipeline.estimation.factor_cov import build_factor_cov

        assert _cov_from({}).factor_cov.gamma_market is None
        cov = _cov_from({"factor_cov": {"method": "vix", "gamma_market": 1.5,
                                        "gamma_named": 0.85,
                                        "gamma_calm_market": 3.0,
                                        "gamma_tail_market": 2.0}})
        fc = cov.factor_cov
        assert (fc.gamma_market, fc.gamma_named) == (1.5, 0.85)
        assert (fc.gamma_calm_market, fc.gamma_tail_market) == (3.0, 2.0)
        assert fc.params == {}       # declared fields, not passed through params

        # And the constructor takes them: a dropped keyword would be a setting
        # that silently did not apply.
        est = build_factor_cov("vix", fc)
        assert (est.gamma_market, est.gamma_calm_market,
                est.gamma_tail_market) == (1.5, 3.0, 2.0)
        assert est.splits_market is True
        assert build_factor_cov("vix", _cov_from({}).factor_cov).splits_market is False

    def test_gamma_industry_is_a_declared_field_and_reaches_the_estimator(self):
        """The sub-industry block's own body exponent: off by default, round-trips."""
        from pipeline.estimation.factor_cov import build_factor_cov

        assert _cov_from({}).factor_cov.gamma_industry is None
        fc = _cov_from({"factor_cov": {"method": "vix", "gamma_market": 1.25,
                                       "gamma_named": 0.70,
                                       "gamma_industry": 3.0}}).factor_cov
        assert (fc.gamma_market, fc.gamma_named, fc.gamma_industry) == (1.25, 0.70, 3.0)
        assert fc.params == {}       # a declared field, not passed through params

        # And the constructor takes it: a dropped keyword would be a setting
        # that silently did not apply.
        est = build_factor_cov("vix", fc)
        assert est.gamma_industry == 3.0
        assert build_factor_cov("vix", _cov_from({}).factor_cov).gamma_industry is None

    def test_regime_fields_are_declared_and_off_by_default(self):
        """The regime layer: flat ``regime_*`` fields, like every other dial."""
        assert _cov_from({}).factor_cov.regime_method == "none"
        fc = _cov_from({"factor_cov": {
            "method": "vix", "regime_method": "vix_soft",
            "regime_threshold": 1.3, "regime_hysteresis": 0.2,
            "regime_width": 0.05, "regime_replace_exponent": True}}).factor_cov
        assert fc.regime_method == "vix_soft"
        assert (fc.regime_threshold, fc.regime_hysteresis, fc.regime_width) == (1.3, 0.2, 0.05)
        assert fc.regime_replace_exponent is True
        assert fc.params == {}        # declared, so nothing falls through to params

    def test_regime_fields_round_trip_through_a_strategy_override(self, tmp_path):
        """A per-strategy override merges onto the defaults and reaches the estimator."""
        path = tmp_path / "regime.yaml"
        path.write_text(
            "experiment:\n"
            "  name: t\n"
            "  defaults:\n"
            "    covariance:\n"
            "      method: characteristic\n"
            "      factor_cov: { method: vix, regime_threshold: 1.6 }\n"
            "  strategies:\n"
            "    A: {}\n"
            "    B:\n"
            "      covariance:\n"
            "        factor_cov: { regime_method: vix_state }\n")
        spec = load_spec(path)
        a = resolve_strategy(spec, "A")[0].factor_cov
        b = resolve_strategy(spec, "B")[0].factor_cov
        assert (a.regime_method, a.regime_threshold) == ("none", 1.6)
        # the override adds the method without losing the defaults' threshold
        assert (b.regime_method, b.regime_threshold) == ("vix_state", 1.6)

        estimator = build_factor_cov("vix", replace(b, industry_cov="diagonal"))
        assert estimator.regime.method == "vix_state"
        assert estimator.regime.threshold == 1.6

    def test_every_component_block_passes_params_through(self):
        cov = _cov_from({
            "factor_model": {"method": "m", "a": 1},
            "exposure": {"method": "m", "b": 2},
            "factor_cov": {"method": "m", "c": 3},
            "idiosyncratic": {"method": "m", "d": 4},
            "residual": {"method": "m", "e": 5},
        })
        assert cov.factor_model.params == {"a": 1}
        assert cov.exposure.params == {"b": 2}
        assert cov.factor_cov.params == {"c": 3}
        assert cov.idiosyncratic.params == {"d": 4}
        assert cov.residual.params == {"e": 5}

    def test_legacy_keys_do_not_leak_into_params(self):
        """The legacy flat keys still map to their fields, not to params."""
        cov = _cov_from({"method": "poet", "poet_C": 0.25,
                         "factors": {"n_factors": 5},
                         "shrinkage": {"ledoit_wolf": True}})
        assert cov.residual.C == 0.25 and cov.residual.params == {}
        assert cov.factor_model.n_factors == 5 and cov.factor_model.params == {}
        assert cov.factor_cov.ledoit_wolf is True and cov.factor_cov.params == {}

    def test_strategy_override_deep_merges_params(self):
        spec = load_spec_from_dict({
            "name": "t",
            "defaults": {"covariance": {"factor_cov": {"method": "ewma", "lam": 0.97}}},
            "strategies": {
                "slow": {"covariance": {"factor_cov": {"params": {"floor": 1e-8}}}},
                "fast": {"covariance": {"factor_cov": {"lam": 0.90}}},
            },
        })
        assert spec.covariance.factor_cov.params == {"lam": 0.97}

        slow, _, _ = resolve_strategy(spec, "slow")
        assert slow.factor_cov.params == {"lam": 0.97, "floor": 1e-8}

        fast, _, _ = resolve_strategy(spec, "fast")
        assert fast.factor_cov.params == {"lam": 0.90}


# ---------------------------------------------------------------------------
# Idiosyncratic block — the specific-risk shrinkage settings
# ---------------------------------------------------------------------------

class TestIdiosyncraticShrinkage:
    def test_defaults_are_a_no_op(self):
        idio = IdiosyncraticSpec()
        assert idio.shrink == "none"
        assert idio.shrink_q == 0.1
        assert idio.shrink_groups == "sector_vol"

    def test_it_is_part_of_the_covariance_defaults(self):
        assert CovarianceSpec().idiosyncratic == IdiosyncraticSpec()

    def test_round_trip_from_yaml(self, tmp_path):
        p = tmp_path / "dshrink.yaml"
        p.write_text("""
experiment:
  name: dshrink_test
  defaults:
    covariance:
      method: pca
      idiosyncratic:
        refit_freq: 13
        shrink: group
        shrink_q: 0.2
        shrink_groups: sector
  strategies:
    "Shrunk": {}
    "Plain":
      covariance:
        idiosyncratic: { shrink: none }
""")
        spec = load_spec(p)
        assert spec.covariance.idiosyncratic.shrink == "group"

        shrunk = resolve_strategy(spec, "Shrunk")[0].idiosyncratic
        assert (shrunk.shrink, shrunk.shrink_q, shrunk.shrink_groups) == (
            "group", 0.2, "sector")
        assert shrunk.refit_freq == 13

        # An override deep-merges, so switching the shrinkage off keeps the rest.
        plain = resolve_strategy(spec, "Plain")[0].idiosyncratic
        assert plain.shrink == "none"
        assert plain.shrink_q == 0.2 and plain.refit_freq == 13

    def test_the_settings_stay_out_of_params(self):
        cov = _cov_from({"idiosyncratic": {"shrink": "group", "shrink_q": 0.05}})
        assert cov.idiosyncratic.shrink == "group"
        assert cov.idiosyncratic.shrink_q == 0.05
        assert cov.idiosyncratic.params == {}


# ---------------------------------------------------------------------------
# Calibration block
# ---------------------------------------------------------------------------

class TestCalibrationSpec:
    def test_defaults_are_a_no_op(self):
        c = CalibrationSpec()
        assert c.method == "none"
        assert c.window == 26
        assert c.mode == "total"
        assert (c.floor, c.cap) == (0.5, 2.0)
        assert c.params == {}

    def test_it_is_a_covariance_sub_spec(self):
        assert CovarianceSpec().calibration == CalibrationSpec()

    def test_round_trip_from_yaml(self, tmp_path):
        p = tmp_path / "vra.yaml"
        p.write_text("""
experiment:
  name: vra_test
  defaults:
    covariance:
      method: pca
      calibration:
        method: vra
        window: 52
        mode: blocks
        floor: 0.7
        cap: 1.8
  strategies:
    "Adjusted": {}
    "Plain":
      covariance:
        calibration: { method: none }
""")
        spec = load_spec(p)
        assert spec.covariance.calibration.method == "vra"

        adjusted = resolve_strategy(spec, "Adjusted")[0].calibration
        assert adjusted.method == "vra"
        assert adjusted.window == 52
        assert adjusted.mode == "blocks"
        assert (adjusted.floor, adjusted.cap) == (0.7, 1.8)

        # An override deep-merges, so switching the method off keeps the rest.
        plain = resolve_strategy(spec, "Plain")[0].calibration
        assert plain.method == "none"
        assert plain.window == 52

    def test_an_absent_block_gives_the_defaults(self):
        spec = load_spec_from_dict({"name": "t",
                                    "defaults": {"covariance": {"method": "pca"}}})
        assert spec.covariance.calibration == CalibrationSpec()

    def test_undeclared_keys_go_to_params(self):
        spec = load_spec_from_dict({"name": "t", "defaults": {"covariance": {
            "calibration": {"method": "vra", "something_custom": 3}}}})
        assert spec.covariance.calibration.params == {"something_custom": 3}


class TestFrameSpec:
    def test_defaults_are_off_with_mp_rank_and_jse_pc1_shrink(self):
        f = FrameSpec()
        assert f.enabled is False
        assert f.rank == "mp"
        assert f.shrink == "jse_pc1"
        assert f.mp_scale == 1.0

    def test_it_is_a_covariance_sub_spec(self):
        assert CovarianceSpec().frame == FrameSpec()

    def test_round_trip_from_yaml(self, tmp_path):
        p = tmp_path / "frame.yaml"
        p.write_text("""
experiment:
  name: frame_test
  defaults:
    covariance:
      method: characteristic
      frame:
        enabled: true
        rank: mp
        shrink: none
        mp_scale: 1.5
  strategies:
    "Framed": {}
    "Shrunk":
      covariance:
        frame: { shrink: jse_pc1 }
    "Off":
      covariance:
        frame: { enabled: false }
""")
        spec = load_spec(p)
        assert spec.covariance.frame.enabled is True

        framed = resolve_strategy(spec, "Framed")[0].frame
        assert (framed.rank, framed.mp_scale, framed.shrink) == ("mp", 1.5, "none")

        # An override deep-merges, so adding a shrinkage keeps the rank rule.
        shrunk = resolve_strategy(spec, "Shrunk")[0].frame
        assert (shrunk.enabled, shrunk.rank, shrunk.shrink) == (True, "mp", "jse_pc1")

        assert resolve_strategy(spec, "Off")[0].frame.enabled is False

    def test_an_absent_block_gives_the_defaults(self):
        spec = load_spec_from_dict({"name": "t",
                                    "defaults": {"covariance": {"method": "pca"}}})
        assert spec.covariance.frame == FrameSpec()

    def test_a_bare_true_turns_it_on(self):
        """``frame: true`` is the shorthand ``sector_stress`` already accepts."""
        spec = load_spec_from_dict({"name": "t",
                                    "defaults": {"covariance": {"frame": True}}})
        assert spec.covariance.frame.enabled is True


# ---------------------------------------------------------------------------
# returns.basis — the alpha model's own factor space
# ---------------------------------------------------------------------------

class TestReturnBasis:
    def test_default_is_none(self):
        assert ReturnSpec().basis is None
        assert _build_return_spec({"method": "macro_kalman"}).basis is None
        assert _build_return_spec({"method": "macro_kalman", "basis": None}).basis is None

    def test_built_as_a_factor_model_spec(self):
        spec = _build_return_spec({
            "method": "macro_kalman",
            "basis": {"method": "pca", "n_factors": 10, "half_life": 52},
        })
        assert isinstance(spec.basis, FactorModelSpec)
        assert (spec.basis.method, spec.basis.n_factors, spec.basis.half_life) \
            == ("pca", 10, 52)
        assert "basis" not in spec.params        # not folded into params

    def test_unknown_basis_key_goes_to_its_own_params(self):
        spec = _build_return_spec({"basis": {"method": "custom", "widget": 3}})
        assert spec.basis.params == {"widget": 3}

    def test_yaml_round_trip(self, tmp_path):
        path = tmp_path / "basis.yaml"
        path.write_text(
            "experiment:\n"
            "  name: basis_test\n"
            "  defaults:\n"
            "    returns:\n"
            "      method: macro_kalman\n"
            "      basis: { method: pca, n_factors: 10 }\n"
            "  strategies:\n"
            '    "char": { covariance: { method: characteristic } }\n'
            '    "own factors": { returns: { basis: null } }\n'
        )
        spec = load_spec(path)
        assert spec.returns.basis.method == "pca"
        assert spec.returns.basis.n_factors == 10

        # A strategy that only changes the covariance inherits the alpha basis.
        _, ret_char, _ = resolve_strategy(spec, "char")
        assert isinstance(ret_char.basis, FactorModelSpec)
        assert (ret_char.basis.method, ret_char.basis.n_factors) == ("pca", 10)

        # ... and one that sets it back to null forecasts in the risk model's.
        _, ret_own, _ = resolve_strategy(spec, "own factors")
        assert ret_own.basis is None


# ---------------------------------------------------------------------------
# The characteristic model's sub-industry block and rate_beta style
# ---------------------------------------------------------------------------

class TestIndustryBlockSpec:
    def test_defaults_are_on(self):
        """Both became defaults on 2026-09-19; ``industry_cov`` stayed diagonal."""
        from pipeline.estimation.characteristics import DEFAULT_STYLES, resolve_styles

        fm = FactorModelSpec()
        assert fm.industries is True
        assert fm.industry_min_members == 5
        # ``styles: None`` means the module's default set, which is now five.
        assert fm.styles is None
        assert resolve_styles(fm.styles) == DEFAULT_STYLES
        assert "rate_beta" in DEFAULT_STYLES
        # The block is on, but its covariance stays restricted: the full 56 x 56
        # named block was priced on 2026-09-19 and rejected.
        assert CovarianceSpec().factor_cov.industry_cov == "diagonal"

    def test_the_pre_2026_09_19_model_is_two_lines_of_spec(self, tmp_path):
        """A historical comparison pins the old column set; several specs do."""
        p = tmp_path / "pinned.yaml"
        p.write_text("""
experiment:
  name: pinned
  defaults:
    covariance:
      method: characteristic
      factor_model:
        industries: false
        styles: [beta, momentum, reversal, volatility]
  strategies:
    "Legacy": {}
""")
        fm = resolve_strategy(load_spec(p), "Legacy")[0].factor_model
        assert fm.industries is False
        assert fm.styles == ["beta", "momentum", "reversal", "volatility"]

    def test_round_trip_from_yaml(self, tmp_path):
        p = tmp_path / "industries.yaml"
        p.write_text("""
experiment:
  name: industry_test
  defaults:
    covariance:
      method: characteristic
      factor_model:
        n_factors: 5
        industries: true
        industry_min_members: 8
        styles: [beta, momentum, reversal, volatility, rate_beta]
  strategies:
    "With industries": {}
    "Full industry cov":
      covariance:
        factor_cov: { industry_cov: full }
    "Plain":
      covariance:
        factor_model: { industries: false, styles: null }
""")
        spec = load_spec(p)
        assert spec.covariance.factor_model.industries is True

        wide = resolve_strategy(spec, "With industries")[0]
        assert wide.factor_model.industries is True
        assert wide.factor_model.industry_min_members == 8
        assert wide.factor_model.styles[-1] == "rate_beta"
        assert wide.factor_cov.industry_cov == "diagonal"
        assert wide.factor_model.params == {}     # declared fields, not params

        # An override deep-merges, so the rest of the block survives it.
        full = resolve_strategy(spec, "Full industry cov")[0]
        assert full.factor_cov.industry_cov == "full"
        assert full.factor_model.industries is True

        plain = resolve_strategy(spec, "Plain")[0]
        assert plain.factor_model.industries is False
        assert plain.factor_model.industry_min_members == 8
        # ``styles: null`` is "the module's default set", not "no styles".
        assert plain.factor_model.styles is None

    def test_the_settings_reach_the_built_estimator(self):
        from pipeline.estimation import build_covariance_estimator

        spec = load_spec_from_dict({
            "experiment": {
                "name": "industry_build",
                "defaults": {"covariance": {
                    "method": "characteristic",
                    "factor_model": {"industries": True, "industry_min_members": 4},
                    "factor_cov": {"industry_cov": "full"},
                }},
                "strategies": {"A": {}},
            }
        })
        cov_spec = resolve_strategy(spec, "A")[0]
        model = build_covariance_estimator(cov_spec).factor_model
        assert model.industries is True
        assert model.industry_min_members == 4
        # ``industry_cov`` lives on the factor-cov sub-spec but describes the
        # block structure, which the factor model is what reports.
        assert model.industry_cov == "full"
