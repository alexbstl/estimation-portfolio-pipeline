"""Tests for pipeline.estimation: registries, composition, and per-window fits."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.estimation import (
    CovarianceEstimator,
    CovEstimate,
    FactorCovEstimator,
    build_covariance_estimator,
    list_covariance_estimators,
    list_exposure_estimators,
    list_factor_covs,
    list_factor_models,
    list_idio_estimators,
    list_residual_structures,
    register_estimator,
    register_exposure_estimator,
    register_factor_cov,
    register_factor_model,
    register_idio_estimator,
    register_residual_structure,
)
from pipeline.specs import (
    CovarianceSpec,
    ExposureSpec,
    FactorCovSpec,
    FactorModelSpec,
    IdiosyncraticSpec,
    ResidualSpec,
    SectorStressSpec,
)


N_TICKERS = 60
T_WEEKLY = 120
T_DAILY = 500
K_DEFAULT = 10

SECTORS = ["Information Technology", "Energy", "Financials", "Utilities",
           "Health Care", "Materials"]


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _make_data(n_tickers=N_TICKERS, t_weekly=T_WEEKLY, t_daily=T_DAILY, seed=0):
    """Factor-structured synthetic panel plus ETF returns, sectors and macro."""
    rng = np.random.RandomState(seed)
    tickers = [f"TICK{i:03d}" for i in range(n_tickers)]

    weekly_idx = pd.date_range("2018-01-05", periods=t_weekly, freq="W-FRI")
    daily_idx = pd.date_range("2018-01-05", periods=t_daily, freq="B")

    # 3 latent factors + idiosyncratic noise, so PCA has real structure to find
    def _panel(index):
        T = len(index)
        f = rng.randn(T, 3) * 0.02
        load = rng.randn(3, n_tickers) * 0.8
        eps = rng.randn(T, n_tickers) * 0.01
        return pd.DataFrame(f @ load + eps, index=index, columns=tickers)

    weekly_ret = _panel(weekly_idx)
    daily_ret = _panel(daily_idx) / np.sqrt(5.0)

    etf_names = ["SPY", "XLE", "XLK"]
    etf_weekly = pd.DataFrame(rng.randn(t_weekly, 3) * 0.02,
                              index=weekly_idx, columns=etf_names)
    etf_daily = pd.DataFrame(rng.randn(t_daily, 3) * 0.009,
                             index=daily_idx, columns=etf_names)

    constituents = pd.DataFrame({
        "ticker": tickers,
        "sector": [SECTORS[i % len(SECTORS)] for i in range(n_tickers)],
    })

    macro_idx = pd.date_range("2018-01-01", periods=t_daily, freq="B")
    # Rising VIX: the last observation sits well above the trailing mean, so the
    # stress z-score for vix-mapped sectors is positive.
    vix = np.linspace(12.0, 45.0, t_daily) + rng.randn(t_daily) * 0.05
    macro = pd.DataFrame({
        "vix": vix,
        "treasury_10y": np.linspace(2.0, 3.5, t_daily),
        "ovx": np.linspace(20.0, 55.0, t_daily),
        "wti_oil": np.linspace(50.0, 80.0, t_daily),
        "ccc_oas": np.linspace(8.0, 12.0, t_daily),
        "continued_claims": np.linspace(1.7e6, 2.0e6, t_daily),
    }, index=macro_idx)

    return {
        "universe": pd.Index(tickers),
        "weekly_ret": weekly_ret,
        "daily_ret": daily_ret,
        "etf_weekly_ret": etf_weekly,
        "etf_daily_ret": etf_daily,
        "constituents": constituents,
        "macro": macro,
        "prices": pd.DataFrame(100.0, index=daily_idx, columns=tickers),
    }


@pytest.fixture(scope="module")
def data():
    return _make_data()


def _window(data):
    """(train_weekly, train_daily, date) for the last window of the panel."""
    train_weekly = data["weekly_ret"]
    date = train_weekly.index[-1]
    train_daily = data["daily_ret"].loc[:date]
    return train_weekly, train_daily, date


def _spec(method, **kw):
    """CovarianceSpec with the fast (non-GARCH) idiosyncratic estimator."""
    kw.setdefault("idiosyncratic", IdiosyncraticSpec(method="sample"))
    return CovarianceSpec(method=method, **kw)


def _assert_valid(est: CovEstimate, n, k_total, k_primary, t_weekly):
    assert est.B.shape == (n, k_total)
    assert est.F.shape == (k_total, k_total)
    assert est.D_diag.shape == (n,)
    assert est.factor_returns.shape == (t_weekly, k_total)
    assert np.asarray(est.loadings).shape == (n, k_total)
    assert est.K_primary == k_primary
    assert len(est.universe) == n
    assert np.all(np.isfinite(est.B)) and np.all(np.isfinite(est.F))
    assert np.all(est.D_diag > 0)

    Sigma = est.B @ est.F @ est.B.T + np.diag(est.D_diag)
    assert np.allclose(Sigma, Sigma.T, atol=1e-10)
    assert np.linalg.eigvalsh((Sigma + Sigma.T) / 2).min() > -1e-8


# ---------------------------------------------------------------------------
# (a) Registries
# ---------------------------------------------------------------------------

class TestRegistries:
    def test_expected_names(self):
        # "toy_*" are registered further down by the params tests.
        def builtin(names):
            return {n for n in names if not n.startswith("toy_")}

        assert builtin(list_covariance_estimators()) == {
            "factor_model", "pca_kalman", "data_factor_model", "poet", "hybrid_fwl"}
        assert set(list_factor_models()) == {"pca", "fwl"}
        assert set(list_exposure_estimators()) == {"kalman", "ols", "raw"}
        assert builtin(list_factor_covs()) == {"sample", "macro"}
        assert set(list_idio_estimators()) == {"garch", "sample"}
        assert set(list_residual_structures()) == {"poet"}

    @pytest.mark.parametrize("register,name", [
        (register_estimator, "pca_kalman"),
        (register_factor_model, "pca"),
        (register_exposure_estimator, "kalman"),
        (register_factor_cov, "sample"),
        (register_idio_estimator, "garch"),
        (register_residual_structure, "poet"),
    ])
    def test_duplicate_registration_raises(self, register, name):
        with pytest.raises(ValueError, match="already registered"):
            register(name)(object)

    def test_unknown_estimator_raises(self):
        with pytest.raises(ValueError, match="Unknown covariance estimator"):
            build_covariance_estimator(CovarianceSpec(method="does_not_exist"))


# ---------------------------------------------------------------------------
# (b) Presets and explicit compositions
# ---------------------------------------------------------------------------

class TestPresets:
    def test_pca_kalman(self, data):
        est = build_covariance_estimator(_spec("pca_kalman"))
        assert est.n_factors == K_DEFAULT
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, N_TICKERS, K_DEFAULT, K_DEFAULT, T_WEEKLY)
        assert out.exposures.shape == (T_WEEKLY, N_TICKERS, K_DEFAULT)
        assert out.get_daily_factor_returns(td).shape == (len(td), K_DEFAULT)

    def test_data_factor_model_is_pca_kalman_alias(self, data):
        a = build_covariance_estimator(_spec("data_factor_model"))
        b = build_covariance_estimator(_spec("pca_kalman"))
        assert type(a.factor_model) is type(b.factor_model)
        assert type(a.exposures) is type(b.exposures)

    def test_poet_stacks_extra_factors(self, data):
        est = build_covariance_estimator(
            _spec("poet", residual=ResidualSpec(method="poet", C=0.5, n_factors=4)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        K_total = out.F.shape[0]
        assert K_total == K_DEFAULT + 4
        _assert_valid(out, N_TICKERS, K_total, K_DEFAULT, T_WEEKLY)
        assert out.get_daily_factor_returns(td).shape == (len(td), K_total)

    def test_hybrid_fwl(self, data):
        est = build_covariance_estimator(
            _spec("hybrid_fwl", factor_model=FactorModelSpec(n_factors=5)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        n_etf = data["etf_weekly_ret"].shape[1]
        K_total = n_etf + 5
        assert est.n_factors == K_total
        # FWL has no "primary" sub-block: every factor is modelled
        _assert_valid(out, N_TICKERS, K_total, K_total, T_WEEKLY)
        assert out.get_daily_factor_returns(td).shape == (len(td), K_total)

    def test_fwl_without_etf_data_raises(self, data):
        est = build_covariance_estimator(_spec("hybrid_fwl"))
        with pytest.raises(ValueError, match="ETF return data"):
            est.prepare_walk_forward({k: v for k, v in data.items()
                                      if k != "etf_weekly_ret"})

    @pytest.mark.parametrize("exposure_method", ["kalman", "ols", "raw"])
    def test_factor_model_each_exposure(self, data, exposure_method):
        est = build_covariance_estimator(
            _spec("factor_model",
                  factor_model=FactorModelSpec(method="pca", n_factors=6),
                  exposure=ExposureSpec(method=exposure_method)))
        assert est.n_factors == 6
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, N_TICKERS, 6, 6, T_WEEKLY)
        assert out.exposures.shape == (T_WEEKLY, N_TICKERS, 6)
        assert out.get_daily_factor_returns(td).shape == (len(td), 6)

    def test_raw_exposures_equal_loadings(self, data):
        est = build_covariance_estimator(
            _spec("factor_model", exposure=ExposureSpec(method="raw")))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        assert np.allclose(out.B, np.asarray(out.loadings))

    def test_pca_raw_exposure_alias(self, data):
        est = build_covariance_estimator(
            _spec("factor_model", exposure=ExposureSpec(method="pca_raw")))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        assert np.allclose(out.B, np.asarray(out.loadings))


# ---------------------------------------------------------------------------
# (c) POET residual factor count
# ---------------------------------------------------------------------------

class TestPOET:
    def test_raises_k_above_k_primary(self, data):
        est = build_covariance_estimator(
            _spec("poet", residual=ResidualSpec(method="poet", C=0.5, n_factors=7)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        assert out.K_primary == K_DEFAULT
        assert out.F.shape[0] == K_DEFAULT + 7 > out.K_primary

    def test_auto_residual_factor_count(self, data):
        est = build_covariance_estimator(
            _spec("poet", residual=ResidualSpec(method="poet", C=0.5, n_factors=None)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        assert out.F.shape[0] >= K_DEFAULT


# ---------------------------------------------------------------------------
# (d) Macro-conditioned factor covariance
# ---------------------------------------------------------------------------

class TestMacroFactorCov:
    def test_runs(self, data):
        est = build_covariance_estimator(
            _spec("pca_kalman", factor_cov=FactorCovSpec(method="macro", window=26)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, N_TICKERS, K_DEFAULT, K_DEFAULT, T_WEEKLY)

    def test_requires_macro(self, data):
        est = build_covariance_estimator(
            _spec("pca_kalman", factor_cov=FactorCovSpec(method="macro")))
        with pytest.raises(ValueError, match="requires macro data"):
            est.prepare_walk_forward({k: v for k, v in data.items() if k != "macro"})


# ---------------------------------------------------------------------------
# (e) Sector stress
# ---------------------------------------------------------------------------

class TestSectorStress:
    def test_inflates_stressed_sectors_only(self, data):
        tw, td, date = _window(data)
        base = build_covariance_estimator(_spec("pca_kalman"))
        base.prepare_walk_forward(data)
        D_base = base.fit_window(tw, td, date, 0).D_diag

        stressed = build_covariance_estimator(
            _spec("pca_kalman",
                  sector_stress=SectorStressSpec(enabled=True, lookback=52,
                                                 scale=1.0, cap=3.0)))
        stressed.prepare_walk_forward(data)
        D_stress = stressed.fit_window(tw, td, date, 0).D_diag

        assert not np.allclose(D_base, D_stress)
        # Multipliers are >= 1 everywhere, and > 1 where the indicator z-score is positive
        ratio = D_stress / D_base
        assert np.all(ratio >= 1.0 - 1e-12)
        assert (ratio > 1.0 + 1e-9).any()

        sector_of = dict(zip(data["constituents"]["ticker"],
                             data["constituents"]["sector"]))
        universe = list(tw.columns)
        # All tickers in one sector share a multiplier
        for sector in SECTORS:
            idx = [i for i, t in enumerate(universe) if sector_of[t] == sector]
            assert np.allclose(ratio[idx], ratio[idx][0])

    def test_noop_without_macro_or_constituents(self, data):
        tw, td, date = _window(data)
        spec = _spec("pca_kalman", sector_stress=SectorStressSpec(enabled=True))
        est = build_covariance_estimator(spec)
        est.prepare_walk_forward({k: v for k, v in data.items() if k != "macro"})
        D_stress = est.fit_window(tw, td, date, 0).D_diag

        base = build_covariance_estimator(_spec("pca_kalman"))
        base.prepare_walk_forward(data)
        assert np.allclose(D_stress, base.fit_window(tw, td, date, 0).D_diag)


# ---------------------------------------------------------------------------
# (f) GARCH idiosyncratic variance + refit caching
# ---------------------------------------------------------------------------

class TestGarchIdio:
    def test_refit_cache_is_shared(self):
        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, date = _window(small)

        spec = CovarianceSpec(method="pca_kalman",
                              factor_model=FactorModelSpec(n_factors=2),
                              idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=1))
        cache = {}

        est_a = build_covariance_estimator(spec)
        est_a.prepare_walk_forward(small, garch_cache=cache)
        out0 = est_a.fit_window(tw, td, date, 0)
        assert len(cache) == 1
        panel_first = est_a.idio._weekly

        # A second estimator over the identical window must hit the cache
        est_b = build_covariance_estimator(spec)
        est_b.prepare_walk_forward(small, garch_cache=cache)
        out1 = est_b.fit_window(tw, td, date, 1)
        assert len(cache) == 1                       # no new fit was stored
        assert est_b.idio._weekly is panel_first     # the cached panel was reused
        assert np.allclose(out0.D_diag, out1.D_diag)

        _assert_valid(out0, 6, 2, 2, 60)
        assert panel_first.shape[0] == 60

    def test_disk_cache_is_shared_across_instances(self, tmp_path, monkeypatch):
        """A DiskCache key must survive a new estimator instance (and a new process)."""
        from pipeline.cache import DiskCache
        from pipeline.estimation import idio as idio_module

        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, date = _window(small)

        n_fits = []
        real_fit = idio_module.fit_garch_parallel

        def counting_fit(*args, **kwargs):
            n_fits.append(1)
            return real_fit(*args, **kwargs)

        monkeypatch.setattr(idio_module, "fit_garch_parallel", counting_fit)

        spec = CovarianceSpec(method="pca_kalman",
                              factor_model=FactorModelSpec(n_factors=2),
                              idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=1))
        cache = DiskCache(tmp_path)

        est_a = build_covariance_estimator(spec)
        est_a.prepare_walk_forward(small, garch_cache=cache)
        out0 = est_a.fit_window(tw, td, date, 0)
        assert len(cache) == 1
        assert len(n_fits) == 1

        # A second estimator — and, in a parallel run, a second process — sees
        # the same key and reads the fit back off disk instead of refitting.
        est_b = build_covariance_estimator(spec)
        est_b.prepare_walk_forward(small, garch_cache=DiskCache(tmp_path))
        out1 = est_b.fit_window(tw, td, date, 1)
        assert len(cache) == 1
        assert len(n_fits) == 1                        # no second fit
        assert np.allclose(out0.D_diag, out1.D_diag)   # identical to a fresh fit
        pd.testing.assert_frame_equal(est_a.idio._weekly, est_b.idio._weekly)

    def test_cache_key_is_stable_and_universe_sensitive(self):
        from pipeline.estimation.idio import GarchIdioVar

        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, _ = _window(small)
        universe = list(tw.columns)

        key = GarchIdioVar()._cache_key(td, universe)
        assert key == GarchIdioVar()._cache_key(td, list(universe))
        assert all(isinstance(part, (str, int, pd.Timestamp)) for part in key)
        assert key != GarchIdioVar()._cache_key(td, universe[::-1])

    def test_no_refit_between_intervals(self):
        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, date = _window(small)

        est = build_covariance_estimator(CovarianceSpec(
            method="pca_kalman",
            factor_model=FactorModelSpec(n_factors=2),
            idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=13)))
        est.prepare_walk_forward(small, garch_cache=None)
        est.fit_window(tw, td, date, 0)
        panel = est.idio._weekly
        est.fit_window(tw, td, date, 1)     # within the refit interval
        assert est.idio._weekly is panel    # same panel object: no refit happened


# ---------------------------------------------------------------------------
# (g) Parameter pass-through and the dropped-kwarg warning
# ---------------------------------------------------------------------------

@register_factor_cov("toy_ewma")
class _ToyEWMAFactorCov(FactorCovEstimator):
    """A component registered from outside the package, taking a key the
    sub-spec does not declare."""

    def __init__(self, lam: float = 0.5):
        self.lam = lam

    def estimate(self, fit, date):
        return np.cov(fit.factor_returns.values, rowvar=False)


@register_estimator("toy_whole")
class _ToyWholeEstimator(CovarianceEstimator):
    """A whole estimator registered as a class, taking a top-level params key."""

    def __init__(self, floor: float = 1e-6):
        self.floor = floor

    @property
    def n_factors(self) -> int:
        return 1

    def fit_window(self, train_weekly, train_daily, date, step):
        raise NotImplementedError


def _no_warnings(fn):
    """Run ``fn`` and return the warnings it emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [str(w.message) for w in caught]


class TestComponentParams:
    def test_params_reach_a_custom_component(self):
        est = build_covariance_estimator(_spec(
            "factor_model", factor_cov=FactorCovSpec(method="toy_ewma",
                                                     params={"lam": 0.9})))
        assert est.factor_cov.lam == 0.9

    def test_declared_field_wins_over_a_params_key(self):
        """``n_factors`` is a declared FactorModelSpec field, so it beats params."""
        est = build_covariance_estimator(_spec(
            "factor_model",
            factor_model=FactorModelSpec(method="pca", n_factors=4,
                                         params={"n_factors": 99})))
        assert est.n_factors == 4

    def test_top_level_params_reach_a_whole_estimator_class(self):
        est = build_covariance_estimator(
            CovarianceSpec(method="toy_whole", params={"floor": 2.5}))
        assert isinstance(est, _ToyWholeEstimator)
        assert est.floor == 2.5

    def test_unaccepted_params_key_warns(self):
        with pytest.warns(UserWarning, match="lam"):
            build_covariance_estimator(_spec(
                "factor_model", factor_cov=FactorCovSpec(method="sample",
                                                         params={"lam": 0.9})))

    def test_warning_names_the_class_and_the_accepted_arguments(self):
        msgs = _no_warnings(lambda: build_covariance_estimator(_spec(
            "factor_model", factor_cov=FactorCovSpec(method="sample",
                                                     params={"lam": 0.9}))))
        assert len(msgs) == 1
        assert "SampleFactorCov" in msgs[0]
        assert "lam" in msgs[0] and "ledoit_wolf" in msgs[0]

    def test_several_dropped_keys_warn_once(self):
        msgs = _no_warnings(lambda: build_covariance_estimator(_spec(
            "factor_model", factor_cov=FactorCovSpec(method="sample",
                                                     params={"lam": 0.9, "halflife": 3}))))
        assert len(msgs) == 1
        assert "lam" in msgs[0] and "halflife" in msgs[0]

    def test_changed_declared_field_that_is_not_accepted_warns(self):
        """OLSExposures takes no arguments: a deliberately set q_scale is a no-op."""
        with pytest.warns(UserWarning, match="q_scale"):
            build_covariance_estimator(_spec(
                "factor_model", exposure=ExposureSpec(method="ols", q_scale=9.0)))

    def test_default_declared_fields_do_not_warn(self):
        """A sub-spec field left at its default is just an unused setting for a
        different implementation — silent."""
        assert _no_warnings(lambda: build_covariance_estimator(_spec(
            "factor_model", exposure=ExposureSpec(method="ols")))) == []

    @pytest.mark.parametrize("method", ["pca_kalman", "data_factor_model", "poet",
                                        "hybrid_fwl", "factor_model"])
    def test_builtin_presets_build_silently(self, method):
        assert _no_warnings(lambda: build_covariance_estimator(
            CovarianceSpec(method=method))) == []

    def test_champion_specs_build_silently(self):
        from pipeline.specs import load_spec, resolve_strategy

        path = Path(__file__).resolve().parents[1] / "specs" / "champions.yaml"
        spec = load_spec(path)
        assert spec.strategies
        for name in spec.strategies:
            cov, _, _ = resolve_strategy(spec, name)
            assert _no_warnings(lambda: build_covariance_estimator(cov)) == [], name
