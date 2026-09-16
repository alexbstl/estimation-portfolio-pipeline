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
    FactorFit,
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
from pipeline.estimation.factor_cov import build_factor_cov, forecast_next_variance
from pipeline.estimation.idio import fit_garch_single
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
        assert builtin(list_factor_covs()) == {"sample", "macro", "ewma", "ogarch", "dcc"}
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

    def estimate(self, fit, date, train_daily=None):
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


# ---------------------------------------------------------------------------
# (h) Time-varying factor covariance: ewma, ogarch, dcc
# ---------------------------------------------------------------------------

def _toy_fit(factor_returns: np.ndarray, blocks=None) -> FactorFit:
    """A FactorFit carrying nothing but the factor returns a ``factor_cov`` reads."""
    T, K = factor_returns.shape
    index = pd.date_range("2018-01-05", periods=T, freq="W-FRI")
    names = [f"PC{k+1}" for k in range(K)]
    return FactorFit(
        factor_returns=pd.DataFrame(factor_returns, index=index, columns=names),
        loadings=np.eye(K), residuals=np.zeros((T, K)),
        K_primary=K, names=names, blocks=blocks,
    )


class TestEwmaFactorCov:
    def test_follows_the_recent_regime(self):
        """First half sigma=1, second half sigma=2: EWMA lands nearer the second."""
        rng = np.random.RandomState(0)
        half = 104
        fr = np.vstack([rng.randn(half, 3) * 1.0, rng.randn(half, 3) * 2.0])
        fit = _toy_fit(fr)

        F_ewma = build_factor_cov("ewma", FactorCovSpec(method="ewma", half_life=13))
        F_sample = build_factor_cov("sample", FactorCovSpec(method="sample"))
        ewma_var = np.diag(F_ewma.estimate(fit, None))
        sample_var = np.diag(F_sample.estimate(fit, None))

        recent_var = fr[half:].var(axis=0)
        assert np.all(ewma_var > sample_var)
        assert np.all(np.abs(ewma_var - recent_var) < np.abs(sample_var - recent_var))

    def test_needs_no_daily_data(self):
        fit = _toy_fit(np.random.RandomState(1).randn(60, 3))
        est = build_factor_cov("ewma", FactorCovSpec(method="ewma"))
        assert est.estimate(fit, None, None).shape == (3, 3)


class TestFactorGarchCov:
    """``ogarch`` and ``dcc``: small panels (K=3, T_d=300) keep this fast."""

    @staticmethod
    def _small():
        return _make_data(n_tickers=20, t_weekly=80, t_daily=300, seed=2)

    @staticmethod
    def _spec_for(method):
        return CovarianceSpec(
            method="factor_model",
            factor_model=FactorModelSpec(method="pca", n_factors=3),
            factor_cov=FactorCovSpec(method=method),
            idiosyncratic=IdiosyncraticSpec(method="sample"))

    @pytest.mark.parametrize("method", ["ogarch", "dcc"])
    def test_builds_a_valid_estimate(self, method):
        small = self._small()
        est = build_covariance_estimator(self._spec_for(method))
        est.prepare_walk_forward(small)
        tw, td, date = _window(small)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, 20, 3, 3, 80)
        assert np.linalg.eigvalsh(out.F).min() > 0
        assert np.all(np.diag(out.F) > 0)

    @pytest.mark.parametrize("method", ["ewma", "ogarch", "dcc"])
    def test_blocks_are_honoured(self, data, method):
        """The FWL model's two blocks stay uncorrelated; the PCA block stays diagonal."""
        est = build_covariance_estimator(_spec(
            "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
            factor_cov=FactorCovSpec(method=method)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        F = est.fit_window(tw, td, date, 0).F

        n_etf = data["etf_weekly_ret"].shape[1]
        assert np.all(F[:n_etf, n_etf:] == 0)
        assert np.all(F[n_etf:, :n_etf] == 0)
        resid_block = F[n_etf:, n_etf:]
        assert np.allclose(resid_block, np.diag(np.diag(resid_block)))

    def test_dcc_and_ogarch_share_their_variances(self):
        """DCC changes the correlations, not the GARCH variances."""
        small = self._small()
        tw, td, date = _window(small)
        F = {}
        for method in ("ogarch", "dcc"):
            est = build_covariance_estimator(self._spec_for(method))
            est.prepare_walk_forward(small)
            F[method] = est.fit_window(tw, td, date, 0).F
        assert np.allclose(np.diag(F["ogarch"]), np.diag(F["dcc"]))
        assert not np.allclose(F["ogarch"], F["dcc"])

    def test_one_step_ahead_matches_arch(self):
        """The parameter layout ``forecast_next_variance`` assumes is arch's own."""
        from arch import arch_model

        rng = np.random.RandomState(3)
        T, r, h = 400, np.zeros(400), np.zeros(400)
        h[0] = 1e-4
        for t in range(1, T):
            h[t] = 2e-6 + 0.06 * r[t-1]**2 + 0.08 * r[t-1]**2 * (r[t-1] < 0) + 0.85 * h[t-1]
            r[t] = np.sqrt(h[t]) * rng.randn()
        daily = pd.DataFrame({"F1": r}, index=pd.date_range("2020-01-01", periods=T, freq="B"))

        _, cond_var, params = fit_garch_single("F1", daily, p=1, o=1, q=1)
        mine = forecast_next_variance(params,
                                      daily["F1"].reindex(cond_var.index).values * 100,
                                      cond_var.values * 100 ** 2, 1, 1, 1) / 100 ** 2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(daily["F1"] * 100, vol="GARCH", p=1, o=1, q=1,
                             rescale=False).fit(disp="off", show_warning=False)
        theirs = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]) / 100 ** 2
        assert mine == pytest.approx(theirs, rel=1e-8)

    def test_fits_are_cached_and_refits_are_spaced(self):
        """The shared cache is hit by a second estimator; refit_freq spaces the fits."""
        from pipeline.estimation import factor_cov as fc

        small = self._small()
        tw, td, date = _window(small)
        n_fits, real_fit = [], fc.fit_factor_garch

        def counting_fit(*args, **kwargs):
            n_fits.append(1)
            return real_fit(*args, **kwargs)

        fc.fit_factor_garch = counting_fit
        try:
            cache = {}
            est_a = build_covariance_estimator(self._spec_for("ogarch"))
            est_a.prepare_walk_forward(small, garch_cache=cache)
            F0 = est_a.fit_window(tw, td, date, 0).F
            assert len(cache) == 1 and len(n_fits) == 1

            # Within refit_freq the stored fits are reused: no lookup, no fit.
            est_a.fit_window(tw, td, date, 1)
            assert len(n_fits) == 1

            # A second estimator over the identical window reads the cache.
            est_b = build_covariance_estimator(self._spec_for("ogarch"))
            est_b.prepare_walk_forward(small, garch_cache=cache)
            F1 = est_b.fit_window(tw, td, date, 1).F
            assert len(cache) == 1 and len(n_fits) == 1
            assert np.allclose(F0, F1)
        finally:
            fc.fit_factor_garch = real_fit

    def test_cache_key_is_stable_and_name_sensitive(self):
        from pipeline.estimation.factor_cov import OGarchFactorCov

        index = pd.date_range("2020-01-01", periods=120, freq="B")
        daily = pd.DataFrame(np.zeros((120, 2)), index=index, columns=["PC1", "PC2"])
        key = OGarchFactorCov()._cache_key(daily)
        assert key == OGarchFactorCov()._cache_key(daily.copy())
        assert all(isinstance(part, (str, int, pd.Timestamp)) for part in key)
        assert key != OGarchFactorCov()._cache_key(daily.rename(columns={"PC2": "PC9"}))

    def test_short_daily_history_falls_back_to_ewma_variance(self):
        """fit_garch_single needs >= 100 observations; below that, EWMA fills in."""
        small = self._small()
        tw, td, date = _window(small)
        est = build_covariance_estimator(self._spec_for("ogarch"))
        est.prepare_walk_forward(small)
        with pytest.warns(UserWarning, match="GARCH fit failed"):
            F = est.fit_window(tw, td.iloc[-50:], date, 0).F
        assert np.all(np.diag(F) > 0)

    def test_dcc_falls_back_to_ogarch_when_the_optimiser_fails(self, monkeypatch):
        from pipeline.estimation import factor_cov as fc

        small = self._small()
        tw, td, date = _window(small)

        ogarch = build_covariance_estimator(self._spec_for("ogarch"))
        ogarch.prepare_walk_forward(small)
        F_ogarch = ogarch.fit_window(tw, td, date, 0).F

        def broken_minimize(*args, **kwargs):
            raise RuntimeError("optimiser exploded")

        monkeypatch.setattr(fc, "minimize", broken_minimize)
        dcc = build_covariance_estimator(self._spec_for("dcc"))
        dcc.prepare_walk_forward(small)
        with pytest.warns(UserWarning, match="DCC correlation fit failed"):
            F_dcc = dcc.fit_window(tw, td, date, 0).F
        assert np.allclose(F_dcc, F_ogarch)


# ---------------------------------------------------------------------------
# (i) The daily projection lives on FactorFit
# ---------------------------------------------------------------------------

class TestDailyFactorReturns:
    @pytest.mark.parametrize("method", ["pca_kalman", "hybrid_fwl"])
    def test_fit_matches_the_estimate(self, data, method):
        """``FactorFit.daily_factor_returns`` is the projection ``CovEstimate`` uses."""
        est = build_covariance_estimator(
            _spec(method, factor_model=FactorModelSpec(n_factors=4)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        fit = est.factor_model.fit(tw)
        assert np.allclose(fit.daily_factor_returns(td), out.get_daily_factor_returns(td))

    def test_defaults_to_loadings_projection(self, data):
        tw, td, _ = _window(data)
        fit = build_covariance_estimator(_spec("pca_kalman")).factor_model.fit(tw)
        assert fit.universe == list(tw.columns)
        expected = td[fit.universe].fillna(0).values @ fit.loadings
        assert np.allclose(fit.daily_factor_returns(td), expected)


# ---------------------------------------------------------------------------
# (j) Ledoit-Wolf placement
# ---------------------------------------------------------------------------

class TestLedoitWolfPlacement:
    def test_shrinks_inside_full_blocks_only(self, data):
        """LW touches the ETF block; the diagonal-only block and the zero
        off-blocks are left exactly as they were."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(ledoit_wolf):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=FactorCovSpec(method="sample", ledoit_wolf=ledoit_wolf)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        plain, shrunk = F_for(False), F_for(True)
        assert not np.allclose(plain[:n_etf, :n_etf], shrunk[:n_etf, :n_etf])
        assert np.allclose(plain[n_etf:, n_etf:], shrunk[n_etf:, n_etf:])
        assert np.all(shrunk[:n_etf, n_etf:] == 0)
        assert np.all(shrunk[n_etf:, :n_etf] == 0)
        resid_block = shrunk[n_etf:, n_etf:]
        assert np.allclose(resid_block, np.diag(np.diag(resid_block)))

    def test_without_blocks_shrinks_the_whole_matrix(self, data):
        """No block structure: LW applies to F as a whole, as it always did."""
        from pipeline.estimation.shrinkage import ledoit_wolf_from_returns

        est = build_covariance_estimator(_spec(
            "pca_kalman", factor_model=FactorModelSpec(n_factors=4),
            factor_cov=FactorCovSpec(method="sample", ledoit_wolf=True)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        expected, _ = ledoit_wolf_from_returns(out.factor_returns, alpha=None)
        assert np.allclose(out.F, expected)
