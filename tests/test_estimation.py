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
from pipeline.estimation.calibration import VolatilityRegimeAdjustment
from pipeline.estimation.characteristics import DEFAULT_STYLES, SECTOR_COLUMNS
from pipeline.estimation.factor_models import (
    build_factor_model,
    direction_noise,
    spiked_oos_variance,
)
from pipeline.estimation.factor_cov import (
    apply_factor_var_scale,
    build_factor_cov,
    calm_excess_log_scale,
    convex_log_scale,
    correlation_from_cov,
    shrink_block_correlation_eigenvalues,
    shrink_block_correlations,
    shrink_block_eigenvalues,
    softplus,
    vix_log_scale,
)
from pipeline.estimation.regime import (
    RHO_FLOOR,
    hysteresis_states,
    net_of_exponent,
    vix_ratio_series,
    state_multipliers,
    state_variance_ratios,
    stress_weights,
)
from pipeline.estimation.shrinkage import nonlinear_eigenvalue_shrinkage
from pipeline.estimation.frame import (
    EigenFrame,
    build_frame_shrinkage,
    dispersion_noise_variance,
    eigenframe,
    list_frame_shrinkages,
    mp_noise_edge,
    mp_rank,
    register_frame_shrinkage,
)
from pipeline.estimation.garch import fit_garch_single, forecast_next_variance
from pipeline.estimation.idio import (
    POOLED_GROUP,
    SpecificRiskShrinkage,
    apply_variance_shift,
    shrink_specific_risk,
    shrinkage_groups,
)
from pipeline.specs import (
    CalibrationSpec,
    CovarianceSpec,
    ExposureSpec,
    FactorCovSpec,
    FactorModelSpec,
    FrameSpec,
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
# The characteristic model's sector block is the fixed 11 GICS sectors plus
# Unknown, whatever a fixture's constituents happen to hold.
N_SECTOR_COLS = len(SECTOR_COLUMNS)

# Sub-industries, two per sector. Sectors are assigned round-robin over the 60
# tickers, so each sector holds ten names and each sub-industry five — exactly
# ``DEFAULT_INDUSTRY_MIN_MEMBERS``, so all twelve get a column and all twelve
# are live. The block is on by default since 2026-09-19 and every characteristic
# row below therefore runs with it; the block's own behaviour (pooling, dead
# columns, the nested restriction) is tested in tests/test_characteristics.py.
N_INDUSTRY_COLS = 2 * len(SECTORS)
# market + the twelve fixed sector columns + the five default styles + the
# twelve sub-industry dummies. The fixture populates six of the sectors; the
# other six are all-zero columns with a factor return of exactly 0.
K_CHAR_DEFAULT = 1 + N_SECTOR_COLS + len(DEFAULT_STYLES) + N_INDUSTRY_COLS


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

    # Benchmarks: the real data dict holds SPY and QQQ here, and the
    # characteristic factor model reads SPY for its beta style.
    bench_names = ["SPY", "QQQ"]
    bench_weekly = pd.DataFrame(rng.randn(t_weekly, 2) * 0.02,
                                index=weekly_idx, columns=bench_names)
    bench_daily = pd.DataFrame(rng.randn(t_daily, 2) * 0.009,
                               index=daily_idx, columns=bench_names)

    constituents = pd.DataFrame({
        "ticker": tickers,
        "sector": [SECTORS[i % len(SECTORS)] for i in range(n_tickers)],
        # Two sub-industries per sector, five names each — see N_INDUSTRY_COLS.
        "industry": [f"{SECTORS[i % len(SECTORS)]} "
                     f"{'AB'[(i // len(SECTORS)) % 2]}" for i in range(n_tickers)],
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
        "benchmark_weekly_ret": bench_weekly,
        "benchmark_daily_ret": bench_daily,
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


def _plain_fc(**kwargs):
    """A ``FactorCovSpec`` with the three full-block corrections turned off.

    Since 2026-09-20 the schema default is the "simple model" —
    ``corr_shrink: 0.15``, ``eig_shrink: nonlinear`` and
    ``gamma_calm_named: 2.5`` over the named block. So a bare
    ``FactorCovSpec()`` is no longer a neutral baseline, and almost every test
    in this module isolates *one* thing (an exponent, a half-life, a block
    structure, one of the shrinkages itself) and wants everything else out of
    the way. This is the pre-2026-09-20 estimator, with any keyword overriding
    it; the tests that are about the defaults themselves say ``FactorCovSpec``
    and are named for it.

    Each field is turned off only for the estimators that *read* it — the
    same split the specs under ``specs/`` pin on, and for the same reason:
    ``ewma``, ``ogarch`` and ``dcc`` take neither shrinkage and ``macro``
    takes no ``corr_shrink``, so setting one on them would be a constructor
    argument dropped with a warning rather than a setting.
    """
    method = kwargs.get("method", FactorCovSpec().method)
    neutral = {}
    if method in ("sample", "vix"):
        neutral["corr_shrink"] = 0.0
    if method in ("sample", "macro", "vix"):
        neutral["eig_shrink"] = "none"
    if method == "vix":
        neutral["gamma_calm_named"] = None
    return FactorCovSpec(**{**neutral, **kwargs})


def _spec(method, **kw):
    """CovarianceSpec with the fast (non-GARCH) idiosyncratic estimator.

    ``frame`` defaults off: most tests here build the plain named model, and
    ``FrameSpec.enabled`` now defaults to true. Pass ``frame=FrameSpec(...)``
    explicitly to test the k-frame presentation itself.
    """
    kw.setdefault("idiosyncratic", IdiosyncraticSpec(method="sample"))
    kw.setdefault("frame", FrameSpec(enabled=False))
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
            "factor_model", "pca", "data_factor_model", "pca_kalman",
            "pca_kalman_consistent", "poet", "hybrid_fwl", "characteristic"}
        assert set(list_factor_models()) == {"pca", "pca_kalman", "fwl",
                                             "characteristic"}
        assert set(list_exposure_estimators()) == {"kalman", "ols", "raw"}
        assert builtin(list_factor_covs()) == {"sample", "macro", "ewma", "ogarch",
                                               "dcc", "vix"}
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
        est = build_covariance_estimator(
            _spec("pca_kalman", factor_model=FactorModelSpec(n_factors=K_DEFAULT)))
        assert est.n_factors == K_DEFAULT
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, N_TICKERS, K_DEFAULT, K_DEFAULT, T_WEEKLY)
        assert out.exposures.shape == (T_WEEKLY, N_TICKERS, K_DEFAULT)
        assert out.get_daily_factor_returns(td).shape == (len(td), K_DEFAULT)

    def test_data_factor_model_is_pca_alias_with_raw_exposures(self, data):
        """The champion spelling now resolves to plain PCA with raw exposures."""
        from pipeline.estimation.exposures import RawExposures
        from pipeline.estimation.factor_models import PCAFactorModel

        a = build_covariance_estimator(_spec("data_factor_model"))
        b = build_covariance_estimator(_spec("pca"))
        assert type(a.factor_model) is type(b.factor_model) is PCAFactorModel
        assert type(a.exposures) is type(b.exposures) is RawExposures

    def test_pca_kalman_still_yields_kalman_exposures(self, data):
        """The old preset keeps its name honest even though ``raw`` is the default."""
        from pipeline.estimation.exposures import KalmanExposures
        from pipeline.estimation.factor_models import PCAFactorModel

        est = build_covariance_estimator(_spec("pca_kalman"))
        assert type(est.factor_model) is PCAFactorModel
        assert type(est.exposures) is KalmanExposures

    def test_poet_stacks_extra_factors(self, data):
        est = build_covariance_estimator(
            _spec("poet", factor_model=FactorModelSpec(n_factors=K_DEFAULT),
                  residual=ResidualSpec(method="poet", C=0.5, n_factors=4)))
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

    @pytest.mark.parametrize("k", [0, 3, 5])
    def test_characteristic(self, data, k):
        """The characteristic preset: X_t | L in B, blockdiag F, r2 in meta."""
        est = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(n_factors=k),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        # The default column set (see K_CHAR_DEFAULT) plus k residual PCs.
        K_char = K_CHAR_DEFAULT
        K_total = K_char + k
        assert est.n_factors == K_total
        _assert_valid(out, N_TICKERS, K_total, K_total, T_WEEKLY)
        assert out.exposures.shape == (T_WEEKLY, N_TICKERS, K_total)
        assert out.get_daily_factor_returns(td).shape == (len(td), K_total)
        assert out.meta["r2_char"] <= out.meta["r2_total"]
        if k:
            # The characteristic and residual-PCA blocks are uncorrelated in F.
            assert np.abs(out.F[:K_char, K_char:]).max() == 0.0

    def test_characteristic_styles_can_be_dropped(self, data):
        est = build_covariance_estimator(
            _spec("characteristic",
                  factor_model=FactorModelSpec(n_factors=2,
                                               styles=["momentum", "volatility"])))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        K_total = 1 + N_SECTOR_COLS + 2 + N_INDUSTRY_COLS + 2
        assert est.n_factors == K_total
        _assert_valid(out, N_TICKERS, K_total, K_total, T_WEEKLY)

    def test_characteristic_without_benchmark_raises(self, data):
        est = build_covariance_estimator(_spec("characteristic"))
        with pytest.raises(ValueError, match="SPY"):
            est.prepare_walk_forward({k: v for k, v in data.items()
                                      if k != "benchmark_weekly_ret"})

    def test_characteristic_panels_ride_the_shared_cache(self, data):
        """``prepare_walk_forward`` hands the fit cache to the factor model too."""
        K_char = K_CHAR_DEFAULT
        spec = _spec("characteristic", factor_model=FactorModelSpec(n_factors=2))
        cache = {}

        est = build_covariance_estimator(spec)
        est.prepare_walk_forward(data, cache=cache)
        tw, td, date = _window(data)
        first = est.fit_window(tw, td, date, 0)
        _assert_valid(first, N_TICKERS, K_char + 2, K_char + 2, T_WEEKLY)
        # One exposure panel per weekly date plus, under the default
        # ``exposure_timing: lagged``, one pairing per date that has a
        # predecessor -- here the window is the whole panel, so its first date
        # has none and falls back to its contemporaneous panel. All of them
        # are filed under "characteristic".
        n_entries = T_WEEKLY + (T_WEEKLY - 1)
        assert len(cache) == n_entries
        assert {key[0] for key in cache} == {"characteristic"}

        # A second estimator over the same window reads them back and agrees.
        est_b = build_covariance_estimator(spec)
        est_b.prepare_walk_forward(data, cache=cache)
        second = est_b.fit_window(tw, td, date, 0)
        assert len(cache) == n_entries              # nothing recomputed
        assert np.allclose(first.factor_returns, second.factor_returns)
        assert np.allclose(first.B, second.B)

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
# (b2) Factor models: recency-weighted PCA, and the consistent Kalman model
# ---------------------------------------------------------------------------

def _regime_panel(n_tickers=40, t_weekly=104, seed=5):
    """A window whose two halves have different factor structures.

    Both halves have three factors of the same strength; the loadings ``L_old``
    and ``L_new`` are independent, so an equal-weighted PCA over the window sees
    a six-factor blur while a recency-weighted one should lean toward ``L_new``.
    Returns (weekly frame, L_new (3, N)).
    """
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2022-01-07", periods=t_weekly, freq="W-FRI")
    half = t_weekly // 2
    L_old = rng.randn(3, n_tickers)
    L_new = rng.randn(3, n_tickers)
    f = rng.randn(t_weekly, 3) * 0.02
    panel = np.vstack([f[:half] @ L_old, f[half:] @ L_new])
    panel += rng.randn(t_weekly, n_tickers) * 0.002
    columns = [f"TICK{i:03d}" for i in range(n_tickers)]
    return pd.DataFrame(panel, index=idx, columns=columns), L_new


def _subspace_capture(loadings: np.ndarray, target: np.ndarray) -> float:
    """Fraction of ``target``'s norm that lies in the column space of ``loadings``."""
    Q, _ = np.linalg.qr(loadings)
    return float(np.linalg.norm(Q @ (Q.T @ target.T)) / np.linalg.norm(target))


class TestWeightedPCA:
    def test_half_life_none_is_the_unweighted_fit(self, data):
        """The default path is untouched: no weighting, exactly the old numbers."""
        from pipeline.estimation.factor_models import PCAFactorModel

        tw, _, _ = _window(data)
        plain = PCAFactorModel(n_factors=6).fit(tw)
        same = PCAFactorModel(n_factors=6, half_life=None).fit(tw)
        assert np.array_equal(plain.loadings, same.loadings)
        assert np.array_equal(plain.residuals, same.residuals)
        assert np.array_equal(plain.factor_returns.values, same.factor_returns.values)

    def test_a_very_long_half_life_recovers_the_unweighted_fit(self, data):
        """The weighted branch itself: flat weights give the same factor space."""
        from pipeline.estimation.factor_models import PCAFactorModel

        tw, _, _ = _window(data)
        plain = PCAFactorModel(n_factors=6).fit(tw)
        flat = PCAFactorModel(n_factors=6, half_life=10 ** 7).fit(tw)
        # eigh on the covariance and sklearn's SVD on the returns agree to
        # their own numerical precision, not bit for bit.
        assert np.allclose(np.abs(flat.loadings), np.abs(plain.loadings), atol=1e-5)
        assert np.allclose(flat.residuals, plain.residuals, atol=1e-7)

    def test_weights_sum_to_one_and_halve_every_half_life(self):
        from pipeline.estimation.factor_models import exponential_weights

        w = exponential_weights(53, half_life=26)
        assert np.isclose(w.sum(), 1.0)
        assert np.isclose(w[-1 - 26] / w[-1], 0.5)

    def test_half_life_leans_toward_the_recent_factor_structure(self):
        """Second half of the window has new loadings: weighting finds them better."""
        from pipeline.estimation.factor_models import PCAFactorModel

        tw, L_new = _regime_panel()
        plain = PCAFactorModel(n_factors=3).fit(tw)
        weighted = PCAFactorModel(n_factors=3, half_life=13).fit(tw)
        assert (_subspace_capture(weighted.loadings, L_new)
                > _subspace_capture(plain.loadings, L_new) + 0.05)

    def test_factor_returns_cover_the_whole_window(self):
        """Weights choose the factor space; they do not shorten the sample."""
        from pipeline.estimation.factor_models import PCAFactorModel

        tw, _ = _regime_panel()
        fit = PCAFactorModel(n_factors=3, half_life=13).fit(tw)
        assert fit.factor_returns.index.equals(tw.index)
        assert fit.residuals.shape == tw.shape

    def test_jse_meta_on_both_pca_paths(self, data):
        """``jse_c`` / ``pc1_mean_abs`` are recorded whenever JSE is on, and only then."""
        from pipeline.estimation.factor_models import PCAFactorModel

        tw, _, _ = _window(data)
        assert PCAFactorModel(n_factors=6).fit(tw).meta == {}
        for half_life in (None, 13):
            fit = PCAFactorModel(n_factors=6, jse_pc1=True, half_life=half_life).fit(tw)
            assert 0.0 <= fit.meta["jse_c"] <= 1.0
            pc1 = np.asarray(fit.loadings)[:, 0]
            assert fit.meta["pc1_mean_abs"] == pytest.approx(abs(pc1.mean()))


class TestKalmanPCAFactorModel:
    def _fit(self, data, k=6):
        est = build_covariance_estimator(
            _spec("pca_kalman_consistent", factor_model=FactorModelSpec(n_factors=k)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        return est, est.fit_window(tw, td, date, 0), tw, td

    def test_fit_is_a_valid_estimate(self, data):
        est, out, tw, td = self._fit(data)
        _assert_valid(out, N_TICKERS, 6, 6, T_WEEKLY)
        assert out.exposures.shape == (T_WEEKLY, N_TICKERS, 6)
        assert out.get_daily_factor_returns(td).shape == (len(td), 6)

    def test_residuals_are_orthogonal_to_the_filtered_exposures(self, data):
        """f_t is the cross-sectional least-squares fit on B_t, so B_t' e_t = 0."""
        est, _, tw, _ = self._fit(data)
        fit = est.factor_model.fit(tw)
        for t in range(len(tw)):
            assert np.abs(fit.exposure_path[t].T @ fit.residuals[t]).max() < 1e-8

    def test_daily_factor_returns_are_a_regression_on_B_T(self, data):
        """B_T is not orthonormal, so the daily factors are a fit, not a projection."""
        est, _, tw, td = self._fit(data)
        fit = est.factor_model.fit(tw)
        B = np.asarray(fit.loadings)
        daily = fit.daily_factor_returns(td)
        assert daily.shape == (len(td), 6)
        expected = np.linalg.solve(B.T @ B + 1e-8 * np.eye(6),
                                   B.T @ td[fit.universe].fillna(0).values.T).T
        assert np.allclose(daily, expected)
        assert not np.allclose(daily, td[fit.universe].fillna(0).values @ B)

    def test_sigma_is_built_from_one_estimate(self, data):
        """B is the model's own loadings B_T, so a portfolio's factor exposure
        w' B is the same whether it is read off Sigma or off the factor model."""
        est, out, tw, _ = self._fit(data)
        fit = est.factor_model.fit(tw)
        assert np.allclose(out.B, np.asarray(fit.loadings))
        assert np.allclose(out.loadings, np.asarray(fit.loadings))
        assert np.allclose(out.exposures[-1], out.B)

        rng = np.random.RandomState(0)
        w = rng.randn(N_TICKERS)
        assert np.allclose(w @ np.asarray(fit.loadings), w @ out.B)

    def test_last_exposure_differs_from_the_pca_loadings(self, data):
        """The filter does something: B_T is not just L relabelled."""
        from pipeline.estimation.factor_models import PCAFactorModel

        est, out, tw, _ = self._fit(data)
        L = PCAFactorModel(n_factors=6).fit(tw).loadings
        assert np.linalg.norm(out.B - L) / np.linalg.norm(L) > 0.01


# ---------------------------------------------------------------------------
# (b3) The residual PCA block's debiased variance
# ---------------------------------------------------------------------------

def _characteristic(k=3, **factor_model):
    """The characteristic preset with a plain sample F and a sample D.

    ``factor_cov: sample`` is what makes the trace test below exact: the VIX
    estimator multiplies ``F`` by a power of the VIX ratio *after* the
    debiasing computed what it was handing back, so with it on the two halves
    of the reallocation are measured on scales that differ by that ratio. The
    debiasing is a statement about the factor model's own sample variances,
    and this is the estimator that uses them unaltered.

    ``pca_variance`` defaults to ``"sample"`` here for the same reason
    ``_plain_fc`` turns the full-block shrinkages off: the schema default
    became ``"debiased"`` on 2026-09-20, and a test that measures what the
    debiasing does needs an undebiased baseline to measure it against.
    """
    factor_model.setdefault("pca_variance", "sample")
    return build_covariance_estimator(CovarianceSpec(
        method="characteristic",
        factor_model=FactorModelSpec(n_factors=k, **factor_model),
        factor_cov=_plain_fc(method="sample"),
        idiosyncratic=IdiosyncraticSpec(method="sample"),
        frame=FrameSpec(enabled=False)))


class TestSpikedOosVariance:
    """The closed form itself, before it is wired to anything."""

    def test_never_above_the_sample_eigenvalue(self):
        lam = np.array([1.0, 3.0, 10.0, 50.0, 400.0])
        for gamma in (0.2, 1.0, 4.26, 12.0):
            out = spiked_oos_variance(lam, 1.0, gamma)
            assert np.all(out <= lam + 1e-12)
            assert np.all(out > 0)

    def test_noise_below_the_phase_transition(self):
        """Under ``(1 + sqrt(gamma))^2`` the spike branch is worth nothing.

        With the floor switched off this is the pure BBP statement: no
        population spike is detectable there, so the direction carries its own
        noise level and nothing more.
        """
        gamma, sigma2 = 4.0, 2.0
        edge = (1.0 + np.sqrt(gamma)) ** 2
        below = np.array([0.5, 1.0, edge - 0.5]) * sigma2
        assert np.allclose(spiked_oos_variance(below, sigma2, gamma, excess_floor=0.0),
                           np.minimum(sigma2, below))

    def test_floor_keeps_a_share_of_the_excess_below_the_transition(self):
        """The floor is a floor on the excess over the noise level, not on it."""
        gamma, sigma2, floor = 4.0, 2.0, 0.3
        edge = (1.0 + np.sqrt(gamma)) ** 2
        lam = np.array([edge - 0.5, edge - 3.0]) * sigma2
        out = spiked_oos_variance(lam, sigma2, gamma, excess_floor=floor)
        assert np.allclose(out, sigma2 + floor * (lam - sigma2))
        # A direction already at or below its own noise level is left alone,
        # never raised to meet the floor.
        quiet = np.array([0.5 * sigma2])
        assert spiked_oos_variance(quiet, sigma2, gamma, excess_floor=floor) == quiet

    def test_floor_does_not_bind_on_a_clearly_detectable_spike(self):
        """Well above the transition the oracle already keeps more than the floor."""
        gamma, sigma2 = 4.0, 1.0
        lam = np.array([200.0])
        assert (spiked_oos_variance(lam, sigma2, gamma, excess_floor=0.3)
                == spiked_oos_variance(lam, sigma2, gamma, excess_floor=0.0))

    def test_continuous_at_the_phase_transition(self):
        """Both branches meet, floor or no floor — nothing jumps at the edge."""
        gamma, sigma2 = 4.0, 1.5
        edge = (1.0 + np.sqrt(gamma)) ** 2 * sigma2
        for floor in (0.0, 0.3):
            above = spiked_oos_variance(np.array([edge * (1 + 1e-9)]), sigma2,
                                        gamma, excess_floor=floor)
            below = spiked_oos_variance(np.array([edge * (1 - 1e-9)]), sigma2,
                                        gamma, excess_floor=floor)
            # The overlap rises like sqrt(lam - edge) just above the
            # transition, so the two sides agree to the square root of the
            # perturbation rather than to it.
            assert above[0] == pytest.approx(below[0], rel=1e-3)
            assert above[0] == pytest.approx(sigma2 + floor * (edge - sigma2), rel=1e-3)

    def test_shrinks_harder_the_worse_the_aspect_ratio(self):
        lam = np.array([30.0])
        ratios = [spiked_oos_variance(lam, 1.0, g)[0] / lam[0]
                  for g in (0.5, 2.0, 8.0)]
        assert ratios[0] > ratios[1] > ratios[2]

    def test_one_sigma2_per_direction(self):
        """A per-direction noise level is what ``direction_noise`` hands over.

        The same sample eigenvalue means less when the direction's own noise
        floor is higher: more of it is explained by the noise, so less of it
        survives. Which is the whole reason the noise level is measured per
        direction rather than pooled over the panel.
        """
        lam = np.array([40.0, 40.0])
        out = spiked_oos_variance(lam, np.array([1.0, 4.0]), 4.0)
        assert out[0] > out[1]

    def test_direction_noise_is_the_quadratic_form(self):
        L = np.array([[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]])
        var_u = np.array([1.0, 4.0, 9.0])
        assert np.allclose(direction_noise(L, var_u),
                           [0.36 * 1.0 + 0.64 * 4.0, 9.0])


class TestPcaVarianceDebias:
    def test_sample_reports_no_scale_and_no_shift(self, data):
        """``pca_variance: sample`` leaves the factor model nothing to hand back.

        That is the pre-2026-09-20 model, and the option is off exactly when
        the fit reports neither half of the reallocation — so F and D are
        whatever their own estimators made them, bit for bit. ``debiased``,
        the schema default since 2026-09-20, reports both and moves both.
        """
        tw, td, date = _window(data)
        pinned = _characteristic()               # the helper pins "sample"
        pinned.prepare_walk_forward(data)
        out = pinned.fit_window(tw, td, date, 0)
        fit = pinned.factor_model.fit(tw)
        assert fit.factor_var_scale is None and fit.residual_var_shift is None

        default = _characteristic(pca_variance=FactorModelSpec().pca_variance)
        default.prepare_walk_forward(data)
        moved = default.fit_window(tw, td, date, 0)
        default_fit = default.factor_model.fit(tw)
        assert default_fit.factor_var_scale is not None
        assert default_fit.residual_var_shift is not None
        assert not np.array_equal(out.F, moved.F)
        assert not np.array_equal(out.D_diag, moved.D_diag)

    def test_rejects_an_unknown_setting(self):
        with pytest.raises(ValueError, match="pca_variance"):
            _characteristic(pca_variance="mp")

    def test_debiased_variances_are_below_the_sample_ones(self, data):
        tw, td, date = _window(data)
        K_char = K_CHAR_DEFAULT
        sample = _characteristic()
        sample.prepare_walk_forward(data)
        a = sample.fit_window(tw, td, date, 0)

        debiased = _characteristic(pca_variance="debiased")
        debiased.prepare_walk_forward(data)
        b = debiased.fit_window(tw, td, date, 0)

        lam, lam_hat = np.diag(a.F)[K_char:], np.diag(b.F)[K_char:]
        assert np.all(lam_hat <= lam + 1e-18)
        assert np.any(lam_hat < lam)                     # it does something
        # ...and only to the residual PCA block.
        assert np.allclose(a.F[:K_char, :K_char], b.F[:K_char, :K_char])
        # More D, to make up for it.
        assert np.all(b.D_diag >= a.D_diag - 1e-18)

    def test_total_residual_variance_per_name_is_unchanged(self, data):
        """``diag(Sigma)`` is the invariant: the split moves, the total does not.

        To a relative 1e-6 rather than to machine precision, and the gap is
        not the debiasing's. ``factor_cov._ensure_psd`` puts a 1e-8 ridge on
        F's diagonal — the characteristic block's dead sector columns have no
        variance, so its smallest eigenvalue is always below the threshold —
        and the scale multiplies the ridge along with the variance while the
        shift hands back the variance alone. The residue is
        ``(1 - scale_k) * 1e-8`` per factor, which is 3e-11 on a
        ``diag(Sigma)`` of 6e-4 here.
        """
        tw, td, date = _window(data)
        sample = _characteristic()
        sample.prepare_walk_forward(data)
        a = sample.fit_window(tw, td, date, 0)
        debiased = _characteristic(pca_variance="debiased")
        debiased.prepare_walk_forward(data)
        b = debiased.fit_window(tw, td, date, 0)

        def diag_sigma(est):
            return np.einsum("ik,kl,il->i", est.B, est.F, est.B) + est.D_diag

        assert np.allclose(diag_sigma(a), diag_sigma(b), rtol=1e-6, atol=0.0)

    def test_shift_accounts_for_exactly_what_the_scale_removed(self, data):
        """``sum_i shift_i == sum_k (1 - scale_k) lambda_k``, L being orthonormal."""
        tw, _, _ = _window(data)
        model = _characteristic(pca_variance="debiased").factor_model
        model.prepare(data)
        fit = model.fit(tw)
        K_char = K_CHAR_DEFAULT
        lam = np.var(fit.factor_returns.values[:, K_char:], axis=0, ddof=1)
        scale = np.asarray(fit.factor_var_scale)
        assert np.allclose(scale[:K_char], 1.0)
        assert np.all(scale[K_char:] <= 1.0)
        assert np.all(fit.residual_var_shift >= 0)
        assert fit.residual_var_shift.sum() == pytest.approx(
            float(((1.0 - scale[K_char:]) * lam).sum()))

    def test_no_residual_pca_block_leaves_it_a_no_op(self, data):
        """``n_factors: 0`` has no block to debias, so the option cannot bite."""
        tw, td, date = _window(data)
        est = _characteristic(k=0, pca_variance="debiased")
        est.prepare_walk_forward(data)
        out = est.fit_window(tw, td, date, 0)
        fit = est.factor_model.fit(tw)
        assert fit.factor_var_scale is None and fit.residual_var_shift is None
        _assert_valid(out, N_TICKERS, K_CHAR_DEFAULT, K_CHAR_DEFAULT, T_WEEKLY)

    def test_reported_in_meta(self, data):
        tw, td, date = _window(data)
        est = _characteristic(pca_variance="debiased")
        est.prepare_walk_forward(data)
        out = est.fit_window(tw, td, date, 0)
        assert 0.0 < out.meta["pca_var_scale"] <= 1.0
        assert 0.0 < out.meta["pca_var_scale_pc1"] <= 1.0

    def test_factor_var_scale_length_is_checked(self):
        fit = _toy_fit(np.random.RandomState(0).randn(50, 3))
        fit.factor_var_scale = np.ones(2)
        with pytest.raises(ValueError, match="factor_var_scale"):
            apply_factor_var_scale(np.eye(3), fit)

    def test_residual_var_shift_length_is_checked(self):
        fit = _toy_fit(np.random.RandomState(0).randn(50, 3))
        fit.residual_var_shift = np.ones(2)
        with pytest.raises(ValueError, match="residual_var_shift"):
            apply_variance_shift(np.ones(4), None, fit)


class TestScaleShrinkField:
    """``idiosyncratic.scale_shrink`` is a declared field, not a params key."""

    def test_reaches_the_estimator(self):
        for value in (0.0, 0.5, 1.0):
            est = build_covariance_estimator(_spec(
                "characteristic",
                idiosyncratic=IdiosyncraticSpec(method="garch",
                                                scale_shrink=value)))
            assert est.idio.scale_shrink == value

    def test_default_is_a_half(self):
        assert IdiosyncraticSpec().scale_shrink == 0.5
        est = build_covariance_estimator(_spec(
            "characteristic", idiosyncratic=IdiosyncraticSpec(method="garch")))
        assert est.idio.scale_shrink == 0.5


# ---------------------------------------------------------------------------
# (c) POET residual factor count
# ---------------------------------------------------------------------------

class TestPOET:
    def test_raises_k_above_k_primary(self, data):
        est = build_covariance_estimator(
            _spec("poet", factor_model=FactorModelSpec(n_factors=K_DEFAULT),
                  residual=ResidualSpec(method="poet", C=0.5, n_factors=7)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        assert out.K_primary == K_DEFAULT
        assert out.F.shape[0] == K_DEFAULT + 7 > out.K_primary

    def test_auto_residual_factor_count(self, data):
        est = build_covariance_estimator(
            _spec("poet", factor_model=FactorModelSpec(n_factors=K_DEFAULT),
                  residual=ResidualSpec(method="poet", C=0.5, n_factors=None)))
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
            _spec("pca_kalman", factor_model=FactorModelSpec(n_factors=K_DEFAULT),
                  factor_cov=_plain_fc(method="macro", window=26)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        _assert_valid(out, N_TICKERS, K_DEFAULT, K_DEFAULT, T_WEEKLY)

    def test_requires_macro(self, data):
        est = build_covariance_estimator(
            _spec("pca_kalman", factor_cov=_plain_fc(method="macro")))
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
        # macro is stripped below to test the no-macro path; pin factor_cov
        # explicitly since the schema default (vix) also requires macro data.
        spec = _spec("pca_kalman", sector_stress=SectorStressSpec(enabled=True),
                     factor_cov=_plain_fc(method="sample"))
        est = build_covariance_estimator(spec)
        est.prepare_walk_forward({k: v for k, v in data.items() if k != "macro"})
        D_stress = est.fit_window(tw, td, date, 0).D_diag

        base = build_covariance_estimator(
            _spec("pca_kalman", factor_cov=_plain_fc(method="sample")))
        base.prepare_walk_forward(data)
        assert np.allclose(D_stress, base.fit_window(tw, td, date, 0).D_diag)



# ---------------------------------------------------------------------------
# (e2) Specific-risk shrinkage
# ---------------------------------------------------------------------------

def _shrink_universe(per_sector=(20, 20, 7, 2)):
    """Tickers, a constituents frame and a D with one obvious outlier per sector.

    Sector sizes are chosen to hit all three group rules at once: 20 names split
    into terciles, 7 stay one group, 2 fall into the pooled bucket.
    """
    sectors = ["Energy", "Financials", "Utilities", "Health Care"]
    labels = [s for s, n in zip(sectors, per_sector) for _ in range(n)]
    tickers = [f"T{i:03d}" for i in range(len(labels))]
    constituents = pd.DataFrame({"ticker": tickers, "sector": labels})
    return tickers, constituents, np.array(labels, dtype=object)


def _shrinkage(q=0.1, **kw):
    shrinkage = SpecificRiskShrinkage(q=q, **kw)
    return shrinkage


class TestShrinkageGroups:
    def test_a_big_sector_splits_into_terciles(self):
        _, _, sectors = _shrink_universe()
        sigma = np.linspace(0.01, 0.10, len(sectors))
        groups = shrinkage_groups(sigma, sectors)
        energy = pd.Series(groups[sectors == "Energy"]).value_counts().to_dict()
        assert energy == {"Energy t1": 7, "Energy t2": 7, "Energy t3": 6}

    def test_a_small_sector_stays_one_group(self):
        _, _, sectors = _shrink_universe()
        sigma = np.linspace(0.01, 0.10, len(sectors))
        groups = shrinkage_groups(sigma, sectors)
        # 7 names cannot make three groups of five, so the sector is not split.
        assert set(groups[sectors == "Utilities"]) == {"Utilities"}

    def test_a_sector_below_the_minimum_is_pooled(self):
        _, _, sectors = _shrink_universe()
        sigma = np.linspace(0.01, 0.10, len(sectors))
        groups = shrinkage_groups(sigma, sectors)
        assert set(groups[sectors == "Health Care"]) == {POOLED_GROUP}

    def test_terciles_are_by_volatility_not_by_order(self):
        sectors = np.array(["Energy"] * 15, dtype=object)
        sigma = np.array([0.09, 0.01, 0.05] * 5)
        groups = shrinkage_groups(sigma, sectors)
        lowest = sigma[groups == "Energy t1"]
        highest = sigma[groups == "Energy t3"]
        assert lowest.max() < highest.min()

    def test_sector_mode_never_splits(self):
        _, _, sectors = _shrink_universe()
        sigma = np.linspace(0.01, 0.10, len(sectors))
        groups = shrinkage_groups(sigma, sectors, split_by_vol=False)
        assert set(groups[sectors == "Energy"]) == {"Energy"}


class TestSpecificRiskShrinkage:
    def test_q_zero_is_the_identity(self):
        tickers, constituents, _ = _shrink_universe()
        D = np.linspace(1e-4, 9e-4, len(tickers))
        shrinkage = _shrinkage(q=0.0)
        shrinkage.prepare({"constituents": constituents})
        D_out, meta = shrinkage.apply(D, tickers, None)

        assert np.allclose(D_out, D, rtol=1e-12, atol=0)
        assert meta["dshrink_v_mean"] == pytest.approx(1.0)
        assert meta["dshrink_trace_ratio"] == pytest.approx(1.0)
        assert meta["dshrink_dlogd_mean"] == pytest.approx(0.0, abs=1e-12)

    def test_outliers_are_pulled_toward_the_group_mean(self):
        # One group of 15, one name far above the rest.
        groups = np.array(["g"] * 15, dtype=object)
        sigma = np.concatenate([np.full(14, 0.03), [0.12]])
        D_out, v = shrink_specific_risk(sigma ** 2, groups, q=0.5)

        mean = sigma.mean()
        assert np.sqrt(D_out[-1]) < sigma[-1]          # the outlier came down
        assert np.sqrt(D_out[-1]) > mean               # but not all the way
        assert v[-1] < v[0]                            # and it moved most

    def test_a_name_at_its_group_mean_is_untouched(self):
        groups = np.array(["g"] * 5, dtype=object)
        sigma = np.array([0.01, 0.02, 0.03, 0.04, 0.05])   # mean exactly 0.03
        D_out, v = shrink_specific_risk(sigma ** 2, groups, q=1.0)

        assert v[2] == pytest.approx(1.0)
        assert np.sqrt(D_out[2]) == pytest.approx(sigma[2])

    def test_it_narrows_the_cross_section_and_lowers_the_trace(self):
        tickers, constituents, _ = _shrink_universe()
        rng = np.random.default_rng(3)
        D = rng.lognormal(mean=-8.0, sigma=0.8, size=len(tickers))
        shrinkage = _shrinkage(q=0.2)
        shrinkage.prepare({"constituents": constituents})
        D_out, meta = shrinkage.apply(D, tickers, None)

        assert np.std(np.log(D_out)) < np.std(np.log(D))
        # Shrinking volatilities toward a mean is a contraction, so the trace
        # falls: it is *not* preserved, and the meta says by how much.
        assert meta["dshrink_trace_ratio"] < 1.0
        assert meta["dshrink_trace_ratio"] == pytest.approx(D_out.sum() / D.sum())
        assert 0.0 < meta["dshrink_v_mean"] < 1.0
        assert meta["dshrink_dlogd_mean"] > 0.0

    def test_an_unknown_sector_is_a_group_of_its_own(self):
        tickers = [f"T{i}" for i in range(20)]
        # Ten names the constituents frame does not place at all.
        constituents = pd.DataFrame({"ticker": tickers[:10],
                                     "sector": ["Energy"] * 10})
        shrinkage = _shrinkage(q=0.3)
        shrinkage.prepare({"constituents": constituents})

        sectors = shrinkage.sectors_for(tickers)
        assert list(sectors[10:]) == ["Unknown"] * 10
        # Energy's vols are tiny and Unknown's large; if the two shared a group
        # the small ones would be pulled up. They are not.
        D = np.concatenate([np.full(10, 1e-4), np.full(10, 9e-4)])
        D_out, _ = shrinkage.apply(D, tickers, None)
        assert np.allclose(D_out, D)          # each group is already uniform

    def test_a_missing_constituents_frame_is_a_no_op(self):
        shrinkage = _shrinkage(q=0.5)
        shrinkage.prepare({})
        D = np.array([1e-4, 4e-4, 9e-4])
        D_out, meta = shrinkage.apply(D, ["A", "B", "C"], None)
        assert D_out is D and meta == {}

    def test_bad_settings_are_rejected(self):
        with pytest.raises(ValueError, match="shrink_groups"):
            SpecificRiskShrinkage(groups="sector_industry")
        with pytest.raises(ValueError, match="shrink_q"):
            SpecificRiskShrinkage(q=-0.1)


class TestSpecificRiskShrinkageInTheEstimator:
    def test_the_default_spec_leaves_d_untouched(self, data):
        tw, td, date = _window(data)
        plain = build_covariance_estimator(_spec("pca_kalman"))
        plain.prepare_walk_forward(data)
        est = plain.fit_window(tw, td, date, 0)

        assert not [k for k in est.meta if k.startswith("dshrink_")]

    def test_shrink_group_moves_d_and_records_what_it_did(self, data):
        tw, td, date = _window(data)
        plain = build_covariance_estimator(_spec("pca_kalman"))
        plain.prepare_walk_forward(data)
        D_plain = plain.fit_window(tw, td, date, 0).D_diag

        shrunk = build_covariance_estimator(_spec(
            "pca_kalman",
            idiosyncratic=IdiosyncraticSpec(method="sample", shrink="group", shrink_q=0.3)))
        shrunk.prepare_walk_forward(data)
        est = shrunk.fit_window(tw, td, date, 0)

        assert not np.allclose(D_plain, est.D_diag)
        assert np.std(np.log(est.D_diag)) < np.std(np.log(D_plain))
        assert est.meta["dshrink_trace_ratio"] == pytest.approx(
            est.D_diag.sum() / D_plain.sum())
        assert 0.0 < est.meta["dshrink_v_mean"] < 1.0

    def test_shrink_q_zero_reproduces_the_default_path(self, data):
        tw, td, date = _window(data)
        plain = build_covariance_estimator(_spec("pca_kalman"))
        plain.prepare_walk_forward(data)
        D_plain = plain.fit_window(tw, td, date, 0).D_diag

        zero = build_covariance_estimator(_spec(
            "pca_kalman",
            idiosyncratic=IdiosyncraticSpec(method="sample", shrink="group", shrink_q=0.0)))
        zero.prepare_walk_forward(data)
        est = zero.fit_window(tw, td, date, 0)

        assert np.allclose(est.D_diag, D_plain, rtol=1e-12, atol=0)
        assert est.meta["dshrink_v_mean"] == pytest.approx(1.0)

    def test_an_unknown_shrink_name_is_rejected(self, data):
        with pytest.raises(ValueError, match="shrink must be"):
            build_covariance_estimator(_spec(
                "pca_kalman", idiosyncratic=IdiosyncraticSpec(method="sample", shrink="bayes")))


# ---------------------------------------------------------------------------
# (f) GARCH idiosyncratic variance: residuals, weekly scale, per-step path
# ---------------------------------------------------------------------------

def _resid_fit(weekly: pd.DataFrame) -> FactorFit:
    """A FactorFit with a zero factor, so the residuals *are* the returns.

    That makes the GARCH idiosyncratic estimator readable in isolation: the
    daily residuals it models are exactly the daily returns handed to it, and
    the weekly residual variance it falls back on is exactly the weekly sample
    variance.
    """
    T, N = weekly.shape
    return FactorFit(
        factor_returns=pd.DataFrame(np.zeros((T, 1)), index=weekly.index, columns=["F1"]),
        loadings=np.zeros((N, 1)), residuals=weekly.fillna(0).values,
        K_primary=1, names=["F1"], universe=list(weekly.columns),
    )


def _daily_and_weekly(n_tickers=6, n_days=320, seed=7, sigma=0.01, regime=None):
    """Daily returns and the W-FRI weekly returns they sum to.

    Building the weekly frame by resampling the daily one means the two indices
    line up exactly, so a within-week aggregation can be checked without any
    reindex slack. ``regime`` (day, sigma) switches the volatility part-way.
    """
    rng = np.random.RandomState(seed)
    idx = pd.bdate_range("2019-01-04", periods=n_days)
    scale = np.full(n_days, sigma)
    if regime is not None:
        cut, sigma_late = regime
        scale[cut:] = sigma_late
    values = rng.standard_normal((n_days, n_tickers)) * scale[:, None]
    tickers = [f"TICK{i:03d}" for i in range(n_tickers)]
    daily = pd.DataFrame(values, index=idx, columns=tickers)
    return daily, daily.resample("W-FRI").sum()


def _mean_reverting_daily_and_weekly(n_tickers=20, n_days=520, seed=11,
                                     theta=0.5, sigma=0.01):
    """Daily returns that partly cancel within the week, and their weekly sums.

    Each column is an MA(1), ``x_t = z_t - theta z_{t-1}``, so consecutive days
    are negatively correlated and a week of them adds up to *less* than five
    daily variances: for theta = 0.5 the ratio is ``(5 + 5 theta^2 - 8 theta) /
    (1 + theta^2) = 1.8``, not 5. That is the same defect real daily residuals
    have, exaggerated enough to be visible in one window.
    """
    rng = np.random.RandomState(seed)
    z = rng.standard_normal((n_days + 1, n_tickers)) * sigma
    idx = pd.bdate_range("2019-01-07", periods=n_days)   # a Monday: whole weeks
    daily = pd.DataFrame(z[1:] - theta * z[:-1], index=idx,
                         columns=[f"TICK{i:03d}" for i in range(n_tickers)])
    return daily, daily.resample("W-FRI").sum()


def _garch_idio(refit_freq=13, **kw):
    from pipeline.estimation.idio import GarchIdioVar
    return GarchIdioVar(refit_freq=refit_freq, n_jobs=1, **kw)


class TestGarchIdio:
    def test_tracks_the_recent_regime_and_is_the_scaled_daily_forecast(self):
        """Quiet then loud residuals: D follows the loud regime, on the weekly scale."""
        from pipeline.estimation.garch import garch_variance_paths
        from pipeline.estimation.idio import daily_residuals

        daily, weekly = _daily_and_weekly(n_days=400, regime=(260, 0.03), sigma=0.005)
        fit = _resid_fit(weekly)
        est = _garch_idio()
        D, panel = est.estimate(weekly, daily, fit, weekly.index[-1], 0)

        # The weekly variance of the loud regime is 5 x 0.03^2; of the quiet one
        # 5 x 0.005^2. D must be much nearer the regime the window ends in.
        loud, quiet = 5 * 0.03 ** 2, 5 * 0.005 ** 2
        assert np.all(D > 10 * quiet)
        assert np.all((D > loud / 3) & (D < loud * 3))

        # D is the one-step-ahead daily conditional variance on the weekly
        # scale measured for that stock — the draws here are independent, so
        # that scale lands near the i.i.d. 5.
        paths = garch_variance_paths(daily, est._params, p=1, o=1, q=1)
        scale = est._scales(fit, daily_residuals(daily, fit))
        assert np.allclose(D, scale * paths.next_var.reindex(weekly.columns).values)
        assert np.all((scale > 4.0) & (scale < 6.0))
        assert panel.shape == (len(weekly), len(weekly.columns))

    def test_a_fixed_weekly_scale_is_the_old_five_times_rule(self):
        """``weekly_scale=5.0`` pins the multiplier back to the i.i.d. convention."""
        from pipeline.estimation.garch import garch_variance_paths

        daily, weekly = _daily_and_weekly(n_days=400, regime=(260, 0.03), sigma=0.005)
        est = _garch_idio(weekly_scale=5.0)
        D, _ = est.estimate(weekly, daily, _resid_fit(weekly), weekly.index[-1], 0)

        paths = garch_variance_paths(daily, est._params, p=1, o=1, q=1)
        assert np.allclose(D, 5.0 * paths.next_var.reindex(weekly.columns).values)
        # Pinned, so a change to the recursion or the fit cannot pass silently
        # (rel=1e-6 leaves room for the optimiser's last digits).
        assert D[0] == pytest.approx(0.00272321426, rel=1e-6)

    def test_the_empirical_scale_corrects_the_level_of_D(self):
        """Daily residuals that cancel within the week: a fixed 5 over-states D.

        The scale is measured per stock and shrunk toward the panel median, so
        it is the *level across names* that is being checked — a single
        stock's one-step GARCH forecast at the end of a window is noisy enough
        to sit well away from its own window variance either way.
        """
        daily, weekly = _mean_reverting_daily_and_weekly()
        fit = _resid_fit(weekly)
        weekly_var = np.var(fit.residuals, axis=0, ddof=1)

        D, _ = _garch_idio().estimate(weekly, daily, fit, weekly.index[-1], 0)
        D_fixed, _ = _garch_idio(weekly_scale=5.0).estimate(
            weekly, daily, fit, weekly.index[-1], 0)

        assert np.all(D < D_fixed)
        assert 0.8 <= np.median(D / weekly_var) <= 1.3      # the right level
        assert np.median(D_fixed / weekly_var) > 2.0        # the old one, ~2.5x too high

    def test_the_empirical_scale_is_shrunk_toward_the_cross_sectional_median(self):
        """``scale_shrink`` moves each stock's own ratio toward the panel's."""
        from pipeline.estimation.idio import daily_residuals

        daily, weekly = _mean_reverting_daily_and_weekly()
        fit = _resid_fit(weekly)
        resid = daily_residuals(daily, fit)

        own = _garch_idio(scale_shrink=1.0)._scales(fit, resid)
        shrunk = _garch_idio(scale_shrink=0.5)._scales(fit, resid)
        flat = _garch_idio(scale_shrink=0.0)._scales(fit, resid)

        assert np.all(own < 5.0)                              # below the i.i.d. 5
        assert np.allclose(flat, np.median(own))              # all one number
        assert np.allclose(shrunk, 0.5 * own + 0.5 * np.median(own))
        assert shrunk.std() < own.std()

    def test_newcomers_are_fitted_at_the_step_they_appear(self):
        """A name that joins the universe between refits is fitted now, not in 13 steps."""
        daily, weekly = _daily_and_weekly(n_tickers=10, n_days=400)
        first, joined = list(weekly.columns[:6]), list(weekly.columns[6:])

        est = _garch_idio(refit_freq=13)
        est.estimate(weekly[first], daily[first], _resid_fit(weekly[first]),
                     weekly.index[-1], 0)
        assert set(est._params) == set(first)

        # Step 1 is inside the refit interval, so the six originals keep the
        # parameters fitted at step 0 and only the four newcomers are fitted.
        params_before = dict(est._params)
        fit_all = _resid_fit(weekly)
        D, panel = est.estimate(weekly, daily, fit_all, weekly.index[-1], 1)

        assert est._last_refit == 0                          # no full refit
        assert set(est._params) == set(weekly.columns)       # newcomers have parameters
        for ticker in first:
            assert np.array_equal(est._params[ticker], params_before[ticker])

        # And none of them fell back to the sample variance of weekly residuals.
        fallback = np.var(fit_all.residuals, axis=0, ddof=1)
        assert not np.any(np.isclose(D, fallback))
        assert panel.notna().all().all()

    def test_the_path_is_updated_between_refits(self):
        """refit_freq=13: steps 1 and 2 re-filter, they do not freeze on a constant."""
        daily, weekly = _daily_and_weekly(n_days=400, regime=(260, 0.03), sigma=0.005)
        est = _garch_idio(refit_freq=13)

        seen = []
        for step in range(3):
            train_weekly = weekly.iloc[:len(weekly) - 2 + step]
            train_daily = daily.loc[:train_weekly.index[-1]]
            D, panel = est.estimate(train_weekly, train_daily, _resid_fit(train_weekly),
                                    train_weekly.index[-1], step)
            assert len(np.unique(D)) == len(D)          # a per-stock number, not a constant
            assert not np.allclose(D, 1e-4)             # never the old constant fallback
            assert panel.index.equals(train_weekly.index)
            assert panel.notna().all().all()
            seen.append(D)

        assert est._last_refit == 0                     # only one refit happened
        for earlier, later in zip(seen, seen[1:]):
            assert not np.allclose(earlier, later)      # but D moved at every step

    def test_the_panel_is_the_within_week_sum_of_the_daily_path(self):
        """The observation noise is a *weekly* variance: days add up, they do not average."""
        from pipeline.estimation.garch import garch_variance_paths

        daily, weekly = _daily_and_weekly(n_days=320)
        est = _garch_idio()
        _, panel = est.estimate(weekly, daily, _resid_fit(weekly), weekly.index[-1], 0)

        paths = garch_variance_paths(daily, est._params, p=1, o=1, q=1)
        expected = paths.daily_var.resample("W-FRI").sum()
        pd.testing.assert_frame_equal(panel, expected[panel.columns], check_freq=False)

    def test_too_few_observations_warns_and_falls_back_to_weekly_variance(self):
        """Below 100 daily residuals nothing can be fitted; 1e-4 is not the answer."""
        daily, weekly = _daily_and_weekly(n_days=60)
        fit = _resid_fit(weekly)
        est = _garch_idio()

        with pytest.warns(UserWarning, match="No GARCH fit for 6 of 6 assets"):
            D, panel = est.estimate(weekly, daily, fit, weekly.index[-1], 0)

        expected = np.var(fit.residuals, axis=0, ddof=1)
        assert np.allclose(D, expected)
        assert np.allclose(panel.values, np.broadcast_to(expected, panel.shape))

    def test_refit_cache_is_shared(self):
        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, date = _window(small)

        spec = CovarianceSpec(method="pca_kalman",
                              factor_model=FactorModelSpec(n_factors=2),
                              idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=1),
                              frame=FrameSpec(enabled=False))
        cache = {}

        est_a = build_covariance_estimator(spec)
        est_a.prepare_walk_forward(small, cache=cache)
        out0 = est_a.fit_window(tw, td, date, 0)
        assert len(cache) == 1
        params_first = est_a.idio._params

        # A second estimator over the identical window must hit the cache
        est_b = build_covariance_estimator(spec)
        est_b.prepare_walk_forward(small, cache=cache)
        out1 = est_b.fit_window(tw, td, date, 1)
        assert len(cache) == 1                       # no new fit was stored
        assert set(est_b.idio._params) == set(params_first)
        assert np.allclose(out0.D_diag, out1.D_diag)

        _assert_valid(out0, 6, 2, 2, 60)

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
                              idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=1),
                              frame=FrameSpec(enabled=False))
        cache = DiskCache(tmp_path)

        est_a = build_covariance_estimator(spec)
        est_a.prepare_walk_forward(small, cache=cache)
        out0 = est_a.fit_window(tw, td, date, 0)
        assert len(cache) == 1
        assert len(n_fits) == 1

        # A second estimator — and, in a parallel run, a second process — sees
        # the same key and reads the fit back off disk instead of refitting.
        est_b = build_covariance_estimator(spec)
        est_b.prepare_walk_forward(small, cache=DiskCache(tmp_path))
        out1 = est_b.fit_window(tw, td, date, 1)
        assert len(cache) == 1
        assert len(n_fits) == 1                        # no second fit
        assert np.allclose(out0.D_diag, out1.D_diag)   # identical to a fresh fit

    def test_cache_key_is_stable_universe_sensitive_and_marks_the_residuals(self):
        from pipeline.estimation.idio import GarchIdioVar

        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, _ = _window(small)
        universe = list(tw.columns)

        key = GarchIdioVar()._cache_key(td, universe)
        assert key == GarchIdioVar()._cache_key(td, list(universe))
        assert all(isinstance(part, (str, int, pd.Timestamp)) for part in key)
        assert key != GarchIdioVar()._cache_key(td, universe[::-1])
        # What was fitted is part of the key, so entries written when the models
        # were fitted on total returns are never read back.
        assert "resid" in key

    def test_cache_key_moves_when_the_returns_do(self):
        """A price refresh must invalidate the fits made from the old numbers.

        Same window dates, same universe, one daily return changed — which is
        what a vendor re-adjustment leaves behind, and what the key could not
        see before 2026-09-21.
        """
        from pipeline.estimation.idio import GarchIdioVar

        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, _ = _window(small)
        universe = list(tw.columns)

        refreshed = td.copy()
        refreshed.iloc[10, 0] += 1e-6

        assert refreshed.index.equals(td.index)
        assert list(refreshed.columns) == list(td.columns)
        assert GarchIdioVar()._cache_key(refreshed, universe) \
            != GarchIdioVar()._cache_key(td, universe)

    def test_no_refit_between_intervals(self):
        small = _make_data(n_tickers=6, t_weekly=60, t_daily=400, seed=1)
        tw, td, date = _window(small)

        est = build_covariance_estimator(CovarianceSpec(
            method="pca_kalman",
            factor_model=FactorModelSpec(n_factors=2),
            idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=13),
            frame=FrameSpec(enabled=False)))
        est.prepare_walk_forward(small, cache=None)
        est.fit_window(tw, td, date, 0)
        params = est.idio._params
        est.fit_window(tw, td, date, 1)     # within the refit interval
        assert est.idio._params is params   # same parameters: no refit happened

    def test_fwl_residuals_go_through_the_model_projection(self):
        """FWL: loadings are [B_etf | pca] and the daily factors [etf | resid pca]."""
        small = _make_data(n_tickers=20, t_weekly=80, t_daily=400, seed=3)
        tw, td, date = _window(small)

        est = build_covariance_estimator(CovarianceSpec(
            method="hybrid_fwl",
            factor_model=FactorModelSpec(n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="garch", refit_freq=13, n_jobs=1),
            frame=FrameSpec(enabled=False)))
        est.prepare_walk_forward(small, cache=None)
        out = est.fit_window(tw, td, date, 0)

        k_total = out.B.shape[1]
        _assert_valid(out, 20, k_total, k_total, 80)
        assert len(np.unique(out.D_diag)) == 20

    def test_residuals_are_smaller_than_total_returns(self):
        """D models what B F B' does not: the residual, not the whole return."""
        from pipeline.estimation.idio import daily_residuals

        small = _make_data(n_tickers=20, t_weekly=80, t_daily=400, seed=3)
        tw, td, _ = _window(small)
        fit = build_covariance_estimator(
            _spec("pca_kalman", factor_model=FactorModelSpec(n_factors=K_DEFAULT))
        ).factor_model.fit(tw)

        resid = daily_residuals(td, fit)
        assert resid.shape == td.shape
        # The factor block carries most of the variance, so what is left over is
        # a fraction of it. (Per name it is only *usually* smaller: the loadings
        # are fitted weekly and applied daily.)
        assert resid.var().sum() < 0.7 * td.var().sum()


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
            "factor_model", factor_cov=_plain_fc(method="toy_ewma",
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
                "factor_model", factor_cov=_plain_fc(method="sample",
                                                         params={"lam": 0.9})))

    def test_warning_names_the_class_and_the_accepted_arguments(self):
        msgs = _no_warnings(lambda: build_covariance_estimator(_spec(
            "factor_model", factor_cov=_plain_fc(method="sample",
                                                     params={"lam": 0.9}))))
        assert len(msgs) == 1
        assert "SampleFactorCov" in msgs[0]
        assert "lam" in msgs[0] and "ledoit_wolf" in msgs[0]

    def test_several_dropped_keys_warn_once(self):
        msgs = _no_warnings(lambda: build_covariance_estimator(_spec(
            "factor_model", factor_cov=_plain_fc(method="sample",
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

def _toy_fit(factor_returns: np.ndarray, blocks=None, names=None,
              block_labels=None) -> FactorFit:
    """A FactorFit carrying nothing but the factor returns a ``factor_cov`` reads.

    ``names`` defaults to ``PC1..PCK`` — no ``market`` column, which is what a
    plain PCA fit looks like and what ``gamma_market`` is meant to refuse.
    """
    T, K = factor_returns.shape
    index = pd.date_range("2018-01-05", periods=T, freq="W-FRI")
    names = list(names) if names is not None else [f"PC{k+1}" for k in range(K)]
    return FactorFit(
        factor_returns=pd.DataFrame(factor_returns, index=index, columns=names),
        loadings=np.eye(K), residuals=np.zeros((T, K)),
        K_primary=K, names=names, blocks=blocks, block_labels=block_labels,
    )


class TestEwmaFactorCov:
    def test_follows_the_recent_regime(self):
        """First half sigma=1, second half sigma=2: EWMA lands nearer the second."""
        rng = np.random.RandomState(0)
        half = 104
        fr = np.vstack([rng.randn(half, 3) * 1.0, rng.randn(half, 3) * 2.0])
        fit = _toy_fit(fr)

        F_ewma = build_factor_cov("ewma", _plain_fc(method="ewma", half_life=13))
        F_sample = build_factor_cov("sample", _plain_fc(method="sample"))
        ewma_var = np.diag(F_ewma.estimate(fit, None))
        sample_var = np.diag(F_sample.estimate(fit, None))

        recent_var = fr[half:].var(axis=0)
        assert np.all(ewma_var > sample_var)
        assert np.all(np.abs(ewma_var - recent_var) < np.abs(sample_var - recent_var))

    def test_needs_no_daily_data(self):
        fit = _toy_fit(np.random.RandomState(1).randn(60, 3))
        est = build_factor_cov("ewma", _plain_fc(method="ewma"))
        assert est.estimate(fit, None, None).shape == (3, 3)


def _vix_data(index, values) -> dict:
    """A data dict carrying nothing but a daily VIX column."""
    return {"macro": pd.DataFrame({"vix": np.asarray(values, dtype=float)}, index=index)}


class TestVixScaledFactorCov:
    """``vix``: the sample (or EWMA) F times (VIX_t / window median) ** gamma."""

    @staticmethod
    def _fit(T=104, K=3, seed=7, blocks=None):
        return _toy_fit(np.random.RandomState(seed).randn(T, K), blocks=blocks)

    @staticmethod
    def _daily_index(fit, extra_days=5):
        """A daily index spanning the fit's weeks, a few days past the last one."""
        return pd.date_range(fit.factor_returns.index[0],
                             fit.factor_returns.index[-1] + pd.Timedelta(days=extra_days),
                             freq="D")

    def _build(self, **kwargs):
        return build_factor_cov("vix", _plain_fc(method="vix", **kwargs))

    def test_scale_is_one_when_vix_sits_at_the_window_median(self):
        """A VIX ending exactly on its own window median leaves F untouched."""
        fit = self._fit()
        index = self._daily_index(fit, extra_days=0)
        # 1 .. n with an odd length: the median is the middle value, and the
        # series is rotated so that value is also the last observation.
        n = len(index) if len(index) % 2 else len(index) - 1
        index = index[:n]
        values = np.arange(1.0, n + 1.0)
        median = float(np.median(values))
        values = np.roll(values, -(int(np.where(values == median)[0][0]) + 1))

        est = self._build()
        est.prepare(_vix_data(index, values))
        date = index[-1]
        assert est.scale(fit, date) == pytest.approx(1.0)
        assert np.allclose(est.estimate(fit, date),
                           build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, date))

    @pytest.mark.parametrize("gamma", [1.0, 0.5, 2.0])
    def test_scale_is_the_ratio_to_the_power_gamma(self, gamma):
        fit = self._fit()
        index = self._daily_index(fit)
        values = np.full(len(index), 16.0)
        values[-1] = 32.0                      # the quote at the rebalance date
        est = self._build(gamma=gamma)
        est.prepare(_vix_data(index, values))

        date = index[-1]
        assert est.scale(fit, date) == pytest.approx(2.0 ** gamma)
        F_sample = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, date)
        assert np.allclose(est.estimate(fit, date), (2.0 ** gamma) * F_sample)

    def test_the_median_is_taken_over_the_window_only(self):
        """History before the window's first factor-return week does not count."""
        fit = self._fit()
        index = pd.date_range(fit.factor_returns.index[0] - pd.Timedelta(days=400),
                              fit.factor_returns.index[-1], freq="D")
        in_window = index >= fit.factor_returns.index[0]
        values = np.where(in_window, 20.0, 100.0)     # a calm window after a crisis
        values[-1] = 40.0
        est = self._build(gamma=1.0)
        est.prepare(_vix_data(index, values))
        assert est.scale(fit, index[-1]) == pytest.approx(2.0)

    def test_blocks_are_kept(self):
        """A scalar multiple of a block-diagonal F is block-diagonal."""
        fit = self._fit(K=6, blocks=[(slice(0, 3), False), (slice(3, 6), True)])
        index = self._daily_index(fit)
        values = np.full(len(index), 16.0)
        values[-1] = 25.0
        est = self._build()
        est.prepare(_vix_data(index, values))

        F = est.estimate(fit, index[-1])
        assert np.all(F[:3, 3:] == 0)
        assert np.all(F[3:, :3] == 0)
        assert np.allclose(F[3:, 3:], np.diag(np.diag(F[3:, 3:])))

    def test_half_life_switches_the_base_to_ewma(self):
        """With ``half_life`` set the scaled matrix is the EWMA one, not the sample one."""
        fit = self._fit()
        index = self._daily_index(fit)
        values = np.full(len(index), 16.0)
        est = self._build(half_life=8)
        est.prepare(_vix_data(index, values))
        date = index[-1]

        F_ewma = build_factor_cov("ewma", _plain_fc(method="ewma",
                                                        half_life=8)).estimate(fit, date)
        assert est.scale(fit, date) == pytest.approx(1.0)
        assert np.allclose(est.estimate(fit, date), F_ewma)

    def test_missing_vix_is_an_error(self):
        est = self._build()
        with pytest.raises(ValueError, match="requires a 'vix' column"):
            est.prepare({"macro": pd.DataFrame({"hy_oas": [3.0]},
                                               index=pd.to_datetime(["2020-01-02"]))})

    # -- one gamma per block -------------------------------------------------

    @staticmethod
    def _blocked_fit(seed=11):
        """A 6-factor fit whose first 3 columns are the "named" block."""
        fr = np.random.RandomState(seed).randn(104, 6)
        return _toy_fit(fr, blocks=[(slice(0, 3), False), (slice(3, 6), True)])

    def _prepared(self, fit, ratio, **kwargs):
        """An estimator whose window ratio at the last daily date is ``ratio``."""
        index = self._daily_index(fit)
        values = np.full(len(index), 16.0)
        values[-1] = 16.0 * ratio
        est = self._build(**kwargs)
        est.prepare(_vix_data(index, values))
        return est, index[-1]

    def test_block_gammas_set_to_null_fall_back_to_gamma(self):
        """Nulled block exponents leave the scalar estimator exactly as it was."""
        fit = self._blocked_fit()
        est, date = self._prepared(fit, 2.0, gamma=0.5,
                                   gamma_named=None, gamma_pca=None)
        assert np.array_equal(est.exponents(fit), np.full(6, 0.5))
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        assert np.allclose(est.estimate(fit, date), 2.0 ** 0.5 * base)

    def test_the_spec_defaults_split_the_two_blocks_of_f(self):
        """1.25 over the named block, 0.75 over the residual PCA block."""
        fit = self._blocked_fit()
        est, date = self._prepared(fit, 2.0)
        assert np.array_equal(est.exponents(fit),
                              np.array([1.25] * 3 + [0.75] * 3))
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        assert np.allclose(np.diag(est.estimate(fit, date))[:3],
                           np.diag(base)[:3] * 2.0 ** 1.25)
        assert np.allclose(np.diag(est.estimate(fit, date))[3:],
                           np.diag(base)[3:] * 2.0 ** 0.75)

    def test_equal_block_gammas_reproduce_the_single_gamma_result(self):
        fit = self._blocked_fit()
        single, date = self._prepared(fit, 2.5, gamma=0.5,
                                      gamma_named=None, gamma_pca=None)
        split, _ = self._prepared(fit, 2.5, gamma_named=0.5, gamma_pca=0.5)
        assert np.array_equal(split.exponents(fit), single.exponents(fit))
        assert np.array_equal(split.estimate(fit, date), single.estimate(fit, date))

    def test_block_variances_scale_by_the_ratio_to_their_own_gamma(self):
        fit = self._blocked_fit()
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        ratio = 2.0
        est, date = self._prepared(fit, ratio, gamma_named=0.75, gamma_pca=0.0)
        F = est.estimate(fit, date)

        assert est.ratio(fit, date) == pytest.approx(ratio)
        assert np.allclose(np.diag(F)[:3], np.diag(base)[:3] * ratio ** 0.75)
        # gamma_pca 0 freezes the residual block at the sample variances.
        assert np.allclose(np.diag(F)[3:], np.diag(base)[3:])

    def test_correlations_are_preserved_by_unequal_block_gammas(self):
        fit = self._blocked_fit()
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        est, date = self._prepared(fit, 1.8, gamma_named=1.0, gamma_pca=0.25)
        F = est.estimate(fit, date)
        assert np.allclose(correlation_from_cov(F), correlation_from_cov(base))

    def test_blocks_survive_unequal_block_gammas(self):
        fit = self._blocked_fit()
        est, date = self._prepared(fit, 1.8, gamma_named=1.0, gamma_pca=0.0)
        F = est.estimate(fit, date)
        assert np.all(F[:3, 3:] == 0)
        assert np.all(F[3:, :3] == 0)
        assert np.allclose(F[3:, 3:], np.diag(np.diag(F[3:, 3:])))

    # -- what it records per step -------------------------------------------

    def test_meta_records_the_ratio_and_a_single_log_scale(self):
        """One exponent for every factor: one scale, ``gamma log r``."""
        fit = self._blocked_fit()
        est, date = self._prepared(fit, 2.0, gamma=0.5,
                                   gamma_named=None, gamma_pca=None)
        meta = est.meta(fit, date)
        assert meta["vix_ratio"] == pytest.approx(2.0)
        assert meta["vix_scale"] == pytest.approx(0.5 * np.log(2.0))
        assert "vix_scale_named" not in meta
        # ...and it is the log of what F was actually multiplied by.
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        assert np.exp(meta["vix_scale"]) == pytest.approx(
            np.diag(est.estimate(fit, date))[0] / np.diag(base)[0])

    def test_meta_splits_by_block_when_the_exponents_differ(self):
        fit = self._blocked_fit()
        est, date = self._prepared(fit, 2.0, gamma_named=1.0, gamma_pca=0.25)
        meta = est.meta(fit, date)
        assert meta["vix_scale_named"] == pytest.approx(np.log(2.0))
        assert meta["vix_scale_pca"] == pytest.approx(0.25 * np.log(2.0))
        assert "vix_scale" not in meta

    def test_meta_is_empty_for_the_estimators_that_have_nothing_to_report(self):
        fit = self._blocked_fit()
        assert build_factor_cov("sample", _plain_fc(method="sample")).meta(fit, None) == {}

    def test_a_fit_with_no_blocks_falls_back_to_gamma(self):
        """A plain PCA fit has no named / residual-PCA split, so it takes gamma."""
        fit = self._fit(K=3)
        assert not fit.blocks
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        est, date = self._prepared(fit, 4.0, gamma=0.5,
                                   gamma_named=1.25, gamma_pca=0.75)
        assert np.array_equal(est.exponents(fit), np.full(3, 0.5))
        assert np.allclose(est.estimate(fit, date), 2.0 * base)

    def test_the_default_spec_leaves_a_blockless_fit_at_gamma(self):
        """The 1.25 / 0.75 defaults do not reach a model that reports no blocks."""
        fit = self._fit(K=3)
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        est, date = self._prepared(fit, 3.0)
        assert np.array_equal(est.exponents(fit), np.full(3, 1.0))
        assert np.allclose(est.estimate(fit, date), 3.0 * base)

    def test_the_spec_carries_the_block_gammas_through(self):
        spec = _plain_fc(method="vix", gamma=1.0, gamma_named=0.5, gamma_pca=0.0)
        est = build_factor_cov("vix", spec)
        assert (est.gamma_named, est.gamma_pca) == (0.5, 0.0)

    def test_the_loader_maps_the_legacy_resid_keys(self):
        """``gamma_resid`` / ``gamma_tail_resid`` still load, under the new names."""
        from pipeline.specs.loader import load_spec_from_dict
        with pytest.warns(UserWarning) as record:
            spec = load_spec_from_dict({
                "name": "t",
                "defaults": {"covariance": {"factor_cov": {
                    "method": "vix", "gamma_named": 1.0, "gamma_resid": 0.25,
                    "gamma_tail_resid": 0.5}}},
                "strategies": {"A": {}},
            })
        said = " | ".join(str(w.message) for w in record)
        assert "gamma_resid is deprecated in favour of gamma_pca" in said
        assert "gamma_tail_resid is deprecated in favour of gamma_tail_pca" in said
        fc = spec.covariance.factor_cov
        assert (fc.gamma_named, fc.gamma_pca, fc.gamma_tail_pca) == (1.0, 0.25, 0.5)
        assert fc.params == {}          # mapped onto declared fields, not passed through

    # -- the market column apart from the tilts (gamma_market) ---------------

    @staticmethod
    def _named_fit(seed=13):
        """A 6-factor characteristic-shaped fit: market, 2 tilts, 1 industry, 2 PCs."""
        fr = np.random.RandomState(seed).randn(104, 6)
        return _toy_fit(
            fr,
            blocks=[(slice(0, 3), False), (slice(3, 4), True), (slice(4, 6), True)],
            block_labels=["named", "industry", "pca"],
            names=["market", "sector_A", "style_beta", "ind_X",
                   "ResidPC1", "ResidPC2"],
        )

    def _named_prepared(self, fit, ratio, **kwargs):
        est, date = self._prepared(fit, ratio, **kwargs)
        return est, date

    def test_the_market_split_is_off_by_default(self):
        """All three ``gamma_*market`` fields default to None: nothing is split."""
        est = self._build()
        assert (est.gamma_market, est.gamma_calm_market,
                est.gamma_tail_market) == (None, None, None)
        assert est.splits_market is False

    def test_an_unset_gamma_market_is_the_estimator_bit_for_bit(self):
        """Every exponent vector, and F itself, is exactly what it was."""
        fit = self._named_fit()
        plain, date = self._named_prepared(fit, 1.9)
        # Setting gamma_market to the value it would have inherited is the same
        # estimator too -- the split is a statement about which entry of a
        # vector is written, not about how it is written.
        same, _ = self._named_prepared(fit, 1.9, gamma_market=1.25)
        for exps in ("exponents", "tail_exponents", "calm_exponents"):
            assert np.array_equal(getattr(plain, exps)(fit),
                                  getattr(same, exps)(fit))
        assert np.array_equal(plain.estimate(fit, date), same.estimate(fit, date))

    def test_only_the_market_column_moves_when_gamma_market_is_set(self):
        """The sectors, styles, sub-industries and PCs keep their own exponents."""
        fit = self._named_fit()
        plain, _ = self._named_prepared(fit, 1.9)
        split, _ = self._named_prepared(fit, 1.9, gamma_market=1.5)
        g0, g1 = plain.exponents(fit), split.exponents(fit)
        assert g1[0] == 1.5 and g0[0] == 1.25
        assert np.array_equal(g0[1:], g1[1:])
        # ...and the tilts keep gamma_named when it moves, the market does not.
        tilts, _ = self._named_prepared(fit, 1.9, gamma_market=1.25,
                                        gamma_named=0.85)
        assert np.array_equal(tilts.exponents(fit),
                              np.array([1.25, 0.85, 0.85, 0.85, 0.75, 0.75]))

    def test_the_market_column_is_found_by_name_not_by_position(self):
        """A fit whose market column is not first still has *it* rescaled."""
        fr = np.random.RandomState(5).randn(104, 3)
        fit = _toy_fit(fr, blocks=[(slice(0, 3), False)],
                       names=["style_beta", "market", "sector_A"])
        est, _ = self._named_prepared(fit, 2.0, gamma_market=1.5)
        assert est.market_column(fit) == 1
        assert np.array_equal(est.exponents(fit), np.array([1.25, 1.5, 1.25]))

    def test_a_fit_with_no_market_column_is_refused(self):
        """Plain PCA has no intercept column, so the split has nothing to name."""
        fit = self._fit(K=3)                      # PC1..PC3
        est, _ = self._named_prepared(fit, 2.0, gamma_market=1.5)
        with pytest.raises(ValueError, match="no 'market' column"):
            est.exponents(fit)

    def test_the_cross_term_picks_up_the_geometric_mean_of_the_two_powers(self):
        """``F[market, tilt] * r ** ((g_m + g_t) / 2)`` -- and correlations kept."""
        fit = self._named_fit()
        ratio = 2.0
        # The calm hinge is off here, so the response is the pure power of r and
        # the formula is exact rather than approximate.
        est, date = self._named_prepared(fit, ratio, gamma_market=1.5,
                                         gamma_named=0.85, gamma_calm_named=None)
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        F = est.estimate(fit, date)
        assert F[0, 1] == pytest.approx(base[0, 1] * ratio ** ((1.5 + 0.85) / 2))
        assert F[0, 0] == pytest.approx(base[0, 0] * ratio ** 1.5)
        assert F[1, 1] == pytest.approx(base[1, 1] * ratio ** 0.85)
        assert np.allclose(correlation_from_cov(F), correlation_from_cov(base))

    def test_a_lower_tilt_exponent_lowers_the_predicted_cancellation(self):
        """Why the split exists: the hedge's cross term grows more slowly than
        the market leg it hedges, which one exponent cannot express."""
        fit = self._named_fit()
        # A book like minimum-variance's: one unit of market held against
        # sector and style tilts that move *with* it, so the cross term is
        # negative and the prediction is a cancellation.
        a = np.array([1.0, -0.6, -0.4, 0.0, 0.0, 0.0])

        def pieces(est, date):
            F = est.estimate(fit, date)
            market = a[0] ** 2 * F[0, 0]
            tilt = a[1:3] @ F[1:3, 1:3] @ a[1:3]
            return market, tilt, a @ F @ a - market - tilt

        def cancellation(est, date):
            market, tilt, cross = pieces(est, date)
            return cross / (market + tilt)

        stress, stress_date = self._named_prepared(fit, 2.0, gamma_calm_named=None)
        calm, calm_date = self._named_prepared(fit, 1.0, gamma_calm_named=None)
        # One exponent multiplies the market leg, the tilt leg and the cross
        # term by the same power of r, so the ratio cannot move with r at all.
        assert cancellation(stress, stress_date) == pytest.approx(
            cancellation(calm, calm_date))

        split_kwargs = dict(gamma_market=1.5, gamma_named=0.85,
                            gamma_calm_named=None)
        split_stress, _ = self._named_prepared(fit, 2.0, **split_kwargs)
        split_calm, _ = self._named_prepared(fit, 1.0, **split_kwargs)
        # Two exponents: the cross term is r ** ((g_m + g_t) / 2) against the
        # market leg's r ** g_m, so it falls away relative to it as r rises.
        def cross_over_market(est, date):
            market, _tilt, cross = pieces(est, date)
            return abs(cross) / market

        assert (cross_over_market(split_stress, stress_date)
                < cross_over_market(split_calm, calm_date))
        assert cross_over_market(split_stress, stress_date) == pytest.approx(
            cross_over_market(split_calm, calm_date) * 2.0 ** ((0.85 - 1.5) / 2))
        # ...and with one exponent that same ratio is flat in r.
        assert cross_over_market(stress, stress_date) == pytest.approx(
            cross_over_market(calm, calm_date))

    def test_an_unset_market_hinge_is_no_hinge_on_the_market_column(self):
        """With no calm or tail exponent anywhere, moving the body exponent must
        not bend the market's curve: the fallback is its OWN body exponent."""
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_market=1.5,
                                      gamma_named=0.85, gamma_calm_named=None)
        assert np.array_equal(est.calm_exponents(fit), est.exponents(fit))
        assert np.array_equal(est.tail_exponents(fit), est.exponents(fit))

    def test_the_market_takes_the_named_calm_exponent_unless_given_its_own(self):
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_market=1.5, gamma_named=0.85,
                                      gamma_calm_named=2.5)
        assert est.calm_exponents(fit)[0] == 2.5          # gamma_calm_named
        own, _ = self._named_prepared(fit, 1.9, gamma_market=1.5, gamma_named=0.85,
                                      gamma_calm_named=2.5, gamma_calm_market=3.0)
        assert own.calm_exponents(fit)[0] == 3.0
        assert own.calm_exponents(fit)[1] == 2.5          # the tilts keep theirs

    def test_meta_reports_the_market_scale_apart_from_the_tilts(self):
        fit = self._named_fit()
        est, date = self._named_prepared(fit, 2.0, gamma_market=1.5,
                                         gamma_named=0.85, gamma_calm_named=None)
        meta = est.meta(fit, date)
        assert meta["vix_scale_market"] == pytest.approx(1.5 * np.log(2.0))
        assert meta["vix_scale_named"] == pytest.approx(0.85 * np.log(2.0))
        assert meta["vix_scale_industry"] == pytest.approx(0.85 * np.log(2.0))
        assert meta["vix_scale_pca"] == pytest.approx(0.75 * np.log(2.0))
        assert "vix_scale" not in meta

    def test_meta_has_no_market_key_with_the_split_off(self):
        fit = self._named_fit()
        est, date = self._named_prepared(fit, 2.0)
        assert "vix_scale_market" not in est.meta(fit, date)

    def test_block_log_scale_is_per_column_when_the_market_is_split(self):
        """The regime layer's netting curve: one per column once the block's
        exponents differ, which ``regime.net_of_exponent`` already accepts."""
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_market=1.5,
                                      gamma_named=0.85, gamma_calm_named=None)
        x = np.log(np.array([0.8, 1.0, 1.6]))
        phi = est.block_log_scale(fit, slice(0, 3), x)
        assert phi.shape == (3, 3)
        assert np.allclose(phi[:, 0], 1.5 * x)
        assert np.allclose(phi[:, 1], 0.85 * x)
        # Off, the block has one curve and the shape is the one it always had.
        plain, _ = self._named_prepared(fit, 1.9)
        assert plain.block_log_scale(fit, slice(0, 3), x).shape == (3,)

    # -- the sub-industry block's own body exponent (gamma_industry) ---------

    def test_gamma_industry_is_off_by_default(self):
        """Null, which is "inherit ``gamma_named``" -- what those columns took."""
        est = self._build()
        assert est.gamma_industry is None
        fit = self._named_fit()
        # All four named columns on one number, as before the field existed.
        assert np.array_equal(est.exponents(fit),
                              np.array([1.25, 1.25, 1.25, 1.25, 0.75, 0.75]))

    def test_an_unset_gamma_industry_is_the_estimator_bit_for_bit(self):
        """Setting it to the value it would have inherited changes nothing."""
        fit = self._named_fit()
        plain, date = self._named_prepared(fit, 1.9)
        same, _ = self._named_prepared(fit, 1.9, gamma_industry=1.25)
        for exps in ("exponents", "tail_exponents", "calm_exponents"):
            assert np.array_equal(getattr(plain, exps)(fit),
                                  getattr(same, exps)(fit))
        assert np.array_equal(plain.estimate(fit, date), same.estimate(fit, date))

    def test_only_the_industry_columns_move_when_gamma_industry_is_set(self):
        """The market, the tilts and the residual PCs keep their own exponents."""
        fit = self._named_fit()
        plain, date = self._named_prepared(fit, 1.9)
        split, _ = self._named_prepared(fit, 1.9, gamma_industry=3.0)
        assert np.array_equal(split.exponents(fit),
                              np.array([1.25, 1.25, 1.25, 3.0, 0.75, 0.75]))

        # ...and in F itself, where the industry block is diagonal-only, that
        # is exactly one entry.
        F0, F1 = plain.estimate(fit, date), split.estimate(fit, date)
        moved = ~np.isclose(F0, F1)
        assert moved[3, 3] and moved.sum() == 1

    def test_gamma_industry_is_resolved_by_block_label_not_by_column_name(self):
        """A fit with no sub-industry block has nowhere to put it, and is unmoved."""
        fit = self._blocked_fit()          # named + pca, no industry block
        plain, date = self._prepared(fit, 1.9)
        split, _ = self._prepared(fit, 1.9, gamma_industry=3.0)
        assert np.array_equal(plain.exponents(fit), split.exponents(fit))
        assert np.array_equal(plain.estimate(fit, date), split.estimate(fit, date))

    def test_the_three_named_groups_can_each_take_their_own_body_exponent(self):
        """market / tilts / industries, the split the factor-level fit asks for."""
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_market=1.25,
                                      gamma_named=0.70, gamma_industry=3.0)
        assert np.array_equal(est.exponents(fit),
                              np.array([1.25, 0.70, 0.70, 3.0, 0.75, 0.75]))

    def test_an_unset_industry_hinge_is_no_hinge_on_the_industry_block(self):
        """The hinges fall back to ``gamma_industry``, not to ``gamma_named``:
        moving the block's body must not bend its curve."""
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_industry=3.0,
                                      gamma_calm_named=None)
        assert np.array_equal(est.calm_exponents(fit), est.exponents(fit))
        assert np.array_equal(est.tail_exponents(fit), est.exponents(fit))

        # ...and with the named block's calm exponent on, as it is by default,
        # the industry block still has no calm term of its own.
        calm, _ = self._named_prepared(fit, 1.9, gamma_industry=3.0,
                                       gamma_calm_named=2.5)
        assert calm.calm_exponents(fit)[0] == 2.5           # gamma_calm_named
        assert calm.calm_exponents(fit)[3] == 3.0           # its own body

    def test_an_explicit_industry_hinge_still_wins(self):
        fit = self._named_fit()
        est, _ = self._named_prepared(fit, 1.9, gamma_industry=3.0,
                                      gamma_calm_industry=4.0,
                                      gamma_tail_industry=5.0)
        assert est.calm_exponents(fit)[3] == 4.0
        assert est.tail_exponents(fit)[3] == 5.0

    def test_meta_reports_the_industry_scale_apart_from_the_named_one(self):
        fit = self._named_fit()
        est, date = self._named_prepared(fit, 2.0, gamma_named=0.70,
                                         gamma_industry=3.0,
                                         gamma_calm_named=None)
        meta = est.meta(fit, date)
        assert meta["vix_scale_named"] == pytest.approx(0.70 * np.log(2.0))
        assert meta["vix_scale_industry"] == pytest.approx(3.0 * np.log(2.0))
        assert meta["vix_scale_pca"] == pytest.approx(0.75 * np.log(2.0))

    # -- the convex tail -----------------------------------------------------

    def test_softplus_survives_a_large_argument(self):
        """``logaddexp(0, z)``, so a big z is z itself and not an overflow."""
        assert softplus(800.0) == pytest.approx(800.0)
        assert softplus(-800.0) == pytest.approx(0.0)

    def test_phi_is_convex_in_log_ratio(self):
        """Second differences of phi on a grid are non-negative when g_tail > g."""
        x = np.linspace(-1.0, 1.5, 400)
        phi = convex_log_scale(x, 1.0, 2.0, np.log(1.4), 0.1)
        assert np.all(np.diff(phi, 2) >= -1e-12)

    def test_phi_slopes_are_g_below_the_knot_and_g_tail_above(self):
        """Far either side of the knot the curve is a straight line of the right slope."""
        x0, w = np.log(1.4), 0.1
        below = np.array([x0 - 20 * w, x0 - 19 * w])
        above = np.array([x0 + 19 * w, x0 + 20 * w])
        phi_below = convex_log_scale(below, 0.75, 2.5, x0, w)
        phi_above = convex_log_scale(above, 0.75, 2.5, x0, w)
        assert np.diff(phi_below)[0] / np.diff(below)[0] == pytest.approx(0.75, abs=1e-6)
        assert np.diff(phi_above)[0] / np.diff(above)[0] == pytest.approx(2.5, abs=1e-6)

    def test_a_narrow_width_is_the_hard_hinge(self):
        """``w -> 0``: phi becomes ``g x + (g_tail - g) max(x - x0, 0)``."""
        x0 = np.log(1.4)
        x = np.linspace(-1.0, 1.5, 200)
        hinge = 1.0 * x + (2.0 - 1.0) * np.maximum(x - x0, 0.0)
        assert np.allclose(convex_log_scale(x, 1.0, 2.0, x0, 1e-6), hinge, atol=1e-9)

    def test_the_knot_costs_w_log_2(self):
        """The softplus is not zero at the knot — it is ``w log 2`` — and that is all."""
        x0, w = np.log(1.4), 0.1
        excess = convex_log_scale(x0, 1.0, 2.0, x0, w) - 1.0 * x0
        assert excess == pytest.approx(w * np.log(2.0))

    def test_an_unset_tail_is_the_linear_estimator_exactly(self):
        """No ``gamma_tail`` anywhere: bit for bit the pre-convexity result."""
        fit = self._blocked_fit()
        plain, date = self._prepared(fit, 2.2, gamma=1.0)
        knotted, _ = self._prepared(fit, 2.2, gamma=1.0, knot=1.4, width=0.1)
        assert np.array_equal(knotted.estimate(fit, date), plain.estimate(fit, date))

    def test_a_tail_equal_to_gamma_is_the_linear_estimator_exactly(self):
        """``g_tail == g`` kills the extra term, and the power path is kept."""
        fit = self._blocked_fit()
        blocks_off = {"gamma_named": None, "gamma_pca": None}
        plain, date = self._prepared(fit, 2.2, gamma=0.75, **blocks_off)
        flat, _ = self._prepared(fit, 2.2, gamma=0.75, gamma_tail=0.75, **blocks_off)
        assert np.array_equal(flat.estimate(fit, date), plain.estimate(fit, date))
        assert flat.scale(fit, date) == plain.scale(fit, date)

    def test_per_block_tails_equal_to_their_own_gammas_change_nothing(self):
        fit = self._blocked_fit()
        plain, date = self._prepared(fit, 1.9, gamma_named=1.0, gamma_pca=0.25)
        flat, _ = self._prepared(fit, 1.9, gamma_named=1.0, gamma_pca=0.25,
                                 gamma_tail_named=1.0, gamma_tail_pca=0.25)
        assert np.array_equal(flat.estimate(fit, date), plain.estimate(fit, date))

    def test_tail_exponents_fall_back_block_then_scalar_then_gamma(self):
        fit = self._blocked_fit()
        est, _ = self._prepared(fit, 1.0, gamma_named=1.0, gamma_pca=0.5,
                                gamma_tail=2.0, gamma_tail_pca=0.5)
        # named: no gamma_tail_named, so gamma_tail; resid: its own, = its gamma.
        assert np.array_equal(est.tail_exponents(fit), np.array([2.0] * 3 + [0.5] * 3))
        bare, _ = self._prepared(fit, 1.0, gamma=0.5)
        assert np.array_equal(bare.tail_exponents(fit), bare.exponents(fit))

    def test_the_tail_lifts_the_stress_end_and_leaves_the_calm_end_alone(self):
        """Below the knot the convex scale is the linear one; above it, larger."""
        fit = self._fit()
        linear, _ = self._prepared(fit, 1.0, gamma=1.0)
        convex, _ = self._prepared(fit, 1.0, gamma=1.0, gamma_tail=2.0,
                                   knot=1.4, width=0.1)
        for ratio, ceiling in ((0.7, 1.01), (1.0, 1.01)):
            est_l, date = self._prepared(fit, ratio, gamma=1.0)
            est_c, _ = self._prepared(fit, ratio, gamma=1.0, gamma_tail=2.0,
                                      knot=1.4, width=0.1)
            assert 1.0 <= est_c.scale(fit, date) / est_l.scale(fit, date) < ceiling
        est_l, date = self._prepared(fit, 2.5, gamma=1.0)
        est_c, _ = self._prepared(fit, 2.5, gamma=1.0, gamma_tail=2.0,
                                  knot=1.4, width=0.1)
        assert est_c.scale(fit, date) / est_l.scale(fit, date) > 1.7
        assert linear.gamma_tail is None and convex.gamma_tail == 2.0

    def test_the_convex_scale_is_the_curve_applied_to_the_sample_f(self):
        fit = self._fit()
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        est, date = self._prepared(fit, 2.0, gamma=1.0, gamma_tail=2.0,
                                   knot=1.4, width=0.1)
        expected = np.exp(convex_log_scale(np.log(2.0), 1.0, 2.0, np.log(1.4), 0.1))
        assert np.allclose(est.estimate(fit, date), expected * base)

    def test_blocks_and_correlations_survive_the_convex_path(self):
        fit = self._blocked_fit()
        base = build_factor_cov("sample", _plain_fc(method="sample")).estimate(fit, None)
        est, date = self._prepared(fit, 2.4, gamma_named=1.0, gamma_pca=0.5,
                                   gamma_tail_named=2.0, gamma_tail_pca=0.5)
        F = est.estimate(fit, date)
        assert np.all(F[:3, 3:] == 0)
        assert np.all(F[3:, :3] == 0)
        assert np.allclose(F[3:, 3:], np.diag(np.diag(F[3:, 3:])))
        assert np.allclose(correlation_from_cov(F), correlation_from_cov(base))

    @pytest.mark.parametrize("bad", [{"knot": 0.0}, {"knot": -1.0}, {"width": 0.0},
                                     {"width": -0.1}])
    def test_a_knot_or_width_that_is_not_positive_is_an_error(self, bad):
        with pytest.raises(ValueError):
            self._build(**bad)

    def test_the_spec_carries_the_convex_settings_through(self):
        spec = _plain_fc(method="vix", gamma=1.0, gamma_tail=1.25,
                             gamma_tail_named=2.0, gamma_tail_pca=0.5,
                             knot=1.5, width=0.2)
        est = build_factor_cov("vix", spec)
        assert (est.gamma_tail, est.gamma_tail_named, est.gamma_tail_pca) == (1.25, 2.0, 0.5)
        assert (est.knot, est.width) == (1.5, 0.2)
        assert est.x0 == pytest.approx(np.log(1.5))

    def test_the_loader_carries_the_convex_settings_through(self):
        from pipeline.specs.loader import load_spec_from_dict
        spec = load_spec_from_dict({
            "name": "t",
            "defaults": {"covariance": {"factor_cov": {
                "method": "vix", "gamma": 1.0, "gamma_tail": 1.25,
                "knot": 1.4, "width": 0.1}}},
            "strategies": {"A": {}},
        })
        fc = spec.covariance.factor_cov
        assert (fc.gamma_tail, fc.knot, fc.width) == (1.25, 1.4, 0.1)
        assert fc.params == {}          # declared fields, not passthrough params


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
            factor_cov=_plain_fc(method=method),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False))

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
            factor_cov=_plain_fc(method=method)))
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
            est_a.prepare_walk_forward(small, cache=cache)
            F0 = est_a.fit_window(tw, td, date, 0).F
            assert len(cache) == 1 and len(n_fits) == 1

            # Within refit_freq the stored fits are reused: no lookup, no fit.
            est_a.fit_window(tw, td, date, 1)
            assert len(n_fits) == 1

            # A second estimator over the identical window reads the cache.
            est_b = build_covariance_estimator(self._spec_for("ogarch"))
            est_b.prepare_walk_forward(small, cache=cache)
            F1 = est_b.fit_window(tw, td, date, 1).F
            assert len(cache) == 1 and len(n_fits) == 1
            assert np.allclose(F0, F1)
        finally:
            fc.fit_factor_garch = real_fit

    def test_the_weekly_scale_is_measured_per_factor_and_clipped(self):
        """One factor per regime: i.i.d., mean-reverting, and trending past the cap."""
        from pipeline.estimation.factor_cov import OGarchFactorCov

        rng = np.random.RandomState(4)
        n_days, n_weeks = 500, 100
        z = rng.standard_normal(n_days + 1)
        daily = np.column_stack([
            rng.standard_normal(n_days),              # i.i.d.: ratio near 5
            z[1:] - 0.5 * z[:-1],                     # MA(1): ratio near 1.8
            rng.standard_normal(n_days) * 0.01,       # tiny daily moves, large
        ])                                            # weekly ones -> above the cap
        weekly = np.column_stack([
            daily[:n_weeks * 5, 0].reshape(n_weeks, 5).sum(axis=1),
            daily[:n_weeks * 5, 1].reshape(n_weeks, 5).sum(axis=1),
            rng.standard_normal(n_weeks),
        ])

        scale = OGarchFactorCov()._scales(weekly, daily)
        assert 4.0 < scale[0] < 6.0
        assert 1.2 < scale[1] < 2.6
        assert scale[2] == 10.0                       # clipped at the upper bound

        # A number in the spec replaces the measurement for every factor.
        assert np.allclose(OGarchFactorCov(weekly_scale=5.0)._scales(weekly, daily), 5.0)

    def test_cache_key_is_stable_and_name_sensitive(self):
        from pipeline.estimation.factor_cov import OGarchFactorCov

        index = pd.date_range("2020-01-01", periods=120, freq="B")
        daily = pd.DataFrame(np.zeros((120, 2)), index=index, columns=["PC1", "PC2"])
        key = OGarchFactorCov()._cache_key(daily)
        assert key == OGarchFactorCov()._cache_key(daily.copy())
        assert all(isinstance(part, (str, int, pd.Timestamp)) for part in key)
        assert key != OGarchFactorCov()._cache_key(daily.rename(columns={"PC2": "PC9"}))

    def test_cache_key_moves_when_the_factor_returns_do(self):
        """Same window, same factor names, one different number — a new key.

        The asset returns feed the factor returns, so a price refresh lands
        here too; before 2026-09-21 the fits made from the old ones would have
        been served against the new window.
        """
        from pipeline.estimation.factor_cov import OGarchFactorCov

        index = pd.date_range("2020-01-01", periods=120, freq="B")
        daily = pd.DataFrame(np.zeros((120, 2)), index=index, columns=["PC1", "PC2"])
        refreshed = daily.copy()
        refreshed.iloc[5, 1] = 1e-6
        assert OGarchFactorCov()._cache_key(refreshed) != OGarchFactorCov()._cache_key(daily)

    def test_short_daily_history_falls_back_to_ewma_variance(self):
        """fit_garch_single needs >= 100 observations; below that, EWMA fills in."""
        small = self._small()
        tw, td, date = _window(small)
        est = build_covariance_estimator(self._spec_for("ogarch"))
        est.prepare_walk_forward(small)
        with pytest.warns(UserWarning, match="GARCH fit failed"):
            F = est.fit_window(tw, td.iloc[-50:], date, 0).F
        assert np.all(np.diag(F) > 0)

    @pytest.mark.parametrize("method", ["ogarch", "dcc"])
    def test_a_fit_with_no_dead_column_takes_the_unmasked_path(self, method):
        """The live-day repair is a no-op where there is nothing to repair.

        A fit whose columns never switch off reports no daily mask at all
        (``FactorFit.live_days`` is None), so ``fit_factor_garch`` is handed
        None and fits on the whole daily frame, and ``usable_columns`` is all
        True so nothing is pooled and no column is dropped from the DCC. That
        is what keeps every PCA-family model's numbers exactly what they were.
        """
        from pipeline.estimation import factor_cov as fc

        small = self._small()
        tw, td, date = _window(small)
        seen = {}
        real_fit = fc.fit_factor_garch

        def recording_fit(daily_factors, p, o, q, live=None):
            seen["live"] = live
            return real_fit(daily_factors, p, o, q, live)

        est = build_covariance_estimator(self._spec_for(method))
        est.prepare_walk_forward(small)
        fc.fit_factor_garch = recording_fit
        try:
            F = est.fit_window(tw, td, date, 0).F
        finally:
            fc.fit_factor_garch = real_fit

        assert seen["live"] is None
        # ...and an all-live mask is reported as None too, so a model that
        # tracks liveness but never loses a column takes the same path.
        fit = est.factor_model.fit(tw)
        assert fit.live_days(td.index) is None
        fit.factor_live = np.ones((len(tw), fit.K), dtype=bool)
        assert fit.live_days(td.index) is None
        assert np.all(fc.usable_columns(fit, fc.FactorGarchFits(
            next_var=np.ones(fit.K), std_resid=np.zeros((1, fit.K)),
            fitted=np.ones(fit.K, dtype=bool),
            skipped=np.zeros(fit.K, dtype=bool), names=fit.names)))
        assert np.all(np.diag(F) > 0)

    def test_dcc_fits_one_recursion_per_full_block(self):
        """No blocks is one system, fitted as one — what ``dcc`` always did."""
        from pipeline.estimation import factor_cov as fc

        small = self._small()
        tw, td, date = _window(small)
        est = build_covariance_estimator(self._spec_for("dcc"))
        est.prepare_walk_forward(small)
        out = est.fit_window(tw, td, date, 0)

        fit = est.factor_model.fit(tw)
        assert fit.blocks is None
        daily = pd.DataFrame(fit.daily_factor_returns(td), index=td.index,
                             columns=fit.names)
        fits = fc.fit_factor_garch(daily, 1, 1, 1)
        R = fc.DCCFactorCov()._correlations(
            fit, fits, fc.ewma_cov(fit.factor_returns.values, fc.DEFAULT_HALF_LIFE),
            fc.usable_columns(fit, fits))
        assert np.allclose(R, fc.dcc_correlation_forecast(fits.std_resid))
        sd = np.sqrt(np.diag(out.F))
        assert np.allclose(out.F, np.outer(sd, sd) * R)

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


class TestRealizedFactorReturns:
    """``FactorFit.realize_factor_returns``: next week's factor returns.

    The weekly twin of the daily projection above — what the *model* says the
    week after the window delivered, which is the object the risk diagnostics
    score ``diag(F)`` against.
    """

    @staticmethod
    def _split(data):
        """(window, next week's returns) — the panel bar its last week, and it."""
        weekly = data["weekly_ret"]
        return weekly.iloc[:-1], weekly.iloc[-1]

    def test_pca_is_the_loadings_projection(self, data):
        """Orthonormal loadings: unchanged, the projection it always was."""
        train_weekly, r_next = self._split(data)
        fit = build_covariance_estimator(_spec("data_factor_model")).factor_model.fit(
            train_weekly)
        assert np.allclose(fit.realize_factor_returns(r_next),
                           r_next[fit.universe].values @ fit.loadings)
        # An array in the universe's order says the same thing as the Series.
        assert np.allclose(fit.realize_factor_returns(r_next[fit.universe].values),
                           fit.realize_factor_returns(r_next))

    def test_fwl_etf_block_is_the_next_weeks_etf_returns(self, data):
        """Observable factors are observed, not projected; the rest is the PCA block."""
        train_weekly, r_next = self._split(data)
        model = build_factor_model("fwl", FactorModelSpec(n_factors=4))
        model.prepare(data)
        fit = model.fit(train_weekly)

        etf = data["etf_weekly_ret"]
        n_etf = etf.shape[1]
        realized = fit.realize_factor_returns(r_next)
        assert np.allclose(realized[:n_etf], etf.loc[r_next.name].values)

        B_etf = np.asarray(fit.loadings)[:, :n_etf]
        resid = r_next[fit.universe].values - B_etf @ realized[:n_etf]
        assert np.allclose(realized[n_etf:], resid @ np.asarray(fit.loadings)[:, n_etf:])

    def test_kalman_loadings_are_a_cross_sectional_regression(self, data):
        """``pca_kalman``'s loadings are not orthonormal, so neither is the answer."""
        train_weekly, r_next = self._split(data)
        fit = build_factor_model("pca_kalman", FactorModelSpec(n_factors=4)).fit(
            train_weekly)
        B = np.asarray(fit.loadings)
        realized = fit.realize_factor_returns(r_next)

        expected = np.linalg.solve(B.T @ B + 1e-8 * np.eye(B.shape[1]),
                                   B.T @ r_next[fit.universe].values)
        assert np.allclose(realized, expected)
        assert not np.allclose(realized, r_next[fit.universe].values @ B)

    def test_the_estimate_carries_the_fits_answer(self, data):
        """``CovEstimate`` asks the factor model, not the loadings it was handed."""
        train_weekly, r_next = self._split(data)
        estimator = build_covariance_estimator(_spec("hybrid_fwl"))
        estimator.prepare_walk_forward(data)
        train_daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        est = estimator.fit_window(train_weekly, train_daily, train_weekly.index[-1], 0)

        fit = estimator.factor_model.fit(train_weekly)
        assert np.allclose(est.realize_factor_returns(r_next[est.universe].values),
                           fit.realize_factor_returns(r_next))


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
                factor_cov=_plain_fc(method="sample", ledoit_wolf=ledoit_wolf)))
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
            factor_cov=_plain_fc(method="sample", ledoit_wolf=True)))
        est.prepare_walk_forward(data)
        tw, td, date = _window(data)
        out = est.fit_window(tw, td, date, 0)
        expected, _ = ledoit_wolf_from_returns(out.factor_returns, alpha=None)
        assert np.allclose(out.F, expected)


# ---------------------------------------------------------------------------
# (j2) Nonlinear eigenvalue shrinkage of a full block
# ---------------------------------------------------------------------------

def _spiked_panel(T=104, K=18, spike=25.0, seed=0):
    """(T, K) returns with one spike and a spread bulk, and the true spectrum.

    The bulk is a *spread* of population eigenvalues rather than a flat noise
    level, because that is the case the shrinkage has to get right: a flat
    bulk is what linear shrinkage is already optimal for.
    """
    rng = np.random.RandomState(seed)
    population = np.concatenate([[spike], np.linspace(2.5, 0.4, K - 1)])
    return rng.randn(T, K) @ np.diag(np.sqrt(population)), population


class TestNonlinearEigenvalueShrinkage:
    """The estimator itself, and its placement inside the block loop."""

    def test_leading_eigenvalue_is_kept_exactly(self):
        X, _ = _spiked_panel()
        S = np.cov(X.T)
        shrunk, ratios = shrink_block_eigenvalues(S, len(X))
        assert ratios[0] == 1.0
        assert (np.linalg.eigvalsh(shrunk).max()
                == pytest.approx(np.linalg.eigvalsh(S).max(), rel=1e-12))

    def test_shrunk_eigenvalues_are_positive_and_the_block_stays_psd(self):
        X, _ = _spiked_panel(seed=3)
        shrunk, ratios = shrink_block_eigenvalues(np.cov(X.T), len(X))
        assert np.all(ratios > 0)
        assert np.allclose(shrunk, shrunk.T)
        assert np.linalg.eigvalsh(shrunk).min() > 0

    def test_raises_the_small_eigenvalues_and_trims_the_large_ones(self):
        """The *shape* of the correction, which is the reason for using it."""
        X, _ = _spiked_panel(seed=5)
        _, ratios = shrink_block_eigenvalues(np.cov(X.T), len(X))
        bulk = ratios[1:]                       # descending, lam_1 excluded
        assert bulk[0] < 1.0 < bulk[-1]

    def test_closer_to_the_truth_than_the_sample_eigenvalues(self):
        """On a known spectrum, in log ratio, over several draws.

        The target for direction j is what that *sample* direction carries
        under the population covariance, ``v_j' Sigma v_j`` — not the j-th
        population eigenvalue, which is a different direction.
        """
        for seed in range(6):
            X, population = _spiked_panel(seed=seed)
            S = np.cov(X.T)
            lam, V = np.linalg.eigh(S)
            truth = (V ** 2 * population[:, None]).sum(axis=0)
            shrunk = nonlinear_eigenvalue_shrinkage(lam[:-1], len(X) - 1)
            sample_error = np.abs(np.log(lam[:-1] / truth[:-1])).mean()
            shrunk_error = np.abs(np.log(shrunk / truth[:-1])).mean()
            assert shrunk_error < sample_error, seed

    def test_scale_equivariant(self):
        lam = np.sort(np.abs(np.random.RandomState(7).gamma(2.0, 1.0, 17)))
        base = nonlinear_eigenvalue_shrinkage(lam, 103)
        for c in (1e-6, 1e6):
            assert np.allclose(nonlinear_eigenvalue_shrinkage(lam * c, 103) / c,
                               base, rtol=1e-9)

    def test_too_small_a_block_is_left_alone(self):
        S = np.array([[2.0, 0.5], [0.5, 1.0]])
        shrunk, ratios = shrink_block_eigenvalues(S, 104)
        assert np.array_equal(shrunk, S) and np.array_equal(ratios, [1.0, 1.0])

    def test_none_is_bit_identical(self, data):
        """The default option leaves F exactly what it was, bit for bit."""
        tw, td, date = _window(data)

        def F_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        assert np.array_equal(F_for(), F_for(eig_shrink="none"))

    def test_shrinks_inside_full_blocks_only(self, data):
        """Same placement as Ledoit-Wolf: the ETF block moves, nothing else."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(eig_shrink):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", eig_shrink=eig_shrink)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        plain, shrunk = F_for("none"), F_for("nonlinear")
        assert not np.allclose(plain[:n_etf, :n_etf], shrunk[:n_etf, :n_etf])
        assert np.allclose(plain[n_etf:, n_etf:], shrunk[n_etf:, n_etf:])
        assert np.all(shrunk[:n_etf, n_etf:] == 0)

    def test_mutually_exclusive_with_ledoit_wolf(self):
        with pytest.raises(ValueError, match="two different"):
            build_factor_cov("sample", _plain_fc(
                method="sample", ledoit_wolf=True, eig_shrink="nonlinear"))

    def test_unknown_method_is_refused(self):
        with pytest.raises(ValueError, match="eig_shrink"):
            build_factor_cov("sample", _plain_fc(method="sample",
                                                     eig_shrink="linear_bulk"))

    def test_meta_reports_the_ratios(self, data):
        """The ``eig_*`` keys reach ``CovEstimate.meta``, and only when asked."""
        tw, td, date = _window(data)

        def meta_for(eig_shrink):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", eig_shrink=eig_shrink)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).meta

        assert not [k for k in meta_for("none") if k.startswith("eig_")]
        meta = meta_for("nonlinear")
        n_etf = data["etf_weekly_ret"].shape[1]
        assert meta["eig_ratio_1"] == 1.0
        assert meta["eig_shrink_min_ratio"] <= 1.0 <= meta["eig_shrink_max_ratio"]
        assert f"eig_ratio_{n_etf}" in meta


class TestCorrelationShrinkage:
    """``factor_cov.corr_shrink``: weaker correlations, identical variances."""

    def test_off_is_bit_identical(self, data):
        tw, td, date = _window(data)

        def F_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        assert np.array_equal(F_for(), F_for(corr_shrink=0.0))

    def test_variances_are_untouched_and_off_diagonals_scale(self):
        """Every diagonal entry exactly as it was; every other one times 1 - delta."""
        S = np.cov(np.random.RandomState(3).randn(200, 6).T)
        for delta in (0.15, 0.25, 0.9):
            shrunk = shrink_block_correlations(S, delta)
            assert np.allclose(np.diag(shrunk), np.diag(S))
            off = ~np.eye(6, dtype=bool)
            assert np.allclose(shrunk[off], (1 - delta) * S[off])
            assert np.linalg.eigvalsh(shrunk).min() > 0

    def test_matches_the_correlation_form_it_is_documented_as(self):
        """``diag(sd)[(1-d) R + d I]diag(sd)`` — the identity the docstring claims."""
        S = np.cov(np.random.RandomState(11).randn(200, 5).T)
        sd = np.sqrt(np.diag(S))
        R = S / np.outer(sd, sd)
        delta = 0.25
        blended = (1 - delta) * R + delta * np.eye(5)
        assert np.allclose(shrink_block_correlations(S, delta),
                           np.outer(sd, sd) * blended)

    def test_one_leaves_a_diagonal_block(self, data):
        """``corr_shrink: 1.0`` empties the full block's off-diagonals only."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(corr_shrink):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", corr_shrink=corr_shrink)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        plain, shrunk = F_for(0.0), F_for(1.0)
        etf = shrunk[:n_etf, :n_etf]
        assert np.allclose(etf, np.diag(np.diag(etf)))
        assert np.allclose(np.diag(shrunk), np.diag(plain))
        # The diagonal-only block and the structural zeros are untouched.
        assert np.allclose(plain[n_etf:, n_etf:], shrunk[n_etf:, n_etf:])
        assert np.all(shrunk[:n_etf, n_etf:] == 0)

    def test_shrinks_inside_full_blocks_only(self, data):
        """Same placement as the two eigenvalue shrinkages."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(corr_shrink):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", corr_shrink=corr_shrink)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        plain, shrunk = F_for(0.0), F_for(0.3)
        assert not np.allclose(plain[:n_etf, :n_etf], shrunk[:n_etf, :n_etf])
        assert np.allclose(plain[n_etf:, n_etf:], shrunk[n_etf:, n_etf:])

    def test_composes_with_eigenvalue_shrinkage(self, data):
        """Both on is both applied — eigenvalues first, then correlations."""
        tw, td, date = _window(data)

        def F_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        n_etf = data["etf_weekly_ret"].shape[1]
        eig = F_for(eig_shrink="nonlinear")[:n_etf, :n_etf]
        both = F_for(eig_shrink="nonlinear", corr_shrink=0.25)[:n_etf, :n_etf]
        assert np.allclose(both, shrink_block_correlations(eig, 0.25))

    def test_mutually_exclusive_with_ledoit_wolf(self):
        with pytest.raises(ValueError, match="corr_shrink"):
            build_factor_cov("sample", _plain_fc(
                method="sample", ledoit_wolf=True, corr_shrink=0.25))

    @pytest.mark.parametrize("delta", [-0.1, 1.5])
    def test_out_of_range_is_refused(self, delta):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            build_factor_cov("sample", _plain_fc(method="sample",
                                                     corr_shrink=delta))

    def test_reaches_the_ewma_base_of_the_vix_estimator(self):
        """``half_life`` builds F elsewhere; the shrinkage still has to apply.

        The EWMA base is assembled by ``_ewma_base`` rather than block by
        block, so the shrinkage is applied to its full blocks afterwards —
        this is the test that it is applied at all, which it was not for the
        two eigenvalue shrinkages before 2026-09-20.
        """
        fit = TestVixScaledFactorCov._fit(blocks=[(slice(0, 2), False),
                                                  (slice(2, 3), True)])
        index = TestVixScaledFactorCov._daily_index(fit)
        values = np.linspace(30.0, 12.0, len(index))

        def F_for(**kw):
            est = build_factor_cov("vix", _plain_fc(method="vix", half_life=26, **kw))
            est.prepare({"macro": pd.DataFrame({"vix": values}, index=index)})
            return est.estimate(fit, index[-1])

        plain, shrunk = F_for(), F_for(corr_shrink=0.25)
        assert np.array_equal(plain, F_for(corr_shrink=0.0))
        assert np.allclose(np.diag(shrunk), np.diag(plain))
        assert np.allclose(shrunk[0, 1], 0.75 * plain[0, 1])
        assert np.allclose(plain[2:, 2:], shrunk[2:, 2:])

    def test_ledoit_wolf_and_half_life_are_refused_rather_than_ignored(self):
        """LW has no exponentially weighted form, so the pair is an error."""
        fit = TestVixScaledFactorCov._fit()
        index = TestVixScaledFactorCov._daily_index(fit)
        est = build_factor_cov("vix", _plain_fc(
            method="vix", half_life=26, ledoit_wolf=True))
        est.prepare({"macro": pd.DataFrame(
            {"vix": np.linspace(12.0, 30.0, len(index))}, index=index)})
        with pytest.raises(ValueError, match="half_life"):
            est.estimate(fit, index[-1])

    def test_meta_records_delta_only_when_it_is_on(self, data):
        tw, td, date = _window(data)

        def meta_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).meta

        assert "corr_shrink" not in meta_for()
        assert meta_for(corr_shrink=0.25)["corr_shrink"] == 0.25


def _near_arbitrage_panel(rho_true=0.6, K=18, T=104, seed=1377):
    """A panel whose first two factors are correlated 0.6 and *sample* 0.79.

    The near-arbitrage direction ``(e_0 - e_1) / sqrt 2`` then carries
    ``1 - 0.6 = 0.40`` of correlation variance in truth and ``1 - 0.79 = 0.21``
    in the sample: a small eigenvalue of R that 104 weeks has pushed down, which
    is the error ``corr_eig_shrink`` exists to correct. The seed is the one that
    lands the sample correlation on 0.79 rather than anything about the draw.
    """
    R = np.eye(K)
    R[0, 1] = R[1, 0] = rho_true
    X = np.random.RandomState(seed).multivariate_normal(np.zeros(K), R, T)
    return X, R


class TestCorrelationEigenvalueShrinkage:
    """``factor_cov.corr_eig_shrink``: R's small eigenvalues, per direction.

    The instrument, off by default. ``corr_shrink`` raises every small
    eigenvalue of a full block's correlation matrix by one constant; this
    raises each by what the sample spectrum says it is depressed by.
    """

    def test_off_is_bit_identical(self, data):
        """The default option leaves F exactly what it was, bit for bit."""
        tw, td, date = _window(data)

        def F_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        assert np.array_equal(F_for(), F_for(corr_eig_shrink="none"))

    def test_result_is_still_a_correlation_matrix_with_the_same_variances(self):
        """Unit diagonal, PSD, and every variance exactly as it came in."""
        X, _ = _near_arbitrage_panel()
        S = np.cov(X.T)
        for exempt in (True, False):
            shrunk, _ = shrink_block_correlation_eigenvalues(
                S, len(X), exempt_leading=exempt)
            assert np.allclose(np.diag(shrunk), np.diag(S))
            R = correlation_from_cov(shrunk)
            assert np.allclose(np.diag(R), 1.0)
            assert np.linalg.eigvalsh(R).min() > 0
            assert np.allclose(shrunk, shrunk.T)

    def test_leading_eigenvalue_is_kept_when_asked(self):
        """``corr_eig_exempt_leading`` is exactly ratio 1 on direction 1."""
        X, _ = _near_arbitrage_panel()
        S = np.cov(X.T)
        _, exempt = shrink_block_correlation_eigenvalues(S, len(X))
        _, full = shrink_block_correlation_eigenvalues(S, len(X),
                                                       exempt_leading=False)
        assert exempt[0] == 1.0
        assert full[0] != 1.0
        # The bulk is shrunk either way, and in the same direction: the small
        # eigenvalues (last, the ratios being descending) are raised.
        assert exempt[-1] > 1.0 and full[-1] > 1.0

    def test_the_near_arbitrage_direction_moves_toward_the_truth(self):
        """Sample 0.21, truth 0.40 — the shrunk block has to sit between them.

        The direction is ``(e_0 - e_1) / sqrt 2``, the combination that would
        cancel if the two factors moved together: exactly the shape of the
        market-versus-tilt hedge a minimum-variance book holds.
        """
        X, R_true = _near_arbitrage_panel()
        S = np.cov(X.T)
        shrunk, _ = shrink_block_correlation_eigenvalues(S, len(X))
        v = np.zeros(len(R_true))
        v[0], v[1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        sample = float(v @ correlation_from_cov(S) @ v)
        after = float(v @ correlation_from_cov(shrunk) @ v)
        truth = float(v @ R_true @ v)
        assert sample < after < truth
        assert abs(after - truth) < abs(sample - truth)

    def test_too_small_a_block_is_left_alone(self):
        S = np.array([[2.0, 0.5], [0.5, 1.0]])
        shrunk, ratios = shrink_block_correlation_eigenvalues(S, 104)
        assert np.array_equal(shrunk, S) and np.array_equal(ratios, [1.0, 1.0])

    def test_a_dead_column_passes_through(self):
        """A factor with no history in the window has no correlation to shrink."""
        X, _ = _near_arbitrage_panel()
        S = np.cov(X.T)
        S[3, :] = S[:, 3] = 0.0
        shrunk, ratios = shrink_block_correlation_eigenvalues(S, len(X))
        assert np.array_equal(shrunk, S) and np.all(ratios == 1.0)

    def test_shrinks_inside_full_blocks_only(self, data):
        """Same placement as the other three: the ETF block moves, nothing else."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(corr_eig_shrink):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample",
                                     corr_eig_shrink=corr_eig_shrink)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        plain, shrunk = F_for("none"), F_for("nonlinear")
        assert not np.allclose(plain[:n_etf, :n_etf], shrunk[:n_etf, :n_etf])
        assert np.allclose(np.diag(plain), np.diag(shrunk))
        assert np.allclose(plain[n_etf:, n_etf:], shrunk[n_etf:, n_etf:])
        assert np.all(shrunk[:n_etf, n_etf:] == 0)

    def test_composes_in_the_documented_order(self, data):
        """Covariance eigenvalues, then R's, then the constant delta."""
        tw, td, date = _window(data)
        n_etf = data["etf_weekly_ret"].shape[1]

        def F_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).F

        T = len(_window(data)[0])
        eig = F_for(eig_shrink="nonlinear")[:n_etf, :n_etf]
        both = F_for(eig_shrink="nonlinear",
                     corr_eig_shrink="nonlinear")[:n_etf, :n_etf]
        assert np.allclose(both, shrink_block_correlation_eigenvalues(eig, T)[0])
        all_three = F_for(eig_shrink="nonlinear", corr_eig_shrink="nonlinear",
                          corr_shrink=0.15)[:n_etf, :n_etf]
        assert np.allclose(all_three, shrink_block_correlations(both, 0.15))

    def test_mutually_exclusive_with_ledoit_wolf(self):
        with pytest.raises(ValueError, match="corr_eig_shrink"):
            build_factor_cov("sample", _plain_fc(
                method="sample", ledoit_wolf=True, corr_eig_shrink="nonlinear"))

    def test_unknown_method_is_refused(self):
        with pytest.raises(ValueError, match="corr_eig_shrink"):
            build_factor_cov("sample", _plain_fc(method="sample",
                                                 corr_eig_shrink="linear"))

    def test_reaches_the_ewma_base_of_the_vix_estimator(self):
        """``half_life`` builds F elsewhere; the shrinkage still has to apply."""
        fit = TestVixScaledFactorCov._fit(blocks=[(slice(0, 3), False),
                                                  (slice(3, 4), True)])
        index = TestVixScaledFactorCov._daily_index(fit)
        values = np.linspace(30.0, 12.0, len(index))

        def F_for(**kw):
            est = build_factor_cov("vix", _plain_fc(method="vix", half_life=26, **kw))
            est.prepare({"macro": pd.DataFrame({"vix": values}, index=index)})
            return est.estimate(fit, index[-1])

        plain, shrunk = F_for(), F_for(corr_eig_shrink="nonlinear")
        assert np.array_equal(plain, F_for(corr_eig_shrink="none"))
        assert np.allclose(np.diag(shrunk), np.diag(plain))
        assert not np.allclose(shrunk[:3, :3], plain[:3, :3])
        assert np.allclose(plain[3:, 3:], shrunk[3:, 3:])

    def test_meta_reports_the_ratios(self, data):
        """``corr_eig_*`` reaches ``CovEstimate.meta``, and only when asked."""
        tw, td, date = _window(data)

        def meta_for(**factor_cov):
            est = build_covariance_estimator(_spec(
                "hybrid_fwl", factor_model=FactorModelSpec(n_factors=3),
                factor_cov=_plain_fc(method="sample", **factor_cov)))
            est.prepare_walk_forward(data)
            return est.fit_window(tw, td, date, 0).meta

        assert not [k for k in meta_for() if k.startswith("corr_eig_")]
        meta = meta_for(corr_eig_shrink="nonlinear")
        n_etf = data["etf_weekly_ret"].shape[1]
        assert meta["corr_eig_ratio_1"] == 1.0
        assert meta["corr_eig_min_ratio"] <= 1.0 <= meta["corr_eig_max_ratio"]
        assert f"corr_eig_ratio_{n_etf}" in meta
        # And the two eigenvalue reports coexist without displacing each other.
        both = meta_for(eig_shrink="nonlinear", corr_eig_shrink="nonlinear")
        assert both["eig_ratio_1"] == 1.0 and both["corr_eig_ratio_1"] == 1.0
        assert meta_for(corr_eig_shrink="nonlinear",
                        corr_eig_exempt_leading=False)["corr_eig_ratio_1"] != 1.0


class TestCalmSideExponent:
    """``factor_cov.gamma_calm``: a steeper VIX response below the calm knot."""

    HARD = 1e-7      # a width this small is the hard hinge, to numerical taste

    def test_unset_is_the_linear_response(self):
        """No calm exponent, no calm term — ``phi`` is exactly ``g x``."""
        x = np.linspace(-0.8, 0.8, 17)
        phi = vix_log_scale(x, 1.25, 1.25, np.log(1.4), 0.1, 1.25, 0.0, 0.1)
        assert np.allclose(phi, 1.25 * x, rtol=0, atol=0)

    def test_hard_hinge_keeps_the_body_and_steepens_the_calm_side(self):
        """knot_calm = 1 and width -> 0: ``x >= 0`` unchanged, ``x < 0`` steeper."""
        x = np.linspace(-0.8, 0.8, 17)
        phi = vix_log_scale(x, 1.25, 1.25, np.log(1.4), 0.1, 2.5, 0.0, self.HARD)
        above, below = x >= 0, x < 0
        assert np.allclose(phi[above], 1.25 * x[above], atol=1e-6)
        assert np.allclose(phi[below], 2.5 * x[below], atol=1e-6)
        # steeper below means a *smaller* multiplier there, never a larger one
        assert np.all(phi[below] < 1.25 * x[below] + 1e-12)

    def test_slope_stays_between_the_two_exponents(self):
        """Monotone in x, and never steeper than ``g_calm`` nor flatter than ``g``."""
        x = np.linspace(-1.2, 1.2, 601)
        phi = vix_log_scale(x, 1.25, 1.25, np.log(1.4), 0.1, 2.5, 0.0, 0.1)
        slope = np.diff(phi) / np.diff(x)
        assert np.all(slope > 0)
        assert slope.min() > 1.25 - 1e-6 and slope.max() < 2.5 + 1e-6

    def test_concave_on_the_calm_side(self):
        """The documented curvature: concave below the knot, linear above it."""
        x = np.linspace(-1.0, -0.05, 400)
        phi = calm_excess_log_scale(x, 1.25, 2.5, 0.0, 0.1) + 1.25 * x
        assert np.all(np.diff(phi, 2) < 1e-12)

    def test_composes_with_the_tail_without_moving_it(self):
        """Turning the calm side on leaves the calibrated tail where it was."""
        x = np.array([0.5, 0.8, 1.2])           # well above knot 1.4 -> x0 = 0.336
        tail_only = vix_log_scale(x, 1.25, 2.0, np.log(1.4), 0.1, 1.25, 0.0, 0.1)
        both = vix_log_scale(x, 1.25, 2.0, np.log(1.4), 0.1, 2.5, 0.0, 0.1)
        assert np.allclose(tail_only, both, atol=5e-3)
        assert np.all(both <= tail_only)

    def test_estimator_is_bit_identical_when_the_calm_side_is_unset(self):
        fit = TestVixScaledFactorCov._fit(blocks=[(slice(0, 2), False),
                                                  (slice(2, 3), True)])
        index = TestVixScaledFactorCov._daily_index(fit)
        values = np.linspace(12.0, 30.0, len(index))
        date = index[-1]

        def F_for(**kw):
            est = build_factor_cov("vix", _plain_fc(
                method="vix", gamma_named=1.25, gamma_pca=0.75, **kw))
            est.prepare({"macro": pd.DataFrame({"vix": values}, index=index)})
            return est.estimate(fit, date)

        assert np.array_equal(F_for(), F_for(gamma_calm=None))

    def test_estimator_lowers_a_calm_window_and_keeps_psd(self):
        """r < 1 with a steeper calm exponent gives a strictly smaller F."""
        fit = TestVixScaledFactorCov._fit(blocks=[(slice(0, 2), False),
                                                  (slice(2, 3), True)])
        index = TestVixScaledFactorCov._daily_index(fit)
        # A VIX that ends well below its own window median: r < 1.
        values = np.linspace(30.0, 12.0, len(index))
        date = index[-1]

        def build(**kw):
            est = build_factor_cov("vix", _plain_fc(
                method="vix", gamma_named=1.25, gamma_pca=0.75, **kw))
            est.prepare({"macro": pd.DataFrame({"vix": values}, index=index)})
            return est

        plain, calm = build(), build(gamma_calm_named=2.5, gamma_calm_pca=1.0)
        assert calm.ratio(fit, date) < 1.0
        F_plain, F_calm = plain.estimate(fit, date), calm.estimate(fit, date)
        assert np.all(np.diag(F_calm) < np.diag(F_plain))
        assert np.linalg.eigvalsh(F_calm).min() > 0
        # Correlations are preserved exactly, as with every other exponent.
        assert np.allclose(correlation_from_cov(F_calm[:2, :2]),
                           correlation_from_cov(F_plain[:2, :2]))

    def test_per_block_fallbacks(self):
        """``gamma_calm_*`` -> ``gamma_calm`` -> that block's own ``g_k``."""
        fit = TestVixScaledFactorCov._fit(blocks=[(slice(0, 2), False),
                                                  (slice(2, 3), True)])
        est = build_factor_cov("vix", _plain_fc(
            method="vix", gamma_named=1.25, gamma_pca=0.75, gamma_calm=2.0,
            gamma_calm_pca=0.9))
        assert np.allclose(est.calm_exponents(fit), [2.0, 2.0, 0.9])

        unset = build_factor_cov("vix", _plain_fc(
            method="vix", gamma_named=1.25, gamma_pca=0.75))
        assert np.array_equal(unset.calm_exponents(fit), unset.exponents(fit))

    @pytest.mark.parametrize("field", ["knot_calm", "width_calm"])
    def test_non_positive_knot_or_width_is_refused(self, field):
        with pytest.raises(ValueError, match=field):
            build_factor_cov("vix", _plain_fc(method="vix", **{field: 0.0}))

    def test_width_calm_defaults_to_width(self):
        est = build_factor_cov("vix", _plain_fc(method="vix", width=0.2))
        assert est.width_calm == 0.2
        assert build_factor_cov("vix", _plain_fc(
            method="vix", width=0.2, width_calm=0.05)).width_calm == 0.05



# ---------------------------------------------------------------------------
# (h2) The regime layer: state-conditional per-factor variances
# ---------------------------------------------------------------------------

class TestRegimeStateMachine:
    """``regime.hysteresis_states``: the dead band that stops the state flickering."""

    def test_plain_threshold_flickers_and_hysteresis_does_not(self):
        """A path that crosses 1.4 every other week: 0 hysteresis flips, 0.15 holds."""
        ratio = np.array([1.0, 1.45, 1.35, 1.45, 1.32, 1.50, 1.38, 1.44, 0.9])
        bare = hysteresis_states(ratio, threshold=1.4, hysteresis=0.0)
        held = hysteresis_states(ratio, threshold=1.4, hysteresis=0.15)

        # The bare threshold changes state at nearly every step ...
        assert int(np.abs(np.diff(bare.astype(int))).sum()) == 8
        # ... the dead band [1.25, 1.4] enters once and leaves once.
        assert int(np.abs(np.diff(held.astype(int))).sum()) == 2
        assert list(held) == [False] + [True] * 7 + [False]

    def test_entry_and_exit_levels(self):
        """Enter above the threshold, leave only below ``threshold - hysteresis``."""
        # 1.30 is inside the band: it neither enters from calm nor exits stress.
        assert not hysteresis_states(np.array([1.30]), 1.4, 0.15)[0]
        assert hysteresis_states(np.array([1.45, 1.30]), 1.4, 0.15)[1]
        assert not hysteresis_states(np.array([1.45, 1.20]), 1.4, 0.15)[1]

    def test_starts_calm(self):
        """An unresolved first week is not evidence of stress."""
        assert not hysteresis_states(np.array([1.39, 1.0]), 1.4, 0.15)[0]

    def test_zero_hysteresis_is_the_plain_threshold(self):
        """Which is what makes ``vix_soft`` converge on ``vix_state``."""
        ratio = np.linspace(0.5, 2.0, 41)
        assert np.array_equal(hysteresis_states(ratio, 1.4, 0.0), ratio > 1.4)


class TestStateVarianceRatios:
    """``regime.state_variance_ratios``: rho_k and its James-Stein shrinkage."""

    @staticmethod
    def _panel(n_calm, n_stress, true_rho, seed=3):
        """Weekly returns whose stress weeks are ``sqrt(rho_k)`` times as volatile."""
        rng = np.random.RandomState(seed)
        stress = np.array([False] * n_calm + [True] * n_stress)
        scale = np.where(stress[:, None], np.sqrt(np.asarray(true_rho)), 1.0)
        returns = rng.randn(len(stress), len(true_rho)) * scale
        return returns, np.ones_like(returns, dtype=bool), stress

    def test_recovers_a_common_ratio(self):
        returns, live, stress = self._panel(600, 600, [4.0] * 8)
        rho, info = state_variance_ratios(returns, live, stress)
        assert np.allclose(rho, 4.0, rtol=0.2)
        assert info["rho_pooled"] == pytest.approx(4.0, rel=0.15)

    def test_few_stress_weeks_pool_to_the_block(self):
        """One true dispersion, seen through 8 stress weeks and through 400.

        ``w = tau^2 / (tau^2 + sigma^2)`` and ``sigma^2 ~ 2 / n_s``, so the same
        modest spread is mostly noise at 8 stress weeks and mostly real at 400.
        Taken over seeds, because a single draw of ``S^2`` is itself noisy.
        """
        true_rho = [2.5, 1.5] * 4

        def weights(n_stress):
            return [state_variance_ratios(*self._panel(400, n_stress, true_rho, seed=s))
                    [1]["shrink_weight"] for s in range(12)]

        assert float(np.median(weights(8))) < 0.5
        assert float(np.median(weights(400))) > 0.8

    def test_dispersion_that_is_only_noise_is_pooled_outright(self):
        """No true spread at all: the observed one is the noise floor, w -> 0."""
        weights = [state_variance_ratios(*self._panel(400, 12, [3.0] * 12, seed=s))[1]
                   ["shrink_weight"] for s in range(8)]
        assert float(np.median(weights)) < 0.15

    def test_a_genuinely_different_column_survives_the_shrinkage(self):
        """Dispersion the noise cannot explain keeps a per-factor ratio."""
        true_rho = [8.0] + [1.5] * 7
        rho, info = state_variance_ratios(*self._panel(800, 800, true_rho, seed=5))
        assert info["shrink_weight"] > 0.5
        assert rho[0] > 2 * rho[1:].max()

    def test_columns_with_too_little_history_take_the_pooled_ratio(self):
        """A column live in only a handful of weeks has no ratio of its own."""
        returns, live, stress = self._panel(300, 300, [3.0] * 8, seed=2)
        live[:, 0] = False
        live[-4:, 0] = True                    # < MIN_STATE_WEEKS in either state
        rho, info = state_variance_ratios(returns, live, stress)
        assert info["n_estimable"] == 7
        assert rho[0] == pytest.approx(info["rho_pooled"])

    def test_no_stress_weeks_leaves_the_block_alone(self):
        returns, live, stress = self._panel(300, 0, [3.0] * 8)
        rho, info = state_variance_ratios(returns, live, stress)
        assert np.array_equal(rho, np.ones(8))
        assert info["shrink_weight"] == 0.0

    def test_the_ratio_is_floored_at_one(self):
        """Stress variance below calm is noise, and the floor says so."""
        returns, live, stress = self._panel(500, 500, [0.25] * 8)
        rho, _ = state_variance_ratios(returns, live, stress)
        assert np.all(rho >= RHO_FLOOR)


class TestNetOfExponent:
    """``regime.net_of_exponent``: rho_k measures what the exponent has not taken.

    The panel is the composition the estimator actually builds — one VIX
    response applied by the exponent and a second, state-conditional one the
    layer is there to find:

        f_tk = exp(phi_k(x_t) / 2) * s_t * z,    s_t = 1 (calm) or sqrt(rho) (stress)

    with ``phi`` the full three-slope curve (body 1.25, tail 2.0 above r = 1.4,
    calm 2.5 below r = 1). Netted, ``state_variance_ratios`` must see ``rho``
    alone; raw, it must see ``rho`` times what the exponent contributes between
    the two states, which is the double-count.
    """

    G, G_TAIL, G_CALM = 1.25, 2.0, 2.5
    X0, X0_CALM, WIDTH = float(np.log(1.4)), 0.0, 0.1
    RHO_TRUE = 3.0

    @classmethod
    def _phi(cls, ratio):
        return vix_log_scale(np.log(ratio), cls.G, cls.G_TAIL, cls.X0, cls.WIDTH,
                             cls.G_CALM, cls.X0_CALM, cls.WIDTH)

    @classmethod
    def _panel(cls, n=6000, k=6, seed=11):
        rng = np.random.RandomState(seed)
        ratio = np.exp(rng.randn(n) * 0.28)            # a VIX ratio around 1
        phi = cls._phi(ratio)
        stress = hysteresis_states(ratio, threshold=1.4, hysteresis=0.0)
        s = np.where(stress, np.sqrt(cls.RHO_TRUE), 1.0)
        f = np.exp(phi / 2.0)[:, None] * s[:, None] * rng.randn(n, k)
        return f, phi, stress, np.ones((n, k), dtype=bool)

    def test_netted_recovers_the_state_ratio_and_raw_recovers_the_product(self):
        f, phi, stress, live = self._panel()
        # What the exponent itself contributes between the two states: the
        # ratio of the mean multiplier it applies in stress to the calm one.
        exponent_share = (np.exp(phi[stress]).mean() / np.exp(phi[~stress]).mean())
        assert exponent_share > 2.0            # the double-count is large

        netted, _ = state_variance_ratios(net_of_exponent(f, phi), live, stress)
        raw, _ = state_variance_ratios(f, live, stress)

        assert np.allclose(netted, self.RHO_TRUE, rtol=0.1)
        assert np.allclose(raw, self.RHO_TRUE * exponent_share, rtol=0.1)
        # i.e. the raw ratio is the netted one times the exponent's own share.
        assert np.allclose(raw / netted, exponent_share, rtol=0.1)

    def test_a_zero_exponent_nets_nothing(self):
        """``replace_exponent`` zeroes phi on these blocks: raw is then right."""
        f, _, _, _ = self._panel(n=50, k=3)
        assert np.array_equal(net_of_exponent(f, np.zeros(len(f))), f)

    def test_a_per_column_curve_is_accepted(self):
        f, phi, _, _ = self._panel(n=50, k=3)
        per_column = np.repeat(phi[:, None], 3, axis=1)
        assert np.allclose(net_of_exponent(f, per_column), net_of_exponent(f, phi))


class TestStateMultipliers:
    """``regime.state_multipliers``: the c_k that preserves the window's variance."""

    def test_the_window_average_of_the_multiplier_is_one(self):
        """The layer redistributes variance between the states; it adds no level."""
        rho = np.array([5.0, 2.0, 1.0])
        weights = np.array([0.0] * 80 + [1.0] * 24)       # 24 of 104 weeks in stress
        live = np.ones((104, 3), dtype=bool)

        calm = state_multipliers(rho, weights, live, weight_now=0.0)
        stress = state_multipliers(rho, weights, live, weight_now=1.0)
        pi_s = weights.mean()
        assert np.allclose((1 - pi_s) * calm + pi_s * stress, 1.0)
        # and the two levels stand in exactly the ratio rho_k
        assert np.allclose(stress / calm, rho)

    def test_the_closed_form(self):
        rho = np.array([4.0])
        weights = np.array([0.0] * 78 + [1.0] * 26)
        live = np.ones((104, 1), dtype=bool)
        pi_s = 0.25
        assert state_multipliers(rho, weights, live, 0.0)[0] == pytest.approx(
            1.0 / ((1 - pi_s) + pi_s * 4.0))

    def test_rho_one_is_the_identity(self):
        rho = np.ones(4)
        weights = np.random.RandomState(0).rand(104)
        live = np.ones((104, 4), dtype=bool)
        assert np.allclose(state_multipliers(rho, weights, live, 0.7), 1.0)

    def test_normalization_uses_each_column_s_live_weeks(self):
        """A column that existed only in calm weeks is normalized on those."""
        rho = np.array([4.0, 4.0])
        weights = np.array([0.0] * 52 + [1.0] * 52)
        live = np.ones((104, 2), dtype=bool)
        live[52:, 1] = False                      # column 1 never saw a stress week
        m = state_multipliers(rho, weights, live, weight_now=0.0)
        assert m[0] == pytest.approx(1.0 / 2.5)   # pi_s = 0.5 for column 0
        assert m[1] == pytest.approx(1.0)         # pi_s = 0 for column 1


def _regime_vix(index, calm=14.0, stress=40.0, stress_slice=None):
    """A daily VIX that is flat and calm except over ``stress_slice``."""
    values = np.full(len(index), calm)
    if stress_slice is not None:
        values[stress_slice] = stress
    return values


class TestRegimeLayerInTheEstimator:
    """``factor_cov.regime_method`` end to end on ``vix``."""

    T = 300

    @staticmethod
    def _blocks():
        return [(slice(0, 4), False), (slice(4, 6), True)]

    @classmethod
    def _fits(cls, seed=0, stress_scale=1.0):
        """A walk-forward sequence of 104-week windows over one weekly panel.

        ``stress_scale`` makes the weeks ``_data``'s VIX episode covers
        genuinely more volatile, which is what gives the layer a real state
        response to measure; at 1.0 (the default) the panel is i.i.d. and every
        ``rho_k`` floors at 1.
        """
        rng = np.random.RandomState(seed)
        index = pd.date_range("2016-01-01", periods=cls.T, freq="W-FRI")
        names = ["market", "sec_a", "sec_b", "style", "pc1", "pc2"]
        panel = pd.DataFrame(rng.randn(cls.T, 6) * 0.01, index=index, columns=names)
        if stress_scale != 1.0:
            panel.iloc[150:201] *= stress_scale
        fits = []
        for end in range(103, cls.T, 2):
            window = panel.iloc[end - 103:end + 1]
            fits.append(FactorFit(
                factor_returns=window, loadings=np.eye(6),
                residuals=np.zeros((len(window), 6)), K_primary=6, names=names,
                blocks=cls._blocks(), block_labels=["named", "pca"]))
        return index, fits

    @classmethod
    def _data(cls, index):
        """Daily VIX spanning the panel, with one long stress episode in the middle."""
        daily = pd.date_range(index[0] - pd.Timedelta(weeks=110),
                              index[-1] + pd.Timedelta(days=3), freq="D")
        middle = (daily >= index[150]) & (daily <= index[200])
        return _vix_data(daily, _regime_vix(daily, stress_slice=middle))

    @staticmethod
    def _build(**kwargs):
        return build_factor_cov("vix", _plain_fc(
            method="vix", gamma_named=1.25, gamma_pca=0.75, **kwargs))

    def _walk(self, est, index, fits):
        """Run the estimator over every window; return the last F and meta."""
        for fit in fits:
            F = est.estimate(fit, fit.factor_returns.index[-1])
        return F, est.meta(fits[-1], fits[-1].factor_returns.index[-1])

    def test_none_is_the_vix_estimator_bit_for_bit(self):
        index, fits = self._fits()
        data = self._data(index)
        plain, off = self._build(), self._build(regime_method="none")
        plain.prepare(data)
        off.prepare(data)
        F_plain, meta_plain = self._walk(plain, index, fits)
        F_off, meta_off = self._walk(off, index, fits)
        assert np.array_equal(F_plain, F_off)
        assert meta_plain == meta_off
        assert not any(k.startswith("regime_") for k in meta_off)

    def test_state_layer_keeps_blocks_correlations_and_psd(self):
        index, fits = self._fits()
        est = self._build(regime_method="vix_state")
        est.prepare(self._data(index))
        plain = self._build()
        plain.prepare(self._data(index))

        F, meta = self._walk(est, index, fits)
        F_plain, _ = self._walk(plain, index, fits)

        assert np.all(F[:4, 4:] == 0) and np.all(F[4:, :4] == 0)
        assert np.allclose(F[4:, 4:], np.diag(np.diag(F[4:, 4:])))
        assert np.linalg.eigvalsh(F).min() > 0
        # The layer moves variances, never correlations, and never the PCA block.
        assert np.allclose(correlation_from_cov(F[:4, :4]),
                           correlation_from_cov(F_plain[:4, :4]))
        assert np.allclose(F[4:, 4:], F_plain[4:, 4:])

    def test_meta_reports_the_state_and_the_ratio(self):
        index, fits = self._fits()
        est = self._build(regime_method="vix_state")
        est.prepare(self._data(index))
        _, meta = self._walk(est, index, fits)
        for key in ("regime_ratio", "regime_state", "regime_stress_weight",
                    "regime_n_stress", "regime_shrink", "regime_rho_pooled",
                    "regime_rho_market", "regime_mult_market"):
            assert key in meta and np.isfinite(meta[key])
        assert meta["regime_state"] in (0.0, 1.0)
        # ``regime_ratio`` is the estimator's own r, not a second definition.
        assert meta["regime_ratio"] == pytest.approx(meta["vix_ratio"], rel=1e-9)
        assert meta["regime_n_stress"] > 0

    def test_soft_converges_on_the_state_as_the_width_vanishes(self):
        """``vix_soft`` at a vanishing width is ``vix_state`` at zero hysteresis."""
        index, fits = self._fits()
        data = self._data(index)
        hard = self._build(regime_method="vix_state", regime_hysteresis=0.0)
        soft = self._build(regime_method="vix_soft", regime_width=1e-6,
                           regime_hysteresis=0.0)
        hard.prepare(data)
        soft.prepare(data)
        F_hard, _ = self._walk(hard, index, fits)
        F_soft, _ = self._walk(soft, index, fits)
        assert np.allclose(F_hard, F_soft, rtol=1e-6)

    def test_replace_exponent_zeroes_the_named_blocks_only(self):
        index, fits = self._fits()
        est = self._build(regime_method="vix_state", regime_replace_exponent=True)
        est.prepare(self._data(index))
        fit = fits[-1]
        for exponents in (est.exponents(fit), est.tail_exponents(fit),
                          est.calm_exponents(fit)):
            assert np.array_equal(exponents[:4], np.zeros(4))
            assert np.array_equal(exponents[4:], np.full(2, 0.75))
        # ... and the flag does nothing at all with the layer off.
        off = self._build(regime_replace_exponent=True)
        off.prepare(self._data(index))
        assert np.array_equal(off.exponents(fit), self._build().exponents(fit))

    def _measured(self, est, fits):
        """``(raw, netted)`` first-block ratios, recomputed from the layer's own state."""
        layer, fit = est.regime, fits[-1]
        history = layer._history.returns.index
        ratio = vix_ratio_series(layer._vix, history, len(fit.factor_returns),
                                 layer._ratio_cache)
        stress = hysteresis_states(ratio, layer.threshold, layer.hysteresis)
        sl, names = layer.blocks(fit)[0]
        raw = state_variance_ratios(*layer._history.block(names), stress)[0]
        netted = state_variance_ratios(
            *layer.block_returns(fit, sl, names, ratio), stress)[0]
        return raw, netted, (fit, sl, ratio)

    def test_rho_is_measured_net_of_the_exponent(self):
        """The layer's ``rho_k`` is the response the exponent has NOT taken.

        The panel's stress weeks really are four times as volatile, and the
        exponent already supplies ``r ** 1.25`` of that at a stress ratio near
        2.9, so the netted ratio has to be well under the raw one — measuring
        the raw one is what made the composed forecast over-shoot.
        """
        index, fits = self._fits(stress_scale=4.0)
        est = self._build(regime_method="vix_state")
        est.prepare(self._data(index))
        _, meta = self._walk(est, index, fits)

        raw, netted, _ = self._measured(est, fits)
        assert meta["regime_rho_market"] == pytest.approx(netted[0])
        assert 1.0 < netted[0] < raw[0] / 2.0

    def test_replace_exponent_measures_the_raw_ratio(self):
        """With the exponent zeroed on these blocks there is nothing to net."""
        index, fits = self._fits(stress_scale=4.0)
        est = self._build(regime_method="vix_state", regime_replace_exponent=True)
        est.prepare(self._data(index))
        _, meta = self._walk(est, index, fits)

        raw, netted, (fit, sl, ratio) = self._measured(est, fits)
        assert np.array_equal(est.block_log_scale(fit, sl, np.log(ratio)),
                              np.zeros(len(ratio)))
        assert np.array_equal(raw, netted)
        assert meta["regime_rho_market"] == pytest.approx(raw[0])

    def test_a_fit_with_no_blocks_is_untouched(self):
        """Plain PCA has no named block, so there is nothing to condition."""
        index, fits = self._fits()
        flat = [FactorFit(factor_returns=f.factor_returns, loadings=f.loadings,
                          residuals=f.residuals, K_primary=6, names=f.names)
                for f in fits]
        data = self._data(index)
        est, plain = self._build(regime_method="vix_state"), self._build()
        est.prepare(data)
        plain.prepare(data)
        assert np.array_equal(self._walk(est, index, flat)[0],
                              self._walk(plain, index, flat)[0])

    @pytest.mark.parametrize("kwargs,match", [
        ({"regime_method": "markov"}, "regime_method"),
        ({"regime_method": "vix_state", "regime_threshold": 0.0}, "regime_threshold"),
        ({"regime_method": "vix_state", "regime_hysteresis": 2.0}, "regime_hysteresis"),
        ({"regime_method": "vix_soft", "regime_width": 0.0}, "regime_width"),
    ])
    def test_bad_settings_are_refused(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            self._build(**kwargs)

    def test_the_history_expands_past_one_window(self):
        """rho is estimated on every week seen, not on the current 104."""
        index, fits = self._fits()
        est = self._build(regime_method="vix_state")
        est.prepare(self._data(index))
        self._walk(est, index, fits)
        assert len(est.regime._history.returns) == self.T
        assert est.regime._history.returns.index[-1] == fits[-1].factor_returns.index[-1]


# ---------------------------------------------------------------------------
# (i) Calibration: volatility regime adjustment
# ---------------------------------------------------------------------------

VRA_PHI = 0.04      # true weekly factor volatility
VRA_PSI = 0.008     # true weekly idiosyncratic volatility


def _vra_panel(n_tickers=40, n_weeks=320, k=3, seed=13):
    """A weekly panel ``r = L f + e`` with orthonormal loadings and known variances.

    ``L`` orthonormal makes ``L' r`` the exact factor return plus a small
    idiosyncratic leak, so the model below is right about everything except the
    scale the test is checking.
    """
    rng = np.random.RandomState(seed)
    L = np.linalg.qr(rng.randn(n_tickers, k))[0]
    f = rng.randn(n_weeks, k) * VRA_PHI
    e = rng.randn(n_weeks, n_tickers) * VRA_PSI
    names = [f"VRA{i:03d}" for i in range(n_tickers)]
    weekly = pd.DataFrame(f @ L.T + e,
                          index=pd.date_range("2015-01-02", periods=n_weeks, freq="W-FRI"),
                          columns=names)
    return weekly, L, names


def _vra_estimate(L, names, f_scale=1.0, d_scale=1.0):
    """A ``CovEstimate`` for that panel whose variances are off by known factors."""
    k = L.shape[1]
    return CovEstimate(B=L, F=np.eye(k) * VRA_PHI ** 2 * f_scale,
                       D_diag=np.full(len(names), VRA_PSI ** 2 * d_scale),
                       loadings=L, universe=list(names), K_primary=k)


def _run_vra(vra, weekly, L, names, window_weeks=104, **scales):
    """Walk ``vra`` over the panel, one rebalance per week; return the estimates."""
    estimates = []
    for i in range(window_weeks - 1, len(weekly)):
        est = _vra_estimate(L, names, **scales)
        vra.apply(est, weekly.iloc[i - window_weeks + 1:i + 1], weekly.index[i])
        estimates.append(est)
    return estimates


class TestVolatilityRegimeAdjustment:
    def test_a_four_times_too_small_variance_gives_lambda_two(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", cap=3.0)
        estimates = _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=0.25)
        assert estimates[-1].meta["vra_lambda"] == pytest.approx(2.0, abs=0.3)

    def test_lambda_is_one_until_the_window_is_full(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", cap=3.0)
        estimates = _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=0.25)
        # A record is realised at the step after the one that made it, so the
        # step with index ``window`` is the first to see ``window`` ratios.
        assert [e.meta["vra_lambda"] for e in estimates[:104]] == [1.0] * 104
        assert estimates[104].meta["vra_lambda"] > 1.5

    def test_lambda_scales_F_and_D_by_its_square(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", cap=3.0)
        est = _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=0.25)[-1]
        lam = est.meta["vra_lambda"]
        raw = _vra_estimate(L, names, f_scale=0.25, d_scale=0.25)
        assert est.F == pytest.approx(raw.F * lam ** 2)
        assert est.D_diag == pytest.approx(raw.D_diag * lam ** 2)

    def test_the_cap_clips_lambda(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", cap=1.5)
        est = _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=0.25)[-1]
        assert est.meta["vra_lambda"] == 1.5

    def test_the_floor_clips_lambda(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", floor=0.6, cap=3.0)
        # Variances 16x too large would want lambda = 0.25.
        est = _run_vra(vra, weekly, L, names, f_scale=16.0, d_scale=16.0)[-1]
        assert est.meta["vra_lambda"] == 0.6

    def test_blocks_scales_the_two_blocks_separately(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="blocks", cap=3.0)
        est = _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=1.0)[-1]
        lambda_F = est.meta["vra_lambda_F"]
        lambda_D = est.meta["vra_lambda_D"]
        assert "vra_lambda" not in est.meta
        assert lambda_F == pytest.approx(2.0, abs=0.3)   # F is 4x too small
        # D is right; the residual bias is low by the projection's leverage,
        # sum_i |L_i|^2 / N = K / N = 3/40.
        assert lambda_D == pytest.approx(np.sqrt(1 - 3 / 40), abs=0.1)

        raw = _vra_estimate(L, names, f_scale=0.25, d_scale=1.0)
        assert est.F == pytest.approx(raw.F * lambda_F ** 2)
        assert est.D_diag == pytest.approx(raw.D_diag * lambda_D ** 2)

    def test_prepare_resets_the_history(self):
        weekly, L, names = _vra_panel()
        vra = VolatilityRegimeAdjustment(window=104, mode="total", cap=3.0)
        _run_vra(vra, weekly, L, names, f_scale=0.25, d_scale=0.25)
        vra.prepare({})
        est = _vra_estimate(L, names, f_scale=0.25, d_scale=0.25)
        vra.apply(est, weekly.iloc[:104], weekly.index[103])
        assert est.meta["vra_lambda"] == 1.0

    def test_an_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="total.*blocks"):
            VolatilityRegimeAdjustment(mode="sideways")

    def test_none_is_the_default_and_changes_nothing(self, data):
        train_weekly, train_daily, date = _window(data)
        plain = build_covariance_estimator(_spec("pca"))
        assert plain.calibration is None

        plain.prepare_walk_forward(data)
        est = plain.fit_window(train_weekly, train_daily, date, step=0)
        # Nothing the calibration would have written. (The default ``vix``
        # factor covariance writes its own ``vix_*`` keys either way.)
        assert not [key for key in est.meta if key.startswith("vra_")]

        # The same composition with an explicit "none" is the same object graph.
        explicit = build_covariance_estimator(
            _spec("pca", calibration=CalibrationSpec(method="none")))
        explicit.prepare_walk_forward(data)
        other = explicit.fit_window(train_weekly, train_daily, date, step=0)
        assert other.F == pytest.approx(est.F)
        assert other.D_diag == pytest.approx(est.D_diag)

    def test_the_spec_builds_the_estimator(self, data):
        spec = _spec("pca", calibration=CalibrationSpec(method="vra", window=4,
                                                        mode="blocks"))
        estimator = build_covariance_estimator(spec)
        assert isinstance(estimator.calibration, VolatilityRegimeAdjustment)
        assert (estimator.calibration.window, estimator.calibration.mode) == (4, "blocks")
        assert "calibration=VolatilityRegimeAdjustment" in estimator.describe()

    def test_it_runs_inside_the_composite_and_records_lambda(self, data):
        """Ten steps of the real composite: lambda is 1 while the window fills."""
        spec = _spec("pca", calibration=CalibrationSpec(method="vra", window=5))
        estimator = build_covariance_estimator(spec)
        estimator.prepare_walk_forward(data)
        weekly = data["weekly_ret"]
        lambdas = []
        for step in range(10):
            date = weekly.index[100 + step]
            est = estimator.fit_window(weekly.loc[:date],
                                       data["daily_ret"].loc[:date], date, step)
            lambdas.append(est.meta["vra_lambda"])
        assert lambdas[:5] == [1.0] * 5
        assert all(0.5 <= lam <= 2.0 for lam in lambdas)


# ---------------------------------------------------------------------------
# The k-frame presentation
# ---------------------------------------------------------------------------

class TestEigenFrame:
    """Sigma = Q Lambda Q' + D is the same matrix, written in its own directions."""

    @staticmethod
    def _fitted(data, method, **kw):
        """One window of a real composite, with the frame step off."""
        estimator = build_covariance_estimator(_spec(method, **kw))
        estimator.prepare_walk_forward(data)
        train_weekly, train_daily, date = _window(data)
        est = estimator.fit_window(train_weekly, train_daily, date, step=0)
        return est, train_weekly

    @pytest.mark.parametrize("method,kw", [
        ("pca", {"factor_model": FactorModelSpec(method="pca", n_factors=6)}),
        ("characteristic", {"factor_model": FactorModelSpec(method="characteristic",
                                                            n_factors=3)}),
    ])
    def test_the_rotation_reproduces_the_factor_block(self, data, method, kw):
        est, _ = self._fitted(data, method, **kw)
        Q, lam = eigenframe(est.B, est.F)
        assert Q.T @ Q == pytest.approx(np.eye(Q.shape[1]), abs=1e-10)
        assert Q @ np.diag(lam) @ Q.T == pytest.approx(est.B @ est.F @ est.B.T, abs=1e-10)
        assert np.all(np.diff(lam) <= 0)          # descending

    def test_the_whole_sigma_is_unchanged(self, data):
        """The frame step with ``rank: none`` rewrites Sigma without moving it."""
        est, train_weekly = self._fitted(
            data, "characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3))
        Sigma_named = est.B @ est.F @ est.B.T + np.diag(est.D_diag)

        EigenFrame().apply(est, train_weekly)
        Sigma_frame = est.B @ est.F @ est.B.T + np.diag(est.D_diag)
        assert Sigma_frame == pytest.approx(Sigma_named, abs=1e-10)
        assert est.F == pytest.approx(np.diag(np.diag(est.F)))     # diagonal
        assert est.meta["named"]["B"].shape == Sigma_named.shape[:1] + (est.meta["frame"]["frame_K_named"],)

    def test_frame_factor_returns_have_covariance_lambda(self, data):
        """In-window, cov(f_frame) is exactly Lambda when F is the sample covariance."""
        est, train_weekly = self._fitted(
            data, "pca",
            factor_model=FactorModelSpec(method="pca", n_factors=6),
            factor_cov=_plain_fc(method="sample"))
        EigenFrame().apply(est, train_weekly)
        cov = np.cov(est.factor_returns, rowvar=False, ddof=1)
        assert cov == pytest.approx(est.F, abs=1e-12)

    def test_the_frame_reproduces_the_systematic_return(self, data):
        """Q f_frame is the same systematic return as B f_named, week by week."""
        est, train_weekly = self._fitted(
            data, "pca", factor_model=FactorModelSpec(method="pca", n_factors=6))
        B_named, f_named = est.B.copy(), np.asarray(est.factor_returns).copy()
        EigenFrame().apply(est, train_weekly)
        assert est.factor_returns @ est.B.T == pytest.approx(f_named @ B_named.T, abs=1e-12)

    def test_mp_drops_the_noise_directions_and_keeps_the_trace(self):
        """Two strong factors and three at the noise level: MP keeps two."""
        rng = np.random.RandomState(11)
        N, T = 120, 104
        d = 4e-4                                  # specific variance level
        B = rng.randn(N, 5) / np.sqrt(N)
        # Two factors well above the MP edge, three well below it.
        edge = mp_noise_edge(d, N, T)
        lam_true = np.array([50.0, 20.0, 0.3, 0.2, 0.1]) * edge
        F = np.diag(lam_true)
        D = np.full(N, d)

        Q, lam = eigenframe(B, F)
        trace_before = float(np.sum(lam) + D.sum())
        Q_keep, lam_keep, D_new, info = mp_rank(Q, lam, D, T)

        assert Q_keep.shape[1] == 2
        assert len(info["dropped"]) == 3
        assert info["mp_edge"] == pytest.approx(edge)
        assert float(np.sum(lam_keep) + D_new.sum()) == pytest.approx(trace_before, rel=1e-12)
        assert np.all(D_new >= D)

    def test_rank_none_keeps_every_direction(self, data):
        est, train_weekly = self._fitted(
            data, "pca", factor_model=FactorModelSpec(method="pca", n_factors=6))
        K = est.F.shape[0]
        EigenFrame(rank="none").apply(est, train_weekly)
        assert est.meta["frame"]["n_active"] == K
        assert est.K_primary == K
        assert "mp_edge" not in est.meta["frame"]

    def test_jse_pc1_keeps_the_frame_orthonormal_and_the_trace(self):
        rng = np.random.RandomState(3)
        N, T = 80, 104
        Q, lam = eigenframe(rng.randn(N, 6), np.diag(np.linspace(1.0, 0.2, 6) * 1e-3))
        D = np.full(N, 1e-4)

        Q_shrunk, lam_shrunk, info = build_frame_shrinkage("jse_pc1")(Q, lam, T, N, D)
        assert Q_shrunk.T @ Q_shrunk == pytest.approx(np.eye(6), abs=1e-10)
        # Lambda is untouched, so the factor block's trace is too: the
        # correction is about the direction of the leading risk, not its size.
        assert lam_shrunk is lam
        assert np.trace(Q_shrunk @ np.diag(lam_shrunk) @ Q_shrunk.T) == pytest.approx(
            np.trace(Q @ np.diag(lam) @ Q.T), rel=1e-12)
        assert not np.allclose(Q_shrunk[:, 0], Q[:, 0])
        # Shrinkage pulls the leading vector toward the uniform direction.
        assert abs(Q_shrunk[:, 0].std()) < abs(Q[:, 0].std())
        # The other directions are Gram-Schmidted against the new leading one
        # and so move only by what orthogonality demands.
        assert np.abs(np.sum(Q_shrunk[:, 1:] * Q[:, 1:], axis=0)).min() > 0.99
        assert 0.0 < info["jse_c"] < 1.0

    def test_jse_pc1_finds_the_true_beta_better_than_the_sample_eigenvector(self):
        """A dispersed one-factor panel, T=104: the JSE direction is closer to beta.

        This is the Goldberg-Papanicolaou-Shkolnik setup — one spike on an
        isotropic bulk, N large against a fixed T — so the sample leading
        eigenvector carries the dispersion bias the correction is for.
        """
        rng = np.random.RandomState(0)
        N, T = 660, 104
        beta = 1.0 + 0.35 * rng.randn(N)                 # genuinely dispersed
        delta = 0.035 * np.exp(0.25 * rng.randn(N))      # specific vol
        f = 0.022 * rng.randn(T)
        X = np.outer(f, beta) + rng.randn(T, N) * delta

        values, vectors = np.linalg.eigh(X.T @ X / T)
        sample = vectors[:, -1] * np.sign(vectors[:, -1].mean())
        B = sample.reshape(N, 1) * np.sqrt(values[-1])
        Q, lam = eigenframe(B, np.eye(1))
        D = delta ** 2

        Q_shrunk, _, info = build_frame_shrinkage("jse_pc1")(Q, lam, T, N, D)

        def angle(u, v):
            return np.degrees(np.arccos(abs(np.clip(u @ v, -1.0, 1.0))))

        truth = beta / np.linalg.norm(beta)
        assert 0.0 < info["jse_c"] < 1.0
        assert angle(Q_shrunk[:, 0], truth) < angle(Q[:, 0], truth)
        # And the noise model is not only directionally right: the predicted
        # misalignment is the one the panel actually shows.
        assert info["jse_sin_sq"] == pytest.approx(
            1.0 - (Q[:, 0] @ truth) ** 2, rel=0.25)

    def test_jse_pc1_acts_when_the_uniform_direction_is_inside_the_frame(self):
        """The characteristic model's case — B has an all-ones market column.

        Then ``z = 1/sqrt(N)`` lies in the frame's span, and re-orthonormalising
        by projecting the shrunk vector off the *other* columns returns exactly
        ``q_1`` again: the correction is a no-op. Rebuilding the frame around
        the corrected direction instead is what makes it bite, and this is the
        regression test for it.
        """
        rng = np.random.RandomState(7)
        N, T, K = 300, 104, 8
        B = np.column_stack([np.ones(N), rng.randn(N, K - 1)])
        F = np.diag(np.linspace(5e-4, 5e-5, K))
        D = (0.035 * np.exp(0.25 * rng.randn(N))) ** 2
        Q, lam = eigenframe(B, F)
        z = np.ones(N) / np.sqrt(N)
        assert np.linalg.norm(z - Q @ (Q.T @ z)) < 1e-10      # z is in the span

        Q_shrunk, lam_shrunk, info = build_frame_shrinkage("jse_pc1")(Q, lam, T, N, D)
        stuck = build_frame_shrinkage("jse_pc1_frame_eigs")(
            Q, lam, T, N, D)[2]["jse_angle_moved"]
        assert info["jse_angle_moved"] > 0.1                  # degrees
        assert stuck == pytest.approx(0.0, abs=1e-6)
        # With z in the span the corrected frame spans the same subspace, so
        # trace(Sigma) is preserved twice over — by Lambda and by the span.
        assert Q_shrunk @ Q_shrunk.T == pytest.approx(Q @ Q.T, abs=1e-10)
        assert np.trace(Q_shrunk @ np.diag(lam_shrunk) @ Q_shrunk.T) == pytest.approx(
            np.trace(Q @ np.diag(lam) @ Q.T), rel=1e-12)

    def test_dispersion_noise_variance_is_the_two_formulas(self):
        """``nu^2 = sin^2(theta)/N`` and ``sin^2 = N l^2 / (T lam + N l^2)``."""
        nu_sq, sin_sq = dispersion_noise_variance(0.25, 1.2e-3, 660, 104)
        assert sin_sq == pytest.approx(660 * 1.2e-3 / (104 * 0.25 + 660 * 1.2e-3))
        assert nu_sq == pytest.approx(sin_sq / 660)
        # No bulk, no noise; a spike that vanishes into the bulk is all noise.
        assert dispersion_noise_variance(0.25, 0.0, 660, 104) == (0.0, 0.0)
        assert dispersion_noise_variance(1e-12, 1.2e-3, 660, 104)[1] == pytest.approx(1.0)

    def test_shrink_none_leaves_the_frame_exactly_as_the_rotation_built_it(self, data):
        """``shrink: none`` is bit-identical to the plain rotation, and to no frame."""
        est, train_weekly = self._fitted(
            data, "characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3))
        Sigma_named = est.B @ est.F @ est.B.T + np.diag(est.D_diag)
        Q_plain, lam_plain = eigenframe(est.B, est.F)

        EigenFrame(rank="none", shrink="none").apply(est, train_weekly)
        assert np.array_equal(est.B, Q_plain)
        assert np.array_equal(np.diag(est.F), lam_plain)
        assert est.B @ est.F @ est.B.T + np.diag(est.D_diag) == pytest.approx(
            Sigma_named, abs=1e-14)
        assert not any(k.startswith("jse_") for k in est.meta)

    def test_jse_pc1_records_what_it_did(self, data):
        """The ``jse_*`` keys reach ``est.meta``, which is what puts them in the row."""
        est, train_weekly = self._fitted(
            data, "characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3))
        EigenFrame(rank="none", shrink="jse_pc1").apply(est, train_weekly)
        expected = {"jse_c", "jse_hz", "jse_ell_sq", "jse_ell_sq_dir",
                    "jse_ell_sq_mean", "jse_lambda_1", "jse_nu_sq", "jse_sin_sq",
                    "jse_lambda1_noise", "jse_angle_moved"}
        assert expected <= set(est.meta)
        assert expected <= set(est.meta["frame"])
        assert all(isinstance(float(est.meta[k]), float) for k in expected)
        assert 0.0 <= est.meta["jse_c"] <= 1.0
        # The level used is the leading direction's own, not the flat mean.
        assert est.meta["jse_ell_sq"] == est.meta["jse_ell_sq_dir"]
        assert est.meta["jse_ell_sq_mean"] == pytest.approx(float(np.mean(est.D_diag)))

    def test_jse_pc1_uses_the_leading_directions_own_specific_level(self):
        """``ell^2 = q_1' D q_1``, which is ``mean(D)`` only when D is flat."""
        rng = np.random.RandomState(5)
        N, T, K = 200, 104, 5
        B = np.column_stack([1.0 + 0.5 * rng.randn(N), rng.randn(N, K - 1) * 0.3])
        F = np.diag(np.linspace(6e-4, 4e-5, K))
        Q, lam = eigenframe(B, F)
        jse = build_frame_shrinkage("jse_pc1")

        flat = np.full(N, 1.2e-3)
        info = jse(Q, lam, T, N, flat)[2]
        assert info["jse_ell_sq_dir"] == pytest.approx(info["jse_ell_sq_mean"])
        assert 0.0 < info["jse_c"] < 1.0

        # Load the volatile names exactly where the leading direction is
        # largest: the flat mean is unchanged, the direction's own level is not.
        heavy = np.full(N, 1.2e-3)
        loud = np.argsort(np.abs(Q[:, 0]))[-N // 4:]
        heavy[loud] *= 4.0
        heavy *= flat.sum() / heavy.sum()                 # same mean(D)
        info_h = jse(Q, lam, T, N, heavy)[2]
        assert info_h["jse_ell_sq_mean"] == pytest.approx(info["jse_ell_sq_mean"])
        assert info_h["jse_ell_sq_dir"] > info_h["jse_ell_sq_mean"]
        # More noise on the direction means more of its dispersion given up.
        assert info_h["jse_c"] < info["jse_c"]

    def test_a_custom_hook_registered_in_a_test_is_invoked(self, data):
        calls = []

        @register_frame_shrinkage("test_double_lambda")
        def _double(Q, lam, T, N, D):
            calls.append((Q.shape, len(lam), T, N, len(D)))
            return Q, lam * 2.0

        assert "test_double_lambda" in list_frame_shrinkages()
        est, train_weekly = self._fitted(
            data, "pca", factor_model=FactorModelSpec(method="pca", n_factors=4))
        plain = eigenframe(est.B, est.F)[1]
        EigenFrame(shrink="test_double_lambda").apply(est, train_weekly)

        assert len(calls) == 1
        assert calls[0][2:] == (len(train_weekly), N_TICKERS, N_TICKERS)
        assert np.diag(est.F) == pytest.approx(plain * 2.0)

    def test_the_spec_does_not_build_the_frame_by_default(self, data):
        """``FrameSpec()`` on a bare spec — no override — is off; enabling it gives mp/jse_pc1."""
        estimator = build_covariance_estimator(
            CovarianceSpec(method="pca", idiosyncratic=IdiosyncraticSpec(method="sample")))
        assert estimator.frame is None
        estimator = build_covariance_estimator(
            CovarianceSpec(method="pca", idiosyncratic=IdiosyncraticSpec(method="sample"),
                           frame=FrameSpec(enabled=True)))
        assert isinstance(estimator.frame, EigenFrame)
        assert (estimator.frame.rank, estimator.frame.shrink_name) == ("mp", "jse_pc1")

    def test_the_frame_can_be_turned_off_or_customised(self, data):
        # ``_spec`` pins frame off explicitly for the rest of this test module.
        assert build_covariance_estimator(_spec("pca")).frame is None

        estimator = build_covariance_estimator(_spec(
            "pca", frame=FrameSpec(enabled=True, rank="mp", shrink="jse_pc1",
                                   mp_scale=2.0)))
        assert isinstance(estimator.frame, EigenFrame)
        assert (estimator.frame.rank, estimator.frame.mp_scale) == ("mp", 2.0)
        assert "frame=rank:mp/shrink:jse_pc1" in estimator.describe()

    def test_an_unknown_rank_rule_raises(self):
        with pytest.raises(ValueError, match="none.*mp"):
            EigenFrame(rank="tracy_widom")

    def test_an_unknown_shrinkage_raises(self):
        with pytest.raises(ValueError, match="Unknown frame shrinkage"):
            EigenFrame(shrink="nope")

    def test_it_runs_inside_the_composite(self, data):
        """The whole composite with the frame on still produces a valid estimate."""
        estimator = build_covariance_estimator(_spec(
            "characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            frame=FrameSpec(enabled=True, rank="mp")))
        estimator.prepare_walk_forward(data)
        train_weekly, train_daily, date = _window(data)
        est = estimator.fit_window(train_weekly, train_daily, date, step=0)

        k = est.meta["frame"]["n_active"]
        assert 1 <= k <= est.meta["frame"]["frame_K_named"]
        _assert_valid(est, N_TICKERS, k, k, T_WEEKLY)
        assert est.B.T @ est.B == pytest.approx(np.eye(k), abs=1e-10)
        # The daily projection follows the rotation, so it is k-wide too.
        assert est.get_daily_factor_returns(train_daily).shape[1] == k

    def test_a_realized_week_is_projected_through_the_frame(self, data):
        """Not the named model's factor returns: those are in other coordinates.

        The characteristic model has its own answer for a week's factor returns
        (17 named columns), which says nothing about ``diag(lambda)``. Under the
        frame the realized return of direction j is the direction's own,
        ``q_j' r`` — Q being orthonormal, which was the whole point of it.
        """
        estimator = build_covariance_estimator(_spec(
            "characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            frame=FrameSpec(enabled=True, rank="mp")))
        estimator.prepare_walk_forward(data)
        train_weekly, train_daily, date = _window(data)
        est = estimator.fit_window(train_weekly, train_daily, date, step=0)

        r_next = data["weekly_ret"].iloc[-1][est.universe].values
        realized = est.realize_factor_returns(r_next)
        assert realized.shape == (est.K_primary,)
        assert realized == pytest.approx(np.asarray(est.loadings).T @ r_next)
