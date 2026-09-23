"""Tests for the returns module: registry, estimator construction, and estimation."""
import numpy as np
import pandas as pd
import pytest

from pipeline.backtest import apply_cov_corrections
from pipeline.estimation import CovEstimate
from pipeline.portfolio import factor_model_cov
from pipeline.returns import (
    AlphaBasis,
    ReturnEstimate,
    ReturnEstimator,
    build_return_estimator,
    list_return_estimators,
)


# ---------------------------------------------------------------------------
# A real CovEstimate over synthetic data
# ---------------------------------------------------------------------------

def _make_cov_estimate(N=50, K=5, T_w=100, K_primary=None) -> CovEstimate:
    """Build a CovEstimate with the fields the return estimators read."""
    rng = np.random.RandomState(42)
    return CovEstimate(
        B=rng.randn(N, K) * 0.1,
        F=np.eye(K) * 0.01,
        D_diag=np.abs(rng.randn(N)) * 0.001,
        factor_returns=rng.randn(T_w, K) * 0.02,
        loadings=rng.randn(N, K) * 0.1,
        exposures=rng.randn(T_w, N, K) * 0.1,
        universe=[f"TICK{i}" for i in range(N)],
        K_primary=K_primary,
    )


def _make_train_data(N=50, T_w=100, T_d=500):
    """Create mock training DataFrames."""
    rng = np.random.RandomState(42)
    tickers = [f"TICK{i}" for i in range(N)]
    dates_w = pd.date_range("2020-01-01", periods=T_w, freq="W")
    dates_d = pd.date_range("2020-01-01", periods=T_d, freq="B")
    weekly = pd.DataFrame(rng.randn(T_w, N) * 0.02, index=dates_w, columns=tickers)
    daily = pd.DataFrame(rng.randn(T_d, N) * 0.01, index=dates_d, columns=tickers)
    return weekly, daily


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_registered(self):
        names = list_return_estimators()
        assert len(names) == 12
        expected = {"adaptive_filter", "bl", "conditional_premia", "dual_kalman",
                    "factor_kalman", "factor_premia", "l1_adaptive", "luenberger",
                    "macro_kalman", "risk_only", "robust_dual_kalman",
                    "robust_kalman"}
        assert set(names) == expected

    def test_build_with_params(self):
        est = build_return_estimator("robust_kalman", {"df": 5, "frequency": "daily"})
        assert est.df == 5
        assert est.frequency == "daily"

    def test_build_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown return estimator"):
            build_return_estimator("nonexistent")

    def test_requires_factors(self):
        for name in ["factor_kalman", "robust_kalman", "dual_kalman",
                      "robust_dual_kalman", "luenberger"]:
            est = build_return_estimator(name)
            assert est.requires_factors is True, f"{name} should require factors"

        for name in ["bl", "risk_only"]:
            est = build_return_estimator(name)
            assert est.requires_factors is False, f"{name} should not require factors"


# ---------------------------------------------------------------------------
# Estimation tests (shape + sanity)
# ---------------------------------------------------------------------------

class TestEstimation:
    @pytest.fixture
    def setup(self):
        N, K, T_w = 50, 5, 100
        cov_est = _make_cov_estimate(N, K, T_w)
        weekly, daily = _make_train_data(N, T_w)
        return cov_est, weekly, daily, N

    def test_risk_only(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("risk_only")
        result = est.estimate(cov_est, weekly)
        assert isinstance(result, ReturnEstimate)
        assert result.mu.shape == (N,)
        assert np.allclose(result.mu, 0.0)

    def test_bl(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("bl", {"lambda_ra": 3.0})
        result = est.estimate(cov_est, weekly)
        assert result.mu.shape == (N,)
        assert not np.allclose(result.mu, 0.0)

    def test_factor_kalman_weekly(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("factor_kalman", {"frequency": "weekly"})
        result = est.estimate(cov_est, weekly, daily)
        assert result.mu.shape == (N,)

    def test_factor_kalman_daily(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("factor_kalman", {"frequency": "daily"})
        result = est.estimate(cov_est, weekly, daily)
        assert result.mu.shape == (N,)

    def test_robust_kalman_weekly(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("robust_kalman")
        result = est.estimate(cov_est, weekly)
        assert result.mu.shape == (N,)

    def test_robust_kalman_daily(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("robust_kalman", {"frequency": "daily", "df": 3})
        result = est.estimate(cov_est, weekly, daily)
        assert result.mu.shape == (N,)

    def test_dual_kalman_weekly(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("dual_kalman")
        result = est.estimate(cov_est, weekly)
        assert result.mu.shape == (N,)

    def test_robust_dual_kalman_weekly(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("robust_dual_kalman")
        result = est.estimate(cov_est, weekly)
        assert result.mu.shape == (N,)

    def test_luenberger(self, setup):
        cov_est, weekly, daily, N = setup
        est = build_return_estimator("luenberger", {"observer_gain": 0.3})
        result = est.estimate(cov_est, weekly)
        assert result.mu.shape == (N,)


# ---------------------------------------------------------------------------
# Correction channels (named fields on ReturnEstimate)
# ---------------------------------------------------------------------------

class TestCorrectionChannels:
    """Estimators that steer F, D and RA report it through named fields."""

    @pytest.fixture
    def setup(self):
        N, K, T_w = 50, 5, 100
        return _make_cov_estimate(N, K, T_w), *_make_train_data(N, T_w), N, K

    def test_plain_estimator_emits_no_corrections(self, setup):
        cov_est, weekly, daily, N, K = setup
        result = build_return_estimator("risk_only").estimate(cov_est, weekly)
        assert result.F_correction is None
        assert result.D_correction is None
        assert result.ra_multiplier is None

    @pytest.mark.parametrize("inner", ["risk_only", "bl"])
    def test_adaptive_filter_populates_named_fields(self, setup, inner):
        cov_est, weekly, daily, N, K = setup
        est = build_return_estimator("adaptive_filter", {
            "inner_method": inner,
            "burn_in": 0,
            "cov_correction": True,
            "adaptive_ra": True,
        })

        # Step 0 has no previous prediction to compare against yet.
        first = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)
        assert first.ra_multiplier is None

        second = est.estimate(cov_est, weekly, daily, weekly.index[-1], 1)
        assert second.mu.shape == (N,)
        assert second.F_correction.shape == (K, K)
        assert second.D_correction.shape == (N,)
        assert np.any(second.F_correction != 0.0)
        assert isinstance(second.ra_multiplier, float)
        assert second.ra_multiplier >= 1.0  # ra_floor default
        # meta stays diagnostics-only
        assert "F_correction" not in second.meta
        assert "ra_multiplier" not in second.meta

    def test_corrections_off_leaves_fields_none(self, setup):
        cov_est, weekly, daily, N, K = setup
        est = build_return_estimator("adaptive_filter", {
            "inner_method": "risk_only",
            "burn_in": 0,
            "cov_correction": False,
            "adaptive_ra": False,
        })
        est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 1)
        assert result.F_correction is None
        assert result.D_correction is None
        assert result.ra_multiplier is None


# ---------------------------------------------------------------------------
# Carrying state across a changing cross-section
# ---------------------------------------------------------------------------

def _restrict(cov_est: CovEstimate, weekly, daily, tickers) -> tuple:
    """The same estimate and data seen on a sub-universe, in ``tickers`` order.

    What the backtest does every step: ``select_window`` re-picks the active
    names from point-in-time index membership and data coverage, and everything
    downstream — the covariance fit, the basis, mu — lives in that sub-universe.
    """
    rows = [cov_est.universe.index(t) for t in tickers]
    restricted = CovEstimate(
        B=cov_est.B[rows],
        F=cov_est.F,
        D_diag=cov_est.D_diag[rows],
        factor_returns=cov_est.factor_returns,
        loadings=cov_est.loadings[rows],
        exposures=cov_est.exposures[:, rows],
        universe=list(tickers),
        K_primary=cov_est.K_primary,
    )
    return restricted, weekly[list(tickers)], daily[list(tickers)]


class TestDynamicUniverse:
    """Per-asset state is keyed by ticker, so membership changes are survivable.

    The controller remembers last step's mu and scores this step's realized
    returns against it. The cross-section is not fixed, so that memory has to be
    aligned by name; held positionally it used to raise a broadcast error at the
    first S&P membership change.
    """

    @pytest.fixture
    def setup(self):
        N, K, T_w = 50, 5, 100
        return _make_cov_estimate(N, K, T_w), *_make_train_data(N, T_w), N, K

    def _controller(self):
        return build_return_estimator("adaptive_filter", {
            "inner_method": "robust_kalman", "burn_in": 0,
            "cov_correction": True, "adaptive_ra": True,
        })

    def test_a_name_added_and_a_name_dropped(self, setup):
        cov_est, weekly, daily, N, K = setup
        date = weekly.index[-1]
        all_names = list(cov_est.universe)
        # Step 0 holds TICK0 and not TICK49; step 1 the other way round. The
        # 48 names in between survive and must keep their state.
        first = all_names[:-1]
        second = all_names[1:]

        est = self._controller()
        for step, names in enumerate([first, second, second]):
            sub_est, sub_weekly, sub_daily = _restrict(cov_est, weekly, daily, names)
            result = est.estimate(sub_est, sub_weekly, sub_daily, date, step)
            assert result.mu.shape == (len(names),)
            assert np.isfinite(result.mu).all()

        # Dropped names are forgotten, added ones are carried from now on.
        assert list(est._prev_mu.index) == second
        # The membership change did not silence the controller: it still scored
        # the 48 survivors and the channels moved.
        assert result.meta["l1_prediction_error_norm"] > 0.0

    def test_state_follows_the_ticker_not_the_position(self, setup):
        """Permuting the cross-section permutes the answer and nothing else.

        The sharpest statement of the convention: two runs that share step 0 and
        differ at step 1 only in the *order* of the same names must give the
        same mu, in each run's own order. Positional state would score each name
        against a different name's forecast and give something else entirely.
        """
        cov_est, weekly, daily, N, K = setup
        date = weekly.index[-1]
        names = list(cov_est.universe)
        shuffled = list(np.random.RandomState(0).permutation(names))
        order = [names.index(t) for t in shuffled]
        shuffled_inputs = _restrict(cov_est, weekly, daily, shuffled)

        plain, reordered = self._controller(), self._controller()
        # Step 0 is identical for both: the natural order.
        plain.estimate(cov_est, weekly, daily, date, 0)
        reordered.estimate(cov_est, weekly, daily, date, 0)

        a = plain.estimate(cov_est, weekly, daily, date, 1)
        b = reordered.estimate(*shuffled_inputs, date, 1)
        np.testing.assert_allclose(a.mu[order], b.mu, rtol=1e-9, atol=1e-15)

    def test_constant_universe_is_the_positional_arithmetic(self, setup):
        """Aligning is a no-op when nothing moves — bit for bit, not nearly.

        On a fixed cross-section ``reindex`` returns the same values in the same
        order, so the prediction error must be exactly what the pre-fix bare
        ``(N,)`` arithmetic computed. Checked against that formula written out.
        """
        from pipeline.returns.adaptive_filter import _demean

        cov_est, weekly, daily, N, K = setup
        date = weekly.index[-1]
        L_primary = cov_est.B[:, :K]
        realized = weekly.iloc[-1:].mean().to_numpy()

        est = self._controller()
        prev_mu = None
        for step in range(4):
            expected = None
            if prev_mu is not None and step > 0:
                e_asset = _demean(prev_mu) - _demean(realized)
                expected = np.linalg.lstsq(L_primary, e_asset, rcond=None)[0]

            result = est.estimate(cov_est, weekly, daily, date, step)

            if expected is not None:
                assert (result.meta["l1_prediction_error_norm"]
                        == float(np.linalg.norm(expected)))
            prev_mu = result.meta["l1_base_mu"]

    def test_factor_state_follows_the_factor_name(self, setup):
        """The same convention one level down, for the per-factor state.

        The basis is refitted every window and a model whose columns depend on
        the cross-section can gain and lose factors. The channels' state is
        keyed on the factor names, so a surviving factor keeps its adaptation
        state when a neighbour disappears, and a new factor starts neutral.
        """
        from pipeline.returns.adaptive_channels import AdaptiveChannels

        channels = AdaptiveChannels(alpha=0.5, adaptation_gain=1.0, sigma_max=1.0,
                                    cov_error_alpha=0.5, cov_correction_scale=1.0,
                                    ra_sensitivity=0.5, ra_floor=1.0, ra_cap=3.0)
        channels.start(["mkt", "energy", "tech"])
        channels.update(np.array([0.1, 0.2, 0.3]))
        before = dict(zip(channels.factor_names, channels.sigma_hat))

        # "energy" empties out, "health" appears.
        channels.start(["mkt", "tech", "health"])
        assert channels.sigma_hat.shape == (3,)
        assert channels.error_cov.shape == (3, 3)
        after = dict(zip(channels.factor_names, channels.sigma_hat))
        assert after["mkt"] == before["mkt"]
        assert after["tech"] == before["tech"]
        assert after["health"] == 0.0
        # A new factor has no measured covariance with anything yet.
        assert np.all(channels.error_cov[2] == 0.0)
        assert np.all(channels.error_cov[:, 2] == 0.0)


# ---------------------------------------------------------------------------
# The alpha basis
# ---------------------------------------------------------------------------

# Every estimator that forecasts in factor space. bl and risk_only are absent
# on purpose: they work in asset space and take no basis.
FACTOR_BASIS_ESTIMATORS = [
    ("factor_kalman", {}),
    ("robust_kalman", {}),
    ("dual_kalman", {}),
    ("robust_dual_kalman", {}),
    ("luenberger", {}),
    ("macro_kalman", {"burn_in": 0}),
    ("adaptive_filter", {"inner_method": "robust_kalman", "burn_in": 0}),
    ("l1_adaptive", {"inner_method": "robust_kalman", "burn_in": 0}),
]


def _characteristic_cov_estimate(n_resid_pcs=3, n_tickers=36, t_window=60,
                                 frame=False):
    """A CovEstimate from the characteristic model — 1 + sectors + styles + k factors.

    The point of the fixture is that its factor space is nothing like a
    10-factor PCA: a different K, non-orthonormal loadings, a market column of
    ones, and its own daily projection.

    ``frame=True`` turns the eigenframe presentation on, which is the one way a
    composed estimate comes back *without* factor names.
    """
    from pipeline.estimation import build_covariance_estimator
    from pipeline.specs.schema import (
        CovarianceSpec, FactorCovSpec, FactorModelSpec, FrameSpec, IdiosyncraticSpec,
    )
    from tests.test_characteristics import _make_data

    data = _make_data(n_tickers=n_tickers)
    cov = build_covariance_estimator(CovarianceSpec(
        method="characteristic",
        factor_model=FactorModelSpec(method="characteristic", n_factors=n_resid_pcs),
        idiosyncratic=IdiosyncraticSpec(method="sample"),
        # Pinned off by default: the point of this fixture is the named
        # characteristic model's own (non-orthonormal) loadings, and
        # FrameSpec.enabled now defaults to true.
        frame=FrameSpec(enabled=frame),
        # _make_data carries no macro/vix data; pin explicitly since the
        # schema default (vix) requires it.
        factor_cov=FactorCovSpec(method="sample"),
    ))
    cov.prepare_walk_forward(data)
    weekly = data["weekly_ret"].iloc[-t_window:]
    daily = data["daily_ret"].loc[:weekly.index[-1]].iloc[-t_window * 5:]
    return cov.fit_window(weekly, daily, weekly.index[-1], 0), weekly, daily


class TestAlphaBasis:
    """The basis is a separate input, and the default one changes no number."""

    @pytest.fixture
    def setup(self):
        N, K, T_w = 50, 5, 100
        return _make_cov_estimate(N, K, T_w), *_make_train_data(N, T_w), N, K

    def test_default_basis_matches_the_cov_estimate(self, setup):
        cov_est, weekly, daily, N, K = setup
        basis = AlphaBasis.from_cov_estimate(cov_est)

        assert basis.is_risk_model
        assert basis.K_total == K
        assert basis.K_primary == K              # K_primary None -> K_total
        assert basis.N == N
        assert basis.loadings is cov_est.B       # mu = B @ mu_factor, as before
        assert np.array_equal(basis.factor_var, np.diag(cov_est.F))
        assert np.array_equal(basis.factor_returns, cov_est.factor_returns)
        assert np.array_equal(basis.daily_factor_returns(daily),
                              cov_est.get_daily_factor_returns(daily))

    def test_default_basis_carries_the_factor_models_names(self):
        """A composed estimate names its columns, and the basis reports them."""
        from pipeline.estimation.characteristics import SECTOR_COLUMNS, STYLE_ORDER

        cov_est, weekly, _ = _characteristic_cov_estimate(n_resid_pcs=3)
        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()

        assert names == list(cov_est.factor_names[:cov_est.K_primary])
        # The convention ``factor_premia`` reads: market, the twelve sector
        # dummies, the styles, the sub-industries, then the residual PCs — and
        # the residual block is *inside* K_primary, which is why it has to be
        # found by name rather than by position.
        assert names[0] == "market"
        assert names[1:1 + len(SECTOR_COLUMNS)] == [f"sector_{s}" for s in SECTOR_COLUMNS]
        assert set(STYLE_ORDER) & set(names)
        assert names[-3:] == ["ResidPC1", "ResidPC2", "ResidPC3"]

    def test_a_framed_estimate_has_no_names(self):
        """The eigenframe's directions are mixtures, so they fall back to f0.."""
        cov_est, _, _ = _characteristic_cov_estimate(frame=True)
        assert cov_est.factor_names is None
        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        assert names == [f"f{i}" for i in range(cov_est.K_primary)]
        # The named model itself is not lost, only its claim on these columns.
        assert cov_est.meta["named"]["names"][0] == "market"

    def test_a_nameless_estimate_falls_back_to_positions(self, setup):
        cov_est, weekly, daily, N, K = setup
        assert cov_est.factor_names is None
        assert (AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
                == [f"f{i}" for i in range(K)])

    @pytest.mark.parametrize("method,params", FACTOR_BASIS_ESTIMATORS)
    @pytest.mark.parametrize("frequency", ["weekly", "daily"])
    def test_explicit_default_basis_is_a_no_op(self, setup, method, params, frequency):
        """Passing the risk model's own basis is exactly passing none."""
        cov_est, weekly, daily, N, K = setup
        date = weekly.index[-1]

        without = build_return_estimator(method, {**params, "frequency": frequency})
        with_basis = build_return_estimator(method, {**params, "frequency": frequency})
        for step in range(3):
            a = without.estimate(cov_est, weekly, daily, date, step)
            b = with_basis.estimate(cov_est, weekly, daily, date, step,
                                    basis=AlphaBasis.from_cov_estimate(cov_est))
            assert a.mu.shape == (N,)
            assert np.any(a.mu != 0.0)      # not two zero vectors agreeing
            np.testing.assert_array_equal(a.mu, b.mu)

    def test_basis_from_a_pca_fit(self):
        """A basis built from a factor model's fit reports that model's space."""
        from pipeline.estimation.factor_models import PCAFactorModel

        weekly, _ = _make_train_data(N=40, T_w=120)
        fit = PCAFactorModel(n_factors=4).fit(weekly)
        basis = AlphaBasis.from_fit(fit, name="pca")

        assert not basis.is_risk_model
        assert basis.name == "pca"
        assert (basis.K_total, basis.K_primary, basis.N) == (4, 4, 40)
        # The observation noise is diag of what factor_cov: sample would build.
        np.testing.assert_allclose(basis.factor_var,
                                   np.diag(np.cov(fit.factor_returns.values.T)))

    def test_pca_basis_on_a_characteristic_risk_model(self):
        """The case the decoupling exists for: 10 PCA alpha factors, a char Sigma."""
        from pipeline.estimation.factor_models import PCAFactorModel

        cov_est, weekly, daily = _characteristic_cov_estimate()
        N = len(weekly.columns)
        assert cov_est.F.shape[0] > 10          # the char model's own K, not 10

        basis = AlphaBasis.from_fit(PCAFactorModel(n_factors=10).fit(weekly), name="pca")
        est = build_return_estimator("macro_kalman", {"burn_in": 0, "frequency": "weekly"})
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0, basis=basis)

        assert result.mu.shape == (N,)
        assert np.isfinite(result.mu).all()
        assert result.meta["mu_factor"].shape == (10,)

    @pytest.mark.parametrize("method", ["adaptive_filter", "l1_adaptive"])
    def test_controller_emits_F_correction_on_the_risk_basis(self, setup, method):
        cov_est, weekly, daily, N, K = setup
        est = build_return_estimator(method, {
            "inner_method": "risk_only", "burn_in": 1, "macro_cols": ["treasury_10y"]})
        macro = pd.DataFrame({"treasury_10y": np.linspace(1, 3, len(weekly))},
                             index=weekly.index)
        for step in range(4):
            result = est.estimate(cov_est, weekly, daily, weekly.index[-1], step,
                                  macro=macro)
        assert result.F_correction is not None
        assert result.F_correction.shape == (K, K)
        assert result.Sigma_correction is None

    @pytest.mark.parametrize("method", ["adaptive_filter", "l1_adaptive"])
    def test_controller_emits_Sigma_correction_on_a_different_basis(self, method):
        """A different alpha basis moves the covariance channel into asset space."""
        from pipeline.estimation.factor_models import PCAFactorModel

        cov_est, weekly, daily = _characteristic_cov_estimate()
        N, K_risk = len(weekly.columns), cov_est.F.shape[0]
        basis = AlphaBasis.from_fit(PCAFactorModel(n_factors=3).fit(weekly), name="pca")
        macro = pd.DataFrame({"treasury_10y": np.linspace(1, 3, len(weekly))},
                             index=weekly.index)

        est = build_return_estimator(method, {
            "inner_method": "risk_only", "burn_in": 1, "macro_cols": ["treasury_10y"]})
        for step in range(4):
            result = est.estimate(cov_est, weekly, daily, weekly.index[-1], step,
                                  macro=macro, basis=basis)

        assert result.F_correction is None          # would be the wrong space
        assert result.Sigma_correction is not None
        assert result.Sigma_correction.L.shape == (N, 3)
        assert result.Sigma_correction.C.shape == (3, 3)
        assert result.D_correction.shape == (N,)
        # PSD, and the dense form is the rank-3 term itself.
        assert np.linalg.eigvalsh(result.Sigma_correction.C).min() >= -1e-12
        dense = result.Sigma_correction.to_dense()
        assert dense.shape == (N, N)
        np.testing.assert_allclose(np.diag(dense), result.D_correction, rtol=1e-10)

        # The backtest's stacking reproduces Sigma + L C L' exactly.
        Sigma_before = factor_model_cov(cov_est.B, cov_est.F, cov_est.D_diag)
        Sigma_after = apply_cov_corrections(cov_est, result)
        assert cov_est.F.shape == (K_risk + 3, K_risk + 3)
        np.testing.assert_allclose(
            Sigma_after - np.diag(result.D_correction), Sigma_before + dense,
            atol=1e-10)


# ---------------------------------------------------------------------------
# DEFAULT_MACRO_COLS — the guard between the macro panel and the alpha model
# ---------------------------------------------------------------------------

class TestDefaultMacroCols:
    """New macro columns must never silently enter the alpha model.

    The panel is downloaded for two consumers: the risk side (per-factor VIX
    gammas, sector implied-vol regressors) and the alpha side. The alpha
    estimators used to take "every column except cpi", so a series added for
    the risk side widened Phi and moved every backtest. The default is now a
    pinned whitelist, and anything outside it is ignored.
    """

    # Risk-side only: the Cboe implied-vol block added in 2026-09. "evz" is
    # here although it is not downloaded (FRED discontinued EVZCLS): if it ever
    # comes back the whitelist must still keep it out of the alpha model.
    IMPLIED_VOL = ["vxn", "rvx", "vix3m", "gvz", "evz"]

    def test_thirty_columns(self):
        from pipeline.returns import DEFAULT_MACRO_COLS

        assert len(DEFAULT_MACRO_COLS) == 30
        assert len(set(DEFAULT_MACRO_COLS)) == 30

    def test_excludes_cpi_and_the_implied_vol_block(self):
        from pipeline.returns import DEFAULT_MACRO_COLS

        assert "cpi" not in DEFAULT_MACRO_COLS      # monthly
        for col in self.IMPLIED_VOL:
            assert col not in DEFAULT_MACRO_COLS

    def test_matches_the_config_minus_the_exclusions(self):
        """The whitelist is the panel's alpha half — no typos, no orphans."""
        from pipeline.data import DataConfig
        from pipeline.returns import DEFAULT_MACRO_COLS

        panel = list(DataConfig().fred_series.values())
        excluded = set(self.IMPLIED_VOL) | {"cpi"}
        assert DEFAULT_MACRO_COLS == [c for c in panel if c not in excluded]

    # Phi is fit on the W-FRI resampled macro state, so the return index has
    # to be W-FRI for the two to align at all; the default 0.01 Lasso zeroes
    # every coefficient on noise this small, so Phi is fit by OLS here.
    PARAMS = {"burn_in": 0, "frequency": "weekly", "refit_freq": 0, "lasso_alpha": 0.0}

    @staticmethod
    def _setup(N=50, K=5, T_w=100):
        rng = np.random.RandomState(42)
        tickers = [f"TICK{i}" for i in range(N)]
        dates_w = pd.date_range("2020-01-03", periods=T_w, freq="W-FRI")
        weekly = pd.DataFrame(rng.randn(T_w, N) * 0.02, index=dates_w, columns=tickers)
        daily = pd.DataFrame(
            rng.randn(500, N) * 0.01,
            index=pd.date_range("2020-01-01", periods=500, freq="B"), columns=tickers)
        return _make_cov_estimate(N, K, T_w), weekly, daily

    @classmethod
    def _macro_frame(cls, index, extra_cols=()):
        """A small daily macro frame over ``index``'s span."""
        rng = np.random.RandomState(7)
        dates = pd.date_range(index[0], index[-1], freq="B")
        n = len(dates)
        cols = {
            "treasury_10y": np.linspace(1.5, 3.5, n),
            "vix": 15.0 + rng.randn(n).cumsum() * 0.1,
            "wti_oil": 50.0 + rng.randn(n).cumsum() * 0.2,
        }
        for name in extra_cols:
            cols[name] = 20.0 + rng.randn(n).cumsum() * 0.3
        return pd.DataFrame(cols, index=dates)

    def _mu(self, cov_est, weekly, daily, macro, macro_cols=None):
        params = dict(self.PARAMS)
        if macro_cols is not None:
            params["macro_cols"] = macro_cols
        est = build_return_estimator("macro_kalman", params)
        for step in range(3):
            result = est.estimate(cov_est, weekly, daily, weekly.index[-1],
                                  step, macro=macro)
        return result.mu, est._macro_cols

    def test_extra_macro_columns_do_not_move_mu(self):
        """The acceptance test for the guard: same mu with the panel widened."""
        cov_est, weekly, daily = self._setup()
        extras = self.IMPLIED_VOL + ["cpi"]
        narrow = self._macro_frame(weekly.index)
        wide = self._macro_frame(weekly.index, extra_cols=extras)
        assert list(wide.columns)[-6:] == extras
        pd.testing.assert_frame_equal(wide[narrow.columns], narrow)

        mu_narrow, cols_narrow = self._mu(cov_est, weekly, daily, narrow)
        mu_wide, cols_wide = self._mu(cov_est, weekly, daily, wide)

        assert cols_narrow == cols_wide == list(narrow.columns)
        assert np.isfinite(mu_narrow).all()
        np.testing.assert_array_equal(mu_narrow, mu_wide)

        # And the test bites: the old "everything but cpi" default would have
        # fed those five columns to Phi and moved mu.
        mu_old, cols_old = self._mu(cov_est, weekly, daily, wide,
                                    macro_cols=[c for c in wide.columns if c != "cpi"])
        assert len(cols_old) == 8
        assert np.abs(mu_old - mu_narrow).max() > 1e-6

    def test_an_explicit_macro_cols_still_overrides(self):
        """A spec that names a risk-side column gets it — the guard is a default."""
        cov_est, weekly, daily = self._setup()
        macro = self._macro_frame(weekly.index, extra_cols=self.IMPLIED_VOL)
        _, cols = self._mu(cov_est, weekly, daily, macro,
                           macro_cols=["treasury_10y", "vxn"])
        assert cols == ["treasury_10y", "vxn"]


# ---------------------------------------------------------------------------
# factor_premia — the Stage A estimator and its expanding history store
# ---------------------------------------------------------------------------

class TestFactorReturnHistory:
    """The store keeps the union of every window's weeks, and checks the overlap."""

    @staticmethod
    def _block(start, periods, names, value=0.01):
        dates = pd.date_range(start, periods=periods, freq="W-FRI")
        values = np.full((periods, len(names)), value)
        return dates, values, list(names)

    def test_overlapping_windows_grow_by_the_new_weeks_only(self):
        from pipeline.returns.factor_history import FactorReturnHistory

        store = FactorReturnHistory()
        store.append(*self._block("2020-01-03", 10, ["momentum"]))
        assert store.n("momentum") == 10

        # The next window shares eight weeks and brings two new ones.
        dates, values, names = self._block("2020-01-17", 10, ["momentum"])
        store.append(dates, values, names)
        assert store.n("momentum") == 12
        assert store.last_date == dates[-1]
        assert store.frame.index.is_monotonic_increasing
        assert not store.frame.index.duplicated().any()

    def test_every_stored_date_is_inside_a_training_window(self):
        """Walk-forward cleanliness: nothing later than the window end enters."""
        from pipeline.returns.factor_history import FactorReturnHistory

        store = FactorReturnHistory()
        dates, values, names = self._block("2020-01-03", 10, ["momentum"])
        store.append(dates, values, names)
        assert (store.frame.index <= dates[-1]).all()

    def test_a_changed_overlap_raises(self):
        """A window-dependent basis is caught rather than silently averaged."""
        from pipeline.returns.factor_history import FactorReturnHistory

        store = FactorReturnHistory()
        store.append(*self._block("2020-01-03", 10, ["momentum"], value=0.01))
        with pytest.raises(ValueError, match="differ between windows"):
            store.append(*self._block("2020-01-17", 10, ["momentum"], value=-0.01))

    def test_dead_dummy_weeks_are_dropped_for_sectors_and_industries(self):
        """An exact 0.0 is the structural zero of a week the dummy had no members."""
        from pipeline.returns.factor_history import FactorReturnHistory

        names = ["sector_Energy", "ind_Banks", "momentum", "market"]
        dates = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
        values = np.full((6, 4), 0.01)
        values[:2, 0] = 0.0            # two dead weeks for the sector
        values[:3, 1] = 0.0            # three for the sub-industry
        values[0, 2] = 0.0             # a style: a real (if unlikely) zero

        store = FactorReturnHistory()
        store.append(dates, values, names)
        assert store.n("sector_Energy") == 4
        assert store.n("ind_Banks") == 3
        assert store.n("momentum") == 6      # kept — styles are always live
        assert store.n("market") == 6

    def test_residual_pcs_are_never_stored(self):
        from pipeline.returns.factor_history import FactorReturnHistory

        store = FactorReturnHistory()
        store.append(*self._block("2020-01-03", 6, ["momentum", "ResidPC1", "ResidPC2"]))
        assert store.names == ["momentum"]
        assert store.n("ResidPC1") == 0

    def test_a_new_name_widens_the_store(self):
        """A sub-industry that only later reaches its member threshold."""
        from pipeline.returns.factor_history import FactorReturnHistory

        store = FactorReturnHistory()
        store.append(*self._block("2020-01-03", 6, ["momentum"]))
        store.append(*self._block("2020-01-17", 6, ["momentum", "ind_Banks"]))
        assert set(store.names) == {"momentum", "ind_Banks"}
        assert store.n("momentum") == 8
        # Rows are the unit of appending, so the new column starts at the two
        # dates this window actually added; the four it shares with the store
        # are behind ``last_date`` and stay NaN for it.
        assert store.n("ind_Banks") == 2
        assert store.frame["ind_Banks"].isna().sum() == 6

    def test_an_unnamed_column_raises_with_the_fix(self):
        from pipeline.returns.factor_history import FactorReturnHistory, factor_group

        for name in ("PC1", "f0", "frame_1"):
            with pytest.raises(ValueError, match="returns.basis"):
                factor_group(name)
        with pytest.raises(ValueError, match="not a characteristic-model factor"):
            FactorReturnHistory().append(*self._block("2020-01-03", 4, ["f0"]))


class TestShrinkPremium:
    """The normal-normal posterior: the two corners and the worked example."""

    @staticmethod
    def _history(mean, sd, n, seed=0):
        rng = np.random.RandomState(seed)
        draw = rng.randn(n)
        return mean + sd * (draw - draw.mean()) / draw.std(ddof=1)

    def test_tau_zero_pins_the_factor_to_its_prior(self):
        from pipeline.returns.factor_premia import shrink_premium

        out = shrink_premium(self._history(0.01, 0.005, 200), prior_mean=0.002,
                             tau=0.0, min_history=10)
        assert out["w"] == 0.0
        assert out["pi"] == 0.002

    def test_a_huge_tau_recovers_the_sample_mean(self):
        from pipeline.returns.factor_premia import shrink_premium

        history = self._history(0.01, 0.005, 200)
        out = shrink_premium(history, prior_mean=0.002, tau=1e6, min_history=10)
        assert out["w"] == pytest.approx(1.0)
        assert out["pi"] == pytest.approx(np.mean(history))

    def test_too_little_history_gets_the_prior(self):
        from pipeline.returns.factor_premia import shrink_premium

        out = shrink_premium(self._history(0.01, 0.005, 50), prior_mean=0.002,
                             tau=0.01, min_history=104)
        assert out["n"] == 50
        assert out["w"] == 0.0
        assert out["pi"] == 0.002
        assert out["m"] == pytest.approx(0.01)      # measured, just not used

    def test_the_docstrings_worked_example(self):
        """Weekly SD 0.5%, tau 2%/yr: w = 0.38 at n = 104, 0.64 at n = 300."""
        from pipeline.returns.factor_premia import WEEKS_PER_YEAR, shrink_premium

        tau = 0.02 / WEEKS_PER_YEAR
        at_104 = shrink_premium(self._history(0.001, 0.005, 104), 0.0, tau, 104)
        at_300 = shrink_premium(self._history(0.001, 0.005, 300), 0.0, tau, 104)
        assert at_104["w"] == pytest.approx(0.38, abs=0.01)
        assert at_300["w"] == pytest.approx(0.64, abs=0.01)

    def test_no_history_is_the_prior(self):
        from pipeline.returns.factor_premia import shrink_premium

        out = shrink_premium([], prior_mean=0.003, tau=0.01, min_history=1)
        assert (out["n"], out["w"], out["pi"]) == (0, 0.0, 0.003)


class TestFactorPremia:
    """mu = horizon * X_T @ pi on the risk model's own named basis."""

    PARAMS = {"min_history_weeks": 10, "prior": "literature", "frequency": "weekly"}

    def test_mu_is_the_exposures_times_the_premia(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        est = build_return_estimator("factor_premia", self.PARAMS)
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)

        K_primary = cov_est.K_primary
        pi = result.factor_forecast
        assert pi.shape == (K_primary,)
        assert result.mu.shape == (len(weekly.columns),)
        assert np.isfinite(result.mu).all()
        assert np.any(result.mu != 0.0)

        # mu is exactly B[:, :K_primary] @ pi at horizon 1 — the whole point:
        # the forecast lives in the columns the risk model prices.
        np.testing.assert_allclose(result.mu, cov_est.B[:, :K_primary] @ pi,
                                   atol=1e-15)
        np.testing.assert_allclose(result.meta["mu_factor"][:K_primary], pi,
                                   atol=1e-15)

    def test_the_market_and_the_residual_block_are_exactly_zero(self):
        cov_est, weekly, daily = _characteristic_cov_estimate(n_resid_pcs=3)
        est = build_return_estimator("factor_premia", self.PARAMS)
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)

        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        pi = result.factor_forecast
        assert pi[names.index("market")] == 0.0          # sum(w) = 1 eats it
        for j, name in enumerate(names):
            if name.startswith("ResidPC"):
                assert pi[j] == 0.0                       # no premium on noise
        # ...but the market premium was still measured and reported.
        assert result.meta["premia"]["market"]["n"] == len(weekly)
        assert result.meta["premia"]["market"]["pi"] == 0.0
        assert "ResidPC1" not in result.meta["premia"]

    def test_include_market_puts_the_constant_back(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        est = build_return_estimator("factor_premia",
                                     {**self.PARAMS, "include_market": True})
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)
        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        assert result.factor_forecast[names.index("market")] != 0.0

    def test_horizon_scales_mu_but_not_the_factor_forecast(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        one = build_return_estimator("factor_premia", self.PARAMS).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0)
        thirteen = build_return_estimator(
            "factor_premia", {**self.PARAMS, "horizon_weeks": 13}).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0)

        np.testing.assert_allclose(thirteen.mu, 13 * one.mu, rtol=1e-12)
        np.testing.assert_allclose(thirteen.factor_forecast, one.factor_forecast)

    def test_tau_zero_on_a_group_excludes_it(self):
        """The 'styles only' variant, written as a parameter rather than a class."""
        cov_est, weekly, daily = _characteristic_cov_estimate()
        est = build_return_estimator("factor_premia", {
            **self.PARAMS, "prior": "zero", "tau": {"sector": 0, "industry": 0}})
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)

        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        pi = result.factor_forecast
        for j, name in enumerate(names):
            if name.startswith("sector_") or name.startswith("ind_"):
                assert pi[j] == 0.0
        assert np.any(pi != 0.0)      # the styles survive

    def test_a_tau_keyed_by_factor_name_beats_its_group(self):
        """``tau: {reversal: 0}`` pins one style without moving the block."""
        cov_est, weekly, daily = _characteristic_cov_estimate()
        est = build_return_estimator("factor_premia",
                                     {**self.PARAMS, "tau": {"reversal": 0}})
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)

        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        premia = result.meta["premia"]
        assert premia["reversal"]["w"] == 0.0
        assert premia["momentum"]["w"] > 0.0
        # Pinned to its prior, which under ``prior: literature`` is not zero.
        assert result.factor_forecast[names.index("reversal")] == pytest.approx(
            est.prior_mean("reversal", "style"))

    def test_the_store_grows_across_steps(self):
        """Each window appends its new weeks; the premium is a long-run mean."""
        cov_est, weekly, daily = _characteristic_cov_estimate(t_window=40)
        est = build_return_estimator("factor_premia", self.PARAMS)
        est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)
        n_first = est.history.n("momentum")

        later = weekly.index[-1] + pd.Timedelta(weeks=2)
        extended = pd.concat([
            weekly,
            pd.DataFrame(np.zeros((2, weekly.shape[1])), columns=weekly.columns,
                         index=pd.date_range(weekly.index[-1], periods=3,
                                             freq="W-FRI")[1:]),
        ])
        # Only the two new dates may be added, and the old ones are re-checked.
        est.history.append(extended.index,
                           np.vstack([est.history.frame.to_numpy(dtype=float),
                                      np.zeros((2, len(est.history.names)))]),
                           est.history.names)
        assert est.history.n("momentum") == n_first + 2
        assert est.history.last_date == later

    def test_a_nameless_basis_raises_with_the_fix_named(self):
        """A PCA or eigenframe basis has no window-independent factors to average."""
        cov_est = _make_cov_estimate(N=20, K=4, T_w=60)
        weekly, daily = _make_train_data(N=20, T_w=60)
        est = build_return_estimator("factor_premia", self.PARAMS)
        with pytest.raises(ValueError, match="covariance.frame.enabled"):
            est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)

    def test_a_framed_estimate_raises_too(self):
        cov_est, weekly, daily = _characteristic_cov_estimate(frame=True)
        est = build_return_estimator("factor_premia", self.PARAMS)
        with pytest.raises(ValueError, match="not a characteristic-model factor"):
            est.estimate(cov_est, weekly, daily, weekly.index[-1], 0)


# ---------------------------------------------------------------------------
# Stage B: the premia conditioned on a macro / volatility state
# ---------------------------------------------------------------------------

def _synthetic_macro(start="2017-06-01", end="2022-06-30", seed=7) -> pd.DataFrame:
    """A daily macro frame over the characteristic fixture's dates, and then some.

    The 10-year is a random walk (so its 13-week change is a real, mean-zero
    state variable) and the VIX oscillates around 18 with a period of about a
    year, so its ratio to the trailing median crosses one repeatedly and both
    regimes are populated.
    """
    rng = np.random.RandomState(seed)
    days = pd.date_range(start, end, freq="B")
    t = np.arange(len(days))
    return pd.DataFrame({
        "vix": 18.0 * (1.0 + 0.35 * np.sin(2 * np.pi * t / 252.0)),
        "treasury_10y": 2.0 + np.cumsum(rng.randn(len(days)) * 0.02),
        "term_spread_10y2y": 0.5 + np.cumsum(rng.randn(len(days)) * 0.01),
        "hy_oas": 4.0 + np.cumsum(rng.randn(len(days)) * 0.01),
    }, index=days)


class TestMacroState:
    """The state is built from ``macro.loc[:date]`` and nothing else."""

    def test_the_default_state_is_four_columns_in_order(self):
        from pipeline.returns.conditional_premia import (DEFAULT_STATE_COLS,
                                                         macro_state)
        macro = _synthetic_macro()
        state = macro_state(macro, macro.index[-1], DEFAULT_STATE_COLS)
        assert list(state.columns) == DEFAULT_STATE_COLS
        assert np.isfinite(state.to_numpy()).all()
        # W-FRI, and the VIX entry is a log ratio, so it straddles zero.
        assert set(state.index.dayofweek) == {4}
        assert state["vix_ratio"].min() < 0 < state["vix_ratio"].max()

    def test_standardisation_uses_only_the_weeks_up_to_the_date(self):
        """The earlier slice is the later one truncated, week for week.

        Every row but the last is identical to the row the full-sample state
        has for that week, so nothing later than ``date`` reaches backwards
        into the history the moments are taken over. The *last* row is
        deliberately different: its weekly bucket is partial, holding only the
        quotes up to ``date`` itself, which is the walk-forward statement
        rather than a violation of it.
        """
        from pipeline.returns.conditional_premia import (DEFAULT_STATE_COLS,
                                                         macro_state)
        macro = _synthetic_macro()
        early_date = macro.index[len(macro) // 2]
        early = macro_state(macro, early_date, DEFAULT_STATE_COLS)
        late = macro_state(macro, macro.index[-1], DEFAULT_STATE_COLS)

        assert early.index[-1] <= early_date + pd.Timedelta(days=6)
        pd.testing.assert_frame_equal(early.iloc[:-1],
                                      late.loc[:early.index[-2]])
        # ...and the moments the estimator standardises with therefore differ.
        assert not np.allclose(early.mean().to_numpy(), late.mean().to_numpy())

    def test_a_missing_macro_column_says_which(self):
        from pipeline.returns.conditional_premia import macro_state
        macro = _synthetic_macro()
        with pytest.raises(ValueError, match="no column"):
            macro_state(macro, macro.index[-1], ["not_a_column"])


class TestRidgeBeta:
    """``lam`` is in years of prior evidence; the shrinkage factor says so."""

    def test_it_recovers_a_planted_coefficient(self):
        from pipeline.returns.conditional_premia import ridge_beta
        rng = np.random.RandomState(0)
        T, b = 500, np.array([0.004, -0.002])
        Z = rng.randn(T, 2)
        y = Z @ b + rng.randn(T) * 0.01
        fitted = ridge_beta(Z, y, lam=0.01)      # essentially unpenalised
        np.testing.assert_allclose(fitted, b, rtol=0.2, atol=2e-4)

    def test_lam_is_years_of_prior_evidence(self):
        """``T / (T + 52 lam)`` on a standardised, near-orthogonal design."""
        from pipeline.returns.conditional_premia import ridge_beta
        rng = np.random.RandomState(1)
        T = 500
        Z = rng.randn(T, 1)
        y = Z[:, 0] * 0.004 + rng.randn(T) * 0.01
        ols = ridge_beta(Z, y, lam=0.0)[0]
        for lam, expected in [(3, T / (T + 156)), (10, T / (T + 520)),
                              (30, T / (T + 1560))]:
            assert ridge_beta(Z, y, lam)[0] / ols == pytest.approx(expected,
                                                                   rel=0.05)

    def test_an_infinite_lam_is_exactly_zero(self):
        from pipeline.returns.conditional_premia import ridge_beta
        rng = np.random.RandomState(2)
        Z = rng.randn(50, 3)
        beta = ridge_beta(Z, Z @ np.ones(3), lam=float("inf"))
        np.testing.assert_array_equal(beta, np.zeros(3))


class TestConditionalPremia:
    """Stage A's premia, tilted by the state — and Stage A again at ``lam: inf``."""

    PARAMS = {"min_history_weeks": 10, "min_pairs": 20, "frequency": "weekly"}

    def test_lam_infinity_is_stage_a_bit_for_bit(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        macro = _synthetic_macro()
        stage_a = build_return_estimator("factor_premia",
                                         {"min_history_weeks": 10}).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0, macro=macro)
        stage_b = build_return_estimator(
            "conditional_premia", {**self.PARAMS, "lam": float("inf")}).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0, macro=macro)

        np.testing.assert_array_equal(stage_b.factor_forecast,
                                      stage_a.factor_forecast)
        np.testing.assert_array_equal(stage_b.mu, stage_a.mu)

    def test_a_finite_lam_moves_the_forecast_and_keeps_the_zeros(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        macro = _synthetic_macro()
        est = build_return_estimator("conditional_premia",
                                     {**self.PARAMS, "lam": 1.0})
        result = est.estimate(cov_est, weekly, daily, weekly.index[-1], 0,
                              macro=macro)

        names = AlphaBasis.from_cov_estimate(cov_est).primary_factor_names()
        pi = result.factor_forecast
        assert result.meta["conditioning"] == "ridge"
        assert result.meta["n_conditioned"] > 0
        assert any(abs(entry["tilt"]) > 0 for entry in result.meta["premia"].values())
        # The Stage A invariants survive the tilt.
        assert pi[names.index("market")] == 0.0
        for j, name in enumerate(names):
            if name.startswith("ResidPC"):
                assert pi[j] == 0.0
        np.testing.assert_allclose(result.mu, cov_est.B[:, :len(pi)] @ pi,
                                   atol=1e-15)

    def test_without_macro_it_is_stage_a(self):
        cov_est, weekly, daily = _characteristic_cov_estimate()
        stage_a = build_return_estimator("factor_premia",
                                         {"min_history_weeks": 10}).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0)
        stage_b = build_return_estimator("conditional_premia", self.PARAMS).estimate(
            cov_est, weekly, daily, weekly.index[-1], 0)
        np.testing.assert_array_equal(stage_b.factor_forecast,
                                      stage_a.factor_forecast)

    def test_the_ridge_recovers_a_planted_state_dependence(self):
        """``f_{k,s+1} = b z_s + noise`` on the store's own clock, one state column."""
        from pipeline.returns.conditional_premia import macro_state
        macro = _synthetic_macro()
        date = macro.index[-1]
        est = build_return_estimator("conditional_premia", {
            **self.PARAMS, "lam": 0.01, "state_cols": ["treasury_10y"]})

        state = macro_state(macro, date, ["treasury_10y"])
        z = ((state - state.mean()) / state.std(ddof=1))["treasury_10y"]
        clock = state.index
        rng = np.random.RandomState(11)
        b = 0.004
        planted = pd.Series(0.0, index=clock)
        planted.iloc[1:] = b * z.iloc[:-1].to_numpy() + rng.randn(len(clock) - 1) * 0.01
        est.history.frame = pd.DataFrame({"momentum": planted})

        est._fit(state, np.zeros(1), ["momentum"], ["style"])
        assert est._n_pairs["momentum"] == len(clock) - 1
        assert est._beta["momentum"][0] == pytest.approx(b, rel=0.25)

    def test_too_few_pairs_leaves_the_factor_unconditioned(self):
        from pipeline.returns.conditional_premia import macro_state
        macro = _synthetic_macro()
        date = macro.index[-1]
        est = build_return_estimator("conditional_premia",
                                     {**self.PARAMS, "min_pairs": 10_000})
        state = macro_state(macro, date, est.state_cols)
        est.history.frame = pd.DataFrame(
            {"momentum": pd.Series(0.001, index=state.index)})
        est._fit(state, np.zeros(1), ["momentum"], ["style"])
        assert "momentum" not in est._beta
        assert est._n_pairs["momentum"] == len(state) - 1

    def test_regime_picks_the_premium_of_todays_state(self):
        """Calm and stress premia planted with opposite signs; today decides."""
        from pipeline.returns.conditional_premia import vix_log_ratio
        macro = _synthetic_macro()
        est = build_return_estimator("conditional_premia", {
            **self.PARAMS, "conditioning": "regime", "min_history_weeks": 20,
            "tau": {"style": 100.0}})     # tau wide: the state's own mean wins

        ratio = vix_log_ratio(macro, macro.index[-1])
        stress = ratio > 0
        planted = pd.Series(np.where(stress, 0.01, -0.01), index=ratio.index)
        est.history.frame = pd.DataFrame({"momentum": planted})

        # A stress date and a calm date, each read as "today".
        stress_date = ratio[ratio > 0].index[-1]
        calm_date = ratio[ratio < 0].index[-1]
        out = {}
        for label, date in [("stress", stress_date), ("calm", calm_date)]:
            meta = {"premia": {"momentum": {}}}
            out[label] = est.condition(np.zeros(1), ["momentum"], ["style"],
                                       date=date, step=0, macro=macro.loc[:date],
                                       meta=meta)[0]
            assert meta["regime"] == label
        assert out["stress"] > 0.005
        assert out["calm"] < -0.005

    def test_spec_round_trip(self):
        from pipeline.specs.schema import ReturnSpec
        spec = ReturnSpec(method="conditional_premia", basis=None,
                          params={"lam": 3.0, "refit_freq": 26,
                                  "state_cols": ["vix_ratio"],
                                  "conditioning": "regime", "prior": "zero",
                                  "tau": {"sector": 0}})
        params = dict(spec.params)
        params.setdefault("frequency", spec.frequency)
        est = build_return_estimator(spec.method, params)
        assert (est.lam, est.refit_freq, est.conditioning) == (3.0, 26, "regime")
        assert est.state_cols == ["vix_ratio"]
        assert est.tau["sector"] == 0 and est.prior == "zero"

    def test_a_bad_conditioning_says_so(self):
        with pytest.raises(ValueError, match="'ridge' or 'regime'"):
            build_return_estimator("conditional_premia", {"conditioning": "vix"})
