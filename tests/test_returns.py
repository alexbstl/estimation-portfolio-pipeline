"""Tests for the returns module: registry, estimator construction, and estimation."""
import numpy as np
import pandas as pd
import pytest

from pipeline.returns import (
    ReturnEstimate,
    ReturnEstimator,
    build_return_estimator,
    list_return_estimators,
)


# ---------------------------------------------------------------------------
# Minimal CovEstimate mock for testing
# ---------------------------------------------------------------------------

class MockCovEstimate:
    """Minimal mock of CovEstimate for return estimator tests."""
    def __init__(self, N=50, K=5, T_w=100):
        rng = np.random.RandomState(42)
        self.B = rng.randn(N, K) * 0.1
        self.F = np.eye(K) * 0.01
        self.D_diag = np.abs(rng.randn(N)) * 0.001
        self.factor_returns = rng.randn(T_w, K) * 0.02
        self.loadings = rng.randn(N, K) * 0.1
        self.universe = [f"TICK{i}" for i in range(N)]
        self.exposures = rng.randn(T_w, N, K) * 0.1
        # Covariance estimators that stack extra factors set this; None == K_total.
        self.K_primary = None

    def get_daily_factor_returns(self, train_daily):
        daily_vals = train_daily[self.universe].fillna(0).values
        return daily_vals @ self.loadings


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
        assert len(names) == 10
        expected = {"adaptive_filter", "bl", "dual_kalman", "factor_kalman",
                    "l1_adaptive", "luenberger", "macro_kalman", "risk_only",
                    "robust_dual_kalman", "robust_kalman"}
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
        cov_est = MockCovEstimate(N, K, T_w)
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
