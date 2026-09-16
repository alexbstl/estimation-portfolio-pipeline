"""Robust dual Kalman return estimator — dual EKF with Student-t VB gain."""
from . import register_return_estimator
from .cores import run_robust_dual_kalman
from .factor_state import FactorStateEstimator


@register_return_estimator("robust_dual_kalman")
class RobustDualKalmanEstimator(FactorStateEstimator):
    """Robust dual EKF with Student-t gain scaling → asset-space mu.

    ``dual_kalman`` plus the outlier-robust gain of ``robust_kalman``.
    """

    def __init__(self, a_diag=0.99, q_mu=1e-6, q_C=1e-8, r_scale=1.0,
                 burn_in=52, df=3.0, frequency="weekly"):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale
        self.burn_in = burn_in
        self.df = df
        self.frequency = frequency

    def _filter_factor_state(self, factor_arr, F_diag, freq_scale):
        mu_filtered, C_filtered = run_robust_dual_kalman(
            factor_arr, F_diag, self.a_diag, self.q_mu, self.q_C,
            self.r_scale, self.df, freq_scale)
        return C_filtered[-1] @ (mu_filtered[-1] * freq_scale)
