"""Dual Kalman return estimator — EKF with augmented state [μ, vec(C)]."""
from . import register_return_estimator
from .cores import run_dual_kalman
from .factor_state import FactorStateEstimator


@register_return_estimator("dual_kalman")
class DualKalmanEstimator(FactorStateEstimator):
    """EKF with augmented [μ_t; vec(C_t)] state → asset-space mu.

    The filter learns the observation map C_t alongside the state, so the
    expected factor return is the product C_T @ μ_T of the two final estimates.
    """

    def __init__(self, a_diag=0.99, q_mu=1e-6, q_C=1e-8, r_scale=1.0,
                 burn_in=52, frequency="weekly"):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale
        self.burn_in = burn_in
        self.frequency = frequency

    def _filter_factor_state(self, factor_arr, F_diag, freq_scale):
        mu_filtered, C_filtered = run_dual_kalman(
            factor_arr, F_diag, self.a_diag, self.q_mu, self.q_C,
            self.r_scale, freq_scale)
        return C_filtered[-1] @ (mu_filtered[-1] * freq_scale)
