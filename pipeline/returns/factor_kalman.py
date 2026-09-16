"""Factor Kalman return estimator — standard linear Kalman on factor returns."""
from . import register_return_estimator
from .cores import run_return_kalman
from .factor_state import FactorStateEstimator


@register_return_estimator("factor_kalman")
class FactorKalmanEstimator(FactorStateEstimator):
    """Standard Kalman filter on factor returns -> asset-space mu."""

    def __init__(self, q_scale=1e-6, a_diag=0.99, burn_in=52, frequency="weekly"):
        self.q_scale = q_scale
        self.a_diag = a_diag
        self.burn_in = burn_in
        self.frequency = frequency

    def _filter_factor_state(self, factor_arr, F_diag, freq_scale):
        mu_filtered = run_return_kalman(factor_arr, F_diag, self.q_scale,
                                        self.a_diag, freq_scale)
        return mu_filtered[-1] * freq_scale
