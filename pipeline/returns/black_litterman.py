"""Black-Litterman return estimator — equilibrium prior with no views."""
from typing import Optional

import numpy as np
import pandas as pd
from scipy.linalg import solve

from . import ReturnEstimate, ReturnEstimator, register_return_estimator


@register_return_estimator("bl")
class BLEstimator(ReturnEstimator):
    """Black-Litterman equilibrium prior (no views).

    Computes mu = lambda_ra * Sigma @ w_eq where w_eq are equilibrium weights.
    Does not require factor structure — works with any covariance estimator.
    """

    def __init__(self, lambda_ra=3.0, tau=0.05, strategy="meanvar"):
        self.lambda_ra = lambda_ra
        self.tau = tau
        self.strategy = strategy

    @property
    def requires_factors(self) -> bool:
        return False

    def _get_equilibrium_weights(self, cov_est, train_weekly, prices_to_date=None):
        """Compute equilibrium weights based on strategy."""
        N = cov_est.B.shape[0] if cov_est.B is not None else len(cov_est.D_diag)

        if self.strategy == "equal":
            return np.ones(N) / N
        elif self.strategy in ("minvar", "meanvar"):
            # Min-variance weights as equilibrium reference
            if cov_est.B is not None:
                Sigma = cov_est.B @ cov_est.F @ cov_est.B.T + np.diag(cov_est.D_diag)
            else:
                Sigma = np.diag(cov_est.D_diag)
            ones = np.ones(N)
            Sigma_reg = Sigma + 1e-8 * np.eye(N)
            x = solve(Sigma_reg, ones, assume_a='pos', check_finite=False)
            return x / x.sum()
        else:
            return np.ones(N) / N

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        w_eq = self._get_equilibrium_weights(cov_est, train_weekly)

        if cov_est.B is not None:
            Sigma = cov_est.B @ cov_est.F @ cov_est.B.T + np.diag(cov_est.D_diag)
        else:
            Sigma = np.diag(cov_est.D_diag)

        mu = self.lambda_ra * Sigma @ w_eq
        return ReturnEstimate(mu=mu, meta={"w_eq": w_eq})
