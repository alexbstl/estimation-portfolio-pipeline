"""Risk-only return estimator — zero mu for pure variance minimization."""
from typing import Optional

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator


@register_return_estimator("risk_only")
class RiskOnlyEstimator(ReturnEstimator):
    """Zero expected returns — use with minvar/meanvar strategy for pure risk minimization.

    Does not require factor structure — works with any covariance estimator.
    """

    @property
    def requires_factors(self) -> bool:
        return False

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        N = cov_est.B.shape[0] if cov_est.B is not None else len(cov_est.D_diag)
        return ReturnEstimate(mu=np.zeros(N))
