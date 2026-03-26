"""Robust Kalman return estimator — Student-t VB Kalman on factor returns."""
from typing import Optional

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .cores import run_robust_kalman

DAILY_TO_WEEKLY = 5.0


class _RobustKalmanCfg:
    """Lightweight config adapter for run_robust_kalman."""
    def __init__(self, q_scale, a_diag, df):
        self.q_scale = q_scale
        self.a_diag = a_diag
        self.df = df


@register_return_estimator("robust_kalman")
class RobustKalmanEstimator(ReturnEstimator):
    """Student-t robust Kalman filter on factor returns → asset-space mu."""

    def __init__(self, q_scale=1e-6, a_diag=0.99, burn_in=52, df=3, frequency="weekly"):
        self.q_scale = q_scale
        self.a_diag = a_diag
        self.burn_in = burn_in
        self.df = df
        self.frequency = frequency

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        F_diag = np.diag(cov_est.F)
        cfg = _RobustKalmanCfg(self.q_scale, self.a_diag, self.df)

        if self.frequency == "daily" and train_daily is not None:
            daily_factor_arr = cov_est.get_daily_factor_returns(train_daily)
            mu_filtered = run_robust_kalman(
                daily_factor_arr, F_diag / DAILY_TO_WEEKLY, cfg, freq_scale=DAILY_TO_WEEKLY
            )
            mu_factor = mu_filtered[-1] * DAILY_TO_WEEKLY if len(mu_filtered) > 0 else np.zeros(cov_est.B.shape[1])
        else:
            mu_filtered = run_robust_kalman(cov_est.factor_returns, F_diag, cfg)
            mu_factor = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(cov_est.B.shape[1])

        mu = cov_est.B @ mu_factor
        return ReturnEstimate(mu=mu, meta={"mu_factor_robust": mu_factor})
