"""Robust dual Kalman return estimator — dual EKF with Student-t VB gain."""
from typing import Optional

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .cores import run_robust_dual_kalman

DAILY_TO_WEEKLY = 5.0


class _RobustDualKalmanCfg:
    """Lightweight config adapter for run_robust_dual_kalman."""
    def __init__(self, a_diag, q_mu, q_C, r_scale, df):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale
        self.df = df


@register_return_estimator("robust_dual_kalman")
class RobustDualKalmanEstimator(ReturnEstimator):
    """Robust dual EKF with Student-t gain scaling → asset-space mu."""

    def __init__(self, a_diag=0.99, q_mu=1e-6, q_C=1e-8, r_scale=1.0,
                 burn_in=52, df=3.0, frequency="weekly"):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale
        self.burn_in = burn_in
        self.df = df
        self.frequency = frequency

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        K_total = cov_est.F.shape[0]
        K = cov_est.K_primary if cov_est.K_primary is not None else K_total
        F_diag = np.diag(cov_est.F)[:K]
        cfg = _RobustDualKalmanCfg(self.a_diag, self.q_mu, self.q_C, self.r_scale, self.df)

        if self.frequency == "daily" and train_daily is not None:
            daily_factor_arr = cov_est.get_daily_factor_returns(train_daily)[:, :K]
            rdk_mu, rdk_C = run_robust_dual_kalman(
                daily_factor_arr, F_diag / DAILY_TO_WEEKLY, cfg, freq_scale=DAILY_TO_WEEKLY
            )
            if len(rdk_mu) > 0:
                mu_factor_primary = rdk_C[-1] @ (rdk_mu[-1] * DAILY_TO_WEEKLY)
            else:
                mu_factor_primary = np.zeros(K)
        else:
            rdk_mu, rdk_C = run_robust_dual_kalman(cov_est.factor_returns[:, :K], F_diag, cfg)
            if len(rdk_mu) > 0:
                mu_factor_primary = rdk_C[-1] @ rdk_mu[-1]
            else:
                mu_factor_primary = np.zeros(K)

        # Zero-pad for stacked factors (POET residual factors get mu=0)
        if K < K_total:
            mu_factor = np.zeros(K_total)
            mu_factor[:K] = mu_factor_primary
        else:
            mu_factor = mu_factor_primary

        mu = cov_est.B @ mu_factor
        return ReturnEstimate(mu=mu, meta={"rdk_mu": rdk_mu[-1] if len(rdk_mu) > 0 else None,
                                            "rdk_C": rdk_C[-1] if len(rdk_C) > 0 else None})
