"""Dual Kalman return estimator — EKF with augmented state [μ, vec(C)]."""
from typing import Optional

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .cores import run_dual_kalman

DAILY_TO_WEEKLY = 5.0


class _DualKalmanCfg:
    """Lightweight config adapter for run_dual_kalman."""
    def __init__(self, a_diag, q_mu, q_C, r_scale):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale


@register_return_estimator("dual_kalman")
class DualKalmanEstimator(ReturnEstimator):
    """EKF with augmented [μ_t; vec(C_t)] state → asset-space mu."""

    def __init__(self, a_diag=0.99, q_mu=1e-6, q_C=1e-8, r_scale=1.0,
                 burn_in=52, frequency="weekly"):
        self.a_diag = a_diag
        self.q_mu = q_mu
        self.q_C = q_C
        self.r_scale = r_scale
        self.burn_in = burn_in
        self.frequency = frequency

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        F_diag = np.diag(cov_est.F)
        cfg = _DualKalmanCfg(self.a_diag, self.q_mu, self.q_C, self.r_scale)

        if self.frequency == "daily" and train_daily is not None:
            daily_factor_arr = cov_est.get_daily_factor_returns(train_daily)
            dk_mu, dk_C = run_dual_kalman(
                daily_factor_arr, F_diag / DAILY_TO_WEEKLY, cfg, freq_scale=DAILY_TO_WEEKLY
            )
            if len(dk_mu) > 0:
                mu = cov_est.B @ dk_C[-1] @ (dk_mu[-1] * DAILY_TO_WEEKLY)
            else:
                mu = np.zeros(cov_est.B.shape[0])
        else:
            dk_mu, dk_C = run_dual_kalman(cov_est.factor_returns, F_diag, cfg)
            if len(dk_mu) > 0:
                mu = cov_est.B @ dk_C[-1] @ dk_mu[-1]
            else:
                mu = np.zeros(cov_est.B.shape[0])

        return ReturnEstimate(mu=mu, meta={"dk_mu": dk_mu[-1] if len(dk_mu) > 0 else None,
                                            "dk_C": dk_C[-1] if len(dk_C) > 0 else None})
