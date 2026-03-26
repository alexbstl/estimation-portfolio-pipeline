"""Luenberger observer return estimator — fixed-gain observer on factor returns."""
from typing import Optional

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .cores import run_luenberger


class _LuenbergerCfg:
    """Lightweight config adapter for run_luenberger."""
    def __init__(self, observer_gain, a_diag):
        self.observer_gain = observer_gain
        self.a_diag = a_diag


@register_return_estimator("luenberger")
class LuenbergerEstimator(ReturnEstimator):
    """Luenberger observer: fixed-gain observer on asset returns → asset-space mu.

    Requires time-varying exposures (T, N, K) from the covariance estimator.
    """

    def __init__(self, observer_gain=0.3, a_diag=1.0):
        self.observer_gain = observer_gain
        self.a_diag = a_diag

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        if cov_est.exposures is None:
            raise ValueError("Luenberger estimator requires time-varying exposures "
                             "(cov_est.exposures must not be None)")

        cfg = _LuenbergerCfg(self.observer_gain, self.a_diag)
        returns_arr = train_weekly[cov_est.universe].fillna(0).values
        mu_asset_all = run_luenberger(returns_arr, cov_est.exposures, cfg)
        mu = mu_asset_all[-1] if len(mu_asset_all) > 0 else np.zeros(cov_est.B.shape[0])
        return ReturnEstimate(mu=mu)
