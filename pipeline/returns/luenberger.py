"""Luenberger observer return estimator — fixed-gain observer on asset returns."""
import numpy as np

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .basis import basis_for
from .cores import run_luenberger


@register_return_estimator("luenberger")
class LuenbergerEstimator(ReturnEstimator):
    """Luenberger observer: fixed-gain observer on asset returns → asset-space mu.

    Requires the time-varying exposure path (T, N, K) of the alpha basis — the
    only estimator that does. The default basis takes it from the covariance
    estimate; an explicit ``returns.basis`` must name a factor model that
    reports one (``pca_kalman`` or ``characteristic``).
    """

    def __init__(self, observer_gain=0.3, a_diag=1.0):
        self.observer_gain = observer_gain
        self.a_diag = a_diag

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        basis = basis_for(cov_est, kwargs)
        if basis.exposures is None:
            raise ValueError("Luenberger estimator requires a time-varying exposure "
                             "path (basis.exposures must not be None)")

        returns_arr = train_weekly[basis.universe].fillna(0).values
        mu_asset_all = run_luenberger(returns_arr, basis.exposures,
                                      self.observer_gain, self.a_diag)
        mu = mu_asset_all[-1] if len(mu_asset_all) > 0 else np.zeros(basis.N)
        return ReturnEstimate(mu=mu)
