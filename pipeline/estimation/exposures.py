"""
Exposure estimators: time-varying factor loadings B_t for one window.

Given the window's factor returns (from a ``FactorModel``) and weekly returns,
produce the loading matrix at the window end and, optionally, the full (T, N, K)
path of loadings.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit, prange

from .base import make_registry
from .factor_models import FactorFit


class ExposureEstimator(ABC):
    @abstractmethod
    def estimate(self, train_weekly: pd.DataFrame, fit: FactorFit,
                 obs_var_weekly: Optional[pd.DataFrame]) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (B_t (N, K), exposures (T, N, K) or None).

        ``obs_var_weekly`` is a (T, N) panel of idiosyncratic variances used as
        observation noise by filter-based methods; may be None.
        """


register_exposure_estimator, build_exposure_estimator, list_exposure_estimators = \
    make_registry("exposure estimator")


def _broadcast(B_t: np.ndarray, T: int) -> np.ndarray:
    return np.broadcast_to(B_t[np.newaxis], (T, B_t.shape[0], B_t.shape[1])).copy()


@register_exposure_estimator("raw")
class RawExposures(ExposureEstimator):
    """Use the factor model's loadings directly as B_t.

    Static within the window, unless the factor model estimated a path of its
    own (``FactorFit.exposure_path``, which ``pca_kalman`` fills): then that
    path is passed through, and its last entry is the model's ``loadings``
    anyway, so B_t is unchanged either way.
    """

    def estimate(self, train_weekly, fit, obs_var_weekly=None):
        B_t = np.asarray(fit.loadings, dtype=float)
        if fit.exposure_path is not None:
            return B_t, np.asarray(fit.exposure_path, dtype=float)
        return B_t, _broadcast(B_t, len(train_weekly))


@register_exposure_estimator("ols")
class OLSExposures(ExposureEstimator):
    """Per-asset OLS of asset returns on factor returns over the window."""

    def estimate(self, train_weekly, fit, obs_var_weekly=None):
        Y = train_weekly.fillna(0).values            # (T, N)
        X = fit.factor_returns.values                # (T, K)
        K = X.shape[1]
        XtX_inv = np.linalg.inv(X.T @ X + 1e-8 * np.eye(K))
        B_t = (XtX_inv @ X.T @ Y).T                  # (N, K)
        return B_t, _broadcast(B_t, len(train_weekly))


@register_exposure_estimator("kalman")
class KalmanExposures(ExposureEstimator):
    """Per-asset Kalman filter on loadings (random walk or AR(1) state)."""

    def __init__(self, q_scale: float = 1e-4, a_diag: float = 1.0):
        self.q_scale = q_scale
        self.a_diag = a_diag

    def estimate(self, train_weekly, fit, obs_var_weekly=None):
        exposures, _ = run_kalman_filter(
            train_weekly, fit.factor_returns, list(train_weekly.columns),
            garch_weekly=obs_var_weekly, n_factors=fit.K,
            q_scale=self.q_scale, a_diag=self.a_diag,
        )
        return exposures[-1], exposures


# ---------------------------------------------------------------------------
# Numba Kalman core
# ---------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def _kalman_core(Y, C, obs_noise, A, Q, n_factors, save_variances):
    """Kalman filter over all assets, parallelised over assets.

    Y: (T, N) observations, C: (T, K) factor returns, obs_noise: (T, N)
    observation variances, A/Q: (K, K) state transition / process noise.
    """
    n_dates, n_assets = Y.shape
    exposures = np.zeros((n_dates, n_assets, n_factors))
    if save_variances:
        variances = np.zeros((n_dates, n_assets, n_factors, n_factors))
    else:
        variances = np.empty((0, 0, 0, 0))

    I_K = np.eye(n_factors)

    for i in prange(n_assets):
        x_hat = np.zeros(n_factors)
        P = np.eye(n_factors)

        for t in range(n_dates):
            c_t = C[t]
            r_t = obs_noise[t, i]
            if r_t < 1e-8:
                r_t = 1e-8

            x_pred = A @ x_hat
            P_pred = A @ P @ A.T + Q

            S_t = c_t @ P_pred @ c_t + r_t
            K_t = P_pred @ c_t / S_t
            innov = Y[t, i] - c_t @ x_pred

            x_hat = x_pred + K_t * innov
            P = (I_K - np.outer(K_t, c_t)) @ P_pred

            exposures[t, i, :] = x_hat
            if save_variances:
                variances[t, i, :, :] = P

    return exposures, variances


def run_kalman_filter(weekly_returns, factor_returns, tickers,
                      garch_weekly=None, n_factors=10,
                      q_scale=1e-4, a_diag=1.0, save_variances=False):
    """Run the per-asset Kalman filter. Returns (exposures (T, N, K), dates[, variances])."""
    common_idx = weekly_returns.index.intersection(factor_returns.index)
    C = np.ascontiguousarray(factor_returns.loc[common_idx].values, dtype=np.float64)
    A = np.ascontiguousarray(a_diag * np.eye(n_factors), dtype=np.float64)
    Q = np.ascontiguousarray(q_scale * np.eye(n_factors), dtype=np.float64)

    n_dates = len(common_idx)
    n_assets = len(tickers)
    Y = np.ascontiguousarray(weekly_returns.loc[common_idx, tickers].values, dtype=np.float64)

    if garch_weekly is not None:
        garch_aligned = garch_weekly.reindex(index=common_idx, columns=tickers).ffill()
        obs_noise = np.ascontiguousarray(garch_aligned.values, dtype=np.float64)
    else:
        obs_noise = np.ones((n_dates, n_assets), dtype=np.float64)
    obs_noise = np.nan_to_num(obs_noise, nan=1e-4)

    exposures, variances = _kalman_core(Y, C, obs_noise, A, Q, n_factors, save_variances)
    if save_variances:
        return exposures, common_idx, variances
    return exposures, common_idx
