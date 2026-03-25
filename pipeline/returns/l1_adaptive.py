"""L1 adaptive controller wrapper for return estimators.

Implements a White/Lavretsky OBLTR-style feedback loop that corrects
any inner return estimator's mu signal based on prediction error.

Architecture:
    mu_base = inner_estimator.estimate(...)        # open-loop signal
    e_t = mu_factor_{t-1} - f_realized_t           # prediction error
    sigma_hat_t = clip(sigma_hat_{t-1} - Gamma*e_t, ±sigma_max)  # adaptation
    correction_t = alpha * correction_{t-1} + (1-alpha) * sigma_hat_t  # low-pass
    mu_corrected = mu_base + B @ correction_t      # closed-loop output

The low-pass filter bandwidth (alpha) is the key tuning parameter:
    alpha -> 0: fast adaptation, less robust
    alpha -> 1: slow adaptation, more robust
Stability requires adaptation_gain * (1 - alpha) < ~0.1.
"""
from typing import Optional

import numpy as np
import pandas as pd

from . import (
    ReturnEstimate,
    ReturnEstimator,
    register_return_estimator,
    build_return_estimator,
)


@register_return_estimator("l1_adaptive")
class L1AdaptiveEstimator(ReturnEstimator):
    """L1 adaptive controller wrapping any inner return estimator.

    Closes the feedback loop from realized factor returns to the mu signal
    via a low-pass filtered adaptation law operating in factor space.

    Parameters
    ----------
    inner_method : str
        Name of the inner return estimator (e.g., "robust_dual_kalman").
    inner_params : dict or None
        Parameters forwarded to the inner estimator's constructor.
    alpha : float
        Low-pass filter coefficient in [0, 1). Higher = more filtering.
        Default 0.8 gives ~5-period half-life.
    adaptation_gain : float
        Step size for the adaptation law (Gamma). Default 0.1.
    sigma_max : float
        Projection bound on the adaptive estimate. Prevents drift.
    burn_in : int
        Number of steps before the correction is applied.
    rebalance_freq : int
        Number of periods between rebalances (for multi-period error).
    """

    def __init__(
        self,
        inner_method: str = "robust_kalman",
        inner_params: dict = None,
        alpha: float = 0.8,
        adaptation_gain: float = 0.1,
        sigma_max: float = 0.05,
        burn_in: int = 26,
        rebalance_freq: int = 1,
        # Accept and ignore extra kwargs from deep-merge
        **kwargs,
    ):
        self.inner = build_return_estimator(inner_method, inner_params or {})
        self.alpha = alpha
        self.adaptation_gain = adaptation_gain
        self.sigma_max = sigma_max
        self.burn_in = burn_in
        self.rebalance_freq = max(1, rebalance_freq)

        # Persistent state (initialized on first call)
        self._prev_mu_factor: Optional[np.ndarray] = None  # (K,)
        self._sigma_hat: Optional[np.ndarray] = None        # (K,)
        self._mu_correction: Optional[np.ndarray] = None    # (K,)

    @property
    def requires_factors(self) -> bool:
        return self.inner.requires_factors

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0):
        K = cov_est.F.shape[0]

        # Initialize state on first call
        if self._sigma_hat is None:
            self._sigma_hat = np.zeros(K)
            self._mu_correction = np.zeros(K)

        # Compute prediction error from previous step
        if self._prev_mu_factor is not None and step > 0:
            # Realized factor returns: average over the rebalance interval
            fr = cov_est.factor_returns  # (T_w, K)
            n = min(self.rebalance_freq, fr.shape[0])
            f_realized = fr[-n:].mean(axis=0)  # (K,)

            e_t = self._prev_mu_factor - f_realized

            # Adaptation law
            self._sigma_hat = self._sigma_hat - self.adaptation_gain * e_t

            # Projection (bound)
            self._sigma_hat = np.clip(
                self._sigma_hat, -self.sigma_max, self.sigma_max
            )

            # Low-pass filter
            self._mu_correction = (
                self.alpha * self._mu_correction
                + (1.0 - self.alpha) * self._sigma_hat
            )

        # Get base estimate from inner estimator
        base_est = self.inner.estimate(
            cov_est, train_weekly, train_daily, date, step
        )

        # Project base mu to factor space for next step's error computation
        B = cov_est.B  # (N, K)
        self._prev_mu_factor = np.linalg.lstsq(B, base_est.mu, rcond=None)[0]

        # Apply correction only after burn-in
        if step >= self.burn_in:
            mu_corrected = base_est.mu + B @ self._mu_correction
        else:
            mu_corrected = base_est.mu

        return ReturnEstimate(
            mu=mu_corrected,
            meta={
                **base_est.meta,
                "l1_sigma_hat": self._sigma_hat.copy(),
                "l1_correction": self._mu_correction.copy(),
                "l1_prediction_error_norm": float(
                    np.linalg.norm(self._prev_mu_factor - cov_est.factor_returns[-1])
                ) if self._prev_mu_factor is not None else 0.0,
                "l1_base_mu": base_est.mu.copy(),
            },
        )
