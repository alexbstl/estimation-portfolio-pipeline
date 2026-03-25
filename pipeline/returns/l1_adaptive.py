"""L1 adaptive controller wrapper for return estimators.

Implements a White/Lavretsky OBLTR-style feedback loop that corrects
any inner return estimator's mu signal based on prediction error.

Three feedback channels, all driven by the same prediction error signal:

1. Return correction (adaptation law + low-pass filter):
    mu_base = inner_estimator.estimate(...)        # open-loop signal
    e_t = mu_factor_{t-1} - f_realized_t           # prediction error
    sigma_hat_t = clip(sigma_hat_{t-1} - Gamma*e_t, ±sigma_max)  # adaptation
    correction_t = alpha * correction_{t-1} + (1-alpha) * sigma_hat_t  # low-pass
    mu_corrected = mu_base + B @ correction_t      # closed-loop output

2. Covariance correction (estimation risk, applied by backtest loop):
    Sigma_e_t = EMA of e_t @ e_t'                  # error covariance
    F_corrected = F + lambda * Sigma_e_t            # inflate factor cov
    D_corrected = D + diag(B * lambda*Sigma_e * B') # inflate idiosyncratic
    (cf. Garlappi, Uppal, Wang 2007)

3. Adaptive risk aversion (applied by backtest loop):
    ra_multiplier = clip((||e_t||^2 / baseline_ema)^sensitivity, floor, cap)
    Spikes RA when current errors exceed historical baseline, making the
    optimizer take smaller positions during high-uncertainty periods.
    Composes multiplicatively with VIX-based dynamic RA if active.

The low-pass filter bandwidth (alpha) is the key tuning parameter:
    alpha -> 0: fast adaptation, less robust
    alpha -> 1: slow adaptation, more robust
Stability requires adaptation_gain * (1 - alpha) < ~0.1.

Note: This is an interim approach where corrections are passed via meta dict.
A future Controller abstraction (TODO) will unify return, covariance, and
RA correction under a single interface, replacing this meta-dict mechanism.
See docs/l1_adaptive_math.md for the full mathematical description.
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
        Projection bound on the adaptive estimate (per factor dimension).
        Should be ~3-4x the typical weekly factor return std (~0.02-0.04).
        Prevents unbounded drift while allowing meaningful corrections.
    burn_in : int
        Number of steps before the correction is applied.
    rebalance_freq : int
        Number of periods between rebalances (for multi-period error).
    cov_correction : bool
        If True, emit F_correction and D_correction in meta for the backtest
        loop to apply. Based on exponentially-weighted prediction error
        covariance (estimation risk). Default True.
    cov_correction_scale : float
        Scaling factor for the covariance correction. Higher = more
        conservative (inflates covariance more per unit estimation error).
        Default 1.0.
    cov_error_alpha : float
        EMA decay for the prediction error covariance estimate.
        Higher = more smoothing. Default matches the main alpha.
    adaptive_ra : bool
        If True, emit ra_multiplier in meta for the backtest loop to apply.
        When prediction errors are large relative to history, RA increases,
        making the optimizer more conservative. Default True.
    ra_sensitivity : float
        Controls how aggressively RA responds to prediction error magnitude.
        The multiplier is (error_norm / baseline_norm) ** ra_sensitivity.
        Default 0.5 (square-root scaling — dampens extreme spikes).
    ra_floor : float
        Minimum RA multiplier (never reduce RA below baseline). Default 1.0.
    ra_cap : float
        Maximum RA multiplier. Default 3.0.
    """

    def __init__(
        self,
        inner_method: str = "robust_kalman",
        inner_params: dict = None,
        alpha: float = 0.8,
        adaptation_gain: float = 0.1,
        sigma_max: float = 0.15,
        burn_in: int = 26,
        rebalance_freq: int = 1,
        cov_correction: bool = True,
        cov_correction_scale: float = 1.0,
        cov_error_alpha: float = None,
        adaptive_ra: bool = True,
        ra_sensitivity: float = 0.5,
        ra_floor: float = 1.0,
        ra_cap: float = 3.0,
        # Accept and ignore extra kwargs from deep-merge
        **kwargs,
    ):
        self.inner = build_return_estimator(inner_method, inner_params or {})
        self.alpha = alpha
        self.adaptation_gain = adaptation_gain
        self.sigma_max = sigma_max
        self.burn_in = burn_in
        self.rebalance_freq = max(1, rebalance_freq)
        self.cov_correction = cov_correction
        self.cov_correction_scale = cov_correction_scale
        self.cov_error_alpha = cov_error_alpha if cov_error_alpha is not None else alpha
        self.adaptive_ra = adaptive_ra
        self.ra_sensitivity = ra_sensitivity
        self.ra_floor = ra_floor
        self.ra_cap = ra_cap

        # Persistent state (initialized on first call)
        self._prev_mu_factor: Optional[np.ndarray] = None  # (K,)
        self._sigma_hat: Optional[np.ndarray] = None        # (K,)
        self._mu_correction: Optional[np.ndarray] = None    # (K,)
        # EMA estimate of prediction error covariance (K, K)
        self._error_cov: Optional[np.ndarray] = None
        # EMA of squared error norm (scalar) — baseline for RA scaling
        self._error_norm_ema: float = 0.0

    @property
    def requires_factors(self) -> bool:
        return self.inner.requires_factors

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0):
        K = cov_est.F.shape[0]

        # Initialize state on first call
        if self._sigma_hat is None:
            self._sigma_hat = np.zeros(K)
            self._mu_correction = np.zeros(K)
            self._error_cov = np.zeros((K, K))

        # Compute prediction error from previous step
        e_t = None
        if self._prev_mu_factor is not None and step > 0:
            # Realized factor returns: average over the rebalance interval
            fr = cov_est.factor_returns  # (T_w, K)
            n = min(self.rebalance_freq, fr.shape[0])
            f_realized = fr[-n:].mean(axis=0)  # (K,)

            e_t = self._prev_mu_factor - f_realized

            # --- Return correction (adaptation law + low-pass filter) ---
            self._sigma_hat = self._sigma_hat - self.adaptation_gain * e_t
            self._sigma_hat = np.clip(
                self._sigma_hat, -self.sigma_max, self.sigma_max
            )
            self._mu_correction = (
                self.alpha * self._mu_correction
                + (1.0 - self.alpha) * self._sigma_hat
            )

            # --- Covariance correction: EMA of prediction error outer product ---
            # Tracks how much the inner estimator's predictions miss by,
            # including cross-factor error structure. This is an empirical
            # estimate of the "estimation risk" covariance.
            self._error_cov = (
                self.cov_error_alpha * self._error_cov
                + (1.0 - self.cov_error_alpha) * np.outer(e_t, e_t)
            )

            # --- Adaptive RA: EMA of squared error norm ---
            # Tracks the baseline level of prediction error. The RA multiplier
            # compares the current error to this baseline: when errors spike
            # above normal, RA increases to make the optimizer more cautious.
            e_norm_sq = float(np.dot(e_t, e_t))
            self._error_norm_ema = (
                self.cov_error_alpha * self._error_norm_ema
                + (1.0 - self.cov_error_alpha) * e_norm_sq
            )

        # Get base estimate from inner estimator
        base_est = self.inner.estimate(
            cov_est, train_weekly, train_daily, date, step
        )

        # Project base mu to factor space for next step's error computation
        B = cov_est.B  # (N, K)
        self._prev_mu_factor = np.linalg.lstsq(B, base_est.mu, rcond=None)[0]

        # Apply return correction only after burn-in
        if step >= self.burn_in:
            mu_corrected = base_est.mu + B @ self._mu_correction
        else:
            mu_corrected = base_est.mu

        # Build meta dict with diagnostics
        meta = {
            **base_est.meta,
            "l1_sigma_hat": self._sigma_hat.copy(),
            "l1_correction": self._mu_correction.copy(),
            "l1_prediction_error_norm": float(np.linalg.norm(e_t)) if e_t is not None else 0.0,
            "l1_base_mu": base_est.mu.copy(),
        }

        # Covariance corrections: additive terms for F and D_diag.
        # The backtest loop applies these if present in meta:
        #   F_used = est.F + ret_est.meta["F_correction"]
        #   D_used = est.D_diag + ret_est.meta["D_correction"]
        # Only emitted after burn-in when we have a reliable error estimate.
        if self.cov_correction and step >= self.burn_in:
            # F_correction: scaled prediction error covariance in factor space.
            # When the inner estimator's predictions are inaccurate, this
            # inflates the factor covariance to reflect estimation uncertainty.
            F_correction = self.cov_correction_scale * self._error_cov

            # D_correction: inflate idiosyncratic variance by the average
            # factor prediction error variance projected to asset space.
            # This captures the asset-level impact of factor estimation error.
            asset_var_correction = np.sum(
                (B @ F_correction) * B, axis=1
            )  # diag(B @ F_correction @ B')
            D_correction = asset_var_correction

            meta["F_correction"] = F_correction
            meta["D_correction"] = D_correction

        # Adaptive risk aversion: multiplier based on current vs baseline
        # prediction error magnitude. When errors spike above the running
        # average, the multiplier exceeds 1.0, making the optimizer take
        # smaller positions. Composes with VIX-based dynamic RA if active.
        #   ra_multiplier = clip((||e_t||² / baseline)^sensitivity, floor, cap)
        if self.adaptive_ra and step >= self.burn_in and e_t is not None:
            e_norm_sq = float(np.dot(e_t, e_t))
            baseline = max(self._error_norm_ema, 1e-12)
            ratio = e_norm_sq / baseline
            ra_mult = min(self.ra_cap, max(self.ra_floor, ratio ** self.ra_sensitivity))
            meta["ra_multiplier"] = ra_mult

        return ReturnEstimate(mu=mu_corrected, meta=meta)
