"""Adaptive filter wrapper for return estimators.

EMA-filtered integral controller (inspired by L1 adaptive control) that
corrects any inner return estimator's mu signal based on cross-sectional
prediction error.

Three feedback channels, all driven by the same prediction error signal:

1. Return correction (adaptation law + low-pass filter):
    mu_base = inner_estimator.estimate(...)
    r_pred = demean(mu_base)                       # predicted relative returns
    r_real = demean(B @ f_realized)                # realized relative returns
    e_t = r_pred - r_real                          # cross-sectional error (N,)
    e_factor_t = B+ @ e_t                          # project to factor space (K,)
    sigma_hat_t = clip(sigma_hat_{t-1} - Gamma*e_factor_t, ±sigma_max)
    correction_t = alpha * correction_{t-1} + (1-alpha) * sigma_hat_t
    mu_corrected = mu_base + B @ correction_t

   The error is cross-sectionally demeaned: we don't care about predicting
   factor return levels (which are arbitrary PCA rotation artifacts), only
   the relative ranking of assets. This makes the error a measure of
   cross-sectional signal quality, analogous to IC.

2. Covariance correction (estimation risk, applied by backtest loop):
    Sigma_e_t = EMA of e_factor_t @ e_factor_t'   # error covariance
    F_corrected = F + lambda * Sigma_e_t           # inflate factor cov
    D_corrected = D + diag(B * lambda*Sigma_e * B') # inflate idiosyncratic
    (cf. Garlappi, Uppal, Wang 2007)

3. Adaptive risk aversion (applied by backtest loop):
    ra_multiplier = clip((||e_factor_t||^2 / baseline_ema)^sensitivity, floor, cap)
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
See docs/adaptive_filter_math.md for the full mathematical description.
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


def _demean(x: np.ndarray) -> np.ndarray:
    """Cross-sectionally demean a vector: remove the mean so only relative
    differences remain. This strips out level effects (mean factor return)
    and focuses on which dimensions the model got right/wrong relatively."""
    return x - x.mean()


@register_return_estimator("adaptive_filter")
class AdaptiveFilterEstimator(ReturnEstimator):
    """Adaptive filter wrapping any inner return estimator.

    Closes the feedback loop from realized returns to the mu signal
    via an EMA-filtered integral controller with projection bounds.
    The prediction error is cross-sectionally demeaned: we measure
    whether the model correctly predicted *relative* asset returns,
    not factor return levels.

    Parameters
    ----------
    inner_method : str
        Name of the inner return estimator (e.g., "robust_dual_kalman").
    inner_params : dict or None
        Parameters forwarded to the inner estimator's constructor.
    alpha : float
        Low-pass filter coefficient in [0, 1). Higher = more smoothing.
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
        self._prev_mu_asset: Optional[np.ndarray] = None   # (N,) previous predicted asset returns
        self._sigma_hat: Optional[np.ndarray] = None        # (K,) adaptive disturbance estimate
        self._mu_correction: Optional[np.ndarray] = None    # (K,) filtered correction
        self._error_cov: Optional[np.ndarray] = None        # (K,K) EMA of error outer product
        self._error_norm_ema: float = 0.0                   # scalar baseline for RA scaling

    @property
    def requires_factors(self) -> bool:
        return self.inner.requires_factors

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        K_total = cov_est.F.shape[0]
        K = cov_est.K_primary if cov_est.K_primary is not None else K_total
        B = cov_est.B  # (N, K_total)

        # Initialize state on first call (use K_primary for state dimensions)
        if self._sigma_hat is None:
            self._sigma_hat = np.zeros(K)
            self._mu_correction = np.zeros(K)
            self._error_cov = np.zeros((K, K))

        # --- Cross-sectional prediction error ---
        # Compare previous predicted asset returns against realized asset
        # returns, both demeaned. This measures whether the model got the
        # *relative ranking* right, not whether it predicted factor return
        # levels (which are arbitrary PCA rotation artifacts).
        e_factor = None
        if self._prev_mu_asset is not None and step > 0:
            # Actual realized asset returns (not model-reconstructed).
            # Using real returns rather than B @ f_realized means the error
            # captures everything the model gets wrong: factor return
            # forecasts, factor structure (B), and idiosyncratic effects.
            n = min(self.rebalance_freq, len(train_weekly))
            r_realized = train_weekly.iloc[-n:].mean().values  # (N,)

            # Cross-sectional demeaning: strip out the market level, keep
            # relative structure. After demeaning, the error measures
            # "which assets did the model rank incorrectly?"
            r_pred_dm = _demean(self._prev_mu_asset)   # (N,) predicted, demeaned
            r_real_dm = _demean(r_realized)            # (N,) realized, demeaned
            e_asset = r_pred_dm - r_real_dm            # (N,) cross-sectional error

            # Project asset-space error to primary factor space for compact state
            B_primary = B[:, :K]
            e_factor = np.linalg.lstsq(B_primary, e_asset, rcond=None)[0]  # (K,)

            # --- Return correction (adaptation law + low-pass filter) ---
            self._sigma_hat = self._sigma_hat - self.adaptation_gain * e_factor
            self._sigma_hat = np.clip(
                self._sigma_hat, -self.sigma_max, self.sigma_max
            )
            self._mu_correction = (
                self.alpha * self._mu_correction
                + (1.0 - self.alpha) * self._sigma_hat
            )

            # --- Covariance correction: EMA of prediction error outer product ---
            # Tracks cross-sectional model mismatch in factor space.
            # When the model consistently misjudges relative asset returns,
            # this inflates the factor covariance to reflect estimation risk.
            self._error_cov = (
                self.cov_error_alpha * self._error_cov
                + (1.0 - self.cov_error_alpha) * np.outer(e_factor, e_factor)
            )

            # --- Adaptive RA: EMA of squared error norm ---
            # Tracks the baseline level of cross-sectional prediction error.
            # When errors spike above normal, RA increases.
            e_norm_sq = float(np.dot(e_factor, e_factor))
            self._error_norm_ema = (
                self.cov_error_alpha * self._error_norm_ema
                + (1.0 - self.cov_error_alpha) * e_norm_sq
            )

        # Get base estimate from inner estimator
        base_est = self.inner.estimate(
            cov_est, train_weekly, train_daily, date, step, **kwargs
        )

        # Store asset-space prediction for next step's cross-sectional error
        self._prev_mu_asset = base_est.mu.copy()

        # Apply return correction only after burn-in
        if step >= self.burn_in:
            mu_corrected = base_est.mu + B[:, :K] @ self._mu_correction
        else:
            mu_corrected = base_est.mu

        # Build meta dict with diagnostics
        meta = {
            **base_est.meta,
            "l1_sigma_hat": self._sigma_hat.copy(),
            "l1_correction": self._mu_correction.copy(),
            "l1_prediction_error_norm": float(np.linalg.norm(e_factor)) if e_factor is not None else 0.0,
            "l1_base_mu": base_est.mu.copy(),
        }

        # Covariance corrections: additive terms for F and D_diag.
        # The backtest loop applies these if present in meta:
        #   F_used = est.F + ret_est.meta["F_correction"]
        #   D_used = est.D_diag + ret_est.meta["D_correction"]
        # Only emitted after burn-in when we have a reliable error estimate.
        if self.cov_correction and step >= self.burn_in:
            F_correction = self.cov_correction_scale * self._error_cov

            # Project factor estimation risk to asset-level idiosyncratic variance
            B_primary = B[:, :K]
            asset_var_correction = np.sum(
                (B_primary @ F_correction) * B_primary, axis=1
            )  # diag(B_primary @ F_correction @ B_primary')

            meta["F_correction"] = F_correction
            meta["D_correction"] = asset_var_correction

        # Adaptive risk aversion: multiplier based on current vs baseline
        # cross-sectional error magnitude. When the model's ranking accuracy
        # deteriorates, the optimizer takes smaller positions.
        #   ra_multiplier = clip((||e_factor||² / baseline)^sensitivity, floor, cap)
        if self.adaptive_ra and step >= self.burn_in and e_factor is not None:
            e_norm_sq = float(np.dot(e_factor, e_factor))
            baseline = max(self._error_norm_ema, 1e-12)
            ratio = e_norm_sq / baseline
            ra_mult = min(self.ra_cap, max(self.ra_floor, ratio ** self.ra_sensitivity))
            meta["ra_multiplier"] = ra_mult

        return ReturnEstimate(mu=mu_corrected, meta=meta)
