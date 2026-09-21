"""Adaptive filter wrapping any inner return estimator.

What it does: it watches whether last step's mu ranked the assets correctly and
feeds that error back. The error signal is the cross-sectional forecast error,

    e_t        = demean(mu_{t-1}) - demean(realized returns)     (N,)
    e_factor_t = lstsq(L_primary, e_t)                           (K,)

projected into the alpha basis's factor space (``L_primary`` = its loadings).
Demeaning is the point: predicting the level of a PCA factor return is
meaningless (the sign is a rotation artifact), predicting which assets beat
which is not — so the error measures relative ranking quality, much like an IC.

Channels emitted (see ``adaptive_channels.AdaptiveChannels`` for the laws):

* mu — corrected in place by ``L_primary @ c_t``;
* ``F_correction`` (or ``Sigma_correction``, when the alpha basis is not the
  risk model's) and ``D_correction`` — estimation risk from the error
  covariance, applied by the backtest to Sigma (needs ``cov_correction``);
* ``ra_multiplier`` — raises risk aversion when errors spike above their own
  baseline, so positions shrink in high-uncertainty periods (``adaptive_ra``).

All three switch on only after ``burn_in`` steps.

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
from .adaptive_channels import (
    AdaptiveChannels, covariance_channel, forwarded_factor_forecast,
)
from .basis import basis_for


def _demean(x: np.ndarray) -> np.ndarray:
    """Cross-sectionally demean a vector: remove the mean so only relative
    differences remain. This strips out level effects (mean factor return)
    and focuses on which dimensions the model got right/wrong relatively."""
    return x - x.mean()


@register_return_estimator("adaptive_filter")
class AdaptiveFilterEstimator(ReturnEstimator):
    """Adaptive filter wrapping any inner return estimator.

    Carrying state across steps
    ---------------------------
    This estimator is the one that remembers something about the *assets*: last
    step's mu, which next step's realized returns are scored against. The
    cross-section is not fixed — the backtest re-picks an active sub-universe at
    every rebalance from point-in-time index membership and data coverage — so
    that memory is held as a ``pd.Series`` indexed by ticker and reindexed onto
    the current step's universe before it is used. A name that has left is
    forgotten; a name that has just arrived has no forecast to be scored and so
    contributes no error term until it has been through one step. Holding it
    positionally instead is what raised ``operands could not be broadcast
    together with shapes (329,) (330,)`` at the first membership change.

    The same convention, one level down: the controller's factor-space state
    lives in ``AdaptiveChannels`` and is keyed on the basis's factor names (see
    ``AdaptiveChannels.start``). Per-asset state is keyed by ticker, per-factor
    state by factor name, and both are aligned once at the top of a step.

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
        Number of steps before the corrections are applied.
    rebalance_freq : int
        Number of periods between rebalances (for multi-period error).
    cov_correction : bool
        If True, emit F_correction and D_correction. Default True.
    cov_correction_scale : float
        Scaling factor for the covariance correction. Higher = more
        conservative (inflates covariance more per unit estimation error).
        Default 1.0.
    cov_error_alpha : float
        EMA decay for the prediction error covariance estimate.
        Higher = more smoothing. Default matches the main alpha.
    adaptive_ra : bool
        If True, emit ra_multiplier. Default True.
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
        self.burn_in = burn_in
        self.rebalance_freq = max(1, rebalance_freq)
        self.cov_correction = cov_correction
        self.adaptive_ra = adaptive_ra
        self.channels = AdaptiveChannels(
            alpha=alpha,
            adaptation_gain=adaptation_gain,
            sigma_max=sigma_max,
            cov_error_alpha=cov_error_alpha if cov_error_alpha is not None else alpha,
            cov_correction_scale=cov_correction_scale,
            ra_sensitivity=ra_sensitivity,
            ra_floor=ra_floor,
            ra_cap=ra_cap,
        )
        # Last step's predicted returns, indexed by ticker — see the class
        # docstring on why it is not a bare (N,) array.
        self._prev_mu: Optional[pd.Series] = None

    @property
    def requires_factors(self) -> bool:
        return self.inner.requires_factors

    def _prediction_error(self, L_primary, train_weekly, universe) -> Optional[np.ndarray]:
        """Cross-sectional error of last step's mu, projected to factor space.

        Realized returns are the actual ones, not L @ f_realized, so the error
        captures everything the model gets wrong: the factor return forecast,
        the factor structure, and idiosyncratic moves.

        Both sides are aligned to ``universe`` — the row order of
        ``L_primary`` — and the error is measured only over the names that have
        both a forecast from last step and a realization in this window. Names
        that just joined the index have no forecast to score, so they are left
        out of the demeaning and out of the least-squares fit rather than being
        given a fabricated mu of zero. None when fewer than two names qualify,
        which makes the demeaned error degenerate.
        """
        n = min(self.rebalance_freq, len(train_weekly))
        realized = train_weekly.iloc[-n:].mean().reindex(universe)
        forecast = self._prev_mu.reindex(universe)

        scored = (forecast.notna() & realized.notna()).to_numpy()
        if scored.sum() < 2:
            return None

        e_asset = (_demean(forecast.to_numpy()[scored])
                   - _demean(realized.to_numpy()[scored]))              # (N_scored,)
        return np.linalg.lstsq(L_primary[scored], e_asset, rcond=None)[0]   # (K,)

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        basis = basis_for(cov_est, kwargs)
        K = basis.K_primary
        L_primary = basis.loadings[:, :K]
        self.channels.start(basis.primary_factor_names())

        # The tickers in the row order of the loadings, which is the order mu
        # comes back in. A hand-built basis may not name them; the training
        # frame's columns are the same names in the same order.
        universe = basis.universe if basis.universe is not None else list(train_weekly.columns)

        e_factor = None
        if self._prev_mu is not None and step > 0:
            e_factor = self._prediction_error(L_primary, train_weekly, universe)
            if e_factor is not None:
                self.channels.update(e_factor)

        base_est = self.inner.estimate(cov_est, train_weekly, train_daily, date, step, **kwargs)
        self._prev_mu = pd.Series(base_est.mu, index=universe)

        live = step >= self.burn_in
        mu = base_est.mu + self.channels.mu_correction(L_primary) if live else base_est.mu

        F_correction = Sigma_correction = D_correction = None
        if self.cov_correction and live:
            F_correction, Sigma_correction, D_correction = covariance_channel(
                self.channels, L_primary, basis.is_risk_model)

        ra_multiplier = None
        if self.adaptive_ra and live and e_factor is not None:
            ra_multiplier = self.channels.ra_multiplier(e_factor)

        return ReturnEstimate(
            mu=mu,
            meta={
                **base_est.meta,
                "l1_sigma_hat": self.channels.sigma_hat.copy(),
                "l1_correction": self.channels.correction.copy(),
                "l1_prediction_error_norm": (float(np.linalg.norm(e_factor))
                                             if e_factor is not None else 0.0),
                "l1_base_mu": base_est.mu.copy(),
            },
            F_correction=F_correction,
            D_correction=D_correction,
            ra_multiplier=ra_multiplier,
            Sigma_correction=Sigma_correction,
            factor_forecast=forwarded_factor_forecast(
                base_est.factor_forecast, self.channels, live),
        )
