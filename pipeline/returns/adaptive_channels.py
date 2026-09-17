"""The feedback channels shared by the two adaptive controllers.

``adaptive_filter`` and ``l1_adaptive`` differ only in how they *measure* the
error: the first compares last step's predicted cross-sectional ranking against
what actually happened, the second compares the macro state against an AR(1)
reference model and maps the innovation through Phi. Both end up with one error
vector in factor space, ``e_factor`` (K,), and from there on they are the same
controller — that controller is this module.

Given ``e_factor`` each step, three channels come out of the same state:

* **return** — an integral adaptation law with projection bounds, smoothed by a
  first-order low-pass filter::

      sigma_hat_t = clip(sigma_hat_{t-1} - Gamma * e_factor_t, +/- sigma_max)
      c_t         = alpha * c_{t-1} + (1 - alpha) * sigma_hat_t

  The caller adds ``L_primary @ c_t`` to the inner estimator's mu. The filter
  bandwidth ``alpha`` is the tuning parameter: 0 adapts fast and trusts the
  latest error, 1 barely moves. Stability wants ``Gamma * (1 - alpha) < ~0.1``.

* **covariance** — an EMA of the error outer product is estimation risk, so it
  inflates the factor covariance, and its asset-space image inflates the
  idiosyncratic variances (cf. Garlappi, Uppal & Wang 2007)::

      Sigma_e_t = EMA(e_factor e_factor')
      F += scale * Sigma_e_t     D += diag(L scale*Sigma_e_t L')

  ``L`` is the *alpha basis*'s loadings, the space the error was measured in.
  When that is the risk model's own factor space the first term is literally
  ``F += ...``; when it is not, the caller states the same thing in asset space
  instead (``ReturnEstimate.Sigma_correction``). Either way the total added to
  Sigma is ``L C L' + diag(L C L')``.

* **risk aversion** — current error energy against its own EMA baseline, so RA
  spikes exactly when the model has started getting things wrong::

      ra_multiplier = clip((||e_factor||^2 / baseline)^sensitivity, floor, cap)

The caller decides *when* the channels are live (burn-in, reference model
fitted); this class only decides *what* they say.
"""
import numpy as np


class AdaptiveChannels:
    """Controller state plus the three channels computed from it.

    ``start(K)`` allocates the state once the factor count is known, ``update``
    advances it by one error observation, and the three readers below report
    what the channels currently ask for.
    """

    def __init__(self, alpha, adaptation_gain, sigma_max, cov_error_alpha,
                 cov_correction_scale, ra_sensitivity, ra_floor, ra_cap):
        self.alpha = alpha
        self.adaptation_gain = adaptation_gain
        self.sigma_max = sigma_max
        self.cov_error_alpha = cov_error_alpha
        self.cov_correction_scale = cov_correction_scale
        self.ra_sensitivity = ra_sensitivity
        self.ra_floor = ra_floor
        self.ra_cap = ra_cap

        self.sigma_hat = None       # (K,) adaptive disturbance estimate
        self.correction = None      # (K,) low-pass filtered correction
        self.error_cov = None       # (K, K) EMA of the error outer product
        self.error_norm_ema = 0.0   # scalar baseline for the RA channel

    def start(self, K: int) -> None:
        """Allocate the factor-space state on the first call (no-op afterwards)."""
        if self.sigma_hat is None:
            self.sigma_hat = np.zeros(K)
            self.correction = np.zeros(K)
            self.error_cov = np.zeros((K, K))

    def update(self, e_factor: np.ndarray) -> None:
        """Advance the adaptation law, the low-pass filter and both error EMAs."""
        self.sigma_hat = np.clip(self.sigma_hat - self.adaptation_gain * e_factor,
                                 -self.sigma_max, self.sigma_max)
        self.correction = (self.alpha * self.correction
                           + (1.0 - self.alpha) * self.sigma_hat)
        self.error_cov = (self.cov_error_alpha * self.error_cov
                          + (1.0 - self.cov_error_alpha) * np.outer(e_factor, e_factor))
        self.error_norm_ema = (self.cov_error_alpha * self.error_norm_ema
                               + (1.0 - self.cov_error_alpha) * float(np.dot(e_factor, e_factor)))

    def mu_correction(self, L_primary: np.ndarray) -> np.ndarray:
        """Return channel: the asset-space term to add to the inner mu."""
        return L_primary @ self.correction

    def cov_corrections(self, L_primary: np.ndarray):
        """Covariance channel: the (error covariance, D_correction) pair.

        The first is the factor-space term ``C = scale * EMA(e e')``, in
        whatever factor space ``L_primary`` belongs to; the caller decides
        whether that space is the risk model's (so ``F += C``) or not (so
        ``Sigma += L C L'``). The second is already asset-space either way.
        """
        C = self.cov_correction_scale * self.error_cov
        D_correction = np.sum((L_primary @ C) * L_primary, axis=1)
        return C, D_correction

    def ra_multiplier(self, e_factor: np.ndarray) -> float:
        """Risk-aversion channel: this step's multiplier on the base RA."""
        ratio = float(np.dot(e_factor, e_factor)) / max(self.error_norm_ema, 1e-12)
        return min(self.ra_cap, max(self.ra_floor, ratio ** self.ra_sensitivity))


def covariance_channel(channels: AdaptiveChannels, L_primary: np.ndarray,
                       is_risk_basis: bool):
    """The covariance channel as the fields ``ReturnEstimate`` declares.

    Returns ``(F_correction, Sigma_correction, D_correction)``. The factor-space
    term ``C`` can be added to the risk model's ``F`` only when the error was
    measured in that same space; otherwise it is stated in asset space as
    ``L C L'``. Exactly one of the first two is ever not None.
    """
    from . import RankKCorrection

    C, D_correction = channels.cov_corrections(L_primary)
    if is_risk_basis:
        return C, None, D_correction
    return None, RankKCorrection(L=L_primary, C=C), D_correction
