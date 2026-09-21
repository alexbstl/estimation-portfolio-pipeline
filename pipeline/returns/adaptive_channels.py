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

All of this state is carried across steps, and the factor space it lives in is
refitted every window, so ``start`` reconciles the two by factor *name* — see
its docstring, and ``basis.AlphaBasis.primary_factor_names``.
"""
import numpy as np
import pandas as pd


def _realign(vec: np.ndarray, old_names: pd.Index, new_names: list) -> np.ndarray:
    """Move a (K,) state vector from ``old_names`` onto ``new_names``, zero-filled."""
    return pd.Series(vec, index=old_names).reindex(new_names).fillna(0.0).to_numpy()


def _realign_matrix(mat: np.ndarray, old_names: pd.Index, new_names: list) -> np.ndarray:
    """Move a (K, K) state matrix from ``old_names`` onto ``new_names``, zero-filled.

    Both axes are the same factor space, so both are reindexed: a new factor
    arrives with a zero row *and* a zero column, i.e. no error covariance with
    anything, which is what "no observations yet" means.
    """
    return (pd.DataFrame(mat, index=old_names, columns=old_names)
            .reindex(index=new_names, columns=new_names).fillna(0.0).to_numpy())


class AdaptiveChannels:
    """Controller state plus the three channels computed from it.

    ``start(factor_names)`` aligns the state to this step's factor space,
    ``update`` advances it by one error observation, and the three readers below
    report what the channels currently ask for.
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

        # The three arrays below are all in the order of ``factor_names``, which
        # is the only thing that says which factor each entry belongs to.
        self.factor_names = None    # (K,) names the state below is keyed on
        self.sigma_hat = None       # (K,) adaptive disturbance estimate
        self.correction = None      # (K,) low-pass filtered correction
        self.error_cov = None       # (K, K) EMA of the error outer product
        self.error_norm_ema = 0.0   # scalar baseline for the RA channel

    def start(self, factor_names) -> None:
        """Align the factor-space state to this step's factor space.

        The first call allocates it. Later calls reindex it onto the current
        window's factor names: a factor this window no longer has is forgotten,
        one it has gained starts from the neutral zero state, and the rest keep
        what they had. When the names are unchanged — every step of a fixed-K
        model such as PCA, which is the usual case — nothing is touched and the
        arrays are the same objects, so the alignment costs nothing and changes
        no number.

        ``error_norm_ema`` is not reindexed: it is one scalar about the size of
        the whole error vector, not a per-factor quantity.
        """
        names = list(factor_names)
        if self.factor_names is None:
            K = len(names)
            self.sigma_hat = np.zeros(K)
            self.correction = np.zeros(K)
            self.error_cov = np.zeros((K, K))
        elif names != self.factor_names:
            old = pd.Index(self.factor_names)
            self.sigma_hat = _realign(self.sigma_hat, old, names)
            self.correction = _realign(self.correction, old, names)
            self.error_cov = _realign_matrix(self.error_cov, old, names)
        self.factor_names = names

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


def forwarded_factor_forecast(base_forecast, channels: AdaptiveChannels, live: bool):
    """The controller's own ``f_hat``: the inner estimator's plus the return channel.

    The caller forms ``mu = base_mu + L_primary @ correction``, so in factor
    space the forecast the optimizer actually acted on is
    ``f_hat_inner + correction`` — same columns, same order. That sum is what
    ``ReturnEstimate.factor_forecast`` promises, so the diagnostics score the
    controller and not the estimator hiding inside it.

    None when the inner estimator does not forecast in factor space at all
    (``bl`` as an inner model), in which case there is no factor forecast to
    correct and none is reported.
    """
    if base_forecast is None:
        return None
    base = np.asarray(base_forecast, dtype=float)
    return base + channels.correction if live else base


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
