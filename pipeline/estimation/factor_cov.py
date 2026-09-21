"""
Factor covariance estimators: F_t (K, K) for one window.

``sample`` and ``macro`` read the window's weekly factor returns. The
time-varying ones (``ewma``, ``ogarch``, ``dcc``) model how factor risk moves
within the window: ``ewma`` still on weekly data, ``ogarch`` and ``dcc`` on the
daily factor returns, where 104 weeks of history becomes roughly 520
observations — enough to fit GARCH-type dynamics on K factors. ``vix`` is the
only one that looks outside the return panel: it scales F by where the VIX sits
relative to the same window — the whole of it by one exponent, or each of the
factor model's two blocks by its own, and optionally with that response bent by
a softplus hinge on either side: convex above a stress knot, concave (steeper)
below a calm one.

``sample`` and everything built on it can additionally shrink a *full* block of
F — its eigenvalues (``ledoit_wolf``, ``eig_shrink``) or, with the variances
left exactly as they are, its correlations: toward the identity by a constant
(``corr_shrink``), or per direction by raising the small eigenvalues of the
block's own correlation matrix (``corr_eig_shrink``). All four are off in the
constructor; the spec turns the middle two on by default.

Every estimator here imposes the factor model's block structure
(``_apply_blocks``). All of them additionally repair a *diagonal-only* block's
variances for columns that switch on and off with the cross-section — which
only a model with dummy exposures, the characteristic model's sub-industry
block, ever has. ``sample``, ``ewma`` and ``vix`` estimate such a column's
variance over the weeks it existed (``apply_live_weeks``); ``ogarch`` and
``dcc`` fit its GARCH on the *days* of those weeks and pool the columns with
too few of them (``apply_live_days``). Both end in the same place: a column
with no history of its own in this window takes the median of its block's
estimable variances rather than a number built out of structural zeros.
"""
from __future__ import annotations

import hashlib
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, Ridge

from ..cache import array_digest
from .base import DAILY_TO_WEEKLY, empirical_weekly_scale, make_registry
from .factor_models import FactorFit
from .garch import fit_garch_single, forecast_next_variance
from .regime import StateConditionalVariances, vix_ratio_at
from .shrinkage import ledoit_wolf_from_returns, nonlinear_eigenvalue_shrinkage


class FactorCovEstimator(ABC):
    def prepare(self, data: dict, cache=None) -> None:
        """Called once before the walk-forward loop.

        ``cache`` is the shared dict-like fit cache (a dict, or
        ``pipeline.cache.DiskCache``) that the GARCH-family estimators memoise
        their per-window fits in; estimators that fit nothing expensive ignore
        it.
        """

    @abstractmethod
    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        """Return F (K, K) for the window ``fit`` describes.

        Estimators that need daily data for dynamics use
        ``fit.daily_factor_returns(train_daily)`` and report a weekly variance;
        how many daily variances that is worth is measured on the window (see
        ``base.empirical_weekly_scale``).
        """

    def meta(self, fit: FactorFit, date) -> dict:
        """What this estimator did to F at this step, for the risk diagnostics.

        ``composite.FactorCovarianceEstimator`` merges it into
        ``CovEstimate.meta`` alongside the factor model's own keys, and
        ``backtest.risk_diagnostics_row`` copies the prefixes it knows into the
        per-step row. Empty here: an estimator whose answer is fully described
        by F itself has nothing to add, and an empty dict keeps its diagnostics
        columns exactly what they were.
        """
        return {}


register_factor_cov, build_factor_cov, list_factor_covs = make_registry("factor covariance estimator")


def _ensure_psd(F: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    F = (F + F.T) / 2
    min_eig = np.linalg.eigvalsh(F).min()
    if min_eig < eps:
        F = F + (eps - min_eig) * np.eye(F.shape[0])
    return F


EIG_SHRINK_METHODS = ("none", "nonlinear")

CORR_EIG_SHRINK_METHODS = ("none", "nonlinear")


def shrink_block_eigenvalues(S: np.ndarray, T: int) -> tuple:
    """Nonlinear eigenvalue shrinkage of one full block of F, leading value kept.

    ``S`` is a block's sample covariance and ``T`` the number of weekly
    observations it was computed from; the returned pair is the shrunk block
    and the ``(K,)`` vector of ratios ``lam_tilde / lam``, ordered by
    *descending* eigenvalue so that entry 0 is the leading direction.

    **What it does.** Eigendecompose ``S = V diag(lam) V'``, replace the
    eigenvalues, and put it back together as ``V diag(lam_tilde) V'``. The
    eigenvectors are untouched — this is a statement about how much variance
    each direction of the block carries, not about which directions there are.
    PSD-ness comes for free: the shrunk eigenvalues of
    ``nonlinear_eigenvalue_shrinkage`` are positive whenever the sample ones
    are, being ``lam_i`` over a sum of two squares.

    **The leading eigenvalue is kept exactly.** ``lam_1`` is the market
    direction of the named block, and it is the one direction of F the
    diagnostics say is already calibrated (a per-bucket bias of 0.99 in
    stress, against 1.36 on the bottom-ten directions). It is also the
    direction that other corrections in the pipeline are aimed at — the
    k-frame's James-Stein shrinkage of the leading vector, the dispersion-bias
    literature generally — so leaving it to them keeps the two from competing
    over the same number. Everything here is about the *bulk*: the 17
    directions whose sample eigenvalues are spread by estimation noise and
    which a minimum-variance optimizer deliberately loads on.

    **Why the spike is removed before the bulk is estimated.** The kernel
    density in ``nonlinear_eigenvalue_shrinkage`` is an estimate of the
    limiting spectral distribution, and a spike an order of magnitude clear of
    everything else is not part of it: left in, it contributes a bandwidth
    ``h lam_1`` so wide that it smears mass across the whole bulk, and it
    raises the concentration ratio the oracle formula is evaluated at. So the
    sub-spectrum ``lam_2 ... lam_K`` is shrunk on its own, at
    ``q = (K - 1) / (T - 1)`` — one fewer variable because one was removed, and
    ``T - 1`` because ``np.cov`` demeans the window, so that is the degrees of
    freedom the block was actually estimated with.

    **The trace is not preserved**, deliberately; see
    ``nonlinear_eigenvalue_shrinkage``. On the real named block it rises by
    about half a percent, the bottom of the spectrum being raised by more than
    the top is lowered.

    A block too small to have a bulk (``K < 3``) is returned unchanged with
    ratios of 1, as is one whose sub-spectrum is not strictly positive.
    """
    S = np.atleast_2d(S)
    K = S.shape[0]
    lam, V = np.linalg.eigh(S)                     # ascending
    if K < 3:
        return S, np.ones(K)
    shrunk = lam.copy()
    shrunk[:-1] = nonlinear_eigenvalue_shrinkage(lam[:-1], T - 1)
    ratios = np.where(lam > 0, shrunk / np.where(lam > 0, lam, 1.0), 1.0)
    return (V * shrunk) @ V.T, ratios[::-1]


def shrink_block_correlation_eigenvalues(S: np.ndarray, T: int,
                                         exempt_leading: bool = True) -> tuple:
    """Nonlinear eigenvalue shrinkage of one full block's *correlation* matrix.

    ``S`` is a block's covariance and ``T`` the number of weekly observations
    behind it; the returned pair is the block with its correlations rebuilt and
    the ``(K,)`` vector of ratios ``lam_tilde / lam`` of **R's** spectrum,
    ordered by descending eigenvalue.

    **Why the correlation matrix and not the covariance.**
    ``shrink_block_eigenvalues`` above shrinks the spectrum of the block's
    *covariance* F. That spectrum is dominated by scale: the market factor's
    variance is an order of magnitude larger than a style's, so F's leading
    eigenvalue is essentially "the market is big" and its small eigenvalues are
    the low-variance factors, wherever they point. The direction a
    minimum-variance book is actually exposed to is not a low-variance factor
    but a low-*correlation-residual* combination: it holds one unit of market
    and a basket of sector and style tilts against it, and what it is betting
    on is that the combination nearly cancels. A near-arbitrage combination
    like that is a small eigenvalue of the block's **correlation** matrix R,
    which is scale-free and says only how much of each direction is left once
    the factors' own sizes are divided out. The measured symptom is exactly
    there: the predicted market-vs-tilt cancellation is -0.68 of the two gross
    legs against a realized -0.53, so the model thinks that combination is
    quieter than it is.

    **What it does.** ``R = D^-1/2 S D^-1/2`` with ``D = diag(diag(S))``;
    eigendecompose ``R = V diag(lam) V'``; replace ``lam`` by the Ledoit-Wolf
    (2020) analytical nonlinear shrinkage of it (``nonlinear_eigenvalue_
    shrinkage``, the same routine the covariance version uses, at the same
    degrees of freedom ``T - 1`` — the block came from ``np.cov``, which
    demeans, so that is what it was estimated with, and the concentration ratio
    the oracle is evaluated at is the number of shrunk eigenvalues over
    ``T - 1``); renormalise; recombine with the block's own standard
    deviations. Every *variance* is therefore exactly what it was, as under
    ``shrink_block_correlations``, and only the correlations move.

    **Why the renormalisation.** ``V diag(lam_tilde) V'`` is symmetric and PSD
    but its diagonal is no longer 1: nonlinear shrinkage raises the small
    eigenvalues and lowers the large ones, and each diagonal entry
    ``sum_j V_ij^2 lam_tilde_j`` is a different convex mixture of them, so the
    entries move by different amounts. A matrix with a diagonal that is not 1
    is not a correlation matrix, and rebuilding ``diag(sd) R_tilde diag(sd)``
    from it would change the block's variances — the one thing this correction
    is not about. So ``R_tilde`` is put back on the unit diagonal,
    ``D_t^-1/2 R_tilde D_t^-1/2`` with ``D_t = diag(diag(R_tilde))``, which is
    a diagonal congruence and therefore keeps PSD-ness, before the standard
    deviations go back on.

    **The leading eigenvalue, and why exempting it is the default.**
    ``exempt_leading`` keeps ``lam_1`` of R at its sample value and shrinks
    ``lam_2 ... lam_K`` only, exactly as ``shrink_block_eigenvalues`` does for
    F. R's leading eigenvalue is the block's *average co-movement* — the
    all-factors-together direction, which for the named block is the market and
    what moves with it — and it is the one direction the per-bucket diagnostics
    say is already calibrated (the market factor's stress bias is 0.99). It is
    also, as for F, the direction the k-frame's James-Stein step and the
    dispersion-bias literature are aimed at, so leaving it alone keeps two
    corrections from competing over one number. And it is the same argument
    the kernel density makes: a spike well clear of the bulk is not part of the
    limiting spectral distribution the oracle formula assumes, and left in it
    widens the bandwidth ``h lam_1`` enough to smear mass across everything
    else. ``exempt_leading=False`` shrinks the whole spectrum, which is scored
    but not adopted.

    **Guards.** A block too small to have a bulk (``K < 3``) is returned
    unchanged with ratios of 1, as is one with a non-positive variance (a
    factor with no history in this window has no correlation to shrink and
    dividing by its zero standard deviation would produce NaNs) and one whose
    shrunk sub-spectrum is not strictly positive.

    This is an **instrument, off by default** (``factor_cov.corr_eig_shrink``).
    Per-eigendirection shrinkage on a K = 18 block estimated from T = 104
    weeks is a lot of freedom for the amount of data behind it; see the README
    for what it was measured to do and what it was measured to cost.
    """
    S = np.atleast_2d(np.asarray(S, dtype=float))
    K = S.shape[0]
    if K < 3:
        return S, np.ones(K)
    var = np.diag(S)
    if not np.all(var > 0):
        return S, np.ones(K)
    sd = np.sqrt(var)
    R = S / np.outer(sd, sd)

    lam, V = np.linalg.eigh(R)                     # ascending
    shrunk = lam.copy()
    body = slice(0, K - 1) if exempt_leading else slice(0, K)
    shrunk[body] = nonlinear_eigenvalue_shrinkage(lam[body], T - 1)
    if not np.all(shrunk > 0):
        return S, np.ones(K)
    ratios = np.where(lam > 0, shrunk / np.where(lam > 0, lam, 1.0), 1.0)

    R_tilde = (V * shrunk) @ V.T
    d = np.sqrt(np.diag(R_tilde))
    if not np.all(d > 0):
        return S, np.ones(K)
    R_tilde = R_tilde / np.outer(d, d)
    return np.outer(sd, sd) * R_tilde, ratios[::-1]


def shrink_block_correlations(S: np.ndarray, delta: float) -> np.ndarray:
    """Shrink one full block's *correlations* toward identity, variances kept.

        F_block = diag(sd) [ (1 - delta) R + delta I ] diag(sd)

    with ``sd`` the block's standard deviations and ``R`` its correlation
    matrix. Because ``diag(sd) R diag(sd)`` is ``S`` itself and
    ``diag(sd) I diag(sd)`` is ``diag(diag(S))``, that is the same matrix as

        (1 - delta) S + delta diag(diag(S))

    which is how it is computed here: no division by a standard deviation, so a
    column whose variance is zero (a factor with no history in this window)
    passes through instead of producing a NaN correlation. Every *variance* is
    exactly what it was — the diagonal entry is ``(1 - delta) S_ii + delta
    S_ii`` — and only the off-diagonals are scaled, each by the same
    ``1 - delta``.

    **PSD comes for free.** The result is a convex combination of two PSD
    matrices: the block's own covariance and its diagonal. So does the block
    structure: an entry that was zero because the factor model said so is still
    zero, and ``delta = 1`` leaves a diagonal block.

    **Why a constant delta, and why one for every full block.** The measurement
    behind it (scratchpad ``corr_regime.py`` / ``corr_blend.py``, 2026-09-20) is
    that the named block's correlations are too strong by roughly the same
    factor in every VIX bucket and in both calendar halves — the market-vs-tilt
    hedge correlation minimum-variance actually holds is predicted at about
    -0.86 and realized at about -0.65 throughout — so the error is a *level*
    error in the correlations and not a regime one, and a single number is the
    whole of what the data asks for. It is deliberately not per block either:
    under the default characteristic model there is exactly one full block (the
    18 x 18 market + sectors + styles), the sub-industries and the residual PCs
    being diagonal-only, so a per-block dial would have one setting and one
    unreachable one.
    """
    if delta == 0.0:
        return S
    S = np.atleast_2d(S)
    return (1.0 - delta) * S + delta * np.diag(np.diag(S))


@register_factor_cov("sample")
class SampleFactorCov(FactorCovEstimator):
    """Sample covariance of the window's factor returns.

    Honours the factor model's block structure (blocks are kept uncorrelated,
    diagonal-only blocks keep only their variances — the residual PCA factors
    of a hybrid, and the characteristic model's sub-industry block under
    ``factor_cov.industry_cov: diagonal``), and a diagonal-only block's
    variances are estimated over the weeks each of its columns was *live*
    rather than over the whole window (``apply_live_weeks``), which matters
    only for a model whose dummy columns switch on and off.

    **Two optional shrinkages of a full block, and only of a full block.** A
    diagonal-only block is diagonal by construction and shrinking it would
    invent correlations the factor model says are not there; shrinking across
    blocks would do the same between blocks. So both act inside each full block
    — under the default characteristic model that is the 18 x 18 market +
    sectors + styles block, the sub-industries and the residual PCs being
    diagonal-only.

    ``ledoit_wolf`` is the linear shrinkage toward a scaled identity: every
    eigenvalue moved the same fraction of the way toward the grand mean.
    ``eig_shrink: "nonlinear"`` is the Ledoit-Wolf (2020) nonlinear one:
    the eigenvectors are kept and each eigenvalue is replaced by its own
    asymptotically optimal value, which raises the small ones and barely moves
    the well-separated large ones (``shrink_block_eigenvalues``, which also
    keeps ``lam_1`` exactly). They answer the same question in incompatible
    ways and asking for both is an error rather than a composition.

    **``corr_shrink`` is a third, and a different question.** Both of the above
    are statements about the block's *eigenvalues*, which is to say about how
    much variance each direction carries. ``corr_shrink`` leaves every variance
    alone and weakens the *correlations*, pulling the block's correlation
    matrix a constant fraction ``delta`` of the way toward the identity
    (``shrink_block_correlations``). It composes with ``eig_shrink`` — they
    move different things, and the eigenvalue step runs first, so the
    correlations that are shrunk are the shrunk block's — but not with
    ``ledoit_wolf``, whose additive lift toward ``mu I`` is itself mostly a
    correlation shrinkage with the variances moved as a side effect; asking for
    both is an error for the same reason as above.

    **``corr_eig_shrink`` is the per-direction version of that third one, and
    an instrument rather than a default.** ``corr_shrink`` raises every small
    eigenvalue of the block's correlation matrix R by the same constant
    ``delta``. ``corr_eig_shrink: "nonlinear"`` instead applies the same
    Ledoit-Wolf (2020) nonlinear shrinkage to R's own spectrum, so that a
    direction is lifted by as much as the sample spectrum says its eigenvalue
    is noise-depressed and no more (``shrink_block_correlation_eigenvalues``,
    which keeps R's leading eigenvalue under ``corr_eig_exempt_leading``, puts
    R back on the unit diagonal afterwards and leaves every variance exactly as
    it was). It composes with both of the others — the covariance eigenvalues
    first, then R's, then the constant delta — and is refused with
    ``ledoit_wolf`` for the same reason ``corr_shrink`` is. It is **off by
    default**: 18 directions fitted from 104 weeks is a great deal of freedom
    for the data behind it, which is what the overfitting checks in the README
    are for.
    """

    def __init__(self, ledoit_wolf: bool = False, lw_alpha: Optional[float] = None,
                 eig_shrink: str = "none", corr_shrink: float = 0.0,
                 corr_eig_shrink: str = "none",
                 corr_eig_exempt_leading: bool = True):
        if eig_shrink not in EIG_SHRINK_METHODS:
            raise ValueError(f"factor_cov.eig_shrink must be one of "
                             f"{list(EIG_SHRINK_METHODS)}, got {eig_shrink!r}")
        if corr_eig_shrink not in CORR_EIG_SHRINK_METHODS:
            raise ValueError(f"factor_cov.corr_eig_shrink must be one of "
                             f"{list(CORR_EIG_SHRINK_METHODS)}, got "
                             f"{corr_eig_shrink!r}")
        if ledoit_wolf and eig_shrink != "none":
            raise ValueError(
                "factor_cov: ledoit_wolf and eig_shrink are two different "
                "shrinkages of the same full block — linear (every eigenvalue "
                "moved toward the grand mean by one intensity) against "
                "nonlinear (each eigenvalue replaced by its own optimal "
                "value). Composing them would shrink twice with no theory for "
                "the pair; set exactly one.")
        corr_shrink = float(corr_shrink)
        if not 0.0 <= corr_shrink <= 1.0:
            raise ValueError(f"factor_cov.corr_shrink is the fraction of the "
                             f"way a full block's correlation matrix is pulled "
                             f"toward the identity, so it must lie in [0, 1]; "
                             f"got {corr_shrink}")
        if ledoit_wolf and corr_shrink:
            raise ValueError(
                "factor_cov: ledoit_wolf and corr_shrink both weaken a full "
                "block's correlations — linear shrinkage toward mu I does it "
                "by adding a multiple of the identity, which moves the "
                "variances too, while corr_shrink does it with the variances "
                "held fixed. Composing them would shrink the correlations "
                "twice; set exactly one.")
        if ledoit_wolf and corr_eig_shrink != "none":
            raise ValueError(
                "factor_cov: ledoit_wolf and corr_eig_shrink both weaken a "
                "full block's correlations — linear shrinkage toward mu I by "
                "adding a multiple of the identity (which moves the variances "
                "with them), against raising the correlation matrix's own "
                "small eigenvalues with the variances held fixed. Composing "
                "them would shrink the correlations twice; set exactly one.")
        self.ledoit_wolf = ledoit_wolf
        self.lw_alpha = lw_alpha
        self.eig_shrink = eig_shrink
        self.corr_shrink = corr_shrink
        self.corr_eig_shrink = corr_eig_shrink
        self.corr_eig_exempt_leading = bool(corr_eig_exempt_leading)

    def _full_block(self, fr_block: np.ndarray) -> np.ndarray:
        """The covariance of one *full* block, with whatever shrinkage is on.

        ``fr_block`` is the block's (T, k) slice of the window's factor
        returns. The order is eigenvalues first, correlations second: the
        eigenvalue step is a statement about the sample spectrum of the block
        and wants the sample block, and the correlation step is a statement
        about the matrix that is going to be used. With every option off this
        is exactly ``np.cov``, which is what makes the default path
        bit-identical to the pre-option one.
        """
        if self.ledoit_wolf:
            return ledoit_wolf_from_returns(fr_block, alpha=self.lw_alpha)[0]
        return self._shrink_full_block(np.atleast_2d(np.cov(fr_block.T)),
                                       len(fr_block))

    @property
    def shrinks_full_blocks(self) -> bool:
        """Whether any full-block shrinkage is on at all.

        The guard that keeps every default path exactly what it was: with all
        four off there is nothing to apply and the base covariance is returned
        untouched rather than rebuilt block by block.
        """
        return bool(self.ledoit_wolf or self.eig_shrink != "none"
                    or self.corr_eig_shrink != "none" or self.corr_shrink)

    def _shrink_full_block(self, S: np.ndarray, T: int) -> np.ndarray:
        """The three shrinkages that act on a finished block covariance.

        ``T`` is the number of weekly observations the block was estimated
        from, which the two eigenvalue steps need and the constant correlation
        step does not. Kept apart from ``_full_block`` because Ledoit-Wolf's
        linear shrinkage needs the *returns* rather than their covariance, so
        it can only run where they are available.

        **The order, and why it is this one.** ``eig_shrink`` first: it is a
        statement about the sample spectrum of the *covariance* and wants the
        block as the window measured it. Then ``corr_eig_shrink``, which is a
        statement about the spectrum of the *correlation* matrix — it reads the
        correlations of whatever it is handed, so running it after the
        covariance step means it corrects the correlations that are actually
        going to be used rather than a matrix that no longer exists. Then the
        constant ``corr_shrink`` delta, which is the same correction with the
        per-direction structure taken out: applying a uniform lift to R's small
        eigenvalues after a per-direction one is composition (the two add on
        the small directions and the delta alone acts on the large ones),
        where the reverse order would have the per-direction step re-reading a
        spectrum the delta had already flattened and shrinking it a second
        time. All three compose, and each is off by default except
        ``corr_shrink``.
        """
        if self.eig_shrink == "nonlinear":
            S = shrink_block_eigenvalues(S, T)[0]
        if self.corr_eig_shrink == "nonlinear":
            S = shrink_block_correlation_eigenvalues(
                S, T, self.corr_eig_exempt_leading)[0]
        return shrink_block_correlations(S, self.corr_shrink)

    def shrink_built_blocks(self, F: np.ndarray, fit: FactorFit) -> np.ndarray:
        """Apply the full-block shrinkages to an F that was built some other way.

        ``_full_block`` shrinks as it builds, which is what the sample path
        does; an F assembled elsewhere — the EWMA base ``vix`` uses when
        ``half_life`` is set — needs the same treatment applied afterwards, to
        the same blocks. Diagonal-only blocks are skipped (they have no
        correlations and no bulk spectrum to speak of) and so is everything
        between blocks, exactly as on the sample path. Returns ``F`` itself
        when no shrinkage is on, so the default path is untouched bit for bit.
        """
        if not self.shrinks_full_blocks:
            return F
        T = len(fit.factor_returns)
        F = F.copy()
        for sl, diagonal_only in (fit.blocks or [(slice(None), False)]):
            if diagonal_only:
                continue
            F[sl, sl] = self._shrink_full_block(np.atleast_2d(F[sl, sl]), T)
        return F

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        fr = fit.factor_returns.values
        K = fr.shape[1]
        if fit.blocks:
            F = np.zeros((K, K))
            for sl, diagonal_only in fit.blocks:
                if diagonal_only:
                    F[sl, sl] = np.diag(np.diag(np.atleast_2d(np.cov(fr[:, sl].T))))
                else:
                    F[sl, sl] = self._full_block(fr[:, sl])
            return _ensure_psd(apply_live_weeks(F, fit))
        # No blocks (plain PCA): the whole of F is the one full block.
        return self._full_block(fr)

    def meta(self, fit: FactorFit, date) -> dict:
        """What the shrinkages did to the full block, per step.

        Empty unless one of them is on, so every other setting keeps exactly
        the diagnostics columns it had. The block reported is the *first full
        block with more than one column* — the named characteristic block under
        every model the options were built for, and the only full block any of
        them has. ``eig_ratio_j`` is direction j's ``lam_tilde / lam`` counting
        from the largest, so ``eig_ratio_1`` is the leading direction and is
        1.0 by construction. ``corr_shrink`` is the constant delta the block's
        correlations were pulled toward the identity by — a setting rather than
        a measurement, but it is what tells a saved run apart from the default
        one, and it costs one column.

        ``corr_eig_ratio_j`` is the same per-direction report for
        ``corr_eig_shrink``, and about the *correlation* matrix's spectrum
        rather than the covariance's: direction j's ``lam_tilde / lam`` of R,
        counting from the largest, so ``corr_eig_ratio_1`` is 1.0 whenever the
        leading direction is exempt. The ratios are measured on the block as
        ``_shrink_full_block`` sees it -- after the covariance eigenvalue step,
        when that is on as well -- so the two reports read in the order the
        corrections are applied.
        """
        meta = {}
        if self.corr_shrink:
            meta["corr_shrink"] = float(self.corr_shrink)
        if self.eig_shrink == "none" and self.corr_eig_shrink == "none":
            return meta
        fr = fit.factor_returns.values
        blocks = [sl for sl, diagonal_only in (fit.blocks or [])
                  if not diagonal_only and len(range(*sl.indices(fr.shape[1]))) > 1]
        block = blocks[0] if blocks else slice(0, fr.shape[1])
        S, T = np.atleast_2d(np.cov(fr[:, block].T)), len(fr)
        if self.eig_shrink == "nonlinear":
            S, ratios = shrink_block_eigenvalues(S, T)
            meta["eig_shrink_min_ratio"] = float(ratios.min())
            meta["eig_shrink_max_ratio"] = float(ratios.max())
            meta.update({f"eig_ratio_{j + 1}": float(r)
                         for j, r in enumerate(ratios)})
        if self.corr_eig_shrink == "nonlinear":
            ratios = shrink_block_correlation_eigenvalues(
                S, T, self.corr_eig_exempt_leading)[1]
            meta["corr_eig_min_ratio"] = float(ratios.min())
            meta["corr_eig_max_ratio"] = float(ratios.max())
            meta.update({f"corr_eig_ratio_{j + 1}": float(r)
                         for j, r in enumerate(ratios)})
        return meta


# ---------------------------------------------------------------------------
# Macro-conditioned factor variances
# ---------------------------------------------------------------------------

def macro_weekly_diffs(macro: pd.DataFrame) -> pd.DataFrame:
    """Weekly (W-FRI) first differences of the macro panel, prefixed ``macro_``."""
    mw = (
        macro
        .astype(float)
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
        .ffill()
        .diff()
        .dropna(how="all")
    )
    mw.columns = [f"macro_{c}" for c in mw.columns]
    return mw


def fit_macro_factor_var(factor_returns: pd.DataFrame, macro: pd.DataFrame,
                         rolling_window: int = 63, n_factors: Optional[int] = None,
                         ridge_alpha: float = 0.0) -> Optional[pd.DataFrame]:
    """Regress rolling factor variances on weekly macro diffs. Returns betas (per PC) or None."""
    macro_weekly = macro_weekly_diffs(macro.dropna(how="all"))
    common_idx = factor_returns.index.intersection(macro_weekly.index)
    factor_aligned = factor_returns.loc[common_idx]
    macro_aligned = macro_weekly.loc[common_idx]
    if n_factors is not None:
        factor_aligned = factor_aligned.iloc[:, :n_factors]

    pc_vars = factor_aligned.rolling(rolling_window).var().dropna()
    macro_reg = macro_aligned.loc[pc_vars.index]
    if len(macro_reg) < 10:
        return None

    betas = {}
    for pc in pc_vars.columns:
        reg = Ridge(alpha=ridge_alpha, fit_intercept=True) if ridge_alpha > 0 else LinearRegression()
        reg.fit(macro_reg.values, pc_vars[pc].values)
        betas[pc] = dict(zip(macro_reg.columns, reg.coef_))
        betas[pc]["intercept"] = reg.intercept_
    return pd.DataFrame(betas).T


def predict_factor_cov(F_static: np.ndarray, betas: pd.DataFrame, macro_t: pd.Series) -> np.ndarray:
    """Rescale the leading factor variances by their macro prediction, keeping correlations."""
    K = F_static.shape[0]
    d_static = np.sqrt(np.maximum(np.diag(F_static), 1e-12))
    corr = F_static / np.outer(d_static, d_static)
    predicted_vars = d_static ** 2

    macro_cols = [c for c in betas.columns if c != "intercept"]
    for k in range(min(K, len(betas))):
        row = betas.iloc[k]
        pred = row["intercept"]
        for col in macro_cols:
            if col in macro_t.index:
                pred += row[col] * macro_t[col]
        predicted_vars[k] = max(pred, 1e-8)

    d_pred = np.sqrt(predicted_vars)
    return _ensure_psd(np.outer(d_pred, d_pred) * corr)


@register_factor_cov("macro")
class MacroConditionedFactorCov(SampleFactorCov):
    """Sample F with leading variances conditioned on weekly macro changes."""

    def __init__(self, window: int = 63, n_factors: Optional[int] = None,
                 ridge_alpha: float = 0.0, ledoit_wolf: bool = False,
                 lw_alpha: Optional[float] = None, eig_shrink: str = "none"):
        super().__init__(ledoit_wolf=ledoit_wolf, lw_alpha=lw_alpha,
                         eig_shrink=eig_shrink)
        self.window = window
        self.n_factors = n_factors
        self.ridge_alpha = ridge_alpha
        self._macro = None
        self._macro_diffs = None

    def prepare(self, data: dict, cache=None) -> None:
        macro = data.get("macro")
        if macro is None or macro.empty:
            raise ValueError("factor_cov.method='macro' requires macro data")
        self._macro = macro
        self._macro_diffs = macro_weekly_diffs(macro)

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        F_static = super().estimate(fit, date)
        betas = fit_macro_factor_var(
            fit.factor_returns, self._macro.loc[:date],
            rolling_window=self.window, n_factors=self.n_factors,
            ridge_alpha=self.ridge_alpha,
        )
        if betas is None or date not in self._macro_diffs.index:
            return F_static
        return predict_factor_cov(F_static, betas, self._macro_diffs.loc[date])


# ---------------------------------------------------------------------------
# Time-varying F: shared helpers
# ---------------------------------------------------------------------------

VAR_FLOOR = 1e-12

# The decay ``ewma``/``ogarch``/``dcc`` use when the spec leaves ``half_life``
# unset. ``vix`` reads the same field but has no such default: unset there means
# no decay at all, i.e. the plain sample F.
DEFAULT_HALF_LIFE = 26


def _apply_blocks(F: np.ndarray, blocks) -> np.ndarray:
    """Zero everything outside the factor model's blocks.

    ``blocks`` is the ``(slice, diagonal_only)`` list a factor model may report
    (the FWL model does): factors in different blocks are uncorrelated by
    construction, and a diagonal-only block keeps just its variances. No blocks
    means no structure to impose.
    """
    if not blocks:
        return F
    out = np.zeros_like(F)
    for sl, diagonal_only in blocks:
        block = F[sl, sl]
        out[sl, sl] = np.diag(np.diag(block)) if diagonal_only else block
    return out


def ewma_weights(T: int, half_life: int) -> np.ndarray:
    """(T,) exponential weights that halve every ``half_life`` steps back from the end."""
    return 0.5 ** ((T - 1 - np.arange(T)) / float(half_life))


def ewma_cov(returns, half_life: int) -> np.ndarray:
    """Exponentially weighted covariance of (T, K) returns about their weighted mean.

        F = Σ_t w_t f_t f_t' / Σ_t w_t,   w_t = 0.5 ** ((T - 1 - t) / half_life)

    so the weight halves every ``half_life`` observations going back from the
    end of the window.
    """
    X = np.asarray(returns, dtype=float)
    w = ewma_weights(len(X), half_life)
    X = X - np.average(X, axis=0, weights=w)
    return (X * w[:, None]).T @ X / w.sum()


# ---------------------------------------------------------------------------
# Factors that switch on and off: variances over the weeks they existed
# ---------------------------------------------------------------------------

# Live weeks a column needs before its own variance is used rather than the
# block's. Half a year, the trailing sample the rest of the pipeline uses for a
# weekly variance (``characteristics``' volatility style, the regression
# weights). See ``live_variances`` for why the exact number matters little.
MIN_LIVE_WEEKS = 26

# The same threshold in *days*, for the GARCH bases, which fit on the daily
# factor returns: the days of ``MIN_LIVE_WEEKS`` live weeks. It is also the
# tighter of the two constraints, ``garch.fit_garch_single`` needing 100
# observations before it will fit anything at all, so a column that clears this
# clears that.
MIN_LIVE_DAYS = int(MIN_LIVE_WEEKS * DAILY_TO_WEEKLY)


def _ewma_base(fit: FactorFit, half_life: int) -> np.ndarray:
    """The EWMA covariance of a window's factor returns, with the model's shape imposed.

    Shared by ``ewma`` and by ``vix``'s ``half_life`` path, which are the same
    estimate before the VIX multiplier: the exponentially weighted covariance,
    zeroed outside the blocks, and with each diagonal-only block's variances
    re-estimated over its live weeks at the same half-life.
    """
    F = _apply_blocks(ewma_cov(fit.factor_returns.values, half_life), fit.blocks)
    return apply_live_weeks(F, fit, half_life)


def live_variances(fr: np.ndarray, live: np.ndarray,
                   half_life: Optional[int] = None,
                   min_weeks: int = MIN_LIVE_WEEKS) -> np.ndarray:
    """(k,) variance of each column of ``fr`` over the weeks it was *live*.

    A factor model with dummy exposures has columns that switch on and off with
    the cross-section: the characteristic model's sub-industry dummies drop
    below ``industry_min_members`` at some dates and its sector dummies can
    empty out. At such a week the column of X is all zero, there is no
    coefficient to estimate, and the reported factor return is a structural
    zero — not a week in which the factor happened not to move.

    The sample variance of that padded series is therefore not the variance of
    the factor. With T_live of T weeks live and the dead weeks contributing
    exactly 0, the padded estimate is roughly ``(T_live / T)`` times the live
    one: too small when the factor exists at the window end (the forecast is
    diluted by weeks it did not exist), and meaningless when it does not. On
    the real universe that took ``Factor Bias Max`` from 1.12 to 15.3.

    So a column with enough live weeks is estimated on its own:

        F_jj = var({f_tj : column j live at t}),  ddof = 1

    with, on the EWMA path, the window's own weights restricted to those weeks
    and renormalized — so the decay is still measured from the end of the
    window rather than from the end of the column's own live subsequence:

        F_jj = Σ_{t live} w_t (f_tj - mu_j)^2 / Σ_{t live} w_t,
        mu_j = Σ_{t live} w_t f_tj / Σ_{t live} w_t.

    **And a column with too few is pooled**, because "estimate it on its live
    weeks" is only an answer when there are some. Measured on the real
    universe, a sub-industry column's live count over a 104-week window is
    sharply bimodal — about 30% of the (window, column) pairs are dead in every
    one of the 104 weeks and most of the rest are live in all of them — but the
    handful in between are where the damage is: a column live in *one* week has
    a variance of exactly nothing, and the padded estimate that would stand in
    for it is ~1e-8 against a block median of ~1e-4, a forecast three orders of
    magnitude too small on a factor the optimizer is free to load up on. Below
    ``min_weeks`` live weeks the column therefore takes the **median of the
    block's estimable variances** instead of its own: a sub-industry factor is
    by construction a deviation from its sector, so the other sub-industries of
    the same window are the right reference class for one that has no history
    of its own here, and the median is robust to the block's own spread.
    ``min_weeks`` is half a year, the same trailing sample the pipeline uses
    elsewhere for a weekly variance; the bimodality means the exact number
    changes almost nothing (2 vs 26 moves 0.8% of the pairs).

    If *no* column of the block clears ``min_weeks`` there is nothing to pool
    toward: every entry comes back NaN and the caller leaves whatever the base
    estimator produced in place.
    """
    fr = np.asarray(fr, dtype=float)
    live = np.asarray(live, dtype=bool)
    w_full = None if half_life is None else ewma_weights(len(fr), half_life)

    out = np.full(fr.shape[1], np.nan)
    for j in range(fr.shape[1]):
        rows = np.flatnonzero(live[:, j])
        if len(rows) < max(2, min_weeks):
            continue
        x = fr[rows, j]
        if w_full is None:
            out[j] = np.var(x, ddof=1)
        else:
            w = w_full[rows]
            out[j] = np.average((x - np.average(x, weights=w)) ** 2, weights=w)

    too_few = np.isnan(out)
    if too_few.any() and not too_few.all():
        out[too_few] = np.median(out[~too_few])
    return out


def apply_live_weeks(F: np.ndarray, fit: FactorFit,
                     half_life: Optional[int] = None) -> np.ndarray:
    """Re-estimate each *diagonal-only* block's variances over its live weeks.

    A correction pass on a finished F, run after ``_apply_blocks`` has imposed
    the shape. It touches nothing unless the factor model reports a live mask
    *and* some column of a diagonal-only block has a dead week
    (``FactorFit.live_block`` returns None otherwise), so every model whose
    columns are always live — every PCA-family fit, and the characteristic
    model with its dummy blocks off — takes exactly the code path it had, bit
    for bit.

    A column with too few live weeks to have a variance of its own takes the
    block's median instead (``live_variances``); one in a block where nothing
    is estimable keeps whatever the base estimator produced.

    **Only diagonal-only blocks.** Those are the blocks whose entries are
    variances and nothing else, so a per-column estimate over a per-column set
    of weeks is a well-defined matrix. A *full* block's columns can be dead too
    — an empty sector column is all-zero at that date like any other dummy —
    but there the entries are covariances, and estimating each pair on the
    weeks both of its factors were live is a pairwise-complete covariance,
    which need not be positive semi-definite and would have to be repaired by
    something that then decides what the correlations are. That is a bigger
    statement than this artefact justifies: the sector columns of a real
    universe are live in essentially every week, and the block that motivated
    this — the sub-industries — is diagonal by default for exactly the reason
    that its 1485 covariances are not estimable from 104 weeks anyway. So a
    dead column of a full block is left as it is, and documented here.
    """
    for sl, diagonal_only in (fit.blocks or []):
        live = fit.live_block(sl)
        if not diagonal_only or live is None:
            continue
        variances = live_variances(fit.factor_returns.values[:, sl], live, half_life)
        unestimable = np.isnan(variances)          # fewer than two live weeks
        F[sl, sl] = np.diag(np.where(unestimable, np.diag(F[sl, sl]), variances))
    return F


def apply_live_days(var: np.ndarray, fit: FactorFit,
                    usable: np.ndarray) -> np.ndarray:
    """Pool a *diagonal-only* block's unusable columns to the block median.

    The GARCH twin of ``apply_live_weeks``, and the same statistical decision
    reached by a different route. There the repair is "estimate the variance
    over the weeks the column existed"; here the GARCH has already been fitted
    on the days the column existed (``fit_factor_garch`` with the mask
    ``FactorFit.live_days``), and what is left is the columns for which even
    that is not an answer:

    * fewer than ``MIN_LIVE_DAYS`` live days, so no fit was attempted;
    * a fit that was attempted and did not converge;
    * a column **dead at the window end** (``FactorFit.live_now`` False). Its
      forecast is meaningless whatever the fit says — F is a prediction about
      the factors the model holds at T, and this one does not exist there — but
      it must not be a structural zero either, which is exactly what it was:
      an all-dead column's daily factor returns are 502 exact zeros, the GARCH
      variance comes back at the ``_ensure_psd`` floor of 1e-8, and the risk
      diagnostics scored a real squared factor return against it for the weeks
      the column happened to come back alive.

    ``usable`` is the (K,) mask of columns that are none of those
    (``usable_columns``). Each such block's unusable columns take the **median
    of the block's usable variances** — the same reference class and the same
    argument as ``live_variances``: a sub-industry factor is a deviation from
    its sector, so the other sub-industries of this window are what a column
    with no history of its own here should look like.

    Only diagonal-only blocks, and only blocks that actually have a dead week
    (``FactorFit.live_block``). A *full* block's dead columns are left exactly
    as they are, for the reason spelled out in ``apply_live_weeks``: its
    entries are covariances, and repairing one column of them is a statement
    about correlations that this artefact does not justify. A block with no
    usable column at all has nothing to pool toward and is left alone.

    Returns a new array; ``var`` is not modified.
    """
    out = np.array(var, dtype=float, copy=True)
    for sl, diagonal_only in (fit.blocks or []):
        if not diagonal_only or fit.live_block(sl) is None:
            continue
        good = usable[sl]
        if not good.any():
            continue
        out[sl] = np.where(good, out[sl], np.median(out[sl][good]))
    return out


def usable_columns(fit: FactorFit, fits: "FactorGarchFits") -> np.ndarray:
    """(K,) bool — columns whose GARCH forecast is a forecast, not an artefact.

    False where the fit did not converge, where there were too few live days
    for one to be attempted, and where the column is dead at the window end.
    All True for a fit whose columns never switch off, which is every factor
    model but the characteristic one with its dummy blocks on — so the pooling
    above and the DCC column selection below are no-ops there.
    """
    usable = np.asarray(fits.fitted, dtype=bool).copy()
    live_now = fit.live_now
    if live_now is not None:
        usable &= np.asarray(live_now, dtype=bool)
    return usable


def apply_factor_var_scale(F: np.ndarray, fit: FactorFit) -> np.ndarray:
    """``S F S`` with ``S = diag(sqrt(fit.factor_var_scale))``, or ``F`` itself.

    The factor model's last word on its own F: a per-factor multiplier on the
    *variance*, applied after the factor covariance estimator has finished, so
    that it composes with whatever that estimator did rather than replacing it.
    The characteristic model reports one under
    ``factor_model.pca_variance: debiased``, where the residual PCA block's
    sample eigenvalues are shrunk toward what they are worth out of sample.

    A congruence by a positive diagonal is the same shape of operation as the
    VIX rescaling two classes up, and it has the same three properties: every
    zero of F stays a zero (so the block structure and any diagonal-only block
    survive), every correlation is untouched, and PSD-ness cannot be broken.
    Order does not matter either — two diagonal congruences commute — so this
    running last says nothing about how it interacts with the VIX scale.

    A fit reporting no scale (every model but that one, and that one on its
    default) returns ``F`` unchanged, the same object, so the pipeline's
    numbers are bit-identical with the option off.
    """
    scale = fit.factor_var_scale
    if scale is None:
        return F
    s = np.sqrt(np.clip(np.asarray(scale, dtype=float), 0.0, None))
    if len(s) != len(F):
        raise ValueError(f"factor_var_scale has {len(s)} entries for a "
                         f"{len(F)} x {len(F)} F")
    return F * np.outer(s, s)


def correlation_from_cov(F: np.ndarray) -> np.ndarray:
    """Correlation matrix of a covariance (or quasi-covariance) matrix."""
    sd = np.sqrt(np.maximum(np.diag(F), 0.0))
    safe = np.where(sd > 0, sd, 1.0)
    R = F / np.outer(safe, safe)
    np.fill_diagonal(R, 1.0)
    return R


@register_factor_cov("ewma")
class EwmaFactorCov(FactorCovEstimator):
    """Exponentially weighted covariance of the window's *weekly* factor returns.

        F = Σ_t w_t f_t f_t' / Σ_t w_t,   w_t = 0.5 ** ((T - 1 - t) / half_life)

    The cheapest way to make F time-varying: same data as ``sample``, but the
    recent weeks count for more, so the level of factor risk follows the window
    instead of being an equal-weighted average over all of it. ``half_life`` is
    in weeks. No daily data needed.
    """

    def __init__(self, half_life: Optional[int] = None):
        self.half_life = DEFAULT_HALF_LIFE if half_life is None else int(half_life)

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        return _ensure_psd(_ewma_base(fit, self.half_life))


# ---------------------------------------------------------------------------
# VIX-scaled F
# ---------------------------------------------------------------------------

def softplus(z: np.ndarray) -> np.ndarray:
    """``log(1 + exp(z))``, the smooth hinge, without overflowing.

    Computed as ``logaddexp(0, z)``, which is ``z`` plus a correction for large
    ``z`` instead of exponentiating it first, so the large-ratio end of the VIX
    curve below is finite rather than ``inf``.
    """
    return np.logaddexp(0.0, z)


def convex_log_scale(x, g, g_tail, x0: float, width: float):
    """``phi(x) = g x + (g_tail - g) w softplus((x - x0) / w)``.

    The log of the multiplier a factor *variance* gets at log VIX-ratio ``x``.
    Slope ``g`` far below the knot ``x0`` and ``g_tail`` far above it, rolling
    from one to the other over a width ``w = width`` in log-ratio units;
    ``w -> 0`` is the hard hinge ``g x + (g_tail - g) max(x - x0, 0)``. Convex
    in ``x`` whenever ``g_tail >= g``, since softplus is convex and its
    coefficient is then non-negative.

    ``g`` and ``g_tail`` may be scalars or (K,) arrays, in which case the result
    is the (K,) vector of per-factor log scales. ``g_tail == g`` makes the
    second term identically zero and leaves the plain linear ``g x``.
    """
    return g * x + (g_tail - g) * width * softplus((x - x0) / width)


def calm_excess_log_scale(x, g, g_calm, x0_calm: float, width: float):
    """``- (g_calm - g) w softplus((x0_calm - x) / w)`` — the calm-side term.

    The mirror image of the tail term in ``convex_log_scale``, hinged the other
    way: it is (exponentially) negligible *above* the calm knot and grows
    linearly below it, adding ``(g_calm - g)(x - x0_calm)`` far below. Added to
    ``g x`` it gives a curve whose slope is ``g_calm`` far below the knot and
    ``g`` above it, which for ``g_calm >= g`` means a *steeper* response on the
    calm side: the further the VIX sits below its window median, the harder the
    factor variances are discounted.

    Its second derivative in x is ``-(g_calm - g) / w * sigmoid'(.) <= 0``, so
    the curve is **concave** there and flattens into the straight line ``g x``
    as x approaches the knot — concave-then-linear, where the tail term is
    linear-then-convex. Slope, and therefore monotonicity, is
    ``g + (g_calm - g) sigmoid((x0_calm - x) / w)``, which stays between ``g``
    and ``g_calm``: non-negative whenever both are, so the multiplier still
    rises with the VIX ratio everywhere.

    Like the tail term it is not zero at its own knot — ``w log 2`` there, with
    a minus sign — so the curve sits a little *below* the straight line at
    ``x = x0_calm`` and rejoins it a few widths above. ``g_calm == g`` makes it
    identically zero.
    """
    return -(g_calm - g) * width * softplus((x0_calm - x) / width)


def vix_log_scale(x, g, g_tail, x0: float, width: float,
                  g_calm, x0_calm: float, width_calm: float):
    """The full three-slope response: ``g_calm`` below, ``g``, then ``g_tail``.

        phi(x) = g x
                 + (g_tail - g) w  softplus((x - x0) / w)
                 - (g_calm - g) wc softplus((x0_calm - x) / wc)

    One hinge on each side of the body, each switching on only where the other
    has died away, so the two compose without either one moving the region the
    other was fitted on: the calm term is down to ``wc e^{-(x - x0_calm)/wc}``
    a few widths above its knot, and the tail term to ``w e^{(x - x0)/w}`` a
    few widths below its own. That is the point of hinging rather than, say,
    adding a quadratic — a quadratic is large at both ends and cannot correct
    one without moving the other.

    With ``g_tail == g`` and ``g_calm == g`` this is exactly ``g x``.
    """
    return (convex_log_scale(x, g, g_tail, x0, width)
            + calm_excess_log_scale(x, g, g_calm, x0_calm, width_calm))


# The characteristic model's intercept column, and the only factor name any
# estimator in this module looks for. ``characteristics.exposure_panel`` builds
# the named block as ``["market"] + sectors + styles + industries``;
# ``VixScaledFactorCov.market_column`` finds it here by name so that the split
# below is a statement about that column rather than about position 0.
MARKET_COLUMN = "market"


@register_factor_cov("vix")
class VixScaledFactorCov(SampleFactorCov):
    """Sample (or EWMA) F scaled by where the VIX stands in the window.

        F = ((VIX_t / median(VIX over the window)) ** gamma) * F_base

    ``F_base`` is the block-aware sample covariance of the window's weekly
    factor returns — the same matrix ``sample`` returns — or, when ``half_life``
    is set, the EWMA covariance at that half-life in weeks.

    Every trailing estimator in this module answers "how variable were the
    factors over the window that just ended". The VIX answers a different
    question: what the option market expects of the *next* month. It is the one
    forward-looking input the pipeline has, and this is the cheapest possible
    way to use it.

    Two things follow from the multiplier being a single scalar, which is what
    it is for a factor model with no blocks. It moves the
    *whole* of F — the level and the timing together — so correlations and the
    relative sizes of the factor variances are exactly ``F_base``'s, and only
    the overall scale of factor risk moves week to week. And because it
    multiplies, every zero of ``F_base`` stays a zero: the factor model's block
    structure survives untouched, as does a diagonal-only block. A model *with*
    blocks gets one exponent per block instead (below); it is still a diagonal
    rescaling, and both of those properties still hold.

    ``VIX_t`` is the last daily VIX quote on or before the rebalance date, and
    the median is taken over the same daily quotes the window spans (its first
    factor-return date to ``date``), so the multiplier is 1 whenever the VIX is
    sitting at its own window median and there is nothing to reweight.
    ``gamma`` is the exponent: 1.0 moves the factor *variance* one-for-one with
    the VIX ratio, 0.5 moves the volatility with it.

    **Only F is scaled — never D.** The VIX multiplier is applied to the
    factor covariance and to nothing else. The idiosyncratic variances D_t are
    whatever their own estimator made them, and ``Sigma = B F_t B' + D_t``
    carries the VIX response only through its factor part. So neither exponent
    below is about the *idiosyncratic residual*: both name a block of F.

    **One gamma per block of F.** A single exponent asserts that every factor
    responds to the VIX in the same way, which the named factors (market,
    sectors, styles) and the residual PCA factors need not. ``gamma_named`` and
    ``gamma_pca`` give the factor model's two blocks their own exponents — the
    named characteristic block and the residual PCA block of F — and either
    left unset falls back to ``gamma``. They are applied as a *diagonal
    rescaling*

        S = diag(r ** (g_k / 2)),   F_t = S F_base S,   r = VIX_t / median

    with ``g_k = gamma_named`` for the columns of the first block and
    ``gamma_pca`` for those of the second. The split is by block *label*, not
    by position, so the characteristic model's optional sub-industry block —
    a third block of F, and a block of *named* factors whose covariance is
    restricted — takes ``gamma_named`` along with the market, the sectors and
    the styles. A model reporting no blocks at all — plain PCA — has no such
    split to make, and takes ``gamma`` for every factor. Written that way the correlations of ``F_base`` are preserved
    exactly, whatever the two exponents are: the off-diagonal entries pick up
    ``r ** ((g_i + g_j) / 2)``, which is the geometric mean of what the two
    variances picked up. Every zero still survives, so the block structure and
    a diagonal-only block are untouched, and equal exponents reproduce the
    scalar multiplier term by term.

    ``FactorCovSpec`` defaults the two to ``gamma_named: 1.25`` and
    ``gamma_pca: 0.75`` (since 2026-09-18) and leaves ``gamma`` at 1.0 for the
    blockless models that fall back to it; see the spec's docstring and the
    README for what those numbers were fitted on.

    **The three groups of the named block (2026-09-21, both splits off by
    default).** "The named block" is really three things — the market column,
    the sector and style *tilts*, and the sub-industry dummies — and the
    factor-level fit gives them three different body elasticities (about 1.24,
    0.70 and 3.3). Each therefore has a body exponent of its own, and each
    defaults to ``None``, meaning "inherit ``gamma_named``":

    * ``gamma_market`` — the one column, found by name, described below;
    * ``gamma_industry`` — the sub-industry block, found by *label*. Until it
      existed those 38 columns took ``gamma_named`` on the body of the curve
      and were told apart only by the calm and tail hinges, so lowering the
      tilts' exponent lowered theirs with it — the coupling that kept the
      market/tilt split from being adopted, the sub-industries being the one
      group that is *under*-forecast (pooled bias 1.49). Its hinges follow it:
      unset, ``gamma_tail_industry`` and ``gamma_calm_industry`` fall back to
      ``gamma_industry`` and not to ``gamma_named``, so moving the block's body
      cannot bend a curve nobody asked to bend (``_industry_body``);
    * ``gamma_named`` — what is left, which with both set is the tilts alone.

    With all of them unset the exponent vector is one number over all 56 named
    columns, exactly as before.

    **The market column apart from the tilts, as an option (2026-09-21, off by
    default).** ``gamma_named`` is one number for eighteen columns that are not
    one thing: the market factor, and the sector and style *tilts* a
    minimum-variance book hedges it with. The fit says they are not one thing
    either — pooled over the calendar the market column's body elasticity is
    about 1.2 and the tilts' about 0.85 — and the portfolio diagnostics say the
    difference is what is left of tradable minvar's stress under-forecast: in
    the top VIX quintile the market factor's own bias is 0.99 (calibrated) and
    the sector + style leg's is 0.65 (over-forecast), so the model holds the
    hedge's two legs at the wrong *relative* size and predicts more
    cancellation between them than the market delivers (scratchpad
    ``corr_legs.py`` / ``champ_side_gap.py``, 2026-09-20/21).

    ``gamma_market`` (with ``gamma_calm_market`` and ``gamma_tail_market``)
    gives that one column its own exponents; the rest of the named block keeps
    ``gamma_named`` / ``gamma_calm_named`` / ``gamma_tail_named``. All three
    default to None, which is "inherit the named block" and leaves every
    exponent vector exactly what it was — the estimator is then the pre-split
    one bit for bit, the guard being ``splits_market``.

    It is nothing new mechanically: the exponent vector is already per-column
    (``exponents`` returns a (K,) vector), so this only sets one entry of it and
    ``S = diag(r ** (g_k / 2))`` does the rest. Correlations are preserved
    exactly, as they are for any diagonal rescaling; every zero survives.
    **What it buys is the cross term.** The market/tilt covariance picks up
    ``r ** ((g_m + g_t) / 2)`` — the geometric mean of what the two variances
    picked up — so with ``g_t < g_m`` the hedge's cancellation grows *more
    slowly* in stress than the market leg it is hedging: the predicted
    cancellation falls relative to the market term, which is the direction the
    realized numbers ask for. One exponent cannot express that, because
    ``r ** g`` multiplies the market term, the tilt term and the cross term by
    the same number and so leaves the predicted cancellation *ratio* constant
    in r by construction.

    The column is found **by name** (``market_column``, ``MARKET_COLUMN``), not
    by position: the characteristic model happens to put its intercept first,
    but a model that does not — or has no market column at all — should be told
    apart rather than given another column's exponent, and is.

    **A convex response in the tail, as an option.** A constant exponent is a
    *linear* response in log space: with ``x = log r``, the log multiplier on
    factor k's variance is ``g_k x``, so one number has to describe the whole
    range of r at once. Bucketing the deployed alpha rows' forecast bias by r
    says one number cannot: at ``gamma: 1.0`` the bias is at or below 1 through
    the first four quintiles of r — 0.78 to 0.99 on the alpha rows, so calm
    weeks are if anything *over*-forecast — while the top VIX decile is
    under-forecast at 1.07 there and 1.49 on tradable minvar. Raising ``gamma``
    would fix the tail by breaking the calm end further, and a symmetric
    quadratic term in x, being large at both ends, would do the same. What the diagnosis asks for is one-sided: extra response that
    switches on only above a knot. That is a softplus, the smooth hinge:

        phi_k(x) = g_k x + (g_tail_k - g_k) w softplus((x - x0) / w)
        softplus(z) = log(1 + e^z),   x = log r,   x0 = log(knot)
        S = diag(exp(phi_k(x) / 2)),   F_t = S F_base S

    ``phi_k`` has slope ``g_k`` far below the knot and ``g_tail_k`` far above
    it, rolling from one to the other over a width ``w`` (``width``, in
    log-ratio units); ``w -> 0`` is the hard hinge ``max(x - x0, 0)``. It is
    convex in x whenever ``g_tail_k >= g_k``, because softplus is convex and its
    coefficient is then non-negative — which is the point: the response may
    steepen as the VIX ratio grows, never flatten. The multiplier is applied as
    the same diagonal rescaling as the block exponents, so the correlations,
    the zeros and the block structure of ``F_base`` all survive it for the same
    reasons.

    The softplus is *not* zero at the knot — ``w softplus(0) = w log 2`` — so
    the curve sits a little above the straight line there rather than joining
    it. That is deliberate and small: below the knot the extra term decays like
    ``w e^{(x - x0)/w}``, which at the default ``w = 0.1`` and a tail excess
    ``g_tail - g`` of 1 multiplies the variance by 1.07 at the knot and 1.03
    one width below it, while well above the knot the term is simply
    ``(g_tail_k - g_k)(x - x0)`` — the extra elasticity the tail asked for.

    ``gamma_tail`` sets the tail exponent for every block; ``gamma_tail_named``,
    ``gamma_tail_industry`` and ``gamma_tail_pca`` set it per block. Each falls
    back to ``gamma_tail``
    and then to that block's own ``g_k``, which makes the extra term identically
    zero — so the default, and any setting with ``g_tail == g``, is the linear
    estimator above *term by term*: the code keeps the power-of-r path rather
    than recomputing it as ``exp(g log r)``, which could differ in the last bit.

    **A steeper response below r = 1, as a second option.** The tail hinge
    above was aimed at stress weeks. The calm end has its own, opposite error,
    and the measurement (2026-09-20) is sharp about it: with the named block's
    correlation error corrected, the market factor's per-bucket forecast bias is
    0.52 in the calmest quintile of r against 0.99 in the stressed one, and the
    alpha rows sit at 0.77-0.81 in Q1. Two things make it so. The base F is an
    equal-weighted 104-week sample, so a calm week's window still carries the
    stress weeks behind it; and the VIX response *below* the knot is too weak
    to take them out — at a typical calm ratio of 0.72 the multiplier is
    ``0.72 ** 1.25 = 0.66``, when 0.5 or less is what the realized variances
    ask for. Raising ``gamma_named`` outright would buy that by breaking the
    tail, which is the one end already calibrated.

    So: the same hinge, mirrored, on the other side of a calm knot.

        phi_k(x) = g_k x + (tail term) - (g_calm_k - g_k) wc softplus((x0c - x) / wc)
        x0c = log(knot_calm),   wc = width_calm (defaulting to ``width``)

    ``phi_k`` now has three slopes: ``g_calm_k`` far below the calm knot,
    ``g_k`` between the two knots, and ``g_tail_k`` far above the tail knot.
    ``g_calm_k >= g_k`` makes the calm side *steeper*, which is a **concave**
    bend there (the opposite curvature to the tail's, and the right one: the
    discount grows with how calm the week is), while the slope stays between
    ``g_k`` and ``g_calm_k`` throughout, so the multiplier is still increasing
    in the VIX ratio. ``knot_calm`` defaults to 1.0 — the VIX exactly at its own
    window median, where the multiplier is 1 and the two regimes divide
    naturally. See ``calm_excess_log_scale`` and ``vix_log_scale``.

    Everything the tail option is, this is too: applied as the same diagonal
    rescaling (correlations, zeros and blocks survive), spelled per block
    (``gamma_calm_named`` / ``gamma_calm_industry`` / ``gamma_calm_pca``, each
    falling back to ``gamma_calm`` and then to that block's own ``g_k``), and
    identically zero where it is off — the estimator then keeps the power-of-r
    path and is the linear one bit for bit. The two compose: both on is a
    genuine three-slope response, and because each hinge has died away where
    the other lives, turning the calm side on leaves the calibrated tail where
    it was.

    **The calm side is on by default since 2026-09-20, and on one block of the
    three.** ``FactorCovSpec`` defaults ``gamma_calm_named: 2.5`` — twice the
    body exponent, which is what the calm-window fit asks for on the market +
    sector + style core — and leaves ``gamma_calm_industry`` and
    ``gamma_calm_pca`` None, which is no calm term at all: those two blocks
    keep one straight line on both sides of the knot. The sub-industry dummies
    are excluded because their calm error runs the *other* way — pooled calm
    bias 1.10 against the market's 0.62 — and the residual PCA block because
    its own fitted calm slope (0.85 against a body of 0.95) asks for no
    steepening. See ``calm_exponents`` and the README.

    **A regime layer on the named blocks' variances, as a third option
    (2026-09-20, off by default).** Everything above is a *curve*: one exponent
    per block, bent at one or two knots, multiplying every factor of that block
    by the same power of r. So the relative sizes of the named variances are
    whatever the 104-week window said, in every state. The measurement says
    they are not: the realized variance of the sector + style leg relative to
    the market leg is about 0.45 in calm weeks and 0.19 in stress, where the
    model predicts 0.45 throughout (scratchpad ``corr_legs.py``, 2026-09-20).
    One scalar exponent cannot express that, because it is not a statement
    about the *level* of factor risk but about its *shape*.

    ``regime_method: "vix_state"`` adds that shape as a two-state layer. A
    hysteresis state machine on the same ratio r splits every week into calm or
    stress; each named factor gets its own stress/calm variance ratio
    ``rho_k``, estimated from the expanding history of weekly factor returns
    and shrunk toward its block's pooled ratio; and the finished multiplier
    ``m_k`` is normalized so that its average over the window's own states is
    1, which makes the layer *redistribute* the window's variance between the
    states rather than add level to it. F is then
    ``diag(sqrt(m)) F diag(sqrt(m))`` — the same diagonal congruence as
    everything above, so the correlations (pooled over states, and shrunk by
    ``corr_shrink``) are untouched, the zeros and the block structure survive,
    and PSD-ness cannot break. ``regime_method: "vix_soft"`` is the continuous
    cousin, the hard state replaced by a sigmoid weight and the two levels by
    ``rho_k ** w_t``; ``regime_replace_exponent`` zeroes the exponent on
    exactly the blocks the layer covers, so the states carry their whole VIX
    response. The whole of it is in ``pipeline/estimation/regime.py``, and
    ``"none"`` — the default — is a no-op returning the same object.
    """

    def __init__(self, gamma: float = 1.0, half_life: Optional[int] = None,
                 ledoit_wolf: bool = False, lw_alpha: Optional[float] = None,
                 eig_shrink: str = "none", corr_shrink: float = 0.0,
                 corr_eig_shrink: str = "none",
                 corr_eig_exempt_leading: bool = True,
                 gamma_named: Optional[float] = None,
                 gamma_market: Optional[float] = None,
                 gamma_industry: Optional[float] = None,
                 gamma_pca: Optional[float] = None,
                 gamma_tail: Optional[float] = None,
                 gamma_tail_named: Optional[float] = None,
                 gamma_tail_market: Optional[float] = None,
                 gamma_tail_industry: Optional[float] = None,
                 gamma_tail_pca: Optional[float] = None,
                 knot: float = 1.4, width: float = 0.1,
                 gamma_calm: Optional[float] = None,
                 gamma_calm_named: Optional[float] = None,
                 gamma_calm_market: Optional[float] = None,
                 gamma_calm_industry: Optional[float] = None,
                 gamma_calm_pca: Optional[float] = None,
                 knot_calm: float = 1.0, width_calm: Optional[float] = None,
                 regime_method: str = "none", regime_threshold: float = 1.4,
                 regime_hysteresis: float = 0.15, regime_width: float = 0.15,
                 regime_replace_exponent: bool = False):
        super().__init__(ledoit_wolf=ledoit_wolf, lw_alpha=lw_alpha,
                         eig_shrink=eig_shrink, corr_shrink=corr_shrink,
                         corr_eig_shrink=corr_eig_shrink,
                         corr_eig_exempt_leading=corr_eig_exempt_leading)
        # The regime layer is a component rather than a handful of fields: it
        # keeps a walk-forward state (the expanding factor-return history) and
        # its algebra is a module of its own. The spec's ``regime_*`` fields are
        # flat for the same reason ``gamma_tail`` / ``knot`` / ``width`` are —
        # every setting of this estimator is reachable as one key of
        # ``factor_cov`` — and they are its constructor arguments here.
        self.regime = StateConditionalVariances(
            method=regime_method, threshold=regime_threshold,
            hysteresis=regime_hysteresis, width=regime_width,
            replace_exponent=regime_replace_exponent)
        self.gamma = float(gamma)
        self.gamma_named = None if gamma_named is None else float(gamma_named)
        self.gamma_market = None if gamma_market is None else float(gamma_market)
        self.gamma_industry = (None if gamma_industry is None
                               else float(gamma_industry))
        self.gamma_pca = None if gamma_pca is None else float(gamma_pca)
        self.gamma_tail = None if gamma_tail is None else float(gamma_tail)
        self.gamma_tail_named = (None if gamma_tail_named is None
                                 else float(gamma_tail_named))
        self.gamma_tail_market = (None if gamma_tail_market is None
                                  else float(gamma_tail_market))
        self.gamma_tail_industry = (None if gamma_tail_industry is None
                                    else float(gamma_tail_industry))
        self.gamma_tail_pca = (None if gamma_tail_pca is None
                               else float(gamma_tail_pca))
        self.gamma_calm = None if gamma_calm is None else float(gamma_calm)
        self.gamma_calm_named = (None if gamma_calm_named is None
                                 else float(gamma_calm_named))
        self.gamma_calm_market = (None if gamma_calm_market is None
                                  else float(gamma_calm_market))
        self.gamma_calm_industry = (None if gamma_calm_industry is None
                                    else float(gamma_calm_industry))
        self.gamma_calm_pca = (None if gamma_calm_pca is None
                               else float(gamma_calm_pca))
        self.knot = float(knot)
        self.width = float(width)
        self.knot_calm = float(knot_calm)
        # ``width_calm`` defaults to ``width``: the two hinges roll over the
        # same distance in log-ratio units unless there is a reason not to.
        self.width_calm = self.width if width_calm is None else float(width_calm)
        for name, value in (("knot", self.knot), ("knot_calm", self.knot_calm)):
            if value <= 0:
                raise ValueError(f"factor_cov 'vix': {name} must be a positive "
                                 f"VIX ratio, got {value}")
        for name, value in (("width", self.width), ("width_calm", self.width_calm)):
            if value <= 0:
                raise ValueError(f"factor_cov 'vix': {name} must be positive "
                                 f"(it is the log-ratio distance the slope "
                                 f"rolls over), got {value}")
        self.half_life = None if half_life is None else int(half_life)
        self._vix = None

    @property
    def x0(self) -> float:
        """The tail knot in log-ratio units — where the extra response switches on."""
        return float(np.log(self.knot))

    @property
    def x0_calm(self) -> float:
        """The calm knot in log-ratio units — below it the response steepens."""
        return float(np.log(self.knot_calm))

    def prepare(self, data: dict, cache=None) -> None:
        macro = data.get("macro")
        if macro is None or macro.empty or "vix" not in macro.columns:
            raise ValueError("factor_cov.method='vix' requires a 'vix' column "
                             "in the macro data")
        vix = pd.to_numeric(macro["vix"], errors="coerce").dropna()
        vix = vix[vix > 0]
        if vix.empty:
            raise ValueError("factor_cov.method='vix' found no positive VIX "
                             "observations in the macro data")
        self._vix = vix
        # The regime layer reads the same series, one week at a time, and
        # forgets any previous walk-forward run's history here. It also takes
        # this estimator's own VIX curve, so that it can divide the response
        # the exponent already gives a week out of that week's factor returns
        # before measuring the state ratio from them (``regime.
        # state_variance_ratios``).
        self.regime.prepare(vix, self.block_log_scale)

    def _base(self, fit: FactorFit, date) -> np.ndarray:
        """``F_base`` before the VIX multiplier: the sample F, or the EWMA one.

        The full-block shrinkages apply to either. On the sample path they are
        built in (``_full_block``); on the EWMA path the covariance is
        assembled by ``_ewma_base`` and they are applied to its full blocks
        afterwards (``shrink_built_blocks``) — the same blocks, the same
        settings. Ledoit-Wolf is the exception and is refused here rather than
        silently skipped: it is a shrinkage *of the returns*, and there is no
        honest way to run it on a weighting it was not derived for.
        """
        if self.half_life is None:
            return super().estimate(fit, date)
        if self.ledoit_wolf:
            raise ValueError(
                "factor_cov 'vix': ledoit_wolf is estimated from the window's "
                "factor returns and has no exponentially weighted form, so it "
                "cannot be combined with half_life. Use eig_shrink or "
                "corr_shrink on the EWMA base, or drop half_life.")
        return _ensure_psd(self.shrink_built_blocks(
            _ewma_base(fit, self.half_life), fit))

    def ratio(self, fit: FactorFit, date) -> float:
        """``VIX_t / median(VIX over the window)`` for this window, or 1.

        1.0 whenever the window carries no usable VIX history — no observation
        on or before ``date``, or no ``date`` at all — which leaves the base
        estimate exactly as it was, whatever the exponents.

        The arithmetic lives in ``regime.vix_ratio_at`` because the regime layer
        needs exactly this number for every *past* week as well, and two
        spellings of one ratio would be two definitions of the state.
        """
        return vix_ratio_at(self._vix, date, fit.factor_returns.index[0])

    def scale(self, fit: FactorFit, date) -> float:
        """The scalar multiplier for this window's F, or 1.

        ``(VIX_t / median) ** gamma`` on the linear path, and ``exp(phi(log r))``
        when a tail exponent bends it (see ``convex_log_scale``). This is the
        ``gamma``-only multiplier: it ignores the per-block exponents, so it
        describes what ``estimate`` does only when those resolve to ``gamma``
        for every factor (a model with no blocks, or exponents that agree).
        Otherwise there is no single multiplier and ``exponents`` /
        ``tail_exponents`` describe what happens instead.
        """
        r = self.ratio(fit, date)
        g_tail = self.gamma if self.gamma_tail is None else self.gamma_tail
        g_calm = self.gamma if self.gamma_calm is None else self.gamma_calm
        if g_tail == self.gamma and g_calm == self.gamma:
            return float(r ** self.gamma)
        return float(np.exp(vix_log_scale(np.log(r), self.gamma, g_tail, self.x0,
                                          self.width, g_calm, self.x0_calm,
                                          self.width_calm)))

    def _by_block(self, fit: FactorFit, named: float, industry: float,
                  pca: float, default: float) -> np.ndarray:
        """(K,) laid out by the factor model's blocks.

        Keyed on each block's *label* rather than its position
        (``FactorFit.labeled_blocks``): ``named`` over the named block,
        ``industry`` over the characteristic model's sub-industry block,
        ``pca`` over the residual PCA one, and ``default`` anywhere the blocks
        do not reach. A fit reporting no blocks — plain PCA — has no such split
        to make, so it takes ``default`` (which is ``gamma``) throughout rather
        than any block's exponent.

        Labels matter because the characteristic model can report *three*
        blocks, the third being its sub-industry columns. Those are named
        factors with observable exposures — only their *covariance* is
        restricted, which is a separate statement carried by the block's
        ``diagonal_only`` flag — but they are not the same factors as the
        market and the tilts, and every one of the three curves now has a
        reason to tell them apart:

        * the *calm* side, since 2026-09-20: the sub-industries are
          under-forecast in calm weeks (pooled bias 1.10) where the market is
          over-forecast (0.62), so the steepening that fixes the one makes the
          other worse (``gamma_calm_industry``, null by default);
        * the *body*, since 2026-09-21: their fitted elasticity is about 3.3
          against the tilts' 0.70, so one exponent over both means a
          correction to either is a miscalibration of the other
          (``gamma_industry``, null by default and then ``gamma_named``);
        * the *tail*, for symmetry with the calm side.

        So ``industry`` is an argument of its own here, and each caller decides
        what to pass: with both new fields unset every caller passes the named
        block's number twice and this is the vector it always produced.

        A fit that reports no labels is labelled by position — first block
        named, the rest PCA — so every two-block fit keeps exactly the
        treatment the index-keyed version gave it, and no fit is ever labelled
        ``industry`` by accident.
        """
        K = fit.factor_returns.shape[1]
        out = np.full(K, default)
        if not fit.blocks:
            return out
        for_label = {"pca": pca, "industry": industry}
        for sl, _diagonal_only, label in fit.labeled_blocks:
            out[sl] = for_label.get(label, named)
        return out

    @property
    def splits_market(self) -> bool:
        """Whether the market column is told apart from the rest of its block.

        False unless at least one of ``gamma_market``, ``gamma_tail_market``
        and ``gamma_calm_market`` is set, which is the default — and then every
        exponent vector below is exactly what ``_by_block`` produced, so the
        estimator is the pre-split one bit for bit.
        """
        return (self.gamma_market is not None
                or self.gamma_tail_market is not None
                or self.gamma_calm_market is not None)

    def market_column(self, fit: FactorFit) -> int:
        """The index of the market column of ``fit``, **found by name**.

        The characteristic model builds its named block as
        ``[market | sectors | styles]`` and calls the intercept column
        ``"market"`` (``characteristics.exposure_panel``), so position 0 of the
        named block is the market today. Reading it off the name rather than
        off the position is what keeps that a fact about the model instead of a
        fact this estimator asserts: a model that reorders its columns, or one
        that has no market column at all (plain PCA, the FWL ETF model), is
        then told apart rather than quietly given the wrong column's exponent.

        Raises when there is no such column, which can only happen with the
        split asked for — the only caller is guarded by ``splits_market``.
        """
        names = list(fit.names)
        if MARKET_COLUMN not in names:
            raise ValueError(
                f"factor_cov 'vix': gamma_market (or its calm / tail variants) "
                f"names the market column of the factor model, and this fit has "
                f"no {MARKET_COLUMN!r} column — its factors are "
                f"{names[:4]}{'...' if len(names) > 4 else ''}. The split is "
                f"specific to the characteristic model; leave the three "
                f"gamma_*market fields unset for any other factor model.")
        return names.index(MARKET_COLUMN)

    def _at_market(self, g: np.ndarray, fit: FactorFit, value: float) -> np.ndarray:
        """``g`` with the market column's entry set to ``value``."""
        g = np.array(g, dtype=float, copy=True)
        g[self.market_column(fit)] = float(value)
        return g

    def _market_body(self, g_named: float) -> float:
        """The market column's body exponent: ``gamma_market``, else the block's."""
        return g_named if self.gamma_market is None else self.gamma_market

    def _industry_body(self, g_named: float) -> float:
        """The sub-industry block's body exponent: ``gamma_industry``, else ``gamma_named``.

        The third of the named block's three groups, and the last to get a body
        exponent of its own (2026-09-21). Unset it is ``gamma_named``, which is
        what the sub-industries took from the beginning, so the default is the
        pre-2026-09-21 estimator entry for entry.

        Every *hinge* on the industry block resolves against this rather than
        against ``gamma_named``, for the reason ``_market_hinge`` gives: an
        unset hinge has to mean "no hinge", and a hinge that fell back to the
        block's old exponent would bend the curve of a block whose body has
        been moved.
        """
        return g_named if self.gamma_industry is None else self.gamma_industry

    def _market_hinge(self, g_named: float, market: Optional[float],
                      block: Optional[float], scalar: Optional[float]) -> float:
        """The market column's tail or calm exponent.

        Its own field, then the named block's, then the scalar, then — when
        none of the three is set, which is "no hinge" — the market's *own* body
        exponent rather than the block's. That last step is what keeps an unset
        hinge from becoming a hinge: with ``gamma_market: 1.5`` and no calm
        exponent anywhere, falling back to ``gamma_named`` would make the
        market's calm slope differ from its body slope and bend a curve nobody
        asked to bend.
        """
        for value in (market, block, scalar):
            if value is not None:
                return float(value)
        return self._market_body(g_named)

    def _without_replaced_blocks(self, g: np.ndarray, fit: FactorFit) -> np.ndarray:
        """``g`` with a zero wherever the regime layer has taken the response over.

        ``regime_replace_exponent`` is the reading of the regime layer in which
        the two-state variances carry the *whole* of the named blocks' VIX
        response rather than only its per-factor part: the body, tail and calm
        exponents all go to zero on exactly the blocks
        ``StateConditionalVariances`` prices, leaving ``r ** g`` acting on the
        residual PCA block alone. Zeroing all three together is what keeps the
        three equal where they were equal, so the estimator still takes its
        linear path on those columns.

        Returns ``g`` itself with the layer off or the flag unset, so nothing
        about the default estimator changes.
        """
        if not self.regime.replaces_exponent:
            return g
        g = np.array(g, dtype=float, copy=True)
        for sl, _names in self.regime.blocks(fit):
            g[sl] = 0.0
        return g

    def exponents(self, fit: FactorFit) -> np.ndarray:
        """(K,) per-factor exponent ``g_k`` on the VIX ratio.

        ``gamma_named`` over the market / sector / style block,
        ``gamma_industry`` over the sub-industry one and ``gamma_pca`` over the
        residual PCA one, each falling back to ``gamma`` when unset, as does
        every column of a fit that reports no blocks.

        ``gamma_industry`` is itself ``None`` by default and then inherits
        ``gamma_named`` (``_industry_body``), which is the one number the
        sub-industries took on the body of the curve until 2026-09-21 — so the
        default passes the same value twice and is the pre-split vector entry
        for entry. Set, the named block's three groups each have their own body
        exponent: the market column's is ``gamma_market`` (applied below),
        the tilts' is ``gamma_named``, the sub-industries' is this.
        """
        g_named = self.gamma if self.gamma_named is None else self.gamma_named
        g_pca = self.gamma if self.gamma_pca is None else self.gamma_pca
        g = self._by_block(fit, g_named, self._industry_body(g_named), g_pca,
                           self.gamma)
        if self.splits_market:
            g = self._at_market(g, fit, self._market_body(g_named))
        return self._without_replaced_blocks(g, fit)

    def tail_exponents(self, fit: FactorFit) -> np.ndarray:
        """(K,) per-factor tail exponent ``g_tail_k``, laid out like ``exponents``.

        ``gamma_tail_named`` / ``gamma_tail_industry`` / ``gamma_tail_pca`` per
        block, each falling back to ``gamma_tail`` and then to that block's own
        ``g_k`` — the last of which is what makes the convex term vanish, so an
        unset tail returns exactly ``exponents(fit)`` and asks for no convexity
        at all. The sub-industry block's ``g_k`` is ``_industry_body``, so with
        ``gamma_industry`` set the unset tail is still no tail *there*.
        ``gamma_tail_industry`` exists for symmetry with
        ``gamma_calm_industry`` rather than because anything has been measured
        on it: the two hinges are the same construction mirrored, and one of
        them resolving over three blocks while the other resolved over two
        would be a difference with no reason behind it. Its default is None,
        which with ``gamma_tail`` also None is no tail term on the
        sub-industries either.
        """
        def tail(g: float, block_tail: Optional[float]) -> float:
            if block_tail is not None:
                return block_tail
            return self.gamma_tail if self.gamma_tail is not None else g

        g_named = self.gamma if self.gamma_named is None else self.gamma_named
        g_pca = self.gamma if self.gamma_pca is None else self.gamma_pca
        g = self._by_block(fit, tail(g_named, self.gamma_tail_named),
                           tail(self._industry_body(g_named),
                                self.gamma_tail_industry),
                           tail(g_pca, self.gamma_tail_pca),
                           tail(self.gamma, None))
        if self.splits_market:
            g = self._at_market(g, fit, self._market_hinge(
                g_named, self.gamma_tail_market, self.gamma_tail_named,
                self.gamma_tail))
        return self._without_replaced_blocks(g, fit)

    def calm_exponents(self, fit: FactorFit) -> np.ndarray:
        """(K,) per-factor calm exponent ``g_calm_k``, laid out like ``exponents``.

        ``gamma_calm_named`` / ``gamma_calm_industry`` / ``gamma_calm_pca`` per
        block, each falling back to ``gamma_calm`` and then to that block's own
        ``g_k`` — the last of which makes the calm term vanish, so an unset
        calm side returns exactly ``exponents(fit)`` and asks for no extra
        response below the knot. The same three-step fallback
        ``tail_exponents`` uses, for the same reason: "unset" has to mean "no
        correction", not "zero exponent". The sub-industry block's ``g_k`` here
        is ``_industry_body`` — ``gamma_industry`` when it is set, and
        ``gamma_named`` when it is not, which is what it always was.

        **Why the sub-industries have their own dial, and why its default is
        "off".** ``gamma_calm_named`` steepens the response below the calm knot
        because the market factor is over-forecast in calm weeks (bias 0.62
        pooled, 0.52 in the calmest quintile). The 38 sub-industry dummies have
        the opposite error — pooled calm bias 1.10, i.e. *under*-forecast — so
        the same steepening pushes them further wrong, which is what moved
        ``Factor Bias Median`` 1.226 -> 1.331 on every row of
        ``specs/simple_model_compare.yaml`` that had the calm exponent on
        (``scripts/vix_gamma_fit.py``, 2026-09-20; the fit over all 56 named
        columns asks for *less* calm response, not more). Since 2026-09-20 the
        default is therefore ``gamma_calm_named: 2.5`` with
        ``gamma_calm_industry`` left None: the sub-industry block keeps its
        plain ``gamma_named`` exponent below r = 1, the same straight line it
        has above.
        """
        def calm(g: float, block_calm: Optional[float]) -> float:
            if block_calm is not None:
                return block_calm
            return self.gamma_calm if self.gamma_calm is not None else g

        g_named = self.gamma if self.gamma_named is None else self.gamma_named
        g_pca = self.gamma if self.gamma_pca is None else self.gamma_pca
        g = self._by_block(fit, calm(g_named, self.gamma_calm_named),
                           calm(self._industry_body(g_named),
                                self.gamma_calm_industry),
                           calm(g_pca, self.gamma_calm_pca),
                           calm(self.gamma, None))
        if self.splits_market:
            g = self._at_market(g, fit, self._market_hinge(
                g_named, self.gamma_calm_market, self.gamma_calm_named,
                self.gamma_calm))
        return self._without_replaced_blocks(g, fit)

    def log_scales(self, fit: FactorFit, date) -> np.ndarray:
        """(K,) log multiplier ``phi_k`` on each factor's *variance* at this step.

        ``exp(phi_k)`` is what ``estimate`` multiplies ``F_base[k, k]`` by, and
        ``exp((phi_i + phi_j) / 2)`` what it multiplies the off-diagonals by.
        Written in logs throughout, which on the linear path can differ from
        ``estimate``'s power-of-r in the last bit — it is a diagnostic, not the
        multiplier itself, and ``estimate`` keeps the exact path deliberately.
        """
        return vix_log_scale(np.log(self.ratio(fit, date)), self.exponents(fit),
                             self.tail_exponents(fit), self.x0, self.width,
                             self.calm_exponents(fit), self.x0_calm,
                             self.width_calm)

    def block_log_scale(self, fit: FactorFit, sl, x) -> np.ndarray:
        """``phi(x)`` for one labelled block's columns, at arbitrary log ratios.

        ``log_scales`` is this curve at the one ``x`` of today's rebalance, for
        every column at once. The regime layer needs the same curve at every
        *past* week's own ratio instead, one block at a time, so that it can
        take the exponent's response back out of the factor returns it
        estimates ``rho_k`` from — otherwise the two multipliers would both
        carry it and the product would over-forecast stress by their overlap
        (``regime.state_variance_ratios``). The body, tail and calm exponents
        are constant within a labelled block by construction (``_by_block``),
        so the block's first column gives all three, and ``x`` may be a scalar
        or a (T,) array, the result having its shape.

        ``gamma_market`` is the one setting that breaks "constant within a
        block": it gives the named block's market column three exponents of its
        own. There is then no single curve for that block, so the result is one
        per *column* — shape ``x.shape + (k,)`` — which is the other form
        ``regime.net_of_exponent`` already accepts, it dividing column by
        column either way.

        Under ``regime_replace_exponent`` the three are zero on exactly the
        blocks the layer prices, so this is identically zero there and the
        layer measures the raw ratio — which is right: with no exponent left on
        the block there is nothing to net out, and the states carry the whole
        response by construction.
        """
        g, g_tail = self.exponents(fit)[sl], self.tail_exponents(fit)[sl]
        g_calm = self.calm_exponents(fit)[sl]
        x = np.asarray(x, dtype=float)
        if not all(np.all(v == v[0]) for v in (g, g_tail, g_calm)):
            return vix_log_scale(x[..., None], g, g_tail, self.x0, self.width,
                                 g_calm, self.x0_calm, self.width_calm)
        return vix_log_scale(x, g[0], g_tail[0],
                             self.x0, self.width, g_calm[0], self.x0_calm,
                             self.width_calm)

    def meta(self, fit: FactorFit, date) -> dict:
        """Where the VIX stood and what it did to F, per step.

        ``vix_ratio`` is ``VIX_t / median(VIX over the window)`` — the one input
        this estimator has that the return panel does not — and the scales are
        the *log* multipliers on the factor variances above. One number,
        ``vix_scale``, when every factor gets the same one (the scalar path,
        and any setting whose exponents happen to agree); otherwise one per
        *labelled block* — ``vix_scale_named``, ``vix_scale_industry``,
        ``vix_scale_pca`` — which is all the resolution there is, the exponents
        being constant within a block by construction. A block the fit does not
        report gets no column, so a two-block fit has exactly the two columns
        it always had and ``vix_scale_industry`` appears only for the
        characteristic model with its sub-industry block on *and* an exponent
        that tells it apart from the named one — which the default
        ``gamma_calm_industry: null`` against ``gamma_calm_named: 2.5`` already
        does below the calm knot, and ``gamma_industry`` does everywhere.

        With ``gamma_market`` (or one of its hinge variants) set, the market
        column is a block of its own for this purpose: ``vix_scale_market``
        carries its log multiplier and ``vix_scale_named`` is then the *tilts*
        — the sectors and styles, which is what the named block is once the
        market has been taken out of it. Reported that way so that a reader of
        `risk_diagnostics.parquet` gets the number that was actually applied to
        each column rather than the market's standing in for the block's.

        The base estimator's own keys come along — the ``eig_*`` ratios when
        ``eig_shrink`` is on, the ``corr_eig_*`` ratios when
        ``corr_eig_shrink`` is, the ``corr_shrink`` delta when that is —
        because all of them happen inside ``_base`` and are as much a part of
        what produced this F as the VIX multiplier is.
        """
        phi = self.log_scales(fit, date)
        meta = {**super().meta(fit, date),
                "vix_ratio": float(self.ratio(fit, date))}

        # One entry per labelled block, in the fit's own order. A label can
        # cover more than one block in principle, so the first column of the
        # first block carrying it is what is reported; within a block the
        # exponents are equal by construction — unless ``gamma_market`` has
        # taken the market column out of its block, which is then reported as
        # ``market`` and left out of its block's own entry.
        market = self.market_column(fit) if self.splits_market else None
        per_block = {}
        for sl, _diagonal_only, label in fit.labeled_blocks:
            columns = np.arange(len(phi))[sl]
            if market is not None and market in columns:
                per_block.setdefault("market", float(phi[market]))
                columns = columns[columns != market]
            if len(columns):
                per_block.setdefault(label, float(phi[columns[0]]))
        if len(per_block) > 1 and not np.allclose(phi, phi[0]):
            meta.update({f"vix_scale_{label}": value
                         for label, value in per_block.items()})
        else:
            meta["vix_scale"] = float(phi[0])
        # And the regime layer's own keys, empty unless it is on.
        meta.update(self.regime.meta(fit, date))
        return meta

    def _vix_scaled(self, fit: FactorFit, date) -> np.ndarray:
        """``S F_base S`` with ``S = diag(exp(phi_k / 2))`` — the VIX response alone.

        Everything ``estimate`` did before the regime layer existed, and still
        the whole of it whenever that layer is off.
        """
        F = self._base(fit, date)
        r = self.ratio(fit, date)
        g, g_tail = self.exponents(fit), self.tail_exponents(fit)
        g_calm = self.calm_exponents(fit)

        if np.array_equal(g, g_tail) and np.array_equal(g, g_calm):
            # The linear response, written in powers of r so that it is what it
            # always was, bit for bit — not exp(g log r), which need not be.
            if np.all(g == g[0]):
                # One exponent for every factor: the scalar multiplier, whether
                # it came from ``gamma`` alone, from a fit with no blocks, or
                # from per-block exponents that happen to agree.
                return float(r ** g[0]) * F
            # M_ij = r ** ((g_i + g_j) / 2), i.e. S F S with S = diag(r ** (g/2)).
            M = r ** ((g[:, None] + g[None, :]) / 2.0)
            return M * F

        # The bent response — a tail hinge, a calm hinge or both: the same
        # S F S, with S = diag(exp(phi_k / 2)), so M_ij = exp((phi_i + phi_j)
        # / 2) — again the geometric mean of what the two variances picked up,
        # so correlations and zeros survive.
        phi = vix_log_scale(np.log(r), g, g_tail, self.x0, self.width,
                            g_calm, self.x0_calm, self.width_calm)
        M = np.exp((phi[:, None] + phi[None, :]) / 2.0)
        return M * F

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        """The VIX-scaled F, then the regime layer's state-conditional variances.

        Two diagonal congruences, one after the other: the exponent's
        ``exp(phi_k / 2)`` and the layer's ``sqrt(m_k)``. They commute, each
        preserves the other's correlations and zeros, and with the layer off the
        second is the identity *object* — ``rescale`` returns what it was given —
        so this is the pre-regime estimator bit for bit.
        """
        return _ensure_psd(
            self.regime.rescale(self._vix_scaled(fit, date), fit, date))


# ---------------------------------------------------------------------------
# GJR-GARCH on daily factor returns (O-GARCH and DCC share the fits)
# ---------------------------------------------------------------------------

# Bumped whenever ``fit_factor_garch`` computes something different, so that
# entries an older version wrote to ``output/cache/factor_garch`` are recomputed
# rather than read back and quietly reused. The 2 is the live-day mask: columns
# are now fitted on the days their factor existed.
FACTOR_GARCH_VERSION = 2


@dataclass
class FactorGarchFits:
    """One window's per-factor GJR-GARCH output, in *daily* units."""
    next_var: np.ndarray        # (K,) one-step-ahead conditional variance
    std_resid: np.ndarray       # (T_d, K) standardized residuals e_t / sqrt(h_t)
    fitted: np.ndarray          # (K,) bool — False where there is no usable fit
    skipped: np.ndarray         # (K,) bool — no fit *attempted*: too few live days
    names: list                 # factor names, in column order

    @property
    def failed(self) -> np.ndarray:
        """(K,) bool — fits that were attempted and did not converge.

        The complement of ``skipped`` inside ``~fitted``, and the only half
        worth a warning: a column skipped for want of live days is the expected
        case on a model with dummy exposures, not a surprise.
        """
        return ~np.asarray(self.fitted, dtype=bool) & ~np.asarray(self.skipped, dtype=bool)


def fit_factor_garch(daily_factors: pd.DataFrame, p: int, o: int, q: int,
                     live: Optional[np.ndarray] = None) -> FactorGarchFits:
    """Fit one GJR-GARCH per factor column of a daily factor-return frame.

    Uses ``garch.fit_garch_single`` — the same routine the idiosyncratic GARCH
    fits with, which needs at least 100 observations and returns None when the
    fit fails. Those factors come back with ``fitted=False``; the caller fills
    their variance in from the EWMA estimate (and, inside a diagonal-only
    block, from the block median — ``apply_live_days``).

    **Each column is fitted on the days its factor existed.** ``live`` is the
    optional (T_d, K) daily mask ``FactorFit.live_days`` reports, and None —
    every factor model whose columns are fixed — means "every day, every
    column" and takes exactly the code path this had before the mask existed,
    bit for bit. With a mask, column k is fitted on ``daily_factors[live[:, k]]``
    rather than on the whole frame.

    The distinction is not a refinement: a dummy column that is not live at a
    date contributes a *structural zero* to every day of that week (the
    cross-sectional solve drops it, so ``DatePanel.f_daily`` is exactly 0
    there), and a GJR-GARCH fitted through runs of exact zeros does not
    estimate the factor's volatility, it estimates the volatility of a series
    that is mostly off. On the real universe that is the difference between a
    sub-industry variance of 1e-8 — the PSD floor, on a column whose 502 daily
    returns were all zero — and one of 1e-4.

    A column with fewer than ``MIN_LIVE_DAYS`` live days gets no fit at all and
    is marked ``skipped``: there is no sample to fit, and the caller pools it
    to its block's median instead. Its standardized residuals stay zero, and
    it is excluded from the DCC correlation step for the same reason.
    """
    K = daily_factors.shape[1]
    next_var = np.zeros(K)
    std_resid = pd.DataFrame(0.0, index=daily_factors.index, columns=daily_factors.columns)
    fitted = np.zeros(K, dtype=bool)
    skipped = np.zeros(K, dtype=bool)

    for k, name in enumerate(daily_factors.columns):
        column = daily_factors[[name]]
        if live is not None:
            column = column.loc[np.asarray(live, dtype=bool)[:, k]]
            if len(column) < MIN_LIVE_DAYS:
                skipped[k] = True
                continue
        _, cond_var, params = fit_garch_single(name, column, p=p, o=o, q=q)
        if cond_var is None:
            continue
        # fit_garch_single fits on returns x 100 and divides the variance back.
        r_pct = column[name].reindex(cond_var.index).values * 100.0
        h_pct = cond_var.values * 100.0 ** 2
        next_var[k] = forecast_next_variance(params, r_pct, h_pct, p, o, q) / 100.0 ** 2
        std_resid.loc[cond_var.index, name] = (r_pct - params[0]) / np.sqrt(h_pct)
        fitted[k] = True

    return FactorGarchFits(next_var=next_var, std_resid=std_resid.values,
                           fitted=fitted, skipped=skipped,
                           names=list(daily_factors.columns))


@register_factor_cov("ogarch")
class OGarchFactorCov(FactorCovEstimator):
    """GJR-GARCH variances on daily factor returns; EWMA correlations.

    Diagonal: one GJR-GARCH(p, o, q) per factor, fitted on the window's daily
    factor returns (``fit.daily_factor_returns(train_daily)``, about five times
    as many observations as the weekly panel), the one-step-ahead conditional
    variance put on the weekly scale F lives on:

        F_kk = scale_k * h_k,{T+1}

    ``scale_k`` is ``var(weekly f_k) / var(daily f_k)`` measured on the window
    and clipped to ``base.WEEKLY_SCALE_BOUNDS`` — the daily factor returns are
    mildly mean-reverting, so a fixed five over-states the level of the weekly
    forecast. Set ``weekly_scale`` to a number to use that fixed multiplier for
    every factor instead (5.0 is the i.i.d. convention).

    Off-diagonal: the correlations of the EWMA covariance of the *weekly* factor
    returns. For PCA factors the in-window sample correlation is exactly zero by
    construction, but the EWMA one is not — it weights the recent weeks more, so
    it shows where the window's fixed rotation has stopped diagonalising. Those
    are the correlations used here, deliberately, rather than an identity.

    Fits are memoised in the shared fit cache (keyed by the GARCH order, the
    window's daily dates, the factor names and a digest of the daily factor
    returns themselves, so a data refresh re-keys them) and refreshed every
    ``refit_freq`` walk-forward steps, the way ``GarchIdioVar`` does it.
    """

    def __init__(self, half_life: Optional[int] = None, p: int = 1, o: int = 1,
                 q: int = 1, refit_freq: int = 13,
                 weekly_scale: Optional[float] = None):
        self.half_life = DEFAULT_HALF_LIFE if half_life is None else int(half_life)
        self.p, self.o, self.q = p, o, q
        self.refit_freq = refit_freq
        self.weekly_scale = weekly_scale
        self._cache = None
        self._fits = None
        self._step = -1
        self._last_refit = None

    def prepare(self, data: dict, cache=None) -> None:
        self._cache = cache
        self._fits = None
        self._step = -1
        self._last_refit = None

    def _cache_key(self, daily_factors: pd.DataFrame,
                   live: Optional[np.ndarray] = None):
        """Key for one window's fits — every part stable across processes.

        ``hash()`` of the factor names is not: Python randomises string hashing
        per interpreter, so a disk cache written by one worker would miss in the
        next.

        ``FACTOR_GARCH_VERSION`` is in the key for the same reason
        ``PANEL_VERSION`` is in the characteristic panel's: what
        ``fit_factor_garch`` computes has changed, so entries a previous
        version wrote must be recomputed rather than read back. The **live
        mask** is in it too, digested, because the fits now depend on it and
        two runs can otherwise agree on every other part of the key — the same
        window, the same factor names — while disagreeing on which weeks a
        dummy column existed in (a different ``industry_min_members``, a
        different point-in-time membership table).

        The last part is the **daily factor returns themselves**
        (``cache.array_digest`` over the (T_d, K) frame that is fitted). The
        parts before it say which window, which factors and which days were
        live; only this one says what the numbers were. A price refresh moves
        the asset returns, which moves the factor returns projected out of
        them, and without this the fits made from the old ones would be served
        against the new window unchallenged — which is exactly what a
        650-column re-download did on 2026-09-21. It is one sha1 over a small
        frame (K columns, not N), paid once per refit.

        ``FACTOR_GARCH_VERSION`` is deliberately *not* bumped for the data
        digest: the version marks a change in what ``fit_factor_garch``
        computes, while the digest re-keys only the entries whose data actually
        moved and leaves the rest readable. Bumping it would discard both.
        """
        names_digest = hashlib.sha1("|".join(daily_factors.columns).encode("utf-8")).hexdigest()
        live_digest = ("all" if live is None else
                       hashlib.sha1(np.ascontiguousarray(live, dtype=np.uint8)).hexdigest())
        return ("factor_garch", FACTOR_GARCH_VERSION, self.p, self.o, self.q,
                daily_factors.index[0], daily_factors.index[-1],
                names_digest, daily_factors.shape[1], live_digest,
                array_digest(daily_factors))

    def _garch_fits(self, daily_factors: pd.DataFrame,
                    live: Optional[np.ndarray] = None) -> FactorGarchFits:
        """This window's per-factor fits: refit, or the last ones reused.

        Called exactly once per ``estimate``, which is what makes the internal
        step counter a walk-forward step counter. ``live`` is the daily live
        mask each column is fitted on (None for "every day"); it is part of the
        cache key, so a window whose dummy columns switch on and off is not
        served a fit made under a different mask.

        Between refits the previous window's fits are reused exactly as they
        always were, mask and all: a column too short to fit 13 steps ago keeps
        its block's median until the next refit. What is *not* carried over is
        liveness at the window end — ``usable_columns`` reads that off the
        current fit at every step, so a column that has just died is pooled
        immediately rather than at the next refit.
        """
        self._step += 1
        stale = self._fits is None or len(self._fits.next_var) != daily_factors.shape[1]
        due = self._last_refit is None or self._step - self._last_refit >= self.refit_freq
        if not (stale or due):
            return self._fits

        key = self._cache_key(daily_factors, live) if self._cache is not None else None
        if key is not None and key in self._cache:
            self._fits = self._cache[key]
        else:
            self._fits = fit_factor_garch(daily_factors, self.p, self.o, self.q, live)
            if key is not None:
                self._cache[key] = self._fits
        self._last_refit = self._step
        return self._fits

    def _scales(self, weekly_factors: np.ndarray, daily_factors: np.ndarray) -> np.ndarray:
        """(K,) daily-to-weekly variance scale, one per factor.

        Empirical by default; a ``weekly_scale`` given in the spec overrides it
        with the same fixed multiplier for every factor.

        Measured on the *padded* series, dead weeks and all, deliberately: a
        column live in ``T_live`` of ``T`` weeks has both its weekly and its
        daily variance diluted by the same fraction (a live week contributes
        all of its days), so the ratio of the two is the ratio the live
        observations alone would give. The column whose dilution does not
        cancel is the one too short to be fitted at all, and its scaled
        forecast is thrown away for the block median.
        """
        if self.weekly_scale is not None:
            return np.full(daily_factors.shape[1], float(self.weekly_scale))
        return empirical_weekly_scale(weekly_factors, daily_factors)

    def _weekly_variances(self, fit: FactorFit, fits: FactorGarchFits,
                          F_ewma: np.ndarray, scale: np.ndarray,
                          usable: np.ndarray) -> np.ndarray:
        """(K,) weekly factor variances: the scaled GARCH forecast, repaired.

        Two fallbacks, in order. A fit that was *attempted* and did not
        converge takes the EWMA variance, with a warning — that is the
        unexpected case and always was. Then a diagonal-only block's columns
        that switch on and off take the block median wherever the GARCH answer
        is not usable (``apply_live_days``): too few live days to fit, a failed
        fit, or dead at the window end. With no such block, or with no column
        of it ever dead, the second pass touches nothing.
        """
        var = scale * fits.next_var
        failed = fits.failed
        if failed.any():
            failed_names = [n for n, bad in zip(fits.names, failed) if bad]
            warnings.warn(
                f"GARCH fit failed for factors {failed_names} — using the EWMA "
                f"variance for them (fit_garch_single needs >= 100 daily observations).",
                UserWarning,
            )
            var[failed] = np.diag(F_ewma)[failed]
        return np.maximum(apply_live_days(var, fit, usable), VAR_FLOOR)

    def _correlations(self, fit: FactorFit, fits: FactorGarchFits,
                      F_ewma: np.ndarray, usable: np.ndarray) -> np.ndarray:
        """Correlation matrix to pair with the GARCH variances.

        ``usable`` is unused here: the EWMA correlations are computed from the
        *weekly* factor returns and carry no GARCH fit, and whatever a dead
        column's entries are, ``_apply_blocks`` discards them — the only block
        whose columns die is diagonal-only. ``dcc`` overrides this and does
        need the mask.
        """
        return correlation_from_cov(F_ewma)

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        F_ewma = ewma_cov(fit.factor_returns.values, self.half_life)
        if train_daily is None or len(train_daily) == 0:
            warnings.warn(f"{type(self).__name__} needs daily returns — "
                          f"falling back to the EWMA covariance.", UserWarning)
            return _ensure_psd(_apply_blocks(F_ewma, fit.blocks))

        daily_factors = pd.DataFrame(fit.daily_factor_returns(train_daily),
                                     index=train_daily.index, columns=fit.names)
        # Which days each column's factor existed in — None, and so no change
        # to anything below, for every model whose columns are fixed.
        live = fit.live_days(daily_factors.index)
        fits = self._garch_fits(daily_factors, live)
        usable = usable_columns(fit, fits)
        scale = self._scales(fit.factor_returns.values, daily_factors.values)
        sd = np.sqrt(self._weekly_variances(fit, fits, F_ewma, scale, usable))
        F = np.outer(sd, sd) * self._correlations(fit, fits, F_ewma, usable)
        return _ensure_psd(_apply_blocks(F, fit.blocks))


# ---------------------------------------------------------------------------
# DCC(1, 1) on the standardized residuals
# ---------------------------------------------------------------------------

def dcc_loglike_and_forecast(E: np.ndarray, Qbar: np.ndarray, a: float, b: float):
    """Gaussian correlation log-likelihood of DCC(1, 1), and the Q it ends on.

        Q_t = (1 - a - b) Qbar + a e_{t-1} e_{t-1}' + b Q_{t-1},   Q_0 = Qbar
        R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}

    with log-likelihood ``-1/2 Σ_t [log|R_t| + e_t' R_t^{-1} e_t]`` over the
    standardized residuals ``E`` (T, K). ``Q_t`` is built from observations up
    to ``t - 1``, so scoring ``e_t`` under it is a one-step-ahead forecast; the
    Q returned after the last update is the forecast ``Q_{T+1}``.

    Returns ``(loglike, Q_next)``; the log-likelihood is ``-inf`` if the
    recursion leaves the correlation matrix non-positive-definite.
    """
    Q = Qbar.copy()
    loglike = 0.0
    for e in E:
        R = correlation_from_cov(Q)
        sign, logdet = np.linalg.slogdet(R)
        if sign <= 0 or not np.isfinite(logdet):
            return -np.inf, Q
        loglike -= 0.5 * (logdet + e @ np.linalg.solve(R, e))
        Q = (1 - a - b) * Qbar + a * np.outer(e, e) + b * Q
    return loglike, Q


def dcc_correlation_forecast(std_resid: np.ndarray) -> np.ndarray:
    """One-step-ahead DCC(1, 1) correlation matrix R_{T+1}.

    Correlation targeting: ``Qbar`` is the sample correlation of the
    standardized residuals, and only ``(a, b)`` are estimated — by maximising
    the log-likelihood above with L-BFGS-B under ``a, b >= 0`` and
    ``a + b < 1``, started at the usual (0.02, 0.95).

    Raises ``RuntimeError`` if the optimiser does not converge, which is the
    caller's signal to fall back to a simpler correlation estimate.
    """
    E = np.asarray(std_resid, dtype=float)
    Qbar = np.atleast_2d(np.corrcoef(E, rowvar=False))

    def negative_loglike(theta):
        a, b = theta
        if a + b >= 0.999:            # outside the stationarity region
            return 1e10
        loglike, _ = dcc_loglike_and_forecast(E, Qbar, a, b)
        return -loglike if np.isfinite(loglike) else 1e10

    result = minimize(negative_loglike, np.array([0.02, 0.95]), method="L-BFGS-B",
                      bounds=[(0.0, 0.5), (0.0, 0.999)])
    a, b = result.x
    if not result.success or a + b >= 1.0 or not np.isfinite(result.fun):
        raise RuntimeError(f"DCC (a, b) did not converge: {result.message}")

    _, Q_next = dcc_loglike_and_forecast(E, Qbar, a, b)
    return correlation_from_cov(Q_next)


@register_factor_cov("dcc")
class DCCFactorCov(OGarchFactorCov):
    """O-GARCH variances with DCC(1, 1) correlations.

    The variances are exactly ``ogarch``'s — one GJR-GARCH per factor on daily
    factor returns, the one-step-ahead forecast on the same empirical weekly
    scale. The correlations come from a DCC(1, 1) recursion on the same fits'
    standardized residuals rather than from an EWMA of weekly returns, so they
    move with the daily data too: ``F = D R_{T+1} D`` with
    ``D = diag(sqrt(scale_k h_k,{T+1}))``.

    The installed ``arch`` (8.0) ships no multivariate models, so the DCC step
    is the plain implementation in ``dcc_correlation_forecast`` above. If its
    optimiser does not converge, this falls back to ``ogarch``'s EWMA
    correlations with a warning.

    **The recursion is run inside each full block, not across all K factors.**
    A fit that reports no blocks is one system and is fitted as one, which is
    what this always did. A fit that reports blocks says its blocks are
    uncorrelated by construction and that a diagonal-only block keeps no
    correlations at all — so those entries are discarded by ``_apply_blocks``
    whatever the DCC says, and including their columns in the joint likelihood
    only distorts the ``(a, b)`` that the kept entries are built from. Under
    the default characteristic model that is the difference between estimating
    two numbers from a 61-dimensional likelihood, 43 of whose dimensions are
    thrown away, and estimating them from the 18-dimensional one that is kept.

    It is also what makes the estimate well-defined at all once dummy columns
    are in play. A column that is dead through the window has an all-zero
    standardized-residual series; ``np.corrcoef`` gives its row of ``Qbar``
    NaN, every evaluation of the log-likelihood comes back ``-inf``, the
    optimiser terminates at its start point, and the "estimated" ``(a, b)`` is
    the literal ``(0.02, 0.95)`` it was seeded with — silently, since the
    result reports success. Restricting the fit to the full blocks, and inside
    them to the columns with a usable GARCH fit, removes the zero columns that
    cause it.
    """

    def _correlations(self, fit: FactorFit, fits: FactorGarchFits,
                      F_ewma: np.ndarray, usable: np.ndarray) -> np.ndarray:
        """DCC(1, 1) inside each full block; identity everywhere else.

        Columns left out — a diagonal-only block's, and any column of a full
        block whose GARCH fit is not usable — keep zero correlation with
        everything and 1 on the diagonal, which is what the block structure
        already says about them.
        """
        R = np.eye(len(F_ewma))
        for sl, diagonal_only in (fit.blocks or [(slice(None), False)]):
            if diagonal_only:
                continue
            columns = np.flatnonzero(usable[sl]) + (sl.start or 0)
            if len(columns) < 2:
                continue
            block = np.ix_(columns, columns)
            try:
                R[block] = dcc_correlation_forecast(fits.std_resid[:, columns])
            except Exception as exc:
                warnings.warn(f"DCC correlation fit failed ({exc}) — "
                              f"using the EWMA correlations instead.", UserWarning)
                R[block] = correlation_from_cov(F_ewma[block])
        return R
