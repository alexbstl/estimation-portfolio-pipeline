"""
Factor covariance estimators: F_t (K, K) for one window.

``sample`` and ``macro`` read the window's weekly factor returns. ``vix`` is the
only one that looks outside the return panel: it scales F by where the VIX sits
relative to the same window — the whole of it by one exponent, or each of the
factor model's blocks by its own, with the named block's response optionally
steepened below a calm knot (a softplus hinge).

``sample`` and everything built on it can additionally shrink a *full* block of
F — its eigenvalues (``eig_shrink``) or, with the variances left exactly as
they are, its correlations: toward the identity by a constant
(``corr_shrink``), or per direction by raising the small eigenvalues of the
block's own correlation matrix (``corr_eig_shrink``). All three are off in the
constructor; the spec turns the first two on by default.

Every estimator here imposes the factor model's block structure
(``_apply_blocks``), and re-estimates a *diagonal-only* block's variances for
columns that switch on and off with the cross-section — which only a model with
dummy exposures, the characteristic model's sub-industry block, ever has — over
the weeks each column existed (``apply_live_weeks``). A column with no history
of its own in this window takes the median of its block's estimable variances
rather than a number built out of structural zeros.

Options that were built here, scored and rejected — Ledoit-Wolf linear
shrinkage, the ``ewma`` / ``ogarch`` / ``dcc`` estimators, the regime layer,
the tail hinge and the market / industry exponent splits — are listed with the
numbers that rejected them in ``docs/decisions.md``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from ..data.macro import available_macro
from .base import make_registry
from .factor_models import FactorFit
from .shrinkage import nonlinear_eigenvalue_shrinkage


class FactorCovEstimator(ABC):
    def prepare(self, data: dict, cache=None) -> None:
        """Called once before the walk-forward loop.

        ``cache`` is the shared dict-like fit cache (a dict, or
        ``pipeline.cache.DiskCache``); no built-in factor covariance estimator
        fits anything expensive enough to memoise, so all of them ignore it.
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
    direction the dispersion-bias literature (James-Stein shrinkage of the
    leading eigenvector) is aimed at, so leaving it alone keeps two
    corrections from competing over the same number. Everything here is about the *bulk*: the 17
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
    also, as for F, the direction the dispersion-bias literature is aimed at,
    so leaving it alone keeps two corrections from competing over one number. And it is the same argument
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

    **Optional shrinkages of a full block, and only of a full block.** A
    diagonal-only block is diagonal by construction and shrinking it would
    invent correlations the factor model says are not there; shrinking across
    blocks would do the same between blocks. So every one of them acts inside
    each full block — under the default characteristic model that is the
    18 x 18 market + sectors + styles block, the sub-industries and the
    residual PCs being diagonal-only.

    ``eig_shrink: "nonlinear"`` is the Ledoit-Wolf (2020) nonlinear shrinkage:
    the eigenvectors are kept and each eigenvalue is replaced by its own
    asymptotically optimal value, which raises the small ones and barely moves
    the well-separated large ones (``shrink_block_eigenvalues``, which also
    keeps ``lam_1`` exactly).

    **``corr_shrink`` is a different question.** ``eig_shrink`` is a statement
    about the block's *eigenvalues*, which is to say about how much variance
    each direction carries. ``corr_shrink`` leaves every variance alone and
    weakens the *correlations*, pulling the block's correlation matrix a
    constant fraction ``delta`` of the way toward the identity
    (``shrink_block_correlations``). The two compose — they move different
    things, and the eigenvalue step runs first, so the correlations that are
    shrunk are the shrunk block's.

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
    first, then R's, then the constant delta. It is **off by default**: 18 directions fitted from 104 weeks is a great deal of freedom
    for the data behind it, which is what the overfitting checks in the README
    are for.
    """

    def __init__(self, eig_shrink: str = "none", corr_shrink: float = 0.0,
                 corr_eig_shrink: str = "none",
                 corr_eig_exempt_leading: bool = True):
        if eig_shrink not in EIG_SHRINK_METHODS:
            raise ValueError(f"factor_cov.eig_shrink must be one of "
                             f"{list(EIG_SHRINK_METHODS)}, got {eig_shrink!r}")
        if corr_eig_shrink not in CORR_EIG_SHRINK_METHODS:
            raise ValueError(f"factor_cov.corr_eig_shrink must be one of "
                             f"{list(CORR_EIG_SHRINK_METHODS)}, got "
                             f"{corr_eig_shrink!r}")
        corr_shrink = float(corr_shrink)
        if not 0.0 <= corr_shrink <= 1.0:
            raise ValueError(f"factor_cov.corr_shrink is the fraction of the "
                             f"way a full block's correlation matrix is pulled "
                             f"toward the identity, so it must lie in [0, 1]; "
                             f"got {corr_shrink}")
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
        return self._shrink_full_block(np.atleast_2d(np.cov(fr_block.T)),
                                       len(fr_block))

    @property
    def shrinks_full_blocks(self) -> bool:
        """Whether any full-block shrinkage is on at all.

        The guard that keeps every default path exactly what it was: with all
        three off there is nothing to apply and the base covariance is returned
        untouched rather than rebuilt block by block.
        """
        return bool(self.eig_shrink != "none"
                    or self.corr_eig_shrink != "none" or self.corr_shrink)

    def _shrink_full_block(self, S: np.ndarray, T: int) -> np.ndarray:
        """The three shrinkages that act on a finished block covariance.

        ``T`` is the number of weekly observations the block was estimated
        from, which the two eigenvalue steps need and the constant correlation
        step does not. Kept apart from ``_full_block`` so that an F assembled
        some other way (the EWMA base) can be shrunk the same way afterwards.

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
                 ridge_alpha: float = 0.0, eig_shrink: str = "none"):
        super().__init__(eig_shrink=eig_shrink)
        self.window = window
        self.n_factors = n_factors
        self.ridge_alpha = ridge_alpha
        self._macro = None
        self._macro_diffs = None

    def prepare(self, data: dict, cache=None) -> None:
        macro = data.get("macro")
        if macro is None or macro.empty:
            raise ValueError("factor_cov.method='macro' requires macro data")
        # Every column re-dated to when it could be read, so the regression
        # and the week's prediction use only what was published by ``date``.
        macro = available_macro(macro, macro.columns,
                                lag=data.get("availability_lag", True))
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
# Block structure and the EWMA base
# ---------------------------------------------------------------------------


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


def _ewma_base(fit: FactorFit, half_life: int) -> np.ndarray:
    """The EWMA covariance of a window's factor returns, with the model's shape imposed.

    ``vix``'s ``half_life`` path: the exponentially weighted covariance,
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


# ---------------------------------------------------------------------------
# VIX-scaled F
# ---------------------------------------------------------------------------

def softplus(z: np.ndarray) -> np.ndarray:
    """``log(1 + exp(z))``, the smooth hinge, without overflowing.

    Computed as ``logaddexp(0, z)``, which is ``z`` plus a correction for large
    ``z`` instead of exponentiating it first, so the far end of the VIX curve
    below is finite rather than ``inf``.
    """
    return np.logaddexp(0.0, z)


def calm_excess_log_scale(x, g, g_calm, x0_calm: float, width: float):
    """``- (g_calm - g) w softplus((x0_calm - x) / w)`` — the calm-side term.

    Negligible (exponentially) *above* the calm knot and linear below it,
    adding ``(g_calm - g)(x - x0_calm)`` far below. Added to ``g x`` it gives a
    curve whose slope is ``g_calm`` far below the knot and ``g`` above it,
    which for ``g_calm >= g`` means a *steeper* response on the calm side: the
    further the VIX sits below its window median, the harder the factor
    variances are discounted.

    Its second derivative in x is ``-(g_calm - g) / w * sigmoid'(.) <= 0``, so
    the curve is **concave** there and flattens into the straight line ``g x``
    as x approaches the knot. The slope is
    ``g + (g_calm - g) sigmoid((x0_calm - x) / w)``, which stays between ``g``
    and ``g_calm``: non-negative whenever both are, so the multiplier still
    rises with the VIX ratio everywhere.

    It is not zero at its own knot — ``w log 2`` there, with a minus sign — so
    the curve sits a little *below* the straight line at ``x = x0_calm`` and
    rejoins it a few widths above. ``g_calm == g`` makes it identically zero.
    ``g`` and ``g_calm`` may be scalars or (K,) arrays.
    """
    return -(g_calm - g) * width * softplus((x0_calm - x) / width)


def vix_log_scale(x, g, g_calm, x0_calm: float, width_calm: float):
    """The two-slope response: ``g_calm`` below the calm knot, ``g`` above it.

        phi(x) = g x - (g_calm - g) wc softplus((x0_calm - x) / wc)

    the log of the multiplier a factor *variance* gets at log VIX-ratio ``x``.
    With ``g_calm == g`` this is exactly ``g x``.
    """
    return g * x + calm_excess_log_scale(x, g, g_calm, x0_calm, width_calm)


def vix_ratio_at(vix: pd.Series, date, start) -> float:
    """``VIX_t / median(VIX over [start, date])``, or 1.0 when there is no history.

    ``VIX_t`` is the last daily quote on or before ``date``. ``vix`` should be
    dated by availability (``data.macro.available_macro``), as the ``vix``
    factor covariance hands it in, so that quote is one that had been
    published by ``date``. 1.0 is "nothing to say" — the ratio at which every
    exponent's multiplier is 1.
    """
    if vix is None or date is None:
        return 1.0
    window = vix.loc[start:date]
    history = window if len(window) else vix.loc[:date]
    if len(history) == 0:
        return 1.0
    median = float(history.median())
    latest = float(history.iloc[-1])
    if not (median > 0 and np.isfinite(latest)):
        return 1.0
    return float(latest / median)


@register_factor_cov("vix")
class VixScaledFactorCov(SampleFactorCov):
    """Sample (or EWMA) F scaled by where the VIX stands in the window.

        F = ((VIX_t / median(VIX over the window)) ** gamma) * F_base

    ``F_base`` is the block-aware sample covariance of the window's weekly
    factor returns — the same matrix ``sample`` returns, full-block shrinkages
    included — or, when ``half_life`` is set, the EWMA covariance at that
    half-life in weeks.

    Every trailing estimator answers "how variable were the factors over the
    window that just ended". The VIX answers a different question: what the
    option market expects of the *next* month. It is the one forward-looking
    input the pipeline has, and this is the cheapest way to use it.

    ``VIX_t`` is the last daily VIX quote on or before the rebalance date, and
    the median is taken over the daily quotes the window spans (its first
    factor-return date to ``date``), so the multiplier is 1 whenever the VIX is
    at its own window median. ``gamma`` is the exponent: 1.0 moves the factor
    *variance* one-for-one with the VIX ratio, 0.5 moves the volatility with it.

    **Only F is scaled — never D.** The idiosyncratic variances are whatever
    their own estimator made them, so none of the exponents below is about the
    idiosyncratic residual: each names a block of F.

    **One exponent per block of F.** ``gamma_named`` covers the named
    characteristic block (market, sectors, styles) and the sub-industry block,
    ``gamma_pca`` the residual PCA block; either left unset falls back to
    ``gamma``, and a model reporting no blocks at all (plain PCA) takes
    ``gamma`` for every factor. They are applied as a diagonal rescaling

        S = diag(r ** (g_k / 2)),   F_t = S F_base S,   r = VIX_t / median

    so every correlation of ``F_base`` is preserved (the off-diagonals pick up
    ``r ** ((g_i + g_j) / 2)``), every zero survives — the block structure and
    any diagonal-only block are untouched — and equal exponents reproduce the
    scalar multiplier term by term. The split is by block *label*
    (``FactorFit.labeled_blocks``), not position.

    **A steeper response below a calm knot.** An equal-weighted 104-week base
    F carries the stress weeks behind a calm window, and ``r ** 1.25`` at a
    typical calm ratio of 0.72 does not take them out (the market factor's
    bias was 0.52 in the calmest VIX quintile against 0.99 in the stressed
    one). So the log multiplier is optionally bent below a calm knot:

        phi_k(x) = g_k x - (g_calm_k - g_k) wc softplus((x0c - x) / wc)
        x = log r,   x0c = log(knot_calm),   wc = width_calm

    slope ``g_calm_k`` far below the knot and ``g_k`` above it — a concave
    bend, still increasing in r (``calm_excess_log_scale``). ``gamma_calm``
    sets it for every block, ``gamma_calm_named`` / ``gamma_calm_pca`` per
    block; each falls back to ``gamma_calm`` and then to the block's own
    ``g_k``, which is no bend at all. The sub-industry block takes
    ``gamma_named`` on the body but *not* ``gamma_calm_named``: its calm error
    runs the other way (pooled calm bias 1.10 against the market's 0.62), so
    it keeps one straight line unless ``gamma_calm`` is set. Where no bend is
    asked for the estimator keeps the power-of-r path, bit for bit.

    ``FactorCovSpec`` defaults ``gamma_named: 1.25``, ``gamma_pca: 0.75`` and
    ``gamma_calm_named: 2.5``; see its docstring and the README for what they
    were fitted on.
    """

    def __init__(self, gamma: float = 1.0, half_life: Optional[int] = None,
                 eig_shrink: str = "none", corr_shrink: float = 0.0,
                 corr_eig_shrink: str = "none",
                 corr_eig_exempt_leading: bool = True,
                 gamma_named: Optional[float] = None,
                 gamma_pca: Optional[float] = None,
                 gamma_calm: Optional[float] = None,
                 gamma_calm_named: Optional[float] = None,
                 gamma_calm_pca: Optional[float] = None,
                 knot_calm: float = 1.0, width_calm: float = 0.1):
        super().__init__(eig_shrink=eig_shrink, corr_shrink=corr_shrink,
                         corr_eig_shrink=corr_eig_shrink,
                         corr_eig_exempt_leading=corr_eig_exempt_leading)
        self.gamma = float(gamma)
        self.gamma_named = None if gamma_named is None else float(gamma_named)
        self.gamma_pca = None if gamma_pca is None else float(gamma_pca)
        self.gamma_calm = None if gamma_calm is None else float(gamma_calm)
        self.gamma_calm_named = (None if gamma_calm_named is None
                                 else float(gamma_calm_named))
        self.gamma_calm_pca = (None if gamma_calm_pca is None
                               else float(gamma_calm_pca))
        self.knot_calm = float(knot_calm)
        self.width_calm = float(width_calm)
        if self.knot_calm <= 0:
            raise ValueError(f"factor_cov 'vix': knot_calm must be a positive "
                             f"VIX ratio, got {self.knot_calm}")
        if self.width_calm <= 0:
            raise ValueError(f"factor_cov 'vix': width_calm must be positive "
                             f"(it is the log-ratio distance the slope rolls "
                             f"over), got {self.width_calm}")
        self.half_life = None if half_life is None else int(half_life)
        self._vix = None

    @property
    def x0_calm(self) -> float:
        """The calm knot in log-ratio units — below it the response steepens."""
        return float(np.log(self.knot_calm))

    def prepare(self, data: dict, cache=None) -> None:
        macro = data.get("macro")
        if macro is None or macro.empty or "vix" not in macro.columns:
            raise ValueError("factor_cov.method='vix' requires a 'vix' column "
                             "in the macro data")
        # Re-dated to when each close could be read (FRED posts it the next
        # business day), so ``vix.loc[:date]`` is what was known at ``date``.
        vix = available_macro(macro, ["vix"],
                              lag=data.get("availability_lag", True))["vix"]
        vix = pd.to_numeric(vix, errors="coerce").dropna()
        vix = vix[vix > 0]
        if vix.empty:
            raise ValueError("factor_cov.method='vix' found no positive VIX "
                             "observations in the macro data")
        self._vix = vix

    def _base(self, fit: FactorFit, date) -> np.ndarray:
        """``F_base`` before the VIX multiplier: the sample F, or the EWMA one.

        The full-block shrinkages apply to either: on the sample path they are
        built in (``_full_block``); on the EWMA path they are applied to the
        full blocks of ``_ewma_base`` afterwards (``shrink_built_blocks``).
        """
        if self.half_life is None:
            return super().estimate(fit, date)
        return _ensure_psd(self.shrink_built_blocks(
            _ewma_base(fit, self.half_life), fit))

    def ratio(self, fit: FactorFit, date) -> float:
        """``VIX_t / median(VIX over the window)`` for this window, or 1."""
        return vix_ratio_at(self._vix, date, fit.factor_returns.index[0])

    def scale(self, fit: FactorFit, date) -> float:
        """The ``gamma``-only multiplier for this window's F, or 1.

        Describes what ``estimate`` does only when every factor's exponents
        resolve to ``gamma`` (a model with no blocks, or exponents that agree);
        otherwise ``exponents`` / ``calm_exponents`` describe it.
        """
        r = self.ratio(fit, date)
        g_calm = self.gamma if self.gamma_calm is None else self.gamma_calm
        if g_calm == self.gamma:
            return float(r ** self.gamma)
        return float(np.exp(vix_log_scale(np.log(r), self.gamma, g_calm,
                                          self.x0_calm, self.width_calm)))

    @staticmethod
    def _by_block(fit: FactorFit, named: float, industry: float,
                  pca: float, default: float) -> np.ndarray:
        """(K,) laid out by the factor model's labelled blocks.

        ``named`` over the named block, ``industry`` over the characteristic
        model's sub-industry block, ``pca`` over the residual PCA one, and
        ``default`` anywhere the blocks do not reach. A fit reporting no blocks
        (plain PCA) takes ``default`` throughout. A fit that reports blocks but
        no labels is labelled by position — first block named, the rest PCA —
        so no fit is ever labelled ``industry`` by accident.
        """
        K = fit.factor_returns.shape[1]
        out = np.full(K, default)
        if not fit.blocks:
            return out
        for_label = {"pca": pca, "industry": industry}
        for sl, _diagonal_only, label in fit.labeled_blocks:
            out[sl] = for_label.get(label, named)
        return out

    def exponents(self, fit: FactorFit) -> np.ndarray:
        """(K,) per-factor body exponent ``g_k`` on the VIX ratio.

        ``gamma_named`` over the named and sub-industry blocks, ``gamma_pca``
        over the residual PCA one, each falling back to ``gamma`` when unset,
        as does every column of a fit that reports no blocks.
        """
        g_named = self.gamma if self.gamma_named is None else self.gamma_named
        g_pca = self.gamma if self.gamma_pca is None else self.gamma_pca
        return self._by_block(fit, g_named, g_named, g_pca, self.gamma)

    def calm_exponents(self, fit: FactorFit) -> np.ndarray:
        """(K,) per-factor calm exponent ``g_calm_k``, laid out like ``exponents``.

        ``gamma_calm_named`` / ``gamma_calm_pca`` per block, each falling back
        to ``gamma_calm`` and then to the block's own ``g_k`` — the last of
        which makes the calm term vanish, so an unset calm side returns exactly
        ``exponents(fit)``. The sub-industry block has no per-block field: it
        takes ``gamma_calm`` if that is set and its own ``g_k`` otherwise (see
        the class docstring for why it is kept off ``gamma_calm_named``).
        """
        def calm(g: float, block_calm: Optional[float]) -> float:
            if block_calm is not None:
                return block_calm
            return self.gamma_calm if self.gamma_calm is not None else g

        g_named = self.gamma if self.gamma_named is None else self.gamma_named
        g_pca = self.gamma if self.gamma_pca is None else self.gamma_pca
        return self._by_block(fit, calm(g_named, self.gamma_calm_named),
                              calm(g_named, None),
                              calm(g_pca, self.gamma_calm_pca),
                              calm(self.gamma, None))

    def log_scales(self, fit: FactorFit, date) -> np.ndarray:
        """(K,) log multiplier ``phi_k`` on each factor's *variance* at this step.

        Written in logs throughout, which on the linear path can differ from
        ``estimate``'s power-of-r in the last bit — it is a diagnostic, and
        ``estimate`` keeps the exact path deliberately.
        """
        return vix_log_scale(np.log(self.ratio(fit, date)), self.exponents(fit),
                             self.calm_exponents(fit), self.x0_calm,
                             self.width_calm)

    def meta(self, fit: FactorFit, date) -> dict:
        """Where the VIX stood and what it did to F, per step.

        ``vix_ratio`` is ``VIX_t / median(VIX over the window)``, and the scales
        are the *log* multipliers on the factor variances: one number,
        ``vix_scale``, when every factor gets the same one; otherwise one per
        labelled block — ``vix_scale_named``, ``vix_scale_industry``,
        ``vix_scale_pca`` — the exponents being constant within a block. The
        default ``gamma_calm_named: 2.5`` tells the sub-industry block apart
        from the named one below the calm knot, which is why
        ``vix_scale_industry`` appears under the default model.

        The base estimator's own keys (``eig_*``, ``corr_eig_*``,
        ``corr_shrink``) come along, all of them being part of what produced
        this F.
        """
        phi = self.log_scales(fit, date)
        meta = {**super().meta(fit, date),
                "vix_ratio": float(self.ratio(fit, date))}
        per_block = {}
        for sl, _diagonal_only, label in fit.labeled_blocks:
            columns = np.arange(len(phi))[sl]
            if len(columns):
                per_block.setdefault(label, float(phi[columns[0]]))
        if len(per_block) > 1 and not np.allclose(phi, phi[0]):
            meta.update({f"vix_scale_{label}": value
                         for label, value in per_block.items()})
        else:
            meta["vix_scale"] = float(phi[0])
        return meta

    def estimate(self, fit: FactorFit, date, train_daily: pd.DataFrame = None) -> np.ndarray:
        """``S F_base S`` with ``S = diag(exp(phi_k / 2))``."""
        F = self._base(fit, date)
        r = self.ratio(fit, date)
        g, g_calm = self.exponents(fit), self.calm_exponents(fit)

        if np.array_equal(g, g_calm):
            # The linear response, written in powers of r so that it is what it
            # always was, bit for bit — not exp(g log r), which need not be.
            if np.all(g == g[0]):
                # One exponent for every factor: the scalar multiplier.
                return _ensure_psd(float(r ** g[0]) * F)
            # M_ij = r ** ((g_i + g_j) / 2), i.e. S F S with S = diag(r ** (g/2)).
            M = r ** ((g[:, None] + g[None, :]) / 2.0)
            return _ensure_psd(M * F)

        # The calm hinge: the same S F S with S = diag(exp(phi_k / 2)), so
        # M_ij = exp((phi_i + phi_j) / 2) — the geometric mean of what the two
        # variances picked up, so correlations and zeros survive.
        phi = vix_log_scale(np.log(r), g, g_calm, self.x0_calm, self.width_calm)
        M = np.exp((phi[:, None] + phi[None, :]) / 2.0)
        return _ensure_psd(M * F)
