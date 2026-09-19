"""
The k-frame presentation of a factor covariance.

A factor model says ``Sigma = B F B' + diag(D)`` with B an arbitrary (N, K)
exposure matrix and F an arbitrary (K, K) factor covariance. The *k-frame*
presentation says the same thing in the only coordinates the matrix itself
picks out:

    Sigma = Q Lambda Q' + diag(D),   Q'Q = I_k,   Lambda = diag(lambda_1..k)

Q's columns are the eigenvectors of the rank-k matrix ``B F B'`` and Lambda its
nonzero eigenvalues. Nothing about Sigma changes — the two expressions are the
same matrix to machine precision — but the model is now a sum of k orthogonal
directions with a variance each, which is what makes a *per-direction* bias
decomposition possible (see ``pipeline/risk_diagnostics.py::direction_bias``)
and what lets a rank rule or an eigenvector shrinkage act on one direction at a
time.

**The rotation, without an N x N matrix.** ``B F B'`` is (N, N) and N is in the
hundreds, but its rank is at most K, so its eigenstructure can be read off a
(K, K) matrix. Write ``F = C C'`` (Cholesky, or an eigen square root when F is
singular). Then

    B F B' = (B C)(B C)'

and the nonzero eigenvalues of ``(B C)(B C)'`` are those of the K x K Gram
matrix ``M = C' B' B C``, which is the same product the other way round. With
``M = V Lambda V'`` its eigendecomposition,

    Q = B C V Lambda^{-1/2}

is orthonormal — ``Q'Q = Lambda^{-1/2} V' M V Lambda^{-1/2} = I`` — and

    Q Lambda Q' = B C V V' C' B' = B C C' B' = B F B'.

Only K x K work, never N x N.

**Frame factor returns.** The factor returns have to be re-expressed in the new
coordinates or the alpha basis built from this estimate would be nonsense. The
transform is

    f_frame = f_named @ (B' Q),        i.e.  f_frame_t = Q' (B f_named_t)

which is the projection of the model's own systematic return ``B f_t`` onto
each frame direction. It is the right one on both counts:

* it reproduces the same systematic return, ``Q f_frame_t = Q Q' B f_named_t =
  B f_named_t`` (Q Q' is the identity on the column space of B); and
* its in-window covariance is exactly Lambda when F is the sample covariance of
  ``f_named``: ``cov(f_frame) = Q' B F B' Q = Q' (Q Lambda Q') Q = Lambda``.

(The transform ``C V Lambda^{-1/2}`` maps *loadings*, not factor returns —
``B (C V Lambda^{-1/2}) = Q`` — which is why the exposure path is rotated with
that one and the factor returns with ``B' Q``.)

**Rank selection.** ``rank: mp`` drops the frame directions whose eigenvalue is
below the Marchenko-Pastur noise edge for a pure-noise panel of the same shape
(Marchenko & Pastur 1967),

    lambda_+ = sigma^2 (1 + sqrt(N / T))^2 * mp_scale

with ``sigma^2`` the mean specific variance (the level of the noise the factor
block sits on) and T the window length in weeks. The dropped directions are not
thrown away: their variance is folded into the specific variances as
``D += diag(Q_drop Lambda_drop Q_drop')``, so ``trace(Sigma)`` is unchanged and
only the *correlation* they implied is given up.

**Shrinkage hook.** ``shrink`` names a registered callable
``(Q, Lambda, T, N, D) -> (Q', Lambda')`` that runs after rank selection. See
``register_frame_shrinkage`` below and the EXTENDING note on registering one
from a notebook.

Off by default: with ``frame.enabled: false`` (the default) nothing in this
module runs and Sigma is exactly what the components built.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .base import project_daily
from .shrinkage import eigenvector_noise_variance, jse_shrink_eigenvector

# An eigenvalue of the K x K Gram matrix at or below ``EIG_TOL_SCALE * K * eps *
# lambda_max`` is a numerical zero: that direction carries no variance and is
# not part of the frame at all (B rank-deficient, or F singular).
EIG_TOL_SCALE = 1.0

# A re-orthonormalised leading vector shorter than this has been shrunk into the
# span of the other frame directions and is no longer a direction of its own;
# the shrinkage is then skipped rather than producing a random vector.
MIN_VECTOR_NORM = 1e-10


# ---------------------------------------------------------------------------
# The rotation
# ---------------------------------------------------------------------------

def _cov_sqrt(F: np.ndarray) -> np.ndarray:
    """A matrix C with ``C C' = F``: the Cholesky factor, or an eigen square root.

    ``factor_cov: sample`` on a short window, and any block-diagonal F with an
    empty block, can be singular or a hair indefinite, which Cholesky refuses.
    The eigen square root ``C = U diag(sqrt(max(s, 0)))`` is the fallback and
    reproduces F exactly up to the clipped negative eigenvalues.
    """
    try:
        return np.linalg.cholesky(F)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(F)
        return vectors * np.sqrt(np.maximum(values, 0.0))


def _fix_signs(Q: np.ndarray) -> np.ndarray:
    """Flip each column so its largest-magnitude entry is positive.

    An eigenvector is defined up to a sign and LAPACK's choice is not stable
    across platforms or across two calls on nearly equal matrices. Pinning it
    makes the frame — and every per-direction diagnostic keyed to it —
    reproducible.
    """
    leading = np.argmax(np.abs(Q), axis=0)
    signs = np.sign(Q[leading, np.arange(Q.shape[1])])
    signs[signs == 0] = 1.0
    return Q * signs


def eigenframe(B: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(Q, lambda)``: the orthonormal eigenframe of ``B F B'``, descending.

    Computed through the K x K Gram matrix ``C' B' B C`` with ``F = C C'`` —
    see the module docstring. ``Q`` is (N, k) with ``Q'Q = I`` and
    ``Q diag(lambda) Q' = B F B'`` to machine precision; k is the number of
    strictly positive eigenvalues, so a rank-deficient B or a singular F simply
    yields a narrower frame.
    """
    B = np.asarray(B, dtype=float)
    C = _cov_sqrt(np.asarray(F, dtype=float))
    gram = C.T @ (B.T @ B) @ C
    gram = 0.5 * (gram + gram.T)

    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]

    tol = EIG_TOL_SCALE * len(values) * np.finfo(float).eps * max(values[0], 0.0)
    keep = values > max(tol, 0.0)
    if not keep.any():
        raise ValueError(
            "B F B' has no positive eigenvalue — there is no frame to present. "
            "Check that the factor covariance is not identically zero.")

    lam = values[keep]
    Q = _fix_signs(B @ C @ vectors[:, keep] / np.sqrt(lam))
    return Q, lam


def frame_coordinates(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``W = B' Q``: the (K, k) map from named factor returns to frame ones.

    ``f_frame = f_named @ W``. See the module docstring for why this is the
    transform that both reproduces ``B f_named`` and has covariance Lambda.
    """
    return np.asarray(B, dtype=float).T @ Q


# ---------------------------------------------------------------------------
# Rank selection
# ---------------------------------------------------------------------------

def mp_noise_edge(sigma_sq: float, N: int, T: int, scale: float = 1.0) -> float:
    """The Marchenko-Pastur upper edge ``sigma^2 (1 + sqrt(N/T))^2 * scale``.

    For a T x N panel of i.i.d. noise with variance ``sigma^2``, the sample
    covariance eigenvalues fill ``[sigma^2 (1 - sqrt(N/T))^2,
    sigma^2 (1 + sqrt(N/T))^2]`` as N, T grow with N/T fixed (Marchenko &
    Pastur 1967). An eigenvalue below the upper edge is one a pure-noise panel
    of the same shape would have produced anyway, so it carries no evidence of
    a factor. ``scale`` moves the bar: above 1 is stricter, below 1 permissive.
    """
    return float(sigma_sq) * (1.0 + np.sqrt(N / T)) ** 2 * float(scale)


def mp_rank(Q: np.ndarray, lam: np.ndarray, D_diag: np.ndarray, T: int,
            scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Drop the sub-edge frame directions into D; return ``(Q, lambda, D, info)``.

    ``sigma^2`` is ``mean(D_diag)``, the level of the specific variance the
    factor block sits on — the scale a noise eigenvalue would be measured
    against, and the only noise level the model itself states.

    The dropped directions' variance is folded into the specific variances,
    ``D += diag(Q_drop Lambda_drop Q_drop') = (Q_drop^2) lambda_drop``, so
    ``trace(Sigma)`` is preserved exactly and each asset keeps the total
    variance the model gave it; what is given up is the *correlation* those
    directions implied. The leading direction is never dropped — a model with
    no factor at all is not a presentation of this one.
    """
    N = len(D_diag)
    sigma_sq = float(np.mean(D_diag))
    edge = mp_noise_edge(sigma_sq, N, T, scale)

    keep = lam >= edge
    if not keep.any():
        keep = np.zeros_like(lam, dtype=bool)
        keep[0] = True

    dropped = lam[~keep]
    D_new = np.asarray(D_diag, dtype=float) + (Q[:, ~keep] ** 2) @ dropped
    info = {"mp_edge": edge, "mp_sigma_sq": sigma_sq, "mp_T": int(T),
            "dropped": dropped.copy()}
    return Q[:, keep], lam[keep], D_new, info


# ---------------------------------------------------------------------------
# Shrinkage hook registry
# ---------------------------------------------------------------------------

_FRAME_SHRINKAGES: dict[str, Callable] = {}


def register_frame_shrinkage(name: str):
    """Register a frame shrinkage callable under ``name``.

    The callable takes ``(Q, Lambda, T, N, D)`` — the (N, k) orthonormal frame,
    the (k,) eigenvalues, the window length in weeks, the number of assets and
    the (N,) specific variances — and returns ``(Q', Lambda')``. It runs after
    rank selection, so k is already the active count.

    Whatever it returns is used as-is, so a hook that breaks orthonormality
    breaks the presentation; re-orthonormalise before returning (see
    ``_reorthonormalise_leading``).
    """
    def decorator(fn: Callable) -> Callable:
        if name in _FRAME_SHRINKAGES:
            raise ValueError(f"frame shrinkage {name!r} already registered by "
                             f"{getattr(_FRAME_SHRINKAGES[name], '__name__', '?')}")
        _FRAME_SHRINKAGES[name] = fn
        return fn
    return decorator


def build_frame_shrinkage(name: str) -> Callable:
    """The callable registered under ``name``."""
    if name not in _FRAME_SHRINKAGES:
        raise ValueError(f"Unknown frame shrinkage {name!r}. "
                         f"Registered: {sorted(_FRAME_SHRINKAGES)}")
    return _FRAME_SHRINKAGES[name]


def list_frame_shrinkages() -> list[str]:
    return sorted(_FRAME_SHRINKAGES)


@register_frame_shrinkage("none")
def _no_shrinkage(Q, lam, T, N, D):
    """The default: the frame is left exactly as the rotation produced it."""
    return Q, lam


def _reorthonormalise_leading(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Make ``v`` a unit vector orthogonal to ``Q[:, 1:]``, oriented like ``Q[:, 0]``.

    Shrinking the leading frame vector pulls it toward the uniform direction,
    which is not orthogonal to the other frame directions — so the frame has to
    be made orthonormal again. Projecting the shrunk vector off the *other*
    columns and renormalising does that while leaving those columns untouched,
    which a QR of the whole frame would not: the replacement is confined to the
    one direction the shrinkage was about.

    Returns ``Q[:, 0]`` unchanged if the shrunk vector lies (numerically) inside
    the span of the others, when there is no direction left to normalise.
    """
    rest = Q[:, 1:]
    v = v - rest @ (rest.T @ v)
    norm = np.linalg.norm(v)
    if norm < MIN_VECTOR_NORM:
        return Q[:, 0]
    v = v / norm
    return -v if v @ Q[:, 0] < 0 else v


@register_frame_shrinkage("jse_pc1")
def _jse_pc1(Q, lam, T, N, D):
    """James-Stein shrinkage of the leading frame vector (Goldberg-Kercheval 2023).

    The leading direction of an estimated covariance is the one whose *vector*
    is estimated with the least noise relative to its neighbours, and the JSE
    correction shrinks it toward its own cross-sectional mean — the uniform
    direction — by

        q_1 <- m + c (q_1 - m),   c = max(0, 1 - nu^2 / var(q_1))

    with ``nu^2`` the asymptotic component variance of the first eigenvector
    given the whole spectrum and the sample size (``eigenvector_noise_variance``
    in ``shrinkage.py``, the same function the PCA factor model's ``jse_pc1``
    uses). The frame is then re-orthonormalised, and the eigenvalues are left
    alone: this is a statement about the *direction* of the leading risk, not
    about how much of it there is.
    """
    nu_sq = eigenvector_noise_variance(lam, 0, T)
    shrunk, _ = jse_shrink_eigenvector(Q[:, 0], nu_sq)
    out = Q.copy()
    out[:, 0] = _reorthonormalise_leading(shrunk, Q)
    return out, lam


# ---------------------------------------------------------------------------
# The post-step
# ---------------------------------------------------------------------------

class EigenFrame:
    """Present a finished ``CovEstimate`` in its own orthonormal eigenframe.

    Runs in ``composite.FactorCovarianceEstimator.fit_window`` after the
    residual step and before the calibration step, so a volatility regime
    adjustment still scales the frame the optimizer will see.

    After ``apply``:

      * ``B`` is Q (N, k), orthonormal, and ``F`` is ``diag(lambda)``;
      * ``D_diag`` carries the dropped directions' variance (``rank: mp``);
      * ``loadings`` is Q and ``factor_returns`` are the frame coordinates;
      * ``K_primary`` is k, the active count;
      * a realized week's factor returns are ``Q' r``, the frame's own
        projection, rather than the named model's answer (see ``apply``);
      * ``meta["frame"]`` records the rank rule, the MP edge, the dropped
        eigenvalues and k, and ``meta["named"]`` keeps the original ``B``, ``F``
        and factor names so the named model is never lost.
    """

    def __init__(self, rank: str = "none", shrink: str = "none",
                 mp_scale: float = 1.0):
        if rank not in ("none", "mp"):
            raise ValueError(f"frame rank must be 'none' or 'mp', got {rank!r}")
        self.rank = rank
        self.shrink_name = shrink
        self.shrink = build_frame_shrinkage(shrink)
        self.mp_scale = float(mp_scale)

    def apply(self, est, train_weekly: pd.DataFrame, names=None) -> None:
        """Rotate ``est`` into its eigenframe, in place."""
        B = np.asarray(est.B, dtype=float)
        F = np.asarray(est.F, dtype=float)
        T, N = len(train_weekly), B.shape[0]

        Q, lam = eigenframe(B, F)
        D = np.asarray(est.D_diag, dtype=float)
        info = {"frame_rank_rule": self.rank, "frame_shrink": self.shrink_name,
                "frame_K_named": B.shape[1]}
        if self.rank == "mp":
            Q, lam, D, mp_info = mp_rank(Q, lam, D, T, self.mp_scale)
            info.update(mp_info)
        Q, lam = self.shrink(Q, lam, T, N, D)
        info["n_active"] = int(Q.shape[1])

        est.meta["named"] = {"B": B, "F": F, "names": _named_names(names, B.shape[1])}
        est.meta["frame"] = info

        W = frame_coordinates(B, Q)
        est._daily_factor_fn = _frame_daily_fn(est, W)
        # The named model's answer for a week's factor returns is in the named
        # coordinates and of the named width, so it says nothing about
        # ``diag(lambda)``; drop it and let ``CovEstimate`` project through Q.
        # That projection needs no model's help here: Q is orthonormal by
        # construction and its columns are asset-space portfolios, so ``Q' r``
        # is a direction's realized return in the same sense ``lambda`` is its
        # predicted variance — the same pair ``direction_diagnostics`` scores.
        est._realized_factor_fn = None
        # Liveness is a statement about the *named* columns — this sub-industry
        # has no members here — and a frame direction is a mixture of all of
        # them, so there is nothing left for it to describe.
        est.factor_live = None
        if est.exposures is not None:
            # B_t in frame coordinates: the *loading* rotation (not the factor
            # return one), which satisfies B @ loading_map == Q exactly before
            # any shrinkage has moved a direction.
            est.exposures = np.asarray(est.exposures, dtype=float) @ _loading_map(B, Q)
        if est.factor_returns is not None:
            est.factor_returns = np.asarray(est.factor_returns, dtype=float) @ W

        est.B = Q
        est.F = np.diag(lam)
        est.D_diag = D
        est.loadings = Q
        est.K_primary = int(Q.shape[1])


def _named_names(names, K: int) -> list:
    """The named model's factor names, padded to K with ``factor_j``."""
    names = list(names) if names is not None else []
    return names[:K] + [f"factor_{j}" for j in range(len(names) + 1, K + 1)]


def frame_names(k: int) -> list:
    """``["frame_1", ..., "frame_k"]`` — what the frame directions are called."""
    return [f"frame_{j}" for j in range(1, k + 1)]


def _loading_map(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The (K, k) matrix ``P`` with ``B P = Q``, for rotating an exposure path.

    ``P = C V Lambda^{-1/2}`` by construction, but it is solved as a least
    squares problem instead so that the same call still returns the closest map
    after a shrinkage hook has moved a frame direction out of B's column space.
    The exposure path is only read by the ``luenberger`` return estimator, and
    only a filtered-exposure model produces one at all.
    """
    return np.linalg.lstsq(B, Q, rcond=None)[0]


def _frame_daily_fn(est, W: np.ndarray):
    """A daily projection in frame coordinates: the named one, then ``@ W``.

    The rotation is a change of coordinates on the factor space, so the daily
    factor returns change coordinates with it rather than being re-projected
    through Q — which for a model whose named loadings are not orthonormal (the
    characteristic model's per-day cross-sectional regression) would be a
    different estimate, not the same one rewritten.
    """
    named_fn = est._daily_factor_fn
    loadings, universe = est.loadings, est.universe

    def frame_daily(train_daily: pd.DataFrame) -> np.ndarray:
        named = (named_fn(train_daily) if named_fn is not None
                 else project_daily(train_daily, universe, loadings))
        return np.asarray(named, dtype=float) @ W

    return frame_daily
