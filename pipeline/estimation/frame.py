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
from a notebook. The one that ships is ``jse_pc1``, the dispersion-bias
correction of the leading direction — see ``_jse_pc1`` for the derivation.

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
    the (N,) specific variances — and returns ``(Q', Lambda')``, or
    ``(Q', Lambda', info)`` with ``info`` a flat ``{str: float}`` of what it
    did. Any ``info`` key starting with ``jse_`` is copied onto
    ``CovEstimate.meta`` as well, which is what puts it in the per-rebalance
    ``risk_diagnostics.parquet`` row (see
    ``pipeline/backtest.py::risk_diagnostics_row``); every key lands in
    ``meta["frame"]`` either way. It runs after rank selection, so k is already
    the active count.

    Whatever it returns is used as-is, so a hook that breaks orthonormality
    breaks the presentation; re-orthonormalise before returning (see
    ``_replace_leading``).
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


def _replace_leading(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The frame with ``Q[:, 0]`` replaced by ``v``, re-orthonormalised.

    ``v`` is kept exactly (up to its norm) and the *other* columns are
    Gram-Schmidted against it and against each other, in their existing order.
    The span is unchanged, so ``trace(Q Lambda Q')`` is unchanged too, and each
    surviving column stays as close to its original as orthogonality allows.

    The other order — project ``v`` off ``Q[:, 1:]`` and keep those columns —
    looks gentler and is in fact a no-op for the model this frame is usually
    built from. The characteristic model's B has an all-ones market column, so
    the shrinkage target ``z = 1/sqrt(N)`` lies *inside* the frame's span; the
    shrunk vector is then a combination of ``q_1`` and the other columns, and
    projecting the other columns off it leaves exactly ``q_1`` again.

    Returns ``Q`` unchanged if ``[v, Q[:, 1:]]`` is numerically rank deficient —
    ``v`` has been shrunk into the span of the others and there is no frame to
    build.
    """
    A = np.column_stack([v] + [Q[:, j] for j in range(1, Q.shape[1])])
    Q_new, R = np.linalg.qr(A)
    diag = np.diag(R)
    if np.min(np.abs(diag)) < MIN_VECTOR_NORM * max(np.max(np.abs(diag)), 1.0):
        return Q
    # LAPACK's QR fixes no sign; ``sign(diag(R))`` makes it the classical
    # Gram-Schmidt, whose j-th column has a positive inner product with the
    # j-th input — so every column keeps the orientation it had.
    return Q_new * np.sign(diag)


def dispersion_noise_variance(lam_1: float, ell_sq: float, N: int,
                              T: int) -> tuple[float, float]:
    """``(nu^2, sin^2 theta)``: how much of a leading direction is noise.

    ``lam_1`` is the leading eigenvalue, ``ell_sq`` the level of the bulk the
    spike sits on *in that direction*, N the cross-section and T the number of
    observations. See ``_jse_pc1`` for where the two formulas come from.

        sin^2(theta) = N ell^2 / (T lam_1 + N ell^2),    nu^2 = sin^2(theta) / N

    ``theta`` is the angle between the estimated direction and the true one;
    ``nu^2`` is the share of a component's cross-sectional variance that the
    noise contributes. Both are zero when there is no bulk and approach 1 and
    1/N as the spike vanishes into it.
    """
    denom = float(T) * float(lam_1) + float(N) * float(ell_sq)
    if not np.isfinite(denom) or denom <= 0.0:
        return float("inf"), 1.0
    sin_sq = float(N) * float(ell_sq) / denom
    return sin_sq / float(N), sin_sq


@register_frame_shrinkage("jse_pc1")
def _jse_pc1(Q, lam, T, N, D):
    """Dispersion-bias correction of the leading frame vector (GPS 2022, GK 2023).

    **The bias.** Goldberg, Papanicolaou & Shkolnik (2022) model the panel as
    one spike on an isotropic bulk,

        Sigma = lambda_1 h h' + ell^2 (I - h h'),    h'h = 1,

    and read the estimated leading direction off a T x N panel ``X = f b' + E``
    with ``b = ||b|| h`` and ``E`` iid at variance ``ell^2``. In the regime they
    work in (N large, T fixed — ours is N ~ 660, T = 104) the leading sample
    direction is, to leading order,

        q_1  proportional to  ||f|| b + g,      g ~ N(0, ell^2 I_N),

    the true direction plus *isotropic* noise. Isotropic noise has the same
    cross-sectional spread in every direction, so it adds dispersion ``h`` does
    not have: the estimated leading vector is systematically **more dispersed**
    than the true one. That is the dispersion bias, and it is why a
    minimum-variance portfolio built on ``q_1`` hedges a market that is not
    quite there and under-forecasts its own risk.

    Taking the ratio of the two squared norms above,

        tan^2(theta) = N ell^2 / (T lambda_1),
        sin^2(theta) = N ell^2 / (T lambda_1 + N ell^2),

    with ``theta`` the angle between ``q_1`` and ``h``. The noise is uniform on
    the sphere orthogonal to ``h``, so it spreads that ``sin^2(theta)`` evenly
    over N components: its share of a component's cross-sectional variance is

        nu^2 = sin^2(theta) / N = ell^2 / (T lambda_1 + N ell^2).

    **The correction.** Goldberg & Kercheval (2023) shrink ``q_1`` toward the
    constant vector ``z = 1_N / sqrt(N)`` — the one direction carrying no
    dispersion at all — by the James-Stein rule. Writing the decomposition
    ``q_1 = <q_1, z> z + (q_1 - <q_1, z> z)`` (the second piece is exactly
    ``q_1`` minus its cross-sectional mean),

        q_1 <- <q_1, z> z + c (q_1 - <q_1, z> z),
        c = max(0, 1 - nu^2 / s^2(q_1)),     s^2(q_1) = var_cs(q_1),

    and for a unit vector ``s^2(q_1) = (1 - <q_1, z>^2) / N``, so equivalently

        c = max(0, 1 - sin^2(theta) / (1 - <q_1, z>^2)),

    which reads: give up exactly the share of ``q_1``'s off-``z`` dispersion
    that isotropic noise alone accounts for. ``c`` is 1 when the spike towers
    over the bulk and 0 when the observed dispersion is no more than noise
    would have produced.

    **What ``ell^2`` is.** In a full-spectrum PCA setting ``ell^2`` is the mean
    of the trailing sample eigenvalues. In a factor model the trailing spectrum
    *is* the specific block, so ``ell^2`` comes from D — the same noise level
    ``mp_rank`` measures its Marchenko-Pastur edge against, and the only one the
    model states. Which summary of D is the question GPS do not have to answer:
    their bulk is isotropic, ``ell^2 I``, and every direction sits on the same
    noise. Ours does not — D is a per-name GJR-GARCH forecast — so the level of
    specific noise *in the direction being corrected* is

        ell^2 = q_1' D q_1 = sum_i q_1i^2 D_i,

    a ``q_1^2``-weighted average of the specific variances (D is diagonal, so it
    is a dot product and costs nothing). It is the variance the model itself
    puts in that direction, it reduces to ``mean(D)`` exactly when D is flat,
    and it is the right one for the same reason the residual-PCA level split
    found: a flat bulk level understates the noise on a direction that loads on
    the volatile names and turns the correction into a near no-op. ``mean(D)``
    is the documented fallback — the literal GPS reading — and both are recorded
    (``jse_ell_sq_dir``, ``jse_ell_sq_mean``), with ``jse_ell_sq`` the one used.
    This is the fix over the previous hook (kept as
    ``jse_pc1_frame_eigs``), which fed ``eigenvector_noise_variance`` the k
    *retained frame* eigenvalues: the bulk is the N - k directions that are not
    in the frame, so leaving them out drops the entire source of the noise and
    leaves ``c`` within a hair of 1. The textbook perturbation formula agrees
    with the two lines above once it is given the whole spectrum — with N - k
    bulk eigenvalues at ``ell^2``,

        (1/(N T)) sum_{j != 1} lam_1 lam_j / (lam_1 - lam_j)^2
            -> (1/(N T)) (N - k) lam_1 ell^2 / (lam_1 - ell^2)^2
            ~= ell^2 / (T lam_1),

    the bulk term dominating on count alone.

    **The eigenvalue.** In the same asymptotics a *sample* leading eigenvalue is
    inflated by the noise it absorbs, ``lambda_hat_1 = lambda_1 + N ell^2 / T``
    (which is also why the two ``nu^2`` expressions above coincide: ``T
    lambda_1 + N ell^2 = T lambda_hat_1``), and a PCA risk model should subtract
    it back off. This frame's ``lambda_1`` is not a sample eigenvalue of the
    return panel: it is an eigenvalue of ``B F B'``, and for the characteristic
    model B is *observed* while F is the covariance of cross-sectionally
    estimated factor returns, whose own error per week is O(ell^2 / N), not
    O(N ell^2 / T). There is no inflation term to remove, so Lambda is left
    alone — the correction is a statement about the *direction* of the leading
    risk, not about how much of it there is. The quantity is recorded as
    ``jse_lambda1_noise`` so the assumption stays checkable; it runs about 1%
    of ``lambda_1`` on the real universe (N ~ 490, T = 104).

    The frame is then rebuilt around the corrected direction by
    ``_replace_leading``, which keeps the span (and so the trace) and moves the
    other columns as little as orthogonality allows.
    """
    h = Q[:, 0]
    D = np.asarray(D, dtype=float)
    ell_sq = float(h @ (D * h))                  # q_1' D q_1, D diagonal
    ell_sq_mean = float(np.mean(D))              # the isotropic-bulk fallback
    nu_sq, sin_sq = dispersion_noise_variance(lam[0], ell_sq, N, T)
    hz = float(np.mean(h) * np.sqrt(N))          # <q_1, z>
    shrunk, c = jse_shrink_eigenvector(h, nu_sq)
    out = _replace_leading(shrunk, Q)
    info = {"jse_c": float(c), "jse_hz": hz, "jse_ell_sq": ell_sq,
            "jse_ell_sq_dir": ell_sq, "jse_ell_sq_mean": ell_sq_mean,
            "jse_lambda_1": float(lam[0]), "jse_nu_sq": float(nu_sq),
            "jse_sin_sq": float(sin_sq),
            "jse_lambda1_noise": float(N) * ell_sq / float(T),
            "jse_angle_moved": float(np.degrees(np.arccos(
                np.clip(out[:, 0] @ h, -1.0, 1.0))))}
    return out, lam, info


@register_frame_shrinkage("jse_pc1_frame_eigs")
def _jse_pc1_frame_eigs(Q, lam, T, N, D):
    """The pre-2026-09-20 ``jse_pc1``, kept so its backtests stay reproducible.

    Same James-Stein rule as ``_jse_pc1``, but ``nu^2`` comes from
    ``eigenvector_noise_variance`` fed the *retained frame* eigenvalues only —
    no bulk, and normalised by k rather than N — and the frame is put back
    together by projecting the shrunk vector off the other columns rather than
    by rebuilding around it. Both are defects (see ``_jse_pc1`` and
    ``_replace_leading``); this exists only to reproduce the runs that used it.
    """
    nu_sq = eigenvector_noise_variance(lam, 0, T)
    h = Q[:, 0]
    shrunk, c = jse_shrink_eigenvector(h, nu_sq)
    rest = Q[:, 1:]
    v = shrunk - rest @ (rest.T @ shrunk)
    norm = np.linalg.norm(v)
    out = Q.copy()
    if norm >= MIN_VECTOR_NORM:
        v = v / norm
        out[:, 0] = -v if v @ h < 0 else v
    info = {"jse_c": float(c), "jse_hz": float(np.mean(h) * np.sqrt(N)),
            "jse_nu_sq": float(nu_sq), "jse_lambda_1": float(lam[0]),
            "jse_angle_moved": float(np.degrees(np.arccos(
                np.clip(out[:, 0] @ h, -1.0, 1.0))))}
    return out, lam, info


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
        Q, lam, shrink_info = _run_shrinkage(self.shrink, Q, lam, T, N, D)
        info.update(shrink_info)
        info["n_active"] = int(Q.shape[1])

        est.meta["named"] = {"B": B, "F": F, "names": _named_names(names, B.shape[1])}
        est.meta["frame"] = info
        # ``risk_diagnostics_row`` copies every top-level ``jse_*`` key onto the
        # per-rebalance row, so what the shrinkage did is in the saved table.
        est.meta.update({k: v for k, v in shrink_info.items()
                         if k.startswith("jse_")})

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
        # Same for the names, and for the same reason: "momentum" names a
        # column of the named model, and a frame direction is a mixture of all
        # of them. The named model's own names survive in ``meta["named"]``;
        # what the estimate now carries is unnamed, so its basis falls back to
        # ``f0..fk``.
        est.factor_names = None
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


def _run_shrinkage(shrink: Callable, Q, lam, T, N, D):
    """Call a shrinkage hook and normalise its answer to ``(Q, lam, info)``.

    A hook may return ``(Q, Lambda)`` or ``(Q, Lambda, info)``; the two-tuple
    form is the older contract and is still honoured.
    """
    result = shrink(Q, lam, T, N, D)
    if len(result) == 3:
        Q_new, lam_new, info = result
        return Q_new, lam_new, dict(info)
    Q_new, lam_new = result
    return Q_new, lam_new, {}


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
