#!/usr/bin/env python
"""Is the characteristic model's residual covariance actually diagonal?

The default risk model (``covariance.method: characteristic``) builds

    Sigma = B F B' + diag(D),     B = [X_T | L],   F = blockdiag(F_char, diag(F_pca))

from three stages on each 104-week window:

1. a constrained weighted cross-sectional regression of each week's returns on
   56 observable characteristics (market, 12 GICS sector dummies, 5 styles and
   38 GICS sub-industry dummies — 17 before 2026-09-19, when the sub-industry
   block and the ``rate_beta`` style became defaults), giving factor returns
   ``f_t`` and residuals ``e_t``;
2. PCA on the residual panel ``E`` (T, N), keeping k = 5 orthonormal loadings
   ``L``, with residual factor returns ``g = E L``;
3. GJR-GARCH on what is left, ``u = e - g L'``, giving the diagonal ``D``.

Sweeping k over 0, 3, 5, 10 moved no portfolio metric at all. That is either
because the residual covariance really is diagonal once the characteristic block
is out (in which case k is irrelevant and k = 0 is the honest choice), or
because the error that matters lives somewhere the residual PCA cannot reach.
There are three places it could live, and this script measures all three:

* **the level of D** — the diagonal itself is too small or too large;
* **diffuse off-diagonal correlation** — no single direction is large enough for
  a PCA factor to catch, but a portfolio of several hundred names sums up
  thousands of small pairwise covariances into something that matters;
* **the cross term** — ``e_t`` is orthogonal to ``X_t`` *that week* by
  construction, but Sigma is built with the window-end exposures ``X_T`` held
  fixed, and ``cov(X_T f_t, e_t)`` is not zero. Sigma sets it to zero anyway.

Four blocks, all on the **weekly** residuals of the window:

A. **Residual spectrum vs Marchenko-Pastur.** Each stock's residual is demeaned
   and divided by its own window standard deviation, so the object is a
   correlation matrix and the null is MP with ratio q = N / df. The upper edge is
   ``(1 + sqrt(N/df))^2``; eigenvalues above it are structure the null cannot
   produce. ``df`` is T for ``e`` and T - k for ``u``, which has had k directions
   chosen from the panel itself projected out. Run on ``e`` (before the residual PCA — the object the choice of k is
   about) and on ``u`` (after it, to check that k = 5 took what there was).
   Eigenvalues are reported as a fraction of N, which is the trace of the
   correlation matrix, so each one reads directly as a share of total residual
   variance.

B. **Diffuse correlation.** Mean, standard deviation and mean absolute value of
   the off-diagonal correlations of ``e`` and of ``u``, against the value pure
   noise would give. For N independent series with ``df`` degrees of freedom the
   sample correlation is approximately N(0, 1/df), so ``E|r| = sqrt(2/(pi df))``;
   ``df = T - 1`` for ``e`` (one degree of freedom spent demeaning) and
   ``T - 1 - k`` for ``u``, which has had k directions projected out. Then
   within-sector against across-sector mean correlation, to see whether what is
   left is industry pairs. Note that stage 1 already removes a weighted sector
   mean each week, so the *within*-sector correlation is pushed slightly negative
   by construction (of order -1/n_s) even under a perfectly diagonal truth: the
   comparison to watch is within against across, not either against zero.

C. **Portfolio-level decomposition** — the diagnostic that actually matters,
   since a covariance model is only ever used through a portfolio. For the
   minimum-variance weights and the deployed alpha weights, every quantity is the
   window variance of that weight vector applied to a weekly time series:

       pred_diag      w' diag(var(u)) w        a diagonal D at the in-window level
       resid_full     var(e w)                 the full residual covariance
       resid_u        var(u w)                 what is left after the residual PCA
       pca_part       var(g L' w)              what the k = 5 block captures
       cross          2 cov(X_T f w, e w)      the term Sigma sets to zero
       sys            var(X_T f w)             the systematic part at fixed X_T
       drift          total - sys - resid_full everything involving the exposures
                        - cross                 moving within the window
       total          var(r w)                 the window's own realised variance
       garch_D        w' D w                   the estimator's GARCH forecast
       model_sigma    w' Sigma w               the model's own number

   ``resid_u / pred_diag`` is the headline: 1.0 means a diagonal D is the whole
   story for that portfolio, and anything above it is off-diagonal residual
   covariance the model throws away.

D. **One out-of-sample level check on D.** For the same weights, the week after
   the window: ``f_next = FactorFit.realize_factor_returns(r_next)`` (the model's
   own constrained regression re-run on that week with X_T fixed), the realised
   residual ``u_next = r_next - B f_next``, its residual-PCA part
   ``L g_next``, and the two together ``e_next``. Each projected onto w, squared,
   and divided by what the model forecast for it.

**In-sample by construction.** Everything in blocks A-C is measured on the same
104 weeks the model was fitted on, so none of it is a forecast. That is the
point: the question here is structural — *is the residual covariance diagonal* —
not *how well does the model predict*. Block D is the one out-of-sample number,
and it is a level check on D, not a test of its shape.

Usage::

    python scripts/residual_structure.py
    python scripts/residual_structure.py --every 4 --out residual_structure.txt
    python scripts/residual_structure.py --no-industries \
        --styles beta,momentum,reversal,volatility

The walk-forward is driven off ``specs/champions.yaml``: the covariance settings
of "LO minvar tradable" (which are the spec's defaults — characteristic model,
k = 5, ``factor_cov`` and ``pca_variance`` at their own defaults, which since
2026-09-20 is the "simple model": ``corr_shrink: 0.15``, ``gamma_calm_named:
2.5`` over the named block only, ``eig_shrink: nonlinear`` and
``pca_variance: debiased``) and the rebalance calendar of the
champion runs, so the dates line up one-for-one with
``output/backtest_compare/champions/*/backtest/risk_diagnostics.parquet``. The
weights come from each strategy's saved ``oos_weights.parquet``. Fits are read
through the same on-disk caches the backtest used
(``output/cache/characteristic`` and ``output/cache/garch``), so a run whose
champions backtest is already on disk costs a few minutes.

``--industries`` / ``--no-industries`` and ``--styles`` override the spec's
characteristic columns (``add_model_options``). Both are on by default since
2026-09-19, so the override that matters now is the one that takes them away:
running with ``--no-industries --styles beta,momentum,reversal,volatility``
measures the residual of the pre-2026-09-19 model, which is where the "before"
numbers in the README come from. The *weights* are unchanged either way — they
are the deployed book's — which is exactly the comparison this script is for:
the same names, measured twice, with a different residual underneath them.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.backtest import select_window                      # noqa: E402
from pipeline.cache import DiskCache                             # noqa: E402
from pipeline.data import load_data                              # noqa: E402
from pipeline.estimation import build_covariance_estimator       # noqa: E402
from pipeline.estimation.characteristics import resolve_styles   # noqa: E402
from pipeline.specs import load_spec, resolve_strategy           # noqa: E402
from run_experiment import (                                     # noqa: E402
    CACHE_SUBDIR, OUTPUT_DIR, _compare_dir, _data_config, _label_to_dirname,
)

DEFAULT_SPEC = REPO_ROOT / "specs" / "champions.yaml"

# label -> the strategy in the spec whose saved weights that label refers to.
# The covariance settings and the rebalance calendar are taken from the first.
PORTFOLIOS = {"minvar": "LO minvar tradable", "alpha": "GE 1.25 RA3"}

ANNUALISE = np.sqrt(52) * 100      # weekly variance -> annualised volatility, in percent
TOP_EIGENVALUES = 10
ZERO_VAR = 1e-16                   # a residual series flatter than this carries no information


# ---------------------------------------------------------------------------
# The window's pieces
# ---------------------------------------------------------------------------

@dataclass
class Window:
    """One window's characteristic fit, unpacked into the blocks the model hides.

    ``FactorFit`` reports the *finished* object -- ``loadings = [X_T | L]``,
    ``factor_returns = [f | g]`` and ``residuals = u`` -- because that is what
    Sigma is assembled from. Everything below needs the two halves apart, and
    needs ``e``, the stage-1 residual, which the fit does not carry. Both are
    exact reconstructions rather than a refit: L is orthonormal and ``g = E L``,
    so ``e = u + g L'`` recovers the panel the residual PCA ran on.
    """
    R: np.ndarray          # (T, N) the window's weekly returns, as the model saw them
    X_T: np.ndarray        # (N, K_char) window-end characteristic exposures
    f: np.ndarray          # (T, K_char) characteristic factor returns
    L: np.ndarray          # (N, k) residual PCA loadings, orthonormal
    g: np.ndarray          # (T, k) residual factor returns
    e: np.ndarray          # (T, N) stage-1 residuals, before the residual PCA
    u: np.ndarray          # (T, N) residuals after it

    @property
    def shape(self) -> tuple:
        return self.e.shape          # (T, N)

    @property
    def k(self) -> int:
        return self.L.shape[1]


def unpack(fit, train_weekly: pd.DataFrame) -> Window:
    """Split a ``FactorFit`` from the characteristic model into its two blocks.

    ``k`` is read off the factor names rather than assumed: the residual PCA
    block is whatever the model called ``ResidPC*``, so this stays correct if the
    spec changes ``factor_model.n_factors`` (k = 0 included, which leaves ``L``
    with no columns and ``e = u``).
    """
    k = sum(str(name).startswith("ResidPC") for name in fit.names)
    K_char = len(fit.names) - k
    loadings = np.asarray(fit.loadings, dtype=float)
    factors = np.asarray(fit.factor_returns.to_numpy(), dtype=float)
    L = loadings[:, K_char:]
    g = factors[:, K_char:]
    u = np.asarray(fit.residuals, dtype=float)
    return Window(
        R=train_weekly.to_numpy(dtype=float),
        X_T=loadings[:, :K_char], f=factors[:, :K_char], L=L, g=g,
        e=u + g @ L.T, u=u,
    )


def live_columns(win: Window) -> np.ndarray:
    """Mask of the names whose residuals actually vary over the window.

    A name the model holds but that a given date's cross-section did not contain
    gets an all-zero exposure row and a zero residual. If it was outside the
    cross-section for the *whole* window its residual series is identically zero,
    which has no correlation with anything and cannot be standardized. Blocks A
    and B drop those columns and report the N they were left with; block C does
    not, because a zero residual contributes zero to a portfolio either way.
    """
    return (win.e.var(axis=0) > ZERO_VAR) & (win.u.var(axis=0) > ZERO_VAR)


# ---------------------------------------------------------------------------
# A. Residual spectrum against Marchenko-Pastur
# ---------------------------------------------------------------------------

def correlation_eigenvalues(panel: np.ndarray) -> np.ndarray:
    """Descending eigenvalues of the correlation matrix of ``panel`` (T, N).

    Only the T nonzero ones: with T = 104 weeks against several hundred names the
    correlation matrix is rank-deficient, and its nonzero spectrum is that of the
    T x T Gram matrix ``Z Z' / T`` of the standardized panel -- the same numbers,
    from a decomposition that is 20x smaller. The standardization uses the
    population standard deviation about the column mean, which makes the trace
    exactly N, so an eigenvalue divided by N is the share of total residual
    variance in that direction.
    """
    Z = panel - panel.mean(axis=0)
    Z = Z / Z.std(axis=0)
    return np.linalg.eigvalsh(Z @ Z.T / len(Z))[::-1]


def block_a(win: Window, mask: np.ndarray) -> dict:
    """Eigenvalues above the MP edge, for ``e`` and for ``u``.

    The edge ``(1 + sqrt(N/T))^2`` is where the spectrum of a correlation matrix
    of N independent series of length T stops. That is the right null for ``e``.
    For ``u`` it is not: k directions chosen from the panel itself have been
    projected out, so the Gram matrix has rank T - k and the same N series behave
    like ones of length T - k. The trace is still N (each column is
    re-standardized), so it is spread over fewer directions and the edge moves
    *up*. Using T there instead of T - k would manufacture eigenvalues above the
    edge out of the projection alone, so each panel gets its own edge.
    """
    T, N = win.shape[0], int(mask.sum())
    row = {"N": N, "T": T}
    for tag, panel, df in (("e", win.e, T), ("u", win.u, T - win.k)):
        edge = (1.0 + np.sqrt(N / df)) ** 2
        eigenvalues = correlation_eigenvalues(panel[:, mask])
        above = eigenvalues > edge
        row[f"mp_edge_{tag}"] = edge
        row[f"mp_edge_frac_{tag}"] = edge / N
        row[f"n_above_{tag}"] = int(above.sum())
        row[f"var_above_{tag}"] = float(eigenvalues[above].sum() / N)
        for i in range(TOP_EIGENVALUES):
            row[f"eig{i + 1:02d}_{tag}"] = (float(eigenvalues[i] / N)
                                            if i < len(eigenvalues) else np.nan)
    return row


# ---------------------------------------------------------------------------
# B. Diffuse correlation
# ---------------------------------------------------------------------------

def noise_mean_abs_corr(df: int) -> float:
    """``sqrt(2 / (pi df))`` -- the mean |correlation| of independent series.

    A sample correlation of two independent series with ``df`` degrees of freedom
    is approximately N(0, 1/df), and the mean absolute value of a N(0, s^2) is
    ``s sqrt(2/pi)``. This is the number the measured mean |corr| has to beat
    before "the residuals are correlated" means anything.
    """
    return float(np.sqrt(2.0 / (np.pi * df)))


def block_b(win: Window, mask: np.ndarray, sectors: np.ndarray) -> dict:
    """Off-diagonal correlation of ``e`` and ``u``, overall and by sector pair."""
    codes = sectors[mask]
    upper = np.triu_indices(int(mask.sum()), k=1)
    same_sector = (codes[:, None] == codes[None, :])[upper]

    T = win.shape[0]
    row = {"n_pairs": int(len(same_sector)),
           "within_pair_frac": float(same_sector.mean())}
    for tag, panel, df in (("e", win.e, T - 1), ("u", win.u, T - 1 - win.k)):
        corr = np.corrcoef(panel[:, mask], rowvar=False)[upper]
        row[f"mean_corr_{tag}"] = float(corr.mean())
        row[f"sd_corr_{tag}"] = float(corr.std())
        row[f"mean_abs_corr_{tag}"] = float(np.abs(corr).mean())
        row[f"noise_abs_corr_{tag}"] = noise_mean_abs_corr(df)
        row[f"within_corr_{tag}"] = float(corr[same_sector].mean())
        row[f"across_corr_{tag}"] = float(corr[~same_sector].mean())
    return row


# ---------------------------------------------------------------------------
# C. Portfolio-level decomposition
# ---------------------------------------------------------------------------

def variance(series: np.ndarray) -> float:
    """Window variance about the window mean, ddof=1."""
    return float(np.var(series, ddof=1))


def covariance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.cov(a, b, ddof=1)[0, 1])


def block_c(win: Window, est, w: np.ndarray, label: str) -> dict:
    """Decompose one portfolio's in-window variance into the model's own blocks.

    Every term is the variance (or covariance) of a weekly time series that w
    picks out of the window, so they live on one scale and add up the way the
    model claims they do -- except where they do not, which is the point:

        var(r w) = var(X_T f w) + var(e w) + 2 cov(X_T f w, e w) + drift

    Sigma keeps the first two (as ``B F B'`` and ``diag(D)``, the second split
    again into the residual PCA block and D) and *drops the third*. ``drift`` is
    defined as whatever the first three leave, so the identity closes exactly: it
    is everything involving ``w' (X_t - X_T) f_t``, the exposures moving inside
    the window -- that series' own variance (reported separately as ``drift_var``,
    which is the smaller half) and its covariances with the other two blocks. It
    is not an error in Sigma, which only ever claims to describe today; it is the
    price of decomposing two years of returns against one date's exposures, and
    it is inflated by the names that were outside some of the window's
    cross-sections, which carry an all-zero ``X_t`` row against a live ``X_T`` one.
    """
    sys_t = win.f @ (win.X_T.T @ w)          # the systematic part at fixed X_T
    e_t = win.e @ w
    u_t = win.u @ w
    pca_t = win.g @ (win.L.T @ w)
    r_t = win.R @ w

    D = np.asarray(est.D_diag, dtype=float)
    B, F = np.asarray(est.B, dtype=float), np.asarray(est.F, dtype=float)
    factor_part = float(w @ B @ F @ (B.T @ w))
    garch_D = float(w @ (D * w))

    terms = {
        "total": variance(r_t),
        "sys": variance(sys_t),
        "resid_full": variance(e_t),
        "resid_u": variance(u_t),
        "pca_part": variance(pca_t),
        "pred_diag": float(np.sum(w ** 2 * win.u.var(axis=0, ddof=1))),
        "pred_diag_e": float(np.sum(w ** 2 * win.e.var(axis=0, ddof=1))),
        "cross": 2.0 * covariance(sys_t, e_t),
        "drift_var": variance(r_t - sys_t - e_t),
        "garch_D": garch_D,
        "model_factor": factor_part,
        "model_sigma": factor_part + garch_D,
    }
    # By construction, so that sys + resid_full + cross + drift = total exactly.
    terms["drift"] = (terms["total"] - terms["sys"] - terms["resid_full"]
                      - terms["cross"])
    total, diag = terms["total"], terms["pred_diag"]
    ratios = {
        # (i) how far from diagonal the leftover residual covariance is
        "resid_u/pred_diag": terms["resid_u"] / diag,
        "resid_full/pred_diag": terms["resid_full"] / diag,
        # the same question asked of e against a diagonal built on e: 1.0 means
        # the *whole* residual covariance is diagonal, residual PCA or no
        "resid_full/pred_diag_e": terms["resid_full"] / terms["pred_diag_e"],
        # (ii) the term Sigma zeroes, as a share of what the portfolio did
        "cross/total": terms["cross"] / total,
        # ...and against the residual variance, which is the other thing Sigma
        # keeps at this scale: a cross term the size of the residual block is a
        # bigger omission than its share of total variance makes it look
        "cross/resid_full": terms["cross"] / terms["resid_full"],
        # (iii) what the k = 5 residual block is worth to this portfolio
        "pca_part/total": terms["pca_part"] / total,
        # (iv) the GARCH forecast against the in-window diagonal level
        "garch_D/pred_diag": garch_D / diag,
        "sys/total": terms["sys"] / total,
        "resid_full/total": terms["resid_full"] / total,
        "resid_u/total": terms["resid_u"] / total,
        "drift/total": terms["drift"] / total,
        "drift_var/total": terms["drift_var"] / total,
        "model_sigma/total": terms["model_sigma"] / total,
        "vol% total": np.sqrt(max(total, 0.0)) * ANNUALISE,
        "vol% pred_diag": np.sqrt(max(diag, 0.0)) * ANNUALISE,
        "gross": float(np.abs(w).sum()),
    }
    return {f"{label}.{name}": value for name, value in {**terms, **ratios}.items()}


# ---------------------------------------------------------------------------
# D. Out-of-sample level check on D
# ---------------------------------------------------------------------------

def block_d(win: Window, fit, est, r_next: pd.Series, weights: dict) -> dict:
    """Next week's realised residual against what the model forecast for it.

    ``realize_factor_returns`` is the characteristic model's own: its constrained
    weighted cross-sectional regression re-run on next week's returns with X_T
    held fixed, then the residual projected onto L. So

        u_next = r_next - B f_next          what D is a forecast of
        Lg_next = L g_next                  what the residual PCA block is one of
        e_next = u_next + Lg_next           the whole stage-1 residual

    and each, projected onto w and squared, is a one-observation estimate of the
    variance the model predicted. One week is far too noisy to read a single
    window's ratio; the median and mean across windows are not.
    """
    f_next = np.asarray(fit.realize_factor_returns(r_next), dtype=float)
    K_char = win.X_T.shape[1]
    B = np.asarray(fit.loadings, dtype=float)
    u_next = np.nan_to_num(r_next.to_numpy(dtype=float)) - B @ f_next
    Lg_next = win.L @ f_next[K_char:]

    F = np.asarray(est.F, dtype=float)
    D = np.asarray(est.D_diag, dtype=float)
    row = {}
    for label, w in weights.items():
        pred_D = float(w @ (D * w))
        Lw = win.L.T @ w
        pred_pca = float(Lw @ F[K_char:, K_char:] @ Lw)
        realized = {"u": float(w @ u_next) ** 2,
                    "Lg": float(w @ Lg_next) ** 2,
                    "e": float(w @ (u_next + Lg_next)) ** 2}
        row.update({
            f"{label}.oos_u2": realized["u"],
            f"{label}.oos_Lg2": realized["Lg"],
            f"{label}.oos_e2": realized["e"],
            f"{label}.oos_pred_D": pred_D,
            f"{label}.oos_pred_pca": pred_pca,
            f"{label}.oos_u2/D": realized["u"] / pred_D,
            f"{label}.oos_Lg2/pca": realized["Lg"] / pred_pca if pred_pca > 0 else np.nan,
            f"{label}.oos_e2/(D+pca)": realized["e"] / (pred_D + pred_pca),
        })
    return row


# ---------------------------------------------------------------------------
# The walk-forward
# ---------------------------------------------------------------------------

def add_model_options(parser) -> None:
    """The characteristic model's contested columns, as command-line flags.

    Both scripts measure the residual of *the model as configured*, and the
    whole point of the industry block and the rate-beta style is to change that
    residual. The flags override the spec's covariance settings so the same
    diagnostic can be pointed at the model with and without them. Both are on
    by default since 2026-09-19, so the interesting override is now the one
    that takes them away: ``--no-industries``, and ``--styles`` naming the four
    that do not need the macro panel.

    They do not touch the saved portfolio weights, which come from the champion
    comparison run and are the deployed book's, fitted with the block off. That
    is deliberate and it is the right comparison for this question: the weights
    are held fixed and the residual structure underneath them is re-measured,
    so a fall in ``w' Cov(e) w / w' diag(Cov(e)) w`` is the same names measured
    twice rather than two different portfolios.
    """
    parser.add_argument("--industries", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="GICS sub-industry dummy block in X "
                             "(default: the spec's, which is on)")
    parser.add_argument("--industry-min-members", type=int, default=None,
                        help="members a sub-industry needs (default: the spec's)")
    parser.add_argument("--styles", type=str, default=None,
                        help="comma-separated style list, e.g. "
                             "beta,momentum,reversal,volatility,rate_beta")
    parser.add_argument("--sector-fallback", choices=["none", "sic"], default=None,
                        help="what the ~150 names in the Unknown sector dummy "
                             "load on (default: the spec's, which is 'none')")
    parser.add_argument("--industry-cov", choices=["diagonal", "full"], default=None,
                        help="shape of F over the sub-industry block")
    parser.add_argument("--n-factors", type=int, default=None,
                        help="residual PCA factors k (0 drops the block entirely; "
                             "default: the spec's, which is 5)")
    parser.add_argument("--pca-variance", choices=["sample", "debiased"], default=None,
                        help="how the residual PCA block's variances are estimated "
                             "(default: the spec's, which is 'debiased' since "
                             "2026-09-20; '--pca-variance sample' measures the "
                             "residual of the model before that flip)")
    parser.add_argument("--exposure-timing",
                        choices=["contemporaneous", "lagged"],
                        default=None,
                        help="which week's exposures the weekly cross-sectional "
                             "regression reads (default: the spec's, which is "
                             "'lagged' since 2026-09-21). 'contemporaneous' is "
                             "r_t on X_t, the pre-flip model whose styles embed "
                             "week t; this flag is how blocks C and D are read "
                             "under either")
    parser.add_argument("--scale-shrink", type=float, default=None,
                        help="weight on each stock's own daily->weekly variance "
                             "ratio in D, the rest going to the panel median "
                             "(default: the spec's, which is 0.5)")


def apply_model_options(cov_spec, args):
    """``cov_spec`` with whichever of ``add_model_options``' flags were given."""
    factor_model, factor_cov = cov_spec.factor_model, cov_spec.factor_cov
    if getattr(args, "n_factors", None) is not None:
        factor_model = replace(factor_model, n_factors=args.n_factors)
    if getattr(args, "pca_variance", None) is not None:
        factor_model = replace(factor_model, pca_variance=args.pca_variance)
    if getattr(args, "scale_shrink", None) is not None:
        cov_spec = replace(cov_spec, idiosyncratic=replace(
            cov_spec.idiosyncratic, scale_shrink=args.scale_shrink))
    if args.industries is not None:
        factor_model = replace(factor_model, industries=args.industries)
    if args.industry_min_members is not None:
        factor_model = replace(factor_model,
                               industry_min_members=args.industry_min_members)
    if args.styles is not None:
        factor_model = replace(
            factor_model, styles=[s.strip() for s in args.styles.split(",") if s.strip()])
    if getattr(args, "sector_fallback", None) is not None:
        factor_model = replace(factor_model, sector_fallback=args.sector_fallback)
    if getattr(args, "exposure_timing", None) is not None:
        factor_model = replace(factor_model, exposure_timing=args.exposure_timing)
    if args.industry_cov is not None:
        factor_cov = replace(factor_cov, industry_cov=args.industry_cov)
    return replace(cov_spec, factor_model=factor_model, factor_cov=factor_cov)


def describe_model(cov_spec) -> str:
    """One line naming the characteristic columns this covariance spec builds.

    ``styles: null`` is resolved rather than printed as "default", because the
    default set changed on 2026-09-19 and a log line that says "default" does
    not say which model produced the numbers under it.
    """
    factor_model = cov_spec.factor_model
    bits = [f"industries={factor_model.industries}"]
    if factor_model.industries:
        bits.append(f"min_members={factor_model.industry_min_members}")
        bits.append(f"industry_cov={cov_spec.factor_cov.industry_cov}")
    bits.append(f"styles={','.join(resolve_styles(factor_model.styles))}")
    bits.append(f"sector_fallback={factor_model.sector_fallback}")
    bits.append(f"k={factor_model.n_factors}")
    bits.append(f"pca_variance={factor_model.pca_variance}")
    bits.append(f"exposure_timing={factor_model.exposure_timing}")
    bits.append(f"scale_shrink={cov_spec.idiosyncratic.scale_shrink}")
    return "  ".join(bits)


def collect(spec_path: Path, every: int, output_dir: Path, log=print,
            options=None) -> tuple[pd.DataFrame, str]:
    """``(one row per recorded rebalance date, the model line)``.

    ``fit_window`` runs at *every* rebalance even when only every ``every``-th is
    recorded: the estimator carries state across steps (the GARCH refit schedule
    above all), so skipping one would change the next one's D. Only the recording
    is subsampled. The factor model is then re-fitted on the recorded steps to
    get the ``FactorFit`` itself, which ``fit_window`` consumes and does not
    return; it costs ~20ms, because the per-date panels it stacks are already in
    the model's own dict from the call a moment earlier.
    """
    spec = load_spec(spec_path)
    cov_strategy = next(iter(PORTFOLIOS.values()))
    cov_spec, _, bt = resolve_strategy(spec, cov_strategy)
    if options is not None:
        cov_spec = apply_model_options(cov_spec, options)
    model = describe_model(cov_spec)
    log(f"  model: {model}")

    data = load_data(output_dir, _data_config(spec.data))
    universe = data["universe"]
    weekly_raw = data["weekly_ret"][universe]
    clip = spec.data.max_weekly_return
    weekly = weekly_raw.fillna(0).clip(-clip, clip)
    daily = data["daily_ret"][universe].fillna(0).clip(-clip, clip)
    data = {**data, "max_weekly_return": clip}

    sector_map = data["constituents"].set_index("ticker")["sector"]
    weights = {label: saved_weights(spec, name, output_dir)
               for label, name in PORTFOLIOS.items()}

    estimator = build_covariance_estimator(cov_spec)
    estimator.prepare_walk_forward(data, cache=DiskCache(output_dir / CACHE_SUBDIR))

    dates = weekly.index
    rebalances = dates[bt.window_weeks + bt.warmup_weeks::bt.rebalance_freq]
    log(f"  {len(rebalances)} rebalances {rebalances[0].date()} -> "
        f"{rebalances[-1].date()}, recording every {every}")

    start, rows = time.perf_counter(), []
    for step, date in enumerate(rebalances):
        window = select_window(date, bt, universe, weekly_raw, weekly, daily,
                               data.get("hist_constituents"))
        est = estimator.fit_window(window.train_weekly, window.train_daily, date, step)
        if step % every:
            continue
        fit = estimator.factor_model.fit(window.train_weekly)
        win = unpack(fit, window.train_weekly)

        w = {label: frame.reindex(columns=window.active_tickers).loc[date]
                         .fillna(0.0).to_numpy(dtype=float)
             for label, frame in weights.items()}
        mask = live_columns(win)
        sectors = sector_map.reindex(window.active_tickers).fillna("Unknown").to_numpy()

        row = {"date": date, "step": step}
        row.update(block_a(win, mask))
        row.update(block_b(win, mask, sectors))
        for label, vector in w.items():
            row.update(block_c(win, est, vector, label))
        location = dates.get_loc(date)
        if location + 1 < len(dates):
            r_next = weekly.iloc[location + 1].reindex(window.active_tickers)
            row.update(block_d(win, fit, est, r_next, w))
        rows.append(row)
        if len(rows) % 20 == 0:
            log(f"  {len(rows)} windows ({date.date()}), "
                f"{time.perf_counter() - start:.0f}s")

    log(f"  {len(rows)} of {len(rebalances)} windows recorded in "
        f"{time.perf_counter() - start:.0f}s")
    return pd.DataFrame(rows).set_index("date"), model


def saved_weights(spec, strategy: str, output_dir: Path) -> pd.DataFrame:
    """A strategy's ``oos_weights.parquet`` from the champions comparison run."""
    path = (_compare_dir(spec, Path(output_dir)) / _label_to_dirname(strategy)
            / "backtest" / "oos_weights.parquet")
    if not path.exists():
        raise FileNotFoundError(
            f"No saved weights at {path} -- run the champions spec first, or point "
            f"--output-dir at the run that has them.")
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def summarize(records: pd.DataFrame, columns) -> pd.DataFrame:
    """Median and interquartile range across windows, one row per column."""
    frame = records.reindex(columns=list(columns)).astype(float)
    return pd.DataFrame({
        "median": frame.median(),
        "q25": frame.quantile(0.25),
        "q75": frame.quantile(0.75),
        "mean": frame.mean(),
        "n": frame.notna().sum().astype(int),
    })


def evenly_spaced(records: pd.DataFrame, columns, n: int = 10) -> pd.DataFrame:
    """``n`` evenly spaced rows of ``records``, for the columns given."""
    picks = np.unique(np.linspace(0, len(records) - 1, n).round().astype(int))
    frame = records.iloc[picks].reindex(columns=list(columns))
    frame.index = frame.index.date
    return frame


def rename_for(columns, label: str) -> dict:
    """Strip a portfolio's ``label.`` prefix off its column names."""
    return {c: c.split(".", 1)[1] for c in columns if c.startswith(f"{label}.")}


class Report:
    """Collects the printed report so it can be written out verbatim."""

    def __init__(self):
        self.lines = []

    def __call__(self, text: str = "") -> None:
        self.lines.append(str(text))
        print(text, flush=True)

    def rule(self, title: str) -> None:
        self("")
        self("=" * 100)
        self(title)
        self("=" * 100)

    def table(self, frame: pd.DataFrame, decimals: int = 3) -> None:
        """``to_string`` at three decimals, which is the right scale for a ratio.

        ``decimals`` is raised only where three would print a column of zeros:
        the mean off-diagonal correlations of block B live in the third and
        fourth decimal place, and their sign and size is the whole finding.
        """
        self(frame.to_string(float_format=lambda v: f"{v:.{decimals}f}"))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")


C_TERMS = ["vol% total", "vol% pred_diag", "gross", "sys/total", "resid_full/total",
           "resid_u/total", "pca_part/total", "cross/total", "drift/total",
           "drift_var/total", "model_sigma/total",
           "resid_u/pred_diag", "resid_full/pred_diag",
           "resid_full/pred_diag_e", "cross/resid_full", "garch_D/pred_diag"]
D_TERMS = ["oos_u2/D", "oos_Lg2/pca", "oos_e2/(D+pca)"]


def report(records: pd.DataFrame, every: int, out: Report,
           model: str = "") -> None:
    """Print every table, in the order the module docstring introduces them."""
    out.rule("RESIDUAL STRUCTURE OF THE CHARACTERISTIC FACTOR MODEL")
    out(f"Windows:    {len(records)} rebalance dates, {records.index[0].date()} -> "
        f"{records.index[-1].date()} (every {every}th of the champion calendar)")
    out(f"Universe:   N median {records['N'].median():.0f} "
        f"(min {records['N'].min():.0f}, max {records['N'].max():.0f}) "
        f"active names, T = {records['T'].median():.0f} weekly returns")
    if model:
        out(f"Model:      {model}")
    out("Residuals:  e = stage-1 characteristic residual (before the k = 5 residual PCA)")
    out("            u = e - g L' (after it) -- the panel GJR-GARCH fits D on")
    out("")
    out("IN-SAMPLE BY CONSTRUCTION. Blocks A, B and C are measured on the same 104")
    out("weeks the model was fitted on, so none of them is a forecast. The question")
    out("here is structural -- is the residual covariance diagonal -- not how well")
    out("the model predicts. Block D is the one out-of-sample number, and it is a")
    out("level check on D rather than a test of its shape.")
    out("")
    out("`model_sigma/total` is the one cross-sample ratio in block C: Sigma is built")
    out("at the window end (VIX-scaled F, a GARCH D forecast) while `total` is the")
    out("window's own realised variance, so it is a sanity check on the level, not the")
    out("calibration statistic -- that one lives in risk_diagnostics.parquet.")

    out.rule("A. RESIDUAL SPECTRUM vs MARCHENKO-PASTUR (median / IQR over windows)")
    out("Correlation matrix of the residual panel: each stock demeaned and divided by")
    out("its own window std, so the eigenvalues sum to N and each reads as a share of")
    out("total residual variance. MP upper edge = (1 + sqrt(N/df))^2, df = T for e and")
    out("T - k for u, whose k projected-out directions cost it that much rank.")
    out("")
    out.table(summarize(records, ["N", "T", "mp_edge_e", "mp_edge_frac_e",
                                  "n_above_e", "var_above_e",
                                  "mp_edge_u", "mp_edge_frac_u",
                                  "n_above_u", "var_above_u"]))
    out("")
    out("Top 10 eigenvalues as a fraction of N (= share of total residual variance):")
    out("")
    eig_e = [f"eig{i + 1:02d}_e" for i in range(TOP_EIGENVALUES)]
    eig_u = [f"eig{i + 1:02d}_u" for i in range(TOP_EIGENVALUES)]
    spectrum = pd.concat(
        {"e (before residual PCA)": summarize(records, eig_e)
            .rename(index=lambda c: c.replace("_e", "")),
         "u (after k = 5)": summarize(records, eig_u)
            .rename(index=lambda c: c.replace("_u", ""))},
        names=["panel", "eigenvalue"])
    out.table(spectrum)

    out.rule("B. DIFFUSE CORRELATION (median / IQR over windows)")
    out("Off-diagonal correlations of the residual panel. The noise benchmark is")
    out("E|r| = sqrt(2 / (pi df)) for independent series, df = T - 1 for e and")
    out("T - 1 - k for u. Stage 1 removes a weighted sector mean every week, so the")
    out("within-sector correlation is pushed negative by construction even under a")
    out("diagonal truth -- read within against across, not either against zero.")
    out("")
    out.table(summarize(records, [
        "mean_corr_e", "sd_corr_e", "mean_abs_corr_e", "noise_abs_corr_e",
        "within_corr_e", "across_corr_e",
        "mean_corr_u", "sd_corr_u", "mean_abs_corr_u", "noise_abs_corr_u",
        "within_corr_u", "across_corr_u", "within_pair_frac"]), decimals=4)

    for label, strategy in PORTFOLIOS.items():
        out.rule(f"C. PORTFOLIO VARIANCE DECOMPOSITION -- {label} ({strategy})")
        out("All terms are in-window variances of w applied to a weekly series,")
        out("and sys + resid_full + cross + drift = total exactly -- drift absorbs")
        out("everything involving the within-window exposure drift, and `drift_var`")
        out("is that series' own variance without its covariances with the rest.")
        out("`vol%` are annualised volatilities; everything else is a variance ratio.")
        out("")
        columns = [f"{label}.{term}" for term in C_TERMS]
        out.table(summarize(records, columns).rename(index=rename_for(columns, label)))

    out.rule("D. OUT-OF-SAMPLE LEVEL CHECK ON D (the week after each window)")
    out("Realized squared residual of the week after the window, over what the model")
    out("forecast: u2/D is the leftover residual against the GARCH diagonal, Lg2/pca")
    out("the residual PCA block against its own F block, e2/(D+pca) the two together.")
    out("A squared weekly return is a one-observation variance, so the mean is the")
    out("bias^2 statistic and the median sits near 0.455 (the median chi^2_1) when the")
    out("forecast is right.")
    out("")
    for label in PORTFOLIOS:
        columns = [f"{label}.{term}" for term in D_TERMS]
        out(f"-- {label}")
        out.table(summarize(records, columns).rename(index=rename_for(columns, label)))
        out("")

    out.rule("TIME SERIES AT 10 EVENLY SPACED DATES")
    out("-- A/B: spectrum and diffuse correlation")
    out.table(evenly_spaced(records, [
        "N", "mp_edge_frac_e", "n_above_e", "eig01_e", "var_above_e",
        "n_above_u", "var_above_u", "mean_abs_corr_e", "noise_abs_corr_e",
        "within_corr_e", "across_corr_e"]), decimals=4)
    for label in PORTFOLIOS:
        out("")
        out(f"-- C/D: {label}")
        columns = [f"{label}.{term}" for term in
                   ["vol% total", "resid_u/total", "pca_part/total", "cross/total",
                    "drift/total", "resid_u/pred_diag", "resid_full/pred_diag_e",
                    "garch_D/pred_diag", "model_sigma/total", "oos_u2/D"]]
        frame = evenly_spaced(records, columns)
        out.table(frame.rename(columns=rename_for(columns, label)))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC,
                        help="spec whose covariance settings and calendar to use")
    parser.add_argument("--every", type=int, default=1,
                        help="record every Nth rebalance date (default: 1, all of them)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the printed report to this file")
    parser.add_argument("--save", type=Path, default=None,
                        help="write the per-window records to this parquet")
    add_model_options(parser)
    args = parser.parse_args()

    pd.set_option("display.width", 200, "display.max_columns", 60)
    log = lambda text: print(text, file=sys.stderr, flush=True)     # noqa: E731
    log("Rebuilding the characteristic fits along the champion walk-forward...")
    records, model = collect(args.spec, max(1, args.every), args.output_dir,
                             log=log, options=args)

    out = Report()
    report(records, max(1, args.every), out, model=model)
    if args.out:
        out.write(Path(args.out))
        log(f"Wrote {args.out}")
    if args.save:
        records.to_parquet(args.save)
        log(f"Wrote {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
