#!/usr/bin/env python
"""Estimate the VIX exponent gamma per factor, from a finished run's risk diagnostics.

``factor_cov: vix`` multiplies the sample factor covariance by
``r ** gamma`` with ``r = VIX_t / median(VIX over the window)``. Which gamma is
a free choice, and 0.5 was picked in ``specs/archive/timing_compare.yaml`` as the better
of two guesses. This script asks the data instead.

The model the estimator asserts is

    realized_var_k = pred_var_k * r ** gamma_k                (*)

where ``pred_var_k`` is ``diag(F_sample)[k]``, the variance the *unscaled*
model predicted for factor k at a rebalance date, and ``realized_var_k`` is the
squared factor return over the week that followed — the factor model's own
(``FactorFit.realize_factor_returns``: for the characteristic model, its
constrained weighted cross-sectional regression re-run on that week). Both are
already written, per rebalance step, to ``backtest/risk_diagnostics.parquet`` by
any run whose ``factor_cov`` is ``sample`` — so the exponent can be read off a
run that never used the VIX at all. A run written before 2026-09-18 recorded
``r_next @ loadings`` instead, which for this factor model was not the factor
return at all (the market column is all ones, so it was the sum of ~500 stock
returns): re-run the backtest before fitting on one. Taking logs of (*),

    log(realized_k / pred_k) = a_k + gamma_k log r + e_kt

and the OLS slope of that regression is gamma_k. The intercept ``a_k`` is not a
nuisance to be dropped: ``log(chi^2_1)`` has mean -1.27, so a correctly
calibrated factor sits at an intercept near that and not at zero, and forcing
the line through the origin would push the level error into the slope.

What the noise does and does not do. A squared weekly return is a one-observation
estimate of that week's variance: ``e_kt`` has a standard deviation of about 2.2
in log space, which is enormous next to the spread of ``log r`` (about 0.3).
That makes each gamma_k imprecise — the standard errors below are large on
purpose — but it does not bias the slope, because the noise in the realized
proxy is independent of where the VIX stood. Precision is bought by pooling, not
by cleaning the proxy.

Two pooled estimates are reported, one per block of the characteristic factor
model: the named block (market, sectors, styles and, since 2026-09-19, the
sub-industry dummies) and the residual PCA block.
Pooling stacks the per-factor rows with a factor fixed effect, so each factor
keeps its own calibration level ``a_k`` and only the slope is shared. Standard
errors are clustered by rebalance date, because every factor's residual in a
given week is driven by the same week's market.

**The market column is excluded from the pooled named estimate.** Its "factor
return" is the cross-sectional mean of ~500 stock returns, whose realized
variance is an order of magnitude better measured than any other row's and whose
relationship to the VIX is the one relationship the VIX is built to describe;
leaving it in lets a single column decide a pooled slope meant to describe
every other named column. It is still printed as its own row, and
``--keep-market`` puts it back into the pool.

**The named block is reported in its parts** (``gamma_blocks``), because since
2026-09-21 the estimator can treat them apart: ``market only`` (the intercept
column), ``tilts (sec/sty)`` (the sector and style columns — the leg a
minimum-variance book hedges the market with), ``industries`` (the sub-industry
dummies), ``named (all)`` and ``residual PCA``. The pair to read off for
``factor_cov.gamma_market`` / ``gamma_named`` is ``market only`` against
``tilts (sec/sty)``, in the pooled table and again, calibrated on the bias
rather than the log slope, in the ``g*`` table at the end — which is now
reported per calendar half, so that a number chosen on H1 can be checked on H2.

Honesty about the sample: everything is fitted on the FIRST HALF of the
rebalance dates, and the second half is then reported with the same code as an
out-of-sample check. A gamma pair chosen on the first half and confirmed on the
second is evidence; one chosen on the whole run is a description of the run.

**``--convex``: a knee instead of a line.** The model above is linear in
``x = log r``, so one exponent has to describe the whole range of r. The
estimator's convex option bends it once, above a knot:

    log(realized_k / pred_k) = a_k + g0 x + (g_tail - g0) w softplus((x - x0)/w)

with ``softplus(z) = log(1 + e^z)``, ``x0 = log(knot)`` and ``w = width`` in
log-ratio units — exactly ``convex_log_scale`` below, which is what the
estimator applies. For a *fixed* ``(knot, width)`` the two features
``[x, w softplus((x - x0)/w)]`` enter linearly, so the fit is the same pooled
OLS with a factor fixed effect, and ``g0`` and ``g_tail = g0 + b2`` read off the
coefficients. ``(knot, width)`` itself is not linear, so it is chosen over a
small grid.

The grid point is picked by **QLIKE**, not by R^2: the fit is least squares in
logs, which targets a geometric mean, while the estimator is judged on how well
``pred_k * exp(phi(x))`` forecasts the *level* of realized variance. QLIKE
``mean(u - log u - 1)`` with ``u = realized / predicted`` is the loss that asks
that question, and it is steep on under-forecasts, which is where the tail lives.
The forecast scored is ``pred_k exp(phi(x))`` as the estimator would apply it,
levels included: with the realized factor returns now being the model's own, the
ratio ``realized / predicted`` is O(1) per factor (median 0.13-0.57 against the
0.455 a calibrated factor's median chi^2_1 gives), so QLIKE is a fair score and
not a contest about a units mismatch. It did once have to be: while the realized
"factor return" was ``r_next' loadings[:, k]`` the two sides differed by up to
five orders of magnitude, and each factor had to be levelled by a free constant
before QLIKE meant anything. Alongside it the per-bucket bias
``sqrt(mean(realized / predicted))`` by quintile of r shows *where* a curve is
right, which is the whole reason for wanting a knee.

Usage:
    python scripts/vix_gamma_fit.py
    python scripts/vix_gamma_fit.py output/backtest_compare/timing_compare/LO_RA2_sample
    python scripts/vix_gamma_fit.py --keep-market --save out.parquet
    python scripts/vix_gamma_fit.py --convex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.estimation.characteristics import (  # noqa: E402
    DEFAULT_STYLES, SECTOR_COLUMNS, STYLE_ORDER, industry_column_names,
)
from pipeline.estimation.factor_cov import softplus  # noqa: E402

# The characteristic model's intercept column (``characteristics.exposure_panel``).
MARKET_COLUMN = "market"


def convex_log_scale(x, g, g_tail, x0: float, width: float):
    """``phi(x) = g x + (g_tail - g) w softplus((x - x0) / w)`` — the tail hinge.

    The convex option the VIX estimator carried until 2026-09-25 (removed, see
    ``docs/decisions.md``); kept here so the ``--convex`` fit still runs.
    """
    return g * x + (g_tail - g) * width * softplus((x - x0) / width)

DEFAULT_RUN = "output/backtest_compare/timing_compare/LO_minvar_sample"

# A realized weekly factor return of exactly zero would give log 0; the same
# floor pipeline/risk_diagnostics.py uses on a squared return.
VAR_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# The VIX ratio the estimator would have seen
# ---------------------------------------------------------------------------

def vix_ratios(dates: pd.DatetimeIndex, weekly_index: pd.DatetimeIndex,
               vix: pd.Series, window_weeks: int) -> pd.Series:
    """``VIX_t / median(VIX over the window)`` at each rebalance date.

    The same rule ``VixScaledFactorCov.ratio`` applies: the window is the
    ``window_weeks`` weekly dates ending at the rebalance date (so its first
    date is what ``fit.factor_returns.index[0]`` would be), the median runs over
    the daily VIX quotes that span it, and ``VIX_t`` is the last quote on or
    before the rebalance date.
    """
    out = {}
    for date in dates:
        loc = weekly_index.get_loc(date)
        start = weekly_index[max(0, loc - window_weeks + 1)]
        history = vix.loc[start:date]
        if len(history) == 0:
            history = vix.loc[:date]
        if len(history) == 0:
            continue
        median = float(history.median())
        latest = float(history.iloc[-1])
        if median > 0 and np.isfinite(latest):
            out[date] = latest / median
    return pd.Series(out).reindex(dates)


# ---------------------------------------------------------------------------
# Factor names
# ---------------------------------------------------------------------------

def default_named_columns(constituents_path: Path, styles=None) -> list:
    """The named block of the characteristic model, default styles unless told.

    Its own column order: ``market``, the twelve sector columns, the styles
    (``styles``, default the five defaults, ``rate_beta`` included; always in
    ``STYLE_ORDER``, as the model orders them), then the sub-industry dummies —
    the block is on by default, and how many columns it has is a property of
    ``constituents``, not of this script. Without that table, the block-off
    list; either way ``factor_names`` checks the length against the run's own
    K_char before using it.
    """
    styles = DEFAULT_STYLES if styles is None else styles
    named = (["market"] + [f"sector_{s}" for s in SECTOR_COLUMNS]
             + [s for s in STYLE_ORDER if s in styles])
    if not constituents_path.exists():
        return named
    return named + industry_column_names(pd.read_parquet(constituents_path))


def factor_names(n_factors: int, k_char: int, named: list) -> list:
    """Names for the diagnostic columns, in the order the backtest wrote them.

    ``named`` is the characteristic model's named block as this script guesses
    it (``default_named_columns``). If it does not line up with the run's own
    ``k_char`` — a different style set, the sub-industry block off, a different
    ``industry_min_members`` — the named block falls back to positional labels;
    the block split, which is all the pooling needs, is ``k_char`` either way.
    """
    if len(named) != k_char:
        named = [f"named_{i + 1}" for i in range(k_char)]
    return list(named) + [f"ResidPC{i + 1}" for i in range(n_factors - k_char)]


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------

def ols_slope(y: np.ndarray, x: np.ndarray) -> tuple:
    """OLS of ``y`` on ``x`` with an intercept -> (slope, homoskedastic se, n)."""
    n = len(y)
    if n < 5 or np.ptp(x) == 0:
        return np.nan, np.nan, n
    xc = x - x.mean()
    sxx = float(xc @ xc)
    slope = float(xc @ (y - y.mean()) / sxx)
    resid = y - y.mean() - slope * xc
    sigma2 = float(resid @ resid) / (n - 2)
    return slope, float(np.sqrt(sigma2 / sxx)), n


def pooled_slope(Y: np.ndarray, x: np.ndarray) -> tuple:
    """Pooled slope of ``Y`` (T, K) on ``x`` (T,) with a per-factor fixed effect.

    Within-transforming each factor's column removes its own intercept
    (Frisch-Waugh), after which the common slope is the ordinary one on the
    stacked, demeaned data. The standard error is clustered by date: the K
    residuals of one rebalance week are the same week's surprise seen through K
    factors, and treating them as K independent observations would overstate the
    evidence roughly K-fold.

    Returns ``(slope, clustered se, T, K)``. Columns that are entirely missing
    are dropped; remaining gaps are handled by demeaning each column on its own
    observed rows and treating the gaps as zero-weight.
    """
    Y = np.asarray(Y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok_cols = np.isfinite(Y).sum(axis=0) >= 5
    Y = Y[:, ok_cols]
    T, K = Y.shape
    if K == 0 or np.ptp(x) == 0:
        return np.nan, np.nan, T, K

    mask = np.isfinite(Y) & np.isfinite(x)[:, None]
    Yc = np.where(mask, Y, 0.0)
    counts = mask.sum(axis=0)
    col_mean = Yc.sum(axis=0) / np.maximum(counts, 1)
    xbar = float(x[np.isfinite(x)].mean())
    xc = np.where(mask, (x - xbar)[:, None], 0.0)
    Yc = np.where(mask, Y - col_mean[None, :], 0.0)

    sxx = float((xc ** 2).sum())
    if sxx <= 0:
        return np.nan, np.nan, T, K
    slope = float((xc * Yc).sum() / sxx)
    resid = np.where(mask, Yc - slope * xc, 0.0)
    # Cluster by date: meat = sum_t (sum_k x_tc u_tk)^2.
    per_date = (xc * resid).sum(axis=1)
    meat = float((per_date ** 2).sum())
    se = float(np.sqrt(meat) / sxx) if meat > 0 else np.nan
    return slope, se, T, K


# ---------------------------------------------------------------------------
# Convex mode: a knee at a knot, chosen by QLIKE
# ---------------------------------------------------------------------------

KNOTS = (1.2, 1.3, 1.4, 1.5, 1.6)      # in VIX-ratio units
WIDTHS = (0.05, 0.1, 0.2)              # in log-ratio units


def convex_features(x: np.ndarray, knot: float, width: float) -> np.ndarray:
    """(T, 2) regressors ``[x, w softplus((x - log knot) / w)]``.

    The second column is exactly the term ``convex_log_scale`` adds, divided by
    its coefficient ``g_tail - g0`` — so a regression of the log variance ratio
    on these two columns has slopes ``(g0, g_tail - g0)``.
    """
    return np.column_stack([x, width * softplus((x - np.log(knot)) / width)])


def pooled_coefs(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Pooled OLS of ``Y`` (T, K) on ``X`` (T, p) with a per-factor fixed effect.

    Within-transforming each factor's column removes its own intercept
    (Frisch-Waugh), so the shared slopes are the ordinary ones on the stacked,
    demeaned rows. Each factor is demeaned on its own observed rows, which is
    what makes a gap in one column harmless. Returns the (p,) coefficients, or
    NaNs if there is nothing to fit.
    """
    Y, X = np.asarray(Y, dtype=float), np.asarray(X, dtype=float)
    rows_y, rows_x = [], []
    ok_x = np.isfinite(X).all(axis=1)
    for k in range(Y.shape[1]):
        ok = np.isfinite(Y[:, k]) & ok_x
        if ok.sum() < 5:
            continue
        y, Xk = Y[ok, k], X[ok]
        rows_y.append(y - y.mean())
        rows_x.append(Xk - Xk.mean(axis=0))
    if not rows_y:
        return np.full(X.shape[1], np.nan)
    return np.linalg.lstsq(np.vstack(rows_x), np.concatenate(rows_y), rcond=None)[0]


def pooled_qlike(realized: np.ndarray, pred: np.ndarray) -> float:
    """``mean(u - log u - 1)`` with ``u = realized / pred``, over every finite entry.

    Patton's QLIKE, the same loss ``pipeline/risk_diagnostics.py`` scores
    portfolios with, pooled over factors and dates instead. Zero for a perfect
    forecast, steep on under-forecasts and gentle on over-forecasts.
    """
    u = np.maximum(realized, VAR_FLOOR) / pred
    u = u[np.isfinite(u) & (u > 0)]
    return float((u - np.log(u) - 1.0).mean()) if len(u) else np.nan


def pooled_bias(realized: np.ndarray, pred: np.ndarray) -> float:
    """``sqrt(mean(realized / pred))`` — the bias statistic on a factor panel.

    The portfolio bias statistic is ``std(realized_return / sqrt(pred_var))``;
    for a mean-zero return that is the square root of the mean of
    ``realized_var / pred_var``, which is what a panel of squared factor returns
    can report. 1 is calibrated, above 1 is under-forecast.
    """
    u = realized / pred
    u = u[np.isfinite(u) & (u >= 0)]
    return float(np.sqrt(u.mean())) if len(u) else np.nan


def curve_forecast(pred: np.ndarray, x: np.ndarray, g0: float, g_tail: float,
                   knot: float, width: float) -> np.ndarray:
    """``pred_{k,t} exp(phi(x_t))`` — the forecast one curve implies.

    ``exp(phi)`` is the estimator's own multiplier (``convex_log_scale``), so
    this is F's diagonal as the estimator would have scaled it at that week's
    VIX ratio: exactly what is deployed, level and all. Nothing is calibrated
    out per factor. That was necessary while the diagnostics' realized factor
    return was ``r_next' loadings[:, k]`` — for the characteristic model a sum
    of a few hundred stock returns against the variance of one regression
    coefficient, which put the two sides orders of magnitude apart and made
    QLIKE a contest about units. The realized factor returns are now the
    model's own, so the level is the model's own too, and leaving it in is what
    makes QLIKE the loss the estimator is actually judged on.
    """
    return pred * np.exp(convex_log_scale(x, g0, g_tail, float(np.log(knot)), width))[:, None]


def fit_convex(Y: np.ndarray, x: np.ndarray, knot: float, width: float) -> tuple:
    """``(g0, g_tail)`` at a fixed ``(knot, width)``."""
    b = pooled_coefs(Y, convex_features(x, knot, width))
    return float(b[0]), float(b[0] + b[1])


def bucket_bias(realized: np.ndarray, pred: np.ndarray, r: np.ndarray) -> pd.DataFrame:
    """Per-bucket n / mean r / bias / QLIKE, by quintile of ``r`` plus the top decile."""
    edges = np.quantile(r, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    edges[0] -= 1e-9
    names = ["Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)"]
    labels = np.asarray(pd.cut(r, bins=edges, labels=names))
    masks = {name: labels == name for name in names}
    masks["Top decile"] = r >= np.quantile(r, 0.9)

    rows = {}
    for name, mask in masks.items():
        rows[name] = {"n": int(mask.sum()), "mean_r": float(r[mask].mean()),
                      "bias": pooled_bias(realized[mask], pred[mask]),
                      "qlike": pooled_qlike(realized[mask], pred[mask])}
    return pd.DataFrame(rows).T


def run_convex(real: pd.DataFrame, pred: pd.DataFrame, log_r: pd.Series,
               k_char: int, keep_market: bool, cut: int) -> None:
    """Fit the convex curve on the first half, score the grid, report the tail.

    ``real`` and ``pred`` are the realized and predicted factor-variance panels
    on the same dates as ``log_r``; ``cut`` splits them into the fitting half
    and the check half, exactly as the linear mode splits them. The market
    column is held out of the pool for the same reason it is held out there.
    """
    named = [c for c in real.columns[:k_char] if keep_market or c != "market"]
    pca = list(real.columns[k_char:])
    cols = named + pca
    real, pred = real[cols].values, pred[cols].values
    x = log_r.values

    # The regressand: log(realized_k / pred_k), the same panel the linear mode
    # regresses on log r; here on two features instead of one.
    Y = np.log(np.maximum(real, VAR_FLOOR) / pred)
    Y[~np.isfinite(Y)] = np.nan

    fit_half = slice(0, cut)
    parts = {"H1 (fitted)": fit_half, "H2 (check)": slice(cut, None)}

    grid = {}
    for knot in KNOTS:
        for width in WIDTHS:
            g0, g_tail = fit_convex(Y[fit_half], x[fit_half], knot, width)
            forecast = curve_forecast(pred, x, g0, g_tail, knot, width)
            grid[(knot, width)] = {"g0": g0, "g_tail": g_tail} | {
                f"QLIKE {tag.split()[0]}": pooled_qlike(real[sl], forecast[sl])
                for tag, sl in parts.items()}

    table = pd.DataFrame(grid).T.round(4)
    table.index.names = ["knot", "width"]
    print(f"\n=== Convex fit: grid over (knot, width), pooled over {len(cols)} factors "
          f"({'with' if keep_market else 'without'} the market column) ===\n")
    print(table.to_string())

    knot, width = min(grid, key=lambda key: grid[key]["QLIKE H1"])
    g0, g_tail = grid[(knot, width)]["g0"], grid[(knot, width)]["g_tail"]
    print(f"\nBEST by QLIKE on the fitting half:  knot {knot}  width {width}  "
          f"g0 {g0:.3f}  g_tail {g_tail:.3f}   "
          f"(rounded: gamma {round(g0, 2)}, gamma_tail {round(g_tail, 2)})")
    # The same line for the check half, and how much of the grid it spans. A
    # grid whose QLIKE varies in the fourth decimal has not chosen anything, and
    # a fitting-half winner that is the check half's loser has chosen noise.
    spread = table["QLIKE H1"].max() - table["QLIKE H1"].min()
    alt = min(grid, key=lambda key: grid[key]["QLIKE H2"])
    print(f"  QLIKE spread across the whole grid on the fitting half: {spread:.4f}")
    print(f"  the check half would have picked instead:  knot {alt[0]}  width {alt[1]}  "
          f"g0 {grid[alt]['g0']:.3f}  g_tail {grid[alt]['g_tail']:.3f}")

    for tag, idx in (("named block", range(len(named))),
                     ("residual PCA", range(len(named), len(cols)))):
        idx = list(idx)
        if not idx:
            continue
        gb0, gbt = fit_convex(Y[fit_half][:, idx], x[fit_half], knot, width)
        print(f"  the same knot and width, fitted to the {tag:<14} "
              f"({len(idx):>2} factors):  g0 {gb0:.3f}  g_tail {gbt:.3f}")

    print("\n=== Per-bucket bias sqrt(mean(realized/predicted)) and QLIKE, by "
          "quintile of the VIX ratio ===")
    print("(`linear g=1` is the deployed default; `convex` is the best grid point above)\n")
    flat = curve_forecast(pred, x, 1.0, 1.0, knot, width)
    bent = curve_forecast(pred, x, g0, g_tail, knot, width)
    for tag, sl in parts.items():
        r = np.exp(x[sl])
        side = pd.concat(
            {"linear g=1": bucket_bias(real[sl], flat[sl], r)[["n", "mean_r", "bias", "qlike"]],
             "convex": bucket_bias(real[sl], bent[sl], r)[["bias", "qlike"]]}, axis=1)
        print(f"--- {tag} ---")
        print(side.round(3).to_string())
        print()


# ---------------------------------------------------------------------------
# Calm mode: a second slope below r = 1
# ---------------------------------------------------------------------------

def side_slopes(panel: pd.DataFrame, log_r: pd.Series, cols: list,
                x0_calm: float = 0.0) -> dict:
    """Pooled slopes fitted separately to the weeks below and above a knot.

    The estimator's ``gamma_calm`` option gives the response its own slope
    below ``knot_calm`` (``x0_calm = log knot_calm``, 0 by default — the VIX at
    its own window median) and keeps ``gamma`` above it, joined by a softplus
    hinge. Far from the knot each side is a straight line, so each side's slope
    is what a pooled regression *restricted to that side's weeks* estimates —
    the same regression the linear mode runs on all of them, split in two. The
    hinge's smoothing makes this slightly approximate near the knot and exact
    away from it, which is where the weeks that matter are.

    Returns ``{"g_calm": ..., "se_calm": ..., "n_calm": ..., "g": ..., ...}``
    with ``g_calm`` the calm-side slope and ``g`` the body one.
    """
    x = log_r.values
    below, above = x < x0_calm, x >= x0_calm
    out = {}
    for tag, mask in (("calm", below), ("", above)):
        key = f"g_{tag}" if tag else "g"
        slope, se, _T, _K = pooled_slope(panel[cols].values[mask], x[mask])
        out[key] = slope
        out[f"se_{tag}" if tag else "se"] = se
        out[f"n_{tag}" if tag else "n"] = int(mask.sum())
    return out


def gamma_for_unit_bias(real: np.ndarray, pred: np.ndarray, x: np.ndarray,
                        lo: float = -2.0, hi: float = 12.0) -> float:
    """The exponent that makes ``sqrt(mean(real / (pred e^{g x})))`` equal 1.

    The log-space slope above is a statement about a geometric mean; the
    calibration the portfolios are judged on — the bias statistic — is an
    arithmetic one, and on a panel this noisy the two need not agree. This
    answers the arithmetic question directly on one side of the knot: what
    single exponent would have made that side's pooled bias exactly 1.

    On the calm side every ``x`` is negative, so raising ``g`` lowers the
    forecast and raises the bias: the map is monotone and a bisection finds it.
    Returns NaN if the answer is outside ``[lo, hi]``, which is a statement
    that no exponent in a sane range calibrates that side.
    """
    ok = np.isfinite(real) & np.isfinite(pred) & (pred > 0)
    if ok.sum() < 20:
        return np.nan

    def bias(g: float) -> float:
        u = real[ok] / (pred[ok] * np.exp(g * np.broadcast_to(x[:, None], real.shape)[ok]))
        return float(np.sqrt(u.mean()))

    if not (bias(lo) - 1.0) * (bias(hi) - 1.0) < 0:
        return np.nan
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (bias(lo) - 1.0) * (bias(mid) - 1.0) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def gamma_blocks(columns, k_char: int, keep_market: bool) -> dict:
    """``{label: columns}`` — the groups every fit in this script is pooled over.

    The named block is not one thing, and since 2026-09-21 the estimator can
    say so (``factor_cov.gamma_market``). So the groups are spelled out:

      ``market``   the intercept column alone. Its "factor return" is the
                   cross-sectional mean of ~500 stock returns, so its realized
                   variance is far better measured than any other row's and its
                   relationship to the VIX is the one the VIX is built to
                   describe. It decides its own exponent and nobody else's.
      ``tilts``    the sector and style columns — the named block minus the
                   market and minus the sub-industry dummies. These are the leg
                   a minimum-variance book hedges its market exposure with, and
                   ``gamma_named`` is their number once the market has its own.
      ``industry`` the sub-industry dummies, 38 of the 56 named columns and by
                   far the noisiest — many are live for only part of the
                   calendar. Reported apart rather than allowed to decide a
                   pooled slope on their weight of numbers.
      ``named``    all of the above bar the market (or with it, under
                   ``--keep-market``): what ``gamma_named`` covers today.
      ``pca``      the residual PCA block, ``gamma_pca``.

    Empty groups are dropped, so a run without the sub-industry block simply
    has no ``industry`` row and a model with no market column no ``market`` one.
    """
    columns = list(columns)
    named_all = columns[:k_char]
    named = [c for c in named_all if keep_market or c != MARKET_COLUMN]
    groups = {
        "market only": [c for c in named_all if c == MARKET_COLUMN],
        "tilts (sec/sty)": [c for c in named
                            if c != MARKET_COLUMN and not c.startswith("ind_")],
        "industries": [c for c in named if c.startswith("ind_")],
        "named (all)": named,
        "residual PCA": columns[k_char:],
    }
    return {label: cols for label, cols in groups.items() if cols}


def run_calm(panel: pd.DataFrame, log_r: pd.Series, k_char: int,
             keep_market: bool, cut: int, knot_calm: float,
             real: pd.DataFrame = None, pred: pd.DataFrame = None) -> None:
    """Report the calm-side slope per block, pooled and by calendar half.

    The number to read off is ``g_calm``: the elasticity of realized factor
    variance to the VIX ratio over the weeks the VIX sat *below* its window
    median. If it is materially larger than the body slope ``g``, one constant
    exponent is under-reacting on the calm side and ``gamma_calm`` is what the
    data is asking for; if the two agree, the straight line is enough.

    The groups are ``gamma_blocks``: the market column and the sector/style
    tilts apart, because ``gamma_market`` / ``gamma_named`` are now two
    separate exponents over what used to be one block, and the pair
    ``(g_market, g_tilt)`` this prints is what that option is set from.
    """
    x0_calm = float(np.log(knot_calm))
    blocks = gamma_blocks(panel.columns, k_char, keep_market)

    print(f"\n=== Calm-side fit: the slope below and above knot_calm = {knot_calm} "
          f"(x0 = {x0_calm:.3f}) ===")
    print("g_calm is fitted on the weeks with log r < x0 only, g on the rest; "
          "each is\nthe same pooled regression (factor fixed effect, se "
          "clustered by date) as the\nlinear mode runs on all the weeks at once.\n")

    rows = {}
    halves = {"H1 (fit)": slice(0, cut), "H2 (check)": slice(cut, None),
              "All": slice(None)}
    for tag, sl in halves.items():
        sub, xs = panel.iloc[sl], log_r.iloc[sl]
        for block, cols in blocks.items():
            rows[(block, tag)] = pd.Series(side_slopes(sub, xs, cols, x0_calm))
    table = pd.DataFrame(rows).T
    table.index.names = ["block", "sample"]
    print(table.to_string(float_format=lambda v: f"{v:0.3f}"))

    if real is None:
        return
    print("\n--- the same two sides, calibrated on the BIAS instead of the log "
          "slope, PER CALENDAR HALF ---")
    print("`bias` is sqrt(mean(realized / predicted)) on that side's weeks as the run\n"
          "forecast them; `g* ` the exponent that would have made it exactly 1. The\n"
          "`market only` and `tilts (sec/sty)` rows are the pair "
          "(gamma_market, gamma_named)\nthat `factor_cov.gamma_market` is set from; "
          "a g* that holds across H1 and H2\nis evidence, one that does not is the "
          "calendar.\n")
    x = log_r.values
    below, above = x < x0_calm, x >= x0_calm
    rows = {}
    for block, cols in blocks.items():
        R, P = real[cols].values, pred[cols].values
        for half, sl in halves.items():
            half_mask = np.zeros(len(x), dtype=bool)
            half_mask[sl] = True
            entry = {}
            for tag, side in (("calm", below), ("body+tail", above)):
                mask = side & half_mask
                u = R[mask] / P[mask]
                u = u[np.isfinite(u) & (u >= 0)]
                entry[f"bias {tag}"] = float(np.sqrt(u.mean())) if len(u) else np.nan
                entry[f"g* {tag}"] = gamma_for_unit_bias(R[mask], P[mask], x[mask])
            entry["n weeks"] = int(half_mask.sum())
            rows[(block, half)] = pd.Series(entry)
    bias_table = pd.DataFrame(rows).T
    bias_table.index.names = ["block", "sample"]
    print(bias_table.to_string(float_format=lambda v: f"{v:0.3f}"))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def unscale_vix(risk_diag: pd.DataFrame, k_char: int,
                names: list = None) -> pd.DataFrame:
    """Undo the VIX multiplier a ``vix`` run already applied to ``pred_var_factor_k``.

    Everything in this script regresses ``log(realized_k / pred_k)`` on
    ``log r``, which estimates the *total* elasticity only when ``pred_k`` is
    the unscaled base F — a run whose ``factor_cov`` was ``sample``. A ``vix``
    run's diagnostics record what it did, as the log multiplier on the factor
    variances (``vix_scale``, or ``vix_scale_named`` / ``vix_scale_pca`` when
    the two blocks differ), so dividing ``pred_k`` by ``exp`` of that recovers
    ``diag(F_base)`` exactly and the fit means the same thing it means on a
    ``sample`` run. Returns the frame unchanged when there is nothing to undo.

    ``vix_scale_industry`` and ``vix_scale_market`` are the two columns of the
    named block that can carry a multiplier of their own — the sub-industry
    dummies (``gamma_calm_industry``, which is null by default and so *does*
    differ from the named block below the calm knot) and the market column
    (``gamma_market``, off by default). Both are applied to exactly their own
    columns, which ``names`` locates: the market by name, as the estimator
    does, and the sub-industries by the ``ind_`` prefix the column set uses.
    Without those columns everything in the named block takes
    ``vix_scale_named``, which is what every run before they existed did.
    """
    if "vix_scale" in risk_diag.columns:
        blocks = {slice(None): risk_diag["vix_scale"]}
    elif "vix_scale_named" in risk_diag.columns:
        blocks = {slice(0, k_char): risk_diag["vix_scale_named"],
                  slice(k_char, None): risk_diag["vix_scale_pca"]}
    else:
        return risk_diag

    out = risk_diag.copy()
    n_factors = sum(c.startswith("pred_var_factor_") for c in risk_diag.columns)
    per_factor = {}
    for block, phi in blocks.items():
        for k in range(1, n_factors + 1)[block]:
            per_factor[k] = phi
    for column, prefix in (("vix_scale_industry", "ind_"),
                           ("vix_scale_market", MARKET_COLUMN)):
        if column not in risk_diag.columns or names is None:
            continue
        for i, name in enumerate(names[:k_char]):
            if name == prefix or (prefix.endswith("_") and name.startswith(prefix)):
                per_factor[i + 1] = risk_diag[column]
    for k, phi in per_factor.items():
        out[f"pred_var_factor_{k}"] = risk_diag[f"pred_var_factor_{k}"] / np.exp(phi)
    return out


def var_panels(risk_diag: pd.DataFrame, names: list) -> tuple:
    """``(realized_var, pred_var)`` panels, one column per factor.

    The same two columns ``log_ratio_panel`` divides; the convex mode needs them
    apart, because QLIKE is a loss on the levels and not on their ratio's log.
    """
    real, pred = {}, {}
    for k, name in enumerate(names, start=1):
        pred[name] = risk_diag[f"pred_var_factor_{k}"].where(
            risk_diag[f"pred_var_factor_{k}"] > 0)
        real[name] = risk_diag[f"realized_var_factor_{k}"]
    index = risk_diag.index
    return pd.DataFrame(real, index=index), pd.DataFrame(pred, index=index)


def log_ratio_panel(risk_diag: pd.DataFrame, names: list) -> pd.DataFrame:
    """``log(realized_var_k / pred_var_k)`` per rebalance date, one column per factor."""
    cols = {}
    for k, name in enumerate(names, start=1):
        pred = risk_diag[f"pred_var_factor_{k}"]
        real = risk_diag[f"realized_var_factor_{k}"]
        ratio = np.maximum(real, VAR_FLOOR) / pred
        cols[name] = np.log(ratio.where((pred > 0) & real.notna()))
    return pd.DataFrame(cols, index=risk_diag.index).replace([np.inf, -np.inf], np.nan)


def fit_half(panel: pd.DataFrame, log_r: pd.Series, names: list, k_char: int,
             keep_market: bool) -> tuple:
    """Per-factor slopes and the pooled slope per group on one slice of the dates.

    The groups are ``gamma_blocks``: ``named (all)`` and ``residual PCA`` are
    the two ``gamma_named`` / ``gamma_pca`` describe, and ``market only`` /
    ``tilts (sec/sty)`` / ``industries`` are the split inside the first of them
    that ``factor_cov.gamma_market`` can now act on.
    """
    x = log_r.values
    rows = {}
    for k, name in enumerate(panel.columns):
        y = panel[name].values
        ok = np.isfinite(y) & np.isfinite(x)
        slope, se, n = ols_slope(y[ok], x[ok])
        rows[name] = {"Block": "named" if k < k_char else "pca",
                      "gamma": slope, "se": se, "n": n}
    table = pd.DataFrame(rows).T

    pooled = {}
    for tag, cols in gamma_blocks(panel.columns, k_char, keep_market).items():
        slope, se, T, K = pooled_slope(panel[cols].values, x)
        pooled[tag] = {"gamma": slope, "se": se, "T": T, "K": K}
    return table, pooled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", type=Path,
                        default=REPO_ROOT / DEFAULT_RUN,
                        help="a finished strategy directory whose factor_cov was `sample`")
    parser.add_argument("--macro", type=Path, default=REPO_ROOT / "output/data/macro.parquet")
    parser.add_argument("--weekly", type=Path,
                        default=REPO_ROOT / "output/data/returns_weekly.parquet")
    parser.add_argument("--window-weeks", type=int, default=104)
    parser.add_argument("--constituents", type=Path,
                        default=REPO_ROOT / "output/data/constituents.parquet",
                        help="table the sub-industry column set is read off")
    parser.add_argument("--k-char", type=int, default=None,
                        help="factors in the named block (default: 1 + sectors "
                             "+ styles + sub-industries)")
    parser.add_argument("--styles", type=str, default=None,
                        help="comma-separated style list of the run, when it is "
                             "not the default five (names the named block)")
    parser.add_argument("--keep-market", action="store_true",
                        help="leave the market column in the pooled named estimate")
    parser.add_argument("--convex", action="store_true",
                        help="fit the convex (softplus) response instead of the "
                             "single slope: a grid over knot and width, picked by QLIKE")
    parser.add_argument("--knot-calm", type=float, default=1.0,
                        help="VIX ratio below which the calm-side slope is "
                             "fitted separately (factor_cov.knot_calm)")
    parser.add_argument("--keep-vix-scale", action="store_true",
                        help="do NOT divide out the VIX multiplier a `vix` run "
                             "already applied, so the slopes reported are the "
                             "*residual* elasticity on top of its exponents")
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    risk_path = Path(args.run_dir) / "backtest" / "risk_diagnostics.parquet"
    if not risk_path.exists():
        print(f"No risk diagnostics at {risk_path}")
        return 1
    risk_diag = pd.read_parquet(risk_path)

    n_factors = sum(c.startswith("pred_var_factor_") for c in risk_diag.columns)
    styles = None if args.styles is None else \
        [name.strip() for name in args.styles.split(",") if name.strip()]
    named = default_named_columns(args.constituents, styles)
    k_char = args.k_char if args.k_char is not None else len(named)
    names = factor_names(n_factors, k_char, named)
    scaled = not args.keep_vix_scale and any(c.startswith("vix_scale")
                                             for c in risk_diag.columns)
    if scaled:
        risk_diag = unscale_vix(risk_diag, k_char, names)

    vix = pd.to_numeric(pd.read_parquet(args.macro)["vix"], errors="coerce").dropna()
    vix = vix[vix > 0]
    weekly_index = pd.read_parquet(args.weekly).index
    r = vix_ratios(risk_diag.index, weekly_index, vix, args.window_weeks)
    log_r = np.log(r).dropna()

    panel = log_ratio_panel(risk_diag, names).loc[log_r.index]
    # The last rebalance has no following week, so its realized row is all NaN.
    keep = panel.notna().any(axis=1)
    panel, log_r = panel[keep], log_r[keep]

    cut = len(panel) // 2
    halves = {"H1": slice(0, cut), "H2": slice(cut, None)}

    pd.set_option("display.width", 200, "display.max_columns", 40)
    print(f"\nRun:        {args.run_dir}")
    print(f"Factors:    {n_factors}  (named block 1-{k_char}, residual PCA "
          f"{k_char + 1}-{n_factors})")
    print(f"Rebalances: {len(panel)}  ({panel.index[0].date()} -> {panel.index[-1].date()}), "
          f"split at {panel.index[cut].date()}")
    print(f"log r:      sd {log_r.std():.3f}, min {log_r.min():.3f}, max {log_r.max():.3f}")
    if scaled:
        print("Predicted variances: the run's own VIX multiplier divided out "
              "(vix_scale*), so\n            the slopes below are TOTAL "
              "elasticities, as on a `sample` run")
    print("Pooled named estimate " + ("includes" if args.keep_market else "EXCLUDES")
          + " the market column"
          + ("" if args.keep_market else " (its factor return is a sum of ~500 stock "
                                         "returns; see the module docstring)"))

    if args.convex:
        real, pred = var_panels(risk_diag, names)
        run_convex(real.loc[panel.index], pred.loc[panel.index], log_r,
                   k_char, args.keep_market, cut)
        return 0

    tables, pools = {}, {}
    for tag, sl in halves.items():
        tables[tag], pools[tag] = fit_half(panel.iloc[sl], log_r.iloc[sl],
                                           names, k_char, args.keep_market)

    out = pd.DataFrame({
        "Block": tables["H1"]["Block"],
        "gamma H1": tables["H1"]["gamma"].astype(float).round(3),
        "se H1": tables["H1"]["se"].astype(float).round(3),
        "gamma H2": tables["H2"]["gamma"].astype(float).round(3),
        "se H2": tables["H2"]["se"].astype(float).round(3),
        "n H1": tables["H1"]["n"],
    })
    print("\n=== Per-factor slope of log(realized/predicted) on log(VIX ratio) ===\n")
    print(out.to_string())

    print("\n=== Pooled (factor fixed effect, se clustered by rebalance date) ===")
    print("One row per group; `market only` and `tilts (sec/sty)` are the pair "
          "gamma_market /\ngamma_named splits `named (all)` into.\n")
    groups = list(pools["H1"])
    pooled_table = pd.DataFrame({
        (tag, field): {block: round(pools[tag][block][key], 3)
                       for block in groups}
        for tag in halves
        for field, key in (("gamma", "gamma"), ("se", "se"), ("K", "K"))
    })
    print(pooled_table.to_string())
    print(f"T = {pools['H1'][groups[0]]['T']} (H1), "
          f"{pools['H2'][groups[0]]['T']} (H2)")

    real_panel, pred_panel = var_panels(risk_diag, names)
    run_calm(panel, log_r, k_char, args.keep_market, cut, args.knot_calm,
             real_panel.loc[panel.index], pred_panel.loc[panel.index])

    def first_half(block: str) -> str:
        g = pools["H1"].get(block, {}).get("gamma", np.nan)
        return f"{g:.3f} (rounded {round(g, 2)})"

    print(f"\nFIRST-HALF ESTIMATES:  gamma_named_hat = {first_half('named (all)')},  "
          f"gamma_pca_hat = {first_half('residual PCA')}")
    print(f"  split in two:        gamma_market_hat = {first_half('market only')},  "
          f"gamma_named_hat (tilts) = {first_half('tilts (sec/sty)')}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.save)
        print(f"Saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
