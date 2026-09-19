#!/usr/bin/env python
"""Estimate the VIX exponent gamma per factor, from a finished run's risk diagnostics.

``factor_cov: vix`` multiplies the sample factor covariance by
``r ** gamma`` with ``r = VIX_t / median(VIX over the window)``. Which gamma is
a free choice, and 0.5 was picked in ``specs/timing_compare.yaml`` as the better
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

Honesty about the sample: everything is fitted on the FIRST HALF of the
rebalance dates, and the second half is then reported with the same code as an
out-of-sample check. A gamma pair chosen on the first half and confirmed on the
second is evidence; one chosen on the whole run is a description of the run.

**``--convex``: a knee instead of a line.** The model above is linear in
``x = log r``, so one exponent has to describe the whole range of r. The
estimator's convex option bends it once, above a knot:

    log(realized_k / pred_k) = a_k + g0 x + (g_tail - g0) w softplus((x - x0)/w)

with ``softplus(z) = log(1 + e^z)``, ``x0 = log(knot)`` and ``w = width`` in
log-ratio units — exactly ``factor_cov.convex_log_scale``, which is what the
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
    DEFAULT_STYLES, SECTOR_COLUMNS, industry_column_names,
)
from pipeline.estimation.factor_cov import convex_log_scale, softplus  # noqa: E402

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

def default_named_columns(constituents_path: Path) -> list:
    """The named block of the *current default* characteristic model.

    Its own column order: ``market``, the twelve sector columns, the default
    styles (five since 2026-09-19, ``rate_beta`` included), then the
    sub-industry dummies — the block is on by default, and how many columns it
    has is a property of ``constituents``, not of this script. Without that
    table, the block-off list; either way ``factor_names`` checks the length
    against the run's own K_char before using it.
    """
    named = ["market"] + [f"sector_{s}" for s in SECTOR_COLUMNS] + list(DEFAULT_STYLES)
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
# Assembly
# ---------------------------------------------------------------------------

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
    """Per-factor slopes and the two pooled slopes on one slice of the dates."""
    x = log_r.values
    rows = {}
    for k, name in enumerate(panel.columns):
        y = panel[name].values
        ok = np.isfinite(y) & np.isfinite(x)
        slope, se, n = ols_slope(y[ok], x[ok])
        rows[name] = {"Block": "named" if k < k_char else "pca",
                      "gamma": slope, "se": se, "n": n}
    table = pd.DataFrame(rows).T

    named_cols = list(panel.columns[:k_char])
    if not keep_market and "market" in named_cols:
        named_cols.remove("market")
    pca_cols = list(panel.columns[k_char:])

    pooled = {}
    for tag, cols in (("named", named_cols), ("pca", pca_cols)):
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
    parser.add_argument("--keep-market", action="store_true",
                        help="leave the market column in the pooled named estimate")
    parser.add_argument("--convex", action="store_true",
                        help="fit the convex (softplus) response instead of the "
                             "single slope: a grid over knot and width, picked by QLIKE")
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    risk_path = Path(args.run_dir) / "backtest" / "risk_diagnostics.parquet"
    if not risk_path.exists():
        print(f"No risk diagnostics at {risk_path}")
        return 1
    risk_diag = pd.read_parquet(risk_path)

    n_factors = sum(c.startswith("pred_var_factor_") for c in risk_diag.columns)
    named = default_named_columns(args.constituents)
    k_char = args.k_char if args.k_char is not None else len(named)
    names = factor_names(n_factors, k_char, named)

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

    print("\n=== Pooled (factor fixed effect, se clustered by rebalance date) ===\n")
    pooled_table = pd.DataFrame({
        tag: {f"gamma_{block}_hat": round(pools[tag][block]["gamma"], 3)
              for block in ("named", "pca")}
        | {f"se_{block}": round(pools[tag][block]["se"], 3)
           for block in ("named", "pca")}
        | {f"K_{block}": pools[tag][block]["K"] for block in ("named", "pca")}
        | {"T": pools[tag]["named"]["T"]}
        for tag in halves
    })
    print(pooled_table.to_string())

    print(f"\nFIRST-HALF ESTIMATES:  gamma_named_hat = "
          f"{pools['H1']['named']['gamma']:.3f}  "
          f"(rounded {round(pools['H1']['named']['gamma'], 2)}),  "
          f"gamma_pca_hat = {pools['H1']['pca']['gamma']:.3f}  "
          f"(rounded {round(pools['H1']['pca']['gamma'], 2)})")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.save)
        print(f"Saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
