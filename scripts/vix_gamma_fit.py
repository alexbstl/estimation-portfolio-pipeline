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
squared factor return over the week that followed. Both are already written,
per rebalance step, to ``backtest/risk_diagnostics.parquet`` by any run whose
``factor_cov`` is ``sample`` — so the exponent can be read off a run that never
used the VIX at all. Taking logs of (*),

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
model: the named block (market, sectors, styles) and the residual PCA block.
Pooling stacks the per-factor rows with a factor fixed effect, so each factor
keeps its own calibration level ``a_k`` and only the slope is shared. Standard
errors are clustered by rebalance date, because every factor's residual in a
given week is driven by the same week's market.

**The market column is excluded from the pooled named estimate.** Its "factor
return" is the cross-sectional mean of ~500 stock returns, whose realized
variance is an order of magnitude better measured than any other row's and whose
relationship to the VIX is the one relationship the VIX is built to describe;
leaving it in lets a single column decide a pooled slope meant to describe
seventeen. It is still printed as its own row, and ``--keep-market`` puts it back
into the pool.

Honesty about the sample: everything is fitted on the FIRST HALF of the
rebalance dates, and the second half is then reported with the same code as an
out-of-sample check. A gamma pair chosen on the first half and confirmed on the
second is evidence; one chosen on the whole run is a description of the run.

Usage:
    python scripts/vix_gamma_fit.py
    python scripts/vix_gamma_fit.py output/backtest_compare/timing_compare/LO_RA2_sample
    python scripts/vix_gamma_fit.py --keep-market --save out.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.estimation.characteristics import ALL_STYLES, SECTOR_COLUMNS  # noqa: E402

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

def factor_names(n_factors: int, k_char: int) -> list:
    """Names for the diagnostic columns, in the order the backtest wrote them.

    The characteristic model's own order: ``market``, the twelve sector columns,
    the styles, then the residual PCs. If the counts do not line up (a different
    style set, say) the named block falls back to positional labels — the block
    split, which is all the pooling needs, is ``k_char`` either way.
    """
    named = ["market"] + [f"sector_{s}" for s in SECTOR_COLUMNS] + list(ALL_STYLES)
    if len(named) != k_char:
        named = [f"named_{i + 1}" for i in range(k_char)]
    return named + [f"ResidPC{i + 1}" for i in range(n_factors - k_char)]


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
# Assembly
# ---------------------------------------------------------------------------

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
        rows[name] = {"Block": "named" if k < k_char else "resid",
                      "gamma": slope, "se": se, "n": n}
    table = pd.DataFrame(rows).T

    named_cols = list(panel.columns[:k_char])
    if not keep_market and "market" in named_cols:
        named_cols.remove("market")
    resid_cols = list(panel.columns[k_char:])

    pooled = {}
    for tag, cols in (("named", named_cols), ("resid", resid_cols)):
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
    parser.add_argument("--k-char", type=int, default=None,
                        help="factors in the named block (default: 1 + sectors + styles)")
    parser.add_argument("--keep-market", action="store_true",
                        help="leave the market column in the pooled named estimate")
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    risk_path = Path(args.run_dir) / "backtest" / "risk_diagnostics.parquet"
    if not risk_path.exists():
        print(f"No risk diagnostics at {risk_path}")
        return 1
    risk_diag = pd.read_parquet(risk_path)

    n_factors = sum(c.startswith("pred_var_factor_") for c in risk_diag.columns)
    k_char = args.k_char if args.k_char is not None \
        else 1 + len(SECTOR_COLUMNS) + len(ALL_STYLES)
    names = factor_names(n_factors, k_char)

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
              for block in ("named", "resid")}
        | {f"se_{block}": round(pools[tag][block]["se"], 3)
           for block in ("named", "resid")}
        | {f"K_{block}": pools[tag][block]["K"] for block in ("named", "resid")}
        | {"T": pools[tag]["named"]["T"]}
        for tag in halves
    })
    print(pooled_table.to_string())

    print(f"\nFIRST-HALF ESTIMATES:  gamma_named_hat = "
          f"{pools['H1']['named']['gamma']:.3f}  "
          f"(rounded {round(pools['H1']['named']['gamma'], 2)}),  "
          f"gamma_resid_hat = {pools['H1']['resid']['gamma']:.3f}  "
          f"(rounded {round(pools['H1']['resid']['gamma'], 2)})")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.save)
        print(f"Saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
