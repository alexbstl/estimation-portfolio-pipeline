#!/usr/bin/env python
"""Estimate ``factor_cov.corr_shrink`` — how much too strong F's correlations are.

``factor_cov.corr_shrink: delta`` pulls each full block's correlation matrix a
constant fraction of the way toward the identity, leaving every variance alone:

    R -> (1 - delta) R + delta I

The model that setting asserts is that the window-sample correlations F carries
are the realized ones *inflated by a constant factor*, and that the factor is
the same in every regime. This script asks the data for the factor.

**The measurement.** At each rebalance date the named block of F is estimated
from the window's weekly factor returns, giving a predicted correlation matrix
``R_t``. The week that follows delivers one draw of the factor returns, which
the model's own predicted standard deviations turn into a standardized vector

    z_t = f_t / sqrt(diag F_t)

A single week is not a correlation, so the realized correlations are *pooled*
over a set of dates:

    Rhat_ij = mean_t(z_ti z_tj) / sqrt(mean_t(z_ti^2) mean_t(z_tj^2))

The normalisation matters. ``mean(z_i z_j)`` alone is a cross-moment that
carries the *variance* calibration as well as the correlation one — if F is
uniformly 30% too large, every entry shrinks by 30% and a correlation question
gets a variance answer. Dividing by the realized standard deviations of the same
``z`` removes exactly that, which is what makes this a statement about
correlations and the calm-side exponent (``gamma_calm``) a separate statement
about variances. The un-normalised version is reported alongside.

**The estimate.** Off-diagonal by off-diagonal, regress realized on predicted
through the origin, weighting each pair by ``|predicted|``:

    slope = sum_ij w_ij Rhat_ij Rbar_ij / sum_ij w_ij Rbar_ij^2,   w_ij = |Rbar_ij|
    delta_hat = 1 - slope

Through the origin because that is the family being fitted: ``corr_shrink``
multiplies every off-diagonal by ``1 - delta`` and can put nothing anywhere an
entry was zero, so a free intercept would describe a correction the estimator
cannot make. Weighted by ``|Rbar|`` because the pairs that matter to a portfolio
are the strongly correlated ones — a hedge is built out of them — and because a
pair whose predicted correlation is near zero contributes almost no information
about a multiplicative factor while contributing full noise. The version with a
free intercept, and the unweighted one, are printed as robustness.

Reported pooled, by calendar half and by VIX-ratio bucket. A delta that is the
same in every bucket is the evidence that a *constant* shrinkage is the right
shape; one that grows with the VIX ratio would argue for a regime-dependent
one instead.

Usage:
    .venv/bin/python scripts/corr_shrink_fit.py
    .venv/bin/python scripts/corr_shrink_fit.py --spec specs/archive/eig_shrink_compare.yaml \
        --strategy "LO minvar tradable"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pipeline.backtest import select_window                      # noqa: E402
from pipeline.run_manifest import fit_cache                      # noqa: E402
from pipeline.data import load_data                              # noqa: E402
from pipeline.estimation import build_covariance_estimator       # noqa: E402
from pipeline.specs import load_spec, resolve_strategy           # noqa: E402
from run_experiment import CACHE_SUBDIR, OUTPUT_DIR, _data_config  # noqa: E402
from vix_gamma_fit import vix_ratios                             # noqa: E402

SPLIT = pd.Timestamp("2020-01-01")


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def collect(spec_path: Path, strategy: str, log=print) -> dict:
    """Per-rebalance predicted correlations and the next week's factor returns.

    Walks the spec's own calendar, fits the covariance estimator on each window
    exactly as the backtest does, and keeps the named block's correlation matrix
    and predicted standard deviations alongside the factor returns the model
    itself assigns to the following week (``realize_factor_returns``).
    """
    spec = load_spec(spec_path)
    cov_spec, _, bt = resolve_strategy(spec, strategy)
    data = load_data(OUTPUT_DIR, _data_config(spec.data))
    universe = data["universe"]
    clip = spec.data.max_weekly_return
    weekly_raw = data["weekly_ret"][universe]
    weekly = weekly_raw.fillna(0).clip(-clip, clip)
    daily = data["daily_ret"][universe].fillna(0).clip(-clip, clip)
    data = {**data, "max_weekly_return": clip}

    estimator = build_covariance_estimator(cov_spec)
    estimator.prepare_walk_forward(data, cache=fit_cache(OUTPUT_DIR / CACHE_SUBDIR))

    dates = weekly.index
    rebalances = dates[bt.window_weeks + bt.warmup_weeks::bt.rebalance_freq]
    start = time.perf_counter()
    out = {"dates": [], "names": None, "R_pred": [], "z": []}

    for step, date in enumerate(rebalances):
        window = select_window(date, bt, universe, weekly_raw, weekly, daily,
                               data.get("hist_constituents"),
                               daily_raw=data["daily_ret"], prices=data["prices"])
        est = estimator.fit_window(window.train_weekly, window.train_daily, date, step)
        location = dates.get_loc(date)
        if location + 1 >= len(dates):
            continue
        fit = estimator.factor_model.fit(window.train_weekly)
        named = {label: sl for sl, _d, label in fit.labeled_blocks}["named"]

        r_next = weekly.iloc[location + 1].reindex(window.active_tickers).fillna(0.0)
        f = np.asarray(est.realize_factor_returns(
            pd.Series(r_next.to_numpy(dtype=float), index=est.universe)), dtype=float)

        Fn = np.asarray(est.F, dtype=float)[named, named]
        sd = np.sqrt(np.maximum(np.diag(Fn), 1e-20))
        R = Fn / np.outer(sd, sd)
        np.fill_diagonal(R, 1.0)

        out["dates"].append(date)
        out["names"] = list(np.asarray(fit.names)[named])
        out["R_pred"].append(R)
        out["z"].append(f[named] / sd)

    log(f"  collected {len(out['dates'])} windows in {time.perf_counter() - start:.0f}s")
    return {"dates": pd.DatetimeIndex(out["dates"]), "names": out["names"],
            "R_pred": np.array(out["R_pred"]), "z": np.array(out["z"])}


# ---------------------------------------------------------------------------
# The estimate
# ---------------------------------------------------------------------------

def realized_correlation(z: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Pooled realized correlation of the standardized factor returns.

    ``mean_t(z_i z_j)``, divided by ``sqrt(mean z_i^2 mean z_j^2)`` unless
    ``normalize`` is off — see the module docstring for why that division is
    what separates a correlation error from a variance one.
    """
    C = z.T @ z / len(z)
    if not normalize:
        return C
    sd = np.sqrt(np.maximum(np.diag(C), 1e-20))
    R = C / np.outer(sd, sd)
    np.fill_diagonal(R, 1.0)
    return R


def fit_delta(pred: np.ndarray, real: np.ndarray, weighted: bool = True,
              intercept: bool = False) -> dict:
    """``delta_hat = 1 - slope`` of realized on predicted off-diagonal correlations."""
    iu = np.triu_indices_from(pred, k=1)
    x, y = pred[iu], real[iu]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    w = np.abs(x) if weighted else np.ones_like(x)
    if intercept:
        X = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        slope, const = float(beta[1]), float(beta[0])
    else:
        slope = float((w * x * y).sum() / (w * x * x).sum())
        const = 0.0
    return {"slope": slope, "delta_hat": 1.0 - slope, "intercept": const,
            "n_pairs": int(len(x)), "mean |pred|": float(np.abs(x).mean()),
            "mean |real|": float(np.abs(y).mean())}


def buckets(dates: pd.DatetimeIndex, window_weeks: int) -> dict:
    """VIX-ratio quintiles plus the top decile, the same cuts every report uses."""
    macro = pd.read_parquet(OUTPUT_DIR / "data" / "macro.parquet")
    vix = pd.to_numeric(macro["vix"], errors="coerce").dropna()
    vix = vix[vix > 0]
    weekly_index = pd.read_parquet(OUTPUT_DIR / "data" / "returns_weekly.parquet").index
    r = vix_ratios(dates, weekly_index, vix, window_weeks).dropna()
    edges = np.quantile(r.values, [0, .2, .4, .6, .8, 1.0])
    edges[0] -= 1e-9
    labels = pd.cut(r, bins=edges, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    out = {f"{k}{s}": labels[labels == k].index for k, s in
           zip(["Q1", "Q2", "Q3", "Q4", "Q5"], [" (calm)", "", "", "", " (stress)"])}
    out["Top decile"] = r[r >= float(np.quantile(r.values, 0.9))].index
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path,
                        default=REPO_ROOT / "specs" / "eig_shrink_compare.yaml")
    parser.add_argument("--strategy", default="LO minvar tradable")
    parser.add_argument("--window-weeks", type=int, default=104)
    args = parser.parse_args()

    print(f"Spec:     {args.spec}")
    print(f"Strategy: {args.strategy}")
    data = collect(args.spec, args.strategy)
    dates, R_pred, z = data["dates"], data["R_pred"], data["z"]
    pd.set_option("display.width", 200, "display.max_columns", 40)

    print(f"\n{len(dates)} rebalances, {dates[0].date()} -> {dates[-1].date()}; "
          f"named block {R_pred.shape[1]} factors, "
          f"{R_pred.shape[1] * (R_pred.shape[1] - 1) // 2} off-diagonal pairs.")

    groups = {"All": dates,
              "pre-2020": dates[dates < SPLIT], "2020+": dates[dates >= SPLIT]}
    groups.update(buckets(dates, args.window_weeks))

    rows = {}
    for name, idx in groups.items():
        pos = dates.get_indexer(pd.DatetimeIndex(idx).intersection(dates))
        if len(pos) < 20:
            continue
        pred = R_pred[pos].mean(axis=0)
        real = realized_correlation(z[pos])
        entry = fit_delta(pred, real)
        entry["n_weeks"] = len(pos)
        entry["delta (unweighted)"] = fit_delta(pred, real, weighted=False)["delta_hat"]
        with_const = fit_delta(pred, real, intercept=True)
        entry["delta (free intercept)"] = with_const["delta_hat"]
        entry["intercept"] = with_const["intercept"]
        entry["delta (raw cross-moment)"] = fit_delta(
            pred, realized_correlation(z[pos], normalize=False))["delta_hat"]
        rows[name] = pd.Series(entry)

    table = pd.DataFrame(rows).T[
        ["n_weeks", "n_pairs", "mean |pred|", "mean |real|", "slope", "delta_hat",
         "delta (unweighted)", "delta (free intercept)", "intercept",
         "delta (raw cross-moment)"]]
    print("\n=== delta_hat = 1 - slope of realized on predicted off-diagonal "
          "correlation ===\n")
    print(table.to_string(float_format=lambda v: f"{v:0.3f}"))

    print("\nThe column to read is `delta_hat` (through the origin, weighted by "
          "|predicted|).\n`delta (raw cross-moment)` leaves the variance "
          "calibration in and is therefore\nan upper bound rather than a "
          "correlation statement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
