#!/usr/bin/env python
"""Portfolio forecast bias per VIX-ratio bucket, read off a finished run.

Why it exists: the calm hinge (`factor_cov.gamma_calm_named`) is a correction
aimed at calm weeks, so a whole-run `Vol Bias` can hide what it does — it
can be right on average by being too low in calm weeks and too high in
stressed ones. This splits the scoring by where the VIX stood.

For each named strategy it reads `backtest/risk_diagnostics.parquet` (the
per-rebalance `pred_var_port` and `vix_ratio`, the ratio the VIX scaling
itself used at that date) and `backtest/oos_returns.parquet`, pairs each
prediction with the realized return of the first held week
(`risk_diagnostics.first_held_week`, the alignment the risk table uses), and
reports per bucket:

  * `n`      — rebalance dates in the bucket
  * `bias`   — sqrt(mean(r^2 / s2)), the RMS standardised return (1 is
               calibrated, above 1 under-forecast). It is the per-bucket
               convention of `scripts/vix_gamma_fit.py` and
               `scripts/quantile_regime.py`; it differs from the risk table's
               `Vol Bias` (a std about the mean) only by the mean return.
  * `qlike`  — `risk_diagnostics.qlike` on the bucket's dates.

The buckets are `alpha_diagnostics.vix_bucket_masks`: quintiles of the VIX
ratio, Q1 (calm) to Q5 (stress), plus an overlapping top decile. The edges are
cut once, on the first strategy's ratio, so every strategy is scored on the
same dates (the ratio does not depend on the factor-cov setting).

Usage:
    python scripts/bucket_bias.py output/backtest_compare/constants_refit \\
        "LO tradable cs0.15 calm2.5" "LO tradable cs0.00 calm-off"
    python scripts/bucket_bias.py <run_dir> <strategy> ... --save table.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline import alpha_diagnostics as ad  # noqa: E402
from pipeline import risk_diagnostics as rd  # noqa: E402


def load_pairs(run_dir: Path, strategy: str, rebalance_freq: int) -> pd.DataFrame:
    """Per rebalance date: realized first-held-week return, predicted variance, VIX ratio."""
    folder = run_dir / strategy.replace(" ", "_") / "backtest"
    diag = pd.read_parquet(folder / "risk_diagnostics.parquet")
    returns = pd.read_parquet(folder / "oos_returns.parquet")
    column = f"{strategy}_OOS" if f"{strategy}_OOS" in returns.columns else returns.columns[0]
    realized = rd.first_held_week(returns[column], diag, rebalance_freq)
    return pd.DataFrame({"r": realized, "s2": diag["pred_var_port"],
                         "vix_ratio": diag["vix_ratio"]}).dropna()


def bucket_table(pairs: pd.DataFrame, masks: dict) -> pd.DataFrame:
    """n / bias / qlike for each bucket mask, plus the pooled row."""
    rows = {}
    for label, mask in {"All": pd.Series(True, index=pairs.index), **masks}.items():
        sub = pairs[mask.reindex(pairs.index).fillna(False).astype(bool)]
        rows[label] = {
            "n": len(sub),
            "bias": float(np.sqrt((sub["r"] ** 2 / sub["s2"]).mean())) if len(sub) else np.nan,
            "qlike": rd.qlike(sub["r"], sub["s2"]),
        }
    return pd.DataFrame(rows).T


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("strategies", nargs="+")
    parser.add_argument("--rebalance-freq", type=int, default=2)
    parser.add_argument("--save", type=Path, default=None, help="write the table as CSV")
    args = parser.parse_args(argv)

    pairs = {s: load_pairs(args.run_dir, s, args.rebalance_freq) for s in args.strategies}
    masks = ad.vix_bucket_masks(pairs[args.strategies[0]]["vix_ratio"])
    table = pd.concat({s: bucket_table(p, masks) for s, p in pairs.items()}, axis=1)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("Per-VIX-bucket bias sqrt(mean(r^2/s2)) and QLIKE, first held week")
        print(table)
    if args.save:
        table.to_csv(args.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
