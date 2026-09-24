#!/usr/bin/env python
"""Score a finished experiment's risk forecasts on each half of its rebalance dates.

The risk table ``run_experiment.py`` prints scores every strategy over its whole
run. That is the number a model-selection choice is usually made on, and on its
own it is in-sample with respect to that choice: the variant with the best QLIKE
over 2010-2026 may simply be the one whose decay happened to suit those sixteen
years. The cheapest honest check is to split the rebalance dates down the middle
and ask whether the variant that wins on the first half also wins on the second.

For every strategy of an experiment this reads ``backtest/risk_diagnostics.parquet``
(the per-rebalance ``pred_var_port``) and ``backtest/oos_returns.parquet``, pairs
each prediction with the realized return of the first week its weights were held
(``risk_diagnostics.first_held_week``, the same alignment the whole-run table
uses), splits those dates into a first and a second half by position, and scores
each half with ``risk_diagnostics.qlike`` and ``risk_diagnostics.mincer_zarnowitz``.

The strategies are grouped: a name is split on its last whitespace-delimited
token, so ``GE 1.5 RA2 ewma8`` is the variant ``ewma8`` of the base row
``GE 1.5 RA2``, and the variants are ranked inside each base row on each half
separately. ``--group-token`` changes how many trailing tokens the variant takes.

Usage:
    python scripts/half_sample_risk.py specs/archive/timing_compare.yaml
    python scripts/half_sample_risk.py specs/archive/timing_compare.yaml --sort qlike
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.risk_diagnostics import (  # noqa: E402
    first_held_week,
    mincer_zarnowitz,
    qlike,
)
from pipeline.specs import load_spec, resolve_strategy  # noqa: E402


def label_to_dirname(label: str) -> str:
    """The output directory ``run_experiment.py`` writes a strategy to."""
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("/", "-").replace("=", "")
                 .replace("₃", "3").replace("μ", "mu"))


def strategy_returns(frame: pd.DataFrame, name: str) -> pd.Series:
    """The strategy's own column of its ``oos_returns.parquet``.

    The frame also carries the backtest's ``EW_Bench`` / ``RP_Bench`` columns;
    the strategy's own is written as ``<name>_OOS``.
    """
    column = f"{name}_OOS"
    if column not in frame.columns:
        column = frame.columns[0]
    return frame[column]


def half_scores(risk_diag: pd.DataFrame, oos_returns: pd.Series,
                rebalance_freq: int) -> pd.Series:
    """QLIKE and the MZ slope over the whole run and over each half of its dates.

    The realized week is resolved on the *whole* series first and only then
    split, so the last rebalance of the first half keeps the realized week that
    actually followed it.
    """
    realized = first_held_week(oos_returns, risk_diag, rebalance_freq)
    pred_var = risk_diag["pred_var_port"]
    scored = pd.concat([realized.rename("r"), pred_var.rename("s2")],
                       axis=1, join="inner").replace([np.inf, -np.inf], np.nan).dropna()
    scored = scored[scored["s2"] > 0]

    cut = len(scored) // 2
    pieces = {"All": scored, "H1": scored.iloc[:cut], "H2": scored.iloc[cut:]}

    out = {}
    for tag, piece in pieces.items():
        slope, intercept = mincer_zarnowitz(piece["r"], piece["s2"])
        out[f"QLIKE {tag}"] = round(qlike(piece["r"], piece["s2"]), 4)
        out[f"MZ Slope {tag}"] = round(slope, 3) if np.isfinite(slope) else np.nan
        if tag == "All":
            out["MZ Int All"] = round(intercept, 6) if np.isfinite(intercept) else np.nan
        out[f"n {tag}"] = int(len(piece))
    if len(scored):
        out["H1 end"] = scored.index[cut - 1].date() if cut else None
        out["H2 start"] = scored.index[cut].date() if cut < len(scored) else None
    return pd.Series(out)


def collect(spec_path: Path, output_dir: Path, group_token: int) -> pd.DataFrame:
    """One row per strategy: its base row, its variant, and the half scores."""
    spec = load_spec(spec_path)
    compare_dir = Path(output_dir) / "backtest_compare"
    if spec.output_subdir:
        compare_dir = compare_dir / spec.output_subdir

    rows = {}
    for name in spec.strategies:
        backtest_dir = compare_dir / label_to_dirname(name) / "backtest"
        risk_path = backtest_dir / "risk_diagnostics.parquet"
        returns_path = backtest_dir / "oos_returns.parquet"
        if not (risk_path.exists() and returns_path.exists()):
            print(f"  (skipping {name}: no backtest output under {backtest_dir})")
            continue
        risk_diag = pd.read_parquet(risk_path)
        oos = strategy_returns(pd.read_parquet(returns_path), name)
        freq = resolve_strategy(spec, name)[2].rebalance_freq

        tokens = name.split()
        base = " ".join(tokens[:-group_token]) or name
        variant = " ".join(tokens[-group_token:])
        rows[name] = pd.concat([
            pd.Series({"Base": base, "Variant": variant}),
            half_scores(risk_diag, oos, freq),
        ])

    table = pd.DataFrame(rows).T
    table.index.name = "Strategy"
    return table


def ranked(table: pd.DataFrame, column: str, ascending: bool) -> pd.DataFrame:
    """Variants x base rows for one column, with the rank inside each base row.

    Ties take the better rank (``method="min"``) rather than the midpoint, so
    two variants that are the same estimate — which happens on purpose, e.g. a
    per-block gamma pair that reproduces a single gamma — both read as the rank
    they jointly hold instead of sharing a half-integer one.
    """
    wide = table.pivot(index="Variant", columns="Base", values=column)
    rank = wide.rank(ascending=ascending, method="min").astype("Int64")
    out = pd.concat({"value": wide, "rank": rank}, axis=1)
    return out.sort_index(axis=1, level=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path, help="the experiment spec that was run")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output")
    parser.add_argument("--group-token", type=int, default=1,
                        help="trailing name tokens that identify the variant")
    parser.add_argument("--save", type=Path, default=None,
                        help="write the per-strategy table to this parquet path")
    args = parser.parse_args()

    table = collect(args.spec, args.output_dir, args.group_token)
    if table.empty:
        print("No scored strategies found.")
        return 1

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n=== Per-strategy: whole run and the two halves ===\n")
    print(table.drop(columns=["Base", "Variant"]).to_string())

    for column, ascending in (("QLIKE H1", True), ("QLIKE H2", True),
                              ("MZ Slope H1", False), ("MZ Slope H2", False)):
        print(f"\n=== {column} (rank 1 = best) ===\n")
        print(ranked(table, column, ascending).to_string())

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(args.save)
        print(f"\nSaved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
