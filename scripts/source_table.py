#!/usr/bin/env python
"""The source-level table a pre-registered bar reads: IC by horizon, by window half.

    python scripts/source_table.py output/backtest_compare/alpha_stageD
    python scripts/source_table.py output/backtest_compare/alpha_stageD --read-holdout

For every strategy that wrote a ``mu.parquet`` and every horizon ``h`` in
``--horizons`` (default 1, 2, 4, 8 weeks): the asset-level IC and its
Newey-West t on the **selection** window and on each of its two **halves**,
both purged at ``h`` exactly as ``alpha_diagnostics.window_masks`` /
``window_halves`` cut them, plus the mean transfer coefficient on the selection
window. ``scripts/alpha_signal.py`` reports the halves at the holding horizon
only; a bar set at another horizon (Stage D's h = 4) needs this.

The **holdout** columns are computed only with ``--read-holdout``, so that the
selection verdict can be written down before the holdout is looked at — the
order every pre-registration in this project fixes. The table is printed and
written to ``<experiment>/source_table.csv`` (``source_table_holdout.csv`` for
the holdout read). A pure reader: nothing is re-run.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import alpha_diagnostics as ad   # noqa: E402
from scripts.alpha_signal import (holdout_from_spec, label_for,  # noqa: E402
                                  raw_spec_for, strategy_dirs)


def ic_on(ic: pd.Series, mask: pd.Series) -> pd.Series:
    """``ic_summary`` of the IC series restricted to the dates in ``mask``."""
    dates = mask.index[mask.to_numpy(dtype=bool)]
    return ad.ic_summary(ic.reindex(ic.index.intersection(dates)).dropna())


def source_rows(bt_dir: Path, weekly_returns, holdout_start, horizons,
                read_holdout: bool) -> list:
    """One row per horizon for one strategy."""
    signals = ad.load_signals(bt_dir)
    mu = signals["mu"]
    tc = ad.tc_series(mu, signals["sigma"], signals["weights"])
    rows = []
    for h in horizons:
        ic = ad.ic_series(mu, ad.forward_returns(weekly_returns, mu.index, h))
        windows = ad.window_masks(mu.index, holdout_start, h)
        halves = ad.window_halves(mu.index, holdout_start, h)
        selection = ic_on(ic, windows["selection"])
        first, second = (ic_on(ic, halves[k]) for k in ("selection H1", "selection H2"))
        tc_sel = tc.reindex(tc.index.intersection(
            windows["selection"].index[windows["selection"].to_numpy()])).mean()
        row = {"h": h, "IC": selection["IC"], "t": selection["t-stat"],
               "n": int(selection["n"]),
               "IC H1": first["IC"], "t H1": first["t-stat"],
               "IC H2": second["IC"], "t H2": second["t-stat"], "TC": tc_sel}
        if read_holdout:
            holdout = ic_on(ic, windows["holdout"])
            row.update({"IC holdout": holdout["IC"], "t holdout": holdout["t-stat"],
                        "n holdout": int(holdout["n"])})
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("output/data"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--read-holdout", action="store_true",
                        help="Also score the holdout window. Read it once, "
                             "after the selection verdict.")
    args = parser.parse_args()

    holdout_start = holdout_from_spec(raw_spec_for(args.experiment_dir))
    if not holdout_start:
        parser.error("the spec has no evaluation.holdout_start to cut on")
    weekly_returns = pd.read_parquet(args.data_dir / "returns_weekly.parquet")
    metrics = args.experiment_dir / "metrics.parquet"
    labels = pd.read_parquet(metrics).index if metrics.exists() else pd.Index([])

    rows = []
    for dirname, bt_dir in strategy_dirs(args.experiment_dir).items():
        if not pd.read_parquet(bt_dir / "mu.parquet").abs().sum().sum():
            continue                       # risk_only: no ranking to score
        for row in source_rows(bt_dir, weekly_returns, holdout_start,
                               args.horizons, args.read_holdout):
            rows.append({"strategy": label_for(dirname, labels), **row})
    table = pd.DataFrame(rows).set_index(["strategy", "h"])
    name = "source_table_holdout.csv" if args.read_holdout else "source_table.csv"
    table.to_csv(args.experiment_dir / name)
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string())
    print(f"\nholdout_start {holdout_start}; written to {args.experiment_dir / name}")


if __name__ == "__main__":
    main()
