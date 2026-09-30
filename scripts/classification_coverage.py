#!/usr/bin/env python
"""How many of each year's active names have no classification in today's GICS table.

The risk model's sector and sub-industry dummies come from ``constituents``,
which is *today's* index and *today's* classification. A name that has left the
index has no row there and is filed under ``Unknown`` for its whole history
(``characteristics.has_classification``); a name that was reclassified carries
its current label backwards. Historical GICS needs purchased data, so this
script does not fix the limitation — it measures it, year by year, on the
names the backtest could actually hold.

For the first rebalance-grid week of each year it reports: index members
(point-in-time), the active names (``backtest.select_window`` under the
default ``BacktestSpec`` with the champions' 104-week window: members,
eligible on the data up to that date, enough window coverage, a current
price), and how many of the active names are unclassified.

    python scripts/classification_coverage.py [--window-weeks 104] [--out file.parquet]

The sensitivity run that removes the unclassified names from the investable
set is ``specs/champions_sensitivity.yaml`` (``exclude_unclassified``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.backtest import select_window                       # noqa: E402
from pipeline.data import DataConfig, get_constituent_mask, load_data  # noqa: E402
from pipeline.estimation.characteristics import has_classification  # noqa: E402
from pipeline.specs.schema import BacktestSpec                     # noqa: E402


def coverage_table(data: dict, bt: BacktestSpec) -> pd.DataFrame:
    """One row per year: members, active names, unclassified active names."""
    universe = data["universe"]
    weekly_raw = data["weekly_ret"][universe]
    weekly, daily_raw = weekly_raw.fillna(0.0), data["daily_ret"][universe]
    classified = pd.Series(has_classification(data["constituents"], universe),
                           index=universe)
    first_date = weekly.index[bt.window_weeks + bt.warmup_weeks]
    grid = weekly.index[weekly.index >= first_date]
    rows = []
    for year in sorted(set(grid.year)):
        date = grid[grid.year == year][0]
        members = get_constituent_mask(date, universe, data.get("hist_constituents"))
        window = select_window(date, bt, universe, weekly_raw, weekly, daily_raw.fillna(0.0),
                               data.get("hist_constituents"), daily_raw=daily_raw,
                               prices=data["prices"])
        active = window.active_tickers
        unclassified = int((~classified.loc[active]).sum())
        rows.append({"date": date.date(), "members": int(members.sum()),
                     "active": len(active), "unclassified": unclassified,
                     "unclassified %": round(100.0 * unclassified / max(len(active), 1), 1)})
    return pd.DataFrame(rows).set_index("date")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output")
    parser.add_argument("--window-weeks", type=int, default=104)
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the table to this parquet file")
    args = parser.parse_args()

    data = load_data(args.output_dir, DataConfig(use_historical_constituents=True))
    table = coverage_table(data, BacktestSpec(window_weeks=args.window_weeks))
    print("Active names with no sector in today's GICS table (filed under Unknown), "
          "first week of each year")
    print(table.to_string())
    print(f"\nMean share unclassified: {table['unclassified %'].mean():.1f}% "
          f"(weighted by active names: "
          f"{100 * table['unclassified'].sum() / table['active'].sum():.1f}%)")
    if args.out:
        table.to_parquet(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
