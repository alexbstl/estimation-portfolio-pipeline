"""
Sector and sub-industry analysis for any portfolio weights.

Usage:
    python -m pipeline.sector_analysis --weights-dir output/backtest_compare/champions --strategy "GE 1.25 RA3"
    python -m pipeline.sector_analysis --weights-dir output/backtest_compare/champions --strategy "GE 1.25 RA3" --step -5
    python -m pipeline.sector_analysis --weights path/to/oos_weights.parquet
    python -m pipeline.sector_analysis --weights-dir ... --strategy ... --all-steps
"""
import argparse
from pathlib import Path

import pandas as pd
import numpy as np


def _load_weights_df(weights_dir, strategy=None):
    """Load full weights DataFrame (not just latest row)."""
    base_dir = Path(weights_dir)
    if strategy:
        candidates = list(base_dir.glob(f"{strategy}/backtest/oos_weights.parquet"))
        if not candidates:
            norm = strategy.replace(" ", "_")
            candidates = list(base_dir.glob(f"{norm}/backtest/oos_weights.parquet"))
        if not candidates:
            candidates = list(base_dir.glob(f"*{strategy}*/backtest/oos_weights.parquet"))
    else:
        candidates = list(base_dir.glob("*/backtest/oos_weights.parquet"))

    if not candidates:
        raise FileNotFoundError(f"No oos_weights.parquet found under {base_dir}"
                                + (f" for strategy '{strategy}'" if strategy else ""))

    latest_file = max(candidates, key=lambda p: p.stat().st_mtime)
    print(f"Loading: {latest_file}")
    return pd.read_parquet(latest_file)


def load_constituents():
    """Load constituents with sector/industry info."""
    data_dir = Path(__file__).resolve().parent.parent / "output" / "data"
    c = pd.read_parquet(data_dir / "constituents.parquet")
    return c.set_index("ticker")


def sector_exposure(weights: pd.Series, constituents: pd.DataFrame):
    """Compute sector-level exposure from a weight vector."""
    df = pd.DataFrame({"weight": weights}).join(constituents[["sector", "industry"]])
    df = df.dropna(subset=["sector"])

    sector = df.groupby("sector")["weight"].agg(
        net_weight="sum", n_long=lambda x: (x > 1e-8).sum(),
        n_short=lambda x: (x < -1e-8).sum(),
        gross=lambda x: x.abs().sum(),
    )
    sector = sector.sort_values("net_weight", ascending=False)
    return sector


def industry_exposure(weights: pd.Series, constituents: pd.DataFrame):
    """Compute sub-industry-level exposure from a weight vector."""
    df = pd.DataFrame({"weight": weights}).join(constituents[["sector", "industry"]])
    df = df.dropna(subset=["industry"])

    ind = df.groupby("industry")["weight"].agg(
        net_weight="sum", n_pos=lambda x: (x.abs() > 1e-8).sum(),
        gross=lambda x: x.abs().sum(),
    )
    ind = ind.reindex(ind["net_weight"].abs().sort_values(ascending=False).index)
    return ind


def print_sector_report(weights: pd.Series, constituents: pd.DataFrame, date=None):
    """Print full sector + industry analysis."""
    active = weights[weights.abs() > 1e-8]
    n_long = (active > 0).sum()
    n_short = (active < 0).sum()

    header = f"Portfolio: {len(active)} positions ({n_long} long, {n_short} short)"
    if date is not None:
        header = f"[{date}] {header}"
    print(f"\n{'=' * 70}")
    print(header)
    print(f"{'=' * 70}")

    # Sector
    sec = sector_exposure(active, constituents)
    print(f"\n{'Sector':<35} {'Net':>8} {'Gross':>8} {'Long':>6} {'Short':>6}")
    print("-" * 68)
    for sector, row in sec.iterrows():
        print(f"{sector:<35} {row['net_weight']:>+7.2%} {row['gross']:>7.2%} "
              f"{int(row['n_long']):>6} {int(row['n_short']):>6}")
    print("-" * 68)
    print(f"{'TOTAL':<35} {sec['net_weight'].sum():>+7.2%} "
          f"{sec['gross'].sum():>7.2%} "
          f"{int(sec['n_long'].sum()):>6} {int(sec['n_short'].sum()):>6}")

    # Industry
    ind = industry_exposure(active, constituents)
    n_show = 20
    print(f"\n{f'Sub-Industry (top {n_show} by |weight|)':<45} {'Net':>8} {'Gross':>8} {'# Pos':>6}")
    print("-" * 70)
    for industry, row in ind.head(n_show).iterrows():
        print(f"{industry:<45} {row['net_weight']:>+7.2%} "
              f"{row['gross']:>7.2%} {int(row['n_pos']):>6}")

    # Top individual positions
    top = active.abs().sort_values(ascending=False).head(10)
    names = constituents["name"].to_dict()
    sectors = constituents["sector"].to_dict()
    print(f"\n{'Top 10 positions':<8}")
    print(f"{'Ticker':<8} {'Weight':>8} {'Sector':<25} Name")
    print("-" * 70)
    for ticker in top.index:
        print(f"{ticker:<8} {active[ticker]:>+7.2%} "
              f"{sectors.get(ticker, '?'):<25} {names.get(ticker, '?')}")


def sector_timeseries(weights_df: pd.DataFrame, constituents: pd.DataFrame):
    """Print sector exposure over time."""
    print(f"\n{'=' * 90}")
    print("Sector exposure time series")
    print(f"{'=' * 90}")

    sectors = sorted(constituents["sector"].dropna().unique())
    header = f"{'Date':<12}" + "".join(f"{s[:12]:>13}" for s in sectors)
    print(header)
    print("-" * len(header))

    # Sample every ~10 steps to keep output manageable
    n = len(weights_df)
    step = max(1, n // 30)
    for i in range(0, n, step):
        row = weights_df.iloc[i]
        active = row[row.abs() > 1e-8]
        sec = sector_exposure(active, constituents)
        date = weights_df.index[i].strftime("%Y-%m-%d")
        vals = ""
        for s in sectors:
            if s in sec.index:
                vals += f"{sec.loc[s, 'net_weight']:>+12.1%} "
            else:
                vals += f"{'0.0%':>12} "
        print(f"{date:<12}{vals}")

    # Always include last row
    if (n - 1) % step != 0:
        row = weights_df.iloc[-1]
        active = row[row.abs() > 1e-8]
        sec = sector_exposure(active, constituents)
        date = weights_df.index[-1].strftime("%Y-%m-%d")
        vals = ""
        for s in sectors:
            if s in sec.index:
                vals += f"{sec.loc[s, 'net_weight']:>+12.1%} "
            else:
                vals += f"{'0.0%':>12} "
        print(f"{date:<12}{vals}")


def main():
    parser = argparse.ArgumentParser(description="Sector/industry analysis of portfolio weights")
    parser.add_argument("--weights", type=Path, default=None,
                        help="Direct path to oos_weights.parquet")
    parser.add_argument("--weights-dir", type=Path, default=None,
                        help="Base directory to search for weights")
    parser.add_argument("--strategy", type=str, default=None,
                        help="Strategy name")
    parser.add_argument("--step", type=int, default=-1,
                        help="Rebalance step index (default: -1 = latest)")
    parser.add_argument("--all-steps", action="store_true",
                        help="Show sector exposure time series")
    args = parser.parse_args()

    # Load weights
    if args.weights:
        weights_df = pd.read_parquet(args.weights)
    elif args.weights_dir:
        weights_df = _load_weights_df(args.weights_dir, strategy=args.strategy)
    else:
        parser.error("Provide --weights or --weights-dir")

    constituents = load_constituents()

    if args.all_steps:
        sector_timeseries(weights_df, constituents)
    else:
        step = args.step
        date = weights_df.index[step]
        weights = weights_df.iloc[step]
        print_sector_report(weights, constituents, date=date.date())


if __name__ == "__main__":
    main()
