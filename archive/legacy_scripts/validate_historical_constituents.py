"""
Data validation: download historical S&P 500 constituents and check data quality.

This is NOT part of the main pipeline — it's a standalone diagnostic that:
1. Downloads iShares monthly snapshots from riazarbi/sp500-scraper
2. Reports coverage, NaN rates, and ticker mismatches
3. Compares the superset universe against our current pipeline universe
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.data import (
    get_sp500_tickers, download_historical_constituents,
    get_clean_universe, get_constituent_mask, _normalize_ticker,
)

OUTPUT_DIR = Path("output")
DATA_DIR = OUTPUT_DIR / "data"


def main():
    # 1. Download / load historical constituents
    print("=" * 70)
    print("HISTORICAL S&P 500 CONSTITUENT DATA VALIDATION")
    print("=" * 70)

    hist = download_historical_constituents(DATA_DIR, verbose=True)
    if hist is None:
        print("\nFailed to download historical constituents. Exiting.")
        return

    snap_dates = sorted(hist["date"].unique())
    print(f"\nSnapshot range: {snap_dates[0].date()} → {snap_dates[-1].date()}")
    print(f"Number of snapshots: {len(snap_dates)}")

    # 2. Constituent counts per snapshot
    counts = hist.groupby("date")["ticker"].nunique()
    print(f"\nConstituents per snapshot:")
    print(f"  Min:    {counts.min()}")
    print(f"  Max:    {counts.max()}")
    print(f"  Mean:   {counts.mean():.0f}")
    print(f"  Median: {counts.median():.0f}")

    # 3. All-time ticker universe
    all_hist_tickers = set(hist["ticker"].unique())
    print(f"\nUnique tickers across all snapshots: {len(all_hist_tickers)}")

    # 4. Compare with current Wikipedia list
    print("\n" + "-" * 70)
    print("COMPARISON WITH CURRENT WIKIPEDIA CONSTITUENTS")
    print("-" * 70)
    current = get_sp500_tickers()
    current_tickers = set(current["ticker"].tolist())

    only_current = current_tickers - all_hist_tickers
    only_historical = all_hist_tickers - current_tickers
    overlap = current_tickers & all_hist_tickers

    print(f"  Current (Wikipedia):     {len(current_tickers)}")
    print(f"  Historical (iShares):    {len(all_hist_tickers)}")
    print(f"  Overlap:                 {len(overlap)}")
    print(f"  In current only:         {len(only_current)}")
    print(f"  In historical only:      {len(only_historical)}")

    superset = sorted(current_tickers | all_hist_tickers)
    print(f"  Superset (union):        {len(superset)}")

    if only_current:
        print(f"\n  Tickers in Wikipedia but NOT in iShares history (recently added?):")
        for t in sorted(only_current)[:20]:
            print(f"    {t}")
        if len(only_current) > 20:
            print(f"    ... and {len(only_current) - 20} more")

    # 5. Check yfinance data availability for historical-only tickers
    print("\n" + "-" * 70)
    print("YFINANCE DATA AVAILABILITY FOR HISTORICAL-ONLY TICKERS")
    print("-" * 70)

    if DATA_DIR.exists() and (DATA_DIR / "prices.parquet").exists():
        prices = pd.read_parquet(DATA_DIR / "prices.parquet")
        price_tickers = set(prices.columns)

        hist_only_in_prices = only_historical & price_tickers
        hist_only_missing = only_historical - price_tickers

        print(f"  Historical-only tickers: {len(only_historical)}")
        print(f"  Already in our price data: {len(hist_only_in_prices)}")
        print(f"  Would need new download:   {len(hist_only_missing)}")

        if hist_only_missing:
            print(f"\n  Tickers needing download (sample):")
            for t in sorted(hist_only_missing)[:30]:
                # Check when they were last in the index
                t_dates = hist[hist["ticker"] == t]["date"]
                last_seen = t_dates.max().date() if len(t_dates) > 0 else "?"
                print(f"    {t:6s}  (last in index: {last_seen})")
            if len(hist_only_missing) > 30:
                print(f"    ... and {len(hist_only_missing) - 30} more")
    else:
        print("  No cached price data found. Run a pipeline script first.")

    # 6. Check NaN rates in current price data for the current universe
    print("\n" + "-" * 70)
    print("NaN RATES IN CURRENT PRICE DATA")
    print("-" * 70)

    if DATA_DIR.exists() and (DATA_DIR / "prices.parquet").exists():
        prices = pd.read_parquet(DATA_DIR / "prices.parquet")
        weekly_ret = pd.read_parquet(DATA_DIR / "returns_weekly.parquet")

        # Overall NaN rate
        total_cells = prices.size
        nan_cells = prices.isna().sum().sum()
        print(f"  Price matrix: {prices.shape[0]} days × {prices.shape[1]} tickers")
        print(f"  Total NaN cells: {nan_cells:,} / {total_cells:,} ({nan_cells/total_cells*100:.2f}%)")

        # Per-ticker NaN rate
        nan_pct = prices.isna().mean()
        print(f"\n  Per-ticker NaN rate distribution:")
        print(f"    0%:             {(nan_pct == 0).sum()} tickers")
        print(f"    0-10%:          {((nan_pct > 0) & (nan_pct <= 0.10)).sum()} tickers")
        print(f"    10-20%:         {((nan_pct > 0.10) & (nan_pct <= 0.20)).sum()} tickers")
        print(f"    20-50%:         {((nan_pct > 0.20) & (nan_pct <= 0.50)).sum()} tickers")
        print(f"    >50%:           {(nan_pct > 0.50).sum()} tickers")
        print(f"    100% (no data): {(nan_pct == 1.0).sum()} tickers")

        # Worst offenders
        worst = nan_pct.sort_values(ascending=False).head(10)
        print(f"\n  Top 10 highest NaN rate tickers:")
        for t, pct in worst.items():
            print(f"    {t:6s}: {pct*100:.1f}% NaN")

        # Clean universe size
        universe = get_clean_universe(prices, weekly_ret, min_weeks=156, max_missing=0.20)
        print(f"\n  Clean universe (min_weeks=156, max_missing=20%): {len(universe)} tickers")
    else:
        print("  No cached price data found.")

    # 7. Constituent mask demo
    print("\n" + "-" * 70)
    print("CONSTITUENT MASK DEMO")
    print("-" * 70)

    if DATA_DIR.exists() and (DATA_DIR / "prices.parquet").exists():
        prices = pd.read_parquet(DATA_DIR / "prices.parquet")
        weekly_ret = pd.read_parquet(DATA_DIR / "returns_weekly.parquet")
        universe = get_clean_universe(prices, weekly_ret, min_weeks=156, max_missing=0.20)

        sample_dates = [
            pd.Timestamp("2012-01-06"),
            pd.Timestamp("2015-01-02"),
            pd.Timestamp("2018-01-05"),
            pd.Timestamp("2020-01-03"),
            pd.Timestamp("2023-01-06"),
        ]
        for d in sample_dates:
            mask = get_constituent_mask(d, universe, hist)
            n_in = mask.sum()
            n_out = len(mask) - n_in
            print(f"  {d.date()}: {n_in}/{len(universe)} in index, {n_out} masked out")
    else:
        print("  No cached price data found.")

    print("\n" + "=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
