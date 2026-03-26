"""
Analyze portfolio weight evolution over time.

Usage:
    python scripts/analyze_weights.py output/backtest_compare/l1_adaptive_macro/plain_lasso_0.01/backtest/oos_weights.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def analyze_weights(weights_path: Path, output_dir: Path = None):
    w = pd.read_parquet(weights_path)
    if output_dir is None:
        output_dir = weights_path.parent / "weight_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    T, N = w.shape
    dates = w.index

    # --- Per-step statistics ---
    stats = pd.DataFrame(index=dates)
    nz = (w.abs() > 1e-8)
    stats["n_positions"] = nz.sum(axis=1)
    stats["max_weight"] = w.max(axis=1)
    stats["min_nonzero_weight"] = w.where(nz).min(axis=1)
    stats["weight_std"] = w.where(nz).std(axis=1)
    stats["hhi"] = (w ** 2).sum(axis=1)  # Herfindahl index
    stats["eff_n"] = 1.0 / stats["hhi"]  # effective number of stocks
    stats["top10_share"] = w.apply(lambda r: r.nlargest(10).sum(), axis=1)
    stats["top20_share"] = w.apply(lambda r: r.nlargest(20).sum(), axis=1)

    # Turnover
    stats["turnover"] = w.diff().abs().sum(axis=1)
    stats["turnover"].iloc[0] = 0

    # Weight dispersion: std of nonzero weights (low = equal weight)
    stats["gini"] = w.apply(_gini, axis=1)

    # At-cap fraction: what % of portfolio weight is at the max_position bound
    max_w = w.max(axis=1)
    at_cap = w.apply(lambda r: r[r >= r.max() - 1e-6].sum(), axis=1)
    stats["at_cap_share"] = at_cap

    stats.to_parquet(output_dir / "weight_stats.parquet")

    # --- Print summary ---
    print(f"Weight analysis: {weights_path}")
    print(f"  Period: {dates[0].date()} -> {dates[-1].date()} ({T} steps)")
    print(f"  Assets: {N}")
    print()
    print(stats.describe().round(4).to_string())
    print()

    # --- Print snapshots ---
    print("\nSnapshots:")
    print(f"{'Step':>5s} {'Date':>12s} {'N_pos':>6s} {'Max_w':>7s} {'Eff_N':>7s} "
          f"{'Gini':>6s} {'Top10':>7s} {'Turnover':>9s}")
    print("-" * 70)
    for i in np.linspace(0, T-1, min(20, T)).astype(int):
        s = stats.iloc[i]
        print(f"{i:>5d} {dates[i].date()!s:>12s} {s.n_positions:>6.0f} {s.max_weight:>7.4f} "
              f"{s.eff_n:>7.1f} {s.gini:>6.3f} {s.top10_share:>7.3f} {s.turnover:>9.3f}")

    # --- Plots ---
    fig, axes = plt.subplots(4, 2, figsize=(14, 16), sharex=True)
    fig.suptitle("Portfolio Weight Evolution", fontsize=14)

    axes[0, 0].plot(dates, stats["n_positions"])
    axes[0, 0].set_ylabel("# Positions")
    axes[0, 0].set_title("Number of Positions")

    axes[0, 1].plot(dates, stats["eff_n"])
    axes[0, 1].set_ylabel("Effective N")
    axes[0, 1].set_title("Effective N (1/HHI)")

    axes[1, 0].plot(dates, stats["max_weight"])
    axes[1, 0].set_ylabel("Max Weight")
    axes[1, 0].set_title("Maximum Position Weight")

    axes[1, 1].plot(dates, stats["weight_std"])
    axes[1, 1].set_ylabel("Std of Weights")
    axes[1, 1].set_title("Weight Dispersion (Std of Nonzero)")

    axes[2, 0].plot(dates, stats["gini"])
    axes[2, 0].set_ylabel("Gini")
    axes[2, 0].set_title("Gini Coefficient (0=equal, 1=concentrated)")

    axes[2, 1].plot(dates, stats["top10_share"], label="Top 10")
    axes[2, 1].plot(dates, stats["top20_share"], label="Top 20")
    axes[2, 1].set_ylabel("Share")
    axes[2, 1].set_title("Top N Share of Portfolio")
    axes[2, 1].legend()

    axes[3, 0].plot(dates, stats["turnover"])
    axes[3, 0].set_ylabel("Turnover")
    axes[3, 0].set_title("Per-Step Turnover (L1 norm of weight change)")

    axes[3, 1].plot(dates, stats["at_cap_share"])
    axes[3, 1].set_ylabel("At-Cap Share")
    axes[3, 1].set_title("Portfolio Weight at Max Position Cap")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "weight_evolution.png", dpi=150, bbox_inches="tight")
    print(f"\nPlots saved to {output_dir / 'weight_evolution.png'}")

    # --- Top holdings over time ---
    # Sample 10 evenly-spaced dates
    sample_idx = np.linspace(0, T-1, 10).astype(int)
    print("\n\nTop 10 holdings at sampled dates:")
    for i in sample_idx:
        row = w.iloc[i]
        top = row.nlargest(10)
        names = ", ".join(f"{t}:{v:.3f}" for t, v in top.items())
        print(f"  {dates[i].date()}: {names}")

    # --- Holding persistence ---
    # How many steps does each stock stay in the portfolio?
    in_portfolio = (w.abs() > 1e-8).astype(int)
    holding_lengths = []
    for col in w.columns:
        series = in_portfolio[col]
        # Count consecutive runs of 1s
        changes = series.diff().fillna(series)
        starts = series.index[changes == 1]
        ends = series.index[changes == -1]
        # If still held at end, add final
        if series.iloc[-1] == 1:
            ends = ends.append(pd.Index([series.index[-1]]))
        for s, e in zip(starts, min(len(starts), len(ends)) * [None]):
            if e is not None:
                holding_lengths.append((col, s, e))

    avg_holding = in_portfolio.sum(axis=0)
    avg_holding = avg_holding[avg_holding > 0]
    print(f"\n\nHolding persistence (steps held):")
    print(f"  Mean: {avg_holding.mean():.1f}")
    print(f"  Median: {avg_holding.median():.1f}")
    print(f"  Max: {avg_holding.max()}")
    print(f"  Stocks ever held: {len(avg_holding)}")
    print(f"  Stocks held >50% of time: {(avg_holding > T/2).sum()}")
    print(f"  Stocks held >90% of time: {(avg_holding > T*0.9).sum()}")


def _gini(weights):
    """Gini coefficient of a weight vector."""
    w = np.sort(weights.values[weights.values > 1e-8])
    n = len(w)
    if n == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * w) / (n * np.sum(w))) - (n + 1) / n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze portfolio weights")
    parser.add_argument("weights", type=Path, help="Path to oos_weights.parquet")
    parser.add_argument("--output", type=Path, default=None, help="Output directory")
    args = parser.parse_args()
    analyze_weights(args.weights, args.output)
