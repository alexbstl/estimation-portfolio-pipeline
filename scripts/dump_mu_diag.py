"""Dump mu diagnostic stats from backtest output."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def dump(name, path):
    try:
        df = pd.read_parquet(path)
    except FileNotFoundError:
        print(f"{name}: not found at {path}")
        return

    print(f"\n{'='*70}")
    print(f"{name} -- mu diagnostics ({len(df)} steps)")
    print(f"{'='*70}")
    print(df.describe().round(8).to_string())
    print()

    # Sample steps
    header = (f"{'step':>5} {'mu_mean':>12} {'mu_std':>12} {'mu_min':>12} "
              f"{'mu_max':>12} {'mu_abs_med':>12} {'sigma_mean':>12} {'ra_term':>12}")
    print("Samples:")
    print(header)
    print("-" * len(header))
    for i in np.linspace(0, len(df) - 1, min(15, len(df))).astype(int):
        r = df.iloc[i]
        print(f"{r.step:5.0f} {r.mu_mean:12.6f} {r.mu_std:12.6f} {r.mu_min:12.6f} "
              f"{r.mu_max:12.6f} {r.mu_abs_median:12.6f} {r.sigma_mean:12.6f} "
              f"{r.ra_term_scale:12.6f}")

    # Ratio of mu dispersion to risk penalty term
    ratio = df["mu_std"] / df["ra_term_scale"]
    print(f"\nmu_std / ra_term_scale:")
    print(f"  mean={ratio.mean():.6f}  median={ratio.median():.6f}  "
          f"min={ratio.min():.6f}  max={ratio.max():.6f}")

    # How many assets have |mu| > 1 bp?
    print(f"\nmu_nz_count (|mu| > 1e-12):  "
          f"mean={df['mu_nz_count'].mean():.0f}  "
          f"min={df['mu_nz_count'].min():.0f}  "
          f"max={df['mu_nz_count'].max():.0f}")


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/backtest_compare/macro_kalman_diag")
    for d in sorted(base.iterdir()):
        p = d / "backtest" / "mu_diagnostics.parquet"
        if p.exists():
            dump(d.name, p)
