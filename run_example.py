"""
Example: Run the full estimation-portfolio pipeline with custom parameters.

Execute from any subdirectory — all outputs land in ./output/ relative to cwd.

Usage:
    cd experiments/run_01
    python ../../run_example.py
"""
import sys
from pathlib import Path

# Ensure the pipeline package is importable regardless of where we run from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    PipelineConfig, DataConfig, FactorConfig, FilterConfig,
    GarchConfig, ExposureConfig, PortfolioConfig, ConstraintsConfig,
    ShrinkageConfig, BacktestConfig,
    run_pipeline,
)

# ── Configure ──────────────────────────────────────────────────────────
config = PipelineConfig(
    data=DataConfig(
        start_date="2010-01-01",
        min_weeks=156,
        max_missing=0.20,
    ),
    factors=FactorConfig(
        n_factors=10,
        var_threshold=0.80,
        selection="both",
    ),
    shrinkage=ShrinkageConfig(
        jse_pc1=True,           # JSE shrinkage on PC1 (default)
        shrink_all_pcs=False,   # optional: shrink all PCs
        ledoit_wolf=False,      # optional: Ledoit-Wolf on factor covariance
    ),
    filtering=FilterConfig(
        garch=GarchConfig(p=1, q=1, n_jobs=-1),
        exposure=ExposureConfig(q_scale=1e-4, a_diag=1.0, burn_in=104),
        macro_factor_var_window=63,
    ),
    portfolio=PortfolioConfig(
        tau=0.05,
        lambda_ra=3.0,
        q_track=1.0,
        r_trade=10.0,
        constraints=ConstraintsConfig(
            long_only=True,
            max_position=0.05,
            factor_exp_limit=0.20,
            turnover_limit=0.30,
        ),
    ),
    backtest=BacktestConfig(
        strategy="mktcap",
        window_type="rolling",
        window_weeks=260,
        rebalance_freq=1,
        garch_refit_freq=13,
    ),
    save_plots=True,
    verbose=True,
)

# ── Run ────────────────────────────────────────────────────────────────
# All outputs go to ./output/ relative to current working directory.
# Set skip_data_collection=True to reuse previously downloaded data.
result = run_pipeline(
    config,
    output_dir="./output",
    skip_data_collection=False,   # set True after first run
    # steps=["backtest"],         # uncomment to run only specific steps
)

# ── Inspect results ───────────────────────────────────────────────────
if "portfolio" in result:
    print("\n── In-sample metrics ──")
    print(result["portfolio"]["metrics"].T.to_string())

if "backtest" in result:
    print("\n── OOS metrics ──")
    print(result["backtest"]["metrics"].T.to_string())