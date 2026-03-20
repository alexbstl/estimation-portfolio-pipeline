"""
Long-only minimum variance v4 — macro-conditioned factor variance time-varying covariance.

Changes from v2:
  - macro_factor_var enabled: F_t varies with macro state (VIX, rates, oil, etc.)
  - Only first 3 PCs get time-varying variance (trailing PCs stay static)
  - Ridge regularization (alpha=1.0) to prevent overfitting macro regression
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    PipelineConfig, DataConfig, FactorConfig, FilterConfig,
    GarchConfig, ExposureConfig, PortfolioConfig, ConstraintsConfig,
    ShrinkageConfig, BacktestConfig, MacroFactorVarConfig,
    run_pipeline,
)

config = PipelineConfig(
    data=DataConfig(
        start_date="2010-01-01",
        min_weeks=156,
        max_missing=0.20,
    ),
    factors=FactorConfig(
        n_factors=10,
        var_threshold=0.80,
        selection="fixed",
    ),
    shrinkage=ShrinkageConfig(
        jse_pc1=True,
        shrink_all_pcs=False,
        ledoit_wolf=False,
    ),
    filtering=FilterConfig(
        garch=GarchConfig(p=1, q=1, n_jobs=-1),
        exposure=ExposureConfig(q_scale=1e-4, a_diag=1.0, burn_in=104),
        macro_factor_var=MacroFactorVarConfig(
            enabled=True,
            n_factors=3,             # only leading 3 PCs get macro-adjusted variance
            ridge_alpha=1.0,         # regularize to prevent overfitting
        ),
    ),
    portfolio=PortfolioConfig(
        tau=0.05,
        lambda_ra=3.0,
        q_track=5.0,
        r_trade=3.0,
        strategies=["minvar"],
        constraints=ConstraintsConfig(
            long_only=True,
            dollar_neutral=False,
            max_position=0.05,
            factor_exp_limit=0.20,
            turnover_limit=0.30,
        ),
    ),
    backtest=BacktestConfig(
        strategy="meanvar",
        window_type="rolling",
        window_weeks=260,
        rebalance_freq=1,
        garch_refit_freq=13,
    ),
    save_plots=True,
    verbose=True,
)

result = run_pipeline(
    config,
    output_dir="./output",
    skip_data_collection=True,
)

if "portfolio" in result:
    print("\n── In-Sample Metrics ──")
    print(result["portfolio"]["metrics"].T.to_string())

if "backtest" in result:
    print("\n── Out-of-Sample Metrics ──")
    print(result["backtest"]["metrics"].T.to_string())