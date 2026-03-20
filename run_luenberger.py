"""
Long-only minimum variance v7 — Luenberger observer returns.

Changes from v6:
  - mu_source="luenberger": deterministic Luenberger observer on per-asset
    returns via fixed-gain state-space update in factor space.
  - Intentionally "dumb" return estimator for comparison.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    PipelineConfig, DataConfig, FactorConfig, FilterConfig,
    GarchConfig, ExposureConfig, PortfolioConfig, ConstraintsConfig,
    ShrinkageConfig, BacktestConfig, MacroFactorVarConfig,
    LuenbergerConfig,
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
            n_factors=3,
            ridge_alpha=1.0,
        ),
    ),
    portfolio=PortfolioConfig(
        mu_source="luenberger",
        luenberger=LuenbergerConfig(
            observer_gain=0.3,    # L_scalar: 30% correction toward observed innovation
            a_diag=1.0,           # random walk dynamics in factor space
        ),
        tau=0.05,
        lambda_ra=3.0,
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
    print("\n── In-Sample Metrics (mu_source=luenberger) ──")
    print(result["portfolio"]["metrics"].T.to_string())

if "backtest" in result:
    print("\n── Out-of-Sample Metrics (mu_source=luenberger) ──")
    print(result["backtest"]["metrics"].T.to_string())
