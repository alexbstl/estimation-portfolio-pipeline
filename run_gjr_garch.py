"""
GJR-GARCH(1,1,1) + Black-Litterman mean-variance backtest.

GJR-GARCH adds a leverage term γ·ε²_{t-1}·𝟙[ε<0] to GARCH(1,1):
  σ²_t = ω + α·ε²_{t-1} + γ·ε²_{t-1}·𝟙[ε_{t-1}<0] + β·σ²_{t-1}

Negative shocks increase variance more than positive shocks of equal size,
capturing the asymmetric volatility response observed in equity markets.

Set GarchConfig(o=1) to activate GJR-GARCH; o=0 is standard GARCH.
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
        garch=GarchConfig(p=1, o=1, q=1, n_jobs=-1),   # o=1 → GJR-GARCH(1,1,1)
        exposure=ExposureConfig(q_scale=1e-4, a_diag=1.0, burn_in=104),
        macro_factor_var=MacroFactorVarConfig(enabled=False),
    ),
    portfolio=PortfolioConfig(
        mu_source="bl",
        tau=0.05,
        lambda_ra=3.0,
        strategies=["meanvar"],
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
    output_dir="./output_gjr",
    skip_data_collection=True,
)

if "portfolio" in result:
    print("\n── In-Sample Metrics (GJR-GARCH, mu_source=bl) ──")
    print(result["portfolio"]["metrics"].T.to_string())

if "backtest" in result:
    print("\n── Out-of-Sample Metrics (GJR-GARCH, mu_source=bl) ──")
    print(result["backtest"]["metrics"].T.to_string())
