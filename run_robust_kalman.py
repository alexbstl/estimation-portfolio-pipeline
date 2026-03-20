"""
Robust Student-t Kalman filter for expected factor returns.

Same factor-space state-space model as factor_kalman, but the Kalman gain is
scaled down for outlier observations using the Student-t score function:

    ν_t = (df + K) / (df + z_t²)    z_t² = yᵀ S⁻¹ y  (Mahalanobis²)

When the innovation is large relative to the predicted covariance (outlier),
ν_t shrinks toward 0 and the gain shrinks with it — the state estimate moves
less in response to observations that look like outliers under the model.

This is a single-step VB approximation to the optimal filter under Student-t
measurement noise. See Roth, Özkan & Gustafsson (ICASSP 2013) for derivation.
df=3 gives the heaviest-tailed distribution with finite variance; increase df
to approach Gaussian (df→∞ recovers standard factor_kalman exactly).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    PipelineConfig, DataConfig, FactorConfig, FilterConfig,
    GarchConfig, ExposureConfig, PortfolioConfig, ConstraintsConfig,
    ShrinkageConfig, BacktestConfig, MacroFactorVarConfig,
    RobustKalmanConfig,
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
        macro_factor_var=MacroFactorVarConfig(enabled=False),
    ),
    portfolio=PortfolioConfig(
        mu_source="robust_kalman",
        robust_kalman=RobustKalmanConfig(
            q_scale=1e-6,   # process noise — same as factor_kalman default
            a_diag=0.99,    # slight mean reversion
            burn_in=52,
            df=3,           # t₃: finite variance, very heavy tails
        ),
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
    output_dir="./output",
    skip_data_collection=True,
)

if "portfolio" in result:
    print("\n── In-Sample Metrics (mu_source=robust_kalman, df=3) ──")
    print(result["portfolio"]["metrics"].T.to_string())

if "backtest" in result:
    print("\n── Out-of-Sample Metrics (mu_source=robust_kalman, df=3) ──")
    print(result["backtest"]["metrics"].T.to_string())
