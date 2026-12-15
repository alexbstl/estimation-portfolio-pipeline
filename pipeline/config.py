"""
Pipeline configuration dataclasses.

All parameters for every stage are defined here.
Defaults match the original pipeline scripts.
"""
import os
from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class DataConfig:
    fred_api_key: str = field(default_factory=lambda: os.environ.get("FRED_API_KEY", ""))
    fred_series: dict = field(default_factory=lambda: {
        # Rates (daily)
        "DGS10":      "treasury_10y",
        "DGS2":       "treasury_2y",
        "DGS30":      "treasury_30y",
        "DGS3MO":     "treasury_3m",
        "DGS5":       "treasury_5y",
        "DGS1":       "treasury_1y",
        "DFII10":     "tips_10y",
        "DFII5":      "tips_5y",
        "DFF":        "fed_funds",
        "T10YIE":     "inflation_breakeven",
        "T5YIFR":     "fwd_inflation_5y5y",
        # Curve shape (daily)
        "T10Y2Y":     "term_spread_10y2y",
        "T10Y3M":     "term_spread_10y3m",
        # Credit (daily)
        "BAMLH0A0HYM2": "hy_oas",
        "BAMLC0A4CBBB":  "bbb_spread",
        "BAMLC0A0CM":    "ig_oas",
        "BAMLH0A1HYBB":  "bb_oas",
        "BAMLH0A3HYC":   "ccc_oas",
        "TEDRATE":    "ted_spread",
        # DSWP10 (10Y Swap Rate) discontinued 2016 — omitted
        # Equity vol (daily)
        "VIXCLS":     "vix",
        # Commodities (daily)
        "DCOILWTICO": "wti_oil",
        "OVXCLS":     "ovx",
        "DHHNGSP":    "natgas",
        # Gold: London fix (GOLDAMGBD228NLBM) removed from FRED; use GLD ETF instead via etf_tickers
        # FX (daily)
        "DTWEXBGS":   "usd_index",
        "DEXJPUS":    "jpyusd",
        "DEXUSEU":    "usdeur",
        # Funding / Liquidity (daily or weekly)
        "SOFR":       "sofr",
        "RRPONTSYD":  "reverse_repo",
        "WALCL":      "fed_balance_sheet",
        # Activity (weekly)
        "ICSA":       "jobless_claims",
        "CCSA":       "continued_claims",
        # Monthly (kept for reference, excluded from high-freq models by default)
        "CPIAUCSL":   "cpi",
    })
    etf_tickers: list = field(default_factory=lambda: [
        "SPY",   # S&P 500 (market)
        "XLE",   # Energy
        "XLF",   # Financials
        "XLK",   # Technology
        "XLV",   # Health Care
        "XLI",   # Industrials
        "XLC",   # Communication Services (launched 2018-06)
        "XLY",   # Consumer Discretionary
        "XLP",   # Consumer Staples
        "XLU",   # Utilities
        "XLRE",  # Real Estate (launched 2015-10)
        "XLB",   # Materials
        "GLD",   # Gold (proxy — FRED series removed)
    ])
    start_date: str = "2010-01-01"
    min_weeks: int = 156          # 3 * 52
    max_missing: float = 0.20
    min_price: float = 1.0        # exclude tickers with median price below this (penny stock filter)
    max_weekly_return: float = 1.0  # clip weekly returns to [-x, +x] (1.0 = ±100%)
    use_historical_constituents: bool = False  # point-in-time S&P 500 membership
    price_source: Literal["yfinance", "ibkr", "alpaca"] = "ibkr"  # ibkr requires Gateway; alpaca needs API keys
    ibkr_base_url: str = "https://localhost:5001/v1/api"
    alpaca_paper: bool = True  # use paper API keys by default


@dataclass
class ShrinkageConfig:
    jse_pc1: bool = False
    shrink_all_pcs: bool = False
    ledoit_wolf: bool = False
    lw_alpha: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "jse_pc1": self.jse_pc1,
            "shrink_all_pcs": self.shrink_all_pcs,
            "ledoit_wolf": self.ledoit_wolf,
            "lw_alpha": self.lw_alpha,
        }


@dataclass
class FactorConfig:
    n_factors: int = 10
    var_threshold: float = 0.80
    selection: Literal["fixed", "variance", "both"] = "both"


@dataclass
class GarchConfig:
    p: int = 1
    o: int = 0          # GJR-GARCH leverage order: 0 = standard GARCH, 1 = GJR-GARCH(1,1,1)
    q: int = 1
    n_jobs: int = -1


@dataclass
class ExposureConfig:
    """Factor exposure (B_t) estimation config.

    exposure_method controls how loadings are estimated:
      - "kalman": per-asset Kalman filter smoothing PCA loadings (default)
      - "ols": OLS regression of asset returns on factor returns
      - "pca_raw": raw PCA loadings with no additional filtering
    q_scale, a_diag, burn_in are only used when exposure_method="kalman".
    """
    exposure_method: Literal["kalman", "ols", "pca_raw"] = "kalman"
    q_scale: float = 1e-4
    a_diag: float = 1.0
    burn_in: int = 104

# Backwards compatibility alias
KalmanConfig = ExposureConfig


@dataclass
class MacroFactorVarConfig:
    enabled: bool = False          # use time-varying F_t via macro regression
    n_factors: Optional[int] = None  # how many PCs to make time-varying (None=all)
    ridge_alpha: float = 0.0      # ridge regularization (0=OLS)


@dataclass
class SectorStressConfig:
    enabled: bool = False         # apply per-sector macro stress to D_diag
    lookback: int = 52            # weeks for z-score computation
    scale: float = 1.0            # sensitivity (higher = more stress inflation)


@dataclass
class FilterConfig:
    garch: GarchConfig = field(default_factory=GarchConfig)
    exposure: ExposureConfig = field(default_factory=ExposureConfig)
    macro_factor_var_window: int = 63
    macro_factor_var: MacroFactorVarConfig = field(default_factory=MacroFactorVarConfig)
    sector_stress: SectorStressConfig = field(default_factory=SectorStressConfig)
    covariance_method: str = "pca_kalman"  # extensible: "poet", "fama_french", etc.
    # POET-specific (only used when covariance_method="poet")
    poet_C: float = 0.5              # threshold constant (higher = sparser residuals)
    poet_n_resid_factors: Optional[int] = None  # residual factors to extract (None = auto)


@dataclass
class ReturnKalmanConfig:
    q_scale: float = 1e-6         # process noise — how fast expected returns can change
    a_diag: float = 0.99          # mean reversion (1.0=random walk, <1=mean-reverting)
    burn_in: int = 52             # weeks to discard before using estimates
    mu_freq: Literal["weekly", "daily"] = "weekly"  # frequency for mu estimation


@dataclass
class RobustKalmanConfig:
    q_scale: float = 1e-6         # process noise — how fast expected returns can change
    a_diag: float = 0.99          # mean reversion (1.0=random walk, <1=mean-reverting)
    burn_in: int = 52             # weeks to discard before using estimates
    df: int = 3                   # Student-t degrees of freedom (lower = heavier tails)
    mu_freq: Literal["weekly", "daily"] = "weekly"  # frequency for mu estimation


@dataclass
class LuenbergerConfig:
    observer_gain: float = 0.3    # Luenberger gain L_scalar (0=ignore obs, 1=full correction)
    a_diag: float = 1.0           # state dynamics: 1.0=random walk, <1=mean-reverting


@dataclass
class RobustDualKalmanConfig:
    """Dual EKF with Student-t robust measurement updates.

    Same augmented state as DualKalmanConfig ([μ_t; vec(C_t)]) but the
    innovation covariance is inflated by 1/ν_t before computing the gain,
    where ν_t = (df + K) / (df + z_t²) shrinks toward zero for large
    Mahalanobis distances (outlier weeks).
    """
    a_diag: float = 0.99
    q_mu: float = 1e-6
    q_C: float = 1e-8
    r_scale: float = 1.0
    burn_in: int = 52
    df: float = 3.0           # Student-t degrees of freedom
    mu_freq: Literal["weekly", "daily"] = "weekly"  # frequency for mu estimation


@dataclass
class DualKalmanConfig:
    """EKF with augmented state [μ_t; vec(C_t)] in factor space.

    μ_t: (K,) expected factor returns, AR(1) dynamics
    C_t: (K,K) observation matrix, random walk dynamics
    Observation: f_t = C_t @ μ_t + ε_t

    Effective asset loadings: B_effective = B_pca @ C_t
    """
    a_diag: float = 0.99          # mean reversion for μ
    q_mu: float = 1e-6            # process noise for expected returns
    q_C: float = 1e-8             # process noise for observation matrix (keep small)
    r_scale: float = 1.0          # observation noise scaling (multiplied by F_diag)
    burn_in: int = 52
    mu_freq: Literal["weekly", "daily"] = "weekly"  # frequency for mu estimation


@dataclass
class DynamicRAConfig:
    enabled: bool = False
    gamma: float = 2.0            # power-law exponent (>1 = convex in VIX)
    cap: float = 20.0             # max RA multiplier (prevent going to cash in extreme stress)
    floor: float = 0.0            # min RA multiplier (0.0 = no floor, 1.0 = never below base)


@dataclass
class ConstraintsConfig:
    long_only: bool = True
    dollar_neutral: bool = False
    max_position: float = 0.05
    min_position: float = None       # lower bound on weights (e.g., -0.01); None = -max_position when not long_only
    gross_exposure: float = None     # max sum(|w|) (e.g., 1.3 = 130% gross); None = unconstrained
    factor_exp_limit: float = 0.20
    turnover_limit: float = 0.30

    def to_dict(self) -> dict:
        return {
            "long_only": self.long_only,
            "dollar_neutral": self.dollar_neutral,
            "max_position": self.max_position,
            "min_position": self.min_position,
            "gross_exposure": self.gross_exposure,
            "factor_exp_limit": self.factor_exp_limit,
            "turnover_limit": self.turnover_limit,
        }


@dataclass
class PortfolioConfig:
    mu_source: Literal["bl", "risk_only", "factor_kalman", "robust_kalman", "luenberger", "dual_kalman", "robust_dual_kalman"] = "bl"
    return_kalman: ReturnKalmanConfig = field(default_factory=ReturnKalmanConfig)
    robust_kalman: RobustKalmanConfig = field(default_factory=RobustKalmanConfig)
    luenberger: LuenbergerConfig = field(default_factory=LuenbergerConfig)
    dual_kalman: DualKalmanConfig = field(default_factory=DualKalmanConfig)
    robust_dual_kalman: RobustDualKalmanConfig = field(default_factory=RobustDualKalmanConfig)
    tau: float = 0.05
    lambda_ra: float = 3.0        # BL implied return scaling
    risk_aversion: Optional[float] = None  # optimizer risk aversion (defaults to lambda_ra)
    tc_penalty: float = 0.0       # transaction cost penalty in objective (L1, 0=off)
    l2_reg: float = 0.0           # L2 penalty on weights (shrinks toward 1/N, 0=off)
    tax_multiplier: float = 1.0    # sell penalty multiplier for young positions (1.0=off)
    holding_threshold_weeks: int = 52  # positions held >= this get base tc_penalty only
    benchmark: str = "equal"      # benchmark for tracking strategy: "mktcap", "equal"
    q_track: float = 1.0
    r_trade: float = 10.0
    lqr_lambda: float = 0.0       # risk aversion in LQR cost
    strategies: list = field(default_factory=lambda: ["mktcap", "equal", "minvar"])
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    dynamic_ra: DynamicRAConfig = field(default_factory=DynamicRAConfig)


@dataclass
class BacktestConfig:
    strategy: Literal["mktcap", "equal", "minvar", "meanvar", "tracking"] = "mktcap"
    # "minvar"  — true minimum variance: use with mu_source="risk_only" (mu=0, pure variance min)
    # "meanvar" — mean-variance (RA>0): uses minvar weights as BL equilibrium reference
    window_type: Literal["rolling", "expanding"] = "rolling"
    window_weeks: int = 260
    rebalance_freq: int = 1
    garch_refit_freq: int = 13
    smooth_oos: bool = False       # apply LQR smoothing to OOS weights


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    shrinkage: ShrinkageConfig = field(default_factory=ShrinkageConfig)
    factors: FactorConfig = field(default_factory=FactorConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    save_plots: bool = True
    verbose: bool = True