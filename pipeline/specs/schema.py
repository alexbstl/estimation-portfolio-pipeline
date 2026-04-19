"""
Spec dataclasses for the pluggable pipeline.

Four independent spec types that compose into an ExperimentSpec:
  - DataSpec:       where to find prices/returns
  - CovarianceSpec: how to estimate Σ_t
  - ReturnSpec:     how to estimate μ_t
  - BacktestSpec:   portfolio construction parameters
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class DataSpec:
    """Where to find prices/returns data."""
    source: Literal["sp500", "parquet_dir", "dict"] = "sp500"
    path: Optional[str] = None          # parquet directory path (for parquet_dir source)
    start_date: str = "2010-01-01"
    use_historical_constituents: bool = False
    min_price: float = 1.0
    max_weekly_return: float = 1.0

    # Price data source: "ibkr" (requires Gateway), "alpaca" (requires API keys), or "yfinance"
    price_source: Literal["yfinance", "ibkr", "alpaca"] = "ibkr"
    ibkr_base_url: str = "https://localhost:5001/v1/api"
    alpaca_paper: bool = True

    # S&P 500-specific (ignored for other sources)
    fred_api_key: Optional[str] = None
    fred_series: Optional[Dict[str, str]] = None


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------

@dataclass
class ExposureSpec:
    """How to estimate factor exposures B_t."""
    method: Literal["kalman", "ols", "pca_raw"] = "kalman"
    q_scale: float = 1e-4
    a_diag: float = 1.0
    burn_in: int = 104


@dataclass
class IdiosyncraticSpec:
    """How to estimate idiosyncratic variances D_t."""
    method: Literal["garch", "sample"] = "garch"
    p: int = 1
    o: int = 1          # GJR leverage order
    q: int = 1
    refit_freq: int = 13


@dataclass
class ShrinkageSpec:
    """Eigenvector and covariance shrinkage."""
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
class FactorSpec:
    """Factor selection parameters."""
    n_factors: int = 10
    var_threshold: float = 0.80
    selection: Literal["fixed", "variance", "both"] = "both"


@dataclass
class CovarianceSpec:
    """Full covariance estimation specification.

    method controls which estimator class is used:
      - "data_factor_model": PCA-based latent factors (current default)
      - "structural_factor_model": named/economic factors (stub)
      - "hybrid_factor_model": structural + PCA residuals (stub)
      - "sample_covariance": model-free shrunk sample covariance (future)
    """
    method: str = "data_factor_model"
    factors: FactorSpec = field(default_factory=FactorSpec)
    exposure: ExposureSpec = field(default_factory=ExposureSpec)
    idiosyncratic: IdiosyncraticSpec = field(default_factory=IdiosyncraticSpec)
    shrinkage: ShrinkageSpec = field(default_factory=ShrinkageSpec)

    # Sector stress on D_diag
    sector_stress: Optional[dict] = None  # {enabled: true, lookback: 52, scale: 1.0}

    # POET-specific (method="poet")
    poet_C: float = 0.5                             # threshold constant
    poet_n_resid_factors: Optional[int] = None       # residual factors (None = auto)

    # For structural/hybrid models
    structural_factors: Optional[List[str]] = None    # e.g. ["MKT", "SMB", "HML"]
    structural_source: Optional[str] = None           # path to factor data
    pca_residual_factors: Optional[int] = None        # for hybrid: PCA on residuals

    # Any extra params passed through to the estimator
    params: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

@dataclass
class ReturnSpec:
    """Return estimation specification.

    method selects the return estimator:
      - "bl": Black-Litterman (asset-space, no factors needed)
      - "risk_only": zero mu / minimum variance (asset-space)
      - "factor_kalman": linear Kalman on factor returns
      - "robust_kalman": Student-t Kalman on factor returns
      - "dual_kalman": EKF with augmented state [μ, C]
      - "robust_dual_kalman": dual EKF with Student-t
      - "luenberger": Luenberger observer on factor returns
    """
    method: str = "bl"
    frequency: Literal["weekly", "daily"] = "weekly"
    params: Dict[str, Any] = field(default_factory=dict)

    # Common Kalman-family defaults (overridden by params if present)
    # These provide convenient top-level access; params takes precedence.


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@dataclass
class ConstraintsSpec:
    long_only: bool = True
    dollar_neutral: bool = False
    max_position: float = 0.05
    min_position: float = None       # lower bound on weights; None = -max_position when not long_only
    gross_exposure: float = None     # max sum(|w|); None = unconstrained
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
class DynamicRASpec:
    enabled: bool = False
    gamma: float = 2.0
    cap: float = 20.0
    floor: float = 0.0


@dataclass
class BacktestSpec:
    """Portfolio construction and backtest parameters."""
    strategy: Literal["mktcap", "equal", "minvar", "meanvar", "tracking"] = "meanvar"
    window_type: Literal["rolling", "expanding"] = "rolling"
    window_weeks: int = 260
    rebalance_freq: int = 1

    risk_aversion: float = 3.0
    tc_penalty: float = 0.0
    l2_reg: float = 0.0
    tax_multiplier: float = 1.0
    holding_threshold_weeks: int = 52

    constraints: ConstraintsSpec = field(default_factory=ConstraintsSpec)
    dynamic_ra: DynamicRASpec = field(default_factory=DynamicRASpec)

    # BL-specific
    tau: float = 0.05
    lambda_ra: float = 3.0

    # LQR tracking
    benchmark: str = "equal"
    q_track: float = 1.0
    r_trade: float = 10.0
    lqr_lambda: float = 0.0


# ---------------------------------------------------------------------------
# Experiment (top-level)
# ---------------------------------------------------------------------------

@dataclass
class StrategyOverride:
    """Per-strategy overrides that deep-merge with defaults."""
    name: str
    covariance: Optional[Dict[str, Any]] = None
    returns: Optional[Dict[str, Any]] = None
    backtest: Optional[Dict[str, Any]] = None


@dataclass
class ExperimentSpec:
    """Top-level experiment specification.

    Contains data config, default specs for covariance/returns/backtest,
    and a list of strategy overrides that deep-merge with defaults.
    """
    name: str = "experiment"
    output_subdir: Optional[str] = None

    data: DataSpec = field(default_factory=DataSpec)
    covariance: CovarianceSpec = field(default_factory=CovarianceSpec)
    returns: ReturnSpec = field(default_factory=ReturnSpec)
    backtest: BacktestSpec = field(default_factory=BacktestSpec)

    strategies: Dict[str, Dict[str, Any]] = field(default_factory=dict)
