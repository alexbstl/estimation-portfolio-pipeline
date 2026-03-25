"""
Factor Model Portfolio Pipeline — callable API.

Usage:
    from pipeline import PipelineConfig, run_pipeline

    cfg = PipelineConfig(factors=FactorConfig(n_factors=8), ...)
    result = run_pipeline(cfg, output_dir="./my_run")
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path


def _print(msg):
    """Print with immediate flush (conda run buffers stdout)."""
    print(msg, flush=True)

from .config import (
    PipelineConfig, DataConfig, ShrinkageConfig, FactorConfig,
    GarchConfig, ExposureConfig, KalmanConfig, FilterConfig, ConstraintsConfig, DynamicRAConfig,
    MacroFactorVarConfig, ReturnKalmanConfig, RobustKalmanConfig, LuenbergerConfig,
    DualKalmanConfig, RobustDualKalmanConfig, PortfolioConfig, BacktestConfig,
)
from .data import collect_data, load_data, get_constituent_mask
from .factors import construct_factors
from .filtering import run_filtering
from .covariance import CovarianceEstimator, CovEstimate, register_estimator, build_estimator, list_covariance_estimators
from .portfolio import run_portfolio, performance_metrics
from .backtest import run_walk_forward

__all__ = [
    "PipelineConfig", "DataConfig", "ShrinkageConfig", "FactorConfig",
    "GarchConfig", "ExposureConfig", "KalmanConfig", "FilterConfig", "ConstraintsConfig", "DynamicRAConfig",
    "MacroFactorVarConfig", "ReturnKalmanConfig", "RobustKalmanConfig", "LuenbergerConfig",
    "DualKalmanConfig", "RobustDualKalmanConfig", "PortfolioConfig", "BacktestConfig",
    "CovarianceEstimator", "CovEstimate", "register_estimator", "build_estimator", "list_covariance_estimators",
    "run_pipeline", "run_backtest",
]


def _save_config(cfg: PipelineConfig, output_dir: Path):
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)


def _data_is_stale(output_dir: Path, max_age_days: int = 7) -> bool:
    """Check if cached data files are older than max_age_days."""
    import time
    data_dir = output_dir / "data"
    required = ["prices.parquet", "returns_weekly.parquet",
                "returns_daily.parquet", "macro.parquet"]
    paths = [data_dir / f for f in required]
    if not all(p.exists() for p in paths):
        return True
    oldest = min(p.stat().st_mtime for p in paths)
    return (time.time() - oldest) / 86400 > max_age_days


def run_pipeline(cfg: PipelineConfig, output_dir: str = "./pipeline_output",
                 steps: list = None, skip_data_collection: bool = False,
                 max_data_age_days: int = 7):
    """
    Run full or partial pipeline.

    Parameters
    ----------
    cfg : PipelineConfig
    output_dir : str — root directory for all outputs
    steps : list or None — subset of ["data", "factors", "filtering", "portfolio", "backtest"].
            None = all steps.
    skip_data_collection : bool — if True, load existing data from output_dir/data/
                           instead of downloading fresh. Useful for re-running
                           downstream stages without re-downloading.
    max_data_age_days : int — if skip_data_collection and cached data is older than
                        this many days, re-download anyway. Set to 0 to disable.

    Returns
    -------
    dict with keys for each completed step's outputs
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_steps = ["data", "factors", "filtering", "portfolio", "backtest"]
    if steps is None:
        steps = all_steps

    _save_config(cfg, output_dir)
    result = {}

    # --- Data ---
    if "data" in steps:
        if skip_data_collection and max_data_age_days > 0 and _data_is_stale(output_dir, max_data_age_days):
            if cfg.verbose:
                _print(f"[1/5] Cached data is stale (>{max_data_age_days}d) — re-downloading...")
            data = collect_data(cfg.data, output_dir, verbose=cfg.verbose)
        elif skip_data_collection:
            if cfg.verbose:
                _print("[1/5] Loading existing data...")
            data = load_data(output_dir, cfg.data)
        else:
            if cfg.verbose:
                _print("[1/5] Collecting data...")
            data = collect_data(cfg.data, output_dir, verbose=cfg.verbose)
        result["data"] = data
    elif any(s in steps for s in ["factors", "filtering", "portfolio", "backtest"]):
        if cfg.verbose:
            _print("[1/5] Loading existing data...")
        data = load_data(output_dir, cfg.data)
        result["data"] = data
    else:
        data = None

    # --- Factors ---
    if "factors" in steps:
        if cfg.verbose:
            _print("[2/5] Constructing factors...")
        factors = construct_factors(cfg, data, output_dir)
        result["factors"] = factors
    elif any(s in steps for s in ["filtering", "portfolio"]):
        if cfg.verbose:
            _print("[2/5] Loading cached factors...")
        factor_dir = output_dir / "factors"
        import pandas as pd
        factors = {
            "pca_factors": pd.read_parquet(factor_dir / "pca_factors_fixed.parquet"),
            "pca_loadings": pd.read_parquet(factor_dir / "pca_loadings.parquet"),
        }
        result["factors"] = factors
    else:
        factors = None

    # --- Filtering ---
    if "filtering" in steps:
        if cfg.verbose:
            _print("[3/5] Running filtering (GARCH + Kalman)...")
        filtered = run_filtering(cfg, data, factors, output_dir)
        result["filtering"] = filtered
    elif any(s in steps for s in ["portfolio"]):
        if cfg.verbose:
            _print("[3/5] Loading cached filtered data...")
        import numpy as np
        import pandas as pd
        filter_dir = output_dir / "filtered"
        garch_weekly = pd.read_parquet(filter_dir / "garch_variance_weekly.parquet")
        weekly_ret = data["weekly_ret"][data["universe"]].fillna(0)
        common = weekly_ret.columns.intersection(garch_weekly.columns)
        filtered = {
            "filtered_exposures": np.load(filter_dir / "filtered_exposures.npy"),
            "filtered_variances": np.load(filter_dir / "filtered_variances.npy"),
            "garch_weekly": garch_weekly[common],
            "common_tickers": common,
        }
        result["filtering"] = filtered
    else:
        filtered = None

    # --- Portfolio ---
    if "portfolio" in steps:
        if cfg.verbose:
            _print("[4/5] Portfolio construction...")
        portfolio = run_portfolio(cfg, data, factors, filtered, output_dir)
        result["portfolio"] = portfolio

    # --- Backtest ---
    if "backtest" in steps:
        if cfg.verbose:
            _print("[5/5] Walk-forward backtest...")
        backtest = run_walk_forward(cfg, data, output_dir)
        result["backtest"] = backtest

    if cfg.verbose:
        _print(f"\nPipeline complete. Outputs in {output_dir}/")

    return result


def run_backtest(cfg: PipelineConfig, output_dir: str = "./pipeline_output"):
    """
    Run only the walk-forward backtest.
    Requires data/ to exist in output_dir.
    """
    output_dir = Path(output_dir)
    data = load_data(output_dir, cfg.data)
    _save_config(cfg, output_dir)
    return run_walk_forward(cfg, data, output_dir)