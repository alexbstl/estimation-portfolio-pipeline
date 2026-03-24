"""
Config-driven strategy comparison runner.

Usage:
    python run_comparison.py                                    # default config
    python run_comparison.py --config configs/my_strategies.yaml
    python run_comparison.py --force-backtest
    python run_comparison.py --force-redownload
    python run_comparison.py --risk-aversion 5.0                # override RA
"""
import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import yaml

from pipeline import (
    PipelineConfig, DataConfig, FactorConfig, ShrinkageConfig,
    FilterConfig, GarchConfig, ExposureConfig, KalmanConfig, MacroFactorVarConfig,
    PortfolioConfig, BacktestConfig, ReturnKalmanConfig,
    RobustKalmanConfig, LuenbergerConfig, DualKalmanConfig, RobustDualKalmanConfig,
    ConstraintsConfig, DynamicRAConfig,
)
from pipeline.backtest import run_walk_forward
from pipeline.data import load_data, collect_data
from pipeline.portfolio import performance_metrics


OUTPUT_DIR = Path("output")
DEFAULT_CONFIG = Path("configs/default_comparison.yaml")
SUPPRESS_DPP_WARNING = True
MAX_DATA_AGE_DAYS = 7
MAX_BACKTEST_AGE_DAYS = 1


# ---------------------------------------------------------------------------
# Config parsing: YAML -> PipelineConfig
# ---------------------------------------------------------------------------

def _flatten_dict(d, prefix=""):
    """Flatten nested dict with dot-separated keys."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _build_pipeline_config(strategy_spec: dict, data_cfg: DataConfig) -> PipelineConfig:
    """Convert a fully-resolved strategy spec dict into a PipelineConfig."""
    s = strategy_spec

    # GARCH
    g = s.get("garch", {})
    garch_cfg = GarchConfig(
        p=g.get("p", 1), o=g.get("o", 0), q=g.get("q", 1), n_jobs=-1)

    # Exposure estimation (B_t) — accepts both "exposure" and legacy "kalman" key
    k = s.get("exposure", s.get("kalman", {}))
    exposure_cfg = ExposureConfig(
        exposure_method=k.get("exposure_method", "kalman"),
        q_scale=k.get("q_scale", 1e-4),
        a_diag=k.get("a_diag", 1.0),
        burn_in=k.get("burn_in", 104))

    # Shrinkage
    sh = s.get("shrinkage", {})
    shrinkage_cfg = ShrinkageConfig(
        jse_pc1=sh.get("jse_pc1", False),
        shrink_all_pcs=sh.get("shrink_all_pcs", False),
        ledoit_wolf=sh.get("ledoit_wolf", False),
        lw_alpha=sh.get("lw_alpha", None))

    # Factors
    factor_cfg = FactorConfig(
        n_factors=s.get("n_factors", 10),
        var_threshold=s.get("var_threshold", 0.80),
        selection=s.get("factor_selection", "both"))

    # Macro factor variance
    mfv = s.get("macro_factor_var", {})
    macro_fv_cfg = MacroFactorVarConfig(
        enabled=mfv.get("enabled", False),
        n_factors=mfv.get("n_factors", None),
        ridge_alpha=mfv.get("ridge_alpha", 0.0))

    # Return estimator configs
    rk = s.get("return_kalman", {})
    return_kalman_cfg = ReturnKalmanConfig(
        q_scale=rk.get("q_scale", 1e-6),
        a_diag=rk.get("a_diag", 0.99),
        burn_in=rk.get("burn_in", 52),
        mu_freq=rk.get("mu_freq", "weekly"))

    robk = s.get("robust_kalman", {})
    robust_kalman_cfg = RobustKalmanConfig(
        q_scale=robk.get("q_scale", 1e-6),
        a_diag=robk.get("a_diag", 0.99),
        burn_in=robk.get("burn_in", 52),
        df=robk.get("df", 3),
        mu_freq=robk.get("mu_freq", "weekly"))

    lu = s.get("luenberger", {})
    luenberger_cfg = LuenbergerConfig(
        observer_gain=lu.get("observer_gain", 0.3),
        a_diag=lu.get("a_diag", 1.0))

    dk = s.get("dual_kalman", {})
    dual_kalman_cfg = DualKalmanConfig(
        a_diag=dk.get("a_diag", 0.99),
        q_mu=dk.get("q_mu", 1e-6),
        q_C=dk.get("q_C", 1e-8),
        r_scale=dk.get("r_scale", 1.0),
        burn_in=dk.get("burn_in", 52),
        mu_freq=dk.get("mu_freq", "weekly"))

    rdk = s.get("robust_dual_kalman", {})
    robust_dk_cfg = RobustDualKalmanConfig(
        a_diag=rdk.get("a_diag", 0.99),
        q_mu=rdk.get("q_mu", 1e-6),
        q_C=rdk.get("q_C", 1e-8),
        r_scale=rdk.get("r_scale", 1.0),
        burn_in=rdk.get("burn_in", 52),
        df=rdk.get("df", 3.0),
        mu_freq=rdk.get("mu_freq", "weekly"))

    # Constraints
    c = s.get("constraints", {})
    constraints_cfg = ConstraintsConfig(
        long_only=c.get("long_only", True),
        dollar_neutral=c.get("dollar_neutral", False),
        max_position=c.get("max_position", 0.05),
        factor_exp_limit=c.get("factor_exp_limit", 0.20),
        turnover_limit=c.get("turnover_limit", 0.30))

    # Dynamic risk aversion
    dra = s.get("dynamic_ra", {})
    dynamic_ra_cfg = DynamicRAConfig(
        enabled=dra.get("enabled", False),
        gamma=dra.get("gamma", 2.0),
        cap=dra.get("cap", 20.0),
        floor=dra.get("floor", 0.0))

    ra = s.get("risk_aversion", 3.0)

    return PipelineConfig(
        data=data_cfg,
        factors=factor_cfg,
        shrinkage=shrinkage_cfg,
        filtering=FilterConfig(
            garch=garch_cfg,
            exposure=exposure_cfg,
            macro_factor_var_window=s.get("macro_factor_var_window", 63),
            macro_factor_var=macro_fv_cfg,
            covariance_method=s.get("covariance_method", "pca_kalman"),
        ),
        portfolio=PortfolioConfig(
            mu_source=s.get("mu_source", "bl"),
            return_kalman=return_kalman_cfg,
            robust_kalman=robust_kalman_cfg,
            luenberger=luenberger_cfg,
            dual_kalman=dual_kalman_cfg,
            robust_dual_kalman=robust_dk_cfg,
            tau=s.get("tau", 0.05),
            lambda_ra=ra,
            risk_aversion=ra,
            tc_penalty=s.get("tc_penalty", 0.0),
            tax_multiplier=s.get("tax_multiplier", 1.0),
            holding_threshold_weeks=s.get("holding_threshold_weeks", 52),
            benchmark=s.get("benchmark", "equal"),
            strategies=[s.get("strategy", "meanvar")],
            constraints=constraints_cfg,
            dynamic_ra=dynamic_ra_cfg,
        ),
        backtest=BacktestConfig(
            strategy=s.get("strategy", "meanvar"),
            window_type=s.get("window_type", "rolling"),
            window_weeks=s.get("window_weeks", 260),
            rebalance_freq=s.get("rebalance_freq", 1),
            garch_refit_freq=s.get("garch_refit_freq", 13),
            smooth_oos=s.get("smooth_oos", False),
        ),
        save_plots=s.get("save_plots", False),
        verbose=True,
    )


def load_config(config_path: Path, ra_override: float = None) -> dict:
    """Load YAML config, return parsed dict with data_cfg and resolved strategies."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    # Data config
    d = raw.get("data", {})
    data_cfg = DataConfig(
        start_date=d.get("start_date", "2010-01-01"),
        use_historical_constituents=d.get("use_historical_constituents", False),
        min_price=d.get("min_price", 1.0),
        max_weekly_return=d.get("max_weekly_return", 1.0),
    )

    defaults = raw.get("defaults", {})

    # Apply RA override to defaults
    if ra_override is not None:
        defaults["risk_aversion"] = ra_override

    # Resolve each strategy: deep-merge defaults + strategy overrides
    strategies = {}
    for label, overrides in raw.get("strategies", {}).items():
        spec = _deep_merge(defaults, overrides or {})
        strategies[label] = spec

    return {
        "data_cfg": data_cfg,
        "strategies": strategies,
        "config_path": str(config_path),
        "output_subdir": raw.get("output_subdir", None),
    }


# ---------------------------------------------------------------------------
# Data management
# ---------------------------------------------------------------------------

def _label_to_dirname(label: str) -> str:
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("/", "-").replace("=", "")
                 .replace("₃", "3").replace("μ", "mu"))


def ensure_data(data_cfg: DataConfig, force_redownload: bool) -> dict:
    """Download or load data, return data dict."""
    data_dir = OUTPUT_DIR / "data"
    required = ["prices.parquet", "returns_weekly.parquet",
                "returns_daily.parquet", "macro.parquet"]

    if force_redownload:
        print("FORCE_REDOWNLOAD — re-downloading all data...")
        collect_data(data_cfg, OUTPUT_DIR, verbose=True)
    else:
        all_exist = all((data_dir / f).exists() for f in required)
        stale = False
        if all_exist:
            oldest = min((data_dir / f).stat().st_mtime for f in required)
            age_days = (time.time() - oldest) / 86400
            stale = age_days > MAX_DATA_AGE_DAYS

        if not all_exist or stale:
            reason = "not found" if not all_exist else f"stale ({age_days:.1f}d old)"
            print(f"Data {reason} — downloading...")
            collect_data(data_cfg, OUTPUT_DIR, verbose=True)
        else:
            print(f"Data cached ({age_days:.1f}d old) — skipping download.")

    return load_data(OUTPUT_DIR, data_cfg)


# ---------------------------------------------------------------------------
# Backtest runner
# ---------------------------------------------------------------------------

def _check_backtest_stale(compare_dir: Path, strategy_labels: list,
                          max_age_days: float) -> bool:
    """Return True if any strategy's parquet is missing or stale."""
    for label in strategy_labels:
        pq = compare_dir / _label_to_dirname(label) / "backtest" / "oos_returns.parquet"
        if not pq.exists():
            return True
        age_days = (time.time() - pq.stat().st_mtime) / 86400
        if age_days > max_age_days:
            return True
    return False


def run_backtests(data: dict, strategies: dict, data_cfg: DataConfig,
                  force_backtest: bool, output_subdir: str = None) -> Path:
    """Run all strategy backtests. Returns path to compare dir."""
    if output_subdir:
        compare_dir = OUTPUT_DIR / "backtest_compare" / output_subdir
    else:
        compare_dir = OUTPUT_DIR / "backtest_compare"
    labels = list(strategies.keys())

    if not force_backtest and not _check_backtest_stale(
            compare_dir, labels, MAX_BACKTEST_AGE_DAYS):
        print(f"All backtest parquets exist and <{MAX_BACKTEST_AGE_DAYS}d old — skipping.")
        return compare_dir

    ra = next(iter(strategies.values())).get("risk_aversion", 3.0)
    print(f"\nRunning {len(strategies)} strategy backtests (RA={ra})...")

    garch_cache = {}
    oos_returns: dict[str, pd.Series] = {}
    ew_bench: pd.Series | None = None
    timings: dict[str, float] = {}

    t_total_start = time.perf_counter()

    for label, spec in strategies.items():
        mu_source = spec.get("mu_source", "bl")
        garch_o = spec.get("garch", {}).get("o", 0)

        print(f"\n{'='*60}")
        print(f"Running: {label}  (mu_source='{mu_source}', garch_o={garch_o})")
        print("=" * 60)

        t_start = time.perf_counter()
        cfg = _build_pipeline_config(spec, data_cfg)
        out_dir = compare_dir / _label_to_dirname(label)
        result = run_walk_forward(cfg, data, out_dir,
                                  suppress_dpp_warning=SUPPRESS_DPP_WARNING,
                                  garch_cache=garch_cache)
        t_elapsed = time.perf_counter() - t_start
        timings[label] = t_elapsed

        # Save resolved strategy params alongside the backtest output
        flat = _flatten_dict(spec)
        params_s = pd.DataFrame([flat], index=pd.Index([label], name="Strategy"))
        params_s.to_parquet(out_dir / "backtest" / "params.parquet")

        oos = result["oos_returns"]
        strategy_col = [c for c in oos.columns if c not in ("EW_Bench", "Smoothed_OOS")][0]
        oos_returns[label] = oos[strategy_col].rename(label)

        has_ew = any(k.startswith("EW") for k in strategies)
        if ew_bench is None and not has_ew:
            ew_bench = oos["EW_Bench"].rename("EW Benchmark")

        print(f"  ⏱ {label}: {t_elapsed:.1f}s")

    t_total = time.perf_counter() - t_total_start

    # Save combined results (outer join — strategies may have different rebalance freqs)
    to_concat = list(oos_returns.values())
    if ew_bench is not None:
        to_concat.append(ew_bench)
    all_series = pd.concat(to_concat, axis=1, sort=True)
    all_series.to_parquet(compare_dir / "all_oos_returns.parquet")

    params_rows = {label: _flatten_dict(spec) for label, spec in strategies.items()}
    params_df = pd.DataFrame(params_rows).T
    params_df.index.name = "Strategy"
    params_df.to_parquet(compare_dir / "params.parquet")

    # Compute metrics per-strategy with weights and holding stats
    metrics_rows = {}
    for label in all_series.columns:
        ret = all_series[label].dropna()
        dirname = _label_to_dirname(label)
        bt_dir = compare_dir / dirname / "backtest"
        weights = None
        holding_stats = None
        weights_path = bt_dir / "oos_weights.parquet"
        hs_path = bt_dir / "holding_stats.parquet"
        if weights_path.exists():
            weights = pd.read_parquet(weights_path)
        if hs_path.exists():
            holding_stats = pd.read_parquet(hs_path)
        metrics_rows[label] = performance_metrics(ret, weights=weights,
                                                   holding_stats=holding_stats)
    metrics = pd.DataFrame(metrics_rows).T
    metrics.index.name = "Strategy"
    metrics.to_parquet(compare_dir / "metrics.parquet")

    timings_df = pd.Series(timings, name="seconds")
    timings_df.to_frame().to_parquet(compare_dir / "timings.parquet")

    print(f"\n{'='*60}")
    print(f"All {len(strategies)} backtests complete in {t_total:.1f}s ({t_total/60:.1f}min)")
    print(f"GARCH cache: {len(garch_cache)} groups, "
          f"{sum(len(v) for v in garch_cache.values())} cached fits")
    print("=" * 60)
    print(f"\nPer-strategy timings:")
    for label, t in sorted(timings.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label:30s} {t:6.1f}s")
    print(f"  {'TOTAL':30s} {t_total:6.1f}s")

    print(f"\nResults saved to {compare_dir}/")
    print(f"  all_oos_returns.parquet  — weekly OOS returns for all strategies")
    print(f"  metrics.parquet          — performance metrics table")
    print(f"  timings.parquet          — per-strategy wall-clock times")

    return compare_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Config-driven strategy comparison")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"YAML config file (default: {DEFAULT_CONFIG})")
    parser.add_argument("--force-redownload", action="store_true",
                        help="Force re-download of all market data")
    parser.add_argument("--force-backtest", action="store_true",
                        help="Force re-run of all backtests regardless of cache")
    parser.add_argument("--risk-aversion", type=float, default=None,
                        help="Override risk aversion parameter from config")
    args = parser.parse_args()

    # Load config
    parsed = load_config(args.config, ra_override=args.risk_aversion)
    data_cfg = parsed["data_cfg"]
    strategies = parsed["strategies"]
    print(f"Config: {parsed['config_path']}")
    print(f"Strategies: {len(strategies)}")
    for label in strategies:
        s = strategies[label]
        print(f"  {label:30s}  mu={s['mu_source']:<20s} "
              f"garch_o={s.get('garch',{}).get('o',0)}  "
              f"window={s.get('window_weeks',260)}w")

    # Data
    data = ensure_data(data_cfg, args.force_redownload)
    print(f"\nUniverse: {len(data['universe'])} tickers, "
          f"{data['weekly_ret'].index[0].date()} → {data['weekly_ret'].index[-1].date()}")

    # Backtests
    force_bt = args.force_backtest or args.force_redownload
    compare_dir = run_backtests(data, strategies, data_cfg, force_bt,
                                output_subdir=parsed["output_subdir"])

    # Print metrics
    metrics = pd.read_parquet(compare_dir / "metrics.parquet")
    ra = next(iter(strategies.values())).get("risk_aversion", 3.0)
    print(f"\n{'='*60}")
    print(f"OOS PERFORMANCE METRICS (RA={ra})")
    print("=" * 60)
    print(metrics.to_string())


if __name__ == "__main__":
    main()
