"""
Spec-driven experiment runner.

Uses the new pluggable pipeline: loads an ExperimentSpec (YAML/JSON),
builds covariance + return estimators per strategy, runs walk-forward backtests.

Usage:
    python run_experiment.py specs/example_experiment.yaml
    python run_experiment.py specs/my_experiment.yaml --force-redownload
    python run_experiment.py specs/my_experiment.yaml --force-backtest
"""
import argparse
import time
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from pipeline.specs import load_spec, resolve_strategy
from pipeline.returns import build_return_estimator
from pipeline.backtest import run_walk_forward
from pipeline.data import load_data, collect_data, update_data
from pipeline.portfolio import performance_metrics
from pipeline.config import (
    PipelineConfig, DataConfig, FactorConfig, ShrinkageConfig,
    FilterConfig, GarchConfig, ExposureConfig, MacroFactorVarConfig, SectorStressConfig,
    PortfolioConfig, BacktestConfig, ConstraintsConfig, DynamicRAConfig,
)


OUTPUT_DIR = Path("output")
SUPPRESS_DPP_WARNING = True
MAX_DATA_AGE_DAYS = 7
MAX_BACKTEST_AGE_DAYS = 1


# ---------------------------------------------------------------------------
# Spec → PipelineConfig bridge (until old config is fully retired)
# ---------------------------------------------------------------------------

def _spec_to_pipeline_config(cov_spec, ret_spec, bt_spec, data_spec) -> PipelineConfig:
    """Convert resolved specs into a PipelineConfig for the covariance estimator."""
    data_cfg = DataConfig(
        start_date=data_spec.start_date,
        use_historical_constituents=data_spec.use_historical_constituents,
        min_price=data_spec.min_price,
        max_weekly_return=data_spec.max_weekly_return,
        price_source=data_spec.price_source,
        ibkr_base_url=data_spec.ibkr_base_url,
        alpaca_paper=data_spec.alpaca_paper,
    )

    shrinkage_cfg = ShrinkageConfig(
        jse_pc1=cov_spec.shrinkage.jse_pc1,
        shrink_all_pcs=cov_spec.shrinkage.shrink_all_pcs,
        ledoit_wolf=cov_spec.shrinkage.ledoit_wolf,
        lw_alpha=cov_spec.shrinkage.lw_alpha,
    )

    factor_cfg = FactorConfig(
        n_factors=cov_spec.factors.n_factors,
        var_threshold=cov_spec.factors.var_threshold,
        selection=cov_spec.factors.selection,
    )

    garch_cfg = GarchConfig(
        p=cov_spec.idiosyncratic.p,
        o=cov_spec.idiosyncratic.o,
        q=cov_spec.idiosyncratic.q,
        n_jobs=-1,
    )

    exposure_cfg = ExposureConfig(
        exposure_method=cov_spec.exposure.method,
        q_scale=cov_spec.exposure.q_scale,
        a_diag=cov_spec.exposure.a_diag,
        burn_in=cov_spec.exposure.burn_in,
    )

    constraints_cfg = ConstraintsConfig(
        long_only=bt_spec.constraints.long_only,
        dollar_neutral=bt_spec.constraints.dollar_neutral,
        max_position=bt_spec.constraints.max_position,
        min_position=bt_spec.constraints.min_position,
        gross_exposure=bt_spec.constraints.gross_exposure,
        factor_exp_limit=bt_spec.constraints.factor_exp_limit,
        turnover_limit=bt_spec.constraints.turnover_limit,
    )

    dynamic_ra_cfg = DynamicRAConfig(
        enabled=bt_spec.dynamic_ra.enabled,
        gamma=bt_spec.dynamic_ra.gamma,
        cap=bt_spec.dynamic_ra.cap,
        floor=bt_spec.dynamic_ra.floor,
    )

    ra = bt_spec.risk_aversion

    # Map spec covariance method → registry name
    _cov_method_map = {
        "data_factor_model": "pca_kalman",
        "pca_kalman": "pca_kalman",
        "poet": "poet",
        "hybrid_fwl": "hybrid_fwl",
    }
    cov_method = _cov_method_map.get(cov_spec.method, cov_spec.method)

    return PipelineConfig(
        data=data_cfg,
        factors=factor_cfg,
        shrinkage=shrinkage_cfg,
        filtering=FilterConfig(
            garch=garch_cfg,
            exposure=exposure_cfg,
            macro_factor_var_window=63,
            macro_factor_var=MacroFactorVarConfig(),
            sector_stress=SectorStressConfig(**(cov_spec.sector_stress or {})),
            covariance_method=cov_method,
            poet_C=cov_spec.poet_C,
            poet_n_resid_factors=cov_spec.poet_n_resid_factors,
        ),
        portfolio=PortfolioConfig(
            mu_source="risk_only",  # unused — ret_estimator handles mu
            tau=bt_spec.tau,
            lambda_ra=ra,
            risk_aversion=ra,
            tc_penalty=bt_spec.tc_penalty,
            l2_reg=bt_spec.l2_reg,
            tax_multiplier=bt_spec.tax_multiplier,
            holding_threshold_weeks=bt_spec.holding_threshold_weeks,
            benchmark=bt_spec.benchmark,
            q_track=bt_spec.q_track,
            r_trade=bt_spec.r_trade,
            lqr_lambda=bt_spec.lqr_lambda,
            strategies=[bt_spec.strategy],
            constraints=constraints_cfg,
            dynamic_ra=dynamic_ra_cfg,
        ),
        backtest=BacktestConfig(
            strategy=bt_spec.strategy,
            window_type=bt_spec.window_type,
            window_weeks=bt_spec.window_weeks,
            rebalance_freq=bt_spec.rebalance_freq,
            garch_refit_freq=cov_spec.idiosyncratic.refit_freq,
        ),
        save_plots=False,
        verbose=True,
    )


def _build_ret_estimator(ret_spec):
    """Build a ReturnEstimator from a ReturnSpec."""
    params = dict(ret_spec.params)
    if "frequency" not in params and ret_spec.frequency:
        params["frequency"] = ret_spec.frequency
    return build_return_estimator(ret_spec.method, params)


# ---------------------------------------------------------------------------
# Data management
# ---------------------------------------------------------------------------

def _label_to_dirname(label: str) -> str:
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("/", "-").replace("=", "")
                 .replace("\u2083", "3").replace("\u03bc", "mu"))


def ensure_data(data_spec, force_redownload: bool) -> dict:
    """Download or load data."""
    data_cfg = DataConfig(
        start_date=data_spec.start_date,
        use_historical_constituents=data_spec.use_historical_constituents,
        min_price=data_spec.min_price,
        max_weekly_return=data_spec.max_weekly_return,
        price_source=data_spec.price_source,
        ibkr_base_url=data_spec.ibkr_base_url,
        alpaca_paper=data_spec.alpaca_paper,
    )
    data_dir = OUTPUT_DIR / "data"
    required = ["prices.parquet", "returns_weekly.parquet",
                "returns_daily.parquet", "macro.parquet"]

    if force_redownload:
        print("FORCE_REDOWNLOAD — re-downloading all data...")
        collect_data(data_cfg, OUTPUT_DIR, verbose=True)
    else:
        all_exist = all((data_dir / f).exists() for f in required)
        stale = False
        age_days = 0
        if all_exist:
            oldest = min((data_dir / f).stat().st_mtime for f in required)
            age_days = (time.time() - oldest) / 86400
            stale = age_days > MAX_DATA_AGE_DAYS

        if not all_exist:
            print(f"Data not found — downloading...")
            collect_data(data_cfg, OUTPUT_DIR, verbose=True)
        elif stale:
            print(f"Data stale ({age_days:.1f}d old) — incremental update...")
            update_data(data_cfg, OUTPUT_DIR, verbose=True)
        else:
            print(f"Data cached ({age_days:.1f}d old) — skipping download.")

    return load_data(OUTPUT_DIR, data_cfg)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_experiment(spec_path: Path, force_redownload=False, force_backtest=False):
    """Load experiment spec, run all strategies, return results."""
    spec = load_spec(spec_path)
    print(f"Experiment: {spec.name}")
    print(f"  Strategies: {len(spec.strategies)}")

    # Determine strategy list — if no strategies defined, run defaults as "Baseline"
    strategy_names = list(spec.strategies.keys()) if spec.strategies else ["Baseline"]
    if not spec.strategies:
        spec.strategies = {"Baseline": {}}

    for name in strategy_names:
        cov, ret, bt = resolve_strategy(spec, name)
        print(f"  {name:30s}  ret={ret.method:<20s} window={bt.window_weeks}w  RA={bt.risk_aversion}")

    # Data
    data = ensure_data(spec.data, force_redownload)
    print(f"\nUniverse: {len(data['universe'])} tickers, "
          f"{data['weekly_ret'].index[0].date()} -> {data['weekly_ret'].index[-1].date()}")

    # Output directory
    compare_dir = OUTPUT_DIR / "backtest_compare"
    if spec.output_subdir:
        compare_dir = compare_dir / spec.output_subdir

    # Check staleness
    if not force_backtest:
        all_fresh = True
        for name in strategy_names:
            pq = compare_dir / _label_to_dirname(name) / "backtest" / "oos_returns.parquet"
            if not pq.exists():
                all_fresh = False
                break
            age = (time.time() - pq.stat().st_mtime) / 86400
            if age > MAX_BACKTEST_AGE_DAYS:
                all_fresh = False
                break
        if all_fresh:
            print(f"All backtest parquets exist and <{MAX_BACKTEST_AGE_DAYS}d old — skipping.")
            metrics = pd.read_parquet(compare_dir / "metrics.parquet")
            print(f"\n{'='*60}")
            print(f"OOS PERFORMANCE METRICS")
            print("=" * 60)
            print(metrics.to_string())
            return compare_dir

    # Run backtests
    print(f"\nRunning {len(strategy_names)} strategy backtests...")
    garch_cache = {}
    oos_returns = {}
    ew_bench = None
    rp_bench = None
    timings = {}

    t_total_start = time.perf_counter()

    for name in tqdm(strategy_names, desc="Strategies", unit="strat"):
        cov_spec, ret_spec, bt_spec = resolve_strategy(spec, name)

        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"Running: {name}  (ret={ret_spec.method}, window={bt_spec.window_weeks}w)")
        tqdm.write("=" * 60)

        t_start = time.perf_counter()

        # Build PipelineConfig (for covariance estimator) and return estimator
        cfg = _spec_to_pipeline_config(cov_spec, ret_spec, bt_spec, spec.data)
        ret_estimator = _build_ret_estimator(ret_spec)

        out_dir = compare_dir / _label_to_dirname(name)
        result = run_walk_forward(
            cfg, data, out_dir,
            suppress_dpp_warning=SUPPRESS_DPP_WARNING,
            garch_cache=garch_cache,
            ret_estimator=ret_estimator,
            label=name,
        )

        t_elapsed = time.perf_counter() - t_start
        timings[name] = t_elapsed

        oos = result["oos_returns"]
        strategy_col = [c for c in oos.columns if c not in ("EW_Bench", "RP_Bench", "Smoothed_OOS")][0]
        oos_returns[name] = oos[strategy_col].rename(name)

        has_ew = any(k.startswith("EW") for k in strategy_names)
        if ew_bench is None and not has_ew:
            ew_bench = oos["EW_Bench"].rename("EW Benchmark")
        if rp_bench is None and "RP_Bench" in oos.columns:
            rp_bench = oos["RP_Bench"].rename("RP Benchmark")

        print(f"  {name}: {t_elapsed:.1f}s")

    t_total = time.perf_counter() - t_total_start

    # Save combined results
    to_concat = list(oos_returns.values())
    if ew_bench is not None:
        to_concat.append(ew_bench)
    if rp_bench is not None:
        to_concat.append(rp_bench)
    all_series = pd.concat(to_concat, axis=1, sort=True)
    all_series.to_parquet(compare_dir / "all_oos_returns.parquet")

    # Compute metrics
    metrics_rows = {}
    for label in all_series.columns:
        ret = all_series[label].dropna()
        dirname = _label_to_dirname(label)
        bt_dir = compare_dir / dirname / "backtest"
        weights = None
        holding_stats = None
        if (bt_dir / "oos_weights.parquet").exists():
            weights = pd.read_parquet(bt_dir / "oos_weights.parquet")
        if (bt_dir / "holding_stats.parquet").exists():
            holding_stats = pd.read_parquet(bt_dir / "holding_stats.parquet")
        metrics_rows[label] = performance_metrics(ret, weights=weights,
                                                   holding_stats=holding_stats)
    metrics = pd.DataFrame(metrics_rows).T
    metrics.index.name = "Strategy"
    metrics.to_parquet(compare_dir / "metrics.parquet")

    timings_df = pd.Series(timings, name="seconds")
    timings_df.to_frame().to_parquet(compare_dir / "timings.parquet")

    # Summary
    print(f"\n{'='*60}")
    print(f"All {len(strategy_names)} backtests complete in {t_total:.1f}s ({t_total/60:.1f}min)")
    print(f"GARCH cache: {len(garch_cache)} groups, "
          f"{sum(len(v) for v in garch_cache.values())} cached fits")
    print("=" * 60)

    print(f"\nPer-strategy timings:")
    for label, t in sorted(timings.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label:30s} {t:6.1f}s")
    print(f"  {'TOTAL':30s} {t_total:6.1f}s")

    print(f"\n{'='*60}")
    print("OOS PERFORMANCE METRICS")
    print("=" * 60)
    print(metrics.to_string())

    print(f"\nResults saved to {compare_dir}/")
    return compare_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Spec-driven experiment runner")
    parser.add_argument("spec", type=Path,
                        help="Path to experiment spec (YAML or JSON)")
    parser.add_argument("--force-redownload", action="store_true",
                        help="Force re-download of all market data")
    parser.add_argument("--force-backtest", action="store_true",
                        help="Force re-run of all backtests regardless of cache")
    args = parser.parse_args()

    run_experiment(args.spec, args.force_redownload,
                   args.force_backtest or args.force_redownload)


if __name__ == "__main__":
    main()
