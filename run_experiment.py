"""
Spec-driven experiment runner.

Loads an ExperimentSpec (YAML/JSON), builds a covariance estimator and a return
estimator per strategy, and runs a walk-forward backtest for each.

Usage:
    python run_experiment.py specs/example_experiment.yaml
    python run_experiment.py specs/my_experiment.yaml --force-redownload
    python run_experiment.py specs/my_experiment.yaml --force-backtest
    python run_experiment.py specs/my_experiment.yaml --update-data
"""
import argparse
import time
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from pipeline.specs import load_spec, resolve_strategy
from pipeline.returns import build_return_estimator
from pipeline.estimation import build_covariance_estimator
from pipeline.backtest import run_walk_forward
from pipeline.data import DataConfig, load_data, collect_data, update_data
from pipeline.metrics import performance_metrics


OUTPUT_DIR = Path("output")
SUPPRESS_DPP_WARNING = True
MAX_DATA_AGE_DAYS = 7
MAX_BACKTEST_AGE_DAYS = 1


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


def ensure_data(data_spec, force_redownload: bool, force_update: bool = False) -> dict:
    """Download or load data.

    ``force_redownload`` re-fetches everything; ``force_update`` runs the
    incremental update regardless of the staleness gate.
    """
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
    elif force_update:
        all_exist = all((data_dir / f).exists() for f in required)
        if not all_exist:
            print("Data not found — downloading...")
            collect_data(data_cfg, OUTPUT_DIR, verbose=True)
        else:
            print("UPDATE_DATA — incremental update...")
            update_data(data_cfg, OUTPUT_DIR, verbose=True)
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

def run_experiment(spec_path: Path, force_redownload=False, force_backtest=False,
                   update=False):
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
    data = ensure_data(spec.data, force_redownload, update)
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

        cov_estimator = build_covariance_estimator(cov_spec)

        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"Running: {name}  (ret={ret_spec.method}, window={bt_spec.window_weeks}w)")
        if hasattr(cov_estimator, "describe"):
            tqdm.write(f"  cov: {cov_spec.method} [{cov_estimator.describe()}]")
        else:
            tqdm.write(f"  cov: {cov_spec.method}")
        tqdm.write("=" * 60)

        t_start = time.perf_counter()
        ret_estimator = _build_ret_estimator(ret_spec)

        out_dir = compare_dir / _label_to_dirname(name)
        result = run_walk_forward(
            bt_spec, data, out_dir, cov_estimator, ret_estimator,
            warmup_weeks=cov_spec.exposure.burn_in,
            max_weekly_return=spec.data.max_weekly_return,
            garch_cache=garch_cache,
            suppress_dpp_warning=SUPPRESS_DPP_WARNING,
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
    print(f"GARCH cache: {len(garch_cache)} cached window fits")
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
                        help="Force re-run of all backtests regardless of cache "
                             "(does not trigger a data download)")
    parser.add_argument("--update-data", action="store_true",
                        help="Force an incremental data fetch, ignoring the "
                             f"{MAX_DATA_AGE_DAYS}-day staleness gate")
    args = parser.parse_args()

    run_experiment(args.spec, args.force_redownload,
                   args.force_backtest or args.force_redownload,
                   update=args.update_data)


if __name__ == "__main__":
    main()
