"""
Spec-driven experiment runner.

Loads an ExperimentSpec (YAML/JSON), builds a covariance estimator and a return
estimator per strategy, and runs a walk-forward backtest for each. Strategies
are independent, so they can be run across processes with ``--jobs``.

Usage:
    python run_experiment.py specs/example_experiment.yaml
    python run_experiment.py specs/my_experiment.yaml --force-redownload
    python run_experiment.py specs/my_experiment.yaml --force-backtest
    python run_experiment.py specs/my_experiment.yaml --update-data
    python run_experiment.py specs/my_experiment.yaml --jobs 4
    python run_experiment.py specs/my_experiment.yaml --no-cache
"""
import argparse
import os
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from pipeline.specs import load_spec, resolve_strategy
from pipeline.returns import build_return_estimator
from pipeline.estimation import build_covariance_estimator
from pipeline.estimation.factor_models import build_factor_model
from pipeline.backtest import run_walk_forward
from pipeline.cache import DiskCache
from pipeline.data import DataConfig, load_data, collect_data, update_data
from pipeline.evaluation import (DIRECTION_BIAS_FILE, FULL, HOLDOUT, RELATIVE_VS,
                                SELECTION, evaluate_windows, relative_groups,
                                window_filename)
from pipeline.risk_diagnostics import direction_summary
from pipeline.alpha_diagnostics import alpha_metrics_table


OUTPUT_DIR = Path("output")
CACHE_SUBDIR = Path("cache")   # relative to the output dir; one folder per kind of fit
SUPPRESS_DPP_WARNING = True
MAX_DATA_AGE_DAYS = 7
MAX_BACKTEST_AGE_DAYS = 1


def _build_ret_estimator(ret_spec):
    """Build a ReturnEstimator from a ReturnSpec."""
    params = dict(ret_spec.params)
    if "frequency" not in params and ret_spec.frequency:
        params["frequency"] = ret_spec.frequency
    return build_return_estimator(ret_spec.method, params)


def _build_alpha_factor_model(ret_spec):
    """The alpha model's own factor space, as ``(model, name)``.

    ``(None, "alpha")`` when ``returns.basis`` is unset, which leaves the return
    estimator forecasting in the risk model's factors — the historical behaviour.
    """
    if ret_spec.basis is None:
        return None, "alpha"
    return build_factor_model(ret_spec.basis.method, ret_spec.basis), ret_spec.basis.method


def _data_config(data_spec) -> DataConfig:
    return DataConfig(
        start_date=data_spec.start_date,
        use_historical_constituents=data_spec.use_historical_constituents,
        min_price=data_spec.min_price,
        max_weekly_return=data_spec.max_weekly_return,
        price_source=data_spec.price_source,
        alpaca_paper=data_spec.alpaca_paper,
    )


def _label_to_dirname(label: str) -> str:
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("/", "-").replace("=", "")
                 .replace("\u2083", "3").replace("\u03bc", "mu"))


def _compare_dir(spec, output_dir: Path) -> Path:
    """Where the per-experiment comparison outputs live."""
    compare_dir = Path(output_dir) / "backtest_compare"
    return compare_dir / spec.output_subdir if spec.output_subdir else compare_dir


# The risk table's rolling-calibration columns, in the order the summary line
# prints them. The band has to match ``risk_diagnostics.CALIBRATION_BAND``.
CALIBRATION_COLUMNS = ("Roll Bias Last", "Roll Bias Min", "Roll Bias Max",
                       "% Out [0.8,1.25]")

# The compact alpha-signal table, written beside the three metrics tables.
ALPHA_METRICS_FILE = "alpha_metrics.parquet"


def _print_calibration(risk):
    """One line per strategy: where the trailing-52-step bias stands and stood.

    Read off the risk table, so it prints on the cached path (which reloads
    ``risk_metrics.parquet`` and never sees the per-step frames) exactly as it
    does after a live run.
    """
    if risk is None or risk.empty or CALIBRATION_COLUMNS[0] not in risk.columns:
        return
    print(f"\n{'='*60}")
    print("CALIBRATION (latest rolling 52 rebalance steps; 1.0 = unbiased)")
    print("=" * 60)
    width = max(len(str(label)) for label in risk.index)
    for label, row in risk.iterrows():
        last, low, high, out = (row.get(c) for c in CALIBRATION_COLUMNS)
        print(f"  {str(label):<{width}}  last {last:5.2f}   range [{low:4.2f}, {high:4.2f}]"
              f"   {out:5.1f}% of steps outside [0.8, 1.25]")


def _print_directions(compare_dir: Path, labels):
    """One line per k-frame strategy: which frame directions carry its risk gap.

    Read back from the ``direction_bias.parquet`` the evaluation step wrote, so
    it prints on the cached path as well as after a live run. Strategies with no
    frame wrote no file and print nothing, which is every strategy by default.
    """
    lines = {}
    for label in labels:
        path = (compare_dir / _label_to_dirname(label) / "backtest"
                / DIRECTION_BIAS_FILE)
        if path.exists():
            summary = direction_summary(pd.read_parquet(path))
            if summary:
                lines[label] = summary
    if not lines:
        return
    print(f"\n{'='*60}")
    print("FRAME DIRECTIONS (share of the predicted-vs-realized variance gap)")
    print("=" * 60)
    width = max(len(str(label)) for label in lines)
    for label, summary in lines.items():
        print(f"  {str(label):<{width}}  {summary}")


# The six numbers a champion is actually picked on, and where each is read
# from: how the row did (Sharpe), whether it beat the market (IR), whether it
# beat the floor the risk model alone reaches (IR vs the first extra
# benchmark), whether its own risk forecast was honest (Vol Bias), and what it
# cost to hold (Max DD, turnover).
SIDE_BY_SIDE = (
    ("Sharpe",   "absolute", "Sharpe"),
    ("IR",       "relative", "Info Ratio"),
    ("IR/floor", "relative", None),        # filled in from the extra benchmark
    ("VolBias",  "risk",     "Vol Bias"),
    ("MaxDD",    "absolute", "Max Drawdown"),
    ("Turn",     "absolute", "Avg Turnover"),
)
WINDOW_HEADS = {SELECTION: "sel", HOLDOUT: "hold"}


def _floor_benchmark(relative) -> str:
    """The first extra benchmark's name, or "" when the spec named none.

    That is the minimum-variance floor in every spec that sets one, and the
    column the re-selection criteria rank on.
    """
    _, groups = relative_groups(relative)
    return next(iter(groups), "")


def _window_summary(tables, floor: str):
    """One window's six side-by-side columns, indexed by strategy in the ranked order.

    The three tables do not share an index — the benchmark has no relative row,
    and only strategies with risk diagnostics have a risk row — so the columns
    are reindexed onto the absolute table's rather than left to pandas, which
    would align them on a *sorted* union and quietly throw the ranking away.
    """
    absolute, relative, risk = tables
    sources = {"absolute": absolute, "relative": relative,
               "risk": risk if risk is not None else pd.DataFrame()}
    columns = {}
    for label, source, column in SIDE_BY_SIDE:
        if column is None:
            column = f"Info Ratio{RELATIVE_VS}{floor}" if floor else None
        frame = sources[source]
        if column is not None and column in frame.columns:
            columns[label] = frame[column].reindex(absolute.index)
    return pd.DataFrame(columns, index=absolute.index)


def _print_windows(windows: dict):
    """Selection beside holdout, one row per strategy, in the ranked order.

    Printed only when the spec set ``evaluation.holdout_start``. The rows are
    ranked on the selection window alone — the holdout columns are here to be
    read *after* a row has been chosen, never to choose it.
    """
    if SELECTION not in windows or HOLDOUT not in windows:
        return
    floor = _floor_benchmark(windows[SELECTION][1])
    by_window = {head: _window_summary(windows[window], floor)
                 for window, head in WINDOW_HEADS.items()}
    metrics = list(next(iter(by_window.values())).columns)
    table = pd.concat(by_window, axis=1).swaplevel(0, 1, axis=1)
    table = table[[(metric, head) for metric in metrics
                   for head in WINDOW_HEADS.values()]]

    print(f"\n{'='*60}")
    print("SELECTION vs HOLDOUT (ranked on the selection window only)")
    if floor:
        print(f"IR is vs the primary benchmark, IR/floor vs {floor}")
    print("=" * 60)
    print(table.to_string())


def _print_alpha(compare_dir: Path):
    """One line per strategy: does the alpha signal rank anything, and does it survive.

    Read back from the ``alpha_metrics.parquet`` the evaluation step wrote, so
    it prints on the cached path as well as after a live run. ``IC`` is the
    mean rank correlation of mu with the next holding period's returns, ``t``
    its Newey-West t-statistic, and ``TC`` the mean transfer coefficient — how
    much of mu the optimizer's book actually expresses. Strategies with no
    signal files (an older run, or a ``risk_only`` row) are absent from the
    file and print nothing. The full set of tables is
    ``scripts/alpha_signal.py``.
    """
    path = compare_dir / ALPHA_METRICS_FILE if compare_dir is not None else None
    if path is None or not path.exists():
        return
    table = pd.read_parquet(path)
    if table.empty:
        return
    print(f"\n{'='*60}")
    print("ALPHA SIGNAL (IC of mu, its t-stat, and what reaches the book)")
    print("=" * 60)
    width = max(len(str(label)) for label in table.index)
    for label, row in table.iterrows():
        print(f"  {str(label):<{width}}  IC {row['IC']:+.4f}  "
              f"ICIR {row['ICIR']:+.3f}  t {row['t-stat']:+5.2f}  "
              f"TC {row['TC']:.3f}  factor corr {row['Factor Corr']:+.4f}")


def _print_metrics(windows: dict, compare_dir: Path = None):
    """Print the absolute table, then one benchmark-relative table per benchmark,
    then the risk one — all on the full sample — and the selection/holdout block.

    The full-sample tables stay the headline even when a holdout is set: they
    are the whole record of what each row did. What the holdout changes is the
    *order* (it is the selection window's) and the block underneath.
    """
    absolute, relative, risk = windows[FULL]
    print(f"\n{'='*60}")
    print("OOS PERFORMANCE METRICS")
    print("=" * 60)
    print(absolute.to_string())

    if relative is not None and not relative.empty:
        # One table per benchmark: the primary one first, then an extra
        # benchmark's group. Side by side they would be 20+ columns wide.
        primary, extra_groups = relative_groups(relative)
        benchmark = primary["Benchmark"].iloc[0]
        print(f"\n{'='*60}")
        print(f"RELATIVE TO {benchmark}")
        print("=" * 60)
        print(primary.drop(columns="Benchmark").to_string())
        for extra_benchmark, group in extra_groups.items():
            print(f"\n{'='*60}")
            print(f"RELATIVE TO {extra_benchmark}")
            print("=" * 60)
            print(group.to_string())

    if risk is not None and not risk.empty:
        print(f"\n{'='*60}")
        print("RISK FORECAST (Sigma_t vs the first held week; bias 1.0 = unbiased)")
        print("=" * 60)
        print(risk.to_string())
        _print_calibration(risk)
        if compare_dir is not None:
            _print_directions(compare_dir, risk.index)

    _print_alpha(compare_dir)
    _print_windows(windows)


def _rolling_paths(compare_dir: Path, labels) -> dict:
    """Where each strategy's augmented risk diagnostics go.

    ``risk_diagnostics_rolling.parquet`` sits next to the frame the backtest
    wrote, which is left untouched — the regression gate freezes that one.
    """
    return {label: compare_dir / _label_to_dirname(label) / "backtest"
                   / "risk_diagnostics_rolling.parquet"
            for label in labels
            if (compare_dir / _label_to_dirname(label) / "backtest").is_dir()}


def _backtest_frames(compare_dir: Path, labels):
    """Per-strategy weights, holding stats and risk diagnostics, keyed by label.

    Frames a strategy did not write (benchmark columns write none at all) are
    simply absent from the dicts.
    """
    weights, holding_stats, risk_diag = {}, {}, {}
    for label in labels:
        bt_dir = compare_dir / _label_to_dirname(label) / "backtest"
        if (bt_dir / "oos_weights.parquet").exists():
            weights[label] = pd.read_parquet(bt_dir / "oos_weights.parquet")
        if (bt_dir / "holding_stats.parquet").exists():
            holding_stats[label] = pd.read_parquet(bt_dir / "holding_stats.parquet")
        if (bt_dir / "risk_diagnostics.parquet").exists():
            risk_diag[label] = pd.read_parquet(bt_dir / "risk_diagnostics.parquet")
    return weights, holding_stats, risk_diag


def _rebalance_freqs(spec, strategy_names) -> dict:
    """Each strategy's resolved ``backtest.rebalance_freq``.

    The risk diagnostics need it to know how long the weights behind one
    prediction were held.
    """
    return {name: resolve_strategy(spec, name)[2].rebalance_freq
            for name in strategy_names}


def _evaluate_and_save(spec, strategy_names, all_series, data, compare_dir: Path) -> dict:
    """Score ``all_series`` and write the three tables into ``compare_dir``.

    Absolute (``performance_metrics`` plus ``Excess Sharpe``), benchmark-relative,
    and the risk-forecast table built from the per-step risk diagnostics.

    Both paths through ``run_experiment`` call this, the cached one included:
    scoring is seconds of work on top of hours of backtesting, and everything it
    reads — the spec's ``evaluation:`` block, the saved weights, the per-step
    risk diagnostics — is on disk either way. That is what lets an
    evaluation-only change (another ``extra_benchmarks`` entry, a different
    ``rank_by``, a ``holdout_start``) take effect without re-running the
    backtests it does not touch.

    Returns ``{window: (absolute, relative, risk)}``. A spec with no
    ``evaluation.holdout_start`` has the single ``FULL`` window and writes the
    same three files it always did; with one, the selection and holdout tables
    are written beside them under their own suffixes.
    """
    weights, holding_stats, risk_diag = _backtest_frames(compare_dir, all_series.columns)
    windows = evaluate_windows(
        all_series, spec.evaluation, data,
        weights_by_strategy=weights,
        holding_stats_by_strategy=holding_stats,
        risk_diag_by_strategy=risk_diag,
        rebalance_freq_by_strategy=_rebalance_freqs(spec, strategy_names),
        rolling_paths=_rolling_paths(compare_dir, all_series.columns))
    for window, (metrics, relative, risk) in windows.items():
        metrics.to_parquet(compare_dir / window_filename("metrics", window))
        relative.to_parquet(compare_dir / window_filename("relative_metrics", window))
        risk.to_parquet(compare_dir / window_filename("risk_metrics", window))

    _save_alpha_metrics(spec, strategy_names, all_series.columns, data, compare_dir)
    return windows


def _save_alpha_metrics(spec, strategy_names, labels, data, compare_dir: Path):
    """Write ``alpha_metrics.parquet``: IC, ICIR, t-stat and TC per strategy.

    Scored from the per-step signal files the backtest wrote, so it runs here
    with the rest of the evaluation rather than in the backtest — and, like the
    rest of the evaluation, on the cached path too. A strategy that wrote no
    ``mu.parquet`` (a run from before those files existed) is left out, and an
    experiment where none did writes no file at all, which is what makes the
    printed block appear only when there is something to print.

    Full-sample only, at each strategy's own holding horizon: the per-window
    and per-regime cuts are ``scripts/alpha_signal.py``, which is where the
    bootstrap standard errors live too.
    """
    bt_dirs = {label: compare_dir / _label_to_dirname(label) / "backtest"
               for label in labels
               if (compare_dir / _label_to_dirname(label) / "backtest").is_dir()}
    if not bt_dirs or "weekly_ret" not in (data or {}):
        return
    table = alpha_metrics_table(bt_dirs, data["weekly_ret"],
                                _rebalance_freqs(spec, strategy_names))
    if not table.empty:
        table.to_parquet(compare_dir / ALPHA_METRICS_FILE)


# ---------------------------------------------------------------------------
# Data management
# ---------------------------------------------------------------------------

def ensure_data(data_spec, force_redownload: bool, force_update: bool = False,
                output_dir: Path = OUTPUT_DIR) -> dict:
    """Download or load data.

    ``force_redownload`` re-fetches everything; ``force_update`` runs the
    incremental update regardless of the staleness gate. Always called by the
    parent process, never by a worker — workers only ever read the parquet.
    """
    output_dir = Path(output_dir)
    data_cfg = _data_config(data_spec)
    data_dir = output_dir / "data"
    required = ["prices.parquet", "returns_weekly.parquet",
                "returns_daily.parquet", "macro.parquet"]

    if force_redownload:
        print("FORCE_REDOWNLOAD — re-downloading all data...")
        collect_data(data_cfg, output_dir, verbose=True)
    elif force_update:
        all_exist = all((data_dir / f).exists() for f in required)
        if not all_exist:
            print("Data not found — downloading...")
            collect_data(data_cfg, output_dir, verbose=True)
        else:
            print("UPDATE_DATA — incremental update...")
            update_data(data_cfg, output_dir, verbose=True)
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
            collect_data(data_cfg, output_dir, verbose=True)
        elif stale:
            print(f"Data stale ({age_days:.1f}d old) — incremental update...")
            update_data(data_cfg, output_dir, verbose=True)
        else:
            print(f"Data cached ({age_days:.1f}d old) — skipping download.")

    return load_data(output_dir, data_cfg)


# ---------------------------------------------------------------------------
# One strategy — the unit of work, sequential and parallel alike
# ---------------------------------------------------------------------------

def run_strategy(spec_path, strategy_name: str, output_dir: Path, flags: dict,
                 data: dict = None) -> dict:
    """Run one strategy's walk-forward backtest; return only its return series.

    Self-contained so that it can run in a joblib worker process: it reloads the
    spec and the parquet data itself. The sequential path hands its already
    loaded ``data`` dict in — in a worker ``data`` is None and the few seconds of
    parquet reading are paid per process, which is much cheaper than pickling a
    multi-hundred-megabyte data dict across the process boundary.

    The per-strategy parquets are written by ``run_walk_forward``; what comes
    back here is only what the parent needs to assemble the summary files.

    ``flags`` carries: ``cache_dir`` (Path or None), ``garch_jobs`` (int),
    ``verbose`` (bool).
    """
    output_dir = Path(output_dir)
    spec = load_spec(spec_path)
    if not spec.strategies:
        spec.strategies = {"Baseline": {}}
    cov_spec, ret_spec, bt_spec = resolve_strategy(spec, strategy_name)

    if data is None:
        data = load_data(output_dir, _data_config(spec.data))

    # Nested parallelism: GarchIdioVar fits assets in parallel too. When the
    # runner is already spreading strategies over processes, each strategy gets
    # its fair share of the cores instead of all of them asking for all cores.
    # Only the GARCH estimator takes the knob — handing it to one that does not
    # would trip the dropped-kwarg warning in ``instantiate``.
    if cov_spec.idiosyncratic.method == "garch":
        cov_spec = replace(cov_spec,
                           idiosyncratic=replace(cov_spec.idiosyncratic,
                                                 n_jobs=flags["garch_jobs"]))
    cov_estimator = build_covariance_estimator(cov_spec)
    ret_estimator = _build_ret_estimator(ret_spec)
    alpha_factor_model, alpha_basis_name = _build_alpha_factor_model(ret_spec)

    # Each process opens its own handle on the shared on-disk cache. It holds
    # every expensive fit — GARCH parameters per window, characteristic panels
    # per date — each kind in its own subdirectory (see ``pipeline/cache.py``).
    cache = DiskCache(flags["cache_dir"]) if flags["cache_dir"] else None

    verbose = flags["verbose"]
    if verbose:
        tqdm.write(f"\n{'='*60}")
        basis_note = "" if ret_spec.basis is None else f", basis={ret_spec.basis.method}"
        tqdm.write(f"Running: {strategy_name}  "
                   f"(ret={ret_spec.method}{basis_note}, window={bt_spec.window_weeks}w)")
        if hasattr(cov_estimator, "describe"):
            tqdm.write(f"  cov: {cov_spec.method} [{cov_estimator.describe()}]")
        else:
            tqdm.write(f"  cov: {cov_spec.method}")
        tqdm.write("=" * 60)

    t_start = time.perf_counter()
    result = run_walk_forward(
        bt_spec, data, _compare_dir(spec, output_dir) / _label_to_dirname(strategy_name),
        cov_estimator, ret_estimator,
        alpha_factor_model=alpha_factor_model,
        alpha_basis_name=alpha_basis_name,
        warmup_weeks=bt_spec.warmup_weeks,
        max_weekly_return=spec.data.max_weekly_return,
        cache=cache,
        suppress_dpp_warning=SUPPRESS_DPP_WARNING,
        label=strategy_name,
        verbose=verbose,
    )
    elapsed = time.perf_counter() - t_start

    oos = result["oos_returns"]
    strategy_col = [c for c in oos.columns
                    if c not in ("EW_Bench", "RP_Bench", "Smoothed_OOS")][0]
    return {
        "name": strategy_name,
        "returns": oos[strategy_col].rename(strategy_name),
        "ew_bench": oos["EW_Bench"].rename("EW Benchmark"),
        "rp_bench": (oos["RP_Bench"].rename("RP Benchmark")
                     if "RP_Bench" in oos.columns else None),
        "elapsed": elapsed,
        "n_solver_fallbacks": result["n_solver_fallbacks"],
    }


def run_strategies(spec_path, strategy_names, output_dir: Path, flags: dict,
                   data: dict, jobs: int) -> list:
    """Run every strategy, sequentially or across ``jobs`` processes.

    Results come back in ``strategy_names`` order either way, so the assembled
    summary files do not depend on the number of jobs.
    """
    if jobs <= 1:
        results = []
        for name in tqdm(strategy_names, desc="Strategies", unit="strat"):
            result = run_strategy(spec_path, name, output_dir, flags, data=data)
            print(f"  {result['name']}: {result['elapsed']:.1f}s")
            results.append(result)
        return results

    # Parallel: no nested progress bars, one line per strategy as it finishes.
    # Workers reload the data themselves (data=None) rather than being sent it.
    finished = Parallel(n_jobs=jobs, backend="loky", return_as="generator")(
        delayed(run_strategy)(spec_path, name, output_dir, flags)
        for name in strategy_names
    )
    results = []
    for result in finished:
        print(f"  {result['name']}: {result['elapsed']:.1f}s", flush=True)
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_experiment(spec_path: Path, force_redownload=False, force_backtest=False,
                   update=False, jobs: int = 1, use_cache: bool = True,
                   output_dir: Path = OUTPUT_DIR):
    """Load experiment spec, run all strategies, return the comparison directory."""
    output_dir = Path(output_dir)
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

    # Data — downloaded/updated once here, never inside a worker.
    data = ensure_data(spec.data, force_redownload, update, output_dir=output_dir)
    print(f"\nUniverse: {len(data['universe'])} tickers, "
          f"{data['weekly_ret'].index[0].date()} -> {data['weekly_ret'].index[-1].date()}")

    compare_dir = _compare_dir(spec, output_dir)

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
            all_series_path = compare_dir / "all_oos_returns.parquet"
            if all_series_path.exists():
                # Re-score the cached returns rather than reprint the saved
                # tables, so the spec's evaluation block is honoured here too.
                windows = _evaluate_and_save(
                    spec, strategy_names, pd.read_parquet(all_series_path), data,
                    compare_dir)
            else:
                # Backtests from before the combined series was saved. Only the
                # full-sample tables were ever written, so that is the one
                # window there is to print.
                metrics = pd.read_parquet(compare_dir / "metrics.parquet")
                relative_path = compare_dir / "relative_metrics.parquet"
                relative = (pd.read_parquet(relative_path)
                            if relative_path.exists() else None)
                risk_path = compare_dir / "risk_metrics.parquet"
                risk = pd.read_parquet(risk_path) if risk_path.exists() else None
                windows = {FULL: (metrics, relative, risk)}
            _print_metrics(windows, compare_dir)
            return compare_dir

    # Run backtests
    cache_dir = output_dir / CACHE_SUBDIR if use_cache else None
    flags = {
        "cache_dir": cache_dir,
        # One strategy per process still leaves the GARCH fits all the cores.
        "garch_jobs": -1 if jobs <= 1 else max(1, (os.cpu_count() or 1) // jobs),
        "verbose": jobs <= 1,
    }
    print(f"\nRunning {len(strategy_names)} strategy backtests"
          f"{f' across {jobs} processes' if jobs > 1 else ''}...")

    t_total_start = time.perf_counter()
    results = run_strategies(spec_path, strategy_names, output_dir, flags, data, jobs)
    t_total = time.perf_counter() - t_total_start

    # Collect the return series in strategy order
    oos_returns = {}
    ew_bench = None
    rp_bench = None
    timings = {}
    fallbacks = {}
    has_ew = any(k.startswith("EW") for k in strategy_names)
    for result in results:
        oos_returns[result["name"]] = result["returns"]
        timings[result["name"]] = result["elapsed"]
        fallbacks[result["name"]] = result.get("n_solver_fallbacks", 0)
        if ew_bench is None and not has_ew:
            ew_bench = result["ew_bench"]
        if rp_bench is None and result["rp_bench"] is not None:
            rp_bench = result["rp_bench"]

    # Save combined results
    to_concat = list(oos_returns.values())
    if ew_bench is not None:
        to_concat.append(ew_bench)
    if rp_bench is not None:
        to_concat.append(rp_bench)
    all_series = pd.concat(to_concat, axis=1, sort=True)
    all_series.to_parquet(compare_dir / "all_oos_returns.parquet")

    windows = _evaluate_and_save(spec, strategy_names, all_series, data, compare_dir)

    timings_df = pd.Series(timings, name="seconds")
    timings_df.to_frame().to_parquet(compare_dir / "timings.parquet")

    # Summary
    print(f"\n{'='*60}")
    print(f"All {len(strategy_names)} backtests complete in {t_total:.1f}s ({t_total/60:.1f}min)")
    if cache_dir is not None:
        print(f"Fit cache: {len(DiskCache(cache_dir))} entries in {cache_dir}")
    else:
        print("Fit cache: disabled (--no-cache)")
    print("=" * 60)

    print(f"\nPer-strategy timings:")
    for label, t in sorted(timings.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label:30s} {t:6.1f}s")
    print(f"  {'TOTAL':30s} {t_total:6.1f}s")

    # A strategy whose optimizer never solved would otherwise look like any
    # other row in the metrics table, so say so here.
    failed = {label: n for label, n in fallbacks.items() if n}
    if failed:
        print(f"\n{'='*60}")
        print("SOLVER FALLBACKS (steps that kept the previous weights)")
        print("=" * 60)
        for label, n in sorted(failed.items(), key=lambda x: -x[1]):
            print(f"  {label:30s} {n:5d} steps")
    else:
        print("\nSolver fallbacks: none.")

    _print_metrics(windows, compare_dir)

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
    parser.add_argument("--jobs", type=int, default=1,
                        help="Run this many strategies in parallel processes "
                             "(default 1 = sequential)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Do not read or write the on-disk fit cache "
                             f"({OUTPUT_DIR / CACHE_SUBDIR}): the GARCH fits and "
                             "the characteristic panels are recomputed in-process")
    args = parser.parse_args()

    run_experiment(args.spec, args.force_redownload,
                   args.force_backtest or args.force_redownload,
                   update=args.update_data, jobs=args.jobs,
                   use_cache=not args.no_cache)


if __name__ == "__main__":
    main()
