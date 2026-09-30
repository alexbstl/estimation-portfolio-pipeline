"""
Spec-driven experiment runner.

Loads an ExperimentSpec (YAML/JSON), builds a covariance estimator and a return
estimator per strategy, and runs a walk-forward backtest for each. Strategies
are independent, so they can be run across processes with ``--jobs``.

Usage:
    python run_experiment.py specs/champions.yaml
    python run_experiment.py specs/my_experiment.yaml --force-redownload
    python run_experiment.py specs/my_experiment.yaml --force-backtest
    python run_experiment.py specs/my_experiment.yaml --update-data
    python run_experiment.py specs/my_experiment.yaml --jobs 4
    python run_experiment.py specs/my_experiment.yaml --no-cache

A strategy whose saved ``backtest/manifest.json`` matches the current spec,
code, input data and numerical package versions is reused rather than rerun
(``pipeline/run_manifest.py``); ``--force-backtest`` reruns everything, and
``--reuse-across-environments`` reuses a row whose only difference is the
package versions, saying which.
"""
import argparse
import os
import shutil
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from pipeline.specs import load_spec, resolve_strategy
from pipeline.returns import build_return_estimator
from pipeline.estimation import build_covariance_estimator
from pipeline.estimation.factor_models import build_factor_model
from pipeline.backtest import NET_SUFFIX, run_walk_forward
from pipeline.data import DataConfig, load_data, collect_data, update_data
from pipeline.evaluation import (FULL, HOLDOUT, RELATIVE_VS, SELECTION,
                                 evaluate_windows, relative_groups, window_filename)
from pipeline.alpha_diagnostics import alpha_metrics_table
from pipeline import run_manifest


OUTPUT_DIR = Path("output")
CACHE_SUBDIR = Path("cache")   # relative to the output dir; one folder per kind of fit
SUPPRESS_DPP_WARNING = True
MAX_DATA_AGE_DAYS = 7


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
        max_weekly_return=data_spec.max_weekly_return,
        min_day_coverage=data_spec.min_day_coverage,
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


def _backtest_dir(compare_dir: Path, strategy_name: str) -> Path:
    """Where one strategy's backtest outputs and its manifest live."""
    return Path(compare_dir) / _label_to_dirname(strategy_name) / "backtest"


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


# The numbers a champion is actually picked on, and where each is read
# from: how the row did (Sharpe), whether it beat the market (IR), whether it
# beat the floor the risk model alone reaches (IR vs the first extra
# benchmark), whether its own risk forecast was honest (Vol Bias), and what it
# cost to hold (Max DD, turnover, and the part of it no solve chose).
SIDE_BY_SIDE = (
    ("Sharpe",   "absolute", "Sharpe"),
    ("Gross",    "absolute", "Gross Sharpe"),
    ("BE bps",   "absolute", "Break-even bps"),
    ("IR",       "relative", "Info Ratio"),
    ("IR/floor", "relative", None),        # filled in from the extra benchmark
    ("VolBias",  "risk",     "Vol Bias"),
    ("MaxDD",    "absolute", "Max Drawdown"),
    ("Turn",     "absolute", "Avg Turnover"),
    ("Forced",   "absolute", "Forced Turnover"),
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
    """One window's side-by-side columns, indexed by strategy in the ranked order.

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

    _print_alpha(compare_dir)
    _print_windows(windows)


def _rolling_paths(compare_dir: Path, labels) -> dict:
    """Where each strategy's augmented risk diagnostics go.

    ``risk_diagnostics_rolling.parquet`` is derived by the evaluation, so it
    sits in the strategy directory beside ``backtest/`` rather than in it:
    ``backtest/`` holds one run's outputs and nothing else
    (``pipeline/run_manifest.py``).
    """
    return {label: compare_dir / _label_to_dirname(label) / "risk_diagnostics_rolling.parquet"
            for label in labels
            if (compare_dir / _label_to_dirname(label)).is_dir()}


# The backtest outputs the evaluation scores, in ``_backtest_frames``'s order.
BACKTEST_FRAMES = ("oos_weights.parquet", "pre_trade_weights.parquet",
                   "trades.parquet", "holding_stats.parquet",
                   "risk_diagnostics.parquet", "costs.parquet")


def _backtest_frames(compare_dir: Path, labels):
    """Per-strategy weights, pre-trade weights, trades, holding stats and risk diagnostics.

    Each is a dict keyed by label, and holds only files the strategy's
    manifest lists (``run_manifest.manifest_outputs``) — never whatever
    happens to be on disk. Frames a strategy's run did not write (benchmark
    columns write none at all; an equal-weight row has no risk diagnostics)
    are simply absent from the dicts.
    """
    frames = {name: {} for name in BACKTEST_FRAMES}
    for label in labels:
        outputs = run_manifest.manifest_outputs(_backtest_dir(compare_dir, label))
        for name in BACKTEST_FRAMES:
            if name in outputs:
                frames[name][label] = pd.read_parquet(outputs[name])
    return tuple(frames.values())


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

    It runs on every call of ``run_experiment``, reused strategies included:
    scoring is seconds of work on top of hours of backtesting, and everything it
    reads — the spec's ``evaluation:`` block, the saved weights, the per-step
    risk diagnostics — is on disk either way. The evaluation block is not part
    of a run's identity (``pipeline/run_manifest.py``), which is what lets an
    evaluation-only change (another ``extra_benchmarks`` entry, a different
    ``rank_by``, a ``holdout_start``) take effect without re-running the
    backtests it does not touch.

    Returns ``{window: (absolute, relative, risk)}``. A spec with no
    ``evaluation.holdout_start`` has the single ``FULL`` window and writes the
    same three files it always did; with one, the selection and holdout tables
    are written beside them under their own suffixes.
    """
    weights, pre_trade, trades, holding_stats, risk_diag, costs = _backtest_frames(
        compare_dir, all_series.columns)
    # The rolling frames are rewritten from this run's diagnostics; one left
    # by an earlier run of a row that now has none must not outlive it.
    rolling_paths = _rolling_paths(compare_dir, all_series.columns)
    for label, path in rolling_paths.items():
        if label not in risk_diag:
            path.unlink(missing_ok=True)
    windows = evaluate_windows(
        all_series, spec.evaluation,
        {**data, "availability_lag": spec.data.availability_lag},
        weights_by_strategy=weights,
        pre_trade_by_strategy=pre_trade,
        trades_by_strategy=trades,
        holding_stats_by_strategy=holding_stats,
        risk_diag_by_strategy=risk_diag,
        rebalance_freq_by_strategy=_rebalance_freqs(spec, strategy_names),
        rolling_paths=rolling_paths,
        costs_by_strategy=costs)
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
    path = compare_dir / ALPHA_METRICS_FILE
    bt_dirs = {label: _backtest_dir(compare_dir, label) for label in labels
               if run_manifest.manifest_outputs(_backtest_dir(compare_dir, label))}
    if not bt_dirs or "weekly_ret" not in (data or {}):
        return
    table = alpha_metrics_table(bt_dirs, data["weekly_ret"],
                                _rebalance_freqs(spec, strategy_names))
    if not table.empty:
        table.to_parquet(path)
    elif path.exists():
        # No row has a signal any more (e.g. the spec's alpha rows were
        # removed): drop the previous run's file so it is not printed as this
        # run's.
        path.unlink()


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
    ``verbose`` (bool) and optionally ``command`` (the command line, for the
    manifest — a worker's own ``sys.argv`` is the pool's, not the user's).

    The run writes into a clean staging directory beside ``backtest/``, its
    manifest last, and only a finished run replaces ``backtest/``
    (``run_manifest.staging_dir`` / ``publish``). So ``backtest/`` always
    holds one complete run's files and nothing else, and a run that fails
    leaves the previous one exactly as it was.
    """
    output_dir = Path(output_dir)
    spec = load_spec(spec_path)
    if not spec.strategies:
        spec.strategies = {"Baseline": {}}
    cov_spec, ret_spec, bt_spec = resolve_strategy(spec, strategy_name)

    if data is None:
        data = load_data(output_dir, _data_config(spec.data))
    identity = run_manifest.run_identity(cov_spec, ret_spec, bt_spec, spec.data, data)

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
    # per date — each kind in its own subdirectory, under a namespace hashed
    # from the code and packages that kind is fitted by, so a fit made by
    # other code is never read back (see ``pipeline/cache.py``).
    cache = run_manifest.fit_cache(flags["cache_dir"]) if flags["cache_dir"] else None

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

    bt_dir = _backtest_dir(_compare_dir(spec, output_dir), strategy_name)
    staged = run_manifest.staging_dir(bt_dir)
    started = datetime.now()
    t_start = time.perf_counter()
    try:
        result = run_walk_forward(
            bt_spec, data, staged,
            cov_estimator, ret_estimator,
            alpha_factor_model=alpha_factor_model,
            alpha_basis_name=alpha_basis_name,
            warmup_weeks=bt_spec.warmup_weeks,
            max_weekly_return=spec.data.max_weekly_return,
            availability_lag=spec.data.availability_lag,
            cache=cache,
            suppress_dpp_warning=SUPPRESS_DPP_WARNING,
            label=strategy_name,
            verbose=verbose,
        )
        elapsed = time.perf_counter() - t_start
        run_manifest.write_manifest(
            staged / bt_dir.name, identity, started=started, finished=datetime.now(),
            command=flags.get("command", ""), panel_end=data["weekly_ret"].index[-1],
            n_solver_fallbacks=result["n_solver_fallbacks"])
        run_manifest.publish(staged, bt_dir)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    return _strategy_result(strategy_name, result["oos_returns"], elapsed,
                            result["n_solver_fallbacks"])


def _strategy_result(strategy_name: str, oos: pd.DataFrame, elapsed: float,
                     n_solver_fallbacks: int) -> dict:
    """What the parent needs from one strategy, from its ``oos_returns`` frame.

    Shared by a fresh run and a reused one, so the summary files cannot tell
    them apart. ``returns`` is the strategy's net-of-costs column
    (``<label>_NET``), which is what the evaluation scores; a run saved before
    costs existed has only the gross one (``<label>_OOS``) and is scored on it.
    """
    strategy_cols = [c for c in oos.columns
                     if c not in ("EW_Bench", "RP_Bench", "Smoothed_OOS")]
    net_cols = [c for c in strategy_cols if str(c).endswith(NET_SUFFIX)]
    strategy_col = net_cols[0] if net_cols else strategy_cols[0]
    return {
        "name": strategy_name,
        "returns": oos[strategy_col].rename(strategy_name),
        "ew_bench": oos["EW_Bench"].rename("EW Benchmark"),
        "rp_bench": (oos["RP_Bench"].rename("RP Benchmark")
                     if "RP_Bench" in oos.columns else None),
        "elapsed": elapsed,
        "n_solver_fallbacks": n_solver_fallbacks,
    }


def _reused_result(strategy_name: str, bt_dir: Path) -> dict:
    """A reused strategy's result, read back from its saved output and manifest.

    ``elapsed`` is the runtime the manifest recorded, so ``timings.parquet``
    keeps describing what each saved output cost to compute.
    """
    manifest = run_manifest.read_manifest(bt_dir)
    oos = pd.read_parquet(bt_dir / "oos_returns.parquet")
    return _strategy_result(strategy_name, oos, manifest.get("runtime_seconds", 0.0),
                            manifest.get("n_solver_fallbacks", 0))


def plan_strategies(spec, strategy_names, data, compare_dir: Path,
                    force_backtest: bool,
                    across_environments: bool = False) -> tuple[list, list]:
    """Split the strategies into ``(to_run, to_reuse)`` and say why for each.

    Without ``--force-backtest`` a strategy's saved output is reused only when
    its manifest matches the current spec, code, inputs and numerical package
    versions (``run_manifest.reuse_decision``); ``across_environments`` lets
    the package versions differ, and the line says which do. Prints one line
    per strategy.
    """
    to_run, to_reuse = [], []
    if force_backtest:
        print("\nAll strategies rerun: --force-backtest")
        return list(strategy_names), []
    inputs = run_manifest.input_digests(data)
    code = run_manifest.code_identity()
    print("\nReuse check (spec, code, inputs and environment against each saved manifest):")
    width = max(len(name) for name in strategy_names)
    for name in strategy_names:
        cov, ret, bt = resolve_strategy(spec, name)
        identity = run_manifest.run_identity(cov, ret, bt, spec.data, data,
                                             inputs=inputs, code=code)
        reuse, why = run_manifest.reuse_decision(_backtest_dir(compare_dir, name), identity,
                                                 across_environments=across_environments)
        print(f"  {name:<{width}}  {'reused' if reuse else 'rerun '}  {why}")
        (to_reuse if reuse else to_run).append(name)
    return to_run, to_reuse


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
                   output_dir: Path = OUTPUT_DIR, reuse_across_environments=False):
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
    if data.get("incomplete_week") is not None:
        print(f"  The week of {data['incomplete_week'].date()} is unfinished (prices end "
              f"{data['daily_ret'].index[-1].date()}): left out of every weekly panel.")

    compare_dir = _compare_dir(spec, output_dir)
    to_run, to_reuse = plan_strategies(spec, strategy_names, data, compare_dir,
                                       force_backtest, reuse_across_environments)

    # Run backtests
    cache_dir = output_dir / CACHE_SUBDIR if use_cache else None
    flags = {
        "cache_dir": cache_dir,
        # One strategy per process still leaves the GARCH fits all the cores.
        "garch_jobs": -1 if jobs <= 1 else max(1, (os.cpu_count() or 1) // jobs),
        "verbose": jobs <= 1,
        "command": " ".join(sys.argv),
    }
    t_total_start = time.perf_counter()
    fresh = {}
    if to_run:
        print(f"\nRunning {len(to_run)} strategy backtests"
              f"{f' across {jobs} processes' if jobs > 1 else ''}...")
        fresh = {result["name"]: result for result in
                 run_strategies(spec_path, to_run, output_dir, flags, data, jobs)}
    t_total = time.perf_counter() - t_total_start
    results = [fresh[name] if name in fresh
               else _reused_result(name, _backtest_dir(compare_dir, name))
               for name in strategy_names]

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
    print(f"{len(to_run)} backtests run in {t_total:.1f}s ({t_total/60:.1f}min), "
          f"{len(to_reuse)} reused")
    if cache_dir is not None:
        print(f"Fit cache: {len(run_manifest.fit_cache(cache_dir))} entries in "
              f"{cache_dir} (current namespaces)")
    else:
        print("Fit cache: disabled (--no-cache)")
    print("=" * 60)

    print(f"\nPer-strategy timings (a reused row shows its recorded runtime):")
    for label, t in sorted(timings.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label:30s} {t:6.1f}s{'' if label in fresh else '  (reused)'}")
    print(f"  {'TOTAL this run':30s} {t_total:6.1f}s")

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
                        help="Re-run every backtest even when its saved manifest "
                             "matches (does not trigger a data download)")
    parser.add_argument("--update-data", action="store_true",
                        help="Force an incremental data fetch, ignoring the "
                             f"{MAX_DATA_AGE_DAYS}-day staleness gate")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Run this many strategies in parallel processes "
                             "(default 1 = sequential)")
    parser.add_argument("--reuse-across-environments", action="store_true",
                        help="Reuse a saved backtest whose only difference is the "
                             "numerical package versions (numpy, cvxpy, the solvers, "
                             "...); each such row prints the versions that differ")
    parser.add_argument("--no-cache", action="store_true",
                        help="Do not read or write the on-disk fit cache "
                             f"({OUTPUT_DIR / CACHE_SUBDIR}): the GARCH fits and "
                             "the characteristic panels are recomputed in-process")
    args = parser.parse_args()

    run_experiment(args.spec, args.force_redownload,
                   args.force_backtest or args.force_redownload,
                   update=args.update_data, jobs=args.jobs,
                   use_cache=not args.no_cache,
                   reuse_across_environments=args.reuse_across_environments)


if __name__ == "__main__":
    main()
