"""
Benchmark-relative evaluation of the finished OOS return series.

``performance_metrics`` scores a return series on its own. This module scores it
against something: a benchmark ETF (SPY/QQQ, from ``benchmark_returns_weekly.parquet``),
one of the backtest's own benchmarks (equal weight, risk parity), or another
strategy in the same experiment.

What it computes:

  * ``risk_free_weekly``  — an annualised percent yield from the macro frame
    (``treasury_3m`` by default) turned into a weekly return series on W-FRI.
  * ``benchmark_series``  — resolves the spec's ``benchmark:`` name (and each
    ``extra_benchmarks:`` name) to a series.
  * ``relative_metrics``  — active return, tracking error, information ratio,
    beta/alpha, correlation, up/down capture, active hit rate and relative
    drawdown, all on the dates the two series share.
  * ``evaluate``          — the three tables ``run_experiment.py`` saves and
    prints: the absolute table (``performance_metrics`` on the *net* series,
    plus ``Excess Sharpe`` and the cost columns, ``cost_columns``),
    the relative table, and the risk-forecast table
    (``pipeline/risk_diagnostics.py`` applied to each strategy's per-step
    predictions), all ordered by ``EvaluationSpec.rank_by``.

Percentages are rounded the way ``performance_metrics`` rounds them: annualised
return-like figures to two decimals, share-of-weeks figures to one, ratios to
three.
"""
import warnings

import numpy as np
import pandas as pd

from .costs import WEEKS_PER_YEAR, break_even_bps
from .data.macro import available_macro
from .metrics import performance_metrics
from .risk_diagnostics import (
    add_rolling_calibration,
    factor_bias_summary,
    factor_risk_metrics,
    portfolio_risk_metrics,
    rolling_calibration_summary,
)

# Benchmarks that come from the backtest itself rather than from price data.
BACKTEST_BENCHMARKS = {"equal": "EW Benchmark", "risk_parity": "RP Benchmark"}

# Benchmark names that must resolve against ``data["benchmark_weekly_ret"]``.
# Any other ticker in that frame works too; these two are the documented ones,
# and asking for them without the data is an error rather than a strategy lookup.
BENCHMARK_TICKERS = ("spy", "qqq")

WEEKLY_FREQ = 52

# What separates a metric name from a benchmark name in the relative table's
# extra column groups: "Info Ratio vs LO minvar tradable". The primary
# benchmark's columns stay unsuffixed, so the separator is also how
# ``relative_groups`` tells the groups apart again when printing.
RELATIVE_VS = " vs "

# An annualised tracking error below this is floating-point noise, not risk:
# a strategy that is the benchmark plus a constant lands here.
ZERO_TRACKING_ERR = 1e-12


# ---------------------------------------------------------------------------
# Risk-free rate
# ---------------------------------------------------------------------------

def risk_free_weekly(macro, column, lag: bool = True) -> pd.Series:
    """Weekly risk-free returns on a W-FRI index.

    ``column`` names a macro column holding an *annualised yield in percent*
    (``treasury_3m``), so the weekly return is ``y / 100 / 52``. The yield is
    read as it was published (``data.macro.available_macro``; ``lag=False``
    reads it by observation date, ``data.availability_lag``): the last value
    readable in each week, carried forward, so a week with nothing new reuses
    the previous week's yield. For the H.15 bill yield that is Thursday's.

    An empty ``column`` means "no risk-free rate" and gives zeros. A column that
    is not in the frame warns once and gives zeros too — ``evaluate`` resolves
    the rate once for the whole experiment, so the warning is not repeated per
    strategy.
    """
    macro = macro if isinstance(macro, pd.DataFrame) else pd.DataFrame()
    weekly_index = (pd.date_range(macro.index.min(), macro.index.max(), freq="W-FRI")
                    if len(macro) else pd.DatetimeIndex([]))
    zeros = pd.Series(0.0, index=weekly_index, name="risk_free")

    if not column:
        return zeros
    if column not in macro.columns:
        warnings.warn(f"risk-free column {column!r} not in the macro data — "
                      f"using a zero risk-free rate.")
        return zeros

    yield_pct = pd.to_numeric(macro[column], errors="coerce")
    if not yield_pct.notna().any():
        warnings.warn(f"risk-free column {column!r} holds no numeric values — "
                      f"using a zero risk-free rate.")
        return zeros
    published = pd.to_numeric(available_macro(macro, [column], lag=lag)[column],
                              errors="coerce")
    weekly = published.resample("W-FRI").last().ffill()
    return (weekly / 100.0 / WEEKLY_FREQ).rename("risk_free")


def _align_rf(rf, index) -> pd.Series:
    """Put a risk-free series on ``index``; missing dates (and no rf at all) are zero."""
    if rf is None or len(rf) == 0:
        return pd.Series(0.0, index=index)
    return rf.reindex(index, method="ffill").fillna(0.0)


# ---------------------------------------------------------------------------
# Benchmark resolution
# ---------------------------------------------------------------------------

def benchmark_series(name, all_returns, data) -> pd.Series:
    """Resolve an ``EvaluationSpec`` benchmark name to a weekly return series.

    ``spy`` / ``qqq`` (any ticker in the benchmark data, case-insensitive) come
    from ``data["benchmark_weekly_ret"]``; ``equal`` and ``risk_parity`` are the
    backtest's own benchmark columns of ``all_returns``; anything else is a
    strategy column of ``all_returns``. The returned series is named after what
    it resolved to, which is what ``evaluate`` reports in the ``Benchmark``
    column and drops from the relative table.
    """
    key = str(name).strip().lower()

    if key in BACKTEST_BENCHMARKS:
        column = BACKTEST_BENCHMARKS[key]
        if column not in all_returns.columns:
            raise KeyError(
                f"benchmark {name!r} needs the {column!r} column, which this "
                f"experiment did not produce. Available: {list(all_returns.columns)}")
        return all_returns[column].dropna().rename(column)

    bench = (data or {}).get("benchmark_weekly_ret")
    bench = bench if isinstance(bench, pd.DataFrame) else pd.DataFrame()
    tickers = {str(c).lower(): c for c in bench.columns}
    if key in tickers:
        column = tickers[key]
        return bench[column].dropna().rename(column)
    if key in BENCHMARK_TICKERS:
        raise KeyError(
            f"benchmark {name!r} is not in the benchmark data. Available tickers: "
            f"{list(bench.columns)}. Add it to DataConfig.benchmark_tickers and "
            f"re-run the data collection.")

    if name in all_returns.columns:
        return all_returns[name].dropna().rename(name)
    raise KeyError(
        f"benchmark {name!r} is neither a benchmark ticker nor a strategy in "
        f"this experiment. Available strategies: {list(all_returns.columns)}")


# ---------------------------------------------------------------------------
# Relative metrics
# ---------------------------------------------------------------------------

def _capture(strategy, benchmark, up: bool) -> float:
    """Mean strategy return over the weeks the benchmark rose (or fell), in percent
    of the benchmark's own mean over those weeks."""
    mask = benchmark > 0 if up else benchmark < 0
    if not mask.any():
        return np.nan
    bench_mean = benchmark[mask].mean()
    if bench_mean == 0:
        return np.nan
    return strategy[mask].mean() / bench_mean * 100


def relative_metrics(returns, benchmark, rf=None, freq=WEEKLY_FREQ) -> pd.Series:
    """Score ``returns`` against ``benchmark`` on the dates they share.

    ``rf`` is a weekly risk-free series; it shifts beta's regression to excess
    returns and therefore alpha, and nothing else. Dates outside ``rf`` are
    treated as a zero rate.
    """
    r = returns.dropna()
    b = benchmark.dropna()
    idx = r.index.intersection(b.index)
    r, b = r.loc[idx], b.loc[idx]
    rf_aligned = _align_rf(rf, idx)

    active = r - b
    ann_active = active.mean() * freq
    tracking_err = active.std() * np.sqrt(freq)
    # A zero tracking error makes the ratio undefined rather than infinitely good.
    info_ratio = (ann_active / tracking_err
                  if tracking_err > ZERO_TRACKING_ERR else np.nan)

    excess_r = r - rf_aligned
    excess_b = b - rf_aligned
    bench_var = excess_b.var()
    if bench_var > 0:
        beta = excess_r.cov(excess_b) / bench_var
        alpha = (excess_r.mean() - beta * excess_b.mean()) * freq
    else:
        beta = np.nan
        alpha = np.nan

    # Relative drawdown: the drawdown of a portfolio long the strategy and
    # short the benchmark, compounded week by week.
    rel_cum = ((1 + r) / (1 + b)).cumprod()
    max_rel_dd = (rel_cum / rel_cum.cummax() - 1).min()

    return pd.Series({
        "Active Ret": round(ann_active * 100, 2),
        "Tracking Err": round(tracking_err * 100, 2),
        "Info Ratio": round(info_ratio, 3),
        "Beta": round(beta, 3),
        "Alpha": round(alpha * 100, 2),
        "Corr": round(r.corr(b), 3),
        "Up Capture": round(_capture(r, b, up=True), 1),
        "Down Capture": round(_capture(r, b, up=False), 1),
        "Active Hit %": round((r > b).mean() * 100, 1),
        "Max Rel DD": round(max_rel_dd * 100, 2),
    })


def _resolve_extra_benchmarks(names, all_returns, data) -> list:
    """Resolve each ``EvaluationSpec.extra_benchmarks`` name, skipping the misses.

    The primary ``benchmark`` is part of the spec's definition of the experiment
    and a bad name there is an error. An extra benchmark is a comparison, and the
    usual bad name is a strategy that this particular spec does not run — the
    same evaluation block copied between specs, say. That warns and is dropped
    rather than throwing away a finished set of backtests.
    """
    resolved = []
    for name in names or ():
        try:
            resolved.append(benchmark_series(name, all_returns, data))
        except KeyError as exc:
            warnings.warn(f"extra benchmark {name!r} is not available in this "
                          f"experiment — skipping it ({exc.args[0]})")
    return resolved


def _relative_group(all_returns, bench, rf, labels) -> pd.DataFrame:
    """``relative_metrics`` against ``bench`` for ``labels``, columns suffixed with
    the benchmark's name.

    A label that *is* the benchmark gets a row of ``NaN`` rather than its
    degenerate self-comparison (zero active return, zero tracking error, beta
    one): the row still has to exist, because the primary benchmark's columns
    need it, but "no active risk against yourself" is not a score of zero.
    """
    rows = {}
    for label in labels:
        row = relative_metrics(all_returns[label], bench, rf=rf)
        rows[label] = pd.Series(np.nan, index=row.index) if label == bench.name else row
    group = pd.DataFrame(rows).T
    return group.add_suffix(f"{RELATIVE_VS}{bench.name}")


def relative_groups(relative: pd.DataFrame):
    """Split a relative table into ``(primary, {benchmark name: group})``.

    ``evaluate`` returns a single frame — the primary benchmark's columns, then
    one suffixed group per extra benchmark — because that is what
    ``relative_metrics.parquet`` stores. Printing wants one table per benchmark,
    so this undoes the concatenation and strips the suffix back off, leaving
    every group with the same column headers as the primary one. The
    ``Benchmark`` column carries no suffix and so stays with the primary group,
    where ``run_experiment.py`` reads the primary benchmark's name off it.
    """
    primary = relative[[c for c in relative.columns if RELATIVE_VS not in str(c)]]
    groups = {}
    for column in relative.columns:
        metric, suffixed, bench = str(column).partition(RELATIVE_VS)
        if suffixed:
            groups.setdefault(bench, {})[metric] = relative[column]
    return primary, {bench: pd.DataFrame(by_metric)
                     for bench, by_metric in groups.items()}


# ---------------------------------------------------------------------------
# The two tables
# ---------------------------------------------------------------------------

def _excess_sharpe(returns, rf, freq=WEEKLY_FREQ) -> float:
    """Sharpe of the return series net of the risk-free rate."""
    excess = returns - _align_rf(rf, returns.index)
    vol = excess.std() * np.sqrt(freq)
    return round(excess.mean() * freq / vol, 3) if vol > 0 else 0.0


def cost_columns(costs, rf, freq=WEEKLY_FREQ) -> dict:
    """``Gross Sharpe``, ``Cost %/yr`` and ``Break-even bps`` from a ``costs.parquet`` frame.

    The absolute table's primary columns are computed on the net series; these
    say what the costs took off it. ``Break-even bps`` is the per-side trading
    cost at which the excess return over the risk-free rate would be zero
    (``costs.break_even_bps``). All NaN for a series with no cost account — a
    benchmark column, or a run saved before costs existed.
    """
    if costs is None or len(costs) == 0:
        return {"Gross Sharpe": np.nan, "Cost %/yr": np.nan, "Break-even bps": np.nan}
    gross = costs["gross"]
    vol = gross.std() * np.sqrt(freq)
    paid = (costs["trading_cost"] + costs["borrow_cost"]).mean() * WEEKS_PER_YEAR
    return {
        "Gross Sharpe": round(gross.mean() * freq / vol, 3) if vol > 0 else 0.0,
        "Cost %/yr": round(paid * 100, 2),
        "Break-even bps": round(break_even_bps(costs, _align_rf(rf, costs.index)), 1),
    }


def _insert_after(row: pd.Series, after: str, key: str, value) -> pd.Series:
    """Return ``row`` with ``key`` inserted immediately after ``after``."""
    out = {}
    for k, v in row.items():
        out[k] = v
        if k == after:
            out[key] = value
    if key not in out:
        out[key] = value
    return pd.Series(out)


def _follow(table: pd.DataFrame, order) -> pd.DataFrame:
    """Put ``table``'s rows in ``order``; rows it does not mention keep the end."""
    ranked = [name for name in order if name in table.index]
    rest = [name for name in table.index if name not in ranked]
    return table.loc[ranked + rest]


def _rank(absolute: pd.DataFrame, relative: pd.DataFrame, rank_by: str):
    """Order both tables by ``rank_by`` descending.

    ``rank_by`` names a column of one table or the other — ``Info Ratio`` is
    relative, ``Sharpe`` is absolute. Whichever table owns it is sorted, and the
    other one follows that order so the two read top-to-bottom alike.
    """
    if rank_by in relative.columns:
        relative = relative.sort_values(rank_by, ascending=False, kind="stable")
        return _follow(absolute, relative.index), relative
    if rank_by in absolute.columns:
        absolute = absolute.sort_values(rank_by, ascending=False, kind="stable")
        return absolute, _follow(relative, absolute.index)
    warnings.warn(f"rank_by column {rank_by!r} is in neither metrics table — "
                  f"leaving the row order alone.")
    return absolute, relative


def risk_table(all_returns, risk_diag_by_strategy, rebalance_freq_by_strategy,
               rolling_paths=None, gross_by_strategy=None):
    """One risk-forecast row per strategy that has per-step risk diagnostics.

    The realized return scored against ``w' Sigma_t w`` is the *gross* one when
    ``gross_by_strategy`` has it: the covariance forecasts what prices do to the
    book, and the costs are not part of that. ``all_returns`` (net) is used
    otherwise.

    The columns are ``portfolio_risk_metrics`` (how well ``w' Sigma_t w``
    predicted the first held week's realized return, ``QLIKE`` among them), the
    three factor-bias summary columns, and the four ``Roll Bias ...`` columns
    summarising the trailing-52-step calibration. Benchmark columns of
    ``all_returns`` have no risk diagnostics and so get no row.

    The rolling columns need the realized returns, which the backtest does not
    have when it writes ``risk_diagnostics.parquet`` — so they are computed here
    and, when ``rolling_paths`` maps a label to a path, the augmented per-step
    frame is written there (``<strategy>/risk_diagnostics_rolling.parquet``). The
    frame the backtest saved is never rewritten.
    """
    rolling_paths = rolling_paths or {}
    gross_by_strategy = gross_by_strategy or {}
    rows = {}
    for label in all_returns.columns:
        risk_diag = risk_diag_by_strategy.get(label)
        if risk_diag is None or len(risk_diag) == 0:
            continue
        freq = int(rebalance_freq_by_strategy.get(label, 1))
        realized = gross_by_strategy.get(label, all_returns[label])
        rolling = add_rolling_calibration(risk_diag, realized, freq)
        if label in rolling_paths:
            rolling.to_parquet(rolling_paths[label])
        rows[label] = pd.concat([
            portfolio_risk_metrics(realized, risk_diag, freq),
            factor_bias_summary(factor_risk_metrics(risk_diag)),
            rolling_calibration_summary(rolling),
        ])
    table = pd.DataFrame(rows).T
    table.index.name = "Strategy"
    return table


# ---------------------------------------------------------------------------
# Evaluation windows
# ---------------------------------------------------------------------------

# The windows ``EvaluationSpec.holdout_start`` splits the OOS sample into.
# ``FULL`` is the whole of it, and is the only one a spec without a holdout
# date produces.
SELECTION, HOLDOUT, FULL = "selection", "holdout", "full"


def window_filename(stem: str, window: str) -> str:
    """``metrics.parquet`` for the full sample, ``metrics_selection.parquet`` for a window.

    The full-sample tables keep their historical names so that every reader of
    an experiment directory — the cached path of ``run_experiment.py``, the
    scripts under ``scripts/``, a notebook — finds what it has always found,
    and the window tables sit beside them under a suffix.
    """
    return f"{stem}.parquet" if window == FULL else f"{stem}_{window}.parquet"


def _window_bounds(holdout_start) -> dict:
    """``{window: (start, end)}``, each half-open ``[start, end)``; ``None`` is open."""
    if not holdout_start:
        return {FULL: (None, None)}
    cut = pd.Timestamp(holdout_start)
    return {SELECTION: (None, cut), HOLDOUT: (cut, None), FULL: (None, None)}


def _between(frame, start, end):
    """The rows of a date-indexed frame or series that fall in ``[start, end)``.

    Every per-strategy frame the evaluation reads is dated — returns by week,
    weights and risk diagnostics by rebalance date — so one date filter cuts
    all of them to the same window, and a rebalance date that is not a week
    date needs no special case.
    """
    if frame is None or len(frame) == 0:
        return frame
    index = pd.DatetimeIndex(frame.index)
    keep = np.ones(len(index), dtype=bool)
    if start is not None:
        keep &= index >= start
    if end is not None:
        keep &= index < end
    return frame[keep]


def _sliced(frames_by_label, start, end) -> dict:
    """``_between`` applied to every frame of a ``{label: frame}`` mapping."""
    return {label: _between(frame, start, end)
            for label, frame in (frames_by_label or {}).items()}


def _tables(all_returns, eval_spec, data, rf, weights_by_strategy,
            holding_stats_by_strategy, risk_diag_by_strategy,
            rebalance_freq_by_strategy, rolling_paths, pre_trade_by_strategy,
            trades_by_strategy, costs_by_strategy):
    """The three unranked tables for one window. See ``evaluate`` for what they hold."""
    absolute_rows = {}
    for label in all_returns.columns:
        series = all_returns[label].dropna()
        row = performance_metrics(series,
                                  weights=weights_by_strategy.get(label),
                                  holding_stats=holding_stats_by_strategy.get(label),
                                  pre_trade_weights=pre_trade_by_strategy.get(label),
                                  trades=trades_by_strategy.get(label))
        row = _insert_after(row, "Sharpe", "Excess Sharpe", _excess_sharpe(series, rf))
        after = "Excess Sharpe"
        for key, value in cost_columns(costs_by_strategy.get(label), rf).items():
            row = _insert_after(row, after, key, value)
            after = key
        absolute_rows[label] = row
    absolute = pd.DataFrame(absolute_rows).T
    absolute.index.name = "Strategy"

    bench = benchmark_series(eval_spec.benchmark, all_returns, data)
    relative_rows = {label: relative_metrics(all_returns[label], bench, rf=rf)
                     for label in all_returns.columns if label != bench.name}
    relative = pd.DataFrame(relative_rows).T
    relative.index.name = "Strategy"
    for extra in _resolve_extra_benchmarks(eval_spec.extra_benchmarks,
                                           all_returns, data):
        relative = relative.join(
            _relative_group(all_returns, extra, rf, relative.index))
    relative["Benchmark"] = bench.name

    risk = risk_table(all_returns, risk_diag_by_strategy, rebalance_freq_by_strategy,
                      rolling_paths=rolling_paths,
                      gross_by_strategy={label: frame["gross"]
                                         for label, frame in costs_by_strategy.items()
                                         if frame is not None and len(frame)})
    return absolute, relative, risk


def evaluate_windows(all_returns, eval_spec, data, weights_by_strategy=None,
                     holding_stats_by_strategy=None, risk_diag_by_strategy=None,
                     rebalance_freq_by_strategy=None, rolling_paths=None,
                     pre_trade_by_strategy=None, trades_by_strategy=None,
                     costs_by_strategy=None) -> dict:
    """``{window: (absolute, relative, risk)}`` for each window of the spec.

    Without ``eval_spec.holdout_start`` there is one window, ``FULL``, and this
    is ``evaluate`` with the tuple in a dict. With it there are three —
    ``SELECTION`` (before the date), ``HOLDOUT`` (from it on) and ``FULL`` — and
    two things follow that the caller must not undo:

    * **``rank_by`` ranks on the selection window, and the other two follow that
      order.** The holdout window never decides which row is on top; it is
      scored so that the row already chosen can be read on a sample that the
      choice did not touch.
    * **Only the full-sample pass writes ``rolling_paths``.** The augmented
      per-step frame is a property of the run, not of a window, and a window
      pass would otherwise overwrite it with a truncated one. The *table's*
      rolling columns are per window either way, and on a short window they are
      mostly NaN: the calibration is a trailing 52 rebalance rows, which a
      three-year holdout at ``rebalance_freq: 2`` barely reaches.
    """
    weights_by_strategy = weights_by_strategy or {}
    holding_stats_by_strategy = holding_stats_by_strategy or {}
    risk_diag_by_strategy = risk_diag_by_strategy or {}
    rebalance_freq_by_strategy = rebalance_freq_by_strategy or {}
    pre_trade_by_strategy = pre_trade_by_strategy or {}
    trades_by_strategy = trades_by_strategy or {}
    costs_by_strategy = costs_by_strategy or {}
    rf = risk_free_weekly((data or {}).get("macro"), eval_spec.risk_free,
                          lag=(data or {}).get("availability_lag", True))

    windows = {}
    for window, (start, end) in _window_bounds(eval_spec.holdout_start).items():
        returns = _between(all_returns, start, end)
        if returns is None or returns.empty:
            raise ValueError(
                f"the {window!r} window of holdout_start="
                f"{eval_spec.holdout_start!r} holds no weeks of the "
                f"{all_returns.index.min().date()}..{all_returns.index.max().date()} "
                f"OOS sample — pick a date inside it.")
        windows[window] = _tables(
            returns, eval_spec, data, rf,
            _sliced(weights_by_strategy, start, end),
            _sliced(holding_stats_by_strategy, start, end),
            _sliced(risk_diag_by_strategy, start, end),
            rebalance_freq_by_strategy,
            rolling_paths if window == FULL else None,
            _sliced(pre_trade_by_strategy, start, end),
            _sliced(trades_by_strategy, start, end),
            _sliced(costs_by_strategy, start, end))

    ranked_on = SELECTION if SELECTION in windows else FULL
    absolute, relative, risk = windows[ranked_on]
    absolute, relative = _rank(absolute, relative, eval_spec.rank_by)
    windows[ranked_on] = (absolute, relative, _follow(risk, absolute.index))
    for window, (other_abs, other_rel, other_risk) in windows.items():
        if window != ranked_on:
            windows[window] = (_follow(other_abs, absolute.index),
                               _follow(other_rel, relative.index),
                               _follow(other_risk, absolute.index))
    return windows


def evaluate(all_returns, eval_spec, data, weights_by_strategy=None,
             holding_stats_by_strategy=None, risk_diag_by_strategy=None,
             rebalance_freq_by_strategy=None, rolling_paths=None,
             pre_trade_by_strategy=None, trades_by_strategy=None,
             costs_by_strategy=None):
    """Score every column of ``all_returns``; return ``(absolute, relative, risk)``.

    **Net of costs.** ``all_returns`` holds each strategy's net series (what
    the book kept after paying for its trades and its borrow,
    ``pipeline/costs.py``), so every primary column — Sharpe, return, vol,
    drawdown, the relative table — is net. ``costs_by_strategy`` (each
    strategy's ``costs.parquet``) adds ``Gross Sharpe``, ``Cost %/yr`` and
    ``Break-even bps`` beside them and gives the risk table the gross series.
    The benchmark columns (SPY, ``EW_Bench``, ``RP_Bench``) are gross.

    ``absolute`` is ``performance_metrics`` per column with ``Excess Sharpe``
    (the Sharpe of the return net of the risk-free rate) inserted after
    ``Sharpe``. ``relative`` is ``relative_metrics`` per column against the
    resolved benchmark, which does not get a row of its own. ``risk`` scores how
    well each strategy's covariance predicted its own realized risk; only
    strategies with a ``risk_diagnostics`` frame appear in it, so it is empty
    when none is passed. ``rolling_paths`` maps a strategy label to the path its
    augmented per-step frame (the rolling calibration columns) should be written
    to; without it nothing is written.

    ``eval_spec.extra_benchmarks`` scores every strategy a second (third, ...)
    time, appending each extra benchmark's columns to the same relative table
    under its own suffix — ``Info Ratio vs LO minvar tradable`` beside the
    primary ``Info Ratio``. The point is to ask a second question of the same
    returns. The information ratio against the minimum-variance portfolio built
    from the *same risk model* asks whether the alpha process earns its extra
    risk over the floor the risk model alone already achieves; SPY answers a
    different question — whether the whole apparatus beats owning the market.
    A strategy can beat SPY handsomely and still not be worth running against
    its own minvar sibling, and only the second comparison shows it. The primary
    benchmark keeps its unsuffixed columns and remains the one ``rank_by`` uses;
    ``relative_groups`` splits the table back up for printing.

    All three tables are ordered by ``eval_spec.rank_by`` descending. That column
    usually lives on the relative table only (``Info Ratio``); the absolute and
    risk tables then follow the same order, so they read top-to-bottom alike.

    These are the *full-sample* tables. With ``eval_spec.holdout_start`` set
    they are ordered by the selection window's ranking rather than their own,
    and the per-window tables are ``evaluate_windows``, of which this is the
    ``FULL`` entry.
    """
    return evaluate_windows(
        all_returns, eval_spec, data,
        weights_by_strategy=weights_by_strategy,
        holding_stats_by_strategy=holding_stats_by_strategy,
        risk_diag_by_strategy=risk_diag_by_strategy,
        rebalance_freq_by_strategy=rebalance_freq_by_strategy,
        rolling_paths=rolling_paths,
        pre_trade_by_strategy=pre_trade_by_strategy,
        trades_by_strategy=trades_by_strategy,
        costs_by_strategy=costs_by_strategy)[FULL]
