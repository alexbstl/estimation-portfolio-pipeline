#!/usr/bin/env python
"""The standing test of pre-registered hypotheses: score only what is new.

    python scripts/standing_eval.py specs/alpha_vix_tilt.yaml --since 2026-09-23
    python scripts/standing_eval.py specs/alpha_vix_tilt.yaml --update-data --jobs 4
    python scripts/standing_eval.py specs/alpha_vix_tilt.yaml --no-run

A hypothesis that was picked by looking at a sample cannot be confirmed on that
sample, however it is re-cut. The only honest evidence is data that did not
exist when the hypothesis was written down. This script accrues that data, one
run at a time, and scores nothing else as evidence. A spec may register more
than one hypothesis (``standing_test.hypotheses``); each is scored and logged
on its own, with its own bar, on the same new weeks.

What it does, in order:

  1. **Refreshes the data and the backtests.** The data is updated when it is
     older than ``run_experiment``'s 7-day gate (or always, with
     ``--update-data``), and the spec is re-run when the data now reaches past
     the last week the saved backtests cover — so a new week of prices becomes
     a new week of out-of-sample returns. ``--no-run`` skips this and only
     reads what is on disk.
  2. **Scores each hypothesis row on the new rebalances only** — rebalance
     dates on or after ``--since``, and the portfolio weeks held on their
     weights: the information coefficient at h = 1 and h = 2 with its
     Newey-West t, the factor-space Timing IR (``premium_accuracy``), and the
     cumulative active return against the floor and against SPY.
  3. **Appends one row per hypothesis to**
     ``output/backtest_compare/<subdir>/standing_eval.csv`` — run date, which
     hypothesis, data end, how many new rebalances and weeks, the numbers
     above, and that hypothesis's own bar(s) — so the accrual is auditable:
     every reading ever taken is in the file, not just the latest one.
  4. **Prints each hypothesis's pre-registration numbers** from the spec's
     ``standing_test.frozen`` block, labelled as already seen. They are read
     from the spec, not recomputed, so no run of this script can re-score the
     selection window or the holdout and present the result as new.

The spec declares the test in a top-level block beside ``experiment:``::

    standing_test:
      registered: "2026-09-23"          # the pre-registration date
      hypotheses: ["A", "B"]            # or, for one hypothesis: hypothesis: "A"
      floor: "LO minvar tradable"
      n_signals: {"A": 9, "B": 1}       # per hypothesis, for its Bonferroni bar
                                         # (or a single number, applied to all)
      n_signals_conservative: {"B": 9}  # optional: a second, stricter bar
                                         # logged alongside the first
      frozen: {"A": {...}, "B": {...}}  # per hypothesis, the already-seen
                                         # numbers, for reference (or, for one
                                         # hypothesis, the window dict itself)

The scalar ``hypothesis`` / flat ``frozen`` / scalar ``n_signals`` shape
(a single hypothesis, no ``hypotheses`` key) is still read, for older specs.

``--since`` defaults to ``registered`` and may not be earlier than it: a date
before the pre-registration would count weeks that were already looked at as
new, which is exactly what this script exists to prevent.

What counts as confirmation is in the spec's header and in the README
(*Standing test*); this script reports whether the criteria are met yet, but
the numbers in the CSV are the record.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import alpha_diagnostics as ad          # noqa: E402
import run_experiment as rx                             # noqa: E402
from pipeline.specs import load_spec                    # noqa: E402

LOG_FILE = "standing_eval.csv"
LOG_COLUMNS = ["date", "hypothesis", "data_end", "since", "n_new_rebalances",
               "n_new_weeks", "IC1", "t1", "IC2", "t2", "TimingIR",
               "active_vs_floor", "active_vs_spy", "bar", "bar_conservative"]

# The confirmation criteria the spec pre-registers: at least this many new
# weeks, IC t at h = 1 above the corrected bar, active return over the floor
# positive.
MIN_NEW_WEEKS = 52


# ---------------------------------------------------------------------------
# The spec's standing_test block
# ---------------------------------------------------------------------------

def standing_test_block(spec_path: Path) -> dict:
    """The spec's top-level ``standing_test`` block, checked for the keys used."""
    raw = yaml.safe_load(Path(spec_path).read_text()) or {}
    block = raw.get("standing_test") or {}
    missing = [key for key in ("registered", "floor") if key not in block]
    if "hypotheses" not in block and "hypothesis" not in block:
        missing.append("hypotheses (or hypothesis)")
    if missing:
        raise SystemExit(f"{spec_path} has no standing_test block with "
                         f"{missing} — nothing is pre-registered to test.")
    return block


def hypotheses_from_block(block: dict) -> list:
    """The hypothesis row names this block tests.

    The list form, ``hypotheses``, when present; otherwise the single scalar
    ``hypothesis``, wrapped — the shape every spec used before more than one
    hypothesis was registered in the same file.
    """
    if "hypotheses" in block:
        return list(block["hypotheses"])
    return [block["hypothesis"]]


def frozen_for(block: dict, label: str) -> dict:
    """The already-seen numbers for one hypothesis, keyed by window.

    With ``hypotheses`` (the multi-hypothesis shape), ``frozen`` is itself
    keyed by hypothesis name, one window dict per row. With the old scalar
    ``hypothesis``, ``frozen`` is already that one row's window dict.
    """
    frozen = block.get("frozen") or {}
    if "hypotheses" in block:
        return frozen.get(label, {})
    return frozen


def n_signals_for(block: dict, label: str):
    """``standing_test.n_signals`` for one hypothesis, or None if unset.

    A mapping (the multi-hypothesis shape) is looked up by ``label``; a
    single number (the old shape) applies to whichever hypothesis is asking.
    """
    n_signals = block.get("n_signals")
    return n_signals.get(label) if isinstance(n_signals, dict) else n_signals


def n_signals_conservative_for(block: dict, label: str):
    """``standing_test.n_signals_conservative`` for one hypothesis, or None.

    Optional, and only ever a per-hypothesis mapping: a second, stricter
    Bonferroni count logged alongside the primary one, for a row that was
    also the shared base of other variants (``FPz`` here) without itself
    being chosen as the best of them.
    """
    conservative = block.get("n_signals_conservative") or {}
    return conservative.get(label) if isinstance(conservative, dict) else None


# ---------------------------------------------------------------------------
# Refreshing the data and the backtests
# ---------------------------------------------------------------------------

def backtest_end(compare_dir: Path):
    """The last week the saved backtests cover, or None if there are none."""
    path = compare_dir / "all_oos_returns.parquet"
    if not path.exists():
        return None
    return pd.DatetimeIndex(pd.read_parquet(path).index).max()


def refresh(spec_path: Path, update_data: bool, jobs: int) -> None:
    """Update the data (7-day gate, or forced) and re-run the spec if it grew.

    ``ensure_data`` is called here first so that the decision to re-run the
    backtests can see the refreshed data; ``run_experiment`` then calls it
    again and finds it fresh. The backtests are re-run in full rather than
    extended, because the walk-forward loop has no append mode. When nothing
    new has arrived the backtests are left alone.
    """
    spec = load_spec(spec_path)
    data = rx.ensure_data(spec.data, force_redownload=False,
                          force_update=update_data)
    data_end = pd.DatetimeIndex(data["weekly_ret"].index).max()
    covered = backtest_end(rx._compare_dir(spec, rx.OUTPUT_DIR))
    stale = covered is None or data_end > covered
    print(f"\nData ends {data_end.date()}; saved backtests end "
          f"{covered.date() if covered is not None else 'nowhere'} — "
          f"{'re-running the spec' if stale else 'nothing new to run'}.")
    if stale:
        rx.run_experiment(spec_path, force_backtest=True, update=False, jobs=jobs)


# ---------------------------------------------------------------------------
# Scoring the new rebalances
# ---------------------------------------------------------------------------

def ic_at(mu: pd.DataFrame, weekly_returns: pd.DataFrame, horizon: int) -> tuple:
    """``(IC, Newey-West t, n)`` of ``mu`` against the next ``horizon`` weeks."""
    realized = ad.forward_returns(weekly_returns, mu.index, horizon)
    summary = ad.ic_summary(ad.ic_series(mu, realized))
    return float(summary["IC"]), float(summary["t-stat"]), int(summary["n"])


def timing_ir(forecast: pd.DataFrame, rows: pd.DatetimeIndex) -> float:
    """``premium_accuracy``'s Timing IR on ``rows`` at h = 1, NaN if too few."""
    if forecast is None or len(rows) < 3:
        return np.nan
    table = ad.premium_accuracy(forecast, horizon=1, n_boot=0, rows=rows)
    if table.empty or "Timing IR" not in table.columns:
        return np.nan
    return float(table.loc["Pooled", "Timing IR"])


def cumulative_active(strategy: pd.Series, benchmark: pd.Series) -> float:
    """Compounded strategy return minus compounded benchmark return, same weeks."""
    both = pd.concat([strategy, benchmark], axis=1, join="inner").dropna()
    if both.empty:
        return np.nan
    growth = (1.0 + both).prod()
    return float(growth.iloc[0] - growth.iloc[1])


def score_new(compare_dir: Path, block: dict, since: pd.Timestamp,
              weekly_returns: pd.DataFrame, spy: pd.Series) -> dict:
    """Every number of one standing-test reading, on the new rebalances only.

    **New** means a rebalance dated on or after ``since``, and a portfolio week
    held on the weights of one: weekly returns dated after the first new
    rebalance. The week after a pre-``since`` rebalance is left out even
    though its return is also unseen, so that every number here descends from
    a decision the pre-registered rule made after it was written down.
    """
    label = block["hypothesis"]
    bt_dir = compare_dir / rx._label_to_dirname(label) / "backtest"
    signals = ad.load_signals(bt_dir)
    if signals.get("mu") is None:
        raise SystemExit(f"{bt_dir} has no mu.parquet — run the spec first.")

    mu = signals["mu"]
    new_rows = mu.index[mu.index >= since]
    ic1, t1, _ = ic_at(mu.loc[new_rows], weekly_returns, 1)
    ic2, t2, _ = ic_at(mu.loc[new_rows], weekly_returns, 2)

    returns = pd.read_parquet(compare_dir / "all_oos_returns.parquet")
    returns.index = pd.DatetimeIndex(returns.index)
    first = new_rows.min() if len(new_rows) else None
    weeks = (returns.index[returns.index > first] if first is not None
             else pd.DatetimeIndex([]))
    ours = returns.loc[weeks, label]

    return {
        "date": date.today().isoformat(),
        "data_end": pd.DatetimeIndex(weekly_returns.index).max().date().isoformat(),
        "since": since.date().isoformat(),
        "n_new_rebalances": int(len(new_rows)),
        "n_new_weeks": int(ours.notna().sum()),
        "IC1": ic1, "t1": t1, "IC2": ic2, "t2": t2,
        "TimingIR": timing_ir(signals.get("factor_forecast"), new_rows),
        "active_vs_floor": cumulative_active(ours, returns.loc[weeks, block["floor"]]),
        "active_vs_spy": cumulative_active(ours, spy.reindex(weeks)),
    }


def append_log(path: Path, row: dict) -> pd.DataFrame:
    """Append one reading (one hypothesis) to the running log, return the whole log.

    Existing rows are reindexed onto ``LOG_COLUMNS`` before the new one is
    appended, so a log started before a column existed (``hypothesis``,
    ``bar``, ``bar_conservative`` were added once a second hypothesis was
    registered) keeps a single, consistent column order rather than growing
    the old columns first and the new ones tacked on the end. Those old rows
    simply carry NaN in the columns they predate.
    """
    frame = pd.DataFrame([row], columns=LOG_COLUMNS)
    if path.exists():
        existing = pd.read_csv(path).reindex(columns=LOG_COLUMNS)
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(path, index=False)
    return frame


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def verdict(row: dict, bar: float) -> str:
    """Where the pre-registered confirmation criteria stand on this reading."""
    if row["n_new_weeks"] < MIN_NEW_WEEKS:
        return (f"ACCRUING — {row['n_new_weeks']} of the {MIN_NEW_WEEKS} new "
                f"weeks the test needs before it is read.")
    passed = (np.isfinite(row["t1"]) and row["t1"] > bar
              and np.isfinite(row["active_vs_floor"]) and row["active_vs_floor"] > 0)
    return ("CRITERIA MET on the new weeks (IC t at h = 1 above the bar and "
            "positive active return over the floor)." if passed else
            "CRITERIA NOT MET on the new weeks.")


def print_reading(row: dict, block: dict, label: str, bar: float,
                  bar_conservative: float = None) -> None:
    def fmt(value, spec):
        return "n/a" if value is None or not np.isfinite(value) else format(value, spec)

    bar_note = f"(bar {bar:.2f})" if np.isfinite(bar) else "(no bar registered)"
    if bar_conservative is not None and np.isfinite(bar_conservative):
        bar_note = f"(bar {bar:.2f}, conservative {bar_conservative:.2f})"

    print("\n" + "=" * 78)
    print(f"STANDING TEST — {label}  (registered {block['registered']})")
    print("=" * 78)
    print(f"  NEW out-of-sample, rebalances on or after {row['since']} "
          f"(data through {row['data_end']}):")
    print(f"    rebalances {row['n_new_rebalances']}, portfolio weeks {row['n_new_weeks']}")
    print(f"    IC h=1   {fmt(row['IC1'], '+.4f')}   t {fmt(row['t1'], '+.2f')}   "
          f"{bar_note}")
    print(f"    IC h=2   {fmt(row['IC2'], '+.4f')}   t {fmt(row['t2'], '+.2f')}")
    print(f"    Timing IR (h=1)            {fmt(row['TimingIR'], '+.3f')}")
    print(f"    cumulative active vs floor {fmt(row['active_vs_floor'], '+.4f')}"
          f"   ({block['floor']})")
    print(f"    cumulative active vs SPY   {fmt(row['active_vs_spy'], '+.4f')}")
    print(f"  {verdict(row, bar)}")

    frozen = frozen_for(block, label)
    if frozen:
        print(f"\n  ALREADY SEEN — the numbers {label} was picked or pre-specified on. "
              "Read from the spec, not recomputed; they are not evidence for it:")
        for window, numbers in frozen.items():
            print(f"    {window}")
            for key, value in numbers.items():
                print(f"      {key:<12} {value}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score each pre-registered hypothesis on the weeks since it was registered")
    parser.add_argument("spec", type=Path, help="A spec with a standing_test block")
    parser.add_argument("--since", default=None,
                        help="First rebalance date that counts as new. Default "
                             "and earliest allowed: standing_test.registered.")
    parser.add_argument("--update-data", action="store_true",
                        help="Fetch new data even inside the 7-day staleness gate")
    parser.add_argument("--no-run", action="store_true",
                        help="Do not refresh data or backtests; read what is on disk")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Processes for the backtest re-run (default 4)")
    parser.add_argument("--data-dir", type=Path, default=rx.OUTPUT_DIR / "data")
    args = parser.parse_args()

    block = standing_test_block(args.spec)
    registered = pd.Timestamp(block["registered"])
    since = pd.Timestamp(args.since) if args.since else registered
    if since < registered:
        parser.error(f"--since {since.date()} is before the pre-registration "
                     f"({registered.date()}): those weeks were already seen and "
                     f"cannot be scored as new.")

    if not args.no_run:
        refresh(args.spec, args.update_data, args.jobs)

    spec = load_spec(args.spec)
    compare_dir = rx._compare_dir(spec, rx.OUTPUT_DIR)
    weekly_returns = pd.read_parquet(args.data_dir / "returns_weekly.parquet")
    spy = pd.read_parquet(args.data_dir / "benchmark_returns_weekly.parquet")["SPY"]
    log_path = compare_dir / LOG_FILE

    log = None
    for label in hypotheses_from_block(block):
        n_signals = n_signals_for(block, label)
        bar = ad.multiple_comparison_bar(int(n_signals)) if n_signals else float("nan")
        n_conservative = n_signals_conservative_for(block, label)
        bar_conservative = (ad.multiple_comparison_bar(int(n_conservative))
                            if n_conservative else float("nan"))

        row = score_new(compare_dir, {"hypothesis": label, "floor": block["floor"]},
                        since, weekly_returns, spy)
        row["hypothesis"] = label
        row["bar"] = bar
        row["bar_conservative"] = bar_conservative
        log = append_log(log_path, row)
        print_reading(row, block, label, bar, bar_conservative)

    print(f"\n  {len(hypotheses_from_block(block))} reading(s) appended to {log_path} "
          f"(now {len(log)} rows).")


if __name__ == "__main__":
    main()
