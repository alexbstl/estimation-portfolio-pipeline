#!/usr/bin/env python
"""Score an experiment's alpha signals on their own, strategy by strategy.

    python scripts/alpha_signal.py output/backtest_compare/champions
    python scripts/alpha_signal.py output/backtest_compare/reselection --strategy "MK GE1.25 RA2"
    python scripts/alpha_signal.py output/backtest_compare/alpha_vix_tilt --n-signals 9

A portfolio-level ranking scores the forecast, the loadings, the covariance and
the constraint set in one number, which is why a re-selection can come out with
zero rank correlation between its selection and its holdout window and leave
nobody any the wiser about which of the four is at fault. This script separates
three of them, per strategy, from the per-step files the walk-forward loop
writes (``mu.parquet``, ``sigma.parquet``, ``factor_forecast.parquet``,
``oos_weights.parquet``):

  1. **Factor-forecast accuracy** — is ``f_hat`` a forecast of what the factor
     went on to do, per factor and pooled, with block-bootstrap standard
     errors so the correlations can be read against zero. Next to it,
     **premium accuracy**: the same forecast read as a *level* rather than as
     timing, which is the only one of the two that means anything for a model
     whose forecast is a shrunk long-run premium.
  2. **Information coefficient** — does mu rank the cross-section, with a
     Newey-West t-statistic, by horizon (the decay) and by regime.
  3. **Transfer coefficient** — does the book the optimizer returned look like
     the book mu asked for.

and closes with the Grinold-Kahn decomposition of the realized information
ratio into the three. The mathematics, the conventions and the caveats are in
``pipeline/alpha_diagnostics.py``; this file is the command-line front end and
the printing.

Each strategy's tables (``alpha_signal.parquet``, ``factor_accuracy.parquet``,
``premium_accuracy.parquet``, ``alpha_by_horizon.parquet``,
``alpha_by_group.parquet``, ``grinold_kahn.parquet``) are written into its
strategy directory, beside ``backtest/`` rather than in it: ``backtest/`` holds
one run's outputs and nothing else (``pipeline/run_manifest.py``). The compact
per-strategy summary goes into
``alpha_metrics.parquet`` at the top of the experiment directory — the same
file ``run_experiment.py`` writes and prints, so running this refreshes it.

**The multiple-comparison bar.** A t of 2 is the right bar for one signal and
the wrong one for the best of nine. With ``--n-signals n`` — or when the spec
carries a top-level ``standing_test: {n_signals: n}`` block — every table
that reports a t-statistic gets a column beside it saying whether ``|t|``
clears the Bonferroni bar for ``n`` signals
(``alpha_diagnostics.multiple_comparison_bar``; 2.77 at n = 9). When
``n_signals`` is a mapping from hypothesis label to its own count, as
``specs/alpha_vix_tilt.yaml`` does for its two registered hypotheses, each
named row gets its own bar instead of one bar for the whole experiment.

Nothing here re-runs a backtest or touches one: it is a pure reader.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import alpha_diagnostics as ad   # noqa: E402

SPEC_DIR = Path("specs")
DEFAULT_DATA_DIR = Path("output/data")


# ---------------------------------------------------------------------------
# Finding the pieces
# ---------------------------------------------------------------------------

def strategy_dirs(compare_dir: Path) -> dict:
    """``{directory name: backtest dir}`` for every strategy that wrote signals.

    Keyed by the directory name rather than the strategy label: the label is
    not recoverable from the filesystem (``run_experiment`` flattens spaces and
    punctuation), and the tables that carry labels — ``metrics.parquet`` and
    friends — are matched back to these by ``_label_for``.
    """
    out = {}
    for path in sorted(compare_dir.iterdir()):
        bt_dir = path / "backtest"
        if bt_dir.is_dir() and (bt_dir / "mu.parquet").exists():
            out[path.name] = bt_dir
    return out


def label_for(dirname: str, labels) -> str:
    """The strategy label whose flattened form is ``dirname``, else ``dirname``.

    The same flattening ``run_experiment._label_to_dirname`` applies, done here
    in reverse by trying every label the metrics table carries, so the printed
    names are the ones the spec used.
    """
    def flatten(label):
        return (str(label).replace(" ", "_").replace("(", "").replace(")", "")
                .replace("/", "-").replace("=", "")
                .replace("₃", "3").replace("μ", "mu"))

    for label in labels:
        if flatten(label) == dirname:
            return str(label)
    return dirname


def raw_spec_for(compare_dir: Path, spec_path: Path = None) -> dict:
    """The whole YAML of the spec that produced this directory, or ``{}``.

    With ``--spec`` the named file is read. Without it, the specs are scanned
    for the one whose ``output_subdir`` is this directory's name — which is how
    ``run_experiment`` chose the directory in the first place. Raw rather than
    ``load_spec``'d, because the two things read from it here — the holdout
    date and the ``standing_test`` block — are one of them outside the
    ``experiment:`` block the loader keeps.
    """
    candidates = [spec_path] if spec_path else sorted(SPEC_DIR.glob("*.yaml"))
    for path in candidates:
        try:
            raw = yaml.safe_load(Path(path).read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        experiment = raw.get("experiment", {})
        if spec_path or experiment.get("output_subdir") == compare_dir.name:
            return raw
    return {}


def holdout_from_spec(raw_spec: dict):
    """``evaluation.holdout_start``, or None — then the window cut is not reported."""
    experiment = raw_spec.get("experiment", {})
    return (experiment.get("evaluation") or {}).get("holdout_start")


def n_signals_from_spec(raw_spec: dict, label: str = None):
    """``standing_test.n_signals`` for ``label``, or None when undeclared.

    ``n_signals`` is a single number (applies to every strategy, the shape a
    spec with one hypothesis uses) or a mapping from hypothesis label to its
    own count (the shape a spec with several ``standing_test.hypotheses``
    uses, e.g. ``specs/alpha_vix_tilt.yaml``) — then only the rows named
    there get a bar, and each gets its own.
    """
    n_signals = (raw_spec.get("standing_test") or {}).get("n_signals")
    return n_signals.get(label) if isinstance(n_signals, dict) else n_signals


def rebalance_weeks(mu: pd.DataFrame) -> int:
    """The strategy's rebalance frequency in weeks, read off its own mu index.

    The median gap between consecutive rebalance dates. Taken from the data
    rather than from the spec so that the script needs no spec to run, and so
    that it cannot disagree with the file it is scoring.
    """
    if len(mu.index) < 2:
        return 1
    days = float(pd.Series(mu.index).diff().dt.days.median())
    return max(1, int(round(days / 7.0)))


def realized_irs(compare_dir: Path, label: str) -> dict:
    """``{benchmark: Info Ratio}`` for one strategy, from ``relative_metrics.parquet``.

    The primary benchmark's unsuffixed ``Info Ratio`` first, then one entry per
    ``extra_benchmarks`` group (``Info Ratio vs LO minvar tradable``). Empty
    when the evaluation has not been run or the strategy has no row — the
    Grinold-Kahn table then has nothing to compare its prediction against and
    says so with NaN.
    """
    path = compare_dir / "relative_metrics.parquet"
    if not path.exists():
        return {}
    table = pd.read_parquet(path)
    if label not in table.index:
        return {}
    row = table.loc[label]
    out = {}
    for column in table.columns:
        if column == "Info Ratio":
            out["benchmark"] = float(row[column])
        elif column.startswith("Info Ratio vs "):
            out[column[len("Info Ratio vs "):]] = float(row[column])
    return out


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _rule(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# The t-statistic columns of the printed tables, each of which gets a
# "clears the bar" column beside it when a multiple-comparison bar is set.
T_COLUMNS = ("t-stat", "IC t-stat", "NW t", "Timing t")


def with_bar(table: pd.DataFrame, bar) -> pd.DataFrame:
    """``table`` with a ``|t|>bar`` column after each t-statistic, or unchanged.

    The column is ``yes`` / ``no`` (blank where the t is NaN), so the printed
    table can be read against the corrected bar without doing the comparison
    by eye. Printing only: the saved parquet files never carry it.
    """
    if bar is None or table.empty:
        return table
    out = table.copy()
    for column in [c for c in T_COLUMNS if c in out.columns]:
        values = pd.to_numeric(out[column], errors="coerce")
        verdict = values.abs().gt(bar).map({True: "yes", False: "no"})
        verdict[values.isna()] = ""
        out.insert(out.columns.get_loc(column) + 1, f"|t|>{bar:.2f}", verdict,
                   allow_duplicates=True)
    return out


def print_strategy(label: str, tables: dict, irs: dict, bar=None) -> None:
    """One strategy's six tables, with the headline read out first."""
    headline = tables["headline"]
    _rule(f"ALPHA SIGNAL — {label}")
    t_value = headline.get('t-stat', float('nan'))
    bits = [f"IC {headline.get('IC', float('nan')):+.4f}",
            f"ICIR {headline.get('ICIR', float('nan')):+.3f}",
            f"t {t_value:+.2f}" + (f" (bar {bar:.2f})" if bar is not None else ""),
            f"TC {headline.get('TC', float('nan')):.3f}",
            f"factor corr {headline.get('Factor Corr', float('nan')):+.4f}"]
    print("  " + "   ".join(bits))
    print(f"  horizon {int(headline.get('Horizon', 1))}w, "
          f"breadth {headline.get('Breadth', float('nan')):.0f} names, "
          f"{int(headline.get('n', 0))} rebalances")
    if irs:
        print("  realized IR: "
              + ", ".join(f"{name} {value:+.3f}" for name, value in irs.items()))

    if not tables["factor_accuracy"].empty:
        print("\n-- Factor-forecast accuracy (h=1 week, block-bootstrap SEs) --")
        print(tables["factor_accuracy"].round(4).to_string())
    if not tables["premium_accuracy"].empty:
        print("\n-- Premium accuracy (levels, h=1 week): expected vs realized --")
        print(with_bar(tables["premium_accuracy"].round(5), bar).to_string())
    print("\n-- Decay: the same forecast against a longer realization --")
    print(with_bar(tables["by_horizon"].round(4), bar).to_string())
    print("\n-- By regime, evaluation window and calendar half --")
    print(with_bar(tables["by_group"].round(4), bar).to_string())
    print("\n-- Grinold-Kahn: IR = IC x sqrt(BR) x TC --")
    print(tables["grinold_kahn"].round(4).to_string())


# ---------------------------------------------------------------------------
# One strategy
# ---------------------------------------------------------------------------

def score_strategy(bt_dir: Path, weekly_returns, macro, holdout_start) -> dict:
    """Every table for one strategy, keyed by the name it is saved under."""
    signals = ad.load_signals(bt_dir)
    mu = signals["mu"]
    freq = rebalance_weeks(mu)
    groups = ad.group_masks(mu.index, macro=macro,
                            weekly_index=weekly_returns.index,
                            holdout_start=holdout_start, horizon=freq)
    forecast = signals.get("factor_forecast")
    return {
        "freq": freq,
        "headline": ad.headline(signals, weekly_returns, freq),
        "factor_accuracy": (ad.factor_accuracy(forecast, horizon=1)
                            if forecast is not None else pd.DataFrame()),
        "premium_accuracy": (ad.premium_accuracy(forecast, horizon=1)
                             if forecast is not None else pd.DataFrame()),
        "by_horizon": ad.by_horizon(signals, weekly_returns),
        "by_group": ad.by_group(signals, weekly_returns, groups, horizon=freq),
    }


def save_strategy(bt_dir: Path, tables: dict) -> None:
    """Write the six tables into the strategy directory, beside ``bt_dir``."""
    strategy_dir = bt_dir.parent
    tables["headline"].to_frame("value").to_parquet(strategy_dir / ad.SIGNAL_FILE)
    if not tables["factor_accuracy"].empty:
        tables["factor_accuracy"].to_parquet(strategy_dir / ad.FACTOR_ACCURACY_FILE)
    if not tables["premium_accuracy"].empty:
        tables["premium_accuracy"].to_parquet(strategy_dir / ad.PREMIUM_ACCURACY_FILE)
    tables["by_horizon"].to_parquet(strategy_dir / ad.BY_HORIZON_FILE)
    tables["by_group"].astype({"Dimension": str}).to_parquet(strategy_dir / ad.BY_GROUP_FILE)
    tables["grinold_kahn"].to_parquet(strategy_dir / ad.GRINOLD_KAHN_FILE)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signal-level diagnostics for an experiment's alpha models")
    parser.add_argument("experiment_dir", type=Path,
                        help="output/backtest_compare/<output_subdir>")
    parser.add_argument("--strategy", action="append", default=None,
                        help="Score only this strategy (label or directory "
                             "name); repeatable. Default: all of them.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Where returns_weekly.parquet and macro.parquet live")
    parser.add_argument("--spec", type=Path, default=None,
                        help="The experiment's spec, for evaluation.holdout_start. "
                             "Default: the spec whose output_subdir matches.")
    parser.add_argument("--holdout-start", default=None,
                        help="Override the holdout date rather than reading a spec")
    parser.add_argument("--n-signals", type=int, default=None,
                        help="Print the Bonferroni bar for this many signals "
                             "next to every t. Default: the spec's "
                             "standing_test.n_signals, else no bar.")
    args = parser.parse_args()

    compare_dir = args.experiment_dir
    if not compare_dir.is_dir():
        parser.error(f"{compare_dir} is not a directory")

    weekly_returns = pd.read_parquet(args.data_dir / "returns_weekly.parquet")
    macro_path = args.data_dir / "macro.parquet"
    macro = pd.read_parquet(macro_path) if macro_path.exists() else None
    raw_spec = raw_spec_for(compare_dir, args.spec)
    holdout_start = args.holdout_start or holdout_from_spec(raw_spec)
    # A scalar standing_test.n_signals (or --n-signals) applies to every
    # strategy and is announced once; a per-hypothesis mapping gives each row
    # its own bar instead, printed next to that row's t (see print_strategy).
    global_n_signals = args.n_signals or n_signals_from_spec(raw_spec)
    if global_n_signals:
        print(f"Multiple-comparison bar: |t| > "
              f"{ad.multiple_comparison_bar(global_n_signals):.2f} "
              f"(Bonferroni, {global_n_signals} signals, two-sided 5%).")

    metrics_path = compare_dir / "metrics.parquet"
    labels = (pd.read_parquet(metrics_path).index if metrics_path.exists()
              else pd.Index([]))

    found = strategy_dirs(compare_dir)
    if not found:
        print(f"No strategy in {compare_dir} has written mu.parquet — re-run the "
              f"backtest to produce the signal-level files.")
        return

    # The per-strategy tables honour ``--strategy``; the summary file never
    # does. ``alpha_metrics.parquet`` describes the experiment, so writing a
    # one-row version of it because one row was asked about would quietly throw
    # the others away.
    wanted = set(args.strategy or [])
    all_dirs = {label_for(dirname, labels): bt_dir
                for dirname, bt_dir in found.items()}
    all_freqs = {label: rebalance_weeks(pd.read_parquet(bt_dir / "mu.parquet"))
                 for label, bt_dir in all_dirs.items()}

    scored = 0
    for dirname, bt_dir in found.items():
        label = label_for(dirname, labels)
        if wanted and label not in wanted and dirname not in wanted:
            continue

        tables = score_strategy(bt_dir, weekly_returns, macro, holdout_start)
        headline = tables["headline"]
        # ``risk_only``'s mu is identically zero: no ranking to score, no
        # ranking to transfer, and no factor forecast. Say so once and move on
        # rather than print five tables of NaN.
        if pd.isna(headline.get("IC")) and pd.isna(headline.get("Factor Corr")):
            print(f"\n{label}: no alpha signal to score (mu carries no "
                  f"cross-sectional information).")
            continue

        irs = realized_irs(compare_dir, label)
        tables["grinold_kahn"] = ad.grinold_kahn(
            headline.get("IC", float("nan")), headline.get("TC", float("nan")),
            headline.get("Breadth", float("nan")), int(headline.get("K", 0) or 0),
            tables["freq"], irs.get("benchmark", float("nan")))

        save_strategy(bt_dir, tables)
        n_signals = args.n_signals or n_signals_from_spec(raw_spec, label)
        bar = ad.multiple_comparison_bar(n_signals) if n_signals else None
        print_strategy(label, tables, irs, bar)
        scored += 1

    if not scored:
        print(f"No strategy matched {args.strategy}.")
        return

    table = ad.alpha_metrics_table(all_dirs, weekly_returns, all_freqs)
    table.to_parquet(compare_dir / "alpha_metrics.parquet")
    _rule("ALPHA METRICS (all strategies)")
    print(table.round(4).to_string())
    print(f"\nSaved to {compare_dir}/alpha_metrics.parquet and each strategy's "
          f"strategy directory.")


if __name__ == "__main__":
    main()
