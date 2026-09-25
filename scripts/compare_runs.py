#!/usr/bin/env python
"""Compare one metric of a comparison spec across two finished runs.

Written for audit R05: the validator asked that a model-ranking claim be
reproducible from checked-in code rather than from a one-off notebook cell.
Given two experiment output directories — typically a `before/<subdir>`
snapshot taken before a code change and the live `output/backtest_compare/
<subdir>` produced after it — this prints, for every base "book" found among
the strategy names, a table of before/after values and their within-book
ranks, the Spearman correlation of the two rank orders, and which row is best
on each side. A code change that only fixes a bug should leave these rank
orders and the best row alone; a change of the same size that does not is a
weakened or reversed ranking claim, which is the thing worth catching.

BASE-BOOK DETECTION. A spec names its rows "<book> <letter> <description>"
for a setting and "<book>" alone for the row that setting is priced against
(e.g. "GE 1.25 RA3" / "GE 1.25 RA3 B corr25"), but how many trailing tokens
that suffix takes is not fixed — zero, one, two or three, depending on the
spec — so splitting a fixed number of trailing tokens off (as
`scripts/half_sample_risk.py --group-token` does for the older, uniformly-
suffixed specs) does not work here. What IS fixed is that every book in
`specs/*_compare.yaml` is drawn from a small vocabulary: the deployed
champion and its gross-exposure sibling ("GE <gross> RA<n>"), the two
minimum-variance floors ("LO minvar...", "LS minvar..."), a plain-RA minvar
row used by one older spec ("LO RA<n>"), and the two benchmarks. `--group-
regex` overrides this with a custom pattern (a named group `base`) for a
spec this vocabulary does not cover.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent

# Ordered: the first pattern that matches a row name wins. Each producing a
# canonical label, so that "LS minvar unconstrained" and "LS minvar unc B
# corr25" land in the same book despite spelling the qualifier differently.
_BASE_PATTERNS = [
    (re.compile(r"^GE\s+([\d.]+)\s+RA(\d+)\b"), lambda m: f"GE {m.group(1)} RA{m.group(2)}"),
    (re.compile(r"^LO\s+RA(\d+)\b"), lambda m: f"LO RA{m.group(1)}"),
    (re.compile(r"^LO\s+minvar\b"), lambda m: "LO minvar"),
    (re.compile(r"^LS\s+minvar\b"), lambda m: "LS minvar"),
    (re.compile(r"^(\w+)\s+Benchmark$"), lambda m: f"{m.group(1)} Benchmark"),
]

# Metrics read as a calibration ratio centred on 1 (best = closest to 1),
# scored as |x - 1| and ranked ascending. "Vol Bias" is named explicitly in
# the audit's brief; every "...Bias..." column in risk_metrics.parquet
# (Factor Bias Min/Max/Median) and "MZ Slope" are the same kind of number.
def _is_centered_metric(metric: str) -> bool:
    return "bias" in metric.lower() or metric == "MZ Slope"

# Metrics where a smaller number is unambiguously better.
_LOWER_IS_BETTER = {
    "QLIKE", "% Out [0.8,1.25]", "Ann. Vol", "Avg Turnover", "Med Turnover",
    "Forced Turnover", "ST Turnover %", "ST Weight %", "Avg HHI", "Avg Gini",
    "Hist VaR (5%)", "Hist ES (5%)", "CF VaR (5%)", "CF ES (5%)",
    "t VaR (5%)", "t ES (5%)", "FHS VaR (5%)", "FHS ES (5%)",
}


def default_base(name: str) -> str | None:
    """The book a strategy name belongs to, or None if it matches no known book."""
    for pattern, canon in _BASE_PATTERNS:
        m = pattern.match(name)
        if m:
            return canon(m)
    return None


def regex_base(name: str, pattern: re.Pattern) -> str | None:
    m = pattern.search(name)
    if not m:
        return None
    return m.group("base") if "base" in pattern.groupindex else m.group(0)


def load_metric(run_dir: Path, metric: str) -> pd.Series:
    """The requested column, read from whichever of the two tables has it."""
    frames = []
    for fname in ("metrics.parquet", "risk_metrics.parquet"):
        path = run_dir / fname
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(f"no metrics.parquet or risk_metrics.parquet under {run_dir}")
    for frame in frames:
        if metric in frame.columns:
            return frame[metric]
    available = sorted(set().union(*(f.columns for f in frames)))
    raise KeyError(f"{metric!r} not found under {run_dir}; available columns: {available}")


def score(values: pd.Series, metric: str, ascending: bool | None) -> tuple[pd.Series, bool]:
    """The transformed, ranked quantity for `metric`, and the direction used."""
    if ascending is None:
        if _is_centered_metric(metric):
            ascending = True
        elif metric in _LOWER_IS_BETTER:
            ascending = True
        else:
            ascending = False
    transformed = (values - 1).abs() if _is_centered_metric(metric) else values
    return transformed, ascending


def build_table(before: pd.Series, after: pd.Series, metric: str,
                base_fn, ascending: bool | None) -> dict[str, pd.DataFrame]:
    """One frame per book: Variant, Before, After, Rank Before, Rank After."""
    names = sorted(set(before.index) | set(after.index))
    books: dict[str, list[str]] = {}
    unmatched = []
    for name in names:
        base = base_fn(name)
        if base is None:
            unmatched.append(name)
            continue
        books.setdefault(base, []).append(name)

    if unmatched:
        print(f"(not grouped, no book matched: {', '.join(unmatched)})", file=sys.stderr)

    transformed_before, asc = score(before, metric, ascending)
    transformed_after, _ = score(after, metric, asc)

    tables = {}
    for base, rows in books.items():
        rows = sorted(rows)
        frame = pd.DataFrame(index=rows, columns=["Before", "After"], dtype=float)
        frame["Before"] = before.reindex(rows)
        frame["After"] = after.reindex(rows)
        frame["Rank Before"] = transformed_before.reindex(rows).rank(ascending=asc, method="min")
        frame["Rank After"] = transformed_after.reindex(rows).rank(ascending=asc, method="min")
        frame.index.name = "Strategy"
        tables[base] = frame
    return tables


def summarize(base: str, frame: pd.DataFrame) -> str:
    """Rank correlation and the best row on each side, for one book."""
    both = frame.dropna(subset=["Rank Before", "Rank After"])
    if len(both) >= 2:
        rho, _ = spearmanr(both["Rank Before"], both["Rank After"])
        rho_str = f"{rho:.3f}"
    else:
        rho_str = "n/a (fewer than 2 rows in common)"
    best_before = frame["Rank Before"].idxmin() if frame["Rank Before"].notna().any() else "n/a"
    best_after = frame["Rank After"].idxmin() if frame["Rank After"].notna().any() else "n/a"
    verdict = "same" if best_before == best_after else "CHANGED"
    return (f"  Spearman rank correlation: {rho_str}\n"
            f"  Best before: {best_before}\n"
            f"  Best after:  {best_after}  [{verdict}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before_dir", type=Path,
                        help="e.g. audit/2026-09-24/artifacts/before/<subdir>")
    parser.add_argument("after_dir", type=Path,
                        help="e.g. output/backtest_compare/<subdir>, or an after/ snapshot")
    parser.add_argument("--metric", default="Sharpe",
                        help='column from metrics.parquet or risk_metrics.parquet '
                             '(e.g. "Vol Bias", "QLIKE", "MZ Slope", "Factor Bias Max")')
    parser.add_argument("--group-regex", default=None,
                        help='regex with a named group "base" (or, with no named '
                             'group, the whole match) identifying the book a row '
                             'belongs to; overrides the built-in book vocabulary')
    parser.add_argument("--ascending", action=argparse.BooleanOptionalAction, default=None,
                        help="rank direction; default is inferred from --metric")
    args = parser.parse_args()

    before = load_metric(args.before_dir, args.metric)
    after = load_metric(args.after_dir, args.metric)

    if args.group_regex:
        pattern = re.compile(args.group_regex)
        base_fn = lambda name: regex_base(name, pattern)
    else:
        base_fn = default_base

    tables = build_table(before, after, args.metric, base_fn, args.ascending)
    if not tables:
        print("No rows matched a known book; pass --group-regex.")
        return 1

    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.4f}")
    for base in sorted(tables):
        frame = tables[base]
        print(f"\n=== {base} ({args.metric}) ===\n")
        print(frame.to_string())
        print()
        print(summarize(base, frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
