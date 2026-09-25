#!/usr/bin/env python
"""Which price series in the panel are not one company's price series?

The download keys on the *listing symbol*, and listing symbols get recycled.
For a handful of names the panel therefore holds two different instruments'
price levels inside the same weeks — TIE trades around $3 through 2014 with
scattered closes at $16,100, CBE around $68 with closes at $0.002 — and the
weekly returns that fall out of that are several hundred percent without a
market move behind them. A listing-*gap* test does not find it: the two levels
interleave rather than abut, so each one looks continuous and well populated,
and both halves sail through ``max_missing``.

Two more defects live in the same panel and want telling apart from that one:

* an **unadjusted corporate action**, where every close before some date is on
  a different scale from every close after it. This is what the incremental
  update used to leave behind when it appended new bars onto a history the
  vendor had since re-adjusted — BKNG's 2026-03-30 25:1 sat in the file that
  way, on a name that was an index member that week. ``update_data`` now
  reconciles its download overlap against the cache (see "Vendor
  re-adjustment" in ``pipeline/data/prices.py``), so this script is the
  after-the-fact check on that rather than the only line of defence.
* a **lone bad print**, one close from nowhere that the next day undoes.

All three show up as a close that is wildly out of line with the days around
it, so this script runs ``flag_price_discontinuities`` — every close against
the median of the surrounding month, the day itself excluded — and prints the
per-ticker report, marked up with what the universe filter would do about it:

    ticker  n_days  n_flags  frac  spike/shift  max_ratio  first..last  kind

``kind`` separates the three: ``spike`` if the level always came back (bad
prints, or the minority listing of an interleaved pair), ``shift`` if it never
did (a splice or an unadjusted action), ``mixed`` in between — which is the
signature of two interleaved listings, since whichever one is the local
majority keeps changing.

The last columns say whether the ticker is in the clean universe today, and
whether it is a current index member. A flagged *current member* is the row to
read first: it is either a false positive or a live data bug.

Before the report, one line lists the **stale columns**: tickers whose last
price is more than ``--stale-days`` before the end of the panel. The vendor
stops serving a symbol when it delists or changes ticker (BK became BNY on
2026-05-21), and the column simply ends, so a dead feed is otherwise
invisible. The backtest will not buy a name without a price within
``backtest.max_stale_days`` trading days of each rebalance (checked as of that
date), but a current member in this list means the membership or the ticker
map is out of date.

The first block is the **day coverage** of the last ten days: how many
tickers each day is priced for against the median of the 20 days before it. A
day under half is a partial vendor day, which the data layer drops on load and
asks for again on the next update (``prices.thin_price_days``).

Usage:
    python scripts/price_health.py
    python scripts/price_health.py --ratio 3 --window 41
    python scripts/price_health.py --dates TIE       # show the flagged closes
    python scripts/price_health.py --out health.parquet
    python scripts/price_health.py --stale-days 30
"""
import argparse
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data.prices import (  # noqa: E402
    DAY_COVERAGE_WINDOW,
    DISCONTINUITY_RATIO,
    DISCONTINUITY_WINDOW,
    MIN_DAY_COVERAGE,
    day_coverage,
    flag_price_discontinuities,
    price_discontinuity_mask,
)
from pipeline.data.universe import get_clean_universe, last_valid_date  # noqa: E402

OUTPUT_DIR = Path("output")


def _read(data_dir: Path, name: str):
    path = data_dir / name
    return pd.read_parquet(path) if path.exists() else None


def _context(data_dir: Path):
    """Per-ticker context the report is read against, as a frame."""
    constituents = _read(data_dir, "constituents.parquet")
    current = set(constituents["ticker"]) if constituents is not None else set()
    hist = _read(data_dir, "sp500_historical_constituents.parquet")
    last_in = hist.groupby("ticker")["date"].max() if hist is not None else pd.Series(dtype="datetime64[ns]")
    return current, last_in


def _annotate(report, weekly, universe, current, last_in):
    out = report.copy()
    out["in_universe"] = [t in set(universe) for t in out.index]
    out["member"] = ["current" if t in current else
                     (str(last_in[t].date()) if t in last_in.index else "never")
                     for t in out.index]
    if weekly is not None:
        out["max_abs_weekly"] = [
            round(float(weekly[t].abs().max()), 2)
            if t in weekly.columns and weekly[t].count() else float("nan")
            for t in out.index]
    return out


def _print_stale(prices, current, stale_days):
    """One line: the columns whose last price is ``stale_days`` before the panel end."""
    end = prices.index.max()
    last = last_valid_date(prices)
    stale = last[last < end - pd.Timedelta(days=stale_days)].sort_values()
    members = [t for t in stale.index if t in current]
    print(f"Stale columns: {len(stale)} tickers with no price in the last "
          f"{stale_days} days before {end.date()}"
          f"{' (current members: ' + ', '.join(members) + ')' if members else ''}")
    recent = stale[stale >= end - pd.Timedelta(days=365)]
    if len(recent):
        print("  within the last year: " + ", ".join(
            f"{t} {d.date()}" for t, d in recent.items()))


def _print_day_coverage(prices, n_days=10):
    """How many prices each of the last ``n_days`` carries, against the usual count.

    A day under ``MIN_DAY_COVERAGE`` of the trailing median is one the data
    layer drops on the next load (``prices.thin_price_days``); it is marked.
    """
    coverage = day_coverage(prices).tail(n_days)
    print(f"Day coverage, last {n_days} days (prices / median of the "
          f"{DAY_COVERAGE_WINDOW} days before; under {MIN_DAY_COVERAGE:g} is dropped):")
    for day, row in coverage.iterrows():
        ratio = row["count"] / row["reference"]
        mark = "  <<< partial, dropped on load" if ratio < MIN_DAY_COVERAGE else ""
        print(f"  {day.date()} {day.strftime('%a')}  {int(row['count']):>5} / "
              f"{row['reference']:>5.0f}  {ratio:>5.2f}{mark}")


def _print_report(report):
    if report.empty:
        print("No price discontinuities found.")
        return
    header = (f"{'ticker':<7}{'days':>6}{'flags':>7}{'frac':>8}{'spike':>7}"
              f"{'shift':>7}{'max_ratio':>13}  {'first':<11}{'last':<11}"
              f"{'kind':<7}{'univ':<6}{'member':<12}{'max|wk ret|':>12}")
    print(header)
    print("-" * len(header))
    for ticker, r in report.iterrows():
        print(f"{ticker:<7}{int(r['n_days']):>6}{int(r['n_flags']):>7}"
              f"{r['flag_fraction']:>7.2%}{int(r['n_spike']):>7}{int(r['n_shift']):>7}"
              f"{r['max_ratio']:>13,.1f}  {str(r['first_flag'].date()):<11}"
              f"{str(r['last_flag'].date()):<11}{r['kind']:<7}"
              f"{('yes' if r.get('in_universe') else 'no'):<6}"
              f"{str(r.get('member', '')):<12}"
              f"{r.get('max_abs_weekly', float('nan')):>12.2f}")


def _print_dates(prices, tickers, window, ratio, context=3):
    """The flagged closes themselves, with the days either side for scale."""
    mask = price_discontinuity_mask(prices[list(tickers)], window=window, ratio=ratio)
    for ticker in tickers:
        series = prices[ticker].dropna()
        flagged = mask[ticker].reindex(series.index).fillna(False)
        dates = series.index[flagged]
        print(f"\n=== {ticker}: {len(dates)} flagged closes")
        shown = set()
        for date in dates:
            i = series.index.get_loc(date)
            for j in range(max(0, i - context), min(len(series), i + context + 1)):
                if j in shown:
                    continue
                shown.add(j)
                mark = "  <<<" if flagged.iloc[j] else ""
                print(f"  {series.index[j].date()}  {series.iloc[j]:>16,.4f}{mark}")
            print("  ...")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="where output/data/prices.parquet lives")
    parser.add_argument("--window", type=int, default=DISCONTINUITY_WINDOW,
                        help="trading days around each close, the day excluded")
    parser.add_argument("--ratio", type=float, default=DISCONTINUITY_RATIO,
                        help="flag a close this many times off the surrounding median")
    parser.add_argument("--min-weeks", type=int, default=156)
    parser.add_argument("--max-missing", type=float, default=0.20)
    parser.add_argument("--min-price", type=float, default=1.0)
    parser.add_argument("--members-only", action="store_true",
                        help="only tickers that are current index members")
    parser.add_argument("--dates", nargs="*", default=None,
                        help="print the flagged closes for these tickers "
                             "(no names = every flagged ticker)")
    parser.add_argument("--stale-days", type=int, default=7,
                        help="list tickers with no price this many days before the panel end")
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the report to this parquet file")
    args = parser.parse_args()

    data_dir = Path(args.output_dir) / "data"
    prices = pd.read_parquet(data_dir / "prices.parquet")
    weekly = _read(data_dir, "returns_weekly.parquet")
    if weekly is None:
        weekly = prices.resample("W-FRI").last().pct_change()

    report = flag_price_discontinuities(prices, window=args.window, ratio=args.ratio)
    universe = get_clean_universe(prices, weekly, args.min_weeks, args.max_missing,
                                  args.min_price, max_discontinuities=None)
    current, last_in = _context(data_dir)
    report = _annotate(report, weekly, universe, current, last_in)
    if args.members_only:
        report = report[report["member"] == "current"]

    print(f"Price panel: {prices.shape[1]} tickers, {prices.shape[0]} days, "
          f"{prices.index.min().date()}..{prices.index.max().date()}")
    print(f"Test: |close / median of the surrounding {args.window} closes| > "
          f"{args.ratio:g}\n")
    _print_day_coverage(prices)
    print()
    _print_stale(prices, current, args.stale_days)
    print()
    _print_report(report)

    if report.empty:
        return 0

    flagged = list(report.index)
    print(f"\n{len(flagged)} tickers flagged; "
          f"{int(report['in_universe'].sum())} of them are in the clean universe "
          f"({len(universe)} names) with the check off.")
    members = [t for t in flagged if report.loc[t, "member"] == "current"]
    print(f"Current index members flagged: {members if members else 'none'}")

    print("\nWhat each action costs the clean universe:")
    for action in ("drop_ticker", "mask_days"):
        for k in (0, 1, 2, 5):
            kept = get_clean_universe(prices, weekly, args.min_weeks,
                                      args.max_missing, args.min_price,
                                      max_discontinuities=k,
                                      discontinuity_action=action,
                                      discontinuity_window=args.window,
                                      discontinuity_ratio=args.ratio)
            lost = sorted(set(universe) - set(kept))
            print(f"  {action:<12} max_discontinuities={k}: "
                  f"{len(kept)} names (-{len(lost)})"
                  f"{'  ' + ', '.join(lost) if lost else ''}")

    if args.dates is not None:
        wanted = args.dates or flagged
        _print_dates(prices, [t for t in wanted if t in prices.columns],
                     args.window, args.ratio)

    if args.out:
        report.to_parquet(args.out)
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
