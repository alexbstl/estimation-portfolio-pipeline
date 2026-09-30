"""Quarterly EPS and standardized unexpected earnings (SUE) from the cached EDGAR facts.

The input of Stage D's ``earnings_drift`` estimator
(``pipeline/returns/earnings_drift.py``; pre-registration in
``docs/stage_d_preregistration.md``). One row per company-quarter::

    SUE_q = (EPS_q - EPS_{q-4}) / sd(EPS_k - EPS_{k-4},  k = q-8 .. q-1)

Bernard & Thomas (1989), Foster, Olsen & Shevlin (1984): the seasonal random
walk is the expectation, and the surprise is measured in units of how much that
seasonal difference has varied over the previous two years.

**Nothing is downloaded.** The company facts are read from the cache
``pipeline.data.fundamentals`` already keeps (``output/cache/edgar/
companyfacts/``), and the filers are the ones ``fundamentals.parquet`` already
resolved — one ``(ticker, cik, valid_from, valid_to)`` identity per row, which
is how the identity chains and the recycled-symbol overrides reach this file
without being re-derived.

What each quarter's EPS is, in order of preference:

``eps``            ``us-gaap:EarningsPerShareDiluted`` for the three months, as
                   first reported (the earliest 10-Q or 10-K that carries it).
``ni_over_shares`` where no diluted EPS was tagged: ``NetIncomeLoss`` over
                   ``WeightedAverageNumberOfDilutedSharesOutstanding``, both for
                   the same three months.
``q4_derived``     the fourth fiscal quarter, which most filers never tag on
                   its own: the fiscal year's value (10-K) minus the three
                   quarters inside that year, all on one split basis.

**Splits.** A first-reported EPS is on its own filing's share basis, so a 4-for-1
split between two quarters would read as earnings falling by three quarters. Each
quarter is put on one basis with the split history read off the diluted share
counts, by the rule ``fundamentals.split_adjust_shares`` already uses
(``_split_ratio`` on consecutive counts). The basis chosen is the latest one,
which looks like information from the future and is not: SUE is a ratio of EPS
differences, so a factor common to every quarter cancels, and only the splits
*between* the quarters being compared — filed before the SUE's own filing —
enter it. ``tests/test_earnings.py`` checks exactly that, by recomputing every
SUE on the history truncated at its filing date.

**Point in time.** Each row is dated by the filing that completed it
(``filed``): the quarter's own 10-Q, or the 10-K for a derived fourth quarter.
Every input to a row's SUE has a filing date on or before it; an input first
reported later (a restated history, a late filer) is left out rather than let
in. The seasonal history is never formed across a change of filer: each
identity's quarters stand alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .fundamentals import ANNUAL_DAYS, PRIOR_YEAR_DAYS, _read_cache, _split_ratio

# A three-month fact spans a quarter: 13 weeks is 91 days, and 52/53-week
# fiscal calendars move the ends by a few days either way.
QUARTER_DAYS = (80, 100)

# The forms whose facts count as first reports. Amendments (10-Q/A, 10-K/A)
# restate; they are not what the market first saw.
PERIODIC_FORMS = ("10-Q", "10-K")

EPS_CONCEPT = ("EarningsPerShareDiluted", "USD/shares")
NET_INCOME_CONCEPT = ("NetIncomeLoss", "USD")
DILUTED_SHARES_CONCEPT = ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares")

# The SUE's denominator: the sample SD of the previous eight seasonal
# differences (two years), of which at least six must exist.
SUE_QUARTERS = 8
SUE_MIN_QUARTERS = 6

# Which quarter ends count as "the previous eight": a quarter is ~91 days, so
# eight of them end within ~730 days before this one. The window is widened by
# a fortnight at the far end for 52/53-week calendars, and starts after the
# nearest possible previous quarter end.
PREVIOUS_QUARTERS_DAYS = (60, 745)

COLUMNS = ["ticker", "cik", "end", "filed", "eps", "source", "seasonal_diff",
           "sue", "valid_from", "valid_to"]


# ---------------------------------------------------------------------------
# One company's facts -> its quarters
# ---------------------------------------------------------------------------

def period_facts(facts: dict, concept: str, unit: str, days: tuple) -> pd.DataFrame:
    """First reports of one ``us-gaap`` concept over periods ``days`` long.

    ``(end, start, filed, value)``, one row per period end: among the 10-Q /
    10-K facts for a period of that length, the one filed earliest (what the
    market first saw). A document that reports the concept in another unit
    contributes nothing, as in ``fundamentals._concept_series``.
    """
    entries = (facts.get("facts", {}).get("us-gaap", {})
                    .get(concept, {}).get("units", {}).get(unit, []))
    first = {}
    for entry in entries:
        if entry.get("form") not in PERIODIC_FORMS:
            continue
        start, end, filed, value = (entry.get("start"), entry.get("end"),
                                    entry.get("filed"), entry.get("val"))
        if not (start and end and filed) or value is None:
            continue
        start, end, filed = pd.Timestamp(start), pd.Timestamp(end), pd.Timestamp(filed)
        if not days[0] <= (end - start).days <= days[1]:
            continue
        if end not in first or filed < first[end][1]:
            first[end] = (start, filed, float(value))
    frame = pd.DataFrame([(end, *rest) for end, rest in first.items()],
                         columns=["end", "start", "filed", "value"])
    return frame.sort_values("end").reset_index(drop=True)


def _one_period_eps(eps: pd.DataFrame, income: pd.DataFrame,
                    shares: pd.DataFrame) -> pd.DataFrame:
    """EPS per period end, with the fallback -> ``(end, start, filed, eps, shares, source)``.

    Diluted EPS where it was tagged; otherwise net income over diluted shares
    for the same period, dated by the later of the two filings. ``shares`` is
    the period's diluted share count, carried for the split detection; NaN
    where the filer did not tag one.
    """
    by_end = {}
    for row in eps.itertuples():
        by_end[row.end] = [row.start, row.filed, row.value, "eps"]
    share_at = {row.end: (row.filed, row.value) for row in shares.itertuples()}
    for row in income.itertuples():
        if row.end in by_end or row.end not in share_at:
            continue
        filed, count = share_at[row.end]
        if count > 0:
            by_end[row.end] = [row.start, max(row.filed, filed), row.value / count,
                               "ni_over_shares"]
    rows = [(end, start, filed, value, share_at.get(end, (None, np.nan))[1], source)
            for end, (start, filed, value, source) in by_end.items()]
    frame = pd.DataFrame(rows, columns=["end", "start", "filed", "eps", "shares", "source"])
    return frame.sort_values("end").reset_index(drop=True)


def split_factors(shares: pd.Series) -> np.ndarray:
    """The factor putting each period's per-share numbers on the latest basis.

    ``shares`` is the diluted share count per period, in period order (NaN
    where unknown). A consecutive pair of known counts whose ratio is a
    recognisable split (``fundamentals._split_ratio``) is a split between them;
    the factor of a period is the product of every split after it, exactly as
    ``fundamentals.split_adjust_shares`` computes it for share counts. A
    per-share number is *divided* by it. A period with no count of its own
    takes the basis of the next period that has one.
    """
    values = shares.to_numpy(dtype=float)
    factor = np.ones(len(values))
    later = np.nan                      # the next known count after position i
    running = 1.0
    for i in range(len(values) - 1, -1, -1):
        factor[i] = running
        if np.isfinite(values[i]) and values[i] > 0:
            if np.isfinite(later):
                running *= _split_ratio(later / values[i])
                factor[i] = running
            later = values[i]
    return factor


def company_quarters(facts: dict) -> pd.DataFrame:
    """One filer's fiscal quarters -> ``(end, filed, eps, source)`` on one split basis.

    The three-month periods it reported, plus a derived fourth quarter for every
    fiscal year whose last quarter was not tagged: ``FY - (Q1 + Q2 + Q3)``, the
    three being the quarters that end inside the fiscal year, all three
    required. Dated by the 10-K. Split-adjusted before the subtraction, so a
    split during the year does not leak into Q4.
    """
    quarters = _one_period_eps(period_facts(facts, *EPS_CONCEPT, QUARTER_DAYS),
                               period_facts(facts, *NET_INCOME_CONCEPT, QUARTER_DAYS),
                               period_facts(facts, *DILUTED_SHARES_CONCEPT, QUARTER_DAYS))
    years = _one_period_eps(period_facts(facts, *EPS_CONCEPT, ANNUAL_DAYS),
                            period_facts(facts, *NET_INCOME_CONCEPT, ANNUAL_DAYS),
                            period_facts(facts, *DILUTED_SHARES_CONCEPT, ANNUAL_DAYS))
    # A fiscal year with its own tagged fourth quarter needs no derivation.
    years = years[~years["end"].isin(quarters["end"])]
    years = years.assign(kind="year")
    periods = pd.concat([quarters.assign(kind="quarter"), years], ignore_index=True)
    if periods.empty:
        return pd.DataFrame(columns=["end", "filed", "eps", "source"])
    periods = periods.sort_values(["end", "kind"]).reset_index(drop=True)
    periods["eps"] = periods["eps"] / split_factors(periods["shares"])

    rows = [periods[periods["kind"] == "quarter"][["end", "filed", "eps", "source"]]]
    quarter_rows = periods[periods["kind"] == "quarter"]
    derived = []
    for year in periods[periods["kind"] == "year"].itertuples():
        inside = quarter_rows[(quarter_rows["end"] > year.start)
                              & (quarter_rows["end"] < year.end)]
        if len(inside) != 3:
            continue
        derived.append((year.end, max(year.filed, inside["filed"].max()),
                        year.eps - inside["eps"].sum(), "q4_derived"))
    rows.append(pd.DataFrame(derived, columns=["end", "filed", "eps", "source"]))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values("end").reset_index(drop=True)


def standardized_surprise(quarters: pd.DataFrame) -> pd.DataFrame:
    """Add ``seasonal_diff`` and ``sue`` to a filer's quarters. See the module docstring.

    ``seasonal_diff`` needs the quarter ending one fiscal year earlier
    (``fundamentals.PRIOR_YEAR_DAYS`` before, the one closest to 365 days),
    first reported no later than this quarter was. ``sue`` divides it by the
    sample SD of the seasonal differences of the previous eight quarters —
    only those filed on or before this quarter's own filing, and at least
    ``SUE_MIN_QUARTERS`` of them.
    """
    q = quarters.sort_values("end").reset_index(drop=True).copy()
    end_day = pd.DatetimeIndex(q["end"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    filed = pd.DatetimeIndex(q["filed"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    eps = q["eps"].to_numpy(dtype=float)

    diff = np.full(len(q), np.nan)
    for i in range(len(q)):
        gap = end_day[i] - end_day
        year_ago = np.flatnonzero((gap >= PRIOR_YEAR_DAYS[0]) & (gap <= PRIOR_YEAR_DAYS[1])
                                  & (filed <= filed[i]))
        if len(year_ago):
            j = year_ago[np.argmin(np.abs(gap[year_ago] - 365))]
            diff[i] = eps[i] - eps[j]

    sue = np.full(len(q), np.nan)
    for i in range(len(q)):
        if not np.isfinite(diff[i]):
            continue
        age = end_day[i] - end_day
        prior = ((age >= PREVIOUS_QUARTERS_DAYS[0]) & (age <= PREVIOUS_QUARTERS_DAYS[1])
                 & np.isfinite(diff) & (filed <= filed[i]))
        history = diff[prior][-SUE_QUARTERS:]
        if len(history) < SUE_MIN_QUARTERS:
            continue
        sd = float(np.std(history, ddof=1))
        if sd > 0:
            sue[i] = diff[i] / sd
    q["seasonal_diff"] = diff
    q["sue"] = sue
    return q


# ---------------------------------------------------------------------------
# Every identity in fundamentals.parquet -> the long frame
# ---------------------------------------------------------------------------

def earnings_surprises(fundamentals: pd.DataFrame, cache_dir) -> pd.DataFrame:
    """The long SUE frame, ``COLUMNS``, for every identity in ``fundamentals``.

    Each ``(ticker, cik, valid_from, valid_to)`` is one filer's claim on a
    ticker. Its quarters are read from the cached company facts
    (``<cache_dir>/companyfacts/CIK##########.json.gz``) and cut at
    ``valid_to``, since an old registrant often keeps filing after its ticker
    moved on. They are *not* cut at ``valid_from``: the quarters before it are
    that same filer's own history, which the SUE's denominator needs. Whoever
    reads the frame masks by the two dates (``earnings_drift`` does). A filer
    with no cached facts contributes nothing.
    """
    cache_dir = Path(cache_dir)
    identities = (fundamentals[["ticker", "cik", "valid_from", "valid_to"]]
                  .dropna(subset=["cik"]).drop_duplicates())
    frames = []
    for row in identities.itertuples(index=False):
        facts = _read_cache(cache_dir / "companyfacts" / f"CIK{int(row.cik):010d}.json.gz")
        if not facts:
            continue
        quarters = company_quarters(facts)
        if pd.notna(row.valid_to):
            quarters = quarters[quarters["filed"] <= row.valid_to]
        if quarters.empty:
            continue
        frame = standardized_surprise(quarters)
        frames.append(frame.assign(ticker=row.ticker, cik=int(row.cik),
                                   valid_from=row.valid_from, valid_to=row.valid_to))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(frames, ignore_index=True)[COLUMNS]
    return out.sort_values(["ticker", "filed", "end"]).reset_index(drop=True)


DEFAULT_OUTPUT = Path("output/data/earnings_surprises.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the quarterly SUE panel from the cached EDGAR company facts")
    parser.add_argument("--data-dir", type=Path, default=Path("output/data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("output/cache/edgar"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fundamentals = pd.read_parquet(args.data_dir / "fundamentals.parquet")
    frame = earnings_surprises(fundamentals, args.cache_dir)
    frame.to_parquet(args.out)
    print(f"{len(frame)} company-quarters, {frame['ticker'].nunique()} tickers, "
          f"{frame['sue'].notna().sum()} with a SUE -> {args.out}")
    print(frame["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
