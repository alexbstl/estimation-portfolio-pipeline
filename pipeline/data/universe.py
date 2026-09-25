"""Returns computation and the clean-universe filter."""
import numpy as np
import pandas as pd

from .config import TICKER_ALIASES, TICKER_RENAMES
from .prices import (
    DISCONTINUITY_RATIO,
    DISCONTINUITY_WINDOW,
    flag_price_discontinuities,
    mask_price_discontinuities,
)

DISCONTINUITY_ACTIONS = ("drop_ticker", "mask_days")


def _empty_report():
    """The shape ``flag_price_discontinuities`` returns when nothing flags."""
    return flag_price_discontinuities(pd.DataFrame(index=pd.DatetimeIndex([])))


def compute_returns(prices):
    """Daily and weekly (W-FRI, last observation) simple returns from prices."""
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


def last_valid_date(frame: pd.DataFrame) -> pd.Series:
    """The date of each column's last non-NaN value (NaT for an empty column).

    The one definition of "when did this name last have a price". The vendor
    stops serving a symbol on delisting or a ticker change and the column just
    ends, so this is how a dead feed shows up in the price-health script, which
    reads it over the whole panel.
    """
    return pd.to_datetime(frame.apply(lambda column: column.last_valid_index()))


def splice_renamed_columns(frame: pd.DataFrame, renames=None) -> pd.DataFrame:
    """One column per company across a ticker change (``config.TICKER_RENAMES``).

    For each ``old -> new`` whose old column is present, the new column keeps
    its own values and takes the old column's where it has none; the old column
    is dropped. With no new column yet (the vendor has not been asked for it)
    this is a plain rename. Meant for the price panel: joining two return
    columns loses the return across the change, so returns are recomputed from
    the spliced prices instead (``splice_renamed_panels``).
    """
    renames = TICKER_RENAMES if renames is None else renames
    frame = frame.copy()
    for old, new in renames.items():
        if old not in frame.columns:
            continue
        if new in frame.columns:
            frame[new] = frame[new].combine_first(frame[old])
        else:
            frame[new] = frame[old]
        frame = frame.drop(columns=old)
    return frame


def splice_renamed_panels(prices, daily_ret, weekly_ret, renames=None):
    """Splice ticker changes in the prices, then recompute the spliced names' returns.

    Splicing each panel on its own cannot recover the return across the
    symbol boundary: neither listing has a price on both sides of it, so the
    joined return columns miss it (OLD at 100, NEW at 110 is a 10% week that
    neither column holds; audit R03). The spliced price column does hold both
    sides, so the returns of the renamed columns are recomputed from it with
    ``compute_returns``, the same function every other return comes from. The
    other columns are untouched.

    Returns ``(prices, daily_ret, weekly_ret)``.
    """
    renames = TICKER_RENAMES if renames is None else renames
    spliced = [new for old, new in renames.items() if old in prices.columns]
    prices = splice_renamed_columns(prices, renames)
    if not spliced:
        return prices, daily_ret, weekly_ret
    daily, weekly = compute_returns(prices[spliced])
    out = []
    for frame, fresh in ((daily_ret, daily), (weekly_ret, weekly)):
        frame = splice_renamed_columns(frame, renames)
        frame = frame.reindex(frame.index.union(fresh.index))
        frame[spliced] = fresh.reindex(frame.index)
        out.append(frame)
    return prices, out[0], out[1]


def rename_tickers(table, renames=None):
    """A membership table with its ``ticker`` column mapped to the panel's symbols.

    The default map is ``config.TICKER_ALIASES`` (spelling variants such as
    ``BRKB`` for ``BRK-B``) together with ``config.TICKER_RENAMES`` (ticker
    changes, ``BK`` -> ``BNY``). A table listing both symbols (the history
    before and after the change, or both spellings) would then list the
    company twice, so one row per ticker is kept — per snapshot date in the
    historical table, which has a ``date`` column. ``None`` and tables without
    a ``ticker`` column pass through unchanged.
    """
    if table is None or "ticker" not in getattr(table, "columns", []):
        return table
    renames = {**TICKER_ALIASES, **TICKER_RENAMES} if renames is None else renames
    key = ["date", "ticker"] if "date" in table.columns else ["ticker"]
    mapped = table.assign(ticker=table["ticker"].replace(renames))
    return mapped.drop_duplicates(subset=key, keep="last").reset_index(drop=True)


def _missing_fraction_in_span(prices):
    """Fraction of missing daily prices inside each ticker's own listed span.

    The span runs from a ticker's first valid price to its last, so internal
    gaps (halts, stale vendor data) count as missing while the rows before a
    ticker listed or after it delisted do not. Columns with no prices at all
    score 1.0.
    """
    observed = prices.notna().values
    n_obs = observed.sum(axis=0)
    n_rows = observed.shape[0]
    first = observed.argmax(axis=0)
    last = n_rows - 1 - observed[::-1].argmax(axis=0)
    span = np.where(n_obs > 0, last - first + 1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(span > 0, 1.0 - n_obs / np.maximum(span, 1), 1.0)
    return prices.columns, frac


def get_clean_universe(prices, weekly_ret, min_weeks, max_missing, min_price=1.0,
                       max_discontinuities=0, discontinuity_action="drop_ticker",
                       discontinuity_repair_max_fraction=0.05,
                       discontinuity_window=DISCONTINUITY_WINDOW,
                       discontinuity_ratio=DISCONTINUITY_RATIO,
                       verbose=False, return_report=False):
    """Tickers with enough weekly history, few gaps, a high enough price, and
    no price-level discontinuities.

    Four filters, all of which a ticker must pass:

    * ``min_weeks`` — at least this many non-NaN weekly returns (not
      necessarily contiguous).
    * ``max_missing`` — at most this fraction of missing daily prices,
      measured **within the ticker's own first-to-last valid price span**
      rather than over the full price index. The superset universe holds
      names that listed after ``start_date`` or delisted before the end; over
      the full history a 2018 IPO looks ~50% missing and would be dropped for
      no good reason. Measuring inside the listed span keeps internal gaps
      (trading halts, stale vendor rows) as missing while ignoring the
      not-yet-listed and post-delisting stretches.
    * ``min_price`` — median price (over non-NaN prices only, so late entrants
      aren't penalised) at or above the threshold.
    * ``max_discontinuities`` — at most this many closes that sit more than
      ``discontinuity_ratio`` away from the median of the surrounding month,
      which is what a recycled listing, an unadjusted split or a bad print
      leaves behind. ``None`` turns the check off entirely; the default 0
      admits no flagged close at all. See ``flag_price_discontinuities``.

    ``discontinuity_action`` picks what happens to a flagged ticker:

    ``"drop_ticker"`` (default, conservative)
        Every ticker over ``max_discontinuities`` is dropped outright.
    ``"mask_days"``
        A ticker whose flags are all isolated *spikes* and cover at most
        ``discontinuity_repair_max_fraction`` of its closes has those days
        blanked instead, and then faces the ordinary ``max_missing`` rule on
        what is left; everything else is still dropped.

    The trade-off between them is a survivorship one and it does not point the
    same way for every use. ``drop_ticker`` removes a name from the whole
    history because of a handful of bad days in one year of it, which biases
    the cross-section toward names the vendor happened to serve cleanly.
    ``mask_days`` keeps the name and deletes only the evidence, which is
    right when the bad days really are a vendor artefact and wrong when they
    are the visible edge of a wholesale identity mix-up — and from the level
    test alone the two look identical. ``drop_ticker`` is the default because
    a dropped name costs a little breadth while a repaired-but-still-wrong
    name costs correctness, and because a *shift* is never repairable by
    masking anyway (deleting the boundary day only moves it).

    Returns the surviving tickers as a sorted Index, or ``(universe, report)``
    when ``return_report`` is set — the report being the flagged-ticker frame
    described above, empty when the check is off, and carrying a
    ``dropped`` boolean column saying which rows this call actually removed.
    """
    if discontinuity_action not in DISCONTINUITY_ACTIONS:
        raise ValueError(
            f"discontinuity_action must be one of {DISCONTINUITY_ACTIONS}, "
            f"got {discontinuity_action!r}")

    report = None
    dropped = []
    if max_discontinuities is not None:
        report = flag_price_discontinuities(
            prices, window=discontinuity_window, ratio=discontinuity_ratio)
        if discontinuity_action == "mask_days" and not report.empty:
            prices = mask_price_discontinuities(
                prices, report, max_fraction=discontinuity_repair_max_fraction,
                window=discontinuity_window, ratio=discontinuity_ratio)
            # The weekly returns handed in were computed from the unrepaired
            # prices, so the ones that changed have to be recomputed or the
            # min_weeks test would score a ticker on days that no longer exist.
            repaired = [t for t in report.index if t in prices.columns]
            _, repaired_weekly = compute_returns(prices[repaired])
            weekly_ret = weekly_ret.copy()
            weekly_ret[repaired] = repaired_weekly.reindex(weekly_ret.index)
            report = flag_price_discontinuities(
                prices, window=discontinuity_window, ratio=discontinuity_ratio)
        dropped = sorted(report.index[report["n_flags"] > max_discontinuities])

    # Require at least min_weeks of non-NaN weekly returns (not necessarily contiguous)
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    universe = valid_history
    # Gap filter: missing prices inside the ticker's listed span
    if max_missing is not None and max_missing < 1.0:
        cols, frac = _missing_fraction_in_span(prices)
        few_gaps = cols[frac <= max_missing]
        universe = universe.intersection(few_gaps)
    # Penny stock filter: exclude tickers with median price below threshold
    # (median over non-NaN prices only, so late entrants aren't penalized)
    if min_price > 0:
        median_prices = prices.median()
        above_min = median_prices[median_prices >= min_price].index
        universe = universe.intersection(above_min)
    # Price-health filter: drop what the level test still flags
    if dropped:
        universe = universe.difference(dropped)

    universe = universe.sort_values()
    if report is not None and not report.empty:
        report = report.assign(dropped=[t in set(dropped) for t in report.index])
    if verbose and report is not None and not report.empty:
        print(f"  Price discontinuities: {len(report)} tickers flagged "
              f"(ratio > {discontinuity_ratio:g} vs the surrounding "
              f"{discontinuity_window}-day median), "
              f"{len(dropped)} over max_discontinuities={max_discontinuities}")
        for ticker, row in report.iterrows():
            mark = "drop" if ticker in dropped else "keep"
            print(f"    {mark} {ticker:<6} {int(row['n_flags']):>4} flags "
                  f"({row['flag_fraction']:.1%}, {row['kind']}, "
                  f"max {row['max_ratio']:,.0f}x, "
                  f"{row['first_flag'].date()}..{row['last_flag'].date()})")
    if return_report:
        return universe, (report if report is not None else _empty_report())
    return universe


def apply_universe_config(prices, daily_ret, weekly_ret, cfg, verbose=False):
    """Apply a ``DataConfig``'s universe and price-health policy in one place.

    The three entry points in ``store.py`` (collect, update, load) all need
    the same thing: the clean universe, and — when the configured
    ``discontinuity_action`` is ``"mask_days"`` — price and return frames with
    the repaired days actually blanked, so what the backtest reads agrees with
    what the universe filter decided on.

    Ticker changes are spliced first (``splice_renamed_panels``: the prices
    are joined and the renamed names' returns recomputed from them), so the
    filter and everything after it see one column per company.

    Returns ``(prices, daily_ret, weekly_ret, universe, price_health)``. Under
    the default ``"drop_ticker"`` the three frames come back unchanged apart
    from the splice.
    """
    prices, daily_ret, weekly_ret = splice_renamed_panels(prices, daily_ret, weekly_ret)
    if (cfg.max_discontinuities is not None
            and cfg.discontinuity_action == "mask_days"):
        repaired = mask_price_discontinuities(
            prices, max_fraction=cfg.discontinuity_repair_max_fraction)
        changed = (prices.notna() & repaired.isna()).any()
        changed = list(changed[changed].index)
        if changed:
            if verbose:
                n = int((prices[changed].notna() & repaired[changed].isna()).sum().sum())
                print(f"  Price discontinuities: masked {n} closes on "
                      f"{len(changed)} tickers ({', '.join(changed)})")
            prices = repaired
            daily_ret, weekly_ret = compute_returns(prices)
    # The repair, if any, is already in ``prices``, so the filter itself only
    # has to drop what survived it — asking it to mask again would redo the
    # same converged work for the same answer.
    universe, health = get_clean_universe(
        prices, weekly_ret, cfg.min_weeks, cfg.max_missing, cfg.min_price,
        max_discontinuities=cfg.max_discontinuities,
        verbose=verbose, return_report=True)
    return prices, daily_ret, weekly_ret, universe, health
