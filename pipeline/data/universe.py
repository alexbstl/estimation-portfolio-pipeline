"""Returns computation, the vendor-quality universe, and point-in-time eligibility."""
import numpy as np
import pandas as pd

from .config import SYMBOL_MOVES, TICKER_ALIASES, TICKER_RENAMES
from .trading_calendar import incomplete_week
from .prices import (
    DISCONTINUITY_RATIO,
    DISCONTINUITY_WINDOW,
    apply_price_corrections,
    flag_price_discontinuities,
    mask_price_discontinuities,
)

DISCONTINUITY_ACTIONS = ("drop_ticker", "mask_days")


def _empty_report():
    """The shape ``flag_price_discontinuities`` returns when nothing flags."""
    return flag_price_discontinuities(pd.DataFrame(index=pd.DatetimeIndex([])))


def compute_returns(prices):
    """Daily and weekly (W-FRI, last observation) simple returns from prices.

    Only finished weeks: when the panel ends before its last week's final
    trading day (a Thursday run, say), that week's row — which would be
    labelled with the coming Friday and hold four days — is left out
    (``drop_incomplete_week``; audit A10). Its daily returns are kept.
    """
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    weekly, _ = drop_incomplete_week(weekly, prices.index)
    return daily, weekly


def drop_incomplete_week(weekly: pd.DataFrame, daily_index: pd.DatetimeIndex):
    """``(weekly without the unfinished last week, that week's label or None)``.

    The one statement of the partial-bar rule: the weekly panel holds finished
    weeks only, so no return, estimate or backtest week is built from a bar
    that has not closed. Whether the last week has closed is the exchange
    calendar's call (``trading_calendar.incomplete_week``): a panel ending on
    the Thursday before Good Friday is complete. The label is returned so the
    caller can keep the exclusion visible (``data["incomplete_week"]``).
    """
    label = incomplete_week(daily_index)
    if label is None or label not in weekly.index:
        return weekly, label
    return weekly.drop(index=label), label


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


def correct_price_panels(prices, daily_ret, weekly_ret, corrections=None):
    """Apply the dated price corrections, then recompute those names' returns.

    ``prices.PRICE_CORRECTIONS`` rescales a column's closes before a date
    (a vendor adjustment factor that was wrong); the returns across that date
    change with it, so the corrected columns' daily and weekly returns are
    recomputed from the corrected prices with ``compute_returns``. Nothing is
    written to disk. Returns ``(prices, daily_ret, weekly_ret)``.
    """
    prices, corrected = apply_price_corrections(prices, corrections)
    if not corrected:
        return prices, daily_ret, weekly_ret
    daily, weekly = compute_returns(prices[corrected])
    daily_ret, weekly_ret = daily_ret.copy(), weekly_ret.copy()
    daily_ret[corrected] = daily.reindex(daily_ret.index)
    weekly_ret[corrected] = weekly.reindex(weekly_ret.index)
    return prices, daily_ret, weekly_ret


# How long a price column may run past its former holder's last 10-K or 10-Q
# before it is taken to be somebody else's: a company reports for months after
# it stops trading (a final 10-K), rarely for a year.
RECYCLED_GRACE = pd.Timedelta(days=365)


def recycled_price_columns(prices, holders) -> pd.DataFrame:
    """Which recycled symbols' price columns belong to a different company.

    ``holders`` is ``fundamentals.former_holders``: each symbol the index held
    for a company that has since gone, with that company's membership window
    and last periodic report. The vendor serves a symbol's *current* holder only (no
    column in this set splices two companies; measured 2026-09-20), so a
    column is the index member's only if it has prices inside the window and
    stops when the member did. It is someone else's when

      * it holds no price inside the membership window, or
      * it keeps trading more than ``RECYCLED_GRACE`` after the former
        holder's last 10-K or 10-Q (the company was gone; the column was not).

    One row per symbol with a column: ``in_window`` (price days inside the
    window), ``prices_to``, ``last_report``, ``other_company`` (bool).
    """
    rows = []
    for h in holders.itertuples(index=False):
        if h.ticker not in prices.columns:
            continue
        column = prices[h.ticker].dropna()
        if column.empty:
            continue
        in_window = int(column.loc[h.window_start:h.window_end].size)
        outlived = (pd.notna(h.last_report)
                    and column.index.max() > h.last_report + RECYCLED_GRACE)
        rows.append({"ticker": h.ticker, "holder": h.holder, "in_window": in_window,
                     "prices_to": column.index.max(), "last_report": h.last_report,
                     "other_company": in_window == 0 or bool(outlived)})
    return pd.DataFrame(rows, columns=["ticker", "holder", "in_window", "prices_to",
                                       "last_report", "other_company"])


def mask_recycled_columns(prices, daily_ret, weekly_ret, holders):
    """Blank the price and return columns ``recycled_price_columns`` says are
    another company's. Returns ``(prices, daily_ret, weekly_ret, report)``.

    The ticker then has no data, so the universe filter drops it and the
    backtest never sees a return from a company it did not mean. Nothing is
    written to disk.
    """
    report = recycled_price_columns(prices, holders)
    wrong = list(report.loc[report["other_company"], "ticker"])
    if wrong:
        prices, daily_ret, weekly_ret = prices.copy(), daily_ret.copy(), weekly_ret.copy()
        for frame in (prices, daily_ret, weekly_ret):
            frame[[t for t in wrong if t in frame.columns]] = np.nan
    return prices, daily_ret, weekly_ret, report


def rename_tickers(table, renames=None, moves=None):
    """A membership table with its ``ticker`` column mapped to the panel's symbols.

    Two maps, in this order:

    1. ``renames``, by default ``config.TICKER_ALIASES`` (spelling variants
       such as ``BRKB`` for ``BRK-B``) together with ``config.TICKER_RENAMES``
       (ticker changes, ``BK`` -> ``BNY``), for every row.
    2. ``moves``, by default ``config.SYMBOL_MOVES``: a symbol that passed to
       another company, relabelled to its old holder's column on the rows
       dated before the move (``IR`` before 2020-03-02 is ``TT``), or dropped
       where no column holds the member (``JCI`` before 2016-09-30 is Johnson
       Controls Inc; the ``JCI`` column is then Tyco's). Each move matches the
       ticker as step 1 left it, so a row relabelled by one move is not seen
       by another. Only the historical table has a ``date`` column, so only it
       is touched.

    A table then listing one column twice on one date (both symbols of a
    change, both spellings, or an old holder's relabelled row beside its new
    symbol) keeps one row per ticker — per snapshot date in the historical
    table. ``None`` and tables without a ``ticker`` column pass through
    unchanged.
    """
    if table is None or "ticker" not in getattr(table, "columns", []):
        return table
    renames = {**TICKER_ALIASES, **TICKER_RENAMES} if renames is None else renames
    moves = SYMBOL_MOVES if moves is None else moves
    mapped = table.assign(ticker=table["ticker"].replace(renames))
    if "date" not in mapped.columns:
        return mapped.drop_duplicates(subset="ticker", keep="last").reset_index(drop=True)
    dates = pd.to_datetime(mapped["date"])
    written = mapped["ticker"].copy()
    for move in moves:
        moved = (written == move.symbol) & (dates < pd.Timestamp(move.before))
        mapped.loc[moved, "ticker"] = move.column
    mapped = mapped[mapped["ticker"].notna()]
    return mapped.drop_duplicates(subset=["date", "ticker"], keep="last").reset_index(drop=True)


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


def get_clean_universe(prices, max_discontinuities=0,
                       discontinuity_action="drop_ticker",
                       discontinuity_repair_max_fraction=0.05,
                       discontinuity_window=DISCONTINUITY_WINDOW,
                       discontinuity_ratio=DISCONTINUITY_RATIO,
                       verbose=False, return_report=False):
    """The superset of names the backtest may ever consider: every ticker the
    vendor served a price for, less those whose *series* is broken.

    This is the only full-sample filter left, and it is deliberately about the
    vendor series rather than the stock: a close more than
    ``discontinuity_ratio`` away from the median of the surrounding month is a
    recycled listing, an unadjusted split or a bad print, and no date's view of
    it is trustworthy. Whether a *stock* may be held — enough history, few
    gaps, a price above the floor — is decided at each rebalance date from the
    data up to that date (``eligible_at``, called by ``backtest.select_window``).
    Deciding it here, over the whole sample, let a later collapse or a later
    gap remove a company from every earlier year (audit A09).

    ``max_discontinuities`` is how many flagged closes a ticker may have;
    ``None`` turns the check off, the default 0 admits none (see
    ``flag_price_discontinuities``). ``discontinuity_action`` picks what
    happens to a flagged ticker:

    ``"drop_ticker"`` (default, conservative)
        Every ticker over ``max_discontinuities`` is dropped outright.
    ``"mask_days"``
        A ticker whose flags are all isolated *spikes* and cover at most
        ``discontinuity_repair_max_fraction`` of its closes has those days
        blanked instead; everything else is still dropped.

    The trade-off between them is a survivorship one. ``drop_ticker`` removes a
    name from the whole history because of a handful of bad days, which biases
    the cross-section toward names the vendor happened to serve cleanly;
    ``mask_days`` keeps the name and deletes only the evidence, which is right
    when the bad days really are a vendor artefact and wrong when they are the
    visible edge of a wholesale identity mix-up — and from the level test alone
    the two look identical. ``drop_ticker`` is the default because a dropped
    name costs a little breadth while a repaired-but-still-wrong name costs
    correctness, and because a *shift* is never repairable by masking anyway.

    Returns the surviving tickers as a sorted Index, or ``(universe, report)``
    when ``return_report`` is set — the report being the flagged-ticker frame,
    empty when the check is off, with a ``dropped`` boolean column saying which
    rows this call removed.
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
            report = flag_price_discontinuities(
                prices, window=discontinuity_window, ratio=discontinuity_ratio)
        dropped = sorted(report.index[report["n_flags"] > max_discontinuities])

    served = prices.columns[prices.notna().any()]
    universe = served.difference(dropped).sort_values()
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


def eligible_at(date, prices: pd.DataFrame, weekly_ret: pd.DataFrame, *,
                min_history_weeks, max_missing, min_price) -> pd.Series:
    """Which names may be held at ``date``, judged only on data up to ``date``.

    The stock-level eligibility rule, applied per rebalance date by
    ``backtest.select_window`` (``BacktestSpec.eligibility``). It used to be
    applied once over the whole sample, so data from *after* a date could
    remove a name from it — a 2020 collapse below the price floor erased the
    company from 2014 (audit A09). Each test now reads the panels cut at
    ``date``:

    * ``min_history_weeks`` — at least this many non-NaN weekly returns up to
      ``date`` (not necessarily contiguous). ``None`` or 0 is off.
    * ``max_missing`` — at most this fraction of missing daily prices inside
      the name's own listed span *as known at* ``date``: from its first price
      to its last price on or before ``date``. Rows before a listing or after
      the feed stopped are outside the span; internal gaps (halts, stale vendor
      rows) count. ``None`` or 1.0 is off.
    * ``min_price`` — the median of its prices up to ``date`` at or above the
      floor. ``None`` or 0 is off.

    A name the rule has nothing to judge on (no price yet) is ineligible.
    Returns a boolean Series over ``prices.columns``.
    """
    known = prices.loc[:date]
    eligible = pd.Series(True, index=prices.columns)
    if min_history_weeks:
        history = weekly_ret.loc[:date].count().reindex(prices.columns, fill_value=0)
        eligible &= history >= min_history_weeks
    if max_missing is not None and max_missing < 1.0:
        cols, frac = _missing_fraction_in_span(known)
        eligible &= pd.Series(frac <= max_missing, index=cols)
    if min_price:
        eligible &= known.median() >= min_price     # NaN (never priced) is False
    return eligible


def apply_universe_config(prices, daily_ret, weekly_ret, cfg, verbose=False,
                          former_holders=None):
    """Apply a ``DataConfig``'s price-health policy in one place.

    The three entry points in ``store.py`` (collect, update, load) all need
    the same thing: the superset universe (``get_clean_universe``: vendor-series
    defects only; stock eligibility is per date, ``eligible_at``), and — when the configured
    ``discontinuity_action`` is ``"mask_days"`` — price and return frames with
    the repaired days actually blanked, so what the backtest reads agrees with
    what the universe filter decided on.

    Dated vendor-factor corrections come first (``correct_price_panels``,
    DD's 2019-06-03); then, given ``former_holders``
    (``fundamentals.former_holders``), a recycled symbol's column that holds
    another company's prices is blanked (``mask_recycled_columns``); then
    ticker changes are spliced
    (``splice_renamed_panels``: the prices are joined and the renamed names'
    returns recomputed from them), so the filter and everything after it see
    one correct column per company.

    Returns ``(prices, daily_ret, weekly_ret, universe, price_health)``. Under
    the default ``"drop_ticker"`` the three frames come back unchanged apart
    from the splice.
    """
    prices, daily_ret, weekly_ret = correct_price_panels(prices, daily_ret, weekly_ret)
    if former_holders is not None and not former_holders.empty:
        prices, daily_ret, weekly_ret, recycled = mask_recycled_columns(
            prices, daily_ret, weekly_ret, former_holders)
        if verbose and recycled["other_company"].any():
            print(f"  Recycled symbols masked (another company's prices): "
                  f"{int(recycled['other_company'].sum())} columns")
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
        prices, max_discontinuities=cfg.max_discontinuities,
        verbose=verbose, return_report=True)
    return prices, daily_ret, weekly_ret, universe, health
