"""Daily close price downloads.

Sources:
  - yfinance (default): free, no auth needed, rate-limited
  - alpaca: REST API (requires ALPACA_API_KEY + ALPACA_SECRET_KEY env vars)

``merge_price_sources`` combines the two: yfinance supplies the long history
and Alpaca is trusted wherever it has a value.
"""
import os
import re
import time
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ALPACA_DATA_URL = "https://data.alpaca.markets"
ALPACA_BATCH_SIZE = 50  # Alpaca multi-symbol limit


# ---------------------------------------------------------------------------
# yfinance
# ---------------------------------------------------------------------------

def download_prices(tickers, start, batch_size=20, pause=1.0, retries=2):
    """Download prices in small batches with pauses to avoid rate limits."""
    all_prices = []
    n_batches = (len(tickers) + batch_size - 1) // batch_size
    failed = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"  Batch {batch_num}/{n_batches} ({len(batch)} tickers)...", end="", flush=True)
        ok = False
        for attempt in range(retries + 1):
            try:
                raw = yf.download(batch, start=start, auto_adjust=True,
                                  progress=False, ignore_tz=True, threads=False)
                if not raw.empty:
                    if isinstance(raw.columns, pd.MultiIndex):
                        prices = raw["Close"]
                    else:
                        prices = raw[["Close"]]
                        if len(batch) == 1:
                            prices.columns = [batch[0]]
                    all_prices.append(prices)
                    got = prices.shape[1] if prices.ndim == 2 else 1
                    print(f" got {got}", flush=True)
                else:
                    print(f" empty", flush=True)
                ok = True
                break
            except Exception as e:
                if attempt < retries:
                    print(f" retry {attempt+1}...", end="", flush=True)
                    time.sleep(pause * 2)
                else:
                    print(f" FAILED: {e}", flush=True)
                    failed.extend(batch)
        if ok:
            time.sleep(pause)
    if failed:
        print(f"  {len(failed)} tickers failed all retries")
    if not all_prices:
        return pd.DataFrame()
    return pd.concat(all_prices, axis=1)


# ---------------------------------------------------------------------------
# Alpaca
# ---------------------------------------------------------------------------

def _alpaca_keys(paper=True):
    """Resolve Alpaca API credentials from the environment."""
    if paper:
        api_key = os.environ.get("ALPACA_PAPER_API_KEY") or os.environ.get("ALPACA_API_KEY")
        secret_key = os.environ.get("ALPACA_PAPER_SECRET_KEY") or os.environ.get("ALPACA_SECRET_KEY")
    else:
        api_key = os.environ.get("ALPACA_LIVE_API_KEY") or os.environ.get("ALPACA_API_KEY")
        secret_key = os.environ.get("ALPACA_LIVE_SECRET_KEY") or os.environ.get("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise RuntimeError(
            "Alpaca API keys required. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
            "(or ALPACA_PAPER_API_KEY/ALPACA_LIVE_API_KEY variants).")
    return api_key, secret_key


def _alpaca_fetch_batch(session, syms, start_str):
    """Fetch daily bars for a list of symbols, following pagination.

    Returns {symbol: [{t, c}, ...]}.
    """
    result = {}
    page_token = None
    while True:
        params = {
            "symbols": ",".join(syms),
            "timeframe": "1Day",
            "start": start_str,
            "feed": "iex",
            "limit": 10000,
            "adjustment": "all",
        }
        if page_token:
            params["page_token"] = page_token
        r = session.get(f"{ALPACA_DATA_URL}/v2/stocks/bars", params=params,
                        timeout=30)
        r.raise_for_status()
        data = r.json()
        for sym, sym_bars in data.get("bars", {}).items():
            result.setdefault(sym, []).extend(sym_bars)
        page_token = data.get("next_page_token")
        if not page_token:
            break
        time.sleep(0.1)
    return result


def download_prices_alpaca(tickers, start, paper=True, verbose=True):
    """Download daily close prices from Alpaca Data API (IEX feed).

    Requires ALPACA_API_KEY + ALPACA_SECRET_KEY env vars
    (or ALPACA_PAPER_API_KEY / ALPACA_LIVE_API_KEY variants).
    Free tier provides IEX daily bars back to ~2016.
    """
    api_key, secret_key = _alpaca_keys(paper=paper)

    session = requests.Session()
    session.headers.update({
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key,
    })

    start_str = pd.Timestamp(start).strftime("%Y-%m-%d")
    all_prices = {}
    failed = []

    # Pre-filter: Alpaca rejects symbols with special chars (e.g. BRK-B, AFS-A, AAMRQ)
    # Keep only uppercase alpha tickers (no hyphens, dots, digits-only suffixes like Q for bankrupt)
    valid_pattern = re.compile(r'^[A-Z]{1,5}$')
    valid_tickers = [t for t in tickers if valid_pattern.match(t)]
    skipped = [t for t in tickers if not valid_pattern.match(t)]
    if verbose and skipped:
        print(f"  Alpaca: skipping {len(skipped)} tickers with special chars "
              f"(e.g. {skipped[:5]})")

    # Process in batches of 50 (Alpaca multi-symbol limit)
    n_batches = (len(valid_tickers) + ALPACA_BATCH_SIZE - 1) // ALPACA_BATCH_SIZE
    for batch_idx in range(0, len(valid_tickers), ALPACA_BATCH_SIZE):
        batch = valid_tickers[batch_idx:batch_idx + ALPACA_BATCH_SIZE]
        batch_num = batch_idx // ALPACA_BATCH_SIZE + 1
        if verbose:
            print(f"  Alpaca batch {batch_num}/{n_batches} "
                  f"({len(batch)} tickers)...", flush=True)

        try:
            bars = _alpaca_fetch_batch(session, batch, start_str)
        except requests.HTTPError:
            # Batch failed — retry individually to isolate bad symbols
            if verbose:
                print(f"    Batch failed, retrying {len(batch)} individually...")
            bars = {}
            for sym in batch:
                try:
                    sym_bars = _alpaca_fetch_batch(session, [sym], start_str)
                    bars.update(sym_bars)
                except Exception:
                    failed.append(sym)
                time.sleep(0.05)
        except Exception as e:
            if verbose:
                print(f"    Error: {e}")
            failed.extend(batch)
            continue

        for sym, sym_bars in bars.items():
            if sym not in all_prices:
                all_prices[sym] = {"dates": [], "closes": []}
            for bar in sym_bars:
                dt = pd.Timestamp(bar["t"]).tz_localize(None).normalize()
                all_prices[sym]["dates"].append(dt)
                all_prices[sym]["closes"].append(bar["c"])

        time.sleep(0.2)  # pause between batches

    if not all_prices:
        if verbose:
            print("  Alpaca: no prices downloaded")
        return pd.DataFrame()

    # Build DataFrame
    series = {}
    for sym, vals in all_prices.items():
        if vals["dates"]:
            s = pd.Series(vals["closes"], index=pd.DatetimeIndex(vals["dates"]),
                          name=sym)
            s = s[~s.index.duplicated(keep="last")]
            series[sym] = s

    got_tickers = set(series.keys())
    failed.extend([t for t in tickers if t not in got_tickers and t not in failed])

    prices = pd.DataFrame(series)
    prices.index.name = "Date"
    prices = prices.sort_index()

    if verbose:
        print(f"  Alpaca: got {prices.shape[1]} tickers, "
              f"{prices.shape[0]} days, {len(set(failed))} failed")
        if not prices.empty:
            print(f"  Alpaca: date range {prices.index[0].date()} to "
                  f"{prices.index[-1].date()}")

    return prices


# ---------------------------------------------------------------------------
# Merging sources
# ---------------------------------------------------------------------------

def merge_price_sources(base, overlay):
    """Overlay one price frame on top of another.

    ``base`` (yfinance) provides the date index and the long history;
    ``overlay`` (Alpaca) is trusted wherever it has a value, so ``base`` fills
    the pre-overlay period and any NaN gaps inside it. Columns are the union
    of both frames; overlay rows on dates outside ``base.index`` are dropped.
    """
    if overlay is None or overlay.empty:
        return base
    if base is None or base.empty:
        return overlay
    all_cols = base.columns.union(overlay.columns)
    merged = base.reindex(columns=all_cols).copy()
    overlay_aligned = overlay.reindex(index=merged.index, columns=all_cols)
    mask = overlay_aligned.notna()
    merged[mask] = overlay_aligned[mask]
    return merged


def download_configured_prices(cfg, tickers, start, verbose=True):
    """Download prices with the configured source, falling back to yfinance.

    Used by the incremental update path, where the full yfinance/Alpaca merge
    of ``collect_data`` is unnecessary (the cached history already exists).
    """
    prices = pd.DataFrame()
    if cfg.price_source == "alpaca":
        try:
            prices = download_prices_alpaca(
                tickers, start=start, paper=cfg.alpaca_paper, verbose=verbose)
        except RuntimeError as e:
            if verbose:
                print(f"  Alpaca failed ({e}), trying yfinance...")
    if prices.empty:
        prices = download_prices(tickers, start=start)
    return prices


# ---------------------------------------------------------------------------
# Vendor re-adjustment: keeping a cached panel on one scale
# ---------------------------------------------------------------------------
#
# yfinance serves *adjusted* closes: every bar it hands out is divided by the
# split and dividend factors of every corporate action that has happened since
# that bar. So the series is internally consistent at the moment it is
# downloaded and never again — the next split or ex-dividend retro-divides the
# whole history, including the part already sitting in ``prices.parquet``.
#
# An append-only update therefore glues two scales together. BKNG's 25:1 on
# 2026-03-30 is the loud version (4062.14 on 03-27 against 164.70 on 03-30, a
# -96% week that never happened); an ordinary quarterly dividend is the quiet
# one, a few tenths of a percent of fake return on each ex-date, which is also
# why market caps built from an adjusted price drift.
#
# The repair needs no split calendar: download the new bars with an *overlap*
# over days already on disk and read the vendor's adjustment straight off the
# ratio ``new / cached`` across it.
#
#   ratio == 1 everywhere         nothing happened; append as before.
#   ratio == c != 1 everywhere    the vendor re-adjusted since the last run.
#                                 Its adjustment is one constant multiplier on
#                                 every bar before the action, and the cache
#                                 ends before it, so multiplying the cached
#                                 column by ``c`` is exact — for a split and
#                                 for a dividend alike.
#   ratio not constant            the two scales are already interleaved
#                                 *inside* the cache (the action fell in the
#                                 overlap window and an earlier run appended
#                                 across it). No single factor repairs that,
#                                 so the column is re-downloaded in full.
#
# 30 trading days of overlap is the default: long enough that a fortnight of
# halts or a late-reporting vendor still leaves a usable comparison, short
# enough to cost nothing on top of a download that is being made anyway.

PRICE_OVERLAP_DAYS = 30    # cached trading days re-downloaded for comparison
ADJUSTMENT_TOL = 1e-4      # relative; how far from 1 (and from flat) is "equal"
MIN_OVERLAP_OBS = 3        # fewest comparable closes that can justify a repair

ADJUSTMENT_COLUMNS = ["factor", "n_overlap", "action", "through"]
_ADJUSTMENT_DTYPES = {"factor": float, "n_overlap": int,
                      "action": object, "through": "datetime64[ns]"}


def empty_adjustment_report():
    report = pd.DataFrame(columns=["ticker"] + ADJUSTMENT_COLUMNS)
    return report.astype(_ADJUSTMENT_DTYPES).set_index("ticker")


def price_adjustment_report(cached, fresh, tol=ADJUSTMENT_TOL,
                            min_overlap=MIN_OVERLAP_OBS):
    """Which cached columns the vendor has re-adjusted under us.

    Compares ``cached`` and ``fresh`` on the dates and tickers they share,
    using only days both frames price at a positive close. One row per ticker
    that needs *something done*; a ticker whose overlap agrees to within
    ``tol`` is absent, which is nearly all of them.

    ``factor``     the median of ``fresh / cached`` over the overlap — the
                   multiplier that puts the cached history on the vendor's
                   current scale (``1/25`` for a 25:1 split, ``0.997`` for a
                   quarterly dividend).
    ``n_overlap``  comparable closes the factor was measured on.
    ``action``     ``"rescale"``   the ratio is that one constant: multiply
                                   the cached column by it.
                   ``"redownload"`` the ratio is not constant: the cached
                                   column already mixes two scales and only a
                                   full re-download fixes it.
                   ``"insufficient_overlap"`` the ratio disagrees with 1 but
                                   rests on fewer than ``min_overlap`` days —
                                   reported, never acted on.
    ``through``    the last cached date, i.e. everything a rescale covers.
    """
    if cached is None or fresh is None or cached.empty or fresh.empty:
        return empty_adjustment_report()
    overlap = cached.index.intersection(fresh.index)
    if len(overlap) == 0:
        return empty_adjustment_report()

    through = cached.index.max()
    rows = []
    for ticker in cached.columns:
        if ticker not in fresh.columns:
            continue
        pair = pd.DataFrame({"old": cached.loc[overlap, ticker],
                             "new": fresh.loc[overlap, ticker]}).dropna()
        pair = pair[(pair["old"] > 0) & (pair["new"] > 0)]
        if pair.empty:
            continue
        ratio = (pair["new"] / pair["old"]).to_numpy(dtype=float)
        factor = float(np.median(ratio))
        flat = float(ratio.max() / ratio.min() - 1.0)
        if flat <= tol and abs(factor - 1.0) <= tol:
            continue
        if len(ratio) < min_overlap:
            action = "insufficient_overlap"
        elif flat <= tol:
            action = "rescale"
        else:
            action = "redownload"
        rows.append({"ticker": ticker, "factor": factor,
                     "n_overlap": len(ratio), "action": action,
                     "through": through})

    if not rows:
        return empty_adjustment_report()
    report = pd.DataFrame(rows, columns=["ticker"] + ADJUSTMENT_COLUMNS)
    report = report.astype(_ADJUSTMENT_DTYPES).set_index("ticker")
    return report.sort_values("factor")


def apply_price_rescales(prices, report):
    """Put every ``"rescale"`` row's cached history onto the vendor's scale.

    Returns a new frame; ``prices`` is not modified. Exact rather than
    approximate: the vendor's adjustment *is* a single multiplier on every bar
    before the corporate action, and the cached frame ends before it.
    """
    if report is None or report.empty:
        return prices
    tickers = [t for t in report.index[report["action"] == "rescale"]
               if t in prices.columns]
    if not tickers:
        return prices
    factors = report.loc[tickers, "factor"].astype(float)
    out = prices.copy()
    out[tickers] = out[tickers].mul(factors, axis=1)
    return out


# ---------------------------------------------------------------------------
# Price health: partial vendor days
# ---------------------------------------------------------------------------
#
# Now and then the vendor serves a trading day for only some of the panel:
# the 2026-09-24 refresh brought back 2026-09-22 with 73 of ~678 prices, and a
# lone BRIXX print dated 2026-09-25, a day that had not happened yet (the same
# symbol had left one on Saturday 2026-03-28). Kept, such a row is harmful in
# two ways. The names it misses read as a one-day gap; the stale-price test
# and the week's last close see a hole that is not in the market. And the
# incremental update appends only the rows after the last cached date, so a
# partial row at the end of the cache is never asked for again.
#
# The rule is a count, per day: a day whose number of prices is below
# ``min_coverage`` times the median count of the ``window`` trading days before
# it is dropped from the panel. The day is dropped, not the names on it, and
# a dropped day at the end of the cache is re-requested by the next update,
# because the cache now ends before it. The median is of the days *before*, so
# a partial day cannot vote for itself, and a run of partial days has to be
# longer than half the window before it starts to look normal. Half the usual
# count is far below any real day: the lowest ratio on a real trading day
# since 2010 is 0.98 (the panel's names list and delist slowly).

DAY_COVERAGE_WINDOW = 20      # trading days behind each day, the day excluded
MIN_DAY_COVERAGE = 0.5        # a day with fewer prices than this x that median is dropped


def day_coverage(prices, window=DAY_COVERAGE_WINDOW):
    """Per day: ``count`` of prices and the ``reference`` count it is judged against.

    The reference is the median count over the ``window`` trading days before
    the day (NaN on the first day, which has none).
    """
    counts = prices.notna().sum(axis=1)
    reference = counts.shift(1).rolling(window, min_periods=1).median()
    return pd.DataFrame({"count": counts, "reference": reference})


def thin_price_days(prices, min_coverage=MIN_DAY_COVERAGE,
                    window=DAY_COVERAGE_WINDOW):
    """The days the vendor served for only part of the panel.

    The rows of ``day_coverage`` where ``count < min_coverage * reference``.
    The first day has nothing before it and is never flagged.
    ``min_coverage=None`` turns the rule off and returns an empty frame.
    """
    coverage = day_coverage(prices, window)
    if min_coverage is None:
        return coverage.iloc[:0]
    return coverage[coverage["count"] < min_coverage * coverage["reference"]]


def drop_thin_price_days(prices, min_coverage=MIN_DAY_COVERAGE,
                         window=DAY_COVERAGE_WINDOW):
    """``prices`` without its partial days, and the ``thin_price_days`` report."""
    report = thin_price_days(prices, min_coverage, window)
    if report.empty:
        return prices, report
    return prices.drop(index=report.index), report


def describe_thin_days(report, min_coverage=MIN_DAY_COVERAGE):
    """One line naming each dropped day and its count, for the log."""
    days = ", ".join(f"{day.date()} ({int(row['count'])} of {row['reference']:.0f})"
                     for day, row in report.iterrows())
    return (f"Dropped {len(report)} partial vendor day(s), fewer prices than "
            f"{min_coverage:g}x the trailing {DAY_COVERAGE_WINDOW}-day median: {days}")


# ---------------------------------------------------------------------------
# Price health: level discontinuities
# ---------------------------------------------------------------------------
#
# yfinance keys on the *listing*, and listings get recycled. For a handful of
# symbols the panel therefore holds two different companies' price levels
# interleaved within the same weeks — TIE trades around $3 in 2014 with
# scattered days at $16,100, CBE around $68 with days at $0.002 — which
# produces weekly returns of several hundred percent that are not market
# moves. A listing-gap test does not catch it: the two levels interleave
# rather than abut, so each one looks well populated and continuous.
#
# Two other defects show up in the same panel and are worth separating from
# that one: an unadjusted corporate action (BKNG's 2026-03-30 split sat in the
# cache at 25x, from an incremental update appending new bars onto a history
# the vendor had re-adjusted — see "Vendor re-adjustment" above, which is now
# where that is caught) and a lone bad print.
#
# What does catch it is a robust *level* test. Compare every close to the
# median of the days around it (the day itself excluded, so a bad print cannot
# defend itself) and flag the ones that are off by more than ``ratio``.
#
# Why 5x:
#   * A genuine one-day 5x move in an S&P 500 name is essentially a
#     bankruptcy or a short squeeze. The worst real move in the panel is
#     GME's 6.1x over the January 2021 squeeze — two days, and correctly
#     flagged as a *spike*, not a splice.
#   * The interleaved listings are 1e3 to 1e7 off, and unadjusted splits are
#     4x to 25x, so the defects this is aimed at clear the threshold by
#     orders of magnitude. There is no calibration cliff anywhere near 5.
#   * Ordinary volatility is nowhere close: a 5x day is a ~160% log return,
#     which even a 100%-annualised-vol name does not reach in a day.
# The window is 21 trading days (a month) so that the reference level is
# robust to a fortnight of consecutive bad prints but still tracks a name
# that is genuinely trending.

DISCONTINUITY_WINDOW = 21   # trading days around each close, the day excluded
DISCONTINUITY_RATIO = 5.0   # |close / surrounding median| beyond this is flagged
_MIN_NEIGHBOURS = 5         # fewest surrounding closes that can support a flag


def _neighbour_medians(values, half):
    """Medians of the ``half`` closes before, after, and around each position.

    ``values`` is one ticker's closes with the gaps already removed, so
    "before" and "after" mean trading days, not calendar days. Returns
    ``(before, after, around)``; entries with no neighbours on a side are NaN.
    """
    n = len(values)
    left = np.full((n, half), np.nan)
    right = np.full((n, half), np.nan)
    for k in range(1, half + 1):
        left[k:, k - 1] = values[:-k]
        right[:-k, k - 1] = values[k:]
    both = np.concatenate([left, right], axis=1)
    with warnings.catch_warnings():
        # An all-NaN slice is expected at the ends of short series.
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.nanmedian(left, axis=1),
                np.nanmedian(right, axis=1),
                np.nanmedian(both, axis=1))


def _discontinuity_flags(series, half, log_ratio):
    """Flag one ticker's closes. Returns ``(dates, is_flagged, log_ratio, is_shift)``.

    ``is_shift`` marks a flagged day whose surrounding level *changed* across
    it — the median of the days after differs from the median of the days
    before by more than the same threshold — as opposed to a day that stands
    alone against an unchanged level. The two are different defects: a shift
    is a splice or an unadjusted corporate action and taints everything on one
    side of it, a lone spike is a bad print and taints two returns.
    """
    values = series.to_numpy(dtype=float)
    before, after, around = _neighbour_medians(values, half)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_dev = np.log(values / around)
        log_step = np.log(after / before)
    # ``around`` is NaN only where the day has no neighbours at all, which
    # ``price_discontinuity_mask`` already excludes by length.
    usable = np.isfinite(log_dev) & (values > 0) & (around > 0)
    flagged = usable & (np.abs(log_dev) > log_ratio)
    # A level shift at the very start or end of a series has no "before" or
    # "after" to compare, and counts as a shift: the level is different on the
    # one side that exists.
    is_shift = flagged & (~np.isfinite(log_step) | (np.abs(log_step) > log_ratio))
    return series.index, flagged, log_dev, is_shift


def price_discontinuity_mask(prices, window=DISCONTINUITY_WINDOW,
                             ratio=DISCONTINUITY_RATIO):
    """Boolean frame, aligned to ``prices``, marking each flagged close.

    See ``flag_price_discontinuities`` for the test itself. Days a ticker has
    no price on are False, not flagged.
    """
    half = max(int(window) // 2, 1)
    log_ratio = np.log(float(ratio))
    mask = pd.DataFrame(False, index=prices.index, columns=prices.columns)
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        if len(series) < _MIN_NEIGHBOURS + 1:
            continue
        dates, flagged, _, _ = _discontinuity_flags(series, half, log_ratio)
        if flagged.any():
            mask.loc[dates[flagged], ticker] = True
    return mask


def flag_price_discontinuities(prices, window=DISCONTINUITY_WINDOW,
                               ratio=DISCONTINUITY_RATIO):
    """Per-ticker report of price-level discontinuities.

    Every close is compared to the median of the ``window`` trading days
    centred on it *excluding the day itself*; a close more than ``ratio``
    away from that median in either direction is flagged. Working on the
    ticker's own non-NaN closes means a trading halt shifts the window rather
    than emptying it.

    Returns one row per ticker that has at least one flagged day, sorted by
    ``n_flags`` descending — tickers with none are absent rather than present
    with zeros. Columns:

    ``n_days``       closes the ticker has at all
    ``n_flags``      closes flagged
    ``flag_fraction``  ``n_flags / n_days`` — how much of the series is suspect
    ``n_spike``      flagged days the level reverts across (bad prints)
    ``n_shift``      flagged days the level changes across (splices,
                     unadjusted splits, and the boundary cases at the ends)
    ``max_ratio``    the worst deviation, as a ratio >= 1
    ``first_flag`` / ``last_flag``  the first and last flagged dates
    ``kind``         ``"spike"`` if every flag reverts, ``"shift"`` if every
                     flag persists, ``"mixed"`` otherwise

    One arithmetic fact worth knowing before reading ``max_ratio``: a *shift*
    of factor r registers as ``(r + 1) / 2``, not r, because the window
    straddles the boundary and the reference median lands halfway between the
    two levels. A 25:1 unadjusted split reads 13x (BKNG's did), a 10:1 reads
    5.5x, and below about 9:1 a shift stops clearing the default threshold
    altogether. A *spike* has no such discount — it reads at its full size.
    Lowering ``ratio`` to catch smaller splits costs false positives fast:
    at 1.8 the panel's current index members pick up PCG's 2019 bankruptcy
    days and GL's 2024 one-day -47%, both real.

    ``kind`` says whether the *level* came back; ``n_flags`` says whether the
    defect is isolated. A single bad print is ``kind="spike"`` with
    ``n_flags=1``; an unadjusted split is ``kind="shift"`` with ``n_flags=1``;
    two interleaved listings put dozens to hundreds of flags on one ticker,
    ``kind`` depending on which listing happens to be the local majority.
    """
    half = max(int(window) // 2, 1)
    log_ratio = np.log(float(ratio))
    rows = []
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        if len(series) < _MIN_NEIGHBOURS + 1:
            continue
        dates, flagged, log_dev, is_shift = _discontinuity_flags(series, half, log_ratio)
        n_flags = int(flagged.sum())
        if n_flags == 0:
            continue
        n_shift = int(is_shift.sum())
        n_spike = n_flags - n_shift
        flag_dates = dates[flagged]
        rows.append({
            "ticker": ticker,
            "n_days": len(series),
            "n_flags": n_flags,
            "flag_fraction": n_flags / len(series),
            "n_spike": n_spike,
            "n_shift": n_shift,
            "max_ratio": float(np.exp(np.abs(log_dev[flagged]).max())),
            "first_flag": flag_dates[0],
            "last_flag": flag_dates[-1],
            "kind": "spike" if n_shift == 0 else ("shift" if n_spike == 0 else "mixed"),
        })
    columns = ["ticker", "n_days", "n_flags", "flag_fraction", "n_spike",
               "n_shift", "max_ratio", "first_flag", "last_flag", "kind"]
    if not rows:
        report = pd.DataFrame(columns=columns)
        return report.astype({"n_days": int, "n_flags": int, "flag_fraction": float,
                              "n_spike": int, "n_shift": int, "max_ratio": float,
                              "kind": object}).set_index("ticker")
    report = pd.DataFrame(rows, columns=columns).set_index("ticker")
    return report.sort_values("n_flags", ascending=False)


def mask_price_discontinuities(prices, report=None, max_fraction=0.05,
                               window=DISCONTINUITY_WINDOW,
                               ratio=DISCONTINUITY_RATIO, max_passes=3):
    """Blank the flagged closes of tickers whose defect is isolated bad prints.

    Repair rather than rejection, for the case where only a few percent of a
    ticker's closes come from the wrong listing: those days become NaN and the
    ordinary ``max_missing`` rule (``universe.eligible_at``, per date) then decides
    whether what is left is still a usable series.

    Only ``kind="spike"`` tickers are repaired, and only while their flagged
    fraction is at most ``max_fraction``. Two reasons, and both are the point
    of the spike/shift split:

    * **Blanking a level shift does not repair it.** A shift means everything
      on one side of the boundary is on the wrong scale; deleting the boundary
      day just moves it one day over, and the next day flags instead. BKNG's
      unadjusted 2026-03-30 split was the worked example — one flagged day,
      and masking it left the other 4,000 days just as inconsistent. What
      repairs a shift is the scale itself: a rescale or a re-download, which
      is what the update path now does over its download overlap.
    * **Past a few percent there is no majority listing left to keep.**
      Blanking then manufactures a continuous series that never traded.

    Everything not repaired stays in the report, for the universe filter to
    drop by ticker.

    The pass is repeated up to ``max_passes`` times. Blanking a day changes
    its neighbours' reference medians, so one pass leaves the days that sat
    just under the threshold while the bad level was still propping the median
    up — NCC goes from 48 flags to one that way, and the second pass clears
    it. ``max_fraction`` is re-tested on each pass against the *repaired*
    frame, so a ticker that keeps producing flags stops being repaired and
    falls through to the ticker-level drop instead of being eaten a day at a
    time.

    Returns a new frame; ``prices`` is not modified.
    """
    cleaned = prices.copy()
    for _ in range(max(int(max_passes), 1)):
        if report is None:
            report = flag_price_discontinuities(cleaned, window=window, ratio=ratio)
        repairable = [t for t in report.index
                      if t in cleaned.columns
                      and report.loc[t, "kind"] == "spike"
                      and report.loc[t, "flag_fraction"] <= max_fraction]
        if not repairable:
            break
        mask = price_discontinuity_mask(cleaned[repairable], window=window, ratio=ratio)
        cleaned[repairable] = cleaned[repairable].mask(mask)
        report = None  # recomputed against the repaired frame on the next pass
    return cleaned


# ---------------------------------------------------------------------------
# Dated per-ticker corrections of a vendor's adjustment factor
# ---------------------------------------------------------------------------

class PriceCorrection(NamedTuple):
    """Every close of ``ticker`` before ``before`` is multiplied by ``multiplier``.

    For a corporate action the vendor adjusted with the wrong factor. Applied
    on load (``apply_price_corrections``), never written into
    ``prices.parquet``. ``vendor_jump`` is the cached close on ``before`` over
    the close before it, as the panel had it when the correction was measured:
    if the vendor later re-adjusts the column the jump changes, and the
    correction is skipped with a warning instead of being applied on top.
    """
    ticker: str
    before: str
    multiplier: float
    vendor_jump: float
    source: str


PRICE_CORRECTIONS = [
    # DowDuPont -> DuPont, 2019-06-03: one Corteva share distributed per three
    # DWDP shares, then a 1-for-3 reverse split (DowDuPont 8-K, May 2019), so
    # three old shares became one DD plus one CTVA. The right factor on the
    # pre-event closes is 3 x DD / (DD + CTVA) at the ex-date close = 3 x
    # 76.10 / (76.10 + 24.81) = 2.2624. yfinance records the event as a 0.4725
    # "split", i.e. 2.1164, so its closes before 2019-06-03 are too low by
    # 2.2624 / 2.1164 = 1.0690. Raw closes: yfinance auto_adjust=False,
    # 2026-09-30, with its later splits (2.39 on 2025-11-03, 1:3 on
    # 2026-06-24) undone: DWDP 30.52 on 05-31, DD 76.10 and CTVA 24.81 on
    # 06-03. The 06-03 return goes from +17.8% to +10.2%, which is a holder's
    # actual (DD + CTVA) / (3 x DWDP) - 1.
    PriceCorrection("DD", "2019-06-03", 1.068990, 1.178153,
                    "DWDP/DD/CTVA closes 2019-05-31/06-03, yfinance unadjusted"),
]

VENDOR_JUMP_TOL = 1e-3


def apply_price_corrections(prices, corrections=None):
    """``prices`` with each ``PRICE_CORRECTIONS`` entry applied; ``(prices, corrected)``.

    ``corrected`` lists the tickers whose column changed, so the caller can
    recompute their returns. A correction whose ticker or date is not in the
    panel does nothing; one whose ``vendor_jump`` no longer matches the panel
    is skipped with a warning.
    """
    corrections = PRICE_CORRECTIONS if corrections is None else corrections
    prices = prices.copy()
    corrected = []
    for c in corrections:
        if c.ticker not in prices.columns:
            continue
        column = prices[c.ticker].dropna()
        before, on = column.loc[:c.before].iloc[:-1], column.loc[c.before:]
        if before.empty or on.empty or on.index[0] != pd.Timestamp(c.before):
            continue
        jump = on.iloc[0] / before.iloc[-1]
        if abs(jump / c.vendor_jump - 1.0) > VENDOR_JUMP_TOL:
            warnings.warn(
                f"price correction for {c.ticker} before {c.before} skipped: the "
                f"panel's jump across the date is {jump:.4f}, not the "
                f"{c.vendor_jump:.4f} it was measured on (re-adjusted by the vendor?)")
            continue
        rows = prices.index < pd.Timestamp(c.before)
        prices.loc[rows, c.ticker] *= c.multiplier
        corrected.append(c.ticker)
    return prices, corrected
