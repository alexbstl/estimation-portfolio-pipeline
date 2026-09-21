"""On-disk data store: full collection, incremental update, and loading.

Everything lives under ``<output_dir>/data`` as parquet:

    constituents.parquet                    current S&P 500 members
    sp500_historical_constituents.parquet   point-in-time membership snapshots
    prices.parquet                          daily close prices
    returns_daily.parquet / returns_weekly.parquet
    macro.parquet                           FRED series
    fundamentals.parquet                    SEC EDGAR shares / book equity / SIC
    etf_prices.parquet / etf_returns_daily.parquet / etf_returns_weekly.parquet
    benchmark_prices.parquet / benchmark_returns_daily.parquet /
        benchmark_returns_weekly.parquet
"""
import warnings
from pathlib import Path

import pandas as pd

from .config import DataConfig
from .constituents import (
    _build_superset_tickers,
    download_historical_constituents,
    get_sp500_tickers,
)
from .etf import download_etf_prices
from .fundamentals import COLUMNS as FUNDAMENTAL_COLUMNS
from .fundamentals import (
    download_fundamentals,
    fundamentals_health,
    membership_windows,
)
from .macro import download_macro
from .prices import (
    download_configured_prices,
    download_prices,
    download_prices_alpaca,
    merge_price_sources,
)
from .universe import apply_universe_config, compute_returns


# Files written for a group of tickers downloaded together: prices, daily
# returns, weekly returns. ``etf_*`` feeds the FWL factor model, ``benchmark_*``
# feeds the evaluation layer — they are kept apart because every column of the
# ETF weekly returns becomes a factor and a benchmark must not be one.
ETF_FILES = ("etf_prices.parquet", "etf_returns_daily.parquet",
             "etf_returns_weekly.parquet")
BENCHMARK_FILES = ("benchmark_prices.parquet", "benchmark_returns_daily.parquet",
                   "benchmark_returns_weekly.parquet")

# The EDGAR slice: one long frame, and the raw JSON it was built from.
FUNDAMENTALS_FILE = "fundamentals.parquet"
EDGAR_CACHE_SUBDIR = Path("cache") / "edgar"      # relative to the output dir


def _empty_triple():
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


def _download_group(tickers, start, data_dir: Path, files, verbose=True, what="ETF"):
    """Download ``tickers``, write the three parquet files, return the frames."""
    if not tickers:
        return _empty_triple()
    if verbose:
        print(f"Fetching {what} prices...")
    prices = download_etf_prices(tickers, start, verbose=verbose)
    if prices.empty:
        return _empty_triple()
    daily_ret, weekly_ret = compute_returns(prices)
    for frame, fname in zip((prices, daily_ret, weekly_ret), files):
        frame.to_parquet(data_dir / fname)
    if verbose:
        print(f"  {what} daily returns:  {daily_ret.shape}")
        print(f"  {what} weekly returns: {weekly_ret.shape}")
    return prices, daily_ret, weekly_ret


def _refresh_fundamentals(cfg: DataConfig, tickers, output_dir: Path, verbose=True,
                          hist_constituents=None, constituents=None):
    """Pull the EDGAR slice for ``tickers`` and write ``fundamentals.parquet``.

    ``tickers`` is the *superset* — current plus historical constituents — so a
    name that has left the index keeps the fundamentals it had while it was in
    it. Returns the long frame, or the cached one when the slice is switched
    off (``DataConfig.fundamentals``), when ``SEC_USER_AGENT`` is unset, or when
    the download comes back empty: the same "never let a failed fetch discard
    a good cache" rule ``_apply_macro_fallback`` applies to FRED.

    ``hist_constituents`` and ``constituents`` are what make the pull
    point-in-time: the first gives each ticker the window it was in the index,
    the second gives today's members a name to corroborate against. Without them
    every ticker resolves to whoever holds the symbol *today*, which is the
    recycled-symbol bug — see ``fundamentals``' "Point-in-time identity". They
    are optional only so that a caller with neither still gets the old
    behaviour rather than an exception.
    """
    data_dir = output_dir / "data"
    path = data_dir / FUNDAMENTALS_FILE
    cached = pd.read_parquet(path) if path.exists() else None

    if not cfg.fundamentals:
        return cached if cached is not None \
            else pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)

    windows = {row.ticker: (row.first_in, row.last_in)
               for row in membership_windows(hist_constituents).itertuples()}
    names = {}
    if constituents is not None and "name" in getattr(constituents, "columns", []):
        names = dict(zip(constituents["ticker"], constituents["name"]))

    if verbose:
        print(f"Fetching SEC EDGAR fundamentals for {len(tickers)} tickers...")
    try:
        frame = download_fundamentals(
            tickers, output_dir / EDGAR_CACHE_SUBDIR, verbose=verbose,
            windows=windows, names=names)
    except RuntimeError as e:
        # The one hard failure EDGAR has: no contact User-Agent. Warn with the
        # message that says how to fix it and keep whatever is on disk, rather
        # than taking down a download that is otherwise complete.
        warnings.warn(f"{e}")
        return cached if cached is not None \
            else pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)

    if frame.empty and cached is not None:
        warnings.warn("EDGAR returned no fundamentals; keeping the cached "
                      "fundamentals.parquet.")
        return cached

    frame.to_parquet(path, index=False)
    if verbose:
        health = fundamentals_health(frame, tickers)
        missing = health.index[health["missing"]].tolist()
        print(f"  Fundamentals: {len(frame)} filings, "
              f"{int((~health['missing']).sum())}/{len(health)} tickers covered "
              f"({int(health['has_shares'].sum())} with shares, "
              f"{int(health['has_equity'].sum())} with book equity, "
              f"{int(health['has_sic'].sum())} with a SIC code)")
        if missing:
            print(f"    {len(missing)} with no EDGAR data, e.g. {missing[:8]}")
    return frame


def _load_group(data_dir: Path, files):
    """Read back what ``_download_group`` wrote; empty frames when absent."""
    prices, daily_ret, weekly_ret = _empty_triple()
    price_path = data_dir / files[0]
    if not price_path.exists():
        return prices, daily_ret, weekly_ret
    prices = pd.read_parquet(price_path)
    if (data_dir / files[1]).exists():
        daily_ret = pd.read_parquet(data_dir / files[1])
    if (data_dir / files[2]).exists():
        weekly_ret = pd.read_parquet(data_dir / files[2])
    return prices, daily_ret, weekly_ret


def _data_bundle(constituents, prices, daily_ret, weekly_ret, macro, universe,
                 hist_constituents, etf_prices, etf_daily_ret, etf_weekly_ret,
                 benchmarks=None, fundamentals=None, price_health=None):
    """The dict every public entry point returns.

    ``benchmarks`` is the ``(prices, daily_ret, weekly_ret)`` triple for the
    benchmark ETFs; empty frames when they have not been downloaded.
    ``fundamentals`` is the long EDGAR frame, empty when the slice is off or
    has never been pulled — every reader of it checks ``.empty`` rather than
    the key's presence. ``price_health`` is the price-discontinuity report
    (``flag_price_discontinuities``), one row per flagged ticker plus a
    ``dropped`` column saying which the universe filter removed; empty when
    nothing flagged or ``max_discontinuities`` is off.
    """
    bench_prices, bench_daily_ret, bench_weekly_ret = benchmarks or _empty_triple()
    if fundamentals is None:
        fundamentals = pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)
    if price_health is None:
        price_health = pd.DataFrame()
    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "fundamentals": fundamentals,
        "universe": universe,
        "price_health": price_health,
        "hist_constituents": hist_constituents,
        "etf_prices": etf_prices,
        "etf_daily_ret": etf_daily_ret,
        "etf_weekly_ret": etf_weekly_ret,
        "benchmark_prices": bench_prices,
        "benchmark_daily_ret": bench_daily_ret,
        "benchmark_weekly_ret": bench_weekly_ret,
    }


# ---------------------------------------------------------------------------
# Full collection
# ---------------------------------------------------------------------------

def collect_data(cfg: DataConfig, output_dir: Path, verbose=True):
    """
    Run full data collection pipeline.

    Returns dict with keys: constituents, prices, daily_ret, weekly_ret,
                            macro, universe, hist_constituents
    """
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Constituents
    if verbose:
        print("Fetching S&P 500 constituents...")
    constituents = get_sp500_tickers()
    constituents.to_parquet(data_dir / "constituents.parquet")
    if verbose:
        print(f"  {len(constituents)} tickers saved")

    # 1b. Historical constituents (optional)
    hist_constituents = None
    if cfg.use_historical_constituents:
        hist_constituents = download_historical_constituents(data_dir, verbose=verbose)

    # 2. Prices — superset if historical constituents available
    tickers = constituents["ticker"].tolist()
    if hist_constituents is not None:
        tickers = _build_superset_tickers(tickers, hist_constituents, verbose=verbose)
    if verbose:
        print(f"Downloading prices for {len(tickers)} tickers "
              f"(source: {cfg.price_source})...")

    prices = pd.DataFrame()
    source_used = cfg.price_source

    if cfg.price_source == "alpaca":
        try:
            alpaca_prices = download_prices_alpaca(
                tickers, start=cfg.start_date,
                paper=cfg.alpaca_paper, verbose=verbose)
        except RuntimeError as e:
            warnings.warn(f"Alpaca download failed ({e}). Falling back to yfinance.")
            alpaca_prices = pd.DataFrame()
            source_used = "yfinance"

        if not alpaca_prices.empty:
            start_dt = pd.Timestamp(cfg.start_date)
            alpaca_start = alpaca_prices.index.min()
            # IEX feed typically starts ~2016; use yfinance only for pre-Alpaca gap
            if alpaca_start > start_dt + pd.Timedelta(days=365):
                if verbose:
                    print(f"  Alpaca history starts {alpaca_start.date()} "
                          f"(need {start_dt.date()}). "
                          f"Using yfinance for pre-{alpaca_start.year} + Alpaca from there...")
                yf_prices = download_prices(tickers, start=cfg.start_date)
                if not yf_prices.empty:
                    # Start from yfinance (full date index), overlay Alpaca
                    # where available. Alpaca is trusted over yfinance for
                    # its date range; yfinance fills pre-Alpaca + any gaps.
                    prices = merge_price_sources(yf_prices, alpaca_prices)
                    source_used = "yfinance+alpaca"
                else:
                    prices = alpaca_prices
                    source_used = "alpaca (partial)"
            else:
                prices = alpaca_prices
                source_used = "alpaca"

    if prices.empty:
        if verbose and cfg.price_source == "alpaca":
            print(f"  {cfg.price_source.upper()} returned no data, falling back to yfinance...")
        prices = download_prices(tickers, start=cfg.start_date)
        source_used = "yfinance"

    if prices.empty:
        existing = data_dir / "prices.parquet"
        if existing.exists():
            warnings.warn("Download returned empty prices. Keeping existing cached data.")
            prices = pd.read_parquet(existing)
        else:
            raise RuntimeError("Download returned empty prices and no cached data exists.")
    prices.to_parquet(data_dir / "prices.parquet")
    if verbose:
        requested = set(tickers)
        got = set(prices.columns[prices.notna().any()])
        n_got = len(got)
        n_failed = len(requested - got)
        print(f"  Price data shape: {prices.shape} (via {source_used})")
        print(f"  Downloaded: {n_got}/{len(requested)} tickers "
              f"({n_failed} failed/delisted)")

    # 3. Returns
    daily_ret, weekly_ret = compute_returns(prices)
    daily_ret.to_parquet(data_dir / "returns_daily.parquet")
    weekly_ret.to_parquet(data_dir / "returns_weekly.parquet")
    if verbose:
        print(f"  Daily returns:  {daily_ret.shape}")
        print(f"  Weekly returns: {weekly_ret.shape}")

    # 4. Macro
    if verbose:
        print("Fetching macro data from FRED...")
    macro = download_macro(cfg.fred_series, cfg.start_date, cfg.fred_api_key)
    # Even on a full redownload, never let a truncated or failed FRED response
    # discard history that only the cached file still holds.
    macro = _apply_macro_fallback(macro, data_dir / "macro.parquet")
    macro.to_parquet(data_dir / "macro.parquet")
    if verbose:
        print(f"  Macro data shape: {macro.shape}")

    # 4b. Fundamentals (SEC EDGAR) — the superset, so historical members keep theirs
    fundamentals = _refresh_fundamentals(cfg, tickers, output_dir, verbose=verbose,
                                         hist_constituents=hist_constituents,
                                         constituents=constituents)

    # 5. ETF prices (for FWL hybrid covariance estimator)
    etf_prices, etf_daily_ret, etf_weekly_ret = _download_group(
        cfg.etf_tickers, cfg.start_date, data_dir, ETF_FILES, verbose=verbose, what="ETF")

    # 5b. Benchmark prices (for the evaluation layer)
    benchmarks = _download_group(
        cfg.benchmark_tickers, cfg.start_date, data_dir, BENCHMARK_FILES,
        verbose=verbose, what="benchmark")

    # 6. Universe
    prices, daily_ret, weekly_ret, universe, price_health = apply_universe_config(
        prices, daily_ret, weekly_ret, cfg, verbose=verbose)
    if verbose:
        print(f"  Clean universe: {len(universe)} tickers")

    return _data_bundle(constituents, prices, daily_ret, weekly_ret, macro,
                        universe, hist_constituents, etf_prices,
                        etf_daily_ret, etf_weekly_ret, benchmarks,
                        fundamentals=fundamentals, price_health=price_health)


# ---------------------------------------------------------------------------
# Incremental update
# ---------------------------------------------------------------------------

def _refresh_constituents(cfg: DataConfig, data_dir: Path, verbose=True):
    """Re-fetch current + historical constituents during an incremental update.

    Wikipedia is re-scraped every run; the historical snapshots go through the
    usual 30-day cache gate so GitHub is only hit monthly. Returns
    ``(constituents, hist_constituents)``; either may be read back from the
    cached parquet if the fetch fails.
    """
    cons_path = data_dir / "constituents.parquet"
    hist_path = data_dir / "sp500_historical_constituents.parquet"

    if verbose:
        print("  Refreshing S&P 500 constituents...")
    try:
        constituents = get_sp500_tickers()
        constituents.to_parquet(cons_path)
        if verbose:
            print(f"    {len(constituents)} current constituents saved")
    except Exception as e:
        warnings.warn(f"Constituent refresh failed ({e}). Using cached constituents.")
        constituents = pd.read_parquet(cons_path) if cons_path.exists() else pd.DataFrame()

    hist_constituents = None
    if cfg.use_historical_constituents:
        hist_constituents = download_historical_constituents(
            data_dir, verbose=verbose, max_age_days=30)
    if hist_constituents is None and hist_path.exists():
        hist_constituents = pd.read_parquet(hist_path)

    return constituents, hist_constituents


def _add_new_tickers(cfg: DataConfig, prices: pd.DataFrame, superset,
                     prices_path: Path, verbose=True):
    """Backfill full history for superset tickers missing from ``prices``.

    New columns are aligned to the existing price index (no new dates) and the
    frame is written back to disk. Returns ``(prices, added_tickers)``.
    """
    new_tickers = [t for t in superset if t not in prices.columns]
    if not new_tickers:
        return prices, []

    if verbose:
        print(f"  {len(new_tickers)} new constituent tickers "
              f"(e.g. {new_tickers[:5]}) — downloading full history...")
    new_prices = download_configured_prices(
        cfg, new_tickers, start=cfg.start_date, verbose=verbose)
    if new_prices.empty:
        if verbose:
            print("    No history returned for new tickers.")
        return prices, []

    new_prices = new_prices.reindex(index=prices.index)
    added = [c for c in new_prices.columns if c not in prices.columns]
    if not added:
        if verbose:
            print("    No usable new columns returned.")
        return prices, []

    prices = pd.concat([prices, new_prices[added]], axis=1)
    prices.to_parquet(prices_path)
    if verbose:
        print(f"    Added {len(added)} ticker columns "
              f"({prices.shape[1]} total)")
    return prices, added


def _write_returns(prices, data_dir: Path, verbose=True):
    daily_ret, weekly_ret = compute_returns(prices)
    daily_ret.to_parquet(data_dir / "returns_daily.parquet")
    weekly_ret.to_parquet(data_dir / "returns_weekly.parquet")
    if verbose:
        print(f"  Daily returns:  {daily_ret.shape}")
        print(f"  Weekly returns: {weekly_ret.shape}")
    return daily_ret, weekly_ret


def _apply_macro_fallback(fresh: pd.DataFrame, macro_path: Path) -> pd.DataFrame:
    """Merge a fresh macro download over the cached macro.parquet, cell by cell.

    Fresh values win wherever FRED returned one. Cached values fill everything
    else: a series that came back empty (transient failure), a date FRED now
    reports as missing, and — the case that matters most — history FRED has
    stopped serving. In 2026-09 the ICE BofA OAS series were cut to a rolling
    three-year window; the 2010-2023 history survives only in this cache, so an
    overwrite must never drop it. Columns absent from ``fresh`` (series removed
    from ``DataConfig.fred_series``) are not resurrected.

    A no-op when no cached file exists.
    """
    if not macro_path.exists():
        return fresh
    cached = pd.read_parquet(macro_path)
    common = [c for c in fresh.columns if c in cached.columns]
    if not common:
        return fresh

    merged = fresh.combine_first(cached[common].astype(float))
    merged = merged.reindex(columns=fresh.columns).sort_index()

    for col in common:
        cached_first = cached[col].first_valid_index()
        fresh_first = fresh[col].first_valid_index()
        if fresh[col].isna().all():
            warnings.warn(
                f"Macro series {col!r} came back empty in this download; "
                "keeping cached data from macro.parquet."
            )
        elif (cached_first is not None
              and cached_first < fresh_first - pd.Timedelta(days=30)):
            warnings.warn(
                f"Macro series {col!r}: download starts {fresh_first.date()} but the "
                f"cache goes back to {cached_first.date()}; keeping cached history "
                "(FRED served a truncated window)."
            )
    return merged


def update_data(cfg: DataConfig, output_dir: Path, verbose=True):
    """Incremental update: pull only new dates since last cached data.

    Reads existing prices.parquet, refreshes the constituent lists, backfills
    any newly-added constituent, fetches new bars from Alpaca (or yfinance),
    appends, and recomputes returns. Much faster than full collect_data().
    """
    data_dir = output_dir / "data"
    prices_path = data_dir / "prices.parquet"

    if not prices_path.exists():
        if verbose:
            print("No cached prices — running full download...")
        return collect_data(cfg, output_dir, verbose=verbose)

    prices = pd.read_parquet(prices_path)
    last_date = prices.index.max()
    tickers = list(prices.columns)

    if verbose:
        print(f"Incremental update from {last_date.date()}...")
        print(f"  Existing: {prices.shape[0]} days, {prices.shape[1]} tickers")

    # Refresh membership first: new constituents need a full-history backfill,
    # which happens once the new price rows have been appended below.
    constituents, hist_constituents = _refresh_constituents(cfg, data_dir, verbose=verbose)
    current_tickers = (constituents["ticker"].tolist()
                       if "ticker" in constituents.columns else [])
    superset = current_tickers
    if hist_constituents is not None:
        superset = _build_superset_tickers(current_tickers, hist_constituents,
                                           verbose=verbose)

    def _finish_early():
        """Return the cached bundle, backfilling new tickers first if any.

        The fundamentals still refresh here: prices being up to date says
        nothing about whether a quarter has been filed since, and this is the
        branch a Monday-morning update takes.
        """
        px, added = _add_new_tickers(cfg, prices, superset, prices_path, verbose=verbose)
        if added:
            _write_returns(px, data_dir, verbose=verbose)
        _refresh_fundamentals(cfg, superset or tickers, output_dir, verbose=verbose,
                              hist_constituents=hist_constituents,
                              constituents=constituents)
        return load_data(output_dir, cfg)

    from_date = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    today = pd.Timestamp.now().normalize()

    # Up to date means "holds the last business day before today": on a
    # weekend or Monday the newest possible bar is the previous Friday's, and
    # asking for anything after it just downloads nothing.
    last_business_day = pd.bdate_range(end=today - pd.Timedelta(days=1), periods=1)[0]
    if last_date >= last_business_day:
        if verbose:
            print("  Data is up to date — nothing to fetch.")
        # Still reload and return
        return _finish_early()

    new_prices = download_configured_prices(cfg, tickers, start=from_date, verbose=verbose)

    if new_prices.empty:
        if verbose:
            print("  No new data available.")
        return _finish_early()

    # Append new rows (only dates after existing data)
    new_prices = new_prices.loc[new_prices.index > last_date]
    if new_prices.empty:
        if verbose:
            print("  No new dates to add.")
        return _finish_early()

    # Align columns and append
    new_prices = new_prices.reindex(columns=prices.columns)
    prices = pd.concat([prices, new_prices], axis=0)
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.sort_index()
    prices.to_parquet(prices_path)

    if verbose:
        print(f"  Updated: {prices.shape[0]} days "
              f"(+{len(new_prices)} new, through {prices.index[-1].date()})")

    # New constituents: full history from cfg.start_date, on the updated index
    prices, _added = _add_new_tickers(cfg, prices, superset, prices_path, verbose=verbose)

    # Recompute returns
    daily_ret, weekly_ret = _write_returns(prices, data_dir, verbose=verbose)

    # Update macro
    if verbose:
        print("  Updating macro data...")
    macro = download_macro(cfg.fred_series, cfg.start_date, cfg.fred_api_key)
    macro = _apply_macro_fallback(macro, data_dir / "macro.parquet")
    macro.to_parquet(data_dir / "macro.parquet")

    # Update fundamentals. Re-pulled in full rather than appended: the EDGAR
    # JSON is cached per company under ``output/cache/edgar`` on its own age
    # gate, so a rerun inside that gate is a few hundred gzip reads and no
    # requests at all.
    fundamentals = _refresh_fundamentals(cfg, superset or tickers, output_dir,
                                         verbose=verbose,
                                         hist_constituents=hist_constituents,
                                         constituents=constituents)

    # Update ETF and benchmark prices (full re-download — they are a handful
    # of tickers, so an incremental append is not worth the complexity)
    etf_prices, etf_daily_ret, etf_weekly_ret = _download_group(
        cfg.etf_tickers, cfg.start_date, data_dir, ETF_FILES, verbose=verbose, what="ETF")
    benchmarks = _download_group(
        cfg.benchmark_tickers, cfg.start_date, data_dir, BENCHMARK_FILES,
        verbose=verbose, what="benchmark")

    prices, daily_ret, weekly_ret, universe, price_health = apply_universe_config(
        prices, daily_ret, weekly_ret, cfg, verbose=verbose)
    if verbose:
        print(f"  Clean universe: {len(universe)} tickers")

    return _data_bundle(constituents, prices, daily_ret, weekly_ret, macro,
                        universe, hist_constituents, etf_prices,
                        etf_daily_ret, etf_weekly_ret, benchmarks,
                        fundamentals=fundamentals, price_health=price_health)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_data(output_dir: Path, cfg: DataConfig):
    """Load previously collected data from disk."""
    data_dir = output_dir / "data"
    constituents = pd.read_parquet(data_dir / "constituents.parquet")
    prices = pd.read_parquet(data_dir / "prices.parquet")
    daily_ret = pd.read_parquet(data_dir / "returns_daily.parquet")
    weekly_ret = pd.read_parquet(data_dir / "returns_weekly.parquet")
    macro = pd.read_parquet(data_dir / "macro.parquet")
    prices, daily_ret, weekly_ret, universe, price_health = apply_universe_config(
        prices, daily_ret, weekly_ret, cfg)

    # Load historical constituents if available
    hist_path = data_dir / "sp500_historical_constituents.parquet"
    hist_constituents = pd.read_parquet(hist_path) if hist_path.exists() else None

    # Load ETF and benchmark data if available
    etf_prices, etf_daily_ret, etf_weekly_ret = _load_group(data_dir, ETF_FILES)
    benchmarks = _load_group(data_dir, BENCHMARK_FILES)

    # The EDGAR slice. Absent on an installation that has never pulled it (and
    # on every installation before 2026-09-20), which is why it loads as an
    # empty frame rather than a KeyError: nothing in the default risk model
    # reads it, and the two styles that do raise their own sentence.
    fundamentals_path = data_dir / FUNDAMENTALS_FILE
    fundamentals = pd.read_parquet(fundamentals_path) \
        if fundamentals_path.exists() else pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)

    return _data_bundle(constituents, prices, daily_ret, weekly_ret, macro,
                        universe, hist_constituents, etf_prices,
                        etf_daily_ret, etf_weekly_ret, benchmarks,
                        fundamentals=fundamentals, price_health=price_health)
