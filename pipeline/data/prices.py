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
