"""
Data collection: S&P 500 constituents, prices, returns, macro from FRED.

Price sources:
  - yfinance: free, no auth needed, rate-limited
  - ibkr: Client Portal Gateway REST API (requires Gateway running + browser auth)
  - alpaca: REST API (requires ALPACA_API_KEY + ALPACA_SECRET_KEY env vars)
"""
import io
import os
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests
import urllib3
import yfinance as yf
from tqdm import tqdm


@dataclass
class DataConfig:
    # The fallback is the legacy key that used to be committed in the old config module.
    # It should be rotated; set FRED_API_KEY in the environment to override it.
    fred_api_key: str = field(
        default_factory=lambda: os.environ.get("FRED_API_KEY", "REDACTED")
    )
    fred_series: dict = field(default_factory=lambda: {
        # Rates (daily)
        "DGS10":      "treasury_10y",
        "DGS2":       "treasury_2y",
        "DGS30":      "treasury_30y",
        "DGS3MO":     "treasury_3m",
        "DGS5":       "treasury_5y",
        "DGS1":       "treasury_1y",
        "DFII10":     "tips_10y",
        "DFII5":      "tips_5y",
        "DFF":        "fed_funds",
        "T10YIE":     "inflation_breakeven",
        "T5YIFR":     "fwd_inflation_5y5y",
        # Curve shape (daily)
        "T10Y2Y":     "term_spread_10y2y",
        "T10Y3M":     "term_spread_10y3m",
        # Credit (daily)
        "BAMLH0A0HYM2": "hy_oas",
        "BAMLC0A4CBBB":  "bbb_spread",
        "BAMLC0A0CM":    "ig_oas",
        "BAMLH0A1HYBB":  "bb_oas",
        "BAMLH0A3HYC":   "ccc_oas",
        "TEDRATE":    "ted_spread",
        # DSWP10 (10Y Swap Rate) discontinued 2016 — omitted
        # Equity vol (daily)
        "VIXCLS":     "vix",
        # Commodities (daily)
        "DCOILWTICO": "wti_oil",
        "OVXCLS":     "ovx",
        "DHHNGSP":    "natgas",
        # Gold: London fix (GOLDAMGBD228NLBM) removed from FRED; use GLD ETF instead via etf_tickers
        # FX (daily)
        "DTWEXBGS":   "usd_index",
        "DEXJPUS":    "jpyusd",
        "DEXUSEU":    "usdeur",
        # Funding / Liquidity (daily or weekly)
        "SOFR":       "sofr",
        "RRPONTSYD":  "reverse_repo",
        "WALCL":      "fed_balance_sheet",
        # Activity (weekly)
        "ICSA":       "jobless_claims",
        "CCSA":       "continued_claims",
        # Monthly (kept for reference, excluded from high-freq models by default)
        "CPIAUCSL":   "cpi",
    })
    etf_tickers: list = field(default_factory=lambda: [
        "SPY",   # S&P 500 (market)
        "XLE",   # Energy
        "XLF",   # Financials
        "XLK",   # Technology
        "XLV",   # Health Care
        "XLI",   # Industrials
        "XLC",   # Communication Services (launched 2018-06)
        "XLY",   # Consumer Discretionary
        "XLP",   # Consumer Staples
        "XLU",   # Utilities
        "XLRE",  # Real Estate (launched 2015-10)
        "XLB",   # Materials
        "GLD",   # Gold (proxy — FRED series removed)
    ])
    start_date: str = "2010-01-01"
    min_weeks: int = 156          # 3 * 52
    max_missing: float = 0.20
    min_price: float = 1.0        # exclude tickers with median price below this (penny stock filter)
    max_weekly_return: float = 1.0  # clip weekly returns to [-x, +x] (1.0 = ±100%)
    use_historical_constituents: bool = False  # point-in-time S&P 500 membership
    price_source: Literal["yfinance", "ibkr", "alpaca"] = "ibkr"  # ibkr requires Gateway; alpaca needs API keys
    ibkr_base_url: str = "https://localhost:5001/v1/api"
    alpaca_paper: bool = True  # use paper API keys by default



def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers)
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    df = df[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]]
    df.columns = ["ticker", "name", "sector", "industry"]
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df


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


def _ibkr_search_conid(session, base_url, ticker):
    """Search IBKR for a stock conId. Returns int or None."""
    try:
        r = session.get(f"{base_url}/iserver/secdef/search",
                        params={"symbol": ticker}, timeout=10)
        r.raise_for_status()
        results = r.json()
    except Exception:
        return None
    if not results:
        return None
    for item in results:
        for s in item.get("sections", []):
            if s.get("secType") == "STK":
                return int(item["conid"])
        if "conid" in item:
            return int(item["conid"])
    return int(results[0]["conid"]) if results and "conid" in results[0] else None


def _ibkr_get_history(session, base_url, conid, period="16Y", bar="1d"):
    """Fetch historical daily bars from IBKR. Returns list of dicts or None."""
    try:
        r = session.get(
            f"{base_url}/iserver/marketdata/history",
            params={"conid": conid, "period": period, "bar": bar,
                    "outsideRth": False},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
    except Exception:
        return None
    return data.get("data", None)


def download_prices_ibkr(tickers, start, base_url="https://localhost:5001/v1/api",
                         batch_pause=0.3, verbose=True):
    """Download daily close prices from IBKR Client Portal Gateway.

    Requires the Gateway to be running and authenticated via browser.
    Falls back gracefully — returns whatever it can get.
    """
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    session = requests.Session()
    session.verify = False

    # Check auth
    try:
        r = session.get(f"{base_url}/iserver/auth/status", timeout=5)
        status = r.json()
        if not status.get("authenticated", False):
            raise RuntimeError("IBKR Client Portal Gateway not authenticated. "
                               "Log in via browser at the Gateway URL first.")
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot connect to IBKR Client Portal Gateway at {base_url}. "
            "Start it with: ./bin/run.sh root/conf.yaml")

    start_dt = pd.Timestamp(start)
    years = max(1, int((pd.Timestamp.now() - start_dt).days / 365) + 1)
    period = f"{years}Y"

    all_prices = {}
    failed = []
    n = len(tickers)

    if verbose:
        print(f"  IBKR: resolving contracts for {n} tickers...")

    # Resolve conIds first (batched with rate limiting)
    conid_map = {}
    for i, ticker in enumerate(tickers):
        if verbose and (i + 1) % 50 == 0:
            print(f"    resolved {i + 1}/{n}...", flush=True)
        conid = _ibkr_search_conid(session, base_url, ticker)
        if conid is not None:
            conid_map[ticker] = conid
        else:
            failed.append(ticker)
        time.sleep(batch_pause)

    if verbose:
        print(f"  IBKR: resolved {len(conid_map)}/{n} contracts "
              f"({len(failed)} failed)")

    # Fetch historical data
    if verbose:
        print(f"  IBKR: downloading {period} daily bars...")

    for i, (ticker, conid) in enumerate(conid_map.items()):
        if verbose and (i + 1) % 20 == 0:
            print(f"    downloaded {i + 1}/{len(conid_map)}...", flush=True)
        bars = _ibkr_get_history(session, base_url, conid, period=period)
        if bars:
            dates = []
            closes = []
            for bar_data in bars:
                # IBKR returns timestamp in ms
                ts = bar_data.get("t")
                close = bar_data.get("c")
                if ts is not None and close is not None:
                    dates.append(pd.Timestamp(ts, unit="ms"))
                    closes.append(float(close))
            if dates:
                s = pd.Series(closes, index=pd.DatetimeIndex(dates), name=ticker)
                # Filter to start date
                s = s[s.index >= start_dt]
                if len(s) > 0:
                    all_prices[ticker] = s
                else:
                    failed.append(ticker)
            else:
                failed.append(ticker)
        else:
            failed.append(ticker)
        time.sleep(batch_pause)

    # Keep session alive
    try:
        session.post(f"{base_url}/tickle", timeout=5)
    except Exception:
        pass

    if not all_prices:
        if verbose:
            print("  IBKR: no prices downloaded")
        return pd.DataFrame()

    prices = pd.DataFrame(all_prices)
    # Normalize timestamps to date-only (IBKR returns intraday timestamps)
    prices.index = prices.index.normalize()
    # Drop duplicate dates (can happen at DST boundaries)
    prices = prices[~prices.index.duplicated(keep="last")]
    prices.index.name = "Date"
    prices = prices.sort_index()

    if verbose:
        print(f"  IBKR: got {prices.shape[1]} tickers, "
              f"{prices.shape[0]} days, {len(failed)} failed")

    return prices


def download_prices_alpaca(tickers, start, paper=True, verbose=True):
    """Download daily close prices from Alpaca Data API (IEX feed).

    Requires ALPACA_API_KEY + ALPACA_SECRET_KEY env vars
    (or ALPACA_PAPER_API_KEY / ALPACA_LIVE_API_KEY variants).
    Free tier provides IEX daily bars back to ~2016.
    """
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

    base_url = "https://data.alpaca.markets"
    session = requests.Session()
    session.headers.update({
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key,
    })

    start_str = pd.Timestamp(start).strftime("%Y-%m-%d")
    all_prices = {}
    failed = []

    def _fetch_batch(syms):
        """Fetch bars for a list of symbols. Returns {sym: [{t, c}, ...]}."""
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
            r = session.get(f"{base_url}/v2/stocks/bars", params=params,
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

    # Pre-filter: Alpaca rejects symbols with special chars (e.g. BRK-B, AFS-A, AAMRQ)
    # Keep only uppercase alpha tickers (no hyphens, dots, digits-only suffixes like Q for bankrupt)
    valid_pattern = re.compile(r'^[A-Z]{1,5}$')
    valid_tickers = [t for t in tickers if valid_pattern.match(t)]
    skipped = [t for t in tickers if not valid_pattern.match(t)]
    if verbose and skipped:
        print(f"  Alpaca: skipping {len(skipped)} tickers with special chars "
              f"(e.g. {skipped[:5]})")

    # Process in batches of 50 (Alpaca multi-symbol limit)
    n_batches = (len(valid_tickers) + 49) // 50
    for batch_idx in range(0, len(valid_tickers), 50):
        batch = valid_tickers[batch_idx:batch_idx + 50]
        batch_num = batch_idx // 50 + 1
        if verbose:
            print(f"  Alpaca batch {batch_num}/{n_batches} "
                  f"({len(batch)} tickers)...", flush=True)

        try:
            bars = _fetch_batch(batch)
        except requests.HTTPError:
            # Batch failed — retry individually to isolate bad symbols
            if verbose:
                print(f"    Batch failed, retrying {len(batch)} individually...")
            bars = {}
            for sym in batch:
                try:
                    sym_bars = _fetch_batch([sym])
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


def compute_returns(prices):
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


def download_etf_prices(tickers, start, verbose=True):
    """Download daily ETF prices via yfinance.

    Returns DataFrame of adjusted close prices, indexed by date.
    Used for FWL hybrid covariance estimator (ETFs as observable factors).
    """
    if not tickers:
        return pd.DataFrame()
    if verbose:
        print(f"  Downloading ETF prices for {len(tickers)} tickers...")
    raw = yf.download(tickers, start=start, auto_adjust=True,
                      progress=False, ignore_tz=True, threads=False)
    if raw.empty:
        warnings.warn("ETF download returned empty.")
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        if len(tickers) == 1:
            prices.columns = [tickers[0]]
    if verbose:
        print(f"  ETF prices: {prices.shape[0]} days, {prices.shape[1]} tickers")
        missing = set(tickers) - set(prices.columns)
        if missing:
            print(f"  ETF missing: {missing}")
    return prices


def download_macro(series_dict, start, api_key):
    frames = {}
    for series_id, name in tqdm(series_dict.items(), desc="Fetching macro"):
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start,
                "sort_order": "asc",
            }
        )
        obs = resp.json().get("observations", [])
        s = pd.Series(
            {o["date"]: float(o["value"]) for o in obs if o["value"] != "."},
            name=name
        )
        s.index = pd.to_datetime(s.index)
        frames[name] = s
        time.sleep(0.1)
    return pd.DataFrame(frames).sort_index()


def update_data(cfg: DataConfig, output_dir: Path, verbose=True):
    """Incremental update: pull only new dates since last cached data.

    Reads existing prices.parquet, fetches new bars from Alpaca (or yfinance),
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

    from_date = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    today = pd.Timestamp.now().normalize()

    if last_date >= today - pd.Timedelta(days=1):
        if verbose:
            print("  Data is up to date — nothing to fetch.")
        # Still reload and return
        return load_data(output_dir, cfg)

    new_prices = pd.DataFrame()

    if cfg.price_source == "alpaca":
        try:
            new_prices = download_prices_alpaca(
                tickers, start=from_date,
                paper=cfg.alpaca_paper, verbose=verbose)
        except RuntimeError as e:
            if verbose:
                print(f"  Alpaca failed ({e}), trying yfinance...")

    if new_prices.empty:
        new_prices = download_prices(tickers, start=from_date)

    if new_prices.empty:
        if verbose:
            print("  No new data available.")
        return load_data(output_dir, cfg)

    # Append new rows (only dates after existing data)
    new_prices = new_prices.loc[new_prices.index > last_date]
    if new_prices.empty:
        if verbose:
            print("  No new dates to add.")
        return load_data(output_dir, cfg)

    # Align columns and append
    new_prices = new_prices.reindex(columns=prices.columns)
    prices = pd.concat([prices, new_prices], axis=0)
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.sort_index()
    prices.to_parquet(prices_path)

    if verbose:
        print(f"  Updated: {prices.shape[0]} days "
              f"(+{len(new_prices)} new, through {prices.index[-1].date()})")

    # Recompute returns
    daily_ret, weekly_ret = compute_returns(prices)
    daily_ret.to_parquet(data_dir / "returns_daily.parquet")
    weekly_ret.to_parquet(data_dir / "returns_weekly.parquet")
    if verbose:
        print(f"  Daily returns:  {daily_ret.shape}")
        print(f"  Weekly returns: {weekly_ret.shape}")

    # Update macro
    if verbose:
        print("  Updating macro data...")
    macro = download_macro(cfg.fred_series, cfg.start_date, cfg.fred_api_key)
    macro.to_parquet(data_dir / "macro.parquet")

    # Update ETF prices
    etf_prices = pd.DataFrame()
    etf_daily_ret = pd.DataFrame()
    etf_weekly_ret = pd.DataFrame()
    if cfg.etf_tickers:
        if verbose:
            print("  Updating ETF prices...")
        etf_prices = download_etf_prices(cfg.etf_tickers, cfg.start_date, verbose=verbose)
        if not etf_prices.empty:
            etf_prices.to_parquet(data_dir / "etf_prices.parquet")
            etf_daily_ret, etf_weekly_ret = compute_returns(etf_prices)
            etf_daily_ret.to_parquet(data_dir / "etf_returns_daily.parquet")
            etf_weekly_ret.to_parquet(data_dir / "etf_returns_weekly.parquet")

    universe = get_clean_universe(prices, weekly_ret, cfg.min_weeks, cfg.max_missing, cfg.min_price)
    if verbose:
        print(f"  Clean universe: {len(universe)} tickers")

    constituents = pd.read_parquet(data_dir / "constituents.parquet")
    hist_path = data_dir / "sp500_historical_constituents.parquet"
    hist_constituents = pd.read_parquet(hist_path) if hist_path.exists() else None

    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "universe": universe,
        "hist_constituents": hist_constituents,
        "etf_prices": etf_prices,
        "etf_daily_ret": etf_daily_ret,
        "etf_weekly_ret": etf_weekly_ret,
    }


def get_clean_universe(prices, weekly_ret, min_weeks, max_missing, min_price=1.0):
    # Require at least min_weeks of non-NaN weekly returns (not necessarily contiguous)
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    universe = valid_history
    # Penny stock filter: exclude tickers with median price below threshold
    # (median over non-NaN prices only, so late entrants aren't penalized)
    if min_price > 0:
        median_prices = prices.median()
        above_min = median_prices[median_prices >= min_price].index
        universe = universe.intersection(above_min)
    return universe.sort_values()


# ---------------------------------------------------------------------------
# Historical S&P 500 constituents (point-in-time membership)
# ---------------------------------------------------------------------------

def _normalize_ticker(t):
    """Normalize ticker symbols: BRK.B -> BRK-B (yfinance convention)."""
    return t.replace(".", "-").strip()


def _download_hanshof_constituents(verbose=True):
    """Download daily S&P 500 constituent snapshots from hanshof/sp500_constituents.

    Returns DataFrame [date, ticker] or None on failure.
    Daily snapshots from 1996-01-02 onward; kept as weekly (Fridays) to save memory.
    """
    url = ("https://raw.githubusercontent.com/hanshof/sp500_constituents/"
           "main/sp_500_historical_components.csv")
    if verbose:
        print("  Downloading historical S&P 500 constituents from hanshof/sp500_constituents...")
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
    except Exception as e:
        warnings.warn(f"Failed to download hanshof constituents ({e}).")
        return None

    raw = pd.read_csv(io.StringIO(resp.text))
    if "date" not in raw.columns or "tickers" not in raw.columns:
        warnings.warn("Unexpected columns in hanshof CSV. Expected 'date' and 'tickers'.")
        return None

    # Keep one snapshot per week (Friday) to match our rebalance schedule
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date").resample("W-FRI").last().dropna(subset=["tickers"]).reset_index()

    records = []
    for _, row in raw.iterrows():
        snap_date = row["date"]
        tickers_str = str(row["tickers"])
        for t in tickers_str.split(","):
            t = _normalize_ticker(t)
            if t and 1 <= len(t) <= 5 and t[0].isalpha():
                records.append({"date": snap_date, "ticker": t})

    if not records:
        warnings.warn("No constituent data parsed from hanshof.")
        return None

    hist_df = pd.DataFrame(records)
    hist_df = hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  hanshof: {len(hist_df)} records ({n_dates} weekly snapshots, "
              f"{n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


def _download_riazarbi_constituents(verbose=True):
    """Download monthly S&P 500 constituent snapshots from riazarbi/sp500-scraper.

    Uses iShares IVV holdings parquets (monthly snapshots from ~2006, daily from ~2022).
    Returns DataFrame [date, ticker] or None on failure.
    """
    if verbose:
        print("  Downloading historical S&P 500 constituents from riazarbi/sp500-scraper...")

    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github.v3+json"}

    try:
        resp = requests.get(
            "https://api.github.com/repos/riazarbi/sp500-scraper/git/trees/main",
            headers=headers, timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        ishares_sha = None
        for item in resp.json().get("tree", []):
            if item["path"] == "ishares":
                ishares_sha = item["sha"]
                break
        if ishares_sha is None:
            raise RuntimeError("ishares/ not found in repo tree")

        resp2 = requests.get(
            f"https://api.github.com/repos/riazarbi/sp500-scraper/git/trees/{ishares_sha}?recursive=1",
            headers=headers, timeout=15)
        if resp2.status_code != 200:
            raise RuntimeError(f"HTTP {resp2.status_code}")
        all_files = [t["path"].split("/")[-1] for t in resp2.json().get("tree", [])
                     if t["path"].startswith("sp500/parquet/") and t["path"].endswith(".parquet")]
    except Exception as e:
        warnings.warn(f"Failed to list iShares parquets ({e}).")
        return None

    if not all_files:
        warnings.warn("No parquet files found in riazarbi/sp500-scraper.")
        return None

    # Keep only one snapshot per month (last file of each month)
    monthly = {}
    for fname in sorted(all_files):
        ym = fname[:6]  # YYYYMM
        monthly[ym] = fname  # last file wins
    files = sorted(monthly.values())

    if verbose:
        print(f"  Found {len(all_files)} snapshots, using {len(files)} (monthly)")

    records = []
    base_url = "https://raw.githubusercontent.com/riazarbi/sp500-scraper/main/ishares/sp500/parquet"
    for fname in tqdm(files, desc="Fetching snapshots", disable=not verbose):
        date_str = fname.replace(".parquet", "")
        try:
            snap_date = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}")
        except Exception:
            continue

        url = f"{base_url}/{fname}"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.status_code != 200:
                continue
            df = pd.read_parquet(io.BytesIO(resp.content))
            ticker_col = None
            for candidate in ["symbol", "Symbol", "Ticker", "ticker"]:
                if candidate in df.columns:
                    ticker_col = candidate
                    break
            if ticker_col is None:
                continue
            tickers = df[ticker_col].dropna().astype(str).apply(_normalize_ticker).tolist()
            for t in tickers:
                if not (t and 1 <= len(t) <= 5 and t[0].isalpha()):
                    continue
                if "*" in t or " " in t or "/" in t or t.endswith("-"):
                    continue
                if len(t) in (3, 4) and t[:-1].isalpha() and t[-1].isdigit():
                    continue
                records.append({"date": snap_date, "ticker": t})
        except Exception:
            continue
        time.sleep(0.05)  # be nice to GitHub

    if not records:
        warnings.warn("No constituent data parsed from riazarbi.")
        return None

    hist_df = pd.DataFrame(records)
    hist_df["date"] = pd.to_datetime(hist_df["date"])
    hist_df = hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  riazarbi: {len(hist_df)} records ({n_dates} snapshots, "
              f"{n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


def download_historical_constituents(data_dir: Path, verbose=True, max_age_days=30):
    """Download historical S&P 500 constituent snapshots.

    Tries hanshof/sp500_constituents first (daily, 1996-present), then falls back
    to riazarbi/sp500-scraper (monthly, 2006-present). Merges both if hanshof
    data ends before riazarbi (covers recent gap).

    Returns a DataFrame with columns [date, ticker] — one row per ticker-date pair.
    Caches to data_dir/sp500_historical_constituents.parquet.
    """
    cache_path = data_dir / "sp500_historical_constituents.parquet"
    if cache_path.exists():
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400
        if age_days <= max_age_days:
            if verbose:
                print(f"  Loading cached historical constituents from {cache_path.name} ({age_days:.0f}d old)")
            return pd.read_parquet(cache_path)
        if verbose:
            print(f"  Historical constituents stale ({age_days:.0f}d old, max {max_age_days}d) — re-downloading")

    # Try hanshof first (daily snapshots from 1996)
    hanshof = _download_hanshof_constituents(verbose=verbose)

    # Try riazarbi as supplement/fallback (monthly from 2006, more recent)
    riazarbi = _download_riazarbi_constituents(verbose=verbose)

    if hanshof is not None and riazarbi is not None:
        # Use hanshof as base; append riazarbi rows that extend beyond hanshof's end date
        hanshof_end = hanshof["date"].max()
        riazarbi_new = riazarbi[riazarbi["date"] > hanshof_end]
        if len(riazarbi_new) > 0:
            hist_df = pd.concat([hanshof, riazarbi_new], ignore_index=True)
            if verbose:
                print(f"  Merged: hanshof through {hanshof_end.date()}, "
                      f"riazarbi adds {riazarbi_new['date'].nunique()} snapshots after")
        else:
            hist_df = hanshof
    elif hanshof is not None:
        hist_df = hanshof
    elif riazarbi is not None:
        hist_df = riazarbi
    else:
        warnings.warn("Both constituent sources failed. Falling back to current constituents only.")
        return None

    hist_df = hist_df.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    hist_df.to_parquet(cache_path)
    if verbose:
        n_dates = hist_df["date"].nunique()
        n_tickers = hist_df["ticker"].nunique()
        print(f"  Saved {len(hist_df)} records ({n_dates} snapshots, {n_tickers} unique tickers, "
              f"{hist_df['date'].min().date()} -> {hist_df['date'].max().date()})")
    return hist_df


_stale_snapshot_warned: set = set()


def get_constituent_mask(date, universe, hist_constituents,
                         max_snapshot_age_days=90, stale_action="warn"):
    """Return boolean mask: True for tickers in S&P 500 at `date`.

    Finds the most recent snapshot date <= `date` and checks membership.

    Parameters
    ----------
    date : Timestamp — the date to check membership for
    universe : Index — ticker universe to mask against
    hist_constituents : DataFrame or None — historical constituent table (date, ticker)
    max_snapshot_age_days : int — if the nearest snapshot is older than this, the
        snapshot is considered stale and `stale_action` applies (default 90 days)
    stale_action : str — what to do when the snapshot is stale:
        "warn" (default): log a warning and use the stale snapshot anyway
        "fallback": return all-True mask (treat all tickers as members)

    Returns
    -------
    np.ndarray of bool, shape (len(universe),)
    """
    if hist_constituents is None:
        return np.ones(len(universe), dtype=bool)

    snap_dates = hist_constituents["date"].unique()
    valid = snap_dates[snap_dates <= date]
    if len(valid) == 0:
        return np.ones(len(universe), dtype=bool)

    nearest = valid.max()
    age_days = (pd.Timestamp(date) - pd.Timestamp(nearest)).days

    if age_days > max_snapshot_age_days:
        if stale_action == "fallback":
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Falling back to all-True mask.")
            return np.ones(len(universe), dtype=bool)
        else:
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Using stale snapshot — consider updating historical data.")

    members = set(hist_constituents.loc[hist_constituents["date"] == nearest, "ticker"])
    return np.array([t in members for t in universe], dtype=bool)


def _build_superset_tickers(current_tickers, hist_constituents, verbose=True):
    """Build union of current + all historical tickers."""
    current_set = set(current_tickers)
    hist_set = set(hist_constituents["ticker"].unique()) if hist_constituents is not None else set()
    superset = sorted(current_set | hist_set)
    if verbose:
        n_extra = len(superset) - len(current_set)
        print(f"  Superset universe: {len(superset)} tickers "
              f"({len(current_set)} current + {n_extra} historical-only)")
    return superset


# ---------------------------------------------------------------------------
# Data collection and loading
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

    if cfg.price_source == "ibkr":
        try:
            ibkr_prices = download_prices_ibkr(
                tickers, start=cfg.start_date,
                base_url=cfg.ibkr_base_url, verbose=verbose)
        except RuntimeError as e:
            warnings.warn(f"IBKR download failed ({e}). Falling back to yfinance.")
            ibkr_prices = pd.DataFrame()
            source_used = "yfinance"

        if not ibkr_prices.empty:
            # Check if IBKR returned enough history (paper accounts are limited)
            start_dt = pd.Timestamp(cfg.start_date)
            ibkr_start = ibkr_prices.index.min()
            if ibkr_start > start_dt + pd.Timedelta(days=365):
                if verbose:
                    print(f"  IBKR history starts {ibkr_start.date()} "
                          f"(need {start_dt.date()}). "
                          f"Using yfinance for full history + IBKR for recent data...")
                yf_prices = download_prices(tickers, start=cfg.start_date)
                # Merge: use yfinance as base, overlay IBKR for recent dates
                if not yf_prices.empty:
                    # Align columns
                    common = yf_prices.columns.intersection(ibkr_prices.columns)
                    # Use IBKR data for dates after yfinance ends
                    yf_end = yf_prices.index.max()
                    ibkr_new = ibkr_prices.loc[ibkr_prices.index > yf_end, common]
                    if len(ibkr_new) > 0:
                        prices = pd.concat([yf_prices, ibkr_new], axis=0)
                        source_used = "yfinance+ibkr"
                    else:
                        prices = yf_prices
                        source_used = "yfinance"
                    # Add IBKR-only tickers
                    ibkr_only = ibkr_prices.columns.difference(yf_prices.columns)
                    if len(ibkr_only) > 0:
                        prices = pd.concat([prices, ibkr_prices[ibkr_only]], axis=1)
                else:
                    prices = ibkr_prices
                    source_used = "ibkr (partial)"
            else:
                prices = ibkr_prices
                source_used = "ibkr"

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
                    all_cols = yf_prices.columns.union(alpaca_prices.columns)
                    prices = yf_prices.reindex(columns=all_cols).copy()
                    # Overwrite with Alpaca data where it has values
                    alpaca_reindexed = alpaca_prices.reindex(
                        index=prices.index, columns=all_cols)
                    mask = alpaca_reindexed.notna()
                    prices[mask] = alpaca_reindexed[mask]
                    source_used = "yfinance+alpaca"
                else:
                    prices = alpaca_prices
                    source_used = "alpaca (partial)"
            else:
                prices = alpaca_prices
                source_used = "alpaca"

    if prices.empty:
        if verbose and cfg.price_source in ("ibkr", "alpaca"):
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
    macro.to_parquet(data_dir / "macro.parquet")
    if verbose:
        print(f"  Macro data shape: {macro.shape}")

    # 5. ETF prices (for FWL hybrid covariance estimator)
    etf_prices = pd.DataFrame()
    etf_daily_ret = pd.DataFrame()
    etf_weekly_ret = pd.DataFrame()
    if cfg.etf_tickers:
        if verbose:
            print("Fetching ETF prices...")
        etf_prices = download_etf_prices(cfg.etf_tickers, cfg.start_date, verbose=verbose)
        if not etf_prices.empty:
            etf_prices.to_parquet(data_dir / "etf_prices.parquet")
            etf_daily_ret, etf_weekly_ret = compute_returns(etf_prices)
            etf_daily_ret.to_parquet(data_dir / "etf_returns_daily.parquet")
            etf_weekly_ret.to_parquet(data_dir / "etf_returns_weekly.parquet")
            if verbose:
                print(f"  ETF daily returns:  {etf_daily_ret.shape}")
                print(f"  ETF weekly returns: {etf_weekly_ret.shape}")

    # 6. Universe
    universe = get_clean_universe(prices, weekly_ret, cfg.min_weeks, cfg.max_missing, cfg.min_price)
    if verbose:
        print(f"  Clean universe: {len(universe)} tickers")

    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "universe": universe,
        "hist_constituents": hist_constituents,
        "etf_prices": etf_prices,
        "etf_daily_ret": etf_daily_ret,
        "etf_weekly_ret": etf_weekly_ret,
    }


def load_data(output_dir: Path, cfg: DataConfig):
    """Load previously collected data from disk."""
    data_dir = output_dir / "data"
    constituents = pd.read_parquet(data_dir / "constituents.parquet")
    prices = pd.read_parquet(data_dir / "prices.parquet")
    daily_ret = pd.read_parquet(data_dir / "returns_daily.parquet")
    weekly_ret = pd.read_parquet(data_dir / "returns_weekly.parquet")
    macro = pd.read_parquet(data_dir / "macro.parquet")
    universe = get_clean_universe(prices, weekly_ret, cfg.min_weeks, cfg.max_missing, cfg.min_price)

    # Load historical constituents if available
    hist_path = data_dir / "sp500_historical_constituents.parquet"
    hist_constituents = pd.read_parquet(hist_path) if hist_path.exists() else None

    # Load ETF data if available
    etf_prices = pd.DataFrame()
    etf_daily_ret = pd.DataFrame()
    etf_weekly_ret = pd.DataFrame()
    etf_path = data_dir / "etf_prices.parquet"
    if etf_path.exists():
        etf_prices = pd.read_parquet(etf_path)
        etf_dr = data_dir / "etf_returns_daily.parquet"
        etf_wr = data_dir / "etf_returns_weekly.parquet"
        if etf_dr.exists():
            etf_daily_ret = pd.read_parquet(etf_dr)
        if etf_wr.exists():
            etf_weekly_ret = pd.read_parquet(etf_wr)

    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "universe": universe,
        "hist_constituents": hist_constituents,
        "etf_prices": etf_prices,
        "etf_daily_ret": etf_daily_ret,
        "etf_weekly_ret": etf_weekly_ret,
    }
