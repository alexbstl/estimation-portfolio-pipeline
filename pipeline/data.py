"""
Data collection: S&P 500 constituents, prices, returns, macro from FRED.
"""
import io
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

from .config import DataConfig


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


def download_prices(tickers, start):
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=True)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
    return prices


def compute_returns(prices):
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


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


def get_clean_universe(prices, weekly_ret, min_weeks, max_missing):
    missing = prices.isna().mean()
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    clean_missing = missing[missing <= max_missing].index
    return valid_history.intersection(clean_missing).sort_values()


def collect_data(cfg: DataConfig, output_dir: Path, verbose=True):
    """
    Run full data collection pipeline.

    Returns dict with keys: constituents, prices, daily_ret, weekly_ret, macro, universe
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

    # 2. Prices
    tickers = constituents["ticker"].tolist()
    if verbose:
        print(f"Downloading prices for {len(tickers)} tickers...")
    prices = download_prices(tickers, start=cfg.start_date)
    prices.to_parquet(data_dir / "prices.parquet")
    if verbose:
        print(f"  Price data shape: {prices.shape}")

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

    # 5. Universe
    universe = get_clean_universe(prices, weekly_ret, cfg.min_weeks, cfg.max_missing)
    if verbose:
        print(f"  Clean universe: {len(universe)} tickers")

    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "universe": universe,
    }


def load_data(output_dir: Path, cfg: DataConfig):
    """Load previously collected data from disk."""
    data_dir = output_dir / "data"
    constituents = pd.read_parquet(data_dir / "constituents.parquet")
    prices = pd.read_parquet(data_dir / "prices.parquet")
    daily_ret = pd.read_parquet(data_dir / "returns_daily.parquet")
    weekly_ret = pd.read_parquet(data_dir / "returns_weekly.parquet")
    macro = pd.read_parquet(data_dir / "macro.parquet")
    universe = get_clean_universe(prices, weekly_ret, cfg.min_weeks, cfg.max_missing)
    return {
        "constituents": constituents,
        "prices": prices,
        "daily_ret": daily_ret,
        "weekly_ret": weekly_ret,
        "macro": macro,
        "universe": universe,
    }