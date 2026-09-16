"""ETF price downloads (observable factors for the FWL hybrid estimator)."""
import warnings

import pandas as pd
import yfinance as yf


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
