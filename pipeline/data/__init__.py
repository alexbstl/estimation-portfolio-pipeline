"""
Data layer: S&P 500 constituents, prices, returns, macro and ETF data.

    from pipeline.data import DataConfig, collect_data, load_data

Modules:
  config.py        DataConfig
  constituents.py  current (Wikipedia) + point-in-time S&P 500 membership
  prices.py        yfinance / Alpaca daily closes and the merge between them
  macro.py         FRED series
  fundamentals.py  SEC EDGAR shares outstanding, book equity, SIC code
  etf.py           sector/market ETF closes (observable factors)
  universe.py      returns computation + clean-universe filter
  store.py         collect_data / update_data / load_data and the parquet layout

Price sources:
  - yfinance (default): free, no auth needed, rate-limited
  - alpaca: REST API (requires ALPACA_API_KEY + ALPACA_SECRET_KEY env vars);
    IEX daily bars back to ~2016, merged over yfinance for earlier history
"""
from .config import DataConfig
from .constituents import (
    download_historical_constituents,
    get_constituent_mask,
    get_sp500_tickers,
)
from .etf import download_etf_prices
from .fundamentals import (
    download_fundamentals,
    fundamentals_coverage,
    fundamentals_health,
    sic_to_sector,
)
from .macro import download_macro, macro_health
from .prices import (
    download_prices,
    download_prices_alpaca,
    merge_price_sources,
)
from .store import collect_data, load_data, update_data
from .universe import compute_returns, get_clean_universe

__all__ = [
    "DataConfig",
    "collect_data",
    "update_data",
    "load_data",
    "get_constituent_mask",
    "compute_returns",
    "get_clean_universe",
    "get_sp500_tickers",
    "download_historical_constituents",
    "download_prices",
    "download_prices_alpaca",
    "merge_price_sources",
    "download_macro",
    "macro_health",
    "download_fundamentals",
    "fundamentals_health",
    "fundamentals_coverage",
    "sic_to_sector",
    "download_etf_prices",
]
