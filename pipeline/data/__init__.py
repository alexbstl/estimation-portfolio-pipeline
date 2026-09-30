"""
Data layer: S&P 500 constituents, prices, returns, macro and ETF data.

    from pipeline.data import DataConfig, collect_data, load_data

Modules:
  config.py        DataConfig
  constituents.py  current (Wikipedia) + point-in-time S&P 500 membership
  prices.py        yfinance / Alpaca daily closes, the merge between them, the
                   vendor re-adjustment check the incremental update runs over
                   its download overlap, and the price-level discontinuity
                   check (recycled listings, unadjusted splits, bad prints)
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
)
from .macro import (AVAILABILITY_LAG_DAYS, MacroAvailabilityWarning, available_macro,
                    download_macro, macro_health)
from .prices import (
    apply_price_rescales,
    download_prices,
    download_prices_alpaca,
    flag_price_discontinuities,
    mask_price_discontinuities,
    merge_price_sources,
    price_adjustment_report,
    price_discontinuity_mask,
)
from .store import collect_data, load_data, update_data
from .universe import (
    apply_universe_config,
    compute_returns,
    eligible_at,
    get_clean_universe,
    last_valid_date,
)

__all__ = [
    "DataConfig",
    "AVAILABILITY_LAG_DAYS",
    "MacroAvailabilityWarning",
    "available_macro",
    "collect_data",
    "update_data",
    "load_data",
    "get_constituent_mask",
    "compute_returns",
    "eligible_at",
    "get_clean_universe",
    "last_valid_date",
    "apply_universe_config",
    "get_sp500_tickers",
    "download_historical_constituents",
    "download_prices",
    "download_prices_alpaca",
    "merge_price_sources",
    "price_adjustment_report",
    "apply_price_rescales",
    "flag_price_discontinuities",
    "price_discontinuity_mask",
    "mask_price_discontinuities",
    "download_macro",
    "macro_health",
    "download_fundamentals",
    "fundamentals_health",
    "fundamentals_coverage",
    "download_etf_prices",
]
