"""Data collection configuration."""
import os
from dataclasses import dataclass, field
from typing import Literal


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
        # TEDRATE (ted_spread) discontinued by FRED 2022-01, removed 2026-09
        # DSWP10 (10Y Swap Rate) discontinued 2016 — omitted
        # Equity vol (daily)
        "VIXCLS":     "vix",
        # Implied vol (daily) — risk-side regressors; excluded from the alpha
        # estimators' default column set (see pipeline/returns/macro_cols.py).
        "VXNCLS":     "vxn",      # Cboe Nasdaq-100 volatility
        "RVXCLS":     "rvx",      # Cboe Russell 2000 volatility
        "VXVCLS":     "vix3m",    # Cboe 3-month S&P 500 volatility
        "GVZCLS":     "gvz",      # Cboe gold ETF volatility
        # EVZCLS (evz, Cboe EuroCurrency ETF volatility) discontinued by FRED
        # 2025-03-11 — omitted rather than shipped as a permanently stale column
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
    # Benchmark ETFs for the evaluation layer. Deliberately kept out of
    # ``etf_tickers``: every column of the ETF weekly returns becomes a factor
    # in the FWL factor model, and a benchmark is not a factor.
    benchmark_tickers: list = field(default_factory=lambda: [
        "SPY",   # S&P 500
        "QQQ",   # Nasdaq 100
    ])
    start_date: str = "2010-01-01"
    min_weeks: int = 156          # 3 * 52
    max_missing: float = 0.20
    min_price: float = 1.0        # exclude tickers with median price below this (penny stock filter)
    # Price-health filter. A close more than ``5x`` away from the median of
    # the surrounding 21 trading days is a recycled listing, an unadjusted
    # corporate action or a bad print, never a market move; ``max_discontinuities``
    # is how many such closes a ticker may have and stay in the clean universe.
    # 0 admits none; ``None`` turns the check off (the pre-2026-09 behaviour).
    # ``discontinuity_action`` picks the remedy — see ``universe.get_clean_universe``.
    max_discontinuities: int | None = 0
    discontinuity_action: Literal["drop_ticker", "mask_days"] = "drop_ticker"
    discontinuity_repair_max_fraction: float = 0.05  # mask_days only
    max_weekly_return: float = 1.0  # clip weekly returns to [-x, +x] (1.0 = ±100%)
    use_historical_constituents: bool = False  # point-in-time S&P 500 membership
    # Pull the SEC EDGAR fundamentals slice (shares outstanding, book equity and
    # the filer's SIC code) into ``fundamentals.parquet``. On by default, but it
    # needs the ``SEC_USER_AGENT`` contact string in the environment — see
    # ``pipeline/data/fundamentals.py`` — so a machine without one sets this
    # false rather than failing the download. Nothing in the *default* risk
    # model reads the file: it feeds the optional ``size`` / ``value`` styles
    # and the optional ``factor_model.sector_fallback: sic``.
    fundamentals: bool = True
    # "yfinance" (default): free, no auth, rate-limited.
    # "alpaca": REST API, needs ALPACA_API_KEY + ALPACA_SECRET_KEY; IEX daily bars
    #           back to ~2016, merged on top of yfinance for the earlier history.
    price_source: Literal["yfinance", "alpaca"] = "yfinance"
    alpaca_paper: bool = True  # use paper API keys by default
