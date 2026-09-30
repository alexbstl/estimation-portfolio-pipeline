"""Data collection configuration."""
import os
from dataclasses import dataclass, field
from typing import Literal, Optional

# Ticker changes the data store has to know about, ``{old: new}``.
#
# The price vendor serves a company under its current symbol only, so on a
# ticker change the old column simply stops and, after the next refresh, a new
# column starts. Without this map the two halves are two different names to the
# pipeline, and the old one's history is orphaned. On load the old column is
# spliced into the new one (the new one's prices win where both exist, the old
# history fills the rest) and the old column is dropped; the membership tables
# are mapped the same way (``universe.apply_ticker_renames``).
#
# To add one: put ``"OLD": "NEW"`` here, with the date and a source in the
# comment. Nothing needs downloading by hand; the next refresh fetches NEW
# because it is in the current constituents.
TICKER_RENAMES = {
    # Bank of New York Mellon: BK -> BNY took effect 2026-05-21 (BNY's
    # announcement of 2026-05-11). The cached BK column stops on 2026-04-15,
    # five weeks earlier, which this change does NOT explain; why that feed
    # stopped is an open per-symbol data question (TODO.md, audit section).
    "BK": "BNY",
}

# Spellings of one listing that differ between sources, ``{variant: panel}``.
#
# Not a ticker change: the company never moved, the sources just write the
# share-class separator differently. The membership history (riazarbi's
# snapshots) drops it (``BRKB``), while the price vendor and the current
# Wikipedia list keep it (``BRK-B``). Unmapped, the history names a column
# that holds no prices, so Berkshire was never eligible before the 2026-09-24
# snapshot and Brown-Forman only from 2015. Applied to both membership tables
# on load, with ``TICKER_RENAMES`` (``universe.rename_tickers``); the price
# panel already uses the dashed form. Found by matching every membership
# ticker against the price columns with ``-`` and ``.`` removed (2026-09-24):
# these two are the only matches.
TICKER_ALIASES = {
    "BRKB": "BRK-B",   # Berkshire Hathaway class B
    "BFB": "BF-B",     # Brown-Forman class B
}


@dataclass
class DataConfig:
    # Read from the FRED_API_KEY environment variable only; there is no default.
    # Downloading macro data without one fails with a clear error
    # (``macro.download_macro``); loading the cached macro.parquet never needs it.
    fred_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("FRED_API_KEY")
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
    # Minimum history, missingness and the price floor are not here: they are
    # about the stock, not the vendor series, and are judged per rebalance
    # date on the data up to it (``BacktestSpec.eligibility``,
    # ``universe.eligible_at``; audit A09). Only the price-health filter below
    # is applied over the full sample.
    # Price-health filter. A close more than ``5x`` away from the median of
    # the surrounding 21 trading days is a recycled listing, an unadjusted
    # corporate action or a bad print, never a market move; ``max_discontinuities``
    # is how many such closes a ticker may have and stay in the clean universe.
    # 0 admits none; ``None`` turns the check off (the pre-2026-09 behaviour).
    # ``discontinuity_action`` picks the remedy — see ``universe.get_clean_universe``.
    max_discontinuities: int | None = 0
    discontinuity_action: Literal["drop_ticker", "mask_days"] = "drop_ticker"
    discontinuity_repair_max_fraction: float = 0.05  # mask_days only
    # Partial vendor days. A trading day with fewer prices than this fraction
    # of the median count over the 20 trading days before it is dropped from
    # the panel, on every load and update, and named once in the log
    # (``prices.thin_price_days``). ``None`` keeps every row.
    min_day_coverage: float | None = 0.5
    max_weekly_return: float = 1.0  # clip weekly returns to [-x, +x] (1.0 = ±100%)
    use_historical_constituents: bool = False  # point-in-time S&P 500 membership
    # Pull the SEC EDGAR fundamentals slice (shares outstanding, book equity and
    # the filer's SIC code) into ``fundamentals.parquet``. On by default, but it
    # needs the ``SEC_USER_AGENT`` contact string in the environment — see
    # ``pipeline/data/fundamentals.py`` — so a machine without one sets this
    # false rather than failing the download. Nothing in the *default* risk
    # model reads the file: it feeds the optional fundamental styles.
    fundamentals: bool = True
    # "yfinance" (default): free, no auth, rate-limited.
    # "alpaca": REST API, needs ALPACA_API_KEY + ALPACA_SECRET_KEY; IEX daily bars
    #           back to ~2016, merged on top of yfinance for the earlier history.
    price_source: Literal["yfinance", "alpaca"] = "yfinance"
    alpaca_paper: bool = True  # use paper API keys by default
