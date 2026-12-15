"""Data collection configuration."""
import os
from dataclasses import dataclass, field
from typing import Literal, NamedTuple, Optional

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


class SymbolMove(NamedTuple):
    """One row of ``SYMBOL_MOVES``: before ``before``, index member ``symbol`` is ``column``."""
    symbol: str             # the symbol as the membership history writes it
    before: str             # membership rows dated strictly before this day are relabelled...
    column: Optional[str]   # ...to the price column that holds that security; None: no
                            # column does (a gone company whose symbol's column holds
                            # another), so the rows are dropped rather than priced wrong
    why: str                # the event, its date and the source


# Symbols that moved from one security to another, ``SymbolMove`` rows.
#
# Not a ticker change: the price vendor follows the *security* (one column per
# listing, carried across a change of symbol), the membership history follows
# the *symbol*. When a symbol passes from one company to another while the
# first company lives on under a new symbol, the history's rows for the old
# symbol, before the move, name the column that is now the second company's.
# Each entry relabels those rows, so the index member is priced from the
# column that holds it. Applied to both membership tables on load with the
# other maps (``universe.rename_tickers``); tables with no ``date`` column (the
# current list) are left alone. Each entry matches the symbol as the history
# writes it, so the order of the entries does not matter. A snapshot that then
# names the column twice keeps one row.
SYMBOL_MOVES = [
    # Ingersoll-Rand plc (CIK 1466258) spun its industrial segment into
    # Gardner Denver Holdings (CIK 1699150) on 2020-03-02; Gardner Denver
    # became Ingersoll Rand Inc and took IR, and Ingersoll-Rand plc became
    # Trane Technologies and moved to TT (EDGAR: 1466258 renamed 2020-02-24,
    # 8-K 2020-03-02; 1699150 renamed 2020-02-26, S-8 2020-03-02). The cached
    # TT column is Ingersoll-Rand from 2010; the IR column starts at Gardner
    # Denver's IPO, 2017-05-12. So the history's IR before the move is TT's
    # column. (The history also lists Ingersoll-Rand as TT for 2010-11..2014-10:
    # its source wrote today's symbols there, as with ANTM for WLP and ZBH for
    # ZMH, and switched back to the symbols of the day on 2014-11-28.)
    SymbolMove("IR", "2020-03-02", "TT",
               "IR spin-off 2020-03-02: Ingersoll-Rand plc -> TT, Gardner Denver -> IR"),

    # Renamed companies (2026-09-30). The membership history writes the symbol
    # of the day; the vendor files the company's whole history under today's
    # symbol, so the old symbol's column is empty and the company was unpriced
    # for its whole membership (Anthem as ANTM 2006-10..2022-05; ELV holds it).
    # Each old symbol's rows are relabelled to today's column. Its rows all end
    # before ``before``, the first snapshot that lists the new symbol after
    # them. Verified two ways: the filer (CIK) carries both names in EDGAR, and
    # the column moves with the member's own price in the iShares holdings
    # files the history is built from (monthly returns, correlation 0.97 to
    # 1.00 over the old symbol's rows; TODO.md lists each). Where the CIK
    # changed (a merger into a new registrant whose shares replaced the old
    # one-for-one) both are named; the column is still the old security's.
    SymbolMove("MMC",   "2026-01-30", "MRSH", "Marsh & McLennan, ticker MMC -> MRSH 2026-01 (CIK 62709)"),
    SymbolMove("ABC",   "2023-09-29", "COR",  "AmerisourceBergen renamed Cencora 2023-08 (CIK 1140859)"),
    SymbolMove("PKI",   "2023-05-31", "RVTY", "PerkinElmer renamed Revvity 2023-04 (CIK 31791)"),
    SymbolMove("WLP",   "2022-06-30", "ELV",  "WellPoint, renamed Anthem 2014-12 (CIK 1156039)"),
    SymbolMove("ANTM",  "2022-06-30", "ELV",  "Anthem renamed Elevance Health 2022-06 (CIK 1156039)"),
    SymbolMove("BLL",   "2022-05-31", "BALL", "Ball Corp, ticker BLL -> BALL 2022-05 (CIK 9389)"),
    SymbolMove("DISCA", "2022-04-29", "WBD",  "Discovery series A, renamed Warner Bros. Discovery 2022-04 (CIK 1437107)"),
    SymbolMove("COG",   "2021-10-29", "CTRA", "Cabot Oil & Gas renamed Coterra Energy 2021-09 (CIK 858470)"),
    SymbolMove("MYL",   "2020-11-30", "VTRS", "Mylan, combined into Viatris 2020-11-16 one-for-one (CIK 1792044)"),
    SymbolMove("UTX",   "2020-04-30", "RTX",  "United Technologies renamed Raytheon Technologies 2020-04 (CIK 101829)"),
    SymbolMove("SYMC",  "2022-11-30", "GEN",  "Symantec, renamed NortonLifeLock 2019-11 (CIK 849399)"),
    SymbolMove("NLOK",  "2022-11-30", "GEN",  "NortonLifeLock renamed Gen Digital 2022-10 (CIK 849399)"),
    SymbolMove("HCP",   "2024-03-29", "DOC",  "HCP, renamed Healthpeak 2019-10 (CIK 765880)"),
    SymbolMove("PEAK",  "2024-03-29", "DOC",  "Healthpeak, ticker PEAK -> DOC 2024-03 (CIK 765880)"),
    SymbolMove("TMK",   "2019-08-30", "GL",   "Torchmark renamed Globe Life 2019-08 (CIK 320335)"),
    SymbolMove("HRS",   "2019-07-31", "LHX",  "Harris, renamed L3Harris on the L3 merger 2019-06 (CIK 202058)"),
    SymbolMove("PX",    "2018-10-31", "LIN",  "Praxair (CIK 884905), merged into Linde plc 2018-10-31 one-for-one (CIK 1707925)"),
    SymbolMove("DPS",   "2022-06-30", "KDP",  "Dr Pepper Snapple renamed Keurig Dr Pepper 2018-07 (CIK 1418135)"),
    SymbolMove("LTD",   "2021-08-31", "BBWI", "Limited Brands, renamed L Brands 2013-03 (CIK 701985)"),
    SymbolMove("LB",    "2021-08-31", "BBWI", "L Brands renamed Bath & Body Works 2021-07 (CIK 701985)"),
    SymbolMove("LUK",   "2018-05-31", "JEF",  "Leucadia renamed Jefferies Financial Group 2018-05 (CIK 96223)"),
    SymbolMove("FB",    "2022-06-30", "META", "Facebook renamed Meta Platforms 2021-10, ticker 2022-06 (CIK 1326801)"),
    SymbolMove("HCN",   "2018-02-28", "WELL", "Health Care REIT renamed Welltower 2015-09, ticker 2018-02 (CIK 766704)"),
    SymbolMove("PCLN",  "2018-02-28", "BKNG", "Priceline renamed Booking Holdings 2018-02 (CIK 1075531)"),
    SymbolMove("COH",   "2017-10-31", "TPR",  "Coach renamed Tapestry 2017-10 (CIK 1116132)"),
    SymbolMove("BHI",   "2019-10-31", "BKR",  "Baker Hughes Inc (CIK 808362), into Baker Hughes a GE Co 2017-07 one share each (CIK 1701605)"),
    SymbolMove("BHGE",  "2019-10-31", "BKR",  "Baker Hughes a GE Co renamed Baker Hughes Co 2019-10 (CIK 1701605)"),
    SymbolMove("MHFI",  "2016-04-29", "SPGI", "McGraw Hill Financial renamed S&P Global 2016-04 (CIK 64040)"),
    SymbolMove("RE",    "2023-07-31", "EG",   "Everest Re Group renamed Everest Group 2023-07 (CIK 1095073)"),
    SymbolMove("FLT",   "2024-03-29", "CPAY", "FleetCor renamed Corpay 2024-03 (CIK 1175454)"),
    SymbolMove("WLTW",  "2022-01-31", "WTW",  "Willis Towers Watson, ticker WLTW -> WTW 2022-01 (CIK 1140536)"),
    SymbolMove("CTL",   "2020-09-30", "LUMN", "CenturyLink renamed Lumen Technologies 2020-09 (CIK 18926)"),
    SymbolMove("KORS",  "2019-01-31", "CPRI", "Michael Kors renamed Capri Holdings 2018-12 (CIK 1530721)"),
    SymbolMove("CBG",   "2018-03-29", "CBRE", "CB Richard Ellis / CBRE Group, ticker CBG -> CBRE 2018-03 (CIK 1138118)"),
    SymbolMove("JEC",   "2019-12-31", "J",    "Jacobs Engineering, ticker JEC -> J 2019-12 (CIK 52988)"),
    SymbolMove("DLPH",  "2017-12-29", "APTV", "Delphi Automotive renamed Aptiv 2017-12 (CIK 1521332)"),
    SymbolMove("FI",    "2025-11-28", "FISV", "Fiserv traded as FI 2023-06..2025-11, then FISV again (CIK 798354)"),
    SymbolMove("CDAY",  "2024-02-29", "DAY",  "Ceridian HCM renamed Dayforce 2024-02; DAY column starts at the 2018 IPO"),
    SymbolMove("MOT",   "2011-01-31", "MSI",  "Motorola Inc, renamed Motorola Solutions at the 2011-01 split (CIK 68505)"),
    SymbolMove("GCI",   "2015-06-30", "TGNA", "Gannett renamed TEGNA at the 2015-06 publishing spin-off (CIK 39899)"),
    SymbolMove("ZMH",   "2015-06-30", "ZBH",  "Zimmer Holdings renamed Zimmer Biomet 2015-06 (CIK 1136869)"),
    SymbolMove("PCS",   "2019-07-31", "TMUS", "MetroPCS, renamed T-Mobile US on the 2013-04 combination (CIK 1283699)"),
    SymbolMove("NU",    "2015-02-27", "ES",   "Northeast Utilities renamed Eversource Energy 2015 (CIK 72741)"),
    SymbolMove("KFT",   "2014-03-31", "MDLZ", "Kraft Foods Inc renamed Mondelez International 2012-10 (CIK 1103982)"),
    SymbolMove("CBS",   "2025-08-29", "PSKY", "CBS, renamed ViacomCBS 2019-12 (CIK 813828); PSKY holds the class B line"),
    SymbolMove("VIAC",  "2025-08-29", "PSKY", "ViacomCBS renamed Paramount Global 2022-02 (CIK 813828)"),
    SymbolMove("PARA",  "2025-08-29", "PSKY", "Paramount Global into Paramount Skydance 2025-08-07 (CIK 813828 -> 2041610)"),
    SymbolMove("DWDP",  "2019-06-28", "DD",   "DowDuPont renamed DuPont de Nemours 2019-06 (CIK 1666700)"),
    SymbolMove("ARNC",  "2020-04-30", "HWM",  "Arconic Inc renamed Howmet Aerospace at the 2020-04 split (CIK 4281)"),
    SymbolMove("Q",     "2017-11-30", "IQV",  "Quintiles IMS renamed IQVIA 2017-11 (CIK 1478242); Q is Qnity from 2025"),
    SymbolMove("UA",    "2016-04-08", "UAA",  "Under Armour class A traded as UA until the 2016-04 class C issue (CIK 1336917)"),

    # iShares holdings codes (2026-09-30). Until the 2014-02-28 snapshot the
    # holdings files the history is built from list some US companies under a
    # foreign listing's code (General Electric as GEC, Visa as VISA). Some codes
    # are empty columns; others are a different US company's symbol, so the
    # member was priced as that company (M&T Bank as MTZ, which is MasTec).
    # Identified by the name and ISIN in the same files, and checked against
    # the iShares prices as above. From 2014-03-31 the files use the US symbols.
    SymbolMove("GEC",   "2014-03-31", "GE",   "General Electric under iShares code GEC (CIK 40545)"),
    SymbolMove("ALD",   "2014-03-31", "HON",  "Honeywell under iShares code ALD (CIK 773840)"),
    SymbolMove("MWZ",   "2014-03-31", "MET",  "MetLife under iShares code MWZ (CIK 1099219)"),
    SymbolMove("MX4A",  "2014-03-31", "CME",  "CME Group under iShares code MX4A (CIK 1156375)"),
    SymbolMove("SLBA",  "2014-03-31", "SLB",  "Schlumberger under iShares code SLBA (CIK 87347)"),
    SymbolMove("UUM",   "2014-03-31", "UNM",  "Unum under iShares code UUM (CIK 5513)"),
    SymbolMove("VISA",  "2014-03-31", "V",    "Visa under iShares code VISA (CIK 1403161)"),
    SymbolMove("LTR",   "2014-03-31", "L",    "Loews under iShares code LTR (CIK 60086)"),
    SymbolMove("NTH",   "2014-03-31", "NOC",  "Northrop Grumman under iShares code NTH (CIK 1133421)"),
    SymbolMove("QCI",   "2014-03-31", "QCOM", "Qualcomm under iShares code QCI (CIK 804328)"),
    SymbolMove("LOM",   "2014-03-31", "LMT",  "Lockheed Martin under iShares code LOM (CIK 936468)"),
    SymbolMove("MTZ",   "2014-03-31", "MTB",  "M&T Bank under iShares code MTZ, MasTec's symbol (CIK 36270)"),
    SymbolMove("SWG",   "2014-03-31", "SCHW", "Charles Schwab under iShares code SWG (CIK 316709)"),
    SymbolMove("MPN",   "2014-03-31", "MPC",  "Marathon Petroleum under iShares code MPN (CIK 1510295)"),
    SymbolMove("KTF",   "2014-03-31", "MDLZ", "Mondelez under iShares code KTF (CIK 1103982)"),
    SymbolMove("INCO",  "2014-05-30", "INTC", "Intel under iShares code INCO, to 2014-04-30 (CIK 50863)"),

    # Renamed companies whose new symbol had no column yet (2026-12-14). As
    # above, but today's symbol was neither a member nor in the panel, so the
    # column was fetched first (an update with these as extra tickers:
    # store._add_new_tickers). Verified the same two ways: EDGAR's name
    # history for the CIK, and monthly returns of the member's own iShares
    # price against the new column, correlation 0.999..1.000 over its rows.
    # Adtalem, the TODO's target for DV, renamed itself again in 2026-01.
    SymbolMove("GPS",   "2022-02-28", "GAP",  "Gap Inc, ticker GPS -> GAP 2024-08 (CIK 39911)"),
    SymbolMove("ADS",   "2020-06-30", "BFH",  "Alliance Data Systems renamed Bread Financial 2022-03-23 (CIK 1101215)"),
    SymbolMove("FBHS",  "2022-12-30", "FBIN", "Fortune Brands Home & Security renamed Fortune Brands Innovations 2022-12-14 (CIK 1519751)"),
    SymbolMove("WYND",  "2014-11-28", "TNL",  "Wyndham Worldwide, written with its 2018 symbol until 2014-11 (CIK 1361658)"),
    SymbolMove("WYN",   "2018-05-31", "TNL",  "Wyndham Worldwide, renamed Wyndham Destinations 2018-05, Travel + Leisure 2021-02 (CIK 1361658)"),
    SymbolMove("DV",    "2012-10-31", "CVSA", "DeVry, renamed Adtalem (ATGE) 2017-05, Covista (CVSA) 2026-01-28 (CIK 730464)"),
    SymbolMove("HFC",   "2021-06-30", "DINO", "HollyFrontier (CIK 48039), into HF Sinclair 2022-03-14 one-for-one (CIK 1915657)"),

    # Columns that held a different company (2026-12-14). Found by comparing
    # each priced member with its own iShares price (by ISIN; monthly returns
    # from 2010). Three collisions: a merger left the surviving security with
    # the *other* party's symbol, so before the merger the column was priced
    # as one member while the history names another with that symbol. Each
    # time the relabel is taken: the column moves with the relabelled company
    # (0.998..0.999) and not with the one the history wrote (0.55..0.82),
    # which is gone and served by no column, so it was priced with the wrong
    # company's returns and is lost either way. Its rows are dropped (column
    # None) wherever the relabel does not already fold them into one row.
    SymbolMove("JCI",   "2016-09-30", None,   "Johnson Controls Inc (CIK 53669), merged into Tyco 2016-09-02; "
                                              "the JCI column is Tyco's security before it (0.55)"),
    SymbolMove("TYC",   "2016-09-30", "JCI",  "Tyco International (CIK 833444), renamed Johnson Controls International "
                                              "plc on the merger and took JCI (0.999 either side of the 2012-09 spin-offs)"),
    # The source wrote ACE as CB (today's symbol) for 2010-07..2014-10, so those
    # CB rows are ACE already; before ACE joined (2010-07-30) CB is Chubb Corp alone.
    SymbolMove("CB",    "2010-07-30", None,   "Chubb Corp (CIK 20171), acquired by ACE 2016-01-14; the CB column "
                                              "is ACE's security (0.71)"),
    SymbolMove("ACE",   "2016-01-29", "CB",   "ACE Ltd (CIK 896159), renamed Chubb Ltd on the 2016-01-14 merger "
                                              "and took CB (0.998)"),
    # Dow Chemical holders got one DowDuPont share each, DuPont holders 1.282,
    # so the DD column (DowDuPont, then DuPont de Nemours) is Dow's security
    # before 2017-09. The 2019-06-03 price correction (prices.PRICE_CORRECTIONS)
    # is about the Corteva distribution and stays as measured.
    SymbolMove("DD",    "2017-09-01", None,   "E. I. du Pont (CIK 30554), into DowDuPont 2017-08-31; the DD "
                                              "column is Dow Chemical's security before it (0.82)"),
    SymbolMove("DOW",   "2017-09-01", "DD",   "Dow Chemical (CIK 29915), into DowDuPont 2017-08-31 one-for-one (0.999)"),

    # And two more like the renamed companies and iShares codes above.
    SymbolMove("BBT",   "2019-12-31", "TFC",  "BB&T renamed Truist Financial 2019-12 (CIK 92230; 0.998); the BBT "
                                              "column is Beacon Financial (Berkshire Hills, 0.64)"),
    SymbolMove("QLG",   "2011-01-31", None,   "QLogic (QLGC, CIK 918386) under iShares code QLG; the QLG column is "
                                              "another security, QLGC is not served (acquired by Cavium 2016-08)"),
]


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
