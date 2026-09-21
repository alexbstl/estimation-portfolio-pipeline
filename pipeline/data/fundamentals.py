"""Company fundamentals from SEC EDGAR: shares outstanding, book equity, SIC code.

Three free, keyless endpoints, all under a mandatory ``User-Agent`` (see
``_headers``):

    https://www.sec.gov/files/company_tickers.json          ticker -> CIK
    https://www.sec.gov/include/ticker.txt                  ticker -> CIK, wider
    https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json   XBRL facts
    https://data.sec.gov/submissions/CIK##########.json     filer metadata, SIC

(Both ticker files, because neither is complete -- see ``ticker_to_cik``.)

**Everything is keyed by the FILING date, not the period end.** A balance sheet
dated 2015-06-30 is not knowledge anyone had on 2015-06-30; it became public
when the 10-Q carrying it was filed, six or seven weeks later. EDGAR gives both
dates on every fact (``end`` and ``filed``), and this module keeps ``filed``,
so that a point-in-time join ("the latest filing on or before this Friday")
cannot see a number before the market could. The cost is that the *level* is
stale by one reporting lag, which is the right trade: a stale book value is a
worse estimate, a peeked one is not an estimate at all.

Two facts are extracted per filing:

``shares``        ``dei:EntityCommonStockSharesOutstanding``, units ``shares``.
                  The cover-page count of common shares outstanding. It is a
                  raw count, *not* retroactively restated for later splits --
                  which matters, because the price panel is split-adjusted; see
                  ``split_adjust_shares``.
``book_equity``   ``us-gaap:StockholdersEquity``, units ``USD`` -- equity
                  attributable to the parent. Filings that report only the
                  wider ``us-gaap:StockholdersEquityIncludingPortionAttributable
                  ToNoncontrollingInterest`` fall back to it (it is the same
                  line plus minority interests, so the two are within a per cent
                  of each other for most large caps and the alternative is a
                  hole). Which one a row came from is not recorded: the fallback
                  is only reached when the narrow concept is absent, so the
                  column is "the narrowest book equity this filing reported".

``sic`` is the filer's four-digit Standard Industrial Classification code from
the submissions endpoint -- one number per company, near-static, and the reason
this module is also the source of the point-in-time sector *fallback*
(``sic_to_sector``, ``SIC_SECTOR_RANGES``). See that table's docstring for how
rough it is.

**Downloads are hardened the way ``macro.py``'s are**: every request is
retried, HTTP status is checked, the raw JSON is cached gzipped under
``output/cache/edgar/`` so a rerun costs nothing, and a failed fetch falls back
to the cache rather than dropping the company. SEC's published limit is 10
requests per second; ``_throttle`` keeps a floor of ``MIN_INTERVAL`` seconds
between requests, which is the whole rate limiting this module needs because it
is single-threaded.
"""
from __future__ import annotations

import gzip
import json
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
TICKER_TXT_URL = "https://www.sec.gov/include/ticker.txt"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# The environment variable holding the ``User-Agent`` SEC requires. There is no
# API key and no sign-up; the contact string *is* the credential, and requests
# without a real one are throttled or blocked outright.
USER_AGENT_ENV = "SEC_USER_AGENT"

MAX_ATTEMPTS = 3
RETRY_BACKOFF = 0.5            # seconds, multiplied by attempt number
MIN_INTERVAL = 0.11            # seconds between requests; SEC's limit is 10/s

# How long a cached response stays good. Company facts move when a quarter is
# filed, so a week is the same gate the price data uses; the SIC code and the
# ticker -> CIK map move about once a company's lifetime, so they get a quarter.
FACTS_MAX_AGE_DAYS = 7
SUBMISSIONS_MAX_AGE_DAYS = 90

SHARES_CONCEPT = ("dei", "EntityCommonStockSharesOutstanding", "shares")

# Share counts below this are placeholders, not counts. EDGAR's cover-page
# fact is whatever the filer typed, and a measurable minority of filings carry
# a stand-in: 0, 1, 100, 1000, 12345. Fox Corporation's *only* fact is the
# number 1; Coca-Cola, Berkshire, Merck and fifty others each have one such
# row. Left in, they give a company a market capitalisation of about twenty
# dollars and a book-to-market of 5e8, which after standardization is a style
# column that is one name and nothing else (measured: 99.8% of the column's
# squared length in a single stock) — and a factor the covariance cannot
# estimate. 100,000 is two orders of magnitude below the smallest genuine S&P
# 500 share count (NVR, about 3 million, because its shares cost several
# thousand dollars each), so the threshold separates placeholders from counts
# without a judgement call about any real company.
MIN_PLAUSIBLE_SHARES = 100_000
EQUITY_CONCEPTS = (
    ("us-gaap", "StockholdersEquity", "USD"),
    ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
     "USD"),
)

# The columns of fundamentals.parquet, in order.
COLUMNS = ["ticker", "filed", "shares", "book_equity", "sic"]

_last_request = [0.0]


# ---------------------------------------------------------------------------
# HTTP: the User-Agent, the rate limit, the retry loop and the cache
# ---------------------------------------------------------------------------

def _headers() -> dict:
    """The request headers, or a ``RuntimeError`` naming the variable to set.

    SEC's access policy asks every automated client to identify itself with a
    project name and a contact address. There is no key to get wrong, so an
    unset variable would otherwise surface as a silent 403 several hundred
    requests in — hence the up-front failure with the exact line to run.
    """
    agent = os.environ.get(USER_AGENT_ENV, "").strip()
    if not agent:
        raise RuntimeError(
            f"SEC EDGAR requires a contact User-Agent and {USER_AGENT_ENV} is not set. "
            f"Export it with the project name and an address SEC can reach you at, e.g.\n"
            f"    export {USER_AGENT_ENV}='estimation_portfolio_pipeline you@example.com'\n"
            f"Requests without one are rate-limited or refused. "
            f"Set data.fundamentals: false to skip the EDGAR slice entirely."
        )
    return {"User-Agent": agent, "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json"}


def _throttle() -> None:
    """Keep at least ``MIN_INTERVAL`` seconds between requests (SEC allows 10/s)."""
    wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.monotonic()


def _read_cache(path: Path):
    """The cached JSON at ``path``, or None if absent or unreadable.

    A truncated or corrupt file reads as a miss rather than an exception: the
    worst case is one extra request.
    """
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_cache(path: Path, payload) -> None:
    """Write ``payload`` gzipped, via a temp file so a reader never sees a partial.

    Gzipped because the raw company-facts documents are several megabytes of
    highly repetitive JSON each and there are some seven hundred of them; the
    compression is about ten to one and the cost is nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def _cached_if_fresh(cache_path: Path, max_age_days: float):
    """The cached payload when it exists and is younger than ``max_age_days``."""
    cached = _read_cache(cache_path)
    if cached is None or max_age_days is None:
        return cached, None
    age_days = (time.time() - cache_path.stat().st_mtime) / 86400
    return cached, (cached if age_days <= max_age_days else None)


def fetch_json(url: str, cache_path: Path, max_age_days: float, timeout: float = 30,
               missing_ok: bool = False):
    """One EDGAR document: the cache if fresh, else the network, else the cache.

    Retries transient failures (connection errors, 5xx, malformed JSON) with a
    linear backoff. A 404 with ``missing_ok`` — a CIK EDGAR has no facts for —
    returns None without a warning, because that is a fact about the company
    rather than a failure. Anything else that survives every attempt falls back
    to a stale cache entry if there is one, and warns; only with no cache at all
    does it return None.
    """
    cached, fresh = _cached_if_fresh(cache_path, max_age_days)
    if fresh is not None:
        return fresh

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _throttle()
            resp = requests.get(url, headers=_headers(), timeout=timeout)
            if resp.status_code == 404:
                return None if missing_ok else _fallback(cached, url, "HTTP 404")
            resp.raise_for_status()
            payload = resp.json()
            _write_cache(cache_path, payload)
            return payload
        except (requests.RequestException, ValueError) as e:
            last_error = e
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)
    return _fallback(cached, url, last_error)


def fetch_text(url: str, cache_path: Path, max_age_days: float,
               timeout: float = 30) -> str:
    """``fetch_json`` for a plain-text document (SEC's ``ticker.txt``).

    Same cache, same retries, same fallback. The body is stored under a
    ``"text"`` key so that the cache file is valid JSON like every other entry
    and ``_read_cache`` needs no special case. Returns ``""`` when every
    attempt failed and nothing is cached.
    """
    cached, fresh = _cached_if_fresh(cache_path, max_age_days)
    if fresh is not None:
        return fresh.get("text", "")

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _throttle()
            resp = requests.get(url, headers=_headers(), timeout=timeout)
            resp.raise_for_status()
            if not resp.text.strip():
                raise ValueError("empty response")
            _write_cache(cache_path, {"text": resp.text})
            return resp.text
        except (requests.RequestException, ValueError) as e:
            last_error = e
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)
    return (_fallback(cached, url, last_error) or {}).get("text", "")


def _fallback(cached, url: str, error):
    """Use the stale cache entry after every attempt failed, and say so."""
    if cached is not None:
        warnings.warn(f"EDGAR request {url} failed ({error}); using the cached copy.")
        return cached
    warnings.warn(f"EDGAR request {url} failed ({error}) and nothing is cached.")
    return None


# ---------------------------------------------------------------------------
# ticker -> CIK
# ---------------------------------------------------------------------------

def ticker_to_cik(cache_dir: Path, timeout: float = 30) -> dict:
    """``{"AAPL": 320193, ...}`` from SEC's two ticker files, merged.

    **Why two.** Neither file is complete, and they are incomplete about
    different companies. Measured on 2026-09-20 against the S&P 500 superset
    (1005 tickers, current plus historical): ``files/company_tickers.json``
    (10,438 companies, the documented one) resolved 646 and was missing seven
    *current* index members outright — AvalonBay, BNY Mellon, Coterra,
    Electronic Arts, Equity Residential, Hologic, EchoStar;
    ``include/ticker.txt`` (12,084, the older tab-separated one) resolved 692
    and was missing eighteen different ones. The union resolves **721** and
    misses no current member. So both are read and merged, with the JSON
    winning where they disagree — it is the documented file and carries the
    company name. Reading one alone does not fail, it silently returns fewer
    companies, which looks like "EDGAR has nothing for these" rather than like
    a bug; hence the measurement in this docstring.

    Both files are *current* listings only, so a ticker that has been renamed or
    delisted is absent from both — that is the real reason a historical
    constituent ends up with no fundamentals, and it is not fixable from here.
    Ticker punctuation is normalised to the panel's convention (``BRK.B`` ->
    ``BRK-B``), the same substitution ``constituents._normalize_ticker`` makes;
    ``ticker.txt`` already uses it, and lower-cases everything.
    """
    out = {}

    text = fetch_text(TICKER_TXT_URL, Path(cache_dir) / "ticker.txt.gz",
                      SUBMISSIONS_MAX_AGE_DAYS, timeout=timeout)
    for line in (text or "").splitlines():
        ticker, _, cik = line.partition("\t")
        if ticker and cik.strip().isdigit():
            out[ticker.upper().replace(".", "-").strip()] = int(cik)

    payload = fetch_json(COMPANY_TICKERS_URL, Path(cache_dir) / "company_tickers.json.gz",
                         SUBMISSIONS_MAX_AGE_DAYS, timeout=timeout)
    rows = (payload.values() if isinstance(payload, dict) else payload) if payload else []
    for row in rows:
        if row.get("ticker") and row.get("cik_str") is not None:
            out[str(row["ticker"]).replace(".", "-").strip()] = int(row["cik_str"])

    if not out:
        warnings.warn("Both SEC ticker files are unavailable; no CIKs resolved.")
    return out


# ---------------------------------------------------------------------------
# Pulling the facts out of one company's JSON
# ---------------------------------------------------------------------------

def _concept_series(facts: dict, taxonomy: str, concept: str, unit: str) -> pd.Series:
    """One XBRL concept -> a Series of value by *filing* date.

    ``facts`` is a company-facts document. The unit is checked rather than
    assumed: ``dei:EntityCommonStockSharesOutstanding`` is filed in ``shares``
    and ``us-gaap:StockholdersEquity`` in ``USD``, and a document that reports
    the concept in some other unit (a foreign-currency filer's equity, say) is
    skipped rather than silently mixed into a dollar column.

    A filing restates earlier periods, so one ``filed`` date carries several
    facts with different ``end`` dates. The one kept is the latest ``end`` —
    the balance-sheet date this filing is *about* — and among ties the last
    entry, which is the order EDGAR reports them in.
    """
    entries = (facts.get("facts", {}).get(taxonomy, {})
                    .get(concept, {}).get("units", {}).get(unit, []))
    if not entries:
        return pd.Series(dtype=float)

    best = {}
    for entry in entries:
        filed, end, val = entry.get("filed"), entry.get("end"), entry.get("val")
        if not filed or not end or val is None:
            continue
        prior = best.get(filed)
        if prior is None or end >= prior[0]:
            best[filed] = (end, float(val))

    series = pd.Series({pd.Timestamp(k): v[1] for k, v in best.items()}, dtype=float)
    return series.sort_index()


def extract_shares(facts: dict) -> pd.Series:
    """Common shares outstanding by filing date, as filed (not split-adjusted).

    Placeholder counts are dropped (``MIN_PLAUSIBLE_SHARES``); the filing then
    simply has no share count, and the point-in-time join carries the previous
    filing's forward, which is the right answer for a cover page that never
    held one.
    """
    shares = _concept_series(facts, *SHARES_CONCEPT)
    return shares[shares >= MIN_PLAUSIBLE_SHARES]


def extract_book_equity(facts: dict) -> pd.Series:
    """Book equity by filing date, narrowest concept first.

    ``us-gaap:StockholdersEquity`` (parent only) wherever the filing reports it;
    filing dates it does not cover are filled from
    ``...IncludingPortionAttributableToNoncontrollingInterest``. Filers that use
    only the wider tag — and there are a few hundred of them — would otherwise
    have no book equity at all.
    """
    primary, wider = (_concept_series(facts, *concept) for concept in EQUITY_CONCEPTS)
    if primary.empty:
        return wider
    if wider.empty:
        return primary
    return primary.combine_first(wider).sort_index()


def extract_sic(submissions: dict):
    """The filer's four-digit SIC code as an int, or None when EDGAR has none."""
    sic = (submissions or {}).get("sic")
    try:
        return int(str(sic).strip())
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Splits: putting the share count on the price panel's basis
# ---------------------------------------------------------------------------

# Split ratios worth recognising, and how close a share-count jump has to be to
# one. Deliberately a short list of round numbers with a tight tolerance: the
# point is to catch splits without catching share issuance, and a company that
# happens to issue exactly 100.0% of its shares in one quarter is rarer than one
# that does a 2-for-1.
SPLIT_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0)
SPLIT_TOLERANCE = 0.03


def split_adjust_shares(shares: pd.Series) -> pd.Series:
    """Share counts restated onto the *latest* filing's split basis.

    **Why this is needed at all.** ``prices.parquet`` is split- and
    dividend-adjusted (``yfinance(auto_adjust=True)``), so a price before a
    4-for-1 split has already been divided by four. The share count EDGAR filed
    at that date has not: it is the raw cover-page number. Multiplying the two
    understates that company's market cap by a factor of four for every date
    before the split — a log-size error of 1.4 on exactly the largest names,
    which are the ones that split.

    **The fix.** Multiply each share count by the splits that happened *after*
    it, which puts it on the same basis the adjusted price is already on. The
    product ``adjusted_price(t) * adjusted_shares(t)`` is then the raw market
    cap of date ``t`` — the split factors cancel exactly, and nothing about the
    result depends on the future even though both halves do.

    **How splits are found.** From the share series itself: the ratio between
    consecutive filings' counts, flagged when it is within
    ``SPLIT_TOLERANCE`` of one of ``SPLIT_RATIOS`` or of its reciprocal (a
    reverse split). This re-derives the split history rather than looking it up,
    because the data layer holds no split table — see the module's caveats. What
    it can get wrong is a share count that moves by almost exactly a round ratio
    for some other reason (a merger paid in stock, a huge buyback); the
    tolerance is tight enough that this is rare and the failure is one company's
    size exposure, winsorized with the rest.

    **What it actually caught**, measured on the 2026-09-20 pull: 141 of 652
    companies. Two kinds, and it handles both. Real splits — NVIDIA 4-for-1 in
    2021 and 10-for-1 in 2024, Amazon 20-for-1 in 2022 — are restated as
    intended. And *single-filing cover-page errors*, which turn out to be
    common: HP reported 165,228,387 shares in one 10-Q between two filings
    reporting 1.67 billion, NetApp 20,637,666 between two reporting 206
    million, Zoetis 24,333,301 three days after reporting 478 million. Those
    appear as a 1/10 (or 1/20) step followed by its inverse, whose cumulative
    factors cancel for every date outside the bad filing and multiply the bad
    filing itself back onto the right scale — so the same mechanism repairs
    them, which is a happy accident rather than a design goal.

    The dividend half of the price adjustment is *not* corrected: the data layer
    keeps no dividend history, so historical market caps stay too small by each
    name's cumulative dividend factor. That is a smooth, slow error that decays
    to nothing at the end of the sample, and it leaves ``size`` with a mild
    dividend-yield tilt in the early years. Recorded in the README rather than
    repaired.
    """
    if len(shares) < 2:
        return shares.astype(float)

    values = shares.to_numpy(dtype=float)
    factor = [1.0] * len(values)
    for i in range(len(values) - 2, -1, -1):
        ratio = values[i + 1] / values[i] if values[i] > 0 else 1.0
        factor[i] = factor[i + 1] * _split_ratio(ratio)
    return pd.Series(values * factor, index=shares.index, name=shares.name)


def _split_ratio(ratio: float) -> float:
    """``ratio`` if it is a recognisable split, else 1.0 (no split here)."""
    for candidate in SPLIT_RATIOS:
        for value in (candidate, 1.0 / candidate):
            if abs(ratio / value - 1.0) <= SPLIT_TOLERANCE:
                return value
    return 1.0


# ---------------------------------------------------------------------------
# SIC -> a GICS-like sector
# ---------------------------------------------------------------------------

# SIC code ranges mapped to the eleven GICS sectors ``constituents`` uses.
# Checked **in order**, first match wins, so the narrow ranges come before the
# wide ones they sit inside (2833-2836 drugs before 2800-2899 chemicals).
#
# **How rough this is.** SIC is a 1987 taxonomy of what a company *makes*; GICS
# is a taxonomy of what its revenue *is*, revised continually. They disagree
# structurally, not just at the edges: SIC has no Communication Services and no
# Real Estate sector, it files conglomerates under whichever line was largest
# when they registered, and a filer's SIC code is chosen by the filer and then
# left alone for decades — Amazon is 5961 (catalog retail), which lands in
# Consumer Discretionary and is right for the wrong reason, while a
# software-first company that registered as a hardware maker stays a hardware
# maker forever. The mapping below is therefore a *fallback for names that have
# no classification at all* — the ones that have left the index and are in the
# ``Unknown`` sector bucket — and not a substitute for GICS. It is better than
# Unknown (which pools a hundred unrelated names into one dummy) and worse than
# a real point-in-time GICS table (which is a vendor product this project does
# not have).
SIC_SECTOR_RANGES = (
    # Agriculture, forestry, fishing
    (100, 999, "Consumer Staples"),
    # Mining and extraction
    (1000, 1099, "Materials"),
    (1200, 1299, "Energy"),
    (1300, 1399, "Energy"),
    (1400, 1499, "Materials"),
    # Construction
    (1500, 1799, "Industrials"),
    # Manufacturing
    (2000, 2199, "Consumer Staples"),          # food, beverages, tobacco
    (2200, 2399, "Consumer Discretionary"),    # textiles and apparel
    (2400, 2499, "Materials"),                 # lumber and wood
    (2500, 2599, "Consumer Discretionary"),    # furniture
    (2600, 2699, "Materials"),                 # paper
    (2700, 2799, "Communication Services"),    # printing and publishing
    (2833, 2836, "Health Care"),               # drugs and biologics
    (2840, 2844, "Consumer Staples"),          # soap, cosmetics, household
    (2800, 2899, "Materials"),                 # the rest of chemicals
    (2900, 2999, "Energy"),                    # petroleum refining
    (3000, 3199, "Consumer Discretionary"),    # rubber, plastics, leather
    (3200, 3399, "Materials"),                 # stone, clay, glass, metals
    (3400, 3499, "Industrials"),               # fabricated metal
    (3570, 3579, "Information Technology"),    # computer and office equipment
    (3500, 3569, "Industrials"),               # industrial machinery
    (3580, 3599, "Industrials"),
    (3630, 3639, "Consumer Discretionary"),    # household appliances
    (3661, 3699, "Information Technology"),    # communications and electronics
    (3600, 3629, "Industrials"),               # electrical equipment
    (3640, 3660, "Industrials"),               # lighting, wiring
    (3711, 3716, "Consumer Discretionary"),    # motor vehicles
    (3720, 3743, "Industrials"),               # aircraft, ships, rail
    (3700, 3710, "Consumer Discretionary"),
    (3750, 3799, "Consumer Discretionary"),
    (3826, 3826, "Health Care"),               # laboratory analytical instruments
    (3841, 3851, "Health Care"),               # medical and ophthalmic goods
    (3800, 3899, "Information Technology"),    # the rest of instruments
    (3900, 3999, "Consumer Discretionary"),    # miscellaneous manufacturing
    # Transportation, communications, utilities
    (4000, 4599, "Industrials"),               # rail, transit, trucking, air
    (4600, 4699, "Energy"),                    # pipelines
    (4700, 4799, "Industrials"),               # transportation services
    (4800, 4899, "Communication Services"),
    (4900, 4999, "Utilities"),
    # Wholesale and retail
    (5000, 5099, "Industrials"),               # durable-goods distributors
    (5100, 5199, "Consumer Staples"),          # non-durable distributors
    (5400, 5499, "Consumer Staples"),          # food stores
    (5912, 5912, "Consumer Staples"),          # drug stores
    (5200, 5999, "Consumer Discretionary"),    # the rest of retail
    # Finance, insurance, real estate
    (6000, 6499, "Financials"),                # banks, brokers, insurers
    (6500, 6599, "Real Estate"),
    (6798, 6798, "Real Estate"),               # REITs
    (6600, 6799, "Financials"),                # holding and investment offices
    # Services
    (7000, 7099, "Consumer Discretionary"),    # hotels
    (7200, 7299, "Consumer Discretionary"),    # personal services
    (7310, 7319, "Communication Services"),    # advertising
    (7370, 7379, "Information Technology"),    # computer services and software
    (7320, 7369, "Industrials"),               # credit reporting, staffing
    (7380, 7389, "Industrials"),
    (7500, 7699, "Consumer Discretionary"),    # auto and repair services
    (7800, 7999, "Communication Services"),    # film, broadcasting, recreation
    (8000, 8099, "Health Care"),
    (8200, 8399, "Consumer Discretionary"),    # education, social services
    (8600, 8699, "Consumer Discretionary"),    # membership organisations
    (8700, 8713, "Industrials"),               # engineering, accounting
    (8731, 8734, "Health Care"),               # commercial biological research
    (8740, 8799, "Industrials"),               # management services
    (8900, 8999, "Industrials"),
)


def sic_to_sector(sic):
    """A four-digit SIC code -> one of the eleven GICS sectors, or None.

    None for a code outside every range in ``SIC_SECTOR_RANGES`` — chiefly 9995
    and 6770, EDGAR's "non-classifiable" and "blank check" buckets, which say
    nothing about the business. A name that maps to None keeps the ``Unknown``
    sector dummy it already had.
    """
    if sic is None or (isinstance(sic, float) and pd.isna(sic)):
        return None
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return None
    for lo, hi, sector in SIC_SECTOR_RANGES:
        if lo <= code <= hi:
            return sector
    return None


# ---------------------------------------------------------------------------
# The download
# ---------------------------------------------------------------------------

def download_fundamentals(tickers, cache_dir, verbose: bool = True,
                          facts_max_age_days: float = FACTS_MAX_AGE_DAYS,
                          submissions_max_age_days: float = SUBMISSIONS_MAX_AGE_DAYS,
                          timeout: float = 30) -> pd.DataFrame:
    """Shares, book equity and SIC for ``tickers`` -> the long fundamentals frame.

    Columns ``[ticker, filed, shares, book_equity, sic]``, one row per company
    filing that reported either fact, sorted by ticker then filing date.
    ``shares`` is split-adjusted onto the latest filing's basis
    (``split_adjust_shares``) so that it multiplies the split-adjusted price
    panel correctly; ``sic`` is constant per ticker and repeated on every row,
    which costs a few hundred kilobytes and saves every reader a second join.

    A ticker neither SEC ticker file knows (renamed, delisted, or a share class
    SEC files under a different symbol) contributes no rows and is counted in
    the summary line. Never raises for one company: the whole point of the retry-and-cache
    layer above is that one bad response costs one name, not the download.
    """
    cache_dir = Path(cache_dir)
    tickers = sorted(set(tickers))
    cik_map = ticker_to_cik(cache_dir, timeout=timeout)

    rows, unresolved, no_facts = [], [], []
    iterator = tqdm(tickers, desc="Fetching EDGAR fundamentals", disable=not verbose)
    for ticker in iterator:
        cik = cik_map.get(ticker)
        if cik is None:
            unresolved.append(ticker)
            continue

        facts = fetch_json(
            COMPANY_FACTS_URL.format(cik=cik),
            cache_dir / "companyfacts" / f"CIK{cik:010d}.json.gz",
            facts_max_age_days, timeout=timeout, missing_ok=True)
        submissions = fetch_json(
            SUBMISSIONS_URL.format(cik=cik),
            cache_dir / "submissions" / f"CIK{cik:010d}.json.gz",
            submissions_max_age_days, timeout=timeout, missing_ok=True)
        sic = extract_sic(submissions)

        if not facts:
            no_facts.append(ticker)
            continue

        shares = split_adjust_shares(extract_shares(facts))
        equity = extract_book_equity(facts)
        frame = pd.DataFrame({"shares": shares, "book_equity": equity})
        if frame.empty:
            no_facts.append(ticker)
            continue
        frame = frame.dropna(how="all")
        if frame.empty:
            no_facts.append(ticker)
            continue

        frame = frame.sort_index()
        frame.insert(0, "ticker", ticker)
        frame.insert(1, "filed", frame.index)
        frame["sic"] = sic
        rows.append(frame.reset_index(drop=True))

    if not rows:
        warnings.warn("EDGAR returned no fundamentals for any requested ticker.")
        return pd.DataFrame(columns=COLUMNS)

    out = pd.concat(rows, ignore_index=True)
    out["filed"] = pd.to_datetime(out["filed"])
    out["sic"] = out["sic"].astype("Int64")
    out = out[COLUMNS].sort_values(["ticker", "filed"]).reset_index(drop=True)

    if verbose:
        print(f"  EDGAR: {out['ticker'].nunique()}/{len(tickers)} tickers, "
              f"{len(out)} filings, "
              f"{out['filed'].min().date()} -> {out['filed'].max().date()}")
        if unresolved:
            print(f"    {len(unresolved)} ticker(s) in neither SEC ticker file "
                  f"(renamed or delisted), e.g. {unresolved[:8]}")
        if no_facts:
            print(f"    {len(no_facts)} ticker(s) with a CIK but no usable facts, "
                  f"e.g. {no_facts[:8]}")
    return out


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def fundamentals_health(fundamentals: pd.DataFrame, tickers=None) -> pd.DataFrame:
    """Per-ticker health of a fundamentals frame, the twin of ``macro_health``.

    One row per ticker in ``tickers`` (default: the frame's own), with
    ``n_filings``, ``first_filed``, ``last_filed``, ``has_shares``,
    ``has_equity``, ``has_sic`` and ``missing`` — the last being True for a
    requested ticker with no rows at all, which is the number that matters when
    the universe is the historical superset and a third of it has been renamed
    out of EDGAR's current ticker file.
    """
    cols = ["n_filings", "first_filed", "last_filed",
            "has_shares", "has_equity", "has_sic", "missing"]
    index = sorted(set(tickers)) if tickers is not None else \
        (sorted(fundamentals["ticker"].unique()) if not fundamentals.empty else [])
    if not index:
        return pd.DataFrame(columns=cols)

    rows = {}
    groups = dict(tuple(fundamentals.groupby("ticker"))) if not fundamentals.empty else {}
    for ticker in index:
        frame = groups.get(ticker)
        if frame is None or frame.empty:
            rows[ticker] = {"n_filings": 0, "first_filed": pd.NaT, "last_filed": pd.NaT,
                            "has_shares": False, "has_equity": False,
                            "has_sic": False, "missing": True}
            continue
        rows[ticker] = {
            "n_filings": len(frame),
            "first_filed": frame["filed"].min(),
            "last_filed": frame["filed"].max(),
            "has_shares": bool(frame["shares"].notna().any()),
            "has_equity": bool(frame["book_equity"].notna().any()),
            "has_sic": bool(frame["sic"].notna().any()),
            "missing": False,
        }
    return pd.DataFrame.from_dict(rows, orient="index")[cols]


def fundamentals_coverage(fundamentals: pd.DataFrame, dates,
                          members=None) -> pd.DataFrame:
    """Share of each date's names with a filing on or before it.

    ``members`` is either a list of tickers (the same set at every date) or a
    mapping ``date -> tickers`` when membership is point-in-time; None uses the
    frame's own tickers, which makes the answer trivially 1 and is only useful
    in a test. Columns: ``n_names``, ``n_shares``, ``n_equity``,
    ``shares_coverage``, ``equity_coverage``.

    This is the number to read before turning ``size`` or ``value`` on: a style
    whose cross-section is half missing is half zeros, and a zero is the
    cross-sectional mean rather than a small exposure.
    """
    cols = ["n_names", "n_shares", "n_equity", "shares_coverage", "equity_coverage"]
    dates = pd.DatetimeIndex(dates)
    if fundamentals.empty:
        return pd.DataFrame(0.0, index=dates, columns=cols)

    first = fundamentals.dropna(subset=["shares"]).groupby("ticker")["filed"].min()
    first_eq = fundamentals.dropna(subset=["book_equity"]).groupby("ticker")["filed"].min()

    rows = {}
    for date in dates:
        if members is None:
            names = sorted(fundamentals["ticker"].unique())
        elif isinstance(members, dict):
            names = list(members.get(date, []))
        else:
            names = list(members)
        n = len(names)
        n_shares = int(sum(1 for t in names
                           if t in first.index and first[t] <= date))
        n_equity = int(sum(1 for t in names
                           if t in first_eq.index and first_eq[t] <= date))
        rows[date] = {"n_names": n, "n_shares": n_shares, "n_equity": n_equity,
                      "shares_coverage": n_shares / n if n else 0.0,
                      "equity_coverage": n_equity / n if n else 0.0}
    return pd.DataFrame.from_dict(rows, orient="index")[cols]
