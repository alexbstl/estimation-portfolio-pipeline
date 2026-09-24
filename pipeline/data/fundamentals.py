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

Six more come from the annual report alone (the 10-K, ``form == "10-K"`` and
``fp == "FY"``), added 2026-09-24 for the Stage C fundamental styles:
``profitability``, ``investment``, ``accruals``, ``leverage``, ``net_income``
and ``payout_amount``. They are keyed by the 10-K's filing date like
everything else; see "Annual fundamentals" for the formulas and the tags.

``sic`` is the filer's four-digit Standard Industrial Classification code from
the submissions endpoint -- one number per company, near-static, and the reason
this module is also the source of the point-in-time sector *fallback*
(``sic_to_sector``, ``SIC_SECTOR_RANGES``). See that table's docstring for how
rough it is.

**A ticker is not an identity.** SEC's ticker files say who holds a symbol
*today*; the index membership this pipeline joins against is historical, and
symbols get recycled. Every row therefore carries the ``cik`` it came from, the
filer's ``name_at_time`` on the filing date, and the window that identity owns
the ticker for -- see "Point-in-time identity" below, which is also where the
resolution rules and the recycled-symbol override table live.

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
import re
import time
import warnings
from pathlib import Path

import numpy as np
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

# The columns of fundamentals.parquet, in order. ``cik``, ``name_at_time``,
# ``valid_from`` and ``valid_to`` are the point-in-time identity of the row —
# see "Point-in-time identity" below for why a ticker alone is not one.
COLUMNS = ["ticker", "cik", "name_at_time", "filed", "shares", "book_equity",
           "profitability", "investment", "accruals", "leverage",
           "net_income", "payout_amount",
           "sic", "valid_from", "valid_to"]

# The six annual columns (2026-09-24), each one number per 10-K keyed by that
# 10-K's filing date — see "Annual fundamentals" below for the formulas. The
# first four are ratios and are finished here; the last two are dollar amounts
# that only become a style once a market capitalisation divides them, which
# needs the price at the weekly date and so happens in
# ``characteristics.weekly_fundamental_values``.
ANNUAL_COLUMNS = ["profitability", "investment", "accruals", "leverage",
                  "net_income", "payout_amount"]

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

    An unset ``SEC_USER_AGENT`` is one of those failures rather than a crash
    (``_headers`` raises ``RuntimeError``; it is caught here). The reason is
    that a populated cache is still a perfectly good answer: without a contact
    address this module cannot *fetch*, but it can still *read*, and a rerun
    that reads seven hundred cached documents is exactly what an offline
    analysis of the existing slice needs. With nothing cached the
    ``RuntimeError``'s message still reaches the caller, via the warning.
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
        except (requests.RequestException, ValueError, RuntimeError) as e:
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
        except (requests.RequestException, ValueError, RuntimeError) as e:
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
# Point-in-time identity: which company held this ticker *then*?
# ---------------------------------------------------------------------------

# **The bug this section exists to close.** ``ticker_to_cik`` reads SEC's two
# *current* registries, so it answers "who holds this symbol today". For a
# ticker that has only ever belonged to one company that is also the answer to
# "who held this symbol in 2011". For a recycled symbol it is not, and the
# pipeline had no way to tell the two apart: STI was SunTrust from 2006 to 2019
# and is Solidion Technology now, so the index member's shares, book equity,
# name and SIC all came back as a 2021 battery startup's. Measured on the
# 2026-09-20 cache: 41 of the 716 superset tickers with a cached filer, about
# 6%, and 16 of the 145 names the SIC sector fallback resolves.
#
# **The test.** A CIK's filing history is a hard date range: a company that
# first filed with EDGAR in 2021 cannot be the company that was in the S&P 500
# in 2011. So each ticker is resolved against its *membership window* (the
# first and last index snapshot it appears in), and the current holder is kept
# only when its EDGAR filing span overlaps that window. Where the two are
# disjoint the ticker is **unresolved** — it contributes no filings and no SIC
# code, so the name falls back to the mean exposure and the ``Unknown`` sector
# rather than to a different company's numbers. Guessing is the one option that
# is never taken: a wrong identity is worse than a missing one, because it is
# invisible.
#
# Where the old company's CIK is known it can be named in ``TICKER_CIK_OVERRIDES``
# and is then used *inside that window only*, which is what ``valid_from`` and
# ``valid_to`` on the output rows mean.

# Corporate suffixes stripped before two company names are compared. EDGAR,
# Wikipedia and the index vendors each punctuate and abbreviate differently
# ("PEPSICO INC", "PepsiCo, Inc.", "Pepsico Inc."), and none of that carries
# information about *which* company is meant.
NAME_SUFFIXES = frozenset({
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES",
    "LTD", "LIMITED", "PLC", "LP", "LLC", "NV", "SA", "AG", "AB", "HOLDING",
    "HOLDINGS", "GROUP", "THE", "CLASS", "NEW",
})

# EDGAR's state-of-incorporation tail: "SUNTRUST BANKS INC /GA/", "PVH CORP /DE/".
# Stripped whole, before punctuation goes, because after punctuation goes it is
# just a two-letter word and there is no telling it from a real one.
_STATE_TAIL = re.compile(r"/[A-Z]{2}/")


def normalize_company_name(name) -> str:
    """A company name reduced to the part that identifies the company.

    Upper-cased, punctuation dropped, and the corporate suffixes in
    ``NAME_SUFFIXES`` removed from anywhere in the string -- so "SunTrust Banks,
    Inc." and "SUNTRUST BANKS INC /GA/" both come out "SUNTRUST BANKS", and can
    be compared. EDGAR's state-of-incorporation tails (``/GA/``, ``/DE/``) fall
    out of the same pass because the slashes go with the punctuation and the
    two-letter remnant is in the suffix set.

    The comparison this feeds is deliberately exact-after-normalisation rather
    than fuzzy: a near-match between two real company names is far more often
    two different companies (Beam Inc and Beam Therapeutics) than one company
    spelled two ways, and this function's whole job is to keep those apart.
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    text = _STATE_TAIL.sub(" ", str(name).upper())
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    words = [w for w in text.split() if w and w not in NAME_SUFFIXES]
    return " ".join(words)


def name_history(submissions: dict):
    """A filer's names with the dates each was in force -> ``[(name, from, to)]``.

    The current ``name`` plus every entry of ``formerNames``, normalised. A
    former name carries EDGAR's own ``from``/``to`` stamps; the current one runs
    from the latest ``to`` (or the beginning of time) to the end of it. Dates
    that EDGAR leaves blank come back ``NaT``, which ``_overlaps`` reads as
    "open at that end" -- the right reading, since a missing ``from`` means
    EDGAR does not know when the name started, not that it started never.
    """
    if not submissions:
        return []
    former = []
    for entry in submissions.get("formerNames") or []:
        former.append((normalize_company_name(entry.get("name")),
                       pd.to_datetime(entry.get("from"), errors="coerce", utc=True),
                       pd.to_datetime(entry.get("to"), errors="coerce", utc=True)))
    former = [(n, _naive(a), _naive(b)) for n, a, b in former if n]

    # The current name runs from the last former name's end -- or, with no
    # former names at all, from the filer's first filing. Leaving that start
    # open would make every filer's present name match every window in history,
    # which is exactly the mistake this module exists to stop: Sea Ltd has
    # always been Sea Ltd, and was still not the company in the index in 2010.
    ends = [b for _, _, b in former if pd.notna(b)]
    current_from = max(ends) if ends else filing_span(submissions)[0]
    current = normalize_company_name(submissions.get("name"))
    out = list(former)
    if current:
        out.append((current, current_from, pd.NaT))
    return out


def _naive(ts):
    """Drop a timezone if there is one, so every date here compares with every other."""
    if ts is None or pd.isna(ts):
        return pd.NaT
    ts = pd.Timestamp(ts)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def filing_span(submissions: dict):
    """``(first, last)`` filing date a CIK has on EDGAR, as Timestamps.

    The submissions document holds the most recent thousand filings inline
    (``filings.recent``) and older ones in dated pages (``filings.files``, each
    with a ``filingFrom``/``filingTo``), so the span needs both: reading only
    the inline block would date Abbott's first filing to 2018 rather than 1994.

    ``(NaT, NaT)`` when the document carries no filing dates at all, which
    ``resolve_identity`` treats as "no evidence" rather than as "no overlap".
    """
    if not submissions:
        return pd.NaT, pd.NaT
    filings = submissions.get("filings") or {}
    dates = list((filings.get("recent") or {}).get("filingDate") or [])
    pages = filings.get("files") or []
    starts = dates + [p.get("filingFrom") for p in pages]
    ends = dates + [p.get("filingTo") for p in pages]
    starts = pd.to_datetime([d for d in starts if d], errors="coerce")
    ends = pd.to_datetime([d for d in ends if d], errors="coerce")
    first = starts.min() if len(starts) else pd.NaT
    last = ends.max() if len(ends) else pd.NaT
    return first, last


def name_at(submissions: dict, when) -> str:
    """The filer's EDGAR name in force on ``when`` -- the ``name_at_time`` column.

    Not used to decide anything; it is there so that a person reading
    ``fundamentals.parquet`` can see *whose* balance sheet a row is, which is
    the check that would have caught this bug years earlier. Falls back to the
    current name when no dated entry covers the date.
    """
    if not submissions:
        return ""
    when = pd.Timestamp(when)
    for name, start, end in name_history(submissions):
        if (pd.isna(start) or start <= when) and (pd.isna(end) or when <= end):
            return name
    return normalize_company_name(submissions.get("name"))


def _overlaps(a_start, a_end, b_start, b_end) -> bool:
    """Do two date ranges intersect? ``NaT`` at either end means unbounded there."""
    if pd.notna(a_end) and pd.notna(b_start) and a_end < b_start:
        return False
    if pd.notna(b_end) and pd.notna(a_start) and b_end < a_start:
        return False
    return True


# Tickers whose identity the filing-date test gets wrong, and the CIK that is
# right. Keyed by the ticker and the membership window the entry speaks for.
# Two kinds, because there are two ways the test goes wrong:
#
# ``"former"``     A recycled symbol: the company that held it during the window
#                  is gone from SEC's current ticker files (which is exactly why
#                  the symbol was free to be reused), so ``ticker_to_cik`` cannot
#                  reach it. The CIK is used **inside the window only** — outside
#                  it the symbol belongs to somebody else.
# ``"successor"``  A reincorporation, holding-company reorganisation or
#                  post-bankruptcy re-listing: same business, new CIK, and the
#                  new CIK's filings start years after the membership window the
#                  snapshot source recorded, so the filing-date test reads it as
#                  a recycle. Ashland Global Holdings really is Ashland. The CIK
#                  is used for the whole sample, like any ordinary ticker.
#
# ``verified`` is not decoration. An entry is applied only once its CIK has been
# confirmed against the submissions document — the filer's name history has to
# contain the company this table names (over a range overlapping the window, for
# a ``"former"`` entry; at any time for a ``"successor"``, since taking the name
# later is what makes it a successor). An unconfirmed entry is a *claim*, and
# applying an unchecked CIK would swap one wrong company for another, so
# ``resolve_identity`` skips it and leaves the ticker unresolved. Confirming the
# rest needs one submissions fetch per CIK, which needs ``SEC_USER_AGENT``; they
# are listed here so that it is a loop over a table rather than the same
# research problem done twice.
TICKER_CIK_OVERRIDES = {
    # (ticker, window start, window end): (cik, company, kind, verified)
    ("EQ",   "2006-10-31", "2009-06-30"): (33213,  "Equitable Resources", "former", True),
    ("IAC",  "2006-12-29", "2008-07-31"): (891103, "IAC/InterActiveCorp", "former", True),
    ("NCRA", "2006-10-31", "2013-06-28"): (70866,  "NCR Corp", "former", True),

    # Successors: the business the index held is continuous through these, and
    # each CIK's own name history is the confirmation.
    ("ASH",  "2006-10-31", "2008-10-31"): (1674862, "Ashland", "successor", True),
    ("ADT",  "2012-10-31", "2016-04-29"): (1703056, "ADT", "successor", True),
    ("NE",   "2006-10-31", "2015-06-30"): (1895262, "Noble", "successor", True),
    ("IGT",  "2006-10-31", "2014-05-30"): (1619762, "International Game Technology",
                                           "successor", True),
    ("DNB",  "2008-12-31", "2016-12-30"): (1799208, "Dun & Bradstreet", "successor", True),

    # Unconfirmed: no cached submissions document for the CIK, so the claim
    # cannot be checked offline. Each needs one fetch of
    # https://data.sec.gov/submissions/CIK##########.json before it is used.
    ("STI",  "2006-10-31", "2019-11-29"): (750556,  "SunTrust Banks", "former", False),
    ("PX",   "2006-10-31", "2018-09-28"): (884905,  "Praxair", "former", False),
    ("SE",   "2007-01-31", "2016-12-30"): (1373835, "Spectra Energy", "former", False),
    ("TE",   "2006-10-31", "2016-06-30"): (350563,  "TECO Energy", "former", False),
    ("LU",   "2006-10-31", "2006-11-30"): (1006240, "Lucent Technologies", "former", False),
    ("WB",   "2006-10-31", "2008-12-31"): (36995,   "Wachovia", "former", False),
    ("ACT",  "2013-01-31", "2015-05-29"): (1578845, "Actavis", "former", False),
    ("KG",   "2006-10-31", "2010-11-30"): (1047699, "King Pharmaceuticals", "former", False),
    ("ADCT", "2006-10-31", "2007-06-29"): (61478,   "ADC Telecommunications", "former", False),
    ("BEAM", "2011-10-31", "2014-04-30"): (1042565, "Beam Inc", "former", False),
    ("DV",   "2009-06-30", "2012-09-28"): (730464,  "DeVry Education Group", "former", False),
    ("SLE",  "2006-10-31", "2012-05-31"): (23666,   "Sara Lee", "former", False),
    ("MI",   "2006-10-31", "2011-06-30"): (62741,   "Marshall & Ilsley", "former", False),
}


def membership_windows(hist_constituents) -> pd.DataFrame:
    """``[ticker, first_in, last_in]`` -- when each ticker was in the index.

    The first and last snapshot date the ticker appears in, from
    ``sp500_historical_constituents.parquet``. Deliberately the *outer* bounds
    rather than a list of spells: a symbol that left and came back is still the
    same company across the gap far more often than not, and the resolver only
    ever asks whether a filer's life overlaps the window at all.

    Note what this table does **not** carry: the company's name. The membership
    source is ``(date, ticker)`` pairs and nothing else, which is why the
    resolver leans on filing dates rather than on matching names -- there is no
    historical name to match against for the names that matter (the ones that
    have left).
    """
    if hist_constituents is None or getattr(hist_constituents, "empty", True):
        return pd.DataFrame(columns=["ticker", "first_in", "last_in"])
    grouped = hist_constituents.groupby("ticker")["date"].agg(["min", "max"])
    grouped.columns = ["first_in", "last_in"]
    return grouped.reset_index()


def resolve_identity(ticker: str, window, cik_map: dict, load_submissions,
                     constituent_name=None):
    """Which CIK is ``ticker`` during ``window``? -> ``dict`` or None.

    ``window`` is ``(first_in, last_in)``, either end allowed to be ``NaT`` for
    a ticker with no membership history (a current constituent that predates the
    snapshot file, say). ``load_submissions`` is ``cik -> submissions document
    or None``; it is a callback so that the resolver can be tested against
    fixtures and run against the on-disk cache without knowing about either.

    Three ways to an answer, in order:

    1. **An override.** ``TICKER_CIK_OVERRIDES`` names the right CIK for this
       window — the former holder of a recycled symbol, or the successor entity
       of a reincorporated one. It is used only if ``verified`` and only if the
       CIK's own name history still backs the claim. A former holder's identity
       is stamped with the window, because outside it the symbol belongs to
       someone else; a successor's is not, because the business is continuous.
    2. **The current holder, corroborated.** The name EDGAR has for the current
       CIK -- now or formerly -- matches ``constituent_name`` over an overlapping
       range. This is the strong case and the common one.
    3. **The current holder, by filing dates.** No name to match against (the
       membership table carries none), so the weaker test: does the filer's
       EDGAR life overlap the membership window? A reincorporation or a holding
       company takes over the symbol mid-window and passes, which is right --
       DowDuPont's numbers are the right numbers for DD. A company that first
       filed after the ticker had already left the index fails, which is also
       right: it cannot be the index member.

    Returns None when none of the three holds. The caller drops the ticker
    entirely, which is the point: no filings, no SIC, mean exposure, ``Unknown``
    sector -- never a different company's balance sheet.
    """
    first_in, last_in = (window if window is not None else (pd.NaT, pd.NaT))
    first_in, last_in = _naive(first_in), _naive(last_in)

    override = _matching_override(ticker, first_in, last_in)
    if override is not None:
        cik, company, kind, verified = override
        subs = load_submissions(cik) if verified else None
        # A successor took the business's name later, so its name history is
        # checked without the window; a former holder must have carried the name
        # while the ticker was actually in the index.
        window = (pd.NaT, pd.NaT) if kind == "successor" else (first_in, last_in)
        if verified and _name_matches(subs, company, *window):
            return {"cik": int(cik), "submissions": subs,
                    "valid_from": pd.NaT if kind == "successor" else first_in,
                    "valid_to": pd.NaT if kind == "successor" else last_in,
                    "how": kind}
        warnings.warn(
            f"{ticker}: the TICKER_CIK_OVERRIDES entry for "
            f"{company} (CIK {cik}) is not confirmed against EDGAR, so it is "
            f"not applied and {ticker} stays unresolved for "
            f"{first_in.date() if pd.notna(first_in) else '?'}"
            f"..{last_in.date() if pd.notna(last_in) else '?'}.")
        return None

    cik = cik_map.get(ticker)
    if cik is None:
        return None
    subs = load_submissions(cik)

    if constituent_name and _name_matches(subs, constituent_name, first_in, last_in):
        return {"cik": int(cik), "submissions": subs,
                "valid_from": pd.NaT, "valid_to": pd.NaT, "how": "name"}

    first_filed, last_filed = filing_span(subs)
    if pd.isna(first_filed) or _overlaps(first_filed, last_filed, first_in, last_in):
        return {"cik": int(cik), "submissions": subs,
                "valid_from": pd.NaT, "valid_to": pd.NaT, "how": "current holder"}
    return None


def _matching_override(ticker, first_in, last_in):
    """The ``TICKER_CIK_OVERRIDES`` entry whose window overlaps this one, if any."""
    for (key, start, end), value in TICKER_CIK_OVERRIDES.items():
        if key != ticker:
            continue
        if _overlaps(pd.Timestamp(start), pd.Timestamp(end), first_in, last_in):
            return value
    return None


def _name_matches(submissions, name, first_in, last_in) -> bool:
    """Did this filer carry ``name`` at a time overlapping the membership window?"""
    target = normalize_company_name(name)
    if not target:
        return False
    for known, start, end in name_history(submissions):
        if known == target and _overlaps(start, end, first_in, last_in):
            return True
    return False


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
# Annual fundamentals: one number per 10-K, for the Stage C styles
# ---------------------------------------------------------------------------

# The annual report, and only the annual report. ``form == "10-K"`` and
# ``fp == "FY"`` together select the facts a company reported *in its 10-K about
# a fiscal year*. Amended 10-K/As are left out on purpose: an amendment is filed
# months later and restates a number the market already priced from the
# original, and the original is the point-in-time answer. Quarterly 10-Qs are
# left out because four noisy quarters summed are not the audited year, and a
# flow tagged ``fp == "Q3"`` is often year-to-date rather than a quarter.
ANNUAL_FORM = "10-K"
ANNUAL_PERIOD = "FY"

# A flow fact (income, cash flow) must span one fiscal year to count. A 10-K
# also carries three-month fourth-quarter facts for some filers, and those share
# the year's ``end`` date — so without this gate the "latest end" rule below
# would sometimes pick the quarter. 52/53-week fiscal years span 364 or 371
# days; 340..390 admits both and nothing a quarter or two years long.
ANNUAL_DAYS = (340, 390)

# Two facts belong to the same fiscal year when their ``end`` dates are within
# this many days. The numerator and denominator of every ratio below must pass
# this, so a filing that reports this year's net income but only *last* year's
# assets cannot produce a ratio of two different years.
SAME_PERIOD_DAYS = 7

# The prior-year balance sheet behind ``investment`` must end one fiscal year
# before the current one: 330..400 days admits a 52/53-week year shift and a
# changed fiscal year-end of a month either way, and rejects a two-year gap.
PRIOR_YEAR_DAYS = (330, 400)

# Total assets below this are a unit error, not a company. The same guard as
# ``MIN_PLAUSIBLE_SHARES``: EDGAR takes whatever the filer typed, and a handful
# of 10-Ks tag a thousands-denominated number as dollars. Every company that has
# been in the S&P 500 has had assets in the billions; $10m is two orders of
# magnitude below the smallest, so it separates errors from companies without a
# judgement about any of them. Assets is the denominator of three of the six
# columns, so a stray tiny value would otherwise be a thousand-sigma exposure.
MIN_PLAUSIBLE_ASSETS = 10_000_000

# Tags, primary first. A fallback is reached only when the primary is absent
# from that filing — never mixed across the numerator and denominator.
OPERATING_INCOME_CONCEPTS = ("OperatingIncomeLoss", "NetIncomeLoss")
NET_INCOME_CONCEPTS = ("NetIncomeLoss",)
OPERATING_CASH_FLOW_CONCEPTS = ("NetCashProvidedByUsedInOperatingActivities",)
ASSETS_CONCEPTS = ("Assets",)
DEBT_CONCEPTS = ("LongTermDebt", "LongTermDebtNoncurrent")
# ``PaymentsOfDividends`` is the wider tag (common plus preferred, and whatever
# the filer lumps in); about a quarter of the filers in this universe use only
# it and never the common-stock line, so without the fallback they had no
# dividend leg at all and a payout of buybacks alone. The fallback is per filing,
# like every other one here: a 10-K that reports the common-stock line keeps it.
DIVIDEND_CONCEPTS = ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends")
REPURCHASE_CONCEPTS = ("PaymentsForRepurchaseOfCommonStock",)


def _annual_entries(facts: dict, concept: str, flow: bool,
                    taxonomy: str = "us-gaap", unit: str = "USD") -> dict:
    """``{filed: [(end, value), ...]}`` for one concept's 10-K fiscal-year facts.

    Only ``USD`` (another unit is a foreign filer's currency and would be
    silently mixed into a dollar ratio), only ``form == "10-K"`` and
    ``fp == "FY"``, and for a flow only facts whose ``start``..``end`` spans a
    fiscal year (``ANNUAL_DAYS``). A 10-K carries the current year and one or two
    comparative years; all of them are returned, and the caller picks.
    """
    entries = (facts.get("facts", {}).get(taxonomy, {})
                    .get(concept, {}).get("units", {}).get(unit, []))
    out = {}
    for entry in entries:
        if entry.get("form") != ANNUAL_FORM or entry.get("fp") != ANNUAL_PERIOD:
            continue
        filed, end, val = entry.get("filed"), entry.get("end"), entry.get("val")
        if not filed or not end or val is None:
            continue
        end = pd.Timestamp(end)
        if flow:
            start = entry.get("start")
            if not start:
                continue
            days = (end - pd.Timestamp(start)).days
            if not ANNUAL_DAYS[0] <= days <= ANNUAL_DAYS[1]:
                continue
        out.setdefault(pd.Timestamp(filed), []).append((end, float(val)))
    return out


def _latest(pairs):
    """The ``(end, value)`` with the latest end — what the filing is *about*.

    Ties (the same period tagged twice in one filing) go to the last entry, the
    order EDGAR lists them in, exactly as in ``_concept_series``.
    """
    best = None
    for end, value in pairs:
        if best is None or end >= best[0]:
            best = (end, value)
    return best


def _annual_item(facts: dict, concepts, flow: bool) -> dict:
    """``{filed: (end, value)}``: one fiscal-year number per 10-K, with fallbacks.

    For each filing the first concept in ``concepts`` that the filing reports
    wins; later ones fill only filings the earlier ones do not cover. Within a
    concept the latest period end is the one the filing is about.
    """
    out = {}
    for concept in concepts:
        for filed, pairs in _annual_entries(facts, concept, flow).items():
            if filed not in out:
                out[filed] = _latest(pairs)
    return out


def _same_period(a, b) -> bool:
    """Do two ``(end, value)`` facts describe the same fiscal year?"""
    return a is not None and b is not None \
        and abs((a[0] - b[0]).days) <= SAME_PERIOD_DAYS


def _prior_year_assets(facts: dict, filed, current_end, by_filing: dict):
    """Total assets one fiscal year before ``current_end``, as known at ``filed``.

    First choice is the comparative balance sheet *in the same 10-K*: every
    10-K carries last year's balance sheet beside this year's, restated onto
    this year's basis, and it was public on exactly the same date — so the
    growth rate is point-in-time and like-for-like. Failing that, the previous
    10-K's own figure (``by_filing``), if it ends one fiscal year earlier. Either
    way the gap must be ``PRIOR_YEAR_DAYS``.
    """
    def one_year_before(end):
        days = (current_end - end).days
        return PRIOR_YEAR_DAYS[0] <= days <= PRIOR_YEAR_DAYS[1]

    same_filing = [(end, value)
                   for concept in ASSETS_CONCEPTS
                   for end, value in _annual_entries(facts, concept, flow=False)
                   .get(filed, [])
                   if one_year_before(end)]
    if same_filing:
        return _latest(same_filing)[1]
    earlier = [fact for when, fact in by_filing.items()
               if when < filed and fact is not None and one_year_before(fact[0])]
    return _latest(earlier)[1] if earlier else None


def extract_annual_fundamentals(facts: dict) -> pd.DataFrame:
    """The six annual columns by 10-K filing date -> ``(filed, ANNUAL_COLUMNS)``.

    One row per 10-K, indexed by its ``filed`` date, NaN where a column could not
    be formed. The fiscal year a row describes is the latest one in the filing;
    every ratio is formed from numbers of that same year (``SAME_PERIOD_DAYS``)
    and from the *same* filing, so nothing here can see a later restatement.

    ``profitability``  operating income / book equity, the Fama-French (2015)
                       and Novy-Marx (2013) profitability idea on the tags
                       EDGAR reliably has: ``OperatingIncomeLoss`` (falling back
                       to ``NetIncomeLoss`` when a filer does not report an
                       operating line, as banks and insurers often do) over the
                       same book equity ``book_equity`` uses
                       (``StockholdersEquity``, then the wider concept). NaN
                       when equity <= 0: a return on negative equity has the
                       wrong sign for a healthy buyback-heavy company and no
                       meaning for a distressed one.
    ``investment``     ``log(Assets_t / Assets_{t-1y})``, asset growth — the
                       Hou-Xue-Zhang (2015) and Fama-French (2015) investment
                       factor, whose premium is on *low* growth, so the
                       expected premium on this column is negative. Both years
                       above ``MIN_PLAUSIBLE_ASSETS``; see
                       ``_prior_year_assets`` for where last year comes from.
    ``accruals``       ``(NetIncomeLoss - NetCashProvidedByUsedInOperating
                       Activities) / Assets`` — Sloan (1996): the part of
                       earnings not backed by cash. Expected premium negative.
    ``leverage``       ``LongTermDebt`` (falling back to ``LongTermDebtNoncurrent``)
                       over ``Assets``. No sign prior: it is there as a risk
                       exposure, not as a claimed anomaly.
    ``net_income``     ``NetIncomeLoss`` in dollars; ``earnings_yield`` is this
                       over the market cap at the weekly date.
    ``payout_amount``  ``PaymentsOfDividendsCommonStock`` (falling back to
                       ``PaymentsOfDividends`` when a filing does not report the
                       common-stock line) ``+ PaymentsForRepurchaseOfCommonStock``
                       in dollars — the
                       Boudoukh et al. (2007) total payout; ``payout`` is this
                       over the market cap. One missing and the other present
                       counts the missing one as 0 (a company that does not buy
                       back stock files no buyback line); both missing is NaN,
                       because then nothing about the company's payout is known.

    A company with no 10-K facts at all (a foreign private issuer filing 20-F,
    say) returns an empty frame, and its rows in the long frame keep these
    columns NaN.
    """
    operating = _annual_item(facts, OPERATING_INCOME_CONCEPTS, flow=True)
    net_income = _annual_item(facts, NET_INCOME_CONCEPTS, flow=True)
    cash_flow = _annual_item(facts, OPERATING_CASH_FLOW_CONCEPTS, flow=True)
    assets = _annual_item(facts, ASSETS_CONCEPTS, flow=False)
    debt = _annual_item(facts, DEBT_CONCEPTS, flow=False)
    dividends = _annual_item(facts, DIVIDEND_CONCEPTS, flow=True)
    buybacks = _annual_item(facts, REPURCHASE_CONCEPTS, flow=True)
    equity = {}
    for taxonomy, concept, unit in EQUITY_CONCEPTS:
        for filed, pairs in _annual_entries(facts, concept, flow=False,
                                            taxonomy=taxonomy, unit=unit).items():
            if filed not in equity:
                equity[filed] = _latest(pairs)

    filings = sorted(set(operating) | set(net_income) | set(cash_flow) | set(assets)
                     | set(debt) | set(dividends) | set(buybacks))
    rows = {}
    for filed in filings:
        row = dict.fromkeys(ANNUAL_COLUMNS, float("nan"))
        a = assets.get(filed)
        a_ok = a is not None and a[1] >= MIN_PLAUSIBLE_ASSETS

        op, eq = operating.get(filed), equity.get(filed)
        if _same_period(op, eq) and eq[1] > 0:
            row["profitability"] = op[1] / eq[1]

        if a_ok:
            prior = _prior_year_assets(facts, filed, a[0], assets)
            if prior is not None and prior >= MIN_PLAUSIBLE_ASSETS:
                row["investment"] = float(np.log(a[1] / prior))

        ni, cfo = net_income.get(filed), cash_flow.get(filed)
        if a_ok and _same_period(ni, cfo) and _same_period(ni, a):
            row["accruals"] = (ni[1] - cfo[1]) / a[1]

        d = debt.get(filed)
        if a_ok and _same_period(d, a):
            row["leverage"] = d[1] / a[1]

        if ni is not None:
            row["net_income"] = ni[1]

        row["payout_amount"] = _payout(dividends.get(filed), buybacks.get(filed))
        rows[filed] = row

    # A 10-K that yielded nothing (only a balance sheet with no prior year to
    # grow from, say) is dropped rather than kept as a row of NaN.
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=ANNUAL_COLUMNS)
    return frame.astype(float).dropna(how="all").sort_index()


def _payout(dividends, buybacks) -> float:
    """Dividends plus buybacks for one fiscal year; see ``payout_amount``.

    With both present they must describe the same year; if they do not, only
    the later one is the year this filing is about and the other is treated as
    missing (and so as 0).
    """
    if dividends is None and buybacks is None:
        return float("nan")
    if dividends is not None and buybacks is not None \
            and not _same_period(dividends, buybacks):
        later = max(dividends, buybacks, key=lambda fact: fact[0])
        return later[1]
    return sum(fact[1] for fact in (dividends, buybacks) if fact is not None)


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
    # Communications *equipment* (3663 broadcast and communications equipment,
    # 3661 telephone apparatus, 3674 semiconductors) is Information Technology
    # in GICS, not Communication Services: GICS splits on what the revenue is,
    # and a company that sells microwave backhaul radios (Aviat, AVNW) sells
    # hardware. Communication Services is the *carriers and the media* --
    # telecom operators, broadcasters, publishers -- which is 4800-4899 and
    # 7800-7999 below. Left as it is, deliberately.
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
    # 5160 is wholesale *chemicals*, which is where Ashland files. The 5100s are
    # otherwise groceries, drugs, apparel and paper -- Consumer Staples is right
    # for those and wrong for a specialty chemicals maker, which GICS puts in
    # Materials. Narrow range first, as everywhere in this table.
    (5160, 5169, "Materials"),                 # wholesale chemicals
    (5100, 5199, "Consumer Staples"),          # non-durable distributors
    (5400, 5499, "Consumer Staples"),          # food stores
    (5912, 5912, "Consumer Staples"),          # drug stores
    (5200, 5999, "Consumer Discretionary"),    # the rest of retail
    # Finance, insurance, real estate
    # 6324 is "hospital and medical service plans" -- the managed-care insurers
    # (Molina, Centene, Elevance). SIC files them with the insurers because they
    # underwrite; GICS files them in Health Care because their revenue and their
    # risk are medical, and the Health Care sector is where their co-movement is.
    (6324, 6324, "Health Care"),               # managed care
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
                          timeout: float = 30,
                          windows=None, names=None) -> pd.DataFrame:
    """Shares, book equity, the annual columns and SIC for ``tickers`` -> the long frame.

    Columns ``COLUMNS``, one row per company filing that reported either fact,
    sorted by ticker then filing date. ``shares`` is split-adjusted onto the
    latest filing's basis (``split_adjust_shares``) so that it multiplies the
    split-adjusted price panel correctly; ``sic`` is constant per identity and
    repeated on every row, which costs a few hundred kilobytes and saves every
    reader a second join.

    **Every row carries the identity it came from**, not just the ticker:

    ``cik``          the filer the numbers are the filer's own.
    ``name_at_time`` that filer's EDGAR name on the *filing* date, so the frame
                     can be read and checked by eye.
    ``valid_from`` / ``valid_to``
                     the dates between which this identity owns the ticker,
                     ``NaT`` for "always" -- set only where an override resolved
                     a recycled symbol, because outside its window the symbol
                     belongs to a different company and the row must not be
                     carried forward onto it. ``_asof_panel`` enforces it.

    ``windows`` is ``{ticker: (first_in, last_in)}`` -- the index membership
    window each ticker is being asked about, from ``membership_windows``. It is
    what makes the identity point-in-time; without it every ticker resolves to
    whoever holds the symbol today and a recycled symbol silently returns the
    wrong company (see "Point-in-time identity"). ``names`` is
    ``{ticker: company name}`` where one is known (today's constituent table),
    which lets the resolver corroborate rather than infer.

    A ticker neither SEC ticker file knows (renamed, delisted, or a share class
    SEC files under a different symbol), and a ticker whose only candidate filer
    cannot have been the index member, both contribute no rows and are counted
    in the summary line. Never raises for one company: the whole point of the
    retry-and-cache layer above is that one bad response costs one name, not the
    download.
    """
    cache_dir = Path(cache_dir)
    tickers = sorted(set(tickers))
    cik_map = ticker_to_cik(cache_dir, timeout=timeout)
    windows = dict(windows or {})
    names = dict(names or {})

    def load_submissions(cik):
        return fetch_json(
            SUBMISSIONS_URL.format(cik=int(cik)),
            cache_dir / "submissions" / f"CIK{int(cik):010d}.json.gz",
            submissions_max_age_days, timeout=timeout, missing_ok=True)

    rows, unknown, recycled, no_facts = [], [], [], []
    iterator = tqdm(tickers, desc="Fetching EDGAR fundamentals", disable=not verbose)
    for ticker in iterator:
        identity = resolve_identity(ticker, windows.get(ticker), cik_map,
                                    load_submissions, names.get(ticker))
        if identity is None:
            (unknown if ticker not in cik_map else recycled).append(ticker)
            continue

        cik = identity["cik"]
        submissions = identity["submissions"]
        facts = fetch_json(
            COMPANY_FACTS_URL.format(cik=cik),
            cache_dir / "companyfacts" / f"CIK{cik:010d}.json.gz",
            facts_max_age_days, timeout=timeout, missing_ok=True)
        sic = extract_sic(submissions)

        if not facts:
            no_facts.append(ticker)
            continue

        shares = split_adjust_shares(extract_shares(facts))
        equity = extract_book_equity(facts)
        frame = pd.DataFrame({"shares": shares, "book_equity": equity})
        # The annual columns join on the same filing date: a 10-K's cover
        # page, balance sheet and income statement are one filing, so its row
        # carries all of them; a 10-Q's row has the annual columns NaN, and the
        # point-in-time join carries the last 10-K's numbers across it.
        frame = frame.join(extract_annual_fundamentals(facts), how="outer")
        if frame.empty:
            no_facts.append(ticker)
            continue
        frame = frame.dropna(how="all")
        if frame.empty:
            no_facts.append(ticker)
            continue

        frame = frame.sort_index()
        frame.insert(0, "ticker", ticker)
        frame.insert(1, "cik", cik)
        frame.insert(2, "name_at_time",
                     [name_at(submissions, d) for d in frame.index])
        frame.insert(3, "filed", frame.index)
        frame["sic"] = sic
        frame["valid_from"] = identity["valid_from"]
        frame["valid_to"] = identity["valid_to"]
        rows.append(frame.reset_index(drop=True))

    if not rows:
        warnings.warn("EDGAR returned no fundamentals for any requested ticker.")
        return pd.DataFrame(columns=COLUMNS)

    out = pd.concat(rows, ignore_index=True)
    out["filed"] = pd.to_datetime(out["filed"])
    out["valid_from"] = pd.to_datetime(out["valid_from"])
    out["valid_to"] = pd.to_datetime(out["valid_to"])
    out["sic"] = out["sic"].astype("Int64")
    out["cik"] = out["cik"].astype("Int64")
    out = out[COLUMNS].sort_values(["ticker", "filed"]).reset_index(drop=True)

    if verbose:
        print(f"  EDGAR: {out['ticker'].nunique()}/{len(tickers)} tickers, "
              f"{len(out)} filings, "
              f"{out['filed'].min().date()} -> {out['filed'].max().date()}")
        if unknown:
            print(f"    {len(unknown)} ticker(s) in neither SEC ticker file "
                  f"(renamed or delisted), e.g. {unknown[:8]}")
        if recycled:
            print(f"    {len(recycled)} recycled ticker(s): today's holder of the "
                  f"symbol cannot be the index member, and the former holder's "
                  f"CIK is unknown, e.g. {recycled[:8]}")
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
