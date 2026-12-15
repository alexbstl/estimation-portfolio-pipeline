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
the submissions endpoint -- one number per company, near-static. It is kept in
the slice as data; the SIC-to-sector fallback that used it was scored and
removed (``docs/decisions.md``).

**A ticker is not an identity.** SEC's ticker files say who holds a symbol
*today*; the index membership this pipeline joins against is historical, and
symbols get recycled. Every row therefore carries the ``cik`` it came from, the
filer's ``name_at_time`` on the filing date, and the window that identity owns
the ticker for -- see "Point-in-time identity" below, which is also where the
resolution rules and the recycled-symbol override table live. **Nor is one
filer.** A holding-company reorganisation moves a ticker to a new CIK while the
business carries on (XOM, 2026), so a ticker can be a *chain* of filers, each
for its own dates -- see "Identity chains", ``TICKER_CIK_CHAINS`` and the
detector ``find_reorganisations`` that proposes new ones at refresh time.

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
import io
import json
import os
import re
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple, Optional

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
# ``shares_source`` says where the share count came from — see "Share classes"
# below: ``dei_total`` (the cover page's undimensioned total), ``dei_class_sum``
# (the per-class counts summed) or ``weighted_basic`` (the period's weighted
# average), empty where there is no count.
COLUMNS = ["ticker", "cik", "name_at_time", "filed", "shares", "shares_source",
           "book_equity",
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


def _get(url: str, timeout: float = 30) -> requests.Response:
    """One GET under the rate limit and the retry loop; raises the last error.

    For the EDGAR archive documents that are not cached as fetched (a filing's
    index and XBRL instance: only what is parsed out of them is kept).
    """
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _throttle()
            resp = requests.get(url, headers={**_headers(), "Accept": "*/*"},
                                timeout=timeout)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, RuntimeError) as e:
            last_error = e
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)
    raise last_error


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
# 6%, and 16 of the 145 names the (since removed) SIC sector fallback resolved.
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
# ``resolve_identity`` skips it and leaves the ticker unresolved. Every entry
# below is confirmed; a new one goes in with ``False`` until one submissions
# fetch (https://data.sec.gov/submissions/CIK##########.json) has checked it.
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

    # Former holders confirmed 2026-09-26, one submissions fetch each: the
    # filer carried the named company's name while the ticker was in the index,
    # and its filing life overlaps the window.
    ("STI",  "2006-10-31", "2019-11-29"): (750556,  "SunTrust Banks", "former", True),
    ("PX",   "2006-10-31", "2018-09-28"): (884905,  "Praxair", "former", True),
    ("SE",   "2007-01-31", "2016-12-30"): (1373835, "Spectra Energy", "former", True),
    ("TE",   "2006-10-31", "2016-06-30"): (350563,  "TECO Energy", "former", True),
    ("LU",   "2006-10-31", "2006-11-30"): (1006240, "Lucent Technologies", "former", True),
    ("WB",   "2006-10-31", "2008-12-31"): (36995,   "Wachovia", "former", True),
    ("ACT",  "2013-01-31", "2015-05-29"): (1578845, "Actavis", "former", True),
    ("KG",   "2006-10-31", "2010-11-30"): (1047699, "King Pharmaceuticals", "former", True),
    ("ADCT", "2006-10-31", "2007-06-29"): (61478,   "ADC Telecommunications", "former", True),
    ("SLE",  "2006-10-31", "2012-05-31"): (23666,   "Sara Lee", "former", True),
    ("MI",   "2006-10-31", "2011-06-30"): (62741,   "Marshall & Ilsley", "former", True),
    # Beam: the CIK first listed here (1042565) is a 1997 oil-and-gas
    # partnership. Beam Inc filed under Fortune Brands' CIK, which carries
    # "BEAM INC" from 2011-10-06 to 2014-04-30 and is now Beam Suntory.
    ("BEAM", "2011-10-31", "2014-04-30"): (789073,  "Beam Inc", "former", True),
    # DeVry: the CIK was right but the name was not the one in force during the
    # window. It was "DEVRY INC" until 2013-11-05 and "DeVry Education Group"
    # only after the ticker had left the index (the filer is Covista now).
    ("DV",   "2009-06-30", "2012-09-28"): (730464,  "DeVry Inc", "former", True),

    # The recycled symbols with no former holder in SEC's ticker files,
    # confirmed 2026-09-26: the CIK found by name in cik-lookup-data.txt, then
    # one submissions fetch showed the filer carrying the name inside the
    # window and a filing life overlapping it. The comment is what happened to
    # the company and when. An acquisition *ends* a window: the acquirer is
    # never used. A spin-off or split keeps the filer that held the ticker (the
    # continuing parent); a symbol whose window straddled a merger creating a
    # new registrant would get the old filer up to the event only (none of
    # these windows does: S, DYN and STR all close before theirs). CBH, DYN and
    # PD filed no XBRL, so they are identified but contribute no rows.
    ("ALTR", "2006-10-31", "2015-11-30"): (768251,  "Altera", "former", True),
    #   acquired by Intel 2015-12-28
    ("APC",  "2014-03-31", "2019-07-31"): (773910,  "Anadarko Petroleum", "former", True),
    #   acquired by Occidental 2019-08-08
    ("CBH",  "2006-10-31", "2008-02-29"): (715096,  "Commerce Bancorp", "former", True),
    #   acquired by TD Bank 2008-03-31; no XBRL facts
    ("DYN",  "2006-10-31", "2007-03-30"): (879215,  "Dynegy", "former", True),
    #   merged with LS Power 2007-04-02 into a new registrant (CIK 1379895),
    #   after the window; this CIK is now Dynegy Illinois. No XBRL facts
    ("HMA",  "2006-10-31", "2007-02-28"): (792985,  "Health Management Associates",
                                           "former", True),
    #   continuous filer; left the index 2007, acquired by CHS 2014-01-27
    ("LB",   "2013-03-28", "2021-07-30"): (701985,  "L Brands", "former", True),
    #   renamed Bath & Body Works (BBWI) 2021-08-02, same CIK
    ("LIFE", "2008-11-28", "2014-01-31"): (1073431, "Life Technologies", "former", True),
    #   acquired by Thermo Fisher 2014-02-03
    ("MMI",  "2011-01-31", "2012-04-30"): (1495569, "Motorola Mobility", "former", True),
    #   spun off from Motorola 2011-01-04 (its own filer); acquired by Google 2012-05-22
    ("MON",  "2006-10-31", "2018-05-31"): (1110783, "Monsanto", "former", True),
    #   acquired by Bayer 2018-06-07
    ("MOT",  "2006-10-31", "2010-12-31"): (68505,   "Motorola", "former", True),
    #   split 2011-01-04: kept its CIK and became Motorola Solutions (MSI)
    ("NU",   "2014-11-28", "2015-01-30"): (72741,   "Northeast Utilities", "former", True),
    #   renamed Eversource Energy (ES) 2015, same CIK
    ("NYX",  "2007-10-31", "2013-10-31"): (1368007, "NYSE Euronext", "former", True),
    #   acquired by IntercontinentalExchange 2013-11-13
    ("PD",   "2006-10-31", "2007-02-28"): (78066,   "Phelps Dodge", "former", True),
    #   acquired by Freeport-McMoRan 2007-03-19; no XBRL facts
    ("PLL",  "2006-10-31", "2015-07-31"): (75829,   "Pall", "former", True),
    #   acquired by Danaher 2015-08-31
    ("POM",  "2007-11-30", "2016-02-29"): (1135971, "Pepco Holdings", "former", True),
    #   acquired by Exelon 2016-03-23
    ("S",    "2006-10-31", "2013-06-28"): (101830,  "Sprint Nextel", "former", True),
    #   acquired by SoftBank 2013-07-10 (new registrant Sprint Corp), after the window
    ("SII",  "2006-10-31", "2010-07-30"): (721083,  "Smith International", "former", True),
    #   acquired by Schlumberger 2010-08-27
    ("STR",  "2006-12-29", "2010-06-30"): (751652,  "Questar", "former", True),
    #   spun off QEP Resources 2010-06-30, kept its CIK, and left the index
    ("XL",   "2006-10-31", "2018-08-31"): (875159,  "XL Capital", "former", True),
    #   redomiciled 2010 and 2016 under the same CIK (XL Group); acquired by AXA 2018-09-12
    ("PARA", "2022-02-28", "2025-07-31"): (813828,  "Paramount Global", "former", True),
    #   merged with Skydance 2025-08-07 (PSKY, whose chain starts with this CIK)

    # Recycled symbols found on the price side (2026-12-14): the member's own
    # price in the iShares holdings files does not move with the column
    # (monthly returns, correlation -0.23..0.38 over the member's rows from
    # 2010), and the column trades on years after the holder's last 10-K/10-Q.
    # Confirmed with one submissions fetch each, as above; the comment gives
    # the end and the column's span. BBBY already resolved to its own filer;
    # EP had Empire Petroleum's filings before this entry, the others none.
    ("BBBY", "2006-10-31", "2016-12-30"): (886158,  "Bed Bath & Beyond", "former", True),
    #   bankrupt 2023 (25-NSE 2023-07-10); the BBBY column is Beyond Inc (Overstock)
    ("COL",  "2006-10-31", "2018-10-31"): (1137411, "Rockwell Collins", "former", True),
    #   acquired by United Technologies 2018-11-26; the column runs 2012-08..2020-11
    ("HAR",  "2006-10-31", "2016-12-30"): (800459,  "Harman International Industries",
                                           "former", True),
    #   acquired by Samsung 2017-03 (last 10-Q 2017-01-26); the column runs 2013-01..2022-03
    ("WPI",  "2006-10-31", "2012-12-31"): (884629,  "Watson Pharmaceuticals", "former", True),
    #   renamed Actavis 2013-01 (the ACT entry above), into Actavis plc 2013-10;
    #   the CIK files debt reports to 2020, its last 10-Q is 2013-10-31
    ("GR",   "2006-10-31", "2012-06-29"): (42542,   "Goodrich", "former", True),
    #   acquired by United Technologies 2012-07-26 (25-NSE 2012-07-27)
    ("EP",   "2006-10-31", "2012-04-30"): (1066107, "El Paso Corp/DE", "former", True),
    #   acquired by Kinder Morgan 2012-05-25 (25-NSE); the CIK (El Paso LLC)
    #   files debt reports to 2026, its last 10-Q is 2012-05-04
    ("FO",   "2006-10-31", "2011-09-30"): (789073,  "Fortune Brands", "former", True),
    #   spun off FBHS and renamed Beam 2011-10 (the BEAM entry above)
    ("GENZ", "2006-10-31", "2011-03-31"): (732485,  "Genzyme", "former", True),
    #   acquired by Sanofi 2011-04 (25-NSE 2011-04-08)
}


def former_holders(cache_dir) -> pd.DataFrame:
    """The recycled symbols, one row per ``"former"`` entry of ``TICKER_CIK_OVERRIDES``.

    Columns ``ticker``, ``holder``, ``window_start``, ``window_end`` (the
    membership window the former holder held the symbol in) and
    ``last_report``, that holder's last 10-K or 10-Q read from the cached
    submissions document (its last filing of any kind when the recent block
    holds no periodic report; NaT when it is not cached). A periodic report,
    not any filing: a company acquired into another can file debt notices for
    years as a subsidiary (El Paso to 2026, Watson's CIK to 2020), long after
    its shares stopped trading. No request is made: the price side
    (``universe.recycled_price_columns``) uses this on every load.
    """
    rows = []
    for (ticker, start, end), (cik, company, kind, verified) in TICKER_CIK_OVERRIDES.items():
        if kind != "former" or not verified:
            continue
        submissions = _read_cache(Path(cache_dir) / "submissions" / f"CIK{int(cik):010d}.json.gz")
        last_report = last_periodic_report(submissions)
        if pd.isna(last_report):
            last_report = filing_span(submissions)[1]
        rows.append({"ticker": ticker, "holder": company,
                     "window_start": pd.Timestamp(start), "window_end": pd.Timestamp(end),
                     "last_report": last_report})
    return pd.DataFrame(rows, columns=["ticker", "holder", "window_start", "window_end",
                                       "last_report"])


def membership_windows(hist_constituents) -> pd.DataFrame:
    """``[ticker, first_in, last_in]`` -- when each ticker was in the index.

    The first and last snapshot date the ticker appears in, from
    ``sp500_historical_constituents.parquet``. Deliberately the *outer* bounds
    rather than a list of spells: a symbol that left and came back is still the
    same company across the gap far more often than not, and the resolver only
    ever asks whether a filer's life overlaps the window at all.

    A ticker in the latest snapshot is still in the index, so its window has
    not closed: ``last_in`` is ``NaT`` (open) for it. Closing it at that
    snapshot would ask a company added today to have filed today. Casey's,
    added in the 2026-09-24 snapshot with its last filing on 2026-09-08 and a
    Wikipedia name ("Casey's") that does not match EDGAR's, failed the
    filing-date test that way and was left unresolved.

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
    still_in = grouped["last_in"] == hist_constituents["date"].max()
    grouped["last_in"] = grouped["last_in"].mask(still_in)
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
       right: it cannot be the index member. A ticker still in the index
       (``last_in`` open, see ``membership_windows``) passes whatever the
       dates say: today's holder of the symbol is today's member, and a
       company added this month need not have filed since.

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
    still_in_index = pd.isna(last_in)
    if still_in_index or pd.isna(first_filed) \
            or _overlaps(first_filed, last_filed, first_in, last_in):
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
# Identity chains: one ticker, several filers over time
# ---------------------------------------------------------------------------

# ``resolve_identity`` answers with *one* filer per ticker. That is wrong in a
# specific, common way: a holding-company reorganisation. On 2026-07-01 Exxon
# Mobil Corp (CIK 34088) became a subsidiary of a new registrant, ExxonMobil
# Holdings Corp (CIK 2115436); every XOM share was exchanged one-for-one, the
# symbol moved to the new parent, and SEC's ticker file now points at a CIK with
# one filing. The index member is the same business throughout, so the right
# answer is both filers, each for its own dates:
#
#     XOM   34088    Exxon Mobil Corp           ..          -> 2026-06-30
#           2115436  ExxonMobil Holdings Corp   2026-07-01  -> ..
#
# That is a **chain**. Each link's facts are kept only inside the link's dates,
# the links are concatenated in filing-date order, and every row keeps its own
# ``cik``, ``name_at_time``, ``valid_from`` and ``valid_to`` — so the frame still
# says which filer each number came from.
#
# A link records *how* the ticker reached its filer (``via``):
#
# ``"first"``     the first link of the chain.
# ``"exchange"``  a holding-company reorganisation or redomicile: each share of
#                 the previous filer was exchanged for one share of this one.
#                 Same business, one share history, so the chain is put on one
#                 basis — a split after the link restates the counts before it,
#                 exactly as ``split_adjust_shares`` does within one filer — and
#                 the link itself is never read as a split, whatever the counts
#                 do across it.
# ``"ratio"``     an exchange at a ratio other than one: each share of the
#                 previous filer became ``ratio`` shares of this one (DuPont,
#                 1.282 DowDuPont shares). As ``"exchange"``, but the previous
#                 filer's counts are also multiplied by ``ratio``, which puts
#                 them in new-company shares — the unit the price column is in
#                 when the vendor carries one adjusted series across the merger.
#                 Only share counts are restated: book equity, earnings and every
#                 other company total are the filer's own and are left alone.
# ``"handover"``  anything else: the symbol passed to a different filer with a
#                 separate share history (a recycled symbol, a merger that
#                 created a new registrant, the same business re-listed after
#                 a buyout). No common basis; each side is split-adjusted on its
#                 own, and a jump in the counts across the link is real and is
#                 left alone.
#
# Only one-for-one exchanges are ``"exchange"``, and an exchange at another
# ratio is ``"ratio"`` only where the price column runs through the link as one
# series. A merger or spin-off moves the
# share count for real, and smoothing it would invent a company that never
# existed; so would chaining an acquired company to its acquirer, which is
# never done — an acquisition ends a window, it does not extend it.
#
# ``verified`` and the evidence string work as in ``TICKER_CIK_OVERRIDES``: a
# link is applied only when it is verified *and* the CIK's own EDGAR name
# history carries ``filer`` at a time overlapping the link's dates. The evidence
# is what one submissions fetch showed: the names, and the filer's filing span.

class Link(NamedTuple):
    """One filer's stretch of a ticker's history — one row of ``TICKER_CIK_CHAINS``."""
    cik: int
    filer: str                 # the name the filer carried during the link
    valid_from: Optional[str]  # None: open, from the start of the sample
    valid_to: Optional[str]    # None: open, to today
    via: str                   # "first", "exchange", "ratio" or "handover" (see above)
    verified: bool
    evidence: str
    ratio: float = 1.0         # new shares per old share; not 1.0 only on a "ratio" link


# Every link below was checked on 2026-09-26 with one submissions fetch per CIK
# (the evidence string is what it showed: the EDGAR names, the filing span, and
# the succession filings — 8-K12B is a successor registrant taking over a
# listing, 25-NSE a delisting, 15-12B a deregistration). Dates are the day the
# ticker moved; each handover link starts when the new filer took the symbol,
# so a gap between links (Dell's buyout years) is a gap in the frame too.
# Mergers that went through a new holding company are ``"exchange"`` when each
# share of the ticker's company became one share of the new one (the other
# party's holders were paid in new shares, so the count jumps across the link
# and that jump is kept). No chain uses ``"ratio"`` now: DD did (DuPont, 1.282
# DowDuPont shares) until its column was found to be Dow's (2026-12-14).
TICKER_CIK_CHAINS = {
    # ticker: [Link(cik, filer, valid_from, valid_to, via, verified, evidence), ...]
    "XOM": [
        Link(34088,   "Exxon Mobil Corp",         None,         "2026-06-30", "first",    True,
             "EXXON MOBIL CORP since 1999-11-30; last 10-Q 2026-08-03 co-filed with the "
             "holding company; 25-NSE 2026-07-02"),
        Link(2115436, "ExxonMobil Holdings Corp", "2026-07-01", None,         "exchange", True,
             "EXXONMOBIL HOLDINGS CORP; first filing 8-K12B 2026-07-01; holding-company "
             "reorganisation, one-for-one"),
    ],
    "PSKY": [
        Link(813828,  "Paramount Global",         None,         "2025-08-06", "first",    True,
             "PARAMOUNT GLOBAL since 2022-02-15 (VIACOMCBS, CBS, VIACOM before); last 10-Q "
             "2025-07-31; 25-NSE 2025-08-07"),
        Link(2041610, "Paramount Skydance",       "2025-08-07", None,         "exchange", True,
             "PLUTO GLOBAL until 2025-08-01; 8-K12B 2025-08-07; Skydance merger: each "
             "Paramount share one PSKY share (or cash)"),
    ],
    "APA": [
        Link(6769,    "Apache Corp",              None,         "2021-02-28", "first",    True,
             "APACHE CORP; 25-NSE 2021-03-04; 10-Qs to 2024-11 as a subsidiary (cut)"),
        Link(1841666, "APA Corp",                 "2021-03-01", None,         "exchange", True,
             "APA CORP; first filing 8-K12B 2021-03-01; holding-company reorganisation, "
             "one-for-one"),
    ],
    "AVGO": [
        Link(1441634, "Avago Technologies Ltd",   None,         "2016-01-31", "first",    True,
             "AVAGO TECHNOLOGIES LTD, filings 2008-08..2017-02; 25-NSE 2016-01-29"),
        Link(1649338, "Broadcom Ltd",             "2016-02-01", "2018-04-03", "exchange", True,
             "BROADCOM LTD 2016-01-22..2018-04-04; 8-K12B 2016-02-02; Broadcom Corp "
             "merger: each Avago share one Broadcom Ltd share"),
        Link(1730168, "Broadcom Inc",             "2018-04-04", None,         "exchange", True,
             "BROADCOM INC; 8-K12B 2018-04-04; redomicile Singapore -> Delaware, "
             "one-for-one (find_reorganisations found this link)"),
    ],
    "BLK": [
        Link(1364742, "BlackRock Inc",            None,         "2024-09-30", "first",    True,
             "BLACKROCK INC to 2024-09-26 (BlackRock Finance now); last 10-Q 2024-08-06; "
             "25-NSE 2024-10-02"),
        Link(2012383, "BlackRock Inc",            "2024-10-01", None,         "exchange", True,
             "BLACKROCK FUNDING DE until 2024-10-01; GIP acquisition: each BlackRock "
             "share one new share"),
    ],
    "CEG": [
        Link(1004440, "Constellation Energy Group", None,       "2012-03-12", "first",    True,
             "CONSTELLATION ENERGY GROUP INC; acquired by Exelon, 25-NSE 2012-03-13"),
        Link(1868275, "Constellation Energy Corp", "2022-02-01", None,        "handover", True,
             "CONSTELLATION ENERGY CORP (Constellation Newholdco to 2021-11-12); 10-12B "
             "2021-12-08; spun off from Exelon 2022-02-01, a different company"),
    ],
    "CI": [
        Link(701221,  "Cigna Corp",               None,         "2018-12-19", "first",    True,
             "CIGNA CORP to 2018-12-19 (Cigna Holding Co now); last 10-Q 2018-11-01; "
             "25-NSE 2018-12-21"),
        Link(1739940, "Cigna Corp",               "2018-12-20", None,         "exchange", True,
             "HALFMOON PARENT until 2018-12-20; 8-K12B 2018-12-20; Express Scripts "
             "merger: each Cigna share one new share"),
    ],
    # The DD price column is Dow Chemical's security before the merger, not
    # DuPont's (its prices move with Dow's own, correlation 0.999; with
    # DuPont's 0.82): the membership history's DOW rows are relabelled DD and
    # its DuPont rows dropped on load (``config.SYMBOL_MOVES``, 2026-12-14).
    # So DD's filings are Dow's up to the merger, and each Dow share became
    # one DowDuPont share. (Until then this chain started with DuPont, CIK
    # 30554, restated at 1.282 DowDuPont shares per share.)
    "DD": [
        Link(29915,   "Dow Chemical Co",          None,         "2017-08-31", "first",    True,
             "DOW CHEMICAL CO /DE/ (a Dow Inc subsidiary now); 25-NSE 2017-09-01; "
             "10-Qs after as a DowDuPont subsidiary (cut)"),
        Link(1666700, "DowDuPont",                "2017-09-01", None,         "exchange", True,
             "DOWDUPONT 2016-03-01..2019-05-31, DuPont de Nemours since; Dow-DuPont merger "
             "of equals 2017-08-31: one new share per Dow share, 1.282 per DuPont share"),
    ],
    "DELL": [
        Link(826083,  "Dell Inc",                 None,         "2013-10-29", "first",    True,
             "DELL INC; taken private 2013-10-29 (25-NSE); last 10-Q 2013-08-28"),
        Link(1571996, "Dell Technologies",        "2018-12-28", None,         "handover", True,
             "DELL TECHNOLOGIES (Denali Holding 2013-07..2016-07, the buyout vehicle); "
             "listed as DELL again 2018-12-28"),
    ],
    # The membership history's HFC (HollyFrontier) is relabelled DINO on load
    # (``config.SYMBOL_MOVES``): the vendor's DINO column is HollyFrontier's
    # security before the 2022 reorganization. So DINO's filings are
    # HollyFrontier's up to it. Checked 2026-12-14, one submissions fetch each.
    "DINO": [
        Link(48039,   "HollyFrontier Corp",       None,         "2022-03-13", "first",    True,
             "HOLLY CORP until 2011-06-29, HollyFrontier Corp since; last 10-K 2022-02-23; "
             "25-NSE 2022-03-15"),
        Link(1915657, "HF Sinclair Corp",         "2022-03-14", None,         "exchange", True,
             "HF SINCLAIR CORP; 8-K12B 2022-03-14: the Sinclair acquisition through a new "
             "holding company, each HollyFrontier share one HF Sinclair share"),
    ],
    "DIS": [
        Link(1001039, "Walt Disney Co",           None,         "2019-03-19", "first",    True,
             "WALT DISNEY CO to 2019-03-18 (TWDC Enterprises 18 now); last 10-Q "
             "2019-02-05; 25-NSE 2019-03-20"),
        Link(1744489, "Walt Disney Co",           "2019-03-20", None,         "exchange", True,
             "TWDC HOLDCO 613 until 2018-06-28; 21st Century Fox acquisition closed "
             "2019-03-20: each Disney share one new share"),
    ],
    # One link, not a chain: Dow Chemical (CIK 29915, DOW until 2017-08-31)
    # and Dow Inc are separate companies, and the DOW price column starts
    # 2019-03-20 with Dow Inc. Dow Chemical has no price in the panel, so its
    # filings could never produce an exposure; the link only stopped the
    # resolver from finding it. ``valid_from`` keeps Dow Inc off the old years.
    "DOW": [
        Link(1751788, "Dow Inc",                  "2019-04-01", None,         "first",    True,
             "DOW INC; 10-12B 2018-09-07; spun off from DowDuPont 2019-04-01"),
    ],
    "ETN": [
        Link(31277,   "Eaton Corp",               None,         "2012-11-29", "first",    True,
             "EATON CORP; last 10-Q 2012-10-31; 25-NSE 2012-12-06"),
        Link(1551182, "Eaton Corp plc",           "2012-11-30", None,         "exchange", True,
             "EATON CORP PLC, filings from 2012-06; Cooper Industries acquisition closed "
             "2012-11-30: each Eaton share one Eaton plc share"),
    ],
    "FOX": [
        Link(1308161, "Twenty-First Century Fox", None,         "2019-03-18", "first",    True,
             "TWENTY-FIRST CENTURY FOX since 2013-06-24 (News Corp before); last 10-Q "
             "2019-02-06; acquired by Disney, 25-NSE 2019-03-20"),
        Link(1754301, "Fox Corp",                 "2019-03-19", None,         "handover", True,
             "FOX CORP; 10-12B 2019-01-07; spun off from 21st Century Fox 2019-03-19"),
    ],
    "FOXA": [
        Link(1308161, "Twenty-First Century Fox", None,         "2019-03-18", "first",    True,
             "as FOX"),
        Link(1754301, "Fox Corp",                 "2019-03-19", None,         "handover", True,
             "as FOX"),
    ],
    "GOOG": [
        Link(1288776, "Google Inc",               None,         "2015-10-01", "first",    True,
             "GOOGLE INC; 25-NSE 2015-10-02"),
        Link(1652044, "Alphabet Inc",             "2015-10-02", None,         "exchange", True,
             "ALPHABET INC, filings from 2015-10-02; holding-company reorganisation, "
             "one-for-one in every class"),
    ],
    "GOOGL": [
        Link(1288776, "Google Inc",               None,         "2015-10-01", "first",    True,
             "as GOOG"),
        Link(1652044, "Alphabet Inc",             "2015-10-02", None,         "exchange", True,
             "as GOOG"),
    ],
    "HLT": [
        Link(47580,   "Hilton Hotels Corp",       None,         "2007-10-24", "first",    True,
             "HILTON HOTELS CORP; taken private 2007-10-24 (15-12B); no XBRL facts"),
        Link(1585689, "Hilton Worldwide Holdings", "2013-12-12", None,        "handover", True,
             "HILTON WORLDWIDE HOLDINGS, filings from 2013-09; listed as HLT 2013-12-12"),
    ],
    "ICE": [
        Link(1174746, "IntercontinentalExchange Inc", None,     "2013-11-12", "first",    True,
             "INTERCONTINENTALEXCHANGE INC; last 10-Q 2013-11-05; 25-NSE 2013-11-13"),
        Link(1571949, "IntercontinentalExchange Group", "2013-11-13", None,   "exchange", True,
             "INTERCONTINENTALEXCHANGE GROUP to 2014-05-29; NYSE Euronext acquisition "
             "closed 2013-11-13: each ICE share one new share"),
    ],
    # One link, not a chain. The membership history's IR before 2020-03-02 is
    # Ingersoll-Rand, which is TT's price column and is relabelled TT on load
    # (``config.SYMBOL_MOVES``), so IR is Ingersoll Rand Inc alone. Its price
    # column starts at Gardner Denver's 2017 IPO, the same filer; a "first"
    # link keeps those filings, so the last one filed carries into 2020-03-02,
    # and ``valid_from`` keeps them off the years before.
    "IR": [
        Link(1699150, "Ingersoll Rand Inc",       "2020-03-02", None,         "first",    True,
             "GARDNER DENVER HOLDINGS 2017-02-28..2020-02-26, Ingersoll Rand Inc since; "
             "merged with Ingersoll-Rand's industrial arm and took IR 2020-03-02"),
    ],
    # The membership history's PX (Praxair) is relabelled LIN on load
    # (``config.SYMBOL_MOVES``): the vendor's LIN column is Praxair's security
    # before the 2018 combination. So LIN's filings are Praxair's up to it.
    # (The PX entry of ``TICKER_CIK_OVERRIDES`` stays: it is what masks the
    # PX price column, which now holds another company.)
    "LIN": [
        Link(884905,  "Praxair Inc",              None,         "2018-10-30", "first",    True,
             "PRAXAIR INC 1995-02-14..2022-02-03 (Linde Inc since, a subsidiary); last "
             "10-Q 2018-11-09"),
        Link(1707925, "Linde plc",                "2018-10-31", None,         "exchange", True,
             "ZAMALIGHT PLC until 2017-07-12, LINDE PLC since; Praxair-Linde AG combination "
             "closed 2018-10-31: each Praxair share one Linde plc share"),
    ],
    "MDT": [
        Link(64670,   "Medtronic Inc",            None,         "2015-01-25", "first",    True,
             "MEDTRONIC INC; 25-NSE 2015-01-30; last 10-Q 2015-02-27"),
        Link(1613103, "Medtronic plc",            "2015-01-26", None,         "exchange", True,
             "MEDTRONIC PLC; Covidien acquisition closed 2015-01-26: each Medtronic share "
             "one Medtronic plc share"),
    ],
    "Q": [
        Link(1478242, "Quintiles IMS Holdings",   None,         "2017-11-03", "first",    True,
             "QUINTILES IMS HOLDINGS 2016-10-03..2017-11-03, IQVIA since (ticker IQV)"),
        Link(2058873, "Qnity Electronics",        "2025-11-01", None,         "handover", True,
             "QNITY ELECTRONICS; 10-12B 2025-04-24; spun off from DuPont 2025-11-01"),
    ],
    "SNDK": [
        Link(1000180, "SanDisk Corp",             None,         "2016-05-12", "first",    True,
             "SANDISK CORP; acquired by Western Digital, 25-NSE 2016-05-12"),
        Link(2023554, "Sandisk Corp",             "2025-02-24", None,         "handover", True,
             "SANDISK CORP (new); 10-12B 2024-11-25; spun off from Western Digital "
             "2025-02-24"),
    ],
    # The TT price column is Ingersoll-Rand's security under both its symbols
    # (IR to 2020-03-01, TT since), and the membership history's IR rows
    # before 2020-03-02 are relabelled TT (``config.SYMBOL_MOVES``). Trane Inc
    # (CIK 836102, TT 2007-11..2008-06, acquired by Ingersoll-Rand) is not a
    # link: its window lies inside Ingersoll-Rand's relabelled one, it has no
    # price in the panel (which starts 2010) and no XBRL facts.
    "TT": [
        Link(1160497, "Ingersoll-Rand Co Ltd",    None,         "2009-06-30", "first",    True,
             "INGERSOLL RAND CO LTD (Bermuda); 25-NSE and 15-12B 2009-07-01; no XBRL facts"),
        Link(1466258, "Ingersoll-Rand plc",       "2009-07-01", None,         "exchange", True,
             "INGERSOLL-RAND PLC 2009-07-01..2020-02-24, Trane Technologies plc since; "
             "redomicile to Ireland, one-for-one; kept the security through the "
             "2020-03-02 spin-off, moving from IR to TT"),
    ],
}

# The chain detector (``find_reorganisations``). A current member whose filer
# first filed more than ``REORG_LATE_DAYS`` after the ticker entered the index
# cannot have been the member for the whole window, so it is a candidate for a
# chain. Its predecessor's last *periodic report* must fall within
# ``REORG_GAP_DAYS`` of the new filer's first filing, which is how a share
# exchange looks from EDGAR: the old registrant files its last 10-Q and the new
# one takes over. Periodic reports, not any filing, because the old registrant
# usually survives as a subsidiary with bonds outstanding and keeps filing
# other forms, and because a shell that merely shares a name (Dell's "Denali
# Holding LLC") files no 10-Q at all. "Within" rather than "before", because
# the two registrants often co-file the first report after the exchange:
# Exxon Mobil Corp's last 10-Q is dated 2026-08-03, a month after ExxonMobil
# Holdings' first filing, and is the same document.
REORG_LATE_DAYS = 365
REORG_GAP_DAYS = 120
PERIODIC_FORMS = frozenset({"10-K", "10-Q", "10-K405", "10-KT", "10-QT"})

# SEC's list of every name every filer has ever used, ``NAME:CIK:`` per line —
# the only place a *former* registrant can be found by name, since both ticker
# files list current listings only. Forty megabytes that change slowly, so it is
# cached for half a year.
CIK_LOOKUP_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
LOOKUP_MAX_AGE_DAYS = 180


def name_stem(name) -> str:
    """``normalize_company_name`` with the spaces taken out as well.

    EDGAR writes the same company as "EXXON MOBIL CORP" under one CIK and
    "ExxonMobil Holdings Corp" under the next; after the suffixes go, only the
    space differs. The comparison stays exact apart from that.
    """
    return normalize_company_name(name).replace(" ", "")


def cik_lookup_index(text: str) -> dict:
    """``{name stem: {cik, ...}}`` from the body of ``cik-lookup-data.txt``."""
    index = {}
    for line in (text or "").splitlines():
        name, _, rest = line.rpartition(":")[0].rpartition(":")
        if not name or not rest.strip().isdigit():
            continue
        stem = name_stem(name)
        if stem:
            index.setdefault(stem, set()).add(int(rest))
    return index


def last_periodic_report(submissions):
    """The date of the filer's latest 10-K or 10-Q, or ``NaT``.

    Read from the inline ``filings.recent`` block (the latest thousand
    filings); a filer whose last periodic report is older than that is long
    gone, and ``NaT`` is the right answer for it here.
    """
    recent = ((submissions or {}).get("filings") or {}).get("recent") or {}
    dates = [d for form, d in zip(recent.get("form") or [], recent.get("filingDate") or [])
             if form in PERIODIC_FORMS and d]
    return pd.Timestamp(max(dates)) if dates else pd.NaT


def _stems(submissions) -> set:
    """Every name stem a filer has used, current and former."""
    names = [n for n, _, _ in name_history(submissions)]
    names.append(normalize_company_name((submissions or {}).get("name")))
    return {n.replace(" ", "") for n in names if n}


def find_reorganisations(members: dict, load_submissions, lookup) -> tuple:
    """Chains for current members whose filer is too young -> ``(accepted, report)``.

    ``members`` is ``{ticker: (cik, first_in)}`` for tickers still in the index;
    ``lookup`` is ``cik_lookup_index``'s dict, or a zero-argument callable that
    builds it, so the forty-megabyte file is read only if some member is a
    candidate. For each member:

    1. **Candidate.** Its filer first filed more than ``REORG_LATE_DAYS`` after
       ``first_in``.
    2. **Predecessors by name.** Every other CIK that has ever carried one of
       the filer's name stems (``cik-lookup-data.txt``).
    3. **Confirmation**, one submissions fetch each: the predecessor started
       filing before the new filer did, its last periodic report
       (``last_periodic_report``) is within ``REORG_GAP_DAYS`` of the new
       filer's first filing, and the names agree: the predecessor's name at its
       last report, the new filer's name at its first filing and the new
       filer's name today all have the same stem. The last condition is the
       one that matters for a *rename*: Trane Technologies started in 2009 as
       Ingersoll-Rand plc and took the TT symbol only with its 2020 rename, so
       whether Ingersoll-Rand's 2009 predecessor is TT's history depends on
       where the symbol and the price column went, which is for a person to
       settle (it is: ``config.SYMBOL_MOVES`` and TT's chain).

    Exactly one predecessor passing is accepted, as a two-link ``"exchange"``
    chain switching on the new filer's first filing date; the download then
    reports the share-count ratio across the link, which for a genuine
    reorganisation is one. None or several is not guessed at; the report
    lists every predecessor looked at, and why it passed or failed, for a person
    to settle in ``TICKER_CIK_CHAINS``. Report columns: ``ticker``, ``cik``,
    ``name``, ``first_filed``, ``candidate``, ``candidate_name``,
    ``candidate_last`` (its last 10-K/10-Q), ``verdict``.
    """
    accepted, rows = {}, []
    index = None
    for ticker, (cik, first_in) in sorted(members.items()):
        subs = load_submissions(cik)
        first, _ = filing_span(subs)
        if pd.isna(first_in) or pd.isna(first) \
                or first <= _naive(first_in) + pd.Timedelta(days=REORG_LATE_DAYS):
            continue
        if index is None:
            index = lookup() if callable(lookup) else lookup
        stems = _stems(subs)
        candidates = sorted(set().union(*(index.get(s, set()) for s in stems)) - {int(cik)})
        name = (subs or {}).get("name", "")
        base = {"ticker": ticker, "cik": int(cik), "name": name, "first_filed": first}

        passing = []
        for candidate in candidates:
            csubs = load_submissions(candidate)
            c_first, _ = filing_span(csubs)
            c_last = last_periodic_report(csubs)
            gap = (first - c_last).days if pd.notna(c_last) else None
            if pd.isna(c_first) or c_first >= first:
                verdict = "started filing after the new filer"
            elif gap is None:
                verdict = "no 10-K or 10-Q"
            elif abs(gap) > REORG_GAP_DAYS:
                verdict = f"last 10-K/10-Q {gap} days before the new filer's first filing"
            elif len({name_stem(name_at(csubs, c_last)), name_stem(name_at(subs, first)),
                      name_stem(subs.get("name"))}) != 1:
                verdict = "names differ at the switch"
            else:
                verdict = "passes"
                passing.append((candidate, csubs))
            rows.append({**base, "candidate": candidate,
                         "candidate_name": (csubs or {}).get("name", ""),
                         "candidate_last": c_last, "verdict": verdict})
        if not candidates:
            rows.append({**base, "candidate": None, "candidate_name": "",
                         "candidate_last": pd.NaT, "verdict": "no predecessor by name"})

        if len(passing) == 1:
            old, osubs = passing[0]
            switch = first.normalize()
            accepted[ticker] = [
                Link(old, osubs.get("name", ""), None,
                     str((switch - pd.Timedelta(days=1)).date()), "first", True,
                     "found by find_reorganisations"),
                Link(int(cik), name, str(switch.date()), None, "exchange", True,
                     "found by find_reorganisations"),
            ]
        elif len(passing) > 1:
            for row in rows:
                if row["ticker"] == ticker and row["verdict"] == "passes":
                    row["verdict"] = "passes, but ambiguous"
    cols = ["ticker", "cik", "name", "first_filed", "candidate", "candidate_name",
            "candidate_last", "verdict"]
    return accepted, pd.DataFrame(rows, columns=cols)


def chain_identities(links, load_submissions, ticker: str = "") -> list:
    """The applicable links of a chain -> identity dicts, in date order.

    Each dict is what ``resolve_identity`` returns (``cik``, ``submissions``,
    ``valid_from``, ``valid_to``, ``how``) plus the link's ``via`` and
    ``ratio``. A link that is unverified, or whose CIK's name history does not
    carry ``filer`` within the link's dates, is left out with a warning — its
    stretch of the ticker's history is then empty, never another filer's.
    """
    out = []
    for link in links:
        start = _naive(pd.Timestamp(link.valid_from)) if link.valid_from else pd.NaT
        end = _naive(pd.Timestamp(link.valid_to)) if link.valid_to else pd.NaT
        subs = load_submissions(link.cik) if link.verified else None
        if not (link.verified and _name_matches(subs, link.filer, start, end)):
            warnings.warn(
                f"{ticker}: the chain link to {link.filer} (CIK {link.cik}) is not "
                f"confirmed against EDGAR, so it is not applied and "
                f"{link.valid_from or '..'} -> {link.valid_to or '..'} stays empty.")
            continue
        out.append({"cik": int(link.cik), "submissions": subs,
                    "valid_from": start, "valid_to": end, "how": "chain",
                    "via": link.via, "ratio": float(link.ratio)})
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


# ---------------------------------------------------------------------------
# Share classes: the cover page, when the total is missing
# ---------------------------------------------------------------------------

# **The gap.** A company with more than one class of common stock reports the
# cover-page count *per class* — Alphabet's A, B and C, Fox's A and B, Meta's A
# and B — as ``dei:EntityCommonStockSharesOutstanding`` facts on the
# ``us-gaap:StatementClassOfStockAxis`` dimension, and many of them never file
# the undimensioned total. The company-facts API drops every dimensioned fact,
# so for these filers ``extract_shares`` finds nothing at all: 31 current index
# members on 2026-09-26, GOOGL and META among them.
#
# **The repair.** For those filers only, each filing that lacks a total is read
# at the source: the filing index, then the XBRL instance (EDGAR publishes an
# extracted ``*_htm.xml`` instance for inline-XBRL filings, and older filings
# are an instance to begin with), and the per-class counts at the cover date are
# summed. Each filing's parsed result is cached under ``cover/`` for good — a
# filed document never changes — so this costs two requests per filing once.
# Where no per-class count can be parsed, the period's
# ``us-gaap:WeightedAverageNumberOfSharesOutstandingBasic`` stands in: it is in
# the company facts, it is a total over all classes, and it is within a few per
# cent of the cover count for a company that is not issuing or retiring stock
# fast.
#
# **What the class sum is.** A first-order approximation: it treats every class
# as one share of the same company, so multiplied by the listed class's price it
# is the market capitalisation only when the classes trade at about the same
# price — true of Alphabet, Fox, News Corp and Meta, whose classes differ in
# votes, not in economic claims. Where the classes differ in economic weight it
# is wrong, and the one such case in this universe is handled by name:
# Berkshire Hathaway, where one Class A share converts into 1,500 Class B
# shares, so the count is kept in B-equivalents (``CLASS_CONVERSIONS``).
# Berkshire's undimensioned count is not a B-count either (it is Class A-scale,
# about a million), so it is never used. No other conversion ratio is
# modelled.

# A filer's cover pages are read only when more than this share of its filings
# lack an undimensioned total. A filer that is simply missing a few early or
# placeholder counts is not a multi-class filer, and the point-in-time join
# carries its previous count across the hole.
MULTI_CLASS_MIN_MISSING = 0.5

CLASS_AXIS = "StatementClassOfStockAxis"
WEIGHTED_SHARES_CONCEPT = ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic",
                           "shares")
FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/index.json"
FILING_FILE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{name}"

# Share classes worth more than one listed share, by CIK:
# ``{cik: (in force from, {member text: listed shares per share})}``. A class
# whose XBRL member name contains the key is multiplied by the value. Filings
# before the start date are not class-summed at all and fall to the weighted
# average: Berkshire's ratio was 1 A = 30 B until its 50-for-1 B split of
# 2010-01-21, and a sum on the old ratio would sit next to the new one looking
# like a 1.5-for-1 split. ``WEIGHTED_CONVERSIONS`` is the same conversion for
# the weighted-average fallback, which Berkshire reports in Class A
# equivalents — so times 1,500 it is in today's B shares at any date.
CLASS_CONVERSIONS = {
    1067983: ("2010-01-21", {"ClassA": 1500.0}),   # Berkshire Hathaway: 1 A = 1,500 B
}
WEIGHTED_CONVERSIONS = {
    1067983: 1500.0,
}


def parse_cover_shares(xml: bytes) -> dict:
    """The cover-page share counts in one XBRL instance.

    -> ``{"cover_date": "YYYY-MM-DD" or None, "total": float or None,
    "classes": {member: count}}``. ``total`` is the undimensioned
    ``dei:EntityCommonStockSharesOutstanding``; ``classes`` are the facts on the
    class-of-stock axis alone, at the latest date any of them carries (the cover
    date), keyed by the member's local name (``CommonClassAMember``). Namespace
    prefixes vary by filer and taxonomy year, so everything is matched on local
    names. An unparseable document is an empty result, not an error.
    """
    contexts, facts = {}, []
    try:
        for _, elem in ET.iterparse(io.BytesIO(xml), events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "context":
                instant, dims = None, []
                for child in elem.iter():
                    local = child.tag.rsplit("}", 1)[-1]
                    if local == "instant":
                        instant = (child.text or "").strip()
                    elif local == "explicitMember":
                        dims.append((child.get("dimension", ""), (child.text or "").strip()))
                contexts[elem.get("id")] = (instant, dims)
            elif tag == "EntityCommonStockSharesOutstanding":
                facts.append((elem.get("contextRef"), (elem.text or "").strip()))
    except ET.ParseError:
        return {"cover_date": None, "total": None, "classes": {}}

    total, by_date = None, {}
    for ref, text in facts:
        try:
            value = float(text)
        except ValueError:
            continue
        instant, dims = contexts.get(ref, (None, []))
        if not dims:
            total = value
        elif len(dims) == 1 and dims[0][0].rsplit(":", 1)[-1] == CLASS_AXIS and instant:
            by_date.setdefault(instant, {})[dims[0][1].rsplit(":", 1)[-1]] = value
    cover_date = max(by_date) if by_date else None
    return {"cover_date": cover_date, "total": total,
            "classes": by_date.get(cover_date, {})}


def class_sum(classes: dict, cik: int) -> float:
    """The per-class counts added up, in the listed class's shares (``CLASS_CONVERSIONS``)."""
    weights = CLASS_CONVERSIONS.get(int(cik), (None, {}))[1]
    total = 0.0
    for member, count in classes.items():
        total += count * next((w for key, w in weights.items() if key in member), 1.0)
    return total


def extract_weighted_shares(facts: dict, cik: int) -> pd.Series:
    """Weighted-average basic shares by filing date: the period the filing is about.

    The latest ``end`` in the filing and, among those, the shortest period — a
    10-Q reports the quarter and the year to date with the same end, and the
    quarter is the nearer to the cover date. Converted with
    ``WEIGHTED_CONVERSIONS``; placeholders dropped as in ``extract_shares``.
    """
    taxonomy, concept, unit = WEIGHTED_SHARES_CONCEPT
    entries = (facts.get("facts", {}).get(taxonomy, {})
                    .get(concept, {}).get("units", {}).get(unit, []))
    best = {}
    for entry in entries:
        filed, end, start, val = (entry.get(k) for k in ("filed", "end", "start", "val"))
        if not (filed and end and start) or val is None:
            continue
        key = (end, -(pd.Timestamp(end) - pd.Timestamp(start)).days)
        if filed not in best or key >= best[filed][0]:
            best[filed] = (key, float(val))
    series = pd.Series({pd.Timestamp(k): v[1] for k, v in best.items()}, dtype=float)
    series = series.sort_index() * WEIGHTED_CONVERSIONS.get(int(cik), 1.0)
    return series[series >= MIN_PLAUSIBLE_SHARES]


def _periodic_accessions(facts: dict) -> dict:
    """``{filed: accession}`` of the filer's 10-K and 10-Q filings, from a few core concepts."""
    out = {}
    concepts = [SHARES_CONCEPT, WEIGHTED_SHARES_CONCEPT, *EQUITY_CONCEPTS,
                ("us-gaap", "Assets", "USD")]
    for taxonomy, concept, unit in concepts:
        for entry in (facts.get("facts", {}).get(taxonomy, {})
                      .get(concept, {}).get("units", {}).get(unit, [])):
            if entry.get("form") in PERIODIC_FORMS and entry.get("filed") and entry.get("accn"):
                out.setdefault(pd.Timestamp(entry["filed"]), entry["accn"])
    return out


def fill_share_counts(filed_dates, facts: dict, cik: int, read_cover=None):
    """One share count per filing date, and where it came from -> ``(shares, source)``.

    ``shares`` is ``extract_shares`` (``dei_total``) wherever a filing has it.
    For a filer missing it on more than ``MULTI_CLASS_MIN_MISSING`` of
    ``filed_dates`` — the multi-class case — each remaining 10-K/10-Q is read
    with ``read_cover(cik, accession)`` (a ``parse_cover_shares`` result, or
    None) and its classes summed (``dei_class_sum``); what is still missing
    takes the period's weighted average (``weighted_basic``). A filer in
    ``CLASS_CONVERSIONS`` never uses the undimensioned total, which for
    Berkshire is not a count of the listed class. Both Series are indexed by
    ``filed_dates``; ``source`` is None where there is no count.
    """
    dates = pd.DatetimeIndex(filed_dates)
    total = extract_shares(facts)
    if int(cik) in CLASS_CONVERSIONS:
        total = total.iloc[0:0]
    shares = total.reindex(dates)
    source = pd.Series(np.where(shares.notna(), "dei_total", None), index=dates, dtype=object)
    missing = shares.isna()
    if not len(dates) or missing.mean() <= MULTI_CLASS_MIN_MISSING:
        return shares, source

    accessions = _periodic_accessions(facts)
    since = CLASS_CONVERSIONS.get(int(cik), (None, {}))[0]
    if read_cover is not None:
        for date in dates[missing.to_numpy()]:
            accn = accessions.get(date)
            if since is not None and date < pd.Timestamp(since):
                continue
            cover = read_cover(cik, accn) if accn else None
            count = class_sum(cover["classes"], cik) if cover and cover.get("classes") else 0.0
            if count >= MIN_PLAUSIBLE_SHARES:
                shares[date], source[date] = count, "dei_class_sum"

    weighted = extract_weighted_shares(facts, cik)
    for date in dates[shares.isna().to_numpy()]:
        if date in weighted.index:
            shares[date], source[date] = weighted[date], "weighted_basic"
    return shares, source


def _instance_name(listing: dict):
    """The XBRL instance among a filing's documents, or None.

    Inline filings carry EDGAR's extracted instance ``*_htm.xml``; older ones
    their own ``*.xml``. The linkbases (``_cal``, ``_def``, ``_lab``,
    ``_pre``) and ``FilingSummary.xml`` are not it.
    """
    items = (listing or {}).get("directory", {}).get("item", [])
    names = [i.get("name", "") for i in items]
    xml = [n for n in names if n.lower().endswith(".xml") and n != "FilingSummary.xml"
           and not re.search(r"_(cal|def|lab|pre)\.xml$", n, re.I)]
    inline = [n for n in xml if n.lower().endswith("_htm.xml")]
    return (inline or xml or [None])[0]


def fetch_cover_shares(cik: int, accession: str, cache_dir, timeout: float = 30):
    """One filing's ``parse_cover_shares`` result, read once and cached for good.

    Two requests: the filing's ``index.json``, then its instance. A filing with
    no instance caches an empty result (it will not grow one). A failed request
    warns and returns None without caching, so the next refresh tries again.
    """
    path = Path(cache_dir) / "cover" / f"{accession}.json.gz"
    cached = _read_cache(path)
    if cached is not None:
        return cached
    folder = accession.replace("-", "")
    try:
        listing = _get(FILING_INDEX_URL.format(cik=int(cik), accn=folder), timeout).json()
        name = _instance_name(listing)
        result = {"cover_date": None, "total": None, "classes": {}} if name is None \
            else parse_cover_shares(_get(FILING_FILE_URL.format(
                cik=int(cik), accn=folder, name=name), timeout).content)
    except (requests.RequestException, ValueError, RuntimeError) as e:
        warnings.warn(f"EDGAR cover page of {accession} (CIK {cik}) failed ({e}).")
        return None
    _write_cache(path, result)
    return result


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


def adjust_chain_shares(pieces) -> list:
    """A chain's share counts, split-adjusted link by link onto a common basis.

    ``pieces`` is ``[(via, ratio, raw shares Series)]`` in link order (see
    ``TICKER_CIK_CHAINS``); the adjusted Series come back in the same order.

    Within a link, ``split_adjust_shares`` as for any filer. Across an
    ``"exchange"`` link each old share *became* one new share, so the old
    filer's counts are on the new filer's basis already and additionally take
    every split the new filer made later: they are multiplied by the factor the
    new filer's first count received. A ``"ratio"`` link is the same with each
    old share becoming ``ratio`` new ones, so the old counts are multiplied by
    ``ratio`` as well. Neither link is ever itself read as a split.
    Across a ``"handover"`` there is no common basis, so the adjustment
    restarts: the earlier filer is put on its own last filing's basis and
    nothing after the link touches it.
    """
    out = [None] * len(pieces)
    carry = 1.0          # the factor later links impose on this one's counts
    for i in range(len(pieces) - 1, -1, -1):
        via, ratio, raw = pieces[i]
        adjusted = split_adjust_shares(raw) * carry
        out[i] = adjusted
        if via not in ("exchange", "ratio"):
            carry = 1.0
        elif len(raw) and raw.iloc[0] > 0:
            carry = ratio * adjusted.iloc[0] / raw.iloc[0]
    return out


# ---------------------------------------------------------------------------
# The download
# ---------------------------------------------------------------------------

def download_fundamentals(tickers, cache_dir, verbose: bool = True,
                          facts_max_age_days: float = FACTS_MAX_AGE_DAYS,
                          submissions_max_age_days: float = SUBMISSIONS_MAX_AGE_DAYS,
                          timeout: float = 30,
                          windows=None, names=None, report=None) -> pd.DataFrame:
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
                     ``NaT`` for "always". Set where an override resolved a
                     recycled symbol, because outside its window the symbol
                     belongs to a different company and the row must not be
                     carried forward onto it; and on every row of a chain
                     (``TICKER_CIK_CHAINS``), where each filer owns the ticker
                     for its own link. ``_asof_panel`` enforces them.

    ``windows`` is ``{ticker: (first_in, last_in)}`` -- the index membership
    window each ticker is being asked about, from ``membership_windows``. It is
    what makes the identity point-in-time; without it every ticker resolves to
    whoever holds the symbol today and a recycled symbol silently returns the
    wrong company (see "Point-in-time identity"). ``names`` is
    ``{ticker: company name}`` where one is known (today's constituent table),
    which lets the resolver corroborate rather than infer.

    Three passes. (1) Every ticker is resolved to a chain of filers: its
    ``TICKER_CIK_CHAINS`` entry if it has one, else ``resolve_identity``'s one
    filer. (2) The current members among them go through
    ``find_reorganisations``; a chain it accepts replaces the single filer, and
    the verbose summary lists it with the instruction to promote it into the
    table. (3) Each link's facts are pulled, kept inside the link's dates, and
    the links concatenated; ``adjust_chain_shares`` puts the share counts on one
    basis. Pass a dict as ``report`` to get the two tables behind the verbose
    summary back: ``report["chain_links"]``, one row per link switch (both
    filers, the switch date, the ratio of the last old share count to the first
    new one, the filings on each side), and ``report["reorganisations"]``, the
    detector's.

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

    def load_facts(cik):
        return fetch_json(
            COMPANY_FACTS_URL.format(cik=int(cik)),
            cache_dir / "companyfacts" / f"CIK{int(cik):010d}.json.gz",
            facts_max_age_days, timeout=timeout, missing_ok=True)

    def read_cover(cik, accession):
        return fetch_cover_shares(cik, accession, cache_dir, timeout=timeout)

    def load_lookup():
        return cik_lookup_index(fetch_text(
            CIK_LOOKUP_URL, cache_dir / "cik-lookup-data.txt.gz",
            LOOKUP_MAX_AGE_DAYS, timeout=max(timeout, 300)))

    # 1. Who held each ticker: a chain of one or more filers, or nothing.
    chains, unknown, recycled = {}, [], []
    for ticker in tickers:
        if ticker in TICKER_CIK_CHAINS:
            links = chain_identities(TICKER_CIK_CHAINS[ticker], load_submissions, ticker)
        else:
            identity = resolve_identity(ticker, windows.get(ticker), cik_map,
                                        load_submissions, names.get(ticker))
            links = [dict(identity, via="first", ratio=1.0)] if identity else []
        if links:
            chains[ticker] = links
        else:
            (unknown if ticker not in cik_map else recycled).append(ticker)

    # 2. Current members whose filer is too young for its window: find the
    #    predecessor it took the ticker over from.
    members = {t: (links[0]["cik"], windows[t][0]) for t, links in chains.items()
               if len(links) == 1 and links[0]["how"] in ("name", "current holder")
               and t in windows and pd.isna(windows[t][1])}
    accepted, reorganisations = find_reorganisations(members, load_submissions,
                                                     load_lookup)
    for ticker, links in accepted.items():
        chains[ticker] = chain_identities(links, load_submissions, ticker) \
            or chains[ticker]

    # 3. The facts, link by link.
    rows, link_rows, no_facts = [], [], []
    iterator = tqdm(sorted(chains), desc="Fetching EDGAR fundamentals",
                    disable=not verbose)
    for ticker in iterator:
        pieces = []
        for link in chains[ticker]:
            facts = load_facts(link["cik"])
            frame, raw_shares = _link_frame(ticker, link, facts, read_cover) if facts \
                else (None, None)
            pieces.append((link, frame, raw_shares))
        pieces = [p for p in pieces if p[1] is not None]
        if not pieces:
            no_facts.append(ticker)
            continue

        adjusted = adjust_chain_shares([(link["via"], link["ratio"], raw)
                                        for link, _, raw in pieces])
        for (link, frame, _), shares in zip(pieces, adjusted):
            frame["shares"] = shares.reindex(frame["filed"]).to_numpy()
            rows.append(frame)
        link_rows += _link_report(ticker, pieces)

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
    links = pd.DataFrame(link_rows, columns=LINK_REPORT_COLUMNS)
    if report is not None:
        report.update(chain_links=links, reorganisations=reorganisations)

    if verbose:
        _print_summary(out, tickers, unknown, recycled, no_facts, links, accepted,
                       reorganisations)
    return out


def _link_frame(ticker: str, link: dict, facts: dict, read_cover=None):
    """One link's rows, cut at the chain's switches -> ``(frame, raw shares)``.

    ``frame`` has every column of ``COLUMNS`` but with ``shares`` still raw;
    the chain's split adjustment happens once all links are in, because a split
    after a link restates the counts before it. ``(None, None)`` when nothing
    is left.

    Only the *switches* are cut: a chain link loses its filings after its
    ``valid_to`` (the old registrant often keeps filing as a subsidiary — Apache
    filed 10-Qs until 2024, three years after APA took the ticker) and a later
    link its filings before its ``valid_from`` (a merger shell's pre-closing
    10-Q), so two filers' rows never interleave. A first link keeps its earlier
    filings, because the as-of join needs the last one filed before the window
    opens, and ``_asof_panel``'s validity mask hides it until then. Identities
    that are not chains are not cut at all, as before chains existed.

    The share count is ``fill_share_counts``'s, with ``shares_source`` beside
    it; ``read_cover`` is its cover-page reader, and is only called for the
    filings of a multi-class filer that are left after the cut.
    """
    shares = extract_shares(facts)
    frame = pd.DataFrame({"shares": shares, "book_equity": extract_book_equity(facts)})
    # The annual columns join on the same filing date: a 10-K's cover page,
    # balance sheet and income statement are one filing, so its row carries
    # all of them; a 10-Q's row has the annual columns NaN, and the
    # point-in-time join carries the last 10-K's numbers across it.
    frame = frame.join(extract_annual_fundamentals(facts), how="outer")
    frame = frame.dropna(how="all")
    start, end = link["valid_from"], link["valid_to"]
    inside = np.ones(len(frame), dtype=bool)
    if link["how"] == "chain":
        if pd.notna(end):
            inside &= frame.index <= end
        if pd.notna(start) and link["via"] != "first":
            inside &= frame.index >= start
    frame = frame[inside].sort_index()
    if frame.empty:
        return None, None
    shares, source = fill_share_counts(frame.index, facts, link["cik"], read_cover)
    frame["shares"] = shares.to_numpy()
    frame["shares_source"] = source.to_numpy()

    submissions = link["submissions"]
    frame.insert(0, "ticker", ticker)
    frame.insert(1, "cik", link["cik"])
    frame.insert(2, "name_at_time", [name_at(submissions, d) for d in frame.index])
    frame.insert(3, "filed", frame.index)
    frame["sic"] = extract_sic(submissions)
    frame["valid_from"] = start
    frame["valid_to"] = end
    raw_shares = frame["shares"].dropna()
    return frame.reset_index(drop=True), raw_shares


LINK_REPORT_COLUMNS = ["ticker", "old_cik", "old_name", "new_cik", "new_name",
                       "switch", "via", "share_ratio", "filings_before",
                       "filings_after"]


def _link_report(ticker: str, pieces) -> list:
    """One row per switch in a chain; ``share_ratio`` is last old / first new count."""
    out = []
    for (old, old_frame, old_raw), (new, new_frame, new_raw) in zip(pieces, pieces[1:]):
        ratio = (old_raw.iloc[-1] / new_raw.iloc[0]
                 if len(old_raw) and len(new_raw) else float("nan"))
        out.append({"ticker": ticker,
                    "old_cik": old["cik"], "old_name": old_frame["name_at_time"].iloc[-1],
                    "new_cik": new["cik"], "new_name": new_frame["name_at_time"].iloc[0],
                    "switch": new["valid_from"], "via": new["via"],
                    "share_ratio": ratio, "filings_before": len(old_frame),
                    "filings_after": len(new_frame)})
    return out


def _print_summary(out, tickers, unknown, recycled, no_facts, links, accepted,
                   reorganisations) -> None:
    """The download's verbose report: coverage, the misses, and the chains."""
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
    sources = out["shares_source"].value_counts()
    print("    share counts by source: "
          + ", ".join(f"{name} {int(sources.get(name, 0))}"
                      for name in ("dei_total", "dei_class_sum", "weighted_basic")))

    if not links.empty:
        print(f"    {len(links)} chain link(s) (one ticker, several filers):")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(links.to_string(index=False))
    if accepted:
        print(f"    find_reorganisations accepted {len(accepted)} chain(s): "
              f"{sorted(accepted)}. Check each against the table above and "
              f"promote it into fundamentals.TICKER_CIK_CHAINS.")
    unsettled = reorganisations[~reorganisations["ticker"].isin(list(accepted))] \
        if not reorganisations.empty else reorganisations
    if not unsettled.empty:
        print(f"    {unsettled['ticker'].nunique()} current member(s) whose filer is "
              f"too young for its window and no single predecessor passed; "
              f"settle them in TICKER_CIK_CHAINS:")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(unsettled.to_string(index=False))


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
