"""Macro time series from FRED, and when each value could first be read.

FRED dates a value by the period it describes, not the day it was published,
so a reader that slices ``macro.loc[:date]`` sees values that were not yet
public at ``date`` (audit finding 6 and R04). ``RELEASE_RULES`` says, series by
series, on which day an observation first becomes readable, and
``available_macro`` re-dates the columns to those days. Every reader of the
macro panel goes through it: the risk model's VIX scaling and ``rate_beta``,
sector stress on D, the ``macro`` factor covariance, the walk-forward's return
estimators (``macro_kalman``, ``conditional_premia``) and dynamic risk
aversion, and the evaluation's risk-free rate.

Conventions, and what is *not* modelled
---------------------------------------
* A value released on day R is usable at R's close. Several releases come out
  after 4pm ET (H.15, H.10, H.4.1), so on a daily reader this is early by
  hours; at the weekly (Friday close) decisions every live spec makes, the
  weekly rules below are unaffected and the daily ones already sit a day back.
* Release days are rolled forward over US federal holidays (the Fed, DOL, EIA
  and FRED do not publish on them). A release that is moved *earlier* for a
  holiday (claims before Thanksgiving) is taken on its usual day: late, never
  early.
* **Revisions are not modelled.** The panel holds FRED's *current* vintage of
  every observation. Claims and CPI are revised after first release, so the
  values read are today's numbers on the day the first print came out, not the
  first print. Fixing that needs the historical vintages from ALFRED, which
  the pipeline does not download.

How the rules were checked (2026-09-30, against ALFRED, FRED's vintage
archive: the last observation FRED held on a given date). Claims (65 dates
each, 2012-2026, holiday weeks and both government shutdowns included) and the
H.4.1 balance sheet (42 dates): never early once ``RELEASE_OUTAGES`` holds back
the 2025-shutdown backlog; claims are at most a week late, H.4.1 exact. EIA
oil, H.10 FX and the daily series were spot-checked on the September 2026
releases only (ALFRED refused further requests). CPI's lag is set from the
published shutdown-delayed release dates, not from ALFRED. The rule types are
tested on synthetic dates in ``tests/test_data.py::TestReleaseRules``.
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar
from tqdm import tqdm

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
MAX_ATTEMPTS = 3
RETRY_BACKOFF = 0.5  # seconds; multiplied by attempt number

# US federal holidays, observed dates, far enough either side of any panel.
FEDERAL_HOLIDAYS = USFederalHolidayCalendar().holidays("1990-01-01", "2040-12-31")
_HOLIDAYS = FEDERAL_HOLIDAYS.values.astype("datetime64[D]")


def _business_days_after(dates: pd.DatetimeIndex, n: int) -> pd.DatetimeIndex:
    """``n`` federal business days after each date (a weekend or holiday date
    counts from the business day before it, as ``BDay`` does)."""
    days = np.busday_offset(dates.values.astype("datetime64[D]"), n,
                            roll="backward", holidays=_HOLIDAYS)
    return pd.DatetimeIndex(days)


def _on_or_after_business_day(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Each date, or the next federal business day if it is not one."""
    days = np.busday_offset(dates.values.astype("datetime64[D]"), 0,
                            roll="forward", holidays=_HOLIDAYS)
    return pd.DatetimeIndex(days)


@dataclass(frozen=True)
class NextBusinessDay:
    """A daily series FRED posts ``days`` business days after the day it describes."""
    days: int = 1

    def first_available(self, obs: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return _business_days_after(obs, self.days)


@dataclass(frozen=True)
class WeeklyRelease:
    """Published once a week on ``weekday`` (0 = Monday), covering every
    observation dated at least ``lag_days`` calendar days before that day.

    An observation is readable on the first release day on or after
    ``obs + lag_days``, rolled forward over a federal holiday.
    """
    weekday: int
    lag_days: int

    def first_available(self, obs: pd.DatetimeIndex) -> pd.DatetimeIndex:
        earliest = obs + pd.Timedelta(days=self.lag_days)
        wait = (self.weekday - earliest.weekday) % 7
        return _on_or_after_business_day(earliest + pd.to_timedelta(wait, unit="D"))


@dataclass(frozen=True)
class MonthlyRelease:
    """A monthly figure (dated the 1st of its month) readable ``business_days``
    business days after its month ends: a fixed lag chosen never to be early."""
    business_days: int

    def first_available(self, obs: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return _business_days_after(obs + pd.offsets.MonthEnd(0), self.business_days)


MONDAY, WEDNESDAY, THURSDAY = 0, 2, 3
NEXT_DAY = NextBusinessDay(1)

# Observation date -> first day the value can be read, per macro column.
# A column not listed here is refused by ``available_macro``: a silent zero lag
# would be exactly the leak this table exists to stop.
RELEASE_RULES = {
    # Daily market series, posted the next business day: H.15 rates and what
    # FRED derives from them (after 4:15pm ET), the ICE BofA spreads and the
    # Cboe closes (a day later), SOFR and the NY Fed's reverse repo (next
    # morning / same afternoon; FRED has them the next day).
    **{col: NEXT_DAY for col in (
        "treasury_10y", "treasury_2y", "treasury_30y", "treasury_3m",
        "treasury_5y", "treasury_1y", "tips_10y", "tips_5y", "fed_funds",
        "inflation_breakeven", "fwd_inflation_5y5y",
        "term_spread_10y2y", "term_spread_10y3m",
        "hy_oas", "bbb_spread", "ig_oas", "bb_oas", "ccc_oas",
        "vix", "vxn", "rvx", "vix3m", "gvz", "ovx",
        "sofr", "reverse_repo")},
    # EIA spot prices (WTI, Henry Hub): daily values, released weekly on
    # Wednesday through the Tuesday before.
    "wti_oil": WeeklyRelease(WEDNESDAY, lag_days=1),
    "natgas": WeeklyRelease(WEDNESDAY, lag_days=1),
    # Fed H.10 exchange rates and the broad dollar index: daily values,
    # released Monday afternoon through the Friday before.
    "usd_index": WeeklyRelease(MONDAY, lag_days=3),
    "jpyusd": WeeklyRelease(MONDAY, lag_days=3),
    "usdeur": WeeklyRelease(MONDAY, lag_days=3),
    # Fed H.4.1: the balance sheet as of Wednesday, released Thursday (4:30pm).
    "fed_balance_sheet": WeeklyRelease(THURSDAY, lag_days=1),
    # DOL weekly claims, Thursday 8:30am. Initial claims are for the week
    # ending the previous Saturday (dated that Saturday, 5 days before);
    # continued claims lag a week more (the Saturday 12 days before).
    "jobless_claims": WeeklyRelease(THURSDAY, lag_days=5),
    "continued_claims": WeeklyRelease(THURSDAY, lag_days=12),
    # CPI: normally 9-13 business days after the month ends (around the
    # 10th-15th). 23 is the latest first print since 2010 with a margin: the
    # 2013 shutdown pushed September's to October 30 (22 business days), the
    # 2025 one September's to October 24 (18). Never early; usually ~2 weeks
    # late. Not in the alpha whitelist; the ``macro`` factor covariance reads it.
    "cpi": MonthlyRelease(business_days=23),
}


# Releases that did not happen on schedule, which no calendar rule can know:
# (column, first observation, last observation, first day readable, why).
# Observations in the range are readable no earlier than the given day.
RELEASE_OUTAGES = [
    # The October-November 2025 government shutdown stopped the DOL claims
    # releases. ALFRED shows FRED still ending at 2025-09-20 (initial) and
    # 2025-09-13 (continued) on 2025-10-31, and caught up by 2025-12-15, the
    # first later date checked; that date is used, so the backlog is late
    # rather than early. (The 2013 shutdown did not interrupt claims.)
    ("jobless_claims", "2025-09-21", "2025-11-29", "2025-12-15", "2025 shutdown"),
    ("continued_claims", "2025-09-14", "2025-11-22", "2025-12-15", "2025 shutdown"),
]


def first_available(column: str, obs: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The day each observation of ``column`` could first be read: its release
    rule, pushed back by any ``RELEASE_OUTAGES`` entry that covers it."""
    days = pd.Series(RELEASE_RULES[column].first_available(obs), index=obs)
    for col, start, end, readable, _why in RELEASE_OUTAGES:
        if col == column:
            inside = (obs >= start) & (obs <= end)
            days[inside] = days[inside].clip(lower=pd.Timestamp(readable))
    return pd.DatetimeIndex(days.to_numpy())


def available_macro(macro: pd.DataFrame, columns, lag: bool = True) -> pd.DataFrame:
    """``macro[columns]`` re-dated to when each value could first be read.

    Each column's observations move to their ``RELEASE_RULES`` release day, so
    ``.loc[:date]`` on the result holds exactly what had been published by
    ``date``. When several observations are released on one day (a week of
    daily H.10 rates on Monday, a weekend and the Friday before it) the latest
    of them is the value that day. This is the one place release timing is
    applied. ``lag=False`` returns the columns on their observation dates, the
    behaviour before 2026-09-24, kept so the effect can be measured
    (``data.availability_lag``).

    Raises for a column with no release rule rather than guess one.
    """
    columns = list(columns)
    missing = [c for c in columns if c not in macro.columns]
    if missing:
        raise KeyError(f"macro data has no column(s) {missing}")
    if not lag:
        return macro[columns]
    unknown = [c for c in columns if c not in RELEASE_RULES]
    if unknown:
        raise ValueError(
            f"No release rule is recorded for {unknown} "
            f"(pipeline.data.macro.RELEASE_RULES). Add one — the day the "
            f"series is published relative to the day it describes — before "
            f"reading it.")
    out = {}
    for col in columns:
        series = pd.to_numeric(macro[col], errors="coerce").dropna()
        series.index = first_available(col, series.index)
        out[col] = series.groupby(level=0).last()
    return pd.DataFrame(out, columns=columns)


def _fetch_observations(series_id, start, api_key, timeout):
    """Fetch one FRED series' observations, retrying transient failures.

    Retries on HTTP errors, connection errors, and empty/malformed
    responses (including a JSON ``error_message``). Returns ``[]`` and warns
    if every attempt fails.
    """
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start,
        "sort_order": "asc",
    }
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(FRED_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("error_message"):
                raise ValueError(payload["error_message"])
            obs = payload.get("observations", [])
            if not obs:
                raise ValueError("empty response (no observations)")
            return obs
        except (requests.RequestException, ValueError) as e:
            last_error = e
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)
    warnings.warn(
        f"FRED series {series_id!r} returned no observations after "
        f"{MAX_ATTEMPTS} attempts ({last_error}); leaving it empty."
    )
    return []


def macro_health(macro: pd.DataFrame, stale_after_days: int = 90) -> pd.DataFrame:
    """Per-column health of a macro frame.

    Columns: ``last_obs``, ``n_obs``, ``all_null``, ``stale``. ``stale``
    compares each column's last non-null date to the *frame's* own last
    date (not wall-clock time), so this works the same on a fresh download
    or a frame reloaded from disk.
    """
    cols = ["last_obs", "n_obs", "all_null", "stale"]
    if macro.empty:
        return pd.DataFrame(columns=cols)
    frame_end = macro.index.max()
    rows = {}
    for col in macro.columns:
        s = macro[col].dropna()
        n_obs = len(s)
        all_null = n_obs == 0
        last_obs = s.index.max() if n_obs else pd.NaT
        stale = (not all_null) and (frame_end - last_obs).days > stale_after_days
        rows[col] = {"last_obs": last_obs, "n_obs": n_obs,
                     "all_null": all_null, "stale": stale}
    return pd.DataFrame.from_dict(rows, orient="index")[cols]


def download_macro(series_dict, start, api_key, timeout=30, stale_after_days=90):
    """Download FRED series, retrying transient failures per-series.

    Never aborts the whole download for one bad series: a series that still
    has no observations after retries is warned about and left as an
    all-null column. After assembling the frame, warns about any all-null
    or stale (older than ``stale_after_days``) column. Returns the frame
    regardless — callers decide what to do about flagged columns.

    Raises at once, before any request, when ``api_key`` is empty: every
    series would otherwise fail and be warned about one by one.
    """
    if not api_key:
        raise RuntimeError(
            "No FRED API key: set the FRED_API_KEY environment variable to download "
            "macro data (a free key from https://fred.stlouisfed.org). The cached "
            "output/data/macro.parquet loads without one.")
    frames = {}
    for series_id, name in tqdm(series_dict.items(), desc="Fetching macro"):
        obs = _fetch_observations(series_id, start, api_key, timeout)
        s = pd.Series(
            {o["date"]: float(o["value"]) for o in obs if o["value"] != "."},
            name=name, dtype=float,
        )
        s.index = pd.to_datetime(s.index)
        frames[name] = s
        time.sleep(0.1)

    macro = pd.DataFrame(frames).sort_index().astype(float)

    health = macro_health(macro, stale_after_days)
    for name, row in health.iterrows():
        if row["all_null"]:
            warnings.warn(f"Macro series {name!r} has no observations (all null).")
        elif row["stale"]:
            warnings.warn(
                f"Macro series {name!r} is stale: last observation "
                f"{row['last_obs'].date()} is more than {stale_after_days} days "
                f"before the frame's latest date ({macro.index.max().date()})."
            )
    return macro
