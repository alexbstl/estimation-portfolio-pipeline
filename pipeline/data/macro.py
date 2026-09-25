"""Macro time series from FRED."""
import time
import warnings

import pandas as pd
import requests
from tqdm import tqdm

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
MAX_ATTEMPTS = 3
RETRY_BACKOFF = 0.5  # seconds; multiplied by attempt number

# Business days between a FRED observation's date and the day it can be read.
#
# FRED dates each value by the day it describes, not the day it was published.
# The daily market series below are posted the NEXT business day (the H.15
# yields after 4:15pm ET, the Cboe closes and the ICE BofA spreads a day
# later), so a decision at Friday's close may use Thursday's observation from
# this source and not Friday's (audit R04). Holidays are approximated by the
# weekday calendar.
#
# Only series whose release is known to be next-day are listed. Everything
# else, in particular the weekly and monthly releases (jobless and continued
# claims, the Fed balance sheet, CPI) and the weekly H.10 FX / EIA energy
# prints, needs a release calendar, which is NOT implemented:
# ``available_macro`` refuses them rather than guess.
AVAILABILITY_LAG_DAYS = {
    # H.15 rates and what FRED derives from them
    "treasury_10y": 1, "treasury_2y": 1, "treasury_30y": 1, "treasury_3m": 1,
    "treasury_5y": 1, "treasury_1y": 1, "tips_10y": 1, "tips_5y": 1,
    "fed_funds": 1, "inflation_breakeven": 1, "fwd_inflation_5y5y": 1,
    "term_spread_10y2y": 1, "term_spread_10y3m": 1,
    # ICE BofA option-adjusted spreads
    "hy_oas": 1, "bbb_spread": 1, "ig_oas": 1, "bb_oas": 1, "ccc_oas": 1,
    # Cboe volatility indices
    "vix": 1, "vxn": 1, "rvx": 1, "vix3m": 1, "gvz": 1, "ovx": 1,
    # NY Fed reference rate
    "sofr": 1,
}


class MacroAvailabilityWarning(UserWarning):
    """A consumer reads macro data whose publication timing is not modelled."""


def available_macro(macro: pd.DataFrame, columns, lag: bool = True) -> pd.DataFrame:
    """``macro[columns]`` re-dated to when each value could first be read.

    Each column's index moves forward by its ``AVAILABILITY_LAG_DAYS`` business
    days, so ``.loc[:date]`` on the result holds exactly what had been
    published by ``date``. This is the one place the lag is applied; every
    risk-model reader of FRED data goes through it. ``lag=False`` returns the
    columns on their observation dates, the behaviour before 2026-09-24, kept
    so the effect of the lag can be measured (``data.availability_lag``).

    Raises for a column with no recorded lag: its release timing is unknown
    here, and a silent zero lag would be exactly the leak this exists to stop.
    """
    columns = list(columns)
    missing = [c for c in columns if c not in macro.columns]
    if missing:
        raise KeyError(f"macro data has no column(s) {missing}")
    if not lag:
        return macro[columns]
    unknown = [c for c in columns if c not in AVAILABILITY_LAG_DAYS]
    if unknown:
        raise ValueError(
            f"No publication lag is recorded for {unknown} "
            f"(pipeline.data.macro.AVAILABILITY_LAG_DAYS). Weekly and monthly "
            f"releases need a release calendar, which is not implemented; add "
            f"a lag only for a series whose release is known to be next-day.")
    out = {}
    for col in columns:
        series = macro[col].dropna()
        series.index = series.index + pd.offsets.BDay(AVAILABILITY_LAG_DAYS[col])
        # A weekend observation and the Friday before it land on one day.
        out[col] = series.groupby(level=0).last()
    return pd.DataFrame(out)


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
