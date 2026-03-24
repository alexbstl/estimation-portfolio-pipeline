"""
Data transforms: return computation, universe cleaning, constituent masking.

These are source-agnostic functions that work on any prices/returns DataFrames.
"""
import warnings

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame):
    """Compute daily and weekly returns from price data.

    Returns (daily_ret, weekly_ret) DataFrames.
    """
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


def get_clean_universe(
    prices: pd.DataFrame,
    weekly_ret: pd.DataFrame,
    min_weeks: int = 156,
    max_missing: float = 0.20,
    min_price: float = 1.0,
) -> pd.Index:
    """Filter tickers to a clean universe.

    Criteria:
      - At least min_weeks of weekly return history
      - At most max_missing fraction of missing prices
      - Median price >= min_price (penny stock filter)
    """
    missing = prices.isna().mean()
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    clean_missing = missing[missing <= max_missing].index
    universe = valid_history.intersection(clean_missing)

    if min_price > 0:
        median_prices = prices.median()
        above_min = median_prices[median_prices >= min_price].index
        universe = universe.intersection(above_min)

    return universe.sort_values()


_stale_snapshot_warned: set = set()


def get_constituent_mask(
    date,
    universe: pd.Index,
    hist_constituents: pd.DataFrame,
    max_snapshot_age_days: int = 90,
    stale_action: str = "warn",
) -> np.ndarray:
    """Return boolean mask: True for tickers in S&P 500 at `date`.

    Finds the most recent snapshot date <= `date` and checks membership.
    """
    if hist_constituents is None:
        return np.ones(len(universe), dtype=bool)

    snap_dates = hist_constituents["date"].unique()
    valid = snap_dates[snap_dates <= date]
    if len(valid) == 0:
        return np.ones(len(universe), dtype=bool)

    nearest = valid.max()
    age_days = (pd.Timestamp(date) - pd.Timestamp(nearest)).days

    if age_days > max_snapshot_age_days:
        if stale_action == "fallback":
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Falling back to all-True mask.")
            return np.ones(len(universe), dtype=bool)
        else:
            if nearest not in _stale_snapshot_warned:
                _stale_snapshot_warned.add(nearest)
                warnings.warn(
                    f"Nearest constituent snapshot for {date} is {age_days}d old "
                    f"({nearest}), exceeds {max_snapshot_age_days}d. "
                    f"Using stale snapshot — consider updating historical data.")

    members = set(hist_constituents.loc[hist_constituents["date"] == nearest, "ticker"])
    return np.array([t in members for t in universe], dtype=bool)
