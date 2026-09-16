"""Returns computation and the clean-universe filter."""
import numpy as np


def compute_returns(prices):
    """Daily and weekly (W-FRI, last observation) simple returns from prices."""
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


def _missing_fraction_in_span(prices):
    """Fraction of missing daily prices inside each ticker's own listed span.

    The span runs from a ticker's first valid price to its last, so internal
    gaps (halts, stale vendor data) count as missing while the rows before a
    ticker listed or after it delisted do not. Columns with no prices at all
    score 1.0.
    """
    observed = prices.notna().values
    n_obs = observed.sum(axis=0)
    n_rows = observed.shape[0]
    first = observed.argmax(axis=0)
    last = n_rows - 1 - observed[::-1].argmax(axis=0)
    span = np.where(n_obs > 0, last - first + 1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(span > 0, 1.0 - n_obs / np.maximum(span, 1), 1.0)
    return prices.columns, frac


def get_clean_universe(prices, weekly_ret, min_weeks, max_missing, min_price=1.0):
    """Tickers with enough weekly history, few gaps, and a high enough price.

    Three filters, all of which a ticker must pass:

    * ``min_weeks`` — at least this many non-NaN weekly returns (not
      necessarily contiguous).
    * ``max_missing`` — at most this fraction of missing daily prices,
      measured **within the ticker's own first-to-last valid price span**
      rather than over the full price index. The superset universe holds
      names that listed after ``start_date`` or delisted before the end; over
      the full history a 2018 IPO looks ~50% missing and would be dropped for
      no good reason. Measuring inside the listed span keeps internal gaps
      (trading halts, stale vendor rows) as missing while ignoring the
      not-yet-listed and post-delisting stretches.
    * ``min_price`` — median price (over non-NaN prices only, so late entrants
      aren't penalised) at or above the threshold.
    """
    # Require at least min_weeks of non-NaN weekly returns (not necessarily contiguous)
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    universe = valid_history
    # Gap filter: missing prices inside the ticker's listed span
    if max_missing is not None and max_missing < 1.0:
        cols, frac = _missing_fraction_in_span(prices)
        few_gaps = cols[frac <= max_missing]
        universe = universe.intersection(few_gaps)
    # Penny stock filter: exclude tickers with median price below threshold
    # (median over non-NaN prices only, so late entrants aren't penalized)
    if min_price > 0:
        median_prices = prices.median()
        above_min = median_prices[median_prices >= min_price].index
        universe = universe.intersection(above_min)
    return universe.sort_values()
