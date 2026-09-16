"""Returns computation and the clean-universe filter."""


def compute_returns(prices):
    """Daily and weekly (W-FRI, last observation) simple returns from prices."""
    daily = prices.pct_change().dropna(how="all")
    weekly = prices.resample("W-FRI").last().pct_change().dropna(how="all")
    return daily, weekly


def get_clean_universe(prices, weekly_ret, min_weeks, max_missing, min_price=1.0):
    """Tickers with enough weekly history and a high enough median price.

    ``max_missing`` is accepted for call-site compatibility but is currently
    unused: the ``min_weeks`` count already bounds how much data may be missing.
    """
    # Require at least min_weeks of non-NaN weekly returns (not necessarily contiguous)
    valid_history = weekly_ret.count()[weekly_ret.count() >= min_weeks].index
    universe = valid_history
    # Penny stock filter: exclude tickers with median price below threshold
    # (median over non-NaN prices only, so late entrants aren't penalized)
    if min_price > 0:
        median_prices = prices.median()
        above_min = median_prices[median_prices >= min_price].index
        universe = universe.intersection(above_min)
    return universe.sort_values()
