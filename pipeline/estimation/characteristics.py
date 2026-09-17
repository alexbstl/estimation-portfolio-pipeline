"""
Characteristic ("small Barra") factor exposures X_t for one training window.

The exposure matrix at a weekly date t is (N, K_char), one row per stock in the
window's universe, with the columns in this fixed order:

    market          1 for every stock
    sector dummies  twelve columns, always: the eleven GICS sectors and
                    "Unknown", which takes any stock whose sector is missing
                    from ``data["constituents"]`` (a historical index member
                    that is no longer listed there). The column set is *fixed*
                    rather than "the sectors present", so K_char is the same
                    number at every date and a factor return means the same
                    thing across dates; a sector with nobody in it on some date
                    simply has an all-zero column, and the regression that
                    estimates the factor returns drops it for that date only
                    (see ``characteristic_panel.py``).
    styles          beta, momentum, reversal, volatility -- in that order, and
                    a spec may drop any of them.

The four styles, all measured on the *full* weekly return history available up
to t (so the first week of a window still has two years of history behind it):

    beta        slope of the stock's weekly return on SPY
                (``data["benchmark_weekly_ret"]["SPY"]``) over the trailing 52
                weeks, shrunk toward 1:
                    beta = (1 - beta_shrink) * b_hat + beta_shrink * 1
                ``beta_shrink = 0.5`` is halfway.
    momentum    cumulative return over weeks t-52 .. t-5 -- twelve months
                skipping the most recent month, the standard momentum
                definition: prod(1 + r) - 1 over those 48 weeks.
    reversal    cumulative return over the last 4 weeks, prod(1 + r) - 1.
    volatility  sample standard deviation of the last 26 weekly returns.

**History requirements.** At each t a stock needs at least 26 of the last 26
weekly returns for ``reversal`` and ``volatility``, and at least 52 of the last
52 for ``beta`` and ``momentum``. A stock short of 26 gets 0 -- the
cross-sectional mean -- for *every* style; one with 26 but not 52 gets 0 for
beta and momentum and real values for reversal and volatility.

**Cross-sectional processing**, applied independently at each t and to each
style column:

1. *Winsorize* at +/- 3 standard deviations: the column is clipped to
   ``mean +/- 3 * std``, both measured over the stocks that have a value.
2. *Standardize*: subtract the winsorized mean, divide by the winsorized
   standard deviation, so the valid stocks have mean 0 and standard deviation 1.
   Stocks without a value are then set to 0, which is that mean.
3. *Orthogonalize* against the sector dummies -- regress the column on the
   sector dummy block (plain OLS across stocks, no weights) and keep the
   residual -- and then against the styles already processed, in the order
   listed above (Gram-Schmidt). Because the sector dummies sum to the market
   column, the residual is orthogonal to the constant too, so a style is
   orthogonal to the market column as well and its cross-sectional mean is
   exactly 0.
4. *Rescale* to unit standard deviation. A pure rescale cannot disturb the
   orthogonality established in step 3, and it restores the "mean 0, standard
   deviation 1" reading that makes a factor return a per-unit-of-exposure
   number.

So a style column ends up with mean 0, standard deviation 1, and exactly zero
inner product with every sector dummy and with every preceding style. The
market and sector columns are left as raw 0/1 indicators.

Two notes on what these functions deliberately do *not* do:

* The weekly history is ``data["weekly_ret"]`` as loaded, not the clipped,
  NaN-filled frame the backtest builds for its windows. Winsorizing the
  cross-section at +/- 3 standard deviations is what protects the styles from a
  bad price print.
* The whole module is plain numpy/pandas functions taking data and dates. The
  factor model in ``factor_models.py`` owns the regression; this file owns the
  exposures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The style factors, in the column order they are built and orthogonalized in.
ALL_STYLES = ["beta", "momentum", "reversal", "volatility"]

# Lookbacks, in weeks.
BETA_WEEKS = 52
VOL_WEEKS = 26
REVERSAL_WEEKS = 4
MOMENTUM_SKIP_WEEKS = 5        # the last month, skipped
MOMENTUM_WEEKS = BETA_WEEKS - MOMENTUM_SKIP_WEEKS + 1   # 48 weeks, t-52 .. t-5

# The label a stock with no sector in ``constituents`` is filed under.
UNKNOWN_SECTOR = "Unknown"

# The sector dummy columns, always all of them and always in this order, so
# K_char does not depend on which names happen to be in the cross-section. The
# eleven GICS sectors as ``constituents`` spells them, plus the Unknown bucket.
GICS_SECTORS = [
    "Communication Services", "Consumer Discretionary", "Consumer Staples",
    "Energy", "Financials", "Health Care", "Industrials",
    "Information Technology", "Materials", "Real Estate", "Utilities",
]
SECTOR_COLUMNS = GICS_SECTORS + [UNKNOWN_SECTOR]

# Floor on the trailing 26-week volatility used for the regression weights
# 1/sigma_i. 0.1% weekly volatility is two orders of magnitude below a normal
# stock's week, so it only ever catches a degenerate series (a name whose
# returns are mostly filled-in zeros) that would otherwise get an enormous
# weight in the cross-sectional regression.
VOL_FLOOR = 1e-3


# ---------------------------------------------------------------------------
# Sector dummies
# ---------------------------------------------------------------------------

def sector_dummies(constituents: pd.DataFrame, universe: list):
    """Sector dummy block for a universe -> ``(names, D)`` with D (N, 12) of 0/1.

    ``constituents`` is the ``ticker`` / ``sector`` frame from the data dict.
    The columns are always ``SECTOR_COLUMNS`` -- the eleven GICS sectors and
    ``Unknown`` -- whatever the universe holds, so the exposure matrix has the
    same width and the same meaning at every date. Stocks missing from
    ``constituents``, or with a null sector, land in ``Unknown``; a sector with
    nobody in this universe gets an all-zero column, which the caller drops
    from the regression for that date (an all-zero column would make X
    singular) but keeps in X.

    A sector name in ``constituents`` that is not one of the eleven is an error
    worth hearing about rather than silently bucketing, so it raises.
    """
    lookup = dict(zip(constituents["ticker"], constituents["sector"]))
    unknown_sectors = {s for s in lookup.values()
                       if not (s is None or pd.isna(s)) and s not in SECTOR_COLUMNS}
    if unknown_sectors:
        raise ValueError(
            f"constituents holds sector(s) {sorted(unknown_sectors)} that are not GICS "
            f"sectors. characteristics.GICS_SECTORS is the fixed column set: {GICS_SECTORS}"
        )

    index = {name: j for j, name in enumerate(SECTOR_COLUMNS)}
    D = np.zeros((len(universe), len(SECTOR_COLUMNS)))
    for i, ticker in enumerate(universe):
        sector = lookup.get(ticker)
        sector = UNKNOWN_SECTOR if sector is None or pd.isna(sector) else sector
        D[i, index[sector]] = 1.0
    return list(SECTOR_COLUMNS), D


# ---------------------------------------------------------------------------
# Raw style values over a block of weekly dates
# ---------------------------------------------------------------------------

def raw_styles(weekly_history: pd.DataFrame, benchmark_weekly: pd.Series,
               dates: pd.Index, styles: list, beta_shrink: float = 0.5):
    """Raw (pre-standardization) style values -> ``{style: (T, N) DataFrame}``.

    ``weekly_history`` is the full weekly return history for the window's
    universe, up to and including the last date in ``dates``; the extra history
    before ``dates[0]`` is the lookback the styles need. ``benchmark_weekly``
    is SPY's weekly return over the same index. Each returned frame is indexed
    by ``dates``; entries a stock does not have enough history for are NaN, and
    the caller turns them into the cross-sectional mean.

    The formulas are in the module docstring. Returns and the benchmark are
    NaN-filled with 0 for the rolling arithmetic, and the *count* of genuinely
    observed weeks is what gates a value, so a filled zero never contributes to
    a value that is kept.
    """
    r = weekly_history.fillna(0.0)
    spy = benchmark_weekly.reindex(weekly_history.index).fillna(0.0)
    observed = weekly_history.notna()
    log_r = np.log1p(r.clip(lower=-0.99))

    # How many of the last 52 / 26 weeks the stock actually traded.
    n_52 = observed.rolling(BETA_WEEKS, min_periods=1).sum()
    n_26 = observed.rolling(VOL_WEEKS, min_periods=1).sum()
    has_52 = n_52 >= BETA_WEEKS
    has_26 = n_26 >= VOL_WEEKS

    out = {}
    if "beta" in styles:
        # b = cov_52(r_i, spy) / var_52(spy), both as moment differences.
        mean_r = r.rolling(BETA_WEEKS).mean()
        mean_s = spy.rolling(BETA_WEEKS).mean()
        mean_rs = r.mul(spy, axis=0).rolling(BETA_WEEKS).mean()
        mean_ss = (spy * spy).rolling(BETA_WEEKS).mean()
        cov = mean_rs.sub(mean_r.mul(mean_s, axis=0))
        var_s = mean_ss - mean_s ** 2
        b_hat = cov.div(var_s.where(var_s > 0), axis=0)
        out["beta"] = ((1.0 - beta_shrink) * b_hat + beta_shrink).where(has_52)

    if "momentum" in styles:
        # prod(1 + r) - 1 over weeks t-52 .. t-5: a 48-week rolling log sum,
        # shifted back by the 5 weeks that are skipped.
        cum = log_r.rolling(MOMENTUM_WEEKS).sum().shift(MOMENTUM_SKIP_WEEKS)
        out["momentum"] = np.expm1(cum).where(has_52)

    if "reversal" in styles:
        out["reversal"] = np.expm1(log_r.rolling(REVERSAL_WEEKS).sum()).where(has_26)

    if "volatility" in styles:
        out["volatility"] = r.rolling(VOL_WEEKS).std(ddof=1).where(has_26)

    return {name: frame.reindex(dates) for name, frame in out.items()}


def trailing_vol(weekly_history: pd.DataFrame, dates: pd.Index) -> np.ndarray:
    """(T, N) trailing 26-week return volatility, for the regression weights.

    Same quantity as the ``volatility`` style before any standardization. A
    stock without 26 observed weeks gets that date's cross-sectional median, and
    every value is floored at ``VOL_FLOOR``.
    """
    r = weekly_history.fillna(0.0)
    observed = weekly_history.notna()
    has_26 = observed.rolling(VOL_WEEKS, min_periods=1).sum() >= VOL_WEEKS
    vol = r.rolling(VOL_WEEKS).std(ddof=1).where(has_26).reindex(dates)
    vol = vol.T.fillna(vol.median(axis=1)).T          # fill a row with its own median
    return np.maximum(vol.fillna(VOL_FLOOR).values, VOL_FLOOR)


# ---------------------------------------------------------------------------
# Cross-sectional standardization and orthogonalization
# ---------------------------------------------------------------------------

def winsorize_and_standardize(x: np.ndarray, n_std: float = 3.0) -> np.ndarray:
    """Clip to ``mean +/- n_std * std``, then rescale to mean 0 / std 1.

    Moments are taken over the finite entries only; NaN entries come back as 0,
    which is the standardized cross-sectional mean. A column with no spread
    comes back all zeros.

    One pass, on the raw moments: a handful of moderate outliers are pulled
    well in, but a single enormous one inflates the standard deviation it is
    measured against and barely moves. That is the intended behaviour -- the
    styles are returns and volatilities, whose cross-section does not produce
    one value a hundred times the spread of the rest -- but it is why this is
    a guard rather than a robust estimator.
    """
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if not valid.any():
        return np.zeros_like(x)

    values = x[valid]
    lo, hi = values.mean() - n_std * values.std(), values.mean() + n_std * values.std()
    clipped = np.clip(values, lo, hi)

    spread = clipped.std()
    out = np.zeros_like(x)
    if spread > 0:
        out[valid] = (clipped - clipped.mean()) / spread
    return out


def orthogonalize(x: np.ndarray, against: np.ndarray) -> np.ndarray:
    """Residual of a plain cross-sectional OLS of ``x`` (N,) on ``against`` (N, m).

    ``against`` may be rank-deficient (the sector dummies plus earlier styles
    are not, but the least-squares solve does not care), so this uses
    ``np.linalg.lstsq``, whose minimum-norm solution gives the same residual
    either way. With no columns to regress on, ``x`` is returned unchanged.
    """
    if against.shape[1] == 0:
        return x
    coef, *_ = np.linalg.lstsq(against, x, rcond=None)
    return x - against @ coef


def process_styles(raw: np.ndarray, sector_block: np.ndarray) -> np.ndarray:
    """Standardize, orthogonalize and rescale one date's raw style block.

    ``raw`` is (N, n_styles) with NaN where a stock lacks the history, and
    ``sector_block`` the (N, S) sector dummies. Steps 1-4 of the module
    docstring, applied column by column in the given order; each column is
    orthogonalized against the sector dummies and against the columns already
    finished, then rescaled to unit standard deviation.
    """
    N, n_styles = raw.shape
    out = np.zeros((N, n_styles))
    for j in range(n_styles):
        x = winsorize_and_standardize(raw[:, j])
        x = orthogonalize(x, np.hstack([sector_block, out[:, :j]]))
        spread = x.std()
        out[:, j] = x / spread if spread > 0 else x
    return out


# ---------------------------------------------------------------------------
# The exposure panel for one window
# ---------------------------------------------------------------------------

def exposure_panel(weekly_history: pd.DataFrame, benchmark_weekly: pd.Series,
                   constituents: pd.DataFrame, universe: list, dates: pd.Index,
                   styles: list, beta_shrink: float = 0.5):
    """Exposures for every weekly date in a window.

    Returns ``(X, names, sector_counts, vol)``:

      X               (T, N, K_char) -- ``X[t]`` is the exposure matrix at
                      ``dates[t]``, columns ``[market | sectors | styles]``
      names           the K_char column names
      sector_counts   (12,) number of stocks in each sector column, the ``n_s``
                      of the identification constraint. A sector with nobody in
                      this universe counts 0; its column is all-zero, and the
                      caller leaves it out of the regression.
      vol             (T, N) trailing 26-week volatility, for the 1/sigma
                      regression weights

    ``weekly_history`` must cover ``dates`` plus at least 52 weeks before them.
    """
    sector_names, D = sector_dummies(constituents, universe)
    N, S = D.shape
    T = len(dates)

    raw = raw_styles(weekly_history, benchmark_weekly, dates, styles,
                     beta_shrink=beta_shrink)
    # Keep the caller's order, not the dict's.
    style_names = [s for s in styles if s in raw]

    K_char = 1 + S + len(style_names)
    X = np.zeros((T, N, K_char))
    X[:, :, 0] = 1.0                      # market
    X[:, :, 1:1 + S] = D                  # sectors, constant over the window

    raw_block = np.stack([raw[s].values for s in style_names], axis=-1) \
        if style_names else np.zeros((T, N, 0))
    for t in range(T):
        X[t, :, 1 + S:] = process_styles(raw_block[t], D)

    names = ["market"] + [f"sector_{s}" for s in sector_names] + style_names
    return X, names, D.sum(axis=0), trailing_vol(weekly_history, dates)
