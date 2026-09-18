"""
One weekly date's characteristic exposures, factor returns and residuals.

``CharacteristicFactorModel`` used to rebuild all of this for every week of
every training window: with a 104-week window and a rebalance every one or two
weeks, each week of history was recomputed some fifty times, identically. But
none of it depends on the window — the exposures at a date, the cross-sectional
regression on them, and that week's daily regressions are functions of the date
alone. This module computes them once per date; the model stacks the cached
pieces into a window (``factor_models.CharacteristicFactorModel.fit``).

**The cross-section.** A date's panel is estimated on every index member at that
date with a return that week, not on the window's active sub-universe. Both
halves of that rule are functions of the date alone — point-in-time membership
(``get_constituent_mask``, the same call the backtest makes) and a non-null
return — which is what makes the panel window-independent: a single ``f_t`` per
date instead of one per (date, window) pair. What it drops relative to the
window's actives is only the window's own eligibility rule, that a name have
data for at least half of *these* 104 weeks, so the cross-section is larger
(roughly 500 names against 460) and the factor returns no longer move when a
*portfolio's* eligibility rule does. A name the window holds but that date's
cross-section does not have gets an all-zero exposure row and a zero residual
when the window is assembled.

Membership is not a formality here. The return panel keeps every ticker it has
ever downloaded, and a symbol reused by a later listing leaves a price series
that jumps between two different instruments — TIE's 2016 prices alternate
between $2 and $11,700. Those names are long gone from the index, so the
membership test removes them; without it they enter the standardization of
every style column and the regression fits them residuals of several thousand
per cent.

**Returns are clipped** to +/- ``max_return``, the same clip
``run_walk_forward`` applies to the panel it hands the estimators
(``DataSpec.max_weekly_return``, 1.0 = +/-100%). The raw parquet holds a
few hundred-fold "returns" from penny-stock price artefacts, and one of them in
the response of a cross-sectional regression would move every factor return
that week. The styles are protected differently, by winsorizing each
cross-section at +/- 3 standard deviations (see ``characteristics.py``).

**Identification.** The market column is the sum of the twelve sector dummies,
so the regression needs the constraint ``sum_s n_s f_s = 0`` to be identified
(``restriction_matrix``, below). Sectors with nobody in them on a date
would break it (``n_s = 0`` in a denominator) and would make X singular, so
those columns are dropped from *that date's* regression and their factor
returns are reported as exactly 0. X keeps all seventeen columns either way, so
K_char is the same number at every date.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import get_constituent_mask
from .characteristics import (
    ALL_STYLES, BETA_WEEKS, MOMENTUM_SKIP_WEEKS, exposure_panel,
)

# Default clip on any return entering the regression, matching
# ``DataSpec.max_weekly_return``. The backtest passes its own value through the
# data dict (``run_walk_forward``); this is what a direct caller gets.
MAX_RETURN = 1.0

# Weeks of history a date needs behind it for the styles: 52 for beta and the
# rolling counts, plus the 5 momentum skips back to week t-52, plus the date.
LOOKBACK_WEEKS = BETA_WEEKS + MOMENTUM_SKIP_WEEKS + 1

# Bumped whenever ``DatePanel`` gains or loses a field, so that a cache written
# by an older version is re-computed rather than read back a field short. The 2
# is ``weights``, which arrived with ``cross_section_factor_returns``.
PANEL_VERSION = 2


@dataclass
class DatePanel:
    """Everything the characteristic model needs at one weekly date.

    ``X``, ``f`` and ``f_daily`` share the same K_char column labels; ``X``,
    ``e``, ``weights`` and ``e_daily`` share the same ``tickers``.
    """
    date: pd.Timestamp
    tickers: list                # the valid cross-section at this date, N_t names
    X: pd.DataFrame              # (N_t, K_char) exposures, indexed by ticker
    weights: pd.Series           # (N_t,) regression weights 1 / sigma_i, by ticker
    f: pd.Series                 # (K_char,) weekly factor returns
    e: pd.Series                 # (N_t,) weekly residuals, indexed by ticker
    f_daily: pd.DataFrame        # (n_days, K_char) factor returns, one row per trading day
    e_daily: pd.DataFrame        # (n_days, N_t) daily residuals
    r2: float                    # share of the week's cross-sectional variation explained


# ---------------------------------------------------------------------------
# The cross-section, and the cache key it belongs to
# ---------------------------------------------------------------------------

def valid_cross_section(weekly_ret: pd.DataFrame, date, hist_constituents=None) -> list:
    """Index members at ``date`` with a return that week, in the panel's column order.

    ``hist_constituents`` is the point-in-time membership table from the data
    dict; None (no history, as in the tests) means every column is a member,
    which is what ``get_constituent_mask`` returns for it.
    """
    row = weekly_ret.loc[date]
    members = get_constituent_mask(date, row.index, hist_constituents)
    return list(row.index[row.notna().to_numpy() & members])


def _digest(*parts) -> str:
    """Short, process-stable hash of a list of strings (``hash()`` is not)."""
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def sector_digest(constituents: pd.DataFrame) -> str:
    """Hash of the ticker -> sector mapping, so a re-download re-keys the cache."""
    pairs = sorted(f"{t}:{s}" for t, s in zip(constituents["ticker"],
                                              constituents["sector"]))
    return _digest(*pairs)


def panel_cache_key(date, tickers, styles, beta_shrink, max_return,
                    sectors: str) -> tuple:
    """Cache key for one date's panel — every part stable across processes.

    ``"characteristic"`` also names the subdirectory the entry is filed under
    (see ``pipeline/cache.py``), so the panels can be dropped on their own.
    Everything the panel depends on is in the key: the date, the cross-section
    it was estimated on, the style configuration, the return clip, and the
    sector mapping — plus ``PANEL_VERSION``, so that entries written before a
    field was added to ``DatePanel`` are recomputed instead of loaded short.
    """
    return ("characteristic", f"panel{PANEL_VERSION}", str(date), _digest(*tickers),
            _digest(*styles, beta_shrink, max_return), sectors)


# ---------------------------------------------------------------------------
# The panel itself
# ---------------------------------------------------------------------------

def compute_panel(date, weekly_ret: pd.DataFrame, daily_ret: pd.DataFrame,
                  benchmark_weekly: pd.Series, constituents: pd.DataFrame,
                  hist_constituents=None, styles: list = ALL_STYLES,
                  beta_shrink: float = 0.5,
                  max_return: float = MAX_RETURN) -> DatePanel:
    """Exposures, factor returns and residuals at one weekly date.

    ``weekly_ret`` and ``daily_ret`` are the *full* panels (the clean universe's
    columns, raw and NaN-bearing) and ``hist_constituents`` the point-in-time
    membership table; ``date`` must be one of ``weekly_ret``'s dates. The
    trading days of the week are those in ``daily_ret`` after the previous
    weekly date and up to and including ``date`` — the W-FRI week ``date``
    closes.
    """
    tickers = valid_cross_section(weekly_ret, date, hist_constituents)
    history = weekly_ret.loc[:date, tickers].iloc[-LOOKBACK_WEEKS:]
    X3, names, sector_counts, vol = exposure_panel(
        history, benchmark_weekly, constituents, tickers, pd.Index([date]),
        styles=styles, beta_shrink=beta_shrink,
    )
    X, weights = X3[0], 1.0 / vol[0]                    # (N_t, K_char), (N_t,)

    solver, kept = _date_solver(X, weights, sector_counts)

    y = weekly_ret.loc[date, tickers].to_numpy(dtype=float)
    y = np.clip(y, -max_return, max_return)
    f = np.zeros(len(names))
    f[kept] = solver @ y
    e = y - X @ f

    days = _week_days(daily_ret.index, weekly_ret.index, date)
    R_daily = daily_ret.reindex(index=days, columns=tickers).fillna(0.0).to_numpy()
    R_daily = np.clip(R_daily, -max_return, max_return)
    f_daily = np.zeros((len(days), len(names)))
    f_daily[:, kept] = R_daily @ solver.T
    e_daily = R_daily - f_daily @ X.T

    total = float(y @ y)
    return DatePanel(
        date=date, tickers=tickers,
        X=pd.DataFrame(X, index=tickers, columns=names),
        weights=pd.Series(weights, index=tickers),
        f=pd.Series(f, index=names),
        e=pd.Series(e, index=tickers),
        f_daily=pd.DataFrame(f_daily, index=days, columns=names),
        e_daily=pd.DataFrame(e_daily, index=days, columns=tickers),
        r2=1.0 - float(e @ e) / total if total > 0 else np.nan,
    )


def _date_solver(X: np.ndarray, weights: np.ndarray, sector_counts: np.ndarray):
    """``(M, kept)``: the constrained WLS solver ``f_kept = M r`` and its columns.

    ``kept`` indexes the columns of X the regression actually runs on — the
    market column, the sector columns with at least one member at this date,
    and the styles. The columns left out are all-zero, so the fit they would
    contribute to is unchanged and their factor returns are 0.
    """
    S = len(sector_counts)
    present = np.flatnonzero(sector_counts > 0)
    kept = np.concatenate([[0], 1 + present, np.arange(1 + S, X.shape[1])]).astype(int)
    R = restriction_matrix(sector_counts[present], len(kept), len(present))
    return constrained_wls_solver(X[:, kept], weights, R), kept


def cross_section_factor_returns(panel: DatePanel, returns: pd.Series,
                                 max_return: float = MAX_RETURN) -> np.ndarray:
    """(K_char,) factor returns for *another* week's returns on this date's exposures.

    ``compute_panel``'s own regression run again with a different response: the
    same exposures X, the same 1/sigma weights, the same sector constraint,
    applied to ``returns``. It is the weekly twin of ``f_daily``, which is that
    same solver applied to each day of the week, and it is what the risk
    diagnostics need in order to score the F estimated at this date against the
    week that followed it — the factor returns the model *itself* would have
    reported for that week with today's exposures held fixed, not a projection
    ``r @ X`` (whose market column, being all ones, would be the sum of several
    hundred stock returns).

    Only this date's cross-section is regressed, and within it only the names
    with a finite return in ``returns`` — the same rule ``valid_cross_section``
    applies when the panel is built, so a name that has since left the index, or
    simply has no return that week, is not in the regression. Dropping names
    re-counts the sectors, so the constraint ``sum_s n_s f_s = 0`` and the set
    of columns the regression runs on are re-derived here rather than reused
    from the date itself: a sector left empty gets a factor return of exactly 0,
    as it does at a date that never had one. Returns are clipped like the
    panel's own response.

    A cross-section too small to identify K_char coefficients returns all zeros
    rather than a number read off a ridge; with a real universe of several
    hundred names against seventeen columns it cannot happen.
    """
    names = list(panel.X.columns)
    f = np.zeros(len(names))

    y = returns.reindex(panel.tickers).to_numpy(dtype=float)
    ok = np.isfinite(y)
    if int(ok.sum()) <= len(names):
        return f

    X = panel.X.to_numpy(dtype=float)[ok]
    weights = panel.weights.to_numpy(dtype=float)[ok]
    n_sectors = sum(name.startswith("sector_") for name in names)
    solver, kept = _date_solver(X, weights, X[:, 1:1 + n_sectors].sum(axis=0))
    f[kept] = solver @ np.clip(y[ok], -max_return, max_return)
    return f


def _week_days(daily_index: pd.DatetimeIndex, weekly_index: pd.DatetimeIndex,
               date) -> pd.DatetimeIndex:
    """Trading days belonging to the week that ``date`` closes.

    Everything after the previous weekly date, up to and including ``date``.
    At the very start of the panel there is no previous weekly date, and the
    week is every day up to ``date``.
    """
    loc = weekly_index.get_loc(date)
    after = weekly_index[loc - 1] if loc > 0 else None
    mask = daily_index <= date
    if after is not None:
        mask &= daily_index > after
    return daily_index[mask]


# ---------------------------------------------------------------------------
# The constrained weighted cross-sectional regression
# ---------------------------------------------------------------------------

def restriction_matrix(sector_counts: np.ndarray, K_char: int, S: int) -> np.ndarray:
    """(K_char, K_char - 1) matrix imposing ``sum_s n_s f_s = 0`` by substitution.

    The market column is the sum of the sector dummies, so X has exactly one
    redundant column and the cross-sectional regression is not identified
    without a constraint. The standard one is that the sector factor returns,
    weighted by the number of stocks in each sector, sum to zero: the market
    factor then carries the universe's average return and a sector factor is a
    deviation from it.

    The constraint is imposed by substitution rather than with a Lagrangian.
    Write the last sector's factor return in terms of the others,

        f_S = -(1 / n_S) * sum_{s < S} n_s f_s,

    so the full coefficient vector is ``f = R g`` for the free parameters
    ``g = (market, sectors 1..S-1, styles)``. ``R`` is the identity on every
    free coefficient, with one extra row -- the one for sector S -- holding
    ``-n_s / n_S``. Regressing on ``X R`` and mapping back with ``R`` then gives
    the constrained fit, and since ``X`` has rank ``K_char - 1`` and ``X R`` has
    ``K_char - 1`` independent columns, the two span the same space: the
    residual is exactly the unconstrained one, and the constraint only picks
    which of the equivalent coefficient vectors is reported.
    """
    R = np.zeros((K_char, K_char - 1))
    last = S                                   # row index of the last sector column
    free = [j for j in range(K_char) if j != last]
    for col, row in enumerate(free):
        R[row, col] = 1.0
    n_last = sector_counts[-1]
    for s in range(S - 1):                     # sector columns 1 .. S-1 live at rows 1..S-1
        R[last, s + 1] = -sector_counts[s] / n_last
    return R


def constrained_wls_solver(X: np.ndarray, weights: np.ndarray, R: np.ndarray,
                           ridge: float = 1e-10) -> np.ndarray:
    """(K_char, N) matrix M with ``f = M r`` for one date's constrained WLS fit.

    Minimises ``sum_i w_i (r_i - x_i' f)^2`` subject to the sector constraint
    ``f = R g``, with ``w_i = 1 / sigma_i``:

        g = ((XR)' W (XR))^{-1} (XR)' W r,    f = R g,
        M = R ((XR)' W (XR))^{-1} (XR)' W.

    Returning the matrix rather than the fit lets the same date's weights and
    exposures be reused for every trading day inside the week.
    """
    XR = X @ R                                    # (N, K_char - 1)
    WXR = XR * weights[:, None]
    gram = XR.T @ WXR + ridge * np.eye(XR.shape[1])
    return R @ np.linalg.solve(gram, WXR.T)
