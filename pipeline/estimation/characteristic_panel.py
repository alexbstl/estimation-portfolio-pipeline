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

**Exposure timing** (``exposure_timing``, 2026-09-21). Which week's
exposures the regression reads. ``lagged`` — the default since 2026-09-21 —
is standard practice (Barra USE4): ``r_t`` on ``X_{t-1}``, the exposures of
the *previous* weekly date, so nothing on the right-hand side has seen the
left. ``contemporaneous`` — what every panel written before that date did —
regresses ``r_t`` on ``X_t``, the exposures computed *at* t, which is a
look-ahead inside the fit: ``reversal`` is the cumulative return of weeks
t-3..t, so the response is part of its own regressor, and ``volatility``,
``beta`` and ``rate_beta`` each embed week t as one of their 26 or 52
observations. Measured on the real panel, it gives ``reversal`` a "factor
return" of +1.44% a week with a t of 56 and leaves 32% less residual than the
same regression run honestly. It is kept as a value only so that the
comparison specs scored before the fix still reproduce; nothing new should
use it.

Nothing above changes for the *forecast*: the model still reports ``X_T``,
the window-end exposures, as its loadings, because those are known at T and
the thing being forecast is week T+1. Under ``lagged`` that is the model's
own convention applied one step forward rather than an exception to it. See
``lagged_panel`` below and ``factor_models.CharacteristicFactorModel``.

**Identification.** The market column is the sum of the twelve sector dummies,
so the regression needs the constraint ``sum_s n_s f_s = 0`` to be identified
(``restriction_matrix``, below). Sectors with nobody in them on a date
would break it (``n_s = 0`` in a denominator) and would make X singular, so
those columns are dropped from *that date's* regression and their factor
returns are reported as exactly 0. X keeps all seventeen columns either way, so
K_char is the same number at every date.

With the optional sub-industry block on there is one such restriction per
level of the hierarchy: the sectors sum to zero inside the market, as above,
and *within each sector* the sub-industry factor returns sum to zero weighted
by their member counts. Nothing about the machinery is special-cased for
either -- ``_date_solver`` builds a list of ``(columns, counts)`` groups and
``restriction_matrix`` substitutes the last column of each out.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..cache import FitIdentity, array_digest
from ..data import get_constituent_mask
from .characteristics import (
    BETA_WEEKS, DEFAULT_INDUSTRY_MIN_MEMBERS, DEFAULT_STYLES,
    MOMENTUM_SKIP_WEEKS, ColumnLayout, exposure_panel,
)

# Default clip on any return entering the regression, matching
# ``DataSpec.max_weekly_return``. The backtest passes its own value through the
# data dict (``run_walk_forward``); this is what a direct caller gets.
MAX_RETURN = 1.0


def clip_returns(returns, max_return: float):
    """Clip returns to +/- ``max_return``; ``max_return <= 0`` means no clip.

    The same convention ``run_walk_forward`` applies to
    ``DataSpec.max_weekly_return``. A plain ``np.clip`` at 0 would set every
    return to zero, and every factor return and residual with it.
    """
    if max_return <= 0:
        return returns
    return np.clip(returns, -max_return, max_return)

# Weeks of history a date needs behind it for the styles: 52 for beta and the
# rolling counts, plus the 5 momentum skips back to week t-52, plus the date.
LOOKBACK_WEEKS = BETA_WEEKS + MOMENTUM_SKIP_WEEKS + 1

# Bumped whenever ``DatePanel`` gains or loses a field, so that a cache written
# by an older version is re-computed rather than read back a field short. The 2
# was ``weights``, which arrived with ``cross_section_factor_returns``; the 3 is
# ``layout``, which arrived with the sub-industry block.
PANEL_VERSION = 3

# Which week's exposures the cross-sectional regression reads (see the module
# docstring, and ``FactorModelSpec.exposure_timing`` for the spec field).
#
# A third value, ``lagged_styles`` -- this week's dummies, weights and
# cross-section with only the five style columns read off t-1 -- existed
# between 2026-09-21 and the default flip later that day, and was removed with
# it. It was built to make "the dummies are a static classification, so
# lagging them cannot matter" a measurement rather than an assertion, and the
# measurement came back: it lands about 20% of the way back toward
# ``contemporaneous`` on every calibration number, for the mechanical reason
# that its weights and its cross-section still see week t. That is a residue
# of the bug rather than a different convention, so keeping it as an option
# would have kept a partly-contaminated fit reachable by a spec field. The
# numbers it produced are in the README's exposure-timing section.
CONTEMPORANEOUS = "contemporaneous"    # r_t on X_t   -- the pre-flip default, and the bug
LAGGED = "lagged"                      # r_t on X_{t-1} -- the default since 2026-09-21
EXPOSURE_TIMINGS = (CONTEMPORANEOUS, LAGGED)


@dataclass
class DatePanel:
    """Everything the characteristic model needs at one weekly date.

    ``X``, ``f`` and ``f_daily`` share the same K_char column labels; ``X``,
    ``e``, ``weights`` and ``e_daily`` share the same ``tickers``.

    ``date`` is always the week the *returns* come from. ``X`` is the matrix
    that week was regressed on, which under ``exposure_timing: lagged`` is the
    previous weekly date's exposures rather than this one's — the panel is a
    pairing of a response with a design matrix, and only the response is tied
    to ``date``. Nothing downstream needs to know which: a panel is used for
    its ``f``, ``e`` and daily block, and for ``X`` as "what these factor
    returns are the coefficients of", all of which stay true either way. The
    one place the distinction matters is the *forecast*, where the model asks
    for the exposures at T rather than for the panel at T
    (``factor_models.CharacteristicFactorModel.fit``).
    """
    date: pd.Timestamp
    tickers: list                # the cross-section this week was regressed on
    X: pd.DataFrame              # (N_t, K_char) exposures, indexed by ticker
    layout: ColumnLayout         # which columns are sectors / styles / industries
    weights: pd.Series           # (N_t,) regression weights 1 / sigma_i, by ticker
    f: pd.Series                 # (K_char,) weekly factor returns
    e: pd.Series                 # (N_t,) weekly residuals, indexed by ticker
    f_daily: pd.DataFrame        # (n_days, K_char) factor returns, one row per trading day
    e_daily: pd.DataFrame        # (n_days, N_t) daily residuals
    r2: float                    # share of the week's cross-sectional variation explained

    @property
    def live(self) -> np.ndarray:
        """(K_char,) bool — the columns this date's regression actually estimated.

        A column that is *not* live has a factor return of exactly 0 here, and
        that zero is structural rather than a small realization: an empty
        sector, or a sub-industry too small at this date, has no coefficient to
        estimate at all (``live_columns``). The distinction matters one level
        up, where a window of factor returns is turned into a covariance: the
        sample variance of a series padded with structural zeros is not the
        variance of the factor, it is the variance of the factor diluted by
        however many weeks it did not exist
        (``factor_cov.live_variances``).

        Derived from ``X`` rather than stored, so the on-disk panel cache keeps
        its current ``PANEL_VERSION`` and entries written before liveness was
        asked for are still readable.
        """
        return live_columns(self.X.to_numpy(dtype=float), self.layout)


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


def pair_digest(*digests: str) -> str:
    """One digest standing for several, so a key covering two dates stays short.

    A lagged panel is a function of two dates' return data, and
    ``panel_cache_key`` has one slot for that (``returns``); this is what goes
    in it (``CharacteristicFactorModel.panel_key``).
    """
    return _digest(*digests)


def classification_digest(constituents: pd.DataFrame, industries: bool = False) -> str:
    """Hash of the ticker -> sector (and sub-industry) map, so a re-download re-keys.

    The sub-industry half is included only when the industry block is on, so
    turning it on changes the key — a panel built without the block and one
    built with it are different objects and must never collide — while a run
    that does not use it is keyed exactly as it always was.
    """
    sectors = constituents["sector"]
    if not industries:
        pairs = sorted(f"{t}:{s}" for t, s in zip(constituents["ticker"], sectors))
        return _digest(*pairs)
    pairs = sorted(f"{t}:{s}:{i}" for t, s, i in zip(constituents["ticker"], sectors,
                                                     constituents["industry"]))
    return _digest(*pairs)


def fundamentals_digest(fundamentals: pd.DataFrame) -> str:
    """Content hash of the EDGAR frame, so a re-pull re-keys the panels.

    The two fundamental styles are the one part of a panel that depends on a
    file rather than on the return panel, and that file is rewritten every time
    the data layer refreshes. Hashing its *contents* (rather than its mtime)
    means a refresh that changed nothing -- the common case, since filings
    arrive quarterly -- leaves every cached panel valid.

    Empty frame -> ``""``, which is what a run using neither fundamental style
    passes, and which ``panel_cache_key`` leaves out of the key entirely.
    """
    if fundamentals is None or getattr(fundamentals, "empty", True):
        return ""
    return _digest(int(pd.util.hash_pandas_object(fundamentals, index=False).sum()),
                   len(fundamentals), *fundamentals.columns)


def fundamental_values_digest(date, fundamental_values: dict, tickers: list) -> str:
    """Digest of the fundamental style values one date's exposures read.

    ``fundamental_values`` is ``weekly_fundamental_values``' ``{style: (T, N)
    frame}`` for the fundamental styles a model uses, and the slice hashed is
    exactly what ``compute_panel`` takes from it: the row at ``date`` for the
    date's cross-section, style by style. Those numbers are made from two
    files, the EDGAR filings and the price *levels* -- market cap is price
    times shares, and ``size``, ``value``, ``earnings_yield`` and ``payout``
    are all functions of it -- and ``fundamentals_digest`` covers only the
    first.

    **Why the return digest cannot stand in for the prices.** Returns are
    ratios of consecutive prices, so a constant rescaling of one name's price
    series (a vendor re-basing its adjustment, say) leaves every return
    unchanged while moving that name's market cap, its size and every price
    ratio. ``panel_data_digest`` would not move and a warm cache would serve
    the old exposures (audit A17-R4). Hashing the derived values rather than
    the price slice keeps the key to what the panel consumes: a price change
    after ``date``, or to a name outside the cross-section, re-keys nothing.

    No fundamental style in use -> ``""``, which ``panel_cache_key`` leaves out
    of the key entirely, so such a model's keys do not move with prices.
    """
    if not fundamental_values:
        return ""
    return array_digest(*(frame.reindex(index=[date], columns=tickers)
                          for frame in fundamental_values.values()))


def panel_data_digest(date, weekly_ret: pd.DataFrame, daily_ret: pd.DataFrame,
                      benchmark_weekly: pd.Series, tickers: list) -> str:
    """Digest of the exact return numbers one date's panel is computed from.

    The three slices below are, line for line, the ones ``compute_panel`` takes
    at this date: the ``LOOKBACK_WEEKS`` of weekly history the styles are built
    on (whose last row is also the regression's response), the trading days of
    the week that ``date`` closes (the response of the daily regressions behind
    ``f_daily``), and the benchmark weeks the beta style regresses against. If
    any number in them changes the panel changes, and the cached one must not
    be served.

    They are hashed rather than compared because the key has to be a short
    string: see ``cache.array_digest`` for what it costs and what it buys.
    Slicing is the expensive half, not the hash, which is why this is called
    once per date and the result reused for the key of every strategy sharing
    that date.
    """
    history = weekly_ret.loc[:date, tickers].iloc[-LOOKBACK_WEEKS:]
    days = _week_days(daily_ret.index, weekly_ret.index, date)
    return array_digest(history,
                        daily_ret.reindex(index=days, columns=tickers),
                        benchmark_weekly.reindex(history.index))


PANEL_FIT = FitIdentity(
    kind="characteristic",
    sources=("pipeline/estimation/characteristic_panel.py",
             "pipeline/estimation/characteristics.py",
             "pipeline/data/constituents.py"),
    packages=("python", "numpy", "pandas"))
"""A fit is only reusable by the code that produced it: the panels are
namespaced by the modules ``compute_panel`` and ``lagged_panel`` run through —
this one, the styles (``characteristics.py``) and the membership mask
(``get_constituent_mask``) — and the packages they compute with
(``pipeline/cache.py``). ``factor_models.py`` is left out on purpose: what it
hands in (returns, rates, the clip, the classification) is digested in the
key, and it is edited often enough that including it would rebuild the whole
panel history for changes that cannot touch a panel."""


def panel_cache_key(date, tickers, styles, beta_shrink, max_return,
                    classification: str, industries: bool = False,
                    industry_min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS,
                    rates: str = "", fundamentals: str = "",
                    returns: str = "",
                    timing: str = CONTEMPORANEOUS,
                    fundamental_values: str = "") -> tuple:
    """Cache key for one date's panel — every part stable across processes.

    ``"characteristic"`` also names the subdirectory the entry is filed under
    (see ``pipeline/cache.py``), so the panels can be dropped on their own.
    Everything the panel depends on is in the key: the date, the cross-section
    it was estimated on, the style configuration, the return clip, the
    classification map (``classification_digest``, which already folds in
    whether the sub-industries are part of it), the industry block's settings,
    and — when ``rate_beta`` is one of the styles — a digest of the yield
    series it regresses on. Plus ``PANEL_VERSION``, so that entries written
    before a field was added to ``DatePanel`` are recomputed instead of loaded
    short.

    The industry settings and the rate digest are appended rather than folded
    into the existing parts, so that with the block off and ``rate_beta``
    unused the key is what it was, bar the version. The fundamentals digest
    goes one step further and is appended as a *part* only when it is non-empty
    (``fundamentals_digest``), so that a run using neither ``size`` nor
    ``value`` -- every run before 2026-09-20 and every default run after it --
    reads back the panels it already has instead of recomputing the history.

    ``returns`` is the last part and the one that makes the key honest about
    its inputs: a digest of the return slices the panel is actually computed
    from (``panel_data_digest``). Everything above it describes *which* rows,
    columns and settings went in; this one describes the numbers. A price
    refresh that rewrites this date's returns therefore invalidates this date's
    panel on its own -- which, before 2026-09-21, it did not, and a re-download
    of 650 price columns left every cached panel stale but still reachable.

    **This is why ``PANEL_VERSION`` is not bumped for it.** The version part
    exists for changes to what ``compute_panel`` *computes* — a new field on
    ``DatePanel`` that an old entry simply does not have. This change is to
    what a key *covers*: the digest already re-keys every entry whose data
    moved and leaves the rest readable, so bumping the version on top of it
    would throw away panels that are still perfectly good.

    ``timing`` is appended last, and only when it is not
    ``contemporaneous`` (2026-09-21), for exactly the same reason: a lagged
    panel at a date and a contemporaneous one are different objects and must
    never collide, but every entry already on disk is a contemporaneous one
    and stays readable, its key unchanged to the character. The model builds
    the lagged key out of *both* dates' return digests, since a lagged panel
    is a function of two of them (``CharacteristicFactorModel.panel_key``).

    ``fundamental_values`` (2026-09-27, audit A17-R4) is the digest of the
    fundamental style values the exposures read (``fundamental_values_digest``)
    -- for a lagged panel, of both dates' values, paired like the returns. It
    is what carries the price *levels* into the key: ``fundamentals`` hashes
    the filings and ``returns`` the returns, and a rescaled price series moves
    neither while moving market cap and every price ratio. It sits beside
    ``fundamentals`` and, like it, is a part only when non-empty, so a model
    with no fundamental style keeps its keys to the character. Same argument
    as the return digest for not bumping ``PANEL_VERSION``.
    """
    key = ("characteristic", f"panel{PANEL_VERSION}", str(date), _digest(*tickers),
           _digest(*styles, beta_shrink, max_return), classification,
           _digest(industries, industry_min_members, rates))
    if fundamentals:
        key += (fundamentals,)
    if fundamental_values:
        key += (fundamental_values,)
    key += (returns,)
    if timing != CONTEMPORANEOUS:
        key += (timing,)
    return key


# ---------------------------------------------------------------------------
# The panel itself
# ---------------------------------------------------------------------------

def compute_panel(date, weekly_ret: pd.DataFrame, daily_ret: pd.DataFrame,
                  benchmark_weekly: pd.Series, constituents: pd.DataFrame,
                  hist_constituents=None, styles: list = None,
                  beta_shrink: float = 0.5,
                  max_return: float = MAX_RETURN,
                  industries: bool = False,
                  industry_min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS,
                  rate_changes: pd.Series = None,
                  fundamental_values: dict = None) -> DatePanel:
    """Exposures, factor returns and residuals at one weekly date.

    ``weekly_ret`` and ``daily_ret`` are the *full* panels (the clean universe's
    columns, raw and NaN-bearing) and ``hist_constituents`` the point-in-time
    membership table; ``date`` must be one of ``weekly_ret``'s dates. The
    trading days of the week are those in ``daily_ret`` after the previous
    weekly date and up to and including ``date`` — the W-FRI week ``date``
    closes.

    ``industries`` adds the sub-industry dummy block, ``rate_changes`` is the
    weekly change in the 10-year yield the ``rate_beta`` style regresses on
    (``characteristics.weekly_rate_changes``), and ``fundamental_values`` the
    ``size`` / ``value`` panels the two optional fundamental styles read
    (``characteristics.weekly_fundamental_values``). This function's own
    arguments default to "off / unused"; the *risk model* asks for the first two
    by default since 2026-09-19 and for the third only when a spec names those
    styles -- ``CharacteristicFactorModel.prepare`` resolves all of them from
    the spec and passes them down.

    ``constituents`` is whatever classification the caller wants used.

    This is the ``contemporaneous`` panel: the exposures at ``date`` and the
    regression of that same week's returns on them. It is also the ingredient
    the other two timings are built from — ``lagged_panel`` pairs two of these
    — so there is one exposure computation per date whatever the timing, and
    the entries on disk are the same entries either way.
    """
    styles = DEFAULT_STYLES if styles is None else styles
    tickers = valid_cross_section(weekly_ret, date, hist_constituents)
    history = weekly_ret.loc[:date, tickers].iloc[-LOOKBACK_WEEKS:]
    X3, layout, vol = exposure_panel(
        history, benchmark_weekly, constituents, tickers, pd.Index([date]),
        styles=styles, beta_shrink=beta_shrink, industries=industries,
        industry_min_members=industry_min_members, rate_changes=rate_changes,
        fundamental_values=fundamental_values,
    )
    X, weights = X3[0], 1.0 / vol[0]                    # (N_t, K_char), (N_t,)
    return regress_week(date, tickers, X, layout, weights,
                        weekly_ret, daily_ret, max_return)


def regress_week(date, tickers: list, X: np.ndarray, layout: ColumnLayout,
                 weights: np.ndarray, weekly_ret: pd.DataFrame,
                 daily_ret: pd.DataFrame,
                 max_return: float = MAX_RETURN) -> DatePanel:
    """The week's constrained WLS on the exposures it is handed, and its days.

    The half of ``compute_panel`` that does not care where ``X`` came from.
    One solver ``M`` is built from ``(X, weights)`` and the sum-to-zero
    restrictions (``_date_solver``) and then used three times: on the week's
    own returns for ``f``, on each of its trading days for ``f_daily``, and —
    later, elsewhere — on a *following* week's returns for the risk
    diagnostics (``cross_section_factor_returns``). Residuals are formed
    against the same X in each case, so ``r = X f + e`` holds week by week and
    day by day.

    Splitting it out is what makes ``exposure_timing`` a choice of ``X``
    rather than a second copy of the regression: ``compute_panel`` passes the
    exposures at ``date`` and ``lagged_panel`` passes the previous week's, and
    every line below this one is the same for both.
    """
    names = list(layout.names)
    solver, kept = _date_solver(X, weights, layout)

    y = weekly_ret.loc[date, tickers].to_numpy(dtype=float)
    y = clip_returns(y, max_return)
    f = np.zeros(len(names))
    f[kept] = solver @ y
    e = y - X @ f

    days = _week_days(daily_ret.index, weekly_ret.index, date)
    R_daily = daily_ret.reindex(index=days, columns=tickers).fillna(0.0).to_numpy()
    R_daily = clip_returns(R_daily, max_return)
    f_daily = np.zeros((len(days), len(names)))
    f_daily[:, kept] = R_daily @ solver.T
    e_daily = R_daily - f_daily @ X.T

    total = float(y @ y)
    return DatePanel(
        date=date, tickers=tickers, layout=layout,
        X=pd.DataFrame(X, index=tickers, columns=names),
        weights=pd.Series(weights, index=tickers),
        f=pd.Series(f, index=names),
        e=pd.Series(e, index=tickers),
        f_daily=pd.DataFrame(f_daily, index=days, columns=names),
        e_daily=pd.DataFrame(e_daily, index=days, columns=tickers),
        r2=1.0 - float(e @ e) / total if total > 0 else np.nan,
    )


def lagged_panel(date, previous: DatePanel, current: DatePanel,
                 weekly_ret: pd.DataFrame, daily_ret: pd.DataFrame,
                 max_return: float = MAX_RETURN) -> DatePanel:
    """Week ``date``'s returns regressed on exposures known before the week.

    ``previous`` is the contemporaneous panel at the previous weekly date and
    ``current`` the one at ``date``; what comes back is the panel the model
    uses at ``date`` under ``exposure_timing: lagged``. Both inputs are
    ordinary panels off the shared cache, so the lagged timing recomputes no
    exposures at all — it re-runs one cross-sectional solve per date on
    matrices that already exist.

    **r_t on X_{t-1}, exactly.** Exposures *and* the 1/sigma weights are the
    previous date's, and the cross-section is the names in both —
    point-in-time members with a return at t that also had an exposure row at
    t-1. A name that entered the index at t is dropped for that one week: it
    has no exposure known before the week, and giving it the cross-sectional
    mean (0 in every style, which is what a name short of history gets) would
    be a third timing rather than this one. The dummies are lagged with the
    rest even though a ticker's sector and sub-industry are the same 0/1 row
    at both dates — a static classification table is the only thing that makes
    it so, and the regression is then literally ``r_t on X_{t-1}`` rather than
    "on X_{t-1} except where it does not matter".

    What is *not* lagged is the response, the clip, or the daily block's day
    membership: those belong to week ``date``.
    """
    tickers = [t for t in current.tickers if t in previous.X.index]
    X = previous.X.loc[tickers]
    weights = previous.weights.loc[tickers]
    return regress_week(date, tickers, X.to_numpy(dtype=float), current.layout,
                        weights.to_numpy(dtype=float),
                        weekly_ret, daily_ret, max_return)


def live_columns(X: np.ndarray, layout) -> np.ndarray:
    """(K_char,) bool — the columns a cross-section can estimate a factor for.

    The market column and every style are always live: the market is 1 for
    every name and a style is a standardized number every name has. A sector
    column is live when somebody is in it here, and a sub-industry column when
    ``live_industries`` says its coefficient is identified. Everything else is
    an all-zero column of X, contributes nothing to the fit, and is reported
    with a factor return of exactly 0 — which is why the regression below
    simply leaves it out.

    The member counts come off X itself rather than from the layout, so the
    same rule serves a date's own cross-section and any *other* one the same
    exposures are applied to (``cross_section_factor_returns``), where dropping
    names can empty a sector or take a sub-industry below its threshold.
    """
    sector_counts = X[:, layout.sectors].sum(axis=0)
    industry_counts = X[:, layout.industries].sum(axis=0)

    live = np.ones(layout.K, dtype=bool)                    # market + the styles
    live[layout.sectors] = sector_counts > 0
    live[layout.industries] = False
    live[layout.industries.start
         + live_industries(industry_counts, sector_counts, layout)] = True
    return live


def _date_solver(X: np.ndarray, weights: np.ndarray, layout):
    """``(M, kept)``: the constrained WLS solver ``f_kept = M r`` and its columns.

    ``kept`` indexes the columns of X the regression actually runs on — the
    live ones (``live_columns``), in column order. The columns left out are
    all-zero, so the fit they would contribute to is unchanged and their factor
    returns are 0.
    """
    sector_counts = X[:, layout.sectors].sum(axis=0)
    industry_counts = X[:, layout.industries].sum(axis=0)
    is_live = live_columns(X, layout)
    present = np.flatnonzero(is_live[layout.sectors])
    live = np.flatnonzero(is_live[layout.industries])

    kept = np.flatnonzero(is_live)
    position = {int(column): j for j, column in enumerate(kept)}

    # One weighted sum-to-zero group per level of the hierarchy: the sectors
    # inside the market, then each sector's live sub-industries inside it.
    groups = [(np.array([position[int(1 + c)] for c in present]),
               sector_counts[present])]
    sector_of = np.asarray(layout.industry_sector, dtype=int)
    for sector in np.unique(sector_of[live]):
        members = live[sector_of[live] == sector]
        if len(members) < 2:
            continue                       # nothing to constrain, see live_industries
        groups.append((
            np.array([position[int(layout.industries.start + c)] for c in members]),
            industry_counts[members],
        ))

    R = restriction_matrix(groups, len(kept))
    return constrained_wls_solver(X[:, kept], weights, R), kept


def live_industries(industry_counts: np.ndarray, sector_counts: np.ndarray,
                    layout) -> np.ndarray:
    """Which sub-industry columns this cross-section can estimate a factor for.

    An all-zero column is out — nobody in it here, or too few members to pass
    the ``industry_min_members`` threshold that ``characteristics.
    industry_dummies`` applies — exactly as an empty sector column is.

    And a sector whose *only* live sub-industry covers every one of its members
    is out too: that column is then the sector column repeated, the two are
    indistinguishable, and there is no second sub-industry for a sum-to-zero
    restriction to separate them with. Two or more live sub-industries in a
    sector are always kept, however much of it they cover, because the
    restriction ``sum_i n_i f_i = 0`` within the sector is what identifies
    them against it.
    """
    live = industry_counts > 0
    sector_of = np.asarray(layout.industry_sector, dtype=int)
    for sector in np.unique(sector_of[live]):
        members = np.flatnonzero(live & (sector_of == sector))
        if len(members) == 1 and industry_counts[members[0]] == sector_counts[sector]:
            live[members[0]] = False
    return np.flatnonzero(live)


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
    solver, kept = _date_solver(X, weights, panel.layout)
    f[kept] = solver @ clip_returns(y[ok], max_return)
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

def restriction_matrix(groups, K: int) -> np.ndarray:
    """(K, K - len(groups)) matrix imposing ``sum_j n_j f_j = 0`` on each group.

    ``groups`` is a list of ``(columns, counts)`` pairs: the column indices the
    restriction runs over and the member count weighting each. There is one
    group for the sector dummies inside the market, and — when the sub-industry
    block is on — one more for each sector's live sub-industries inside it.
    Groups are disjoint, which is what lets them be imposed together.

    **Why any restriction is needed.** The market column is the sum of the
    sector dummies, so X has a redundant column and the cross-sectional
    regression is not identified without one. The standard choice is that the
    factor returns of a level, weighted by the number of stocks at each node,
    sum to zero: the market factor then carries the universe's average return,
    a sector factor is a deviation from it, and a sub-industry factor is a
    deviation from its sector.

    **How.** By substitution rather than with a Lagrangian. For one group,
    write the last column's factor return in terms of the others,

        f_J = -(1 / n_J) * sum_{j < J} n_j f_j,

    so the full coefficient vector is ``f = R g`` for the free parameters ``g``
    (everything but the substituted columns). ``R`` is the identity on every
    free coefficient, with one extra row per group — the substituted one —
    holding ``-n_j / n_J``. Regressing on ``X R`` and mapping back with ``R``
    gives the constrained fit.

    **What it costs.** For the sector group, and for a sector whose live
    sub-industries cover every one of its members, the restriction is exactly a
    reparameterization: X R has as many independent columns as X has rank, the
    two span the same space, the residual is exactly the unconstrained one, and
    the constraint only picks which of the equivalent coefficient vectors is
    reported. For a sector whose sub-industries do *not* cover it — some of its
    names were pooled for being in a sub-industry too small to estimate — the
    restriction is genuine: it removes one degree of freedom that the data
    could in principle have identified, namely the contrast between the
    sector's pooled names and the average of its named sub-industries. That is
    deliberate. That contrast is estimated off whatever handful of names
    happened to be pooled, and letting it float makes every sub-industry factor
    return in the sector depend on them.
    """
    substituted = {int(columns[-1]) for columns, _ in groups}
    free = [j for j in range(K) if j not in substituted]
    position = {j: c for c, j in enumerate(free)}

    R = np.zeros((K, len(free)))
    for column, j in enumerate(free):
        R[j, column] = 1.0
    for columns, counts in groups:
        last, n_last = int(columns[-1]), counts[-1]
        for j, n in zip(columns[:-1], counts[:-1]):
            R[last, position[int(j)]] = -n / n_last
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
