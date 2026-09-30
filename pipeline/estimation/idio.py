"""
Idiosyncratic variance estimators: D_diag (N,) for one window, plus the two
optional post-processors on it, in the order ``composite`` runs them:

    SpecificRiskShrinkage   shrink each name's D toward its peer group's mean,
                            removing cross-sectional estimation noise
    SectorStress            inflate a sector's D when its macro stress
                            indicator is elevated

Both are off by default, and with both off D is exactly what the estimator
produced.
"""
from __future__ import annotations

import hashlib
import warnings
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from ..cache import FitIdentity, array_digest
from ..data.macro import available_macro
from .base import empirical_weekly_scale, make_registry
from .characteristics import UNKNOWN_SECTOR
from .factor_models import FactorFit
from .garch import MIN_OBSERVATIONS, fit_garch_parallel, garch_variance_paths

# Floor on any weekly idiosyncratic variance: 1e-6 is a 0.1% weekly volatility,
# orders of magnitude below any real stock, so it only ever catches a degenerate
# estimate. Shared by both estimators so D means the same thing either way.
VAR_FLOOR = 1e-6


def apply_variance_shift(D_diag: np.ndarray, panel, fit: FactorFit):
    """``(D + fit.residual_var_shift, panel + it)``, or the pair unchanged.

    The other half of ``factor_cov.apply_factor_var_scale``: when the factor
    model shrinks one of its own factor variances it also says, per name, how
    much weekly variance that took out of ``B F B'``, and this puts it back
    into ``D`` so that ``diag(Sigma)`` — each name's total forecast variance —
    is exactly what it was. The correction is a claim about *where* a name's
    residual variance sits, not about how much of it there is.

    The weekly variance panel the exposure filters use as observation noise
    gets the same constant, for the same reason: it is the same quantity
    measured per week.

    A fit reporting no shift (every model but the characteristic one under
    ``factor_model.pca_variance: debiased``) returns both objects unchanged.
    """
    shift = fit.residual_var_shift
    if shift is None:
        return D_diag, panel
    shift = np.asarray(shift, dtype=float)
    if len(shift) != len(D_diag):
        raise ValueError(f"residual_var_shift has {len(shift)} entries for "
                         f"{len(D_diag)} assets")
    shifted = np.maximum(np.asarray(D_diag, dtype=float) + shift, VAR_FLOOR)
    if panel is not None:
        panel = (panel + pd.Series(shift, index=panel.columns)).clip(lower=VAR_FLOOR)
    return shifted, panel


class IdioVarEstimator(ABC):
    def prepare(self, data: dict, cache=None) -> None:
        """Called once before the walk-forward loop.

        ``cache`` is a dict-like fit cache (dict or ``pipeline.cache.DiskCache``)
        that may be shared across strategies and processes.
        """

    @abstractmethod
    def estimate(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                 fit: FactorFit, date, step: int) -> tuple[np.ndarray, Optional[pd.DataFrame]]:
        """Return (D_diag (N,), weekly variance panel (T, N) or None).

        ``D_diag`` is the *forecast weekly variance of the factor model's
        residuals* at ``date`` — the diagonal of Sigma = B F B' + diag(D), on the
        same weekly scale as F.

        The panel is the weekly residual variance over each week of the window,
        used by filter-based exposure estimators as per-period observation
        noise. It covers the whole window (``train_weekly.index``), not only the
        part a refit happened to see.
        """


register_idio_estimator, build_idio_estimator, list_idio_estimators = make_registry("idiosyncratic variance estimator")


# ---------------------------------------------------------------------------
# GARCH on the factor model's residuals
# ---------------------------------------------------------------------------

def daily_residuals(train_daily: pd.DataFrame, fit: FactorFit) -> pd.DataFrame:
    """The window's daily residual returns, ``r_d - B f_d``, as a (T_d, N) frame.

    ``fit.daily_factor_returns`` projects the daily asset returns onto the
    window's factors (through the model's own projection, which for FWL runs
    the ETF block), and ``fit.loadings`` maps them back to asset space, so
    ``daily_factor_returns @ loadings.T`` is the fitted part of every daily
    return. What is left is what D is supposed to measure: the part of a stock's
    move that B F B' does *not* already account for.
    """
    universe = fit.universe if fit.universe is not None else list(train_daily.columns)
    fitted = fit.daily_factor_returns(train_daily) @ np.asarray(fit.loadings).T
    return pd.DataFrame(train_daily[universe].fillna(0).values - fitted,
                        index=train_daily.index, columns=universe)


def weekly_residual_variance(fit: FactorFit, universe: list) -> pd.Series:
    """Sample variance of each asset's weekly residuals over the window."""
    return pd.Series(np.var(np.asarray(fit.residuals), axis=0, ddof=1), index=universe)


@register_idio_estimator("garch")
class GarchIdioVar(IdioVarEstimator):
    """Per-asset (GJR-)GARCH on the factor model's *daily residual* returns.

    D must be the variance Sigma = B F B' + diag(D) has not already accounted
    for, so the model is fitted on residuals, not on total returns; and it must
    be on F's weekly scale, so the daily one-step-ahead forecast is scaled up:

        D_i = scale_i * h_i,{T+1},   h from GJR-GARCH(p, o, q) on r_i,d - B_i f_d

    **The weekly scale.** Five daily variances make a weekly one only if daily
    returns are serially uncorrelated; residual daily returns are mildly
    mean-reverting, and a fixed five over-states D by about 20% on real 2025
    windows. The window says what the right number is —
    ``var(weekly resid_i) / var(daily resid_i)`` — but on 104 weekly points a
    per-stock ratio is itself noisy, so it is shrunk halfway toward the
    cross-sectional median of the same ratio:

        scale_i = scale_shrink * ratio_i + (1 - scale_shrink) * median(ratio)

    ``scale_shrink = 0.5`` splits the difference between the stock's own
    measurement and the panel's; the ratios are clipped to
    ``base.WEEKLY_SCALE_BOUNDS`` before the shrink, so the result is inside
    those bounds too. Passing ``weekly_scale`` a number replaces the whole
    measurement with that fixed multiplier (5.0 is the i.i.d. convention).

    Optimising the parameters is the expensive part, so a full refit happens
    only every ``refit_freq`` walk-forward steps. *Evaluating* the recursion is
    cheap, and happens at every step: the stored parameters are re-run over the
    current window's residuals (``garch.garch_variance_paths``), so the variance
    path always ends at today's rebalance date rather than at the last refit.
    Names that joined the universe since the last refit are fitted at the step
    they appear (see ``_fit_newcomers``), so no name waits for a refit.

    The weekly panel handed to the exposure filter is the same daily path summed
    within each W-FRI week — a sum, because it is the variance of that week's
    return — reindexed to the window's weekly dates. It is already weekly, so
    the scale above does not apply to it.

    Assets with no usable fit (fewer than ``MIN_OBSERVATIONS`` residual
    observations, or a fit that did not converge) fall back to the sample
    variance of their weekly residuals, with a warning counting them.

    Full refits are memoised in a cache keyed by the GARCH order and a digest
    of the residual panel that was actually fitted (``_cache_key``), so two
    strategies whose factor models leave the same residuals share the fits,
    and any change in those residuals — a different factor model, or a data
    refresh — is a new entry. The cache is any dict-like object — a plain
    dict, or ``pipeline.cache.DiskCache`` to share fits across processes and
    across runs.
    """

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, refit_freq: int = 13,
                 n_jobs: int = -1, weekly_scale: Optional[float] = None,
                 scale_shrink: float = 0.5):
        self.p, self.o, self.q = p, o, q
        self.refit_freq = refit_freq
        self.n_jobs = n_jobs
        self.weekly_scale = weekly_scale
        self.scale_shrink = scale_shrink
        self._cache = None
        self._params = None
        self._last_refit = -refit_freq

    def prepare(self, data, cache=None):
        self._cache = cache
        self._params = None
        self._last_refit = -self.refit_freq

    FIT = FitIdentity(
        kind="garch",
        sources=("pipeline/estimation/idio.py", "pipeline/estimation/garch.py"),
        packages=("python", "numpy", "scipy", "pandas", "arch"))
    """A fit is only reusable by the code that produced it: the GARCH fits are
    namespaced by this module and ``garch.py`` (the fitter) and the packages
    ``arch`` optimises with (``pipeline/cache.py``)."""

    def _cache_key(self, resid_daily: pd.DataFrame):
        """Key for one window's fits: the GARCH order and the residuals fitted.

        The key digests the (T_d, N) residual panel itself, in column order,
        together with its dates and names. It used to digest the raw daily
        returns the residuals were built from, and that was wrong: two
        different factor models (a different K, a characteristic model versus
        PCA, FWL) on the same window see the same raw returns but leave
        different residuals, so they shared a key and the second strategy was
        served the first one's parameters. Which one got there first depended
        on strategy order and on what was already on disk.

        Every part is stable across processes (no ``hash()``, which Python
        randomises per interpreter), so a disk cache written by one worker is
        read by the next. ``"resid"`` records what was fitted.

        The warm start (``prev_params``) is not part of the key: it is where
        the optimiser starts, not what it fits, and two strategies with the
        same residuals have had the same residuals at every earlier refit too.
        """
        names_digest = hashlib.sha1("|".join(resid_daily.columns).encode("utf-8")).hexdigest()
        return ("garch", "resid", self.p, self.o, self.q,
                resid_daily.index[0], resid_daily.index[-1], names_digest,
                array_digest(resid_daily))

    def _refit(self, resid_daily, universe):
        """Re-optimise the per-asset parameters on this window's residuals."""
        key = self._cache_key(resid_daily[universe]) if self._cache is not None else None
        if key is not None and key in self._cache:
            self._params = self._cache[key]
            return
        _, self._params = fit_garch_parallel(
            universe, resid_daily, p=self.p, o=self.o, q=self.q,
            n_jobs=self.n_jobs, prev_params=self._params,
        )
        if key is not None:
            self._cache[key] = self._params

    def _fit_newcomers(self, resid_daily, universe) -> int:
        """Fit the names that joined the universe since the last refit.

        A name new to the window has no stored parameters, and without this it
        would sit on the weekly-variance fallback until the next refit — up to
        ``refit_freq`` steps. There are only ever a handful of them (1-37 of
        ~460 on the real universe), so fitting them here is cheap. No warm
        start, because there is nothing to warm-start from; no cache entry,
        because the key is the whole window's universe and this set of names is
        particular to one step, so it would never be read back.

        Returns how many fits succeeded.
        """
        params = self._params or {}
        newcomers = [t for t in universe if t not in params]
        if not newcomers:
            return 0
        _, fitted = fit_garch_parallel(newcomers, resid_daily, p=self.p, o=self.o,
                                       q=self.q, n_jobs=self.n_jobs)
        # A new dict, so a cached refit's parameters are not mutated in place.
        self._params = {**params, **fitted}
        return len(fitted)

    def _scales(self, fit: FactorFit, resid_daily: pd.DataFrame) -> np.ndarray:
        """(N,) daily-to-weekly variance scale, one per asset — see the class docstring."""
        if self.weekly_scale is not None:
            return np.full(resid_daily.shape[1], float(self.weekly_scale))
        ratio = empirical_weekly_scale(fit.residuals, resid_daily.values)
        return self.scale_shrink * ratio + (1 - self.scale_shrink) * np.median(ratio)

    def estimate(self, train_weekly, train_daily, fit, date, step):
        universe = list(train_weekly.columns)
        resid_daily = daily_residuals(train_daily, fit)
        fallback = weekly_residual_variance(fit, universe)

        if step - self._last_refit >= self.refit_freq:
            self._refit(resid_daily, universe)
            self._last_refit = step
        else:
            self._fit_newcomers(resid_daily, universe)

        paths = garch_variance_paths(resid_daily, self._params or {},
                                     p=self.p, o=self.o, q=self.q)

        missing = [t for t in universe if t not in paths.next_var.index]
        if missing:
            warnings.warn(
                f"No GARCH fit for {len(missing)} of {len(universe)} assets "
                f"(needs >= {MIN_OBSERVATIONS} daily residuals and a converged fit) — "
                f"using the sample variance of their weekly residuals instead.",
                UserWarning,
            )

        D = pd.Series(self._scales(fit, resid_daily), index=universe) * \
            paths.next_var.reindex(universe)
        D_diag = np.maximum(D.fillna(fallback).values, VAR_FLOOR)

        weekly = (paths.daily_var.resample("W-FRI").sum()
                  .reindex(index=train_weekly.index, columns=universe).ffill())
        panel = weekly.fillna(fallback).clip(lower=VAR_FLOOR)
        return D_diag, panel


@register_idio_estimator("sample")
class SampleIdioVar(IdioVarEstimator):
    """Sample variance of the factor model's weekly residuals over the window.

    Already on the weekly scale D is defined on, and already a residual
    variance; the panel is that same constant repeated over the window.
    """

    def __init__(self, floor: float = VAR_FLOOR):
        self.floor = floor

    def estimate(self, train_weekly, train_daily, fit, date, step):
        D_diag = np.maximum(np.var(fit.residuals, axis=0, ddof=1), self.floor)
        panel = pd.DataFrame(
            np.broadcast_to(D_diag, (len(train_weekly), len(D_diag))),
            index=train_weekly.index, columns=train_weekly.columns,
        )
        return D_diag, panel


# ---------------------------------------------------------------------------
# Specific-risk shrinkage (post-processor on D_diag)
# ---------------------------------------------------------------------------

# A group has to hold at least this many names before its mean is worth
# shrinking toward; a sector is split into terciles only when all three parts
# would clear it (3 x MIN_GROUP names), and a sector that cannot clear it at all
# is pooled with the other such names.
MIN_GROUP = 5

# The label of that last-resort pool. It is not a GICS sector, so it can never
# collide with one.
POOLED_GROUP = "(pooled)"

# Floor on a group's cross-sectional spread, as a fraction of the group's mean
# volatility. Delta_g divides the distance |sigma_i - sigma_bar| in the weight,
# so a group that happens to be nearly homogeneous would otherwise send every
# weight to zero and collapse the group onto its mean. A real group of stocks is
# far more dispersed than 5% of its own mean, so this only catches the
# degenerate case: a fixture, or a group whose names all fell back to the same
# variance.
SPREAD_FLOOR_FRAC = 0.05


def shrinkage_groups(sigma: np.ndarray, sectors, min_group: int = MIN_GROUP,
                     split_by_vol: bool = True) -> np.ndarray:
    """Group label per name: GICS sector x tercile of volatility within it.

    ``sigma`` is (N,) specific volatility and ``sectors`` the (N,) sector of
    each name (``"Unknown"`` for a name the constituents frame does not place,
    which is then a group like any other). The groups are what a name's estimate
    is shrunk toward, so each one has to be big enough for its mean to be less
    noisy than the estimate itself, and homogeneous enough for that mean to be a
    sensible prior — hence sector *and* volatility, which is Barra USE4's
    grouping:

    * a sector with at least ``3 * min_group`` names is cut into three equal
      parts by ``sigma`` (``"<sector> t1"`` .. ``"t3"``);
    * a smaller sector stays one group (``"<sector>"``) — it cannot be split
      into three parts that each clear ``min_group``;
    * a sector with fewer than ``min_group`` names altogether joins
      ``POOLED_GROUP``, the one group that crosses sectors. Nothing lands there
      on the real universe (0 of 651 names, 36 groups); it exists so that a
      short window, a small test universe or a handful of unclassified names
      still get *a* prior rather than an exception.

    ``Unknown`` is not a small bucket in practice: ``constituents`` holds the
    *current* index members, so every name that has since left the index is
    unclassified — about 150 of the 651-name superset. They are a group (three,
    with the terciles), and the prior a departed name is shrunk toward is the
    other departed names of its volatility tercile rather than its sector's.

    ``split_by_vol=False`` (``shrink_groups: sector``) keeps every sector whole,
    so the prior is the sector's mean volatility and nothing else.
    """
    sigma = np.asarray(sigma, dtype=float)
    sectors = np.asarray(sectors, dtype=object)
    labels = np.empty(len(sigma), dtype=object)
    pooled = []

    for sector in pd.unique(sectors):
        idx = np.flatnonzero(sectors == sector)
        if len(idx) < min_group:
            pooled.extend(idx)
        elif split_by_vol and len(idx) >= 3 * min_group:
            ranked = idx[np.argsort(sigma[idx], kind="stable")]
            for tercile, part in enumerate(np.array_split(ranked, 3), start=1):
                labels[part] = f"{sector} t{tercile}"
        else:
            labels[idx] = str(sector)

    labels[np.array(pooled, dtype=int)] = POOLED_GROUP
    return labels


def shrink_specific_risk(D_diag: np.ndarray, groups: np.ndarray,
                         q: float) -> tuple[np.ndarray, np.ndarray]:
    """Barra USE4's Bayesian shrinkage of specific risk. Returns ``(D', v)``.

    With ``sigma_i = sqrt(D_i)``, each group's mean ``sigma_bar_g`` and its
    cross-sectional spread ``Delta_g`` (the floored standard deviation of
    ``sigma`` within the group):

        v_i = 1 / (1 + q |sigma_i - sigma_bar_g| / Delta_g)
        sigma_i' = v_i sigma_i + (1 - v_i) sigma_bar_g
        D_i' = sigma_i'^2

    ``v_i`` is the weight left on the stock's own estimate. It is 1 for a name
    sitting exactly on its group mean and falls off with the distance from it,
    measured in units of the group's own dispersion — so an outlier, which is
    where a GARCH fit on 500 daily residuals is least trustworthy, is pulled in
    hardest, and a name that is merely at the edge of a genuinely dispersed
    group is left almost alone. ``q = 0`` leaves every ``v_i`` at 1 and the whole
    step is the identity.

    The prior is cross-sectional, not a time series: nothing here looks at what
    the name did, only at what its peers currently look like. That is the whole
    claim being made — that the *cross-sectional* spread of a panel of GARCH
    estimates is wider than the spread of the true specific risks, because each
    estimate carries sampling noise of its own.
    """
    sigma = pd.Series(np.sqrt(np.asarray(D_diag, dtype=float)))
    by_group = sigma.groupby(pd.Series(groups), sort=False)
    mean = by_group.transform("mean")
    spread = by_group.transform("std", ddof=0)
    # ddof=0 so a one-name group has a spread (zero) rather than a NaN; the
    # floor then keeps the weight well defined.
    spread = np.maximum(spread, np.maximum(SPREAD_FLOOR_FRAC * mean, VAR_FLOOR))

    v = 1.0 / (1.0 + float(q) * (sigma - mean).abs() / spread)
    shrunk = v * sigma + (1.0 - v) * mean
    return np.maximum(shrunk.values ** 2, VAR_FLOOR), v.values


class SpecificRiskShrinkage:
    """Shrink each name's D toward the mean of its sector/volatility group.

    **What it is for.** ``D`` is purely idiosyncratic — the variance of what
    ``B F B'`` does not explain — and this step removes *cross-sectional
    estimation noise* from it and nothing else. A per-stock GJR-GARCH fitted on
    one window of daily residuals is an unbiased-ish but noisy estimate, and the
    noise is dispersive: the most extreme estimates in the cross-section are
    extreme partly because they are wrong, so an optimizer that sorts on them
    systematically buys the ones whose D is too low. Shrinking each estimate
    toward a peer-group mean is the Bayesian correction for exactly that, and it
    is what Barra USE4 does to specific risk.

    It can fix:

    * GARCH sampling noise in the cross-section of D;
    * the winner's curse an optimizer inflicts on it (the names with the
      lowest estimated D are the ones a minimum-variance portfolio holds);
    * the step-to-step stability of D, since the group mean moves far less than
      a single fit does;
    * the *level* of D, but only together with the specific-risk bias
      adjustment — shrinkage on its own lowers the trace (see below).

    It cannot fix:

    * the cross term between the factor block and the residuals;
    * correlation *between* residuals, which a diagonal D cannot represent at
      all (that is what ``residual: poet`` is for);
    * anything in the factor block ``B F B'``;
    * timing — the step has no view of the regime, only of the current
      cross-section.

    What it makes inconsistent, and is worth saying out loud:

    * ``D`` stops being the model's own residual moment and becomes a
      *posterior*. ``diag(Sigma)`` is then no longer the variance the factor
      model would report for a stock, and a per-stock bias table has to be read
      as posterior-vs-realized rather than forecast-vs-realized.
    * the trace of Sigma is not preserved: shrinking volatilities toward a group
      mean is a contraction in ``sigma`` and so lowers ``sum(D)`` a little
      (Jensen: the mean of the squares exceeds the square of the mean). The
      recorded ``dshrink_trace_ratio`` is how much.
    * a sector prior and a tuning constant ``q`` enter the covariance, neither
      of which the returns themselves chose.

    Sits where ``SectorStress`` sits — after the idiosyncratic estimator and
    before the sector stress — so everything downstream sees
    the posterior D, the exposure filter's observation-noise panel excepted
    (that is the estimator's own output and is left alone).
    """

    def __init__(self, q: float = 0.1, groups: str = "sector_vol",
                 min_group: int = MIN_GROUP):
        if groups not in ("sector_vol", "sector"):
            raise ValueError(f"shrink_groups must be 'sector_vol' or 'sector', got {groups!r}")
        if q < 0:
            raise ValueError(f"shrink_q must be >= 0, got {q}")
        self.q = float(q)
        self.groups = groups
        self.min_group = int(min_group)
        self._sector_of = None

    def prepare(self, data: dict) -> None:
        constituents = data.get("constituents")
        self._sector_of = (None if constituents is None else
                           dict(zip(constituents["ticker"], constituents["sector"])))

    def sectors_for(self, universe) -> np.ndarray:
        """Each name's GICS sector, ``"Unknown"`` for one the map does not place."""
        lookup = self._sector_of or {}
        sectors = [lookup.get(ticker) for ticker in universe]
        return np.array([UNKNOWN_SECTOR if s is None or pd.isna(s) else s
                         for s in sectors], dtype=object)

    def apply(self, D_diag: np.ndarray, universe: list, fit: FactorFit):
        """Return ``(D', meta)`` — the shrunk variances and what the step did.

        ``fit`` is the window's factor fit; the step reads nothing from it (the
        prior is built from D and the sector map alone) and takes it so that a
        D post-processor is handed the same inputs as the estimator it follows.

        Without a ``constituents`` frame there are no groups, so the step is a
        no-op and records nothing — the same thing ``SectorStress`` does.

        ``meta`` carries four flat floats, which the backtest copies into the
        risk diagnostics row (``dshrink_*``):

        ``dshrink_v_mean``       mean weight left on the stocks' own estimates
                                 (1.0 = no shrinkage at all)
        ``dshrink_dlogd_mean``   mean ``|log(D' / D)|`` — how far the step moved
                                 a typical name, in log variance
        ``dshrink_trace_ratio``  ``sum(D') / sum(D)`` — the level shift, which
                                 is always <= 1 and is *not* corrected here
        ``dshrink_n_groups``     how many groups the cross-section fell into
        """
        if self._sector_of is None:
            return D_diag, {}
        sigma = np.sqrt(np.asarray(D_diag, dtype=float))
        sectors = self.sectors_for(universe)
        groups = shrinkage_groups(sigma, sectors, min_group=self.min_group,
                                  split_by_vol=self.groups == "sector_vol")

        D_out, v = shrink_specific_risk(D_diag, groups, self.q)
        meta = {
            "dshrink_v_mean": float(np.mean(v)),
            "dshrink_dlogd_mean": float(np.mean(np.abs(np.log(D_out / D_diag)))),
            "dshrink_trace_ratio": float(D_out.sum() / D_diag.sum()),
            "dshrink_n_groups": float(len(set(groups))),
        }
        return D_out, meta


# ---------------------------------------------------------------------------
# Sector stress (post-processor on D_diag)
# ---------------------------------------------------------------------------

# GICS sector -> macro column whose rolling z-score inflates that sector's D.
DEFAULT_SECTOR_MACRO_MAP = {
    "Energy":                 "ovx",
    "Financials":             "ccc_oas",
    "Real Estate":            "treasury_10y",
    "Utilities":              "treasury_10y",
    "Information Technology":  "vix",
    "Health Care":            "vix",
    "Communication Services": "vix",
    "Consumer Discretionary": "continued_claims",
    "Consumer Staples":       "vix",
    "Industrials":            "vix",
    "Materials":              "wti_oil",
}


def compute_sector_stress(macro: pd.DataFrame, date, sector_map: dict = None,
                          lookback: int = 52, scale: float = 1.0, cap: float = 3.0) -> dict:
    """Per-sector multipliers ``1 + scale * max(z, 0)`` (capped), z from the last ``lookback`` weeks."""
    if sector_map is None:
        sector_map = DEFAULT_SECTOR_MACRO_MAP
    macro_weekly = macro.loc[:date].resample("W-FRI").last().ffill()
    if len(macro_weekly) < 10:
        return {s: 1.0 for s in sector_map}
    window = macro_weekly.iloc[-lookback:]

    multipliers = {}
    for sector, indicator in sector_map.items():
        if indicator not in window.columns:
            multipliers[sector] = 1.0
            continue
        vals = window[indicator].dropna()
        if len(vals) < 10:
            multipliers[sector] = 1.0
            continue
        sigma = vals.std()
        if sigma < 1e-10:
            multipliers[sector] = 1.0
            continue
        z = (vals.iloc[-1] - vals.mean()) / sigma
        multipliers[sector] = min(1.0 + scale * max(z, 0.0), cap)
    return multipliers


def apply_sector_stress(D_diag: np.ndarray, universe: list, constituents: pd.DataFrame,
                        multipliers: dict) -> np.ndarray:
    D_out = D_diag.copy()
    ticker_to_sector = dict(zip(constituents["ticker"], constituents["sector"]))
    for i, ticker in enumerate(universe):
        sector = ticker_to_sector.get(ticker)
        if sector is not None and sector in multipliers:
            D_out[i] *= multipliers[sector]
    return D_out


class SectorStress:
    """Inflate D_diag for sectors whose macro stress indicator is elevated."""

    def __init__(self, lookback: int = 52, scale: float = 1.0, cap: float = 3.0,
                 sector_map: dict = None):
        self.lookback, self.scale, self.cap = lookback, scale, cap
        self.sector_map = sector_map
        self._macro = None
        self._constituents = None

    def prepare(self, data: dict) -> None:
        # Each indicator as it could be read (``data.macro.available_macro``):
        # a Friday's multiplier uses Thursday's OVX, the claims released that
        # Thursday, the oil prices EIA published on Wednesday.
        macro = data.get("macro")
        if macro is not None and not macro.empty:
            sector_map = self.sector_map or DEFAULT_SECTOR_MACRO_MAP
            columns = sorted({c for c in sector_map.values() if c in macro.columns})
            macro = available_macro(macro, columns,
                                    lag=data.get("availability_lag", True))
        self._macro = macro
        self._constituents = data.get("constituents")

    def apply(self, D_diag: np.ndarray, universe: list, date) -> np.ndarray:
        if self._macro is None or self._constituents is None:
            return D_diag
        multipliers = compute_sector_stress(
            self._macro, date, sector_map=self.sector_map,
            lookback=self.lookback, scale=self.scale, cap=self.cap,
        )
        return apply_sector_stress(D_diag, universe, self._constituents, multipliers)
