"""
Idiosyncratic variance estimators: D_diag (N,) for one window, plus optional
post-processors that rescale it (sector stress).
"""
from __future__ import annotations

import hashlib
import warnings
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from .base import empirical_weekly_scale, make_registry
from .factor_models import FactorFit
from .garch import MIN_OBSERVATIONS, fit_garch_parallel, garch_variance_paths

# Floor on any weekly idiosyncratic variance: 1e-6 is a 0.1% weekly volatility,
# orders of magnitude below any real stock, so it only ever catches a degenerate
# estimate. Shared by both estimators so D means the same thing either way.
VAR_FLOOR = 1e-6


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

    Full refits are memoised in a cache keyed by the GARCH order and the exact
    training window (dates + universe) so strategies that share a window share
    them. The cache is any dict-like object — a plain dict, or
    ``pipeline.cache.DiskCache`` to share fits across processes and across runs.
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

    def _cache_key(self, train_daily, universe):
        """Key for one window's fits — every part stable across processes.

        ``hash()`` of the universe is not: Python randomises string hashing per
        interpreter, so a disk cache written by one worker would miss in the next.
        The ``"resid"`` marker records *what* was fitted; entries written when
        the models were fitted on total returns are a different key and are
        simply never read again.
        """
        universe_digest = hashlib.sha1("|".join(universe).encode("utf-8")).hexdigest()
        return ("garch", "resid", self.p, self.o, self.q,
                train_daily.index[0], train_daily.index[-1], universe_digest)

    def _refit(self, resid_daily, universe, train_daily):
        """Re-optimise the per-asset parameters on this window's residuals."""
        key = self._cache_key(train_daily, universe) if self._cache is not None else None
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
            self._refit(resid_daily, universe, train_daily)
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
        self._macro = data.get("macro")
        self._constituents = data.get("constituents")

    def apply(self, D_diag: np.ndarray, universe: list, date) -> np.ndarray:
        if self._macro is None or self._constituents is None:
            return D_diag
        multipliers = compute_sector_stress(
            self._macro, date, sector_map=self.sector_map,
            lookback=self.lookback, scale=self.scale, cap=self.cap,
        )
        return apply_sector_stress(D_diag, universe, self._constituents, multipliers)
