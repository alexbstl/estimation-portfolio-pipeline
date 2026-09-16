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
from arch import arch_model
from joblib import Parallel, delayed

from .base import make_registry
from .factor_models import FactorFit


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

        The panel, when available, is used by filter-based exposure estimators as
        per-period observation noise.
        """


register_idio_estimator, build_idio_estimator, list_idio_estimators = make_registry("idiosyncratic variance estimator")


# ---------------------------------------------------------------------------
# GARCH
# ---------------------------------------------------------------------------

def fit_garch_single(ticker, daily_returns, p=1, o=0, q=1, starting_values=None):
    try:
        r = daily_returns[ticker].dropna() * 100
        if len(r) < 100:
            return ticker, None, None
        model = arch_model(r, vol="GARCH", p=p, o=o, q=q, rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=False, starting_values=starting_values)
        cond_var = res.conditional_volatility ** 2 / 100 ** 2
        return ticker, cond_var, res.params.values.copy()
    except Exception:
        return ticker, None, None


def fit_garch_parallel(tickers, daily_returns, p=1, o=0, q=1, n_jobs=-1, prev_params=None):
    """Fit per-asset GARCH in parallel. ``prev_params`` warm-starts each fit."""
    prev = prev_params or {}
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(fit_garch_single)(t, daily_returns, p, o, q, prev.get(t))
        for t in tickers
    )
    garch_vars, new_params = {}, {}
    for ticker, cond_var, params in results:
        if cond_var is not None:
            garch_vars[ticker] = cond_var
            new_params[ticker] = params
    return pd.DataFrame(garch_vars), new_params


def aggregate_garch_weekly(garch_daily: pd.DataFrame, weekly_index) -> pd.DataFrame:
    return garch_daily.resample("W-FRI").mean().reindex(weekly_index).ffill()


@register_idio_estimator("garch")
class GarchIdioVar(IdioVarEstimator):
    """Per-asset (GJR-)GARCH on daily returns, aggregated to weekly variance.

    Refit every ``refit_freq`` walk-forward steps; between refits the last
    fitted panel is reused. Fits are memoised in a cache keyed by the GARCH
    order and the exact training window (dates + universe) so strategies that
    share a window share the fits. The cache is any dict-like object — a plain
    dict, or ``pipeline.cache.DiskCache`` to share fits across processes and
    across runs.
    """

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, refit_freq: int = 13, n_jobs: int = -1):
        self.p, self.o, self.q = p, o, q
        self.refit_freq = refit_freq
        self.n_jobs = n_jobs
        self._cache = None
        self._params = None
        self._weekly = None
        self._last_refit = -refit_freq

    def prepare(self, data, cache=None):
        self._cache = cache
        self._params = None
        self._weekly = None
        self._last_refit = -self.refit_freq

    def _cache_key(self, train_daily, universe):
        """Key for one window's fits — every part stable across processes.

        ``hash()`` of the universe is not: Python randomises string hashing per
        interpreter, so a disk cache written by one worker would miss in the next.
        """
        universe_digest = hashlib.sha1("|".join(universe).encode("utf-8")).hexdigest()
        return ("garch", self.p, self.o, self.q,
                train_daily.index[0], train_daily.index[-1], universe_digest)

    def estimate(self, train_weekly, train_daily, fit, date, step):
        universe = list(train_weekly.columns)
        N = len(universe)

        if step - self._last_refit >= self.refit_freq:
            key = self._cache_key(train_daily, universe) if self._cache is not None else None
            if key is not None and key in self._cache:
                self._params, self._weekly = self._cache[key]
            else:
                garch_daily, self._params = fit_garch_parallel(
                    universe, train_daily, p=self.p, o=self.o, q=self.q,
                    n_jobs=self.n_jobs, prev_params=self._params,
                )
                self._weekly = aggregate_garch_weekly(garch_daily, train_weekly.index)
                if key is not None:
                    self._cache[key] = (self._params, self._weekly)
            self._last_refit = step

        if self._weekly is not None and date in self._weekly.index:
            common = self._weekly.columns.intersection(universe)
            D_diag = self._weekly.loc[date, common].reindex(universe).fillna(1e-4).values
        else:
            D_diag = np.ones(N) * 1e-4
        return D_diag, self._weekly


@register_idio_estimator("sample")
class SampleIdioVar(IdioVarEstimator):
    """Sample variance of the factor model's weekly residuals over the window."""

    def __init__(self, floor: float = 1e-6):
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
