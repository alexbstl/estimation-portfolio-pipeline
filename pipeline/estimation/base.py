"""
Covariance estimation contract.

Every covariance estimator produces a ``CovEstimate`` for a training window:

    Sigma_t = B_t F_t B_t' + diag(D_diag)

Return estimators consume the ``CovEstimate`` blindly — they never know which
factor model, exposure filter, or variance model produced it. Nor do they take
their *own* factor space from it: that arrives separately as an ``AlphaBasis``
(``pipeline/returns/basis.py``), which is built from this estimate by default
and from a factor model of the alpha model's own when ``returns.basis`` is set.

Two ways to plug in:

* Compose the built-in components (see ``composite.FactorCovarianceEstimator``)
  by choosing ``factor_model`` / ``exposure`` / ``factor_cov`` / ``idiosyncratic``
  / ``residual`` methods in the spec.
* Register a whole estimator with ``@register_estimator("name")``. The decorated
  object is either a plain function ``spec -> CovarianceEstimator`` (what the
  built-in presets do), or a ``CovarianceEstimator`` subclass, in which case it
  is instantiated with the ``CovarianceSpec``'s *fields* as keyword arguments,
  filtered to its ``__init__`` signature (see ``instantiate``).
"""
from __future__ import annotations

import inspect
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class CovEstimate:
    """Components of the factor-model covariance at time t.

    Core fields (B, F, D_diag) define Sigma = B F B' + diag(D_diag).
    The remaining fields describe the factor space those were built in, and are
    what ``AlphaBasis.from_cov_estimate`` reads to make the *default* alpha
    basis — the one that reproduces the pre-``returns.basis`` behaviour.
    """
    B: np.ndarray               # (N, K) factor exposures at t
    F: np.ndarray               # (K, K) factor covariance
    D_diag: np.ndarray          # (N,) idiosyncratic variances

    factor_returns: np.ndarray = None   # (T_w, K) weekly factor returns over the window
    loadings: np.ndarray = None         # (N, K) asset -> factor projection (daily projection, raw exposures)
    exposures: np.ndarray = None        # (T_w, N, K) time-varying exposures, or None
    universe: list = None               # tickers, same order as rows of B

    # Number of "primary" factors. When a residual-structure step stacks extra
    # factors into B/F (e.g. POET), K_total > K_primary. Dynamic return
    # estimators (Kalman family, macro) model only the first K_primary factors,
    # zero-pad to K_total, and project through the full B.
    K_primary: int = None

    # The factor model's own names for the K columns of B, or None when the
    # estimate has no names to give. A composed estimator passes
    # ``FactorFit.names`` through; the eigenframe presentation clears it again,
    # because its directions are mixtures of the named columns and none of them
    # is any one of them. What reads the names: ``AlphaBasis.from_cov_estimate``
    # and, through it, ``AlphaBasis.primary_factor_names`` — the column labels
    # of ``backtest/factor_forecast.parquet``, the keys an adaptive
    # controller's per-factor state is carried on, and the identities
    # ``factor_premia`` needs to know which column is a style and which is a
    # residual PC.
    factor_names: list = None

    # (K,) bool: which factors the window-end cross-section actually supports,
    # or None for "all of them". Only a model with dummy exposures that switch
    # on and off reports it (``FactorFit.live_now``): a sub-industry below its
    # member threshold at this date has an all-zero exposure column, so F's
    # entry for it is a forecast about a factor that does not exist here and
    # its realized return is a structural zero. The risk diagnostics report
    # both as NaN rather than scoring one artefact against the other. A
    # rotation into the eigenframe drops it — the frame's directions are
    # mixtures and none of them is any one dummy.
    factor_live: np.ndarray = None

    # What a post-processing step did to this estimate, for the diagnostics —
    # e.g. the volatility regime adjustment's ``vra_lambda`` (see
    # ``calibration.py``). The backtest copies the ``vra_*`` keys into the risk
    # diagnostics row.
    meta: dict = field(default_factory=dict)

    # Optional custom daily projection (e.g. FWL: ETF daily returns + residual PCA).
    _daily_factor_fn: Optional[Callable] = None

    # Optional custom realization of one week's factor returns — the factor
    # model's own ``FactorFit.realize_factor_returns``, carried through so the
    # risk diagnostics can score diag(F) against it.
    _realized_factor_fn: Optional[Callable] = None

    def get_daily_factor_returns(self, train_daily: pd.DataFrame) -> np.ndarray:
        """Project daily asset returns -> (T_d, K) daily factor returns.

        Same projection as ``FactorFit.daily_factor_returns``, but through the
        estimate's own ``loadings``, which a residual step (POET) may have
        widened to K_total columns.
        """
        if self._daily_factor_fn is not None:
            return self._daily_factor_fn(train_daily)
        if self.loadings is None:
            raise ValueError("CovEstimate has no loadings — cannot compute daily factor returns")
        return project_daily(train_daily, self.universe, self.loadings)

    def realize_factor_returns(self, r_next) -> np.ndarray:
        """One week of asset returns -> the factor returns the model assigns it.

        The factor model's own ``FactorFit.realize_factor_returns`` when the
        estimator passed it through (every composed estimator does), so that the
        risk diagnostics score ``diag(F)`` against the object F is the variance
        of, whatever the loadings look like. Otherwise the projection
        ``r_next @ loadings`` — exact for orthonormal loadings, indicative
        at best for anything else.

        ``r_next`` is aligned to ``universe``; the result is K_primary long for
        a composed estimator, which may be shorter than ``loadings`` has columns
        after a residual step (POET) stacked extra factors on. An estimate with
        neither a callable nor loadings has no factor space to realize into and
        returns nothing, which leaves those diagnostics columns NaN rather than
        failing a backtest over a diagnostic.
        """
        if self._realized_factor_fn is not None:
            return np.asarray(self._realized_factor_fn(r_next), dtype=float)
        if self.loadings is None:
            return np.zeros(0)
        return np.nan_to_num(np.asarray(r_next, dtype=float)) @ self.loadings


# A weekly variance is five daily variances *if* daily returns are serially
# uncorrelated. That is the fixed reference scale, used directly wherever a
# daily quantity has to be reported weekly with no window to measure on — the
# return estimators (``pipeline/returns/factor_state.py``, ``macro_kalman``,
# which scale a mean, not a variance) and as the fallback below.
DAILY_TO_WEEKLY = 5.0

# Bounds on a *measured* daily-to-weekly variance scale. Real daily returns are
# mildly mean-reverting, so a week of them adds up to less than five daily
# variances: on 2025 windows the realised ratio is around 4. The floor of 1
# says a week cannot be less variable than one day of it; the ceiling of 10 is
# twice the i.i.d. value, past which the ratio is a short-sample artefact
# rather than serial correlation.
WEEKLY_SCALE_BOUNDS = (1.0, 10.0)


def empirical_weekly_scale(weekly, daily, bounds=WEEKLY_SCALE_BOUNDS) -> np.ndarray:
    """Per-column ``var(weekly) / var(daily)`` over one window, clipped to ``bounds``.

    The GARCH components forecast a *daily* variance and have to report a
    weekly one. Multiplying by ``DAILY_TO_WEEKLY`` assumes the five daily
    returns in a week are uncorrelated; measuring the ratio on the window
    instead lets the data say how much of a week's variance the daily series
    actually accumulates, which corrects the level of the forecast without
    touching its timing.

    ``weekly`` is (T_w, n) and ``daily`` (T_d, n) — the same n series, the same
    window. A column whose daily variance is zero (a constant series) gets
    ``DAILY_TO_WEEKLY``, there being nothing to measure.
    """
    var_weekly = np.var(np.asarray(weekly, dtype=float), axis=0, ddof=1)
    var_daily = np.var(np.asarray(daily, dtype=float), axis=0, ddof=1)
    ratio = np.where(var_daily > 0, var_weekly / np.where(var_daily > 0, var_daily, 1.0),
                     DAILY_TO_WEEKLY)
    return np.clip(ratio, *bounds)


def project_daily(train_daily: pd.DataFrame, universe, loadings) -> np.ndarray:
    """The default daily projection: ``train_daily[universe].fillna(0) @ loadings``.

    ``universe`` may be None, in which case the frame's own columns are used in
    their existing order.
    """
    cols = universe if universe is not None else train_daily.columns
    return train_daily[cols].fillna(0).values @ loadings


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class CovarianceEstimator(ABC):
    """Walk-forward covariance estimator."""

    def prepare_walk_forward(self, data: dict, cache=None) -> None:
        """Called once before the walk-forward loop with the full data dict.

        ``cache`` is a dict-like fit cache (a dict, or
        ``pipeline.cache.DiskCache``) or None for no caching.
        """

    @abstractmethod
    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        """Estimate on a training window; return the estimate at the window end."""

    @property
    @abstractmethod
    def n_factors(self) -> int:
        """Nominal number of factors (used for the minimum-universe check)."""


# ---------------------------------------------------------------------------
# Registry helpers (shared by the whole-estimator and component registries)
# ---------------------------------------------------------------------------

def make_registry(kind: str):
    """Create a (register, build, list) triple for a named registry.

    ``register(name)`` decorates a class or a builder function.
    ``build(name, spec)`` instantiates it: a class receives keyword arguments
    taken from ``spec`` (a dataclass or dict) filtered to its ``__init__``
    signature; a function receives ``spec`` itself.
    """
    registry: dict[str, Callable] = {}

    def register(name: str):
        def decorator(obj):
            if name in registry:
                raise ValueError(f"{kind} {name!r} already registered by "
                                 f"{getattr(registry[name], '__name__', registry[name])}")
            registry[name] = obj
            return obj
        return decorator

    def build(name: str, spec=None, **extra):
        if name not in registry:
            raise ValueError(f"Unknown {kind} {name!r}. Registered: {sorted(registry)}")
        obj = registry[name]
        if inspect.isclass(obj):
            return instantiate(obj, spec, **extra)
        return obj(spec, **extra) if extra else obj(spec)

    def list_registered() -> list[str]:
        return sorted(registry)

    return register, build, list_registered


_NO_DEFAULT = object()


def instantiate(cls, spec=None, **extra):
    """Instantiate ``cls`` from a spec dataclass/dict, keeping only accepted kwargs.

    The spec's ``params`` mapping is flattened into the keyword arguments, so a
    custom implementation can take arguments the sub-spec does not declare. A
    declared field wins over a ``params`` key of the same name — it is the
    explicit one. The ``method`` field (the registry key) is always dropped.

    Keys the constructor does not accept are dropped, and dropping warns unless
    it is the harmless case: a declared field still at its dataclass default
    (deep-merged specs always carry settings meant for other implementations,
    e.g. ``q_scale`` reaching ``OLSExposures``). A ``params`` key, or a field
    someone deliberately set, would silently not apply — so it warns.
    """
    declared, defaults = {}, {}
    if spec is not None:
        if is_dataclass(spec):
            declared = {f.name: getattr(spec, f.name) for f in fields(spec)}
            blank = type(spec)()          # the sub-spec's own defaults
            defaults = {f.name: getattr(blank, f.name) for f in fields(spec)}
        else:
            declared = dict(spec)
    declared.update(extra)
    declared.pop("method", None)
    from_params = declared.pop("params", None) or {}

    kwargs = {**from_params, **declared}
    accepted = inspect.signature(cls).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        return cls(**kwargs)

    dropped = [k for k in kwargs if k not in accepted]
    surprising = [k for k in dropped
                  if k not in declared or kwargs[k] != defaults.get(k, _NO_DEFAULT)]
    if surprising:
        warnings.warn(
            f"{cls.__name__} does not accept {surprising} — dropped. "
            f"It accepts: {sorted(accepted)}.",
            UserWarning, stacklevel=2,
        )
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})


register_estimator, _build_registered, list_covariance_estimators = make_registry("covariance estimator")


def build_covariance_estimator(spec) -> CovarianceEstimator:
    """Instantiate the estimator registered under ``spec.method``."""
    from . import presets  # noqa: F401 — registers the built-in presets
    return _build_registered(spec.method, spec)
