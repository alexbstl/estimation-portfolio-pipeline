"""
Covariance estimation contract.

Every covariance estimator produces a ``CovEstimate`` for a training window:

    Sigma_t = B_t F_t B_t' + diag(D_diag)

Return estimators consume the ``CovEstimate`` blindly — they never know which
factor model, exposure filter, or variance model produced it.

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
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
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
    The remaining fields carry what return estimators need.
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

    # Optional custom daily projection (e.g. FWL: ETF daily returns + residual PCA).
    _daily_factor_fn: Optional[Callable] = None

    def get_daily_factor_returns(self, train_daily: pd.DataFrame) -> np.ndarray:
        """Project daily asset returns -> (T_d, K) daily factor returns."""
        if self._daily_factor_fn is not None:
            return self._daily_factor_fn(train_daily)
        if self.loadings is None:
            raise ValueError("CovEstimate has no loadings — cannot compute daily factor returns")
        cols = self.universe if self.universe is not None else train_daily.columns
        return train_daily[cols].fillna(0).values @ self.loadings


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class CovarianceEstimator(ABC):
    """Walk-forward covariance estimator."""

    def prepare_walk_forward(self, data: dict, garch_cache=None) -> None:
        """Called once before the walk-forward loop with the full data dict.

        ``garch_cache`` is a dict-like fit cache (a dict, or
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


def instantiate(cls, spec=None, **extra):
    """Instantiate ``cls`` from a spec dataclass/dict, keeping only accepted kwargs.

    The ``method`` field (the registry key) is always dropped. Unknown keys are
    silently ignored so that deep-merged specs can carry parameters for other
    implementations.
    """
    params = {}
    if spec is not None:
        if is_dataclass(spec):
            params = {f.name: getattr(spec, f.name) for f in fields(spec)}
        else:
            params = dict(spec)
    params.update(extra)
    params.pop("method", None)

    sig = inspect.signature(cls)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return cls(**params)
    return cls(**{k: v for k, v in params.items() if k in sig.parameters})


register_estimator, _build_registered, list_covariance_estimators = make_registry("covariance estimator")


def build_covariance_estimator(spec) -> CovarianceEstimator:
    """Instantiate the estimator registered under ``spec.method``."""
    from . import presets  # noqa: F401 — registers the built-in presets
    return _build_registered(spec.method, spec)
