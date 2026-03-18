"""
Pluggable covariance estimation for the factor model pipeline.

All estimators produce (B_t, F_t, D_diag) at each rebalance date,
which combine into Σ_t = B_t F_t B_t' + diag(D_diag).

Estimators are registered via the @register_estimator decorator and selected
by the covariance_method config field. To add a new estimator without touching
package source:

    from pipeline.covariance import register_estimator, CovarianceEstimator, CovEstimate

    @register_estimator("my_method")
    class MyEstimator(CovarianceEstimator):
        ...

    # Then use: FilterConfig(covariance_method="my_method")
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PipelineConfig


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class CovEstimate:
    """Components of factor model covariance at time t."""
    B: np.ndarray       # (N, K) factor loadings
    F: np.ndarray       # (K, K) factor covariance
    D_diag: np.ndarray  # (N,) idiosyncratic variances
    mu_factor: np.ndarray = None         # (K,) Kalman filtered expected factor returns
    mu_factor_robust: np.ndarray = None  # (K,) robust Student-t Kalman expected factor returns
    mu_asset: np.ndarray = None          # (N,) per-asset expected returns (Luenberger)
    mu_asset_dk: np.ndarray = None       # (N,) dual Kalman: B @ C_t @ μ_t
    mu_asset_robust_dk: np.ndarray = None  # (N,) robust dual Kalman: B @ C_t @ μ_t (Student-t VB)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class CovarianceEstimator(ABC):
    """Base class for covariance estimation strategies."""

    @abstractmethod
    def fit(self, cfg: PipelineConfig, data: dict, factors: dict,
            filtered: dict) -> None:
        """Fit on full dataset (in-sample). Called once before estimate() loop."""
        ...

    @abstractmethod
    def estimate(self, date) -> CovEstimate:
        """Return covariance components for a given date (in-sample)."""
        ...

    @abstractmethod
    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        """Re-estimate on a training window (walk-forward). Returns estimate at window end."""
        ...

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig, garch_cache: dict = None):
        """Optional setup before walk-forward loop. Default is no-op."""
        pass

    @property
    @abstractmethod
    def n_factors(self) -> int:
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ESTIMATOR_REGISTRY: dict[str, type] = {}


def register_estimator(method_name: str):
    """Decorator to register a CovarianceEstimator under a covariance_method name.

    Example
    -------
    @register_estimator("my_method")
    class MyEstimator(CovarianceEstimator):
        ...

    # Select via config:
    FilterConfig(covariance_method="my_method")
    """
    def decorator(cls):
        if method_name in _ESTIMATOR_REGISTRY:
            existing = _ESTIMATOR_REGISTRY[method_name].__name__
            raise ValueError(
                f"covariance_method {method_name!r} already registered by {existing}. "
                f"Use a different name or unregister it first."
            )
        _ESTIMATOR_REGISTRY[method_name] = cls
        return cls
    return decorator


def build_estimator(cfg: PipelineConfig) -> CovarianceEstimator:
    """Factory: instantiate the registered estimator for cfg.filtering.covariance_method."""
    method = cfg.filtering.covariance_method
    if method not in _ESTIMATOR_REGISTRY:
        available = sorted(_ESTIMATOR_REGISTRY)
        raise ValueError(
            f"Unknown covariance_method: {method!r}. "
            f"Registered: {available}"
        )
    return _ESTIMATOR_REGISTRY[method](cfg)


# ---------------------------------------------------------------------------
# Load built-in implementations — triggers @register_estimator decorators.
# Must happen after registry is defined above.
# ---------------------------------------------------------------------------

from .covariance_estimation_methods import FactorModelEstimator  # noqa: E402
