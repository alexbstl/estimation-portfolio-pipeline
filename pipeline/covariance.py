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
    """Components of factor model covariance at time t.

    Core fields (B, F, D_diag) define the covariance: Σ = BFB' + diag(D_diag).
    Intermediate fields carry data needed by return estimators so they can
    operate blindly — without knowing which covariance method produced them.
    """
    B: np.ndarray       # (N, K) factor loadings (None for factorless estimators)
    F: np.ndarray       # (K, K) factor covariance (None for factorless)
    D_diag: np.ndarray  # (N,) idiosyncratic variances

    # Intermediates for return estimators
    factor_returns: np.ndarray = None   # (T_w, K) weekly factor returns
    loadings: np.ndarray = None         # (N, K) PCA loadings (for daily projection)
    exposures: np.ndarray = None        # (T, N, K) time-varying exposures (Kalman/OLS/PCA)
    universe: list = None               # ticker list (ordered same as B rows)

    # Number of "primary" factors (e.g., PCA factors before any stacking).
    # When a covariance estimator absorbs extra structure into B/F (e.g., POET
    # residual factors), K_total > K_primary.  Return estimators that model
    # dynamics (Kalman, macro_kalman) should use only the first K_primary factors
    # for state estimation, then project through the full B for asset-space mu.
    # If None, K_primary == K_total (no stacking).
    K_primary: int = None

    # Optional custom daily factor return projection (e.g. for FWL which needs
    # ETF daily returns + residual PCA projection, not just asset @ loadings).
    _daily_factor_fn: object = None

    def get_daily_factor_returns(self, train_daily: pd.DataFrame) -> np.ndarray:
        """Project daily asset returns → (T_d, K) factor returns.

        Default: asset returns @ PCA loadings.
        Override via _daily_factor_fn for estimators that need custom projection
        (e.g. FWL: ETF daily returns + residual PCA on daily residuals).
        """
        if self._daily_factor_fn is not None:
            return self._daily_factor_fn(train_daily)
        if self.loadings is None:
            raise ValueError("CovEstimate has no loadings — cannot compute daily factor returns")
        if self.universe is not None:
            daily_vals = train_daily[self.universe].fillna(0).values
        else:
            daily_vals = train_daily.fillna(0).values
        return daily_vals @ self.loadings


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


def list_covariance_estimators() -> list[str]:
    """Return sorted list of registered covariance estimator names."""
    return sorted(_ESTIMATOR_REGISTRY)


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
from .covariance_poet import POETEstimator  # noqa: E402
from .covariance_fwl import HybridFWLEstimator  # noqa: E402
