"""
Return estimation module.

Provides:
  - ReturnEstimator ABC: base class for all return estimators
  - ReturnEstimate: output dataclass (mu vector)
  - Registry: @register_return_estimator / build_return_estimator
  - Concrete implementations for all mu_source types
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class ReturnEstimate:
    """Output of a return estimator.

    Besides mu, an estimator may steer the three other inputs of the optimizer
    objective. Those travel as named fields, not as dictionary keys — the
    backtest loop reads them directly (see ``pipeline.backtest``).

    Attributes
    ----------
    mu : (N,) expected asset returns — always in asset space.
    meta : diagnostics only (``a_used``, ``phi_norm``, filtered series, ...).
        Nothing in the pipeline changes behaviour based on ``meta``.
    F_correction : (K, K) additive term for the factor covariance, or None.
        The backtest applies ``F += F_correction`` before building Sigma.
    D_correction : (N,) additive term for the idiosyncratic variances, or None.
        The backtest applies ``D_diag += D_correction``.
    ra_multiplier : scalar multiplying the risk aversion for this step, or None.
        Composes with the VIX-conditioned dynamic RA: ``RA *= ra_multiplier``.
    """
    mu: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    F_correction: Optional[np.ndarray] = None
    D_correction: Optional[np.ndarray] = None
    ra_multiplier: Optional[float] = None


# ---------------------------------------------------------------------------
# ABC
# ---------------------------------------------------------------------------

class ReturnEstimator(ABC):
    """Base class for return estimators.

    Each estimator takes a CovEstimate (covariance output) plus training data
    and produces a ReturnEstimate (expected asset returns mu).

    The estimator is blind to how the covariance was produced.
    """

    @property
    def requires_factors(self) -> bool:
        """Whether this estimator needs factor structure (B, factor_returns).

        If True, incompatible with factorless covariance estimators (e.g., sample_covariance).
        Override to False for asset-space estimators (BL, risk_only).
        """
        return True

    @abstractmethod
    def estimate(
        self,
        cov_est,  # CovEstimate — imported lazily to avoid circular imports
        train_weekly: pd.DataFrame,
        train_daily: Optional[pd.DataFrame],
        date,
        step: int,
        **kwargs,
    ) -> ReturnEstimate:
        """Produce μ_t given covariance estimate and training data.

        Parameters
        ----------
        cov_est : CovEstimate
            Covariance estimate for this window (B, F, D_diag, intermediates).
        train_weekly : DataFrame (T_w, N)
            Weekly returns for the training window.
        train_daily : DataFrame (T_d, N) or None
            Daily returns for the training window (None if not available).
        date : datetime-like
            Current rebalance date.
        step : int
            Walk-forward step index.
        **kwargs
            Additional data (e.g., macro=DataFrame for macro-aware estimators).

        Returns
        -------
        ReturnEstimate
            Expected asset returns (N,) and optional metadata.
        """
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_RETURN_ESTIMATOR_REGISTRY: Dict[str, type] = {}


def register_return_estimator(name: str):
    """Decorator to register a ReturnEstimator subclass."""
    def decorator(cls):
        if not issubclass(cls, ReturnEstimator):
            raise TypeError(f"{cls.__name__} must subclass ReturnEstimator")
        _RETURN_ESTIMATOR_REGISTRY[name] = cls
        return cls
    return decorator


def build_return_estimator(name: str, params: dict = None) -> ReturnEstimator:
    """Instantiate a registered return estimator by name.

    Extra keys in params that are not accepted by the estimator's __init__
    are silently dropped (allows deep-merge of defaults across estimator types).
    Unlike ``pipeline.estimation.base.instantiate``, this does not warn about the
    drop: a single ``returns.params`` block is the whole parameter set for the
    estimator, so a strategy that switches method (``macro_kalman`` defaults
    inherited by a ``bl`` strategy, say) legitimately carries a block of keys
    meant for a different estimator, and warning on those would be noise.
    """
    import inspect

    if name not in _RETURN_ESTIMATOR_REGISTRY:
        available = ", ".join(sorted(_RETURN_ESTIMATOR_REGISTRY.keys()))
        raise ValueError(f"Unknown return estimator '{name}'. Available: {available}")
    cls = _RETURN_ESTIMATOR_REGISTRY[name]
    if not params:
        return cls()
    # If the class doesn't define its own __init__, pass no args
    if "__init__" not in cls.__dict__:
        return cls()
    sig = inspect.signature(cls.__init__)
    valid_keys = {p.name for p in sig.parameters.values() if p.name != "self"}
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_keyword:
        filtered = params
    else:
        filtered = {k: v for k, v in params.items() if k in valid_keys}
    return cls(**filtered)


def list_return_estimators() -> list:
    """Return sorted list of registered return estimator names."""
    return sorted(_RETURN_ESTIMATOR_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Import concrete estimators to trigger registration
# ---------------------------------------------------------------------------

from .factor_state import FactorStateEstimator
from .factor_kalman import FactorKalmanEstimator
from .robust_kalman import RobustKalmanEstimator
from .dual_kalman import DualKalmanEstimator
from .robust_dual_kalman import RobustDualKalmanEstimator
from .luenberger import LuenbergerEstimator
from .black_litterman import BLEstimator
from .risk_only import RiskOnlyEstimator
from .adaptive_filter import AdaptiveFilterEstimator
from .l1_adaptive import L1AdaptiveEstimator
from .macro_kalman import MacroKalmanEstimator

__all__ = [
    "ReturnEstimate",
    "ReturnEstimator",
    "register_return_estimator",
    "build_return_estimator",
    "list_return_estimators",
    "FactorStateEstimator",
    "FactorKalmanEstimator",
    "RobustKalmanEstimator",
    "DualKalmanEstimator",
    "RobustDualKalmanEstimator",
    "LuenbergerEstimator",
    "BLEstimator",
    "RiskOnlyEstimator",
    "AdaptiveFilterEstimator",
    "L1AdaptiveEstimator",
    "MacroKalmanEstimator",
]
