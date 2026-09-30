"""
Return estimation module.

Provides:
  - ReturnEstimator ABC: base class for all return estimators
  - ReturnEstimate: output dataclass (mu vector + the correction channels)
  - AlphaBasis: the factor space an estimator forecasts in, a separate input
    from the risk model's CovEstimate (see ``basis.py``)
  - Registry: @register_return_estimator / build_return_estimator
  - The estimators: ``macro_kalman`` (the deployed alpha), ``risk_only``
    (zero mu), ``factor_premia`` and ``conditional_premia``, and Stage D's
    three stock signals ``residual_momentum``, ``industry_momentum`` and
    ``earnings_drift``. The earlier
    Kalman / Black-Litterman / adaptive-controller family was scored and
    removed; see ``docs/decisions.md``.
"""
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class RankKCorrection:
    """An asset-space covariance correction, kept factored as ``L C L'``.

    A controller measures its error in the *alpha* basis. When that basis is
    the risk model's own (the default), the error covariance can simply be
    added to ``F`` — same space, same columns. When the alpha basis is a
    different factor model, it cannot: ``F_correction`` would be a (K_alpha,
    K_alpha) block added to a (K_risk, K_risk) matrix whose columns mean
    something else. The honest statement is then in asset space, and this is
    it: ``Sigma += L C L'`` with ``L`` the alpha basis's loadings.

    It is kept in factored form rather than as the dense (N, N) product because
    the optimizer's objective is written on ``(B, F, D_diag)``, not on Sigma:
    ``pipeline.backtest.stack_correction`` reaches it by widening ``B`` with
    ``L`` and ``F`` with ``C``, which needs exactly these two pieces.

    ``C`` is projected to the nearest PSD matrix on construction — a covariance
    correction that lowered risk in some direction would hand the optimizer a
    free lunch — and says so when that changes anything.
    """

    L: np.ndarray            # (N, K_alpha) alpha-basis loadings
    C: np.ndarray            # (K_alpha, K_alpha) symmetric PSD

    def __post_init__(self):
        C = (np.asarray(self.C, dtype=float) + np.asarray(self.C, dtype=float).T) / 2
        eigvals, eigvecs = np.linalg.eigh(C)
        if eigvals.min() < -1e-12:
            warnings.warn(
                f"Sigma_correction is not PSD (min eigenvalue "
                f"{eigvals.min():.3e}) — clipping its negative eigenvalues at 0.",
                UserWarning, stacklevel=3,
            )
            C = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        self.C = C

    def to_dense(self) -> np.ndarray:
        """The (N, N) term itself. For diagnostics; the loop uses the factors."""
        return self.L @ self.C @ self.L.T


@dataclass
class ReturnEstimate:
    """Output of a return estimator.

    Besides mu, an estimator may steer the other inputs of the optimizer
    objective. Those travel as named fields, not as dictionary keys — the
    backtest loop reads them directly (see ``pipeline.backtest``).

    Attributes
    ----------
    mu : (N,) expected asset returns — always in asset space.
    meta : diagnostics only (``a_used``, ``phi_norm``, filtered series, ...).
        Nothing in the pipeline changes behaviour based on ``meta``.
    F_correction : (K, K) additive term for the factor covariance, or None.
        The backtest applies ``F += F_correction`` before building Sigma. It is
        in the *risk* model's factor space, so an estimator may only emit it
        when it forecast in that space — i.e. when ``basis.is_risk_model``.
    Sigma_correction : a ``RankKCorrection``, or None. The same estimation risk
        stated in asset space, for a controller whose alpha basis is *not* the
        risk model's. The backtest stacks it into ``(B, F)``, which adds
        ``L C L'`` to Sigma exactly. An estimator emits one or the other, never
        both.
    D_correction : (N,) additive term for the idiosyncratic variances, or None.
        The backtest applies ``D_diag += D_correction``. Already asset-space,
        so it is the same either way.
    ra_multiplier : scalar multiplying the risk aversion for this step, or None.
        Composes with the VIX-conditioned dynamic RA: ``RA *= ra_multiplier``.
    factor_forecast : (K_primary,) expected *factor* returns in the alpha
        basis, or None. This is the ``f_hat`` of ``mu = L f_hat``: the thing a
        factor-timing estimator actually forecasts, before the loadings turn it
        into a statement about assets. Nothing in the pipeline reads it — it is
        written to ``backtest/factor_forecast.parquet`` and scored against the
        realized factor returns of the following weeks
        (``pipeline/alpha_diagnostics.py``), which is the only way to ask
        whether the signal or its implementation is what fails.

        It is a named field rather than a ``meta`` key because it has a
        contract: the entries are in the order of
        ``AlphaBasis.primary_factor_names()``, and they are the forecast the
        estimator's own mu was built from — an estimator that adds a
        factor-space correction on top reports the *sum*. An estimator that
        does not forecast in factor space (``risk_only``) leaves it None and no
        file is written for that strategy.
    """
    mu: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    F_correction: Optional[np.ndarray] = None
    D_correction: Optional[np.ndarray] = None
    ra_multiplier: Optional[float] = None
    Sigma_correction: Optional[RankKCorrection] = None
    factor_forecast: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# ABC
# ---------------------------------------------------------------------------

class ReturnEstimator(ABC):
    """Base class for return estimators.

    Each estimator takes a CovEstimate (covariance output), an ``AlphaBasis``
    (the factor space to forecast in) and training data, and produces a
    ReturnEstimate (expected asset returns mu).

    The estimator is blind to how the covariance was produced — and, since the
    basis arrives separately, it no longer has to take its factor space from it
    either. See ``pipeline/returns/basis.py``.
    """

    @property
    def requires_factors(self) -> bool:
        """Whether this estimator needs factor structure (B, factor_returns).

        If True, incompatible with factorless covariance estimators (e.g., sample_covariance).
        Override to False for asset-space estimators (``risk_only``).
        """
        return True

    def prepare(self, data: dict) -> None:
        """Read whatever this estimator needs from the whole data dict, once per run.

        Called by the walk-forward loop before the first window, with the same
        ``data`` the covariance estimator's ``prepare_walk_forward`` gets. The
        default does nothing: every estimator that forecasts from the window it
        is handed needs nothing else. The Stage D stock signals use it for the
        inputs a training window does not carry — the sub-industry labels and
        market caps (``industry_momentum``) and the quarterly earnings panel
        (``earnings_drift``) — so that a missing input is a sentence at setup
        rather than an error forty windows in.
        """
        return None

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
            ``basis`` : AlphaBasis — the factor space to forecast in: factor
                returns, loadings, observation noise, ``K_primary`` and the
                daily projection. The backtest loop always passes one; when it
                is absent (a direct call) ``basis_for`` falls back to the risk
                model's own factors, which is what the estimators read off the
                ``CovEstimate`` before the basis existed.
            ``macro`` : DataFrame or None, for the macro-aware estimators.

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
    inherited by a ``risk_only`` strategy, say) legitimately carries a block of
    keys meant for a different estimator, and warning on those would be noise.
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

from .basis import AlphaBasis, basis_for
from .macro_cols import DEFAULT_MACRO_COLS
from .risk_only import RiskOnlyEstimator
from .macro_kalman import MacroKalmanEstimator
from .factor_premia import FactorPremiaEstimator
from .conditional_premia import ConditionalPremiaEstimator
from .stock_signals import IndustryMomentumEstimator, ResidualMomentumEstimator
from .earnings_drift import EarningsDriftEstimator

__all__ = [
    "AlphaBasis",
    "basis_for",
    "DEFAULT_MACRO_COLS",
    "RankKCorrection",
    "ReturnEstimate",
    "ReturnEstimator",
    "register_return_estimator",
    "build_return_estimator",
    "list_return_estimators",
    "RiskOnlyEstimator",
    "MacroKalmanEstimator",
    "FactorPremiaEstimator",
    "ConditionalPremiaEstimator",
    "ResidualMomentumEstimator",
    "IndustryMomentumEstimator",
    "EarningsDriftEstimator",
]
