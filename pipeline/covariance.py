"""Compatibility shim — the covariance contract now lives in ``pipeline.estimation``."""
from .estimation import (  # noqa: F401
    CovEstimate, CovarianceEstimator, register_estimator,
    build_covariance_estimator, list_covariance_estimators,
)
