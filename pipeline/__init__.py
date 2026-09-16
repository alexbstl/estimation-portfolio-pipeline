"""
Factor model portfolio pipeline.

    from pipeline import DataConfig, load_data, build_covariance_estimator, run_walk_forward

Covariance estimation lives in ``pipeline.estimation`` (composable factor
model / exposure / factor-covariance / idiosyncratic / residual components),
return estimation in ``pipeline.returns``, and experiment specs in
``pipeline.specs``. ``run_experiment.py`` wires them together.
"""
from .estimation import (
    CovEstimate,
    CovarianceEstimator,
    register_estimator,
    build_covariance_estimator,
    list_covariance_estimators,
)
from .backtest import run_walk_forward
from .metrics import performance_metrics
from .evaluation import evaluate, relative_metrics
from .data import DataConfig, collect_data, load_data, update_data

__all__ = [
    "CovEstimate",
    "CovarianceEstimator",
    "register_estimator",
    "build_covariance_estimator",
    "list_covariance_estimators",
    "run_walk_forward",
    "performance_metrics",
    "evaluate",
    "relative_metrics",
    "DataConfig",
    "collect_data",
    "load_data",
    "update_data",
]
