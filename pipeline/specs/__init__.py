"""
Experiment specification module.

Provides dataclasses and loaders for spec-driven pipeline configuration.
"""
from .schema import (
    BacktestSpec,
    ConstraintsSpec,
    CovarianceSpec,
    DataSpec,
    DynamicRASpec,
    ExperimentSpec,
    ExposureSpec,
    FactorSpec,
    IdiosyncraticSpec,
    ReturnSpec,
    ShrinkageSpec,
    StrategyOverride,
)
from .loader import (
    deep_merge,
    load_spec,
    load_spec_from_dict,
    resolve_strategy,
)

__all__ = [
    # Schema
    "BacktestSpec",
    "ConstraintsSpec",
    "CovarianceSpec",
    "DataSpec",
    "DynamicRASpec",
    "ExperimentSpec",
    "ExposureSpec",
    "FactorSpec",
    "IdiosyncraticSpec",
    "ReturnSpec",
    "ShrinkageSpec",
    "StrategyOverride",
    # Loader
    "deep_merge",
    "load_spec",
    "load_spec_from_dict",
    "resolve_strategy",
]
