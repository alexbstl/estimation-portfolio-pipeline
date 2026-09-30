"""
Experiment specification module.

Provides dataclasses and loaders for spec-driven experiment configuration.
"""
from .schema import (
    BacktestSpec,
    ConstraintsSpec,
    CostsSpec,
    CovarianceSpec,
    DataSpec,
    DynamicRASpec,
    EligibilitySpec,
    EvaluationSpec,
    ExperimentSpec,
    ExposureSpec,
    FactorCovSpec,
    FactorModelSpec,
    IdiosyncraticSpec,
    ResidualSpec,
    ReturnSpec,
    SectorStressSpec,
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
    "CostsSpec",
    "CovarianceSpec",
    "DataSpec",
    "DynamicRASpec",
    "EligibilitySpec",
    "EvaluationSpec",
    "ExperimentSpec",
    "ExposureSpec",
    "FactorCovSpec",
    "FactorModelSpec",
    "IdiosyncraticSpec",
    "ResidualSpec",
    "ReturnSpec",
    "SectorStressSpec",
    # Loader
    "deep_merge",
    "load_spec",
    "load_spec_from_dict",
    "resolve_strategy",
]
