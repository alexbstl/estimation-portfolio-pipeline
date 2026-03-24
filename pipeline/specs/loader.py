"""
Spec loader: YAML/JSON → ExperimentSpec.

Handles deep merge of defaults + per-strategy overrides.
"""
import copy
import json
from pathlib import Path
from typing import Any, Dict, Union

import yaml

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
)


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Returns a new dict."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def _load_raw(path: Union[str, Path]) -> dict:
    """Load a YAML or JSON file into a raw dict."""
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text) or {}
    elif path.suffix == ".json":
        return json.loads(text)
    else:
        # Try YAML first, then JSON
        try:
            return yaml.safe_load(text) or {}
        except yaml.YAMLError:
            return json.loads(text)


# ---------------------------------------------------------------------------
# Dict → dataclass builders
# ---------------------------------------------------------------------------

def _build_data_spec(d: dict) -> DataSpec:
    return DataSpec(**{k: v for k, v in d.items() if k in DataSpec.__dataclass_fields__})


def _build_exposure_spec(d: dict) -> ExposureSpec:
    return ExposureSpec(**{k: v for k, v in d.items() if k in ExposureSpec.__dataclass_fields__})


def _build_idiosyncratic_spec(d: dict) -> IdiosyncraticSpec:
    return IdiosyncraticSpec(**{k: v for k, v in d.items() if k in IdiosyncraticSpec.__dataclass_fields__})


def _build_shrinkage_spec(d: dict) -> ShrinkageSpec:
    return ShrinkageSpec(**{k: v for k, v in d.items() if k in ShrinkageSpec.__dataclass_fields__})


def _build_factor_spec(d: dict) -> FactorSpec:
    return FactorSpec(**{k: v for k, v in d.items() if k in FactorSpec.__dataclass_fields__})


def _build_covariance_spec(d: dict) -> CovarianceSpec:
    d = dict(d)  # shallow copy
    factors = _build_factor_spec(d.pop("factors", {}))
    exposure = _build_exposure_spec(d.pop("exposure", {}))
    idiosyncratic = _build_idiosyncratic_spec(d.pop("idiosyncratic", {}))
    shrinkage = _build_shrinkage_spec(d.pop("shrinkage", {}))

    known = {k for k in CovarianceSpec.__dataclass_fields__
             if k not in ("factors", "exposure", "idiosyncratic", "shrinkage", "params")}
    top_level = {k: v for k, v in d.items() if k in known}
    params = d.pop("params", {})
    # Anything else goes into params
    for k in list(d.keys()):
        if k not in known and k != "params":
            params[k] = d[k]

    return CovarianceSpec(
        factors=factors,
        exposure=exposure,
        idiosyncratic=idiosyncratic,
        shrinkage=shrinkage,
        params=params,
        **top_level,
    )


def _build_return_spec(d: dict) -> ReturnSpec:
    known = set(ReturnSpec.__dataclass_fields__.keys())
    top = {k: v for k, v in d.items() if k in known}
    # Anything outside known fields goes into params
    extra = {k: v for k, v in d.items() if k not in known}
    params = dict(top.pop("params", {}))
    params.update(extra)
    top["params"] = params
    return ReturnSpec(**top)


def _build_constraints_spec(d: dict) -> ConstraintsSpec:
    return ConstraintsSpec(**{k: v for k, v in d.items() if k in ConstraintsSpec.__dataclass_fields__})


def _build_dynamic_ra_spec(d: dict) -> DynamicRASpec:
    return DynamicRASpec(**{k: v for k, v in d.items() if k in DynamicRASpec.__dataclass_fields__})


def _build_backtest_spec(d: dict) -> BacktestSpec:
    d = dict(d)
    constraints = _build_constraints_spec(d.pop("constraints", {}))
    dynamic_ra = _build_dynamic_ra_spec(d.pop("dynamic_ra", {}))
    known = {k for k in BacktestSpec.__dataclass_fields__
             if k not in ("constraints", "dynamic_ra")}
    top = {k: v for k, v in d.items() if k in known}
    return BacktestSpec(constraints=constraints, dynamic_ra=dynamic_ra, **top)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_spec(path: Union[str, Path]) -> ExperimentSpec:
    """Load an experiment spec from a YAML or JSON file.

    Expected structure::

        experiment:
          name: "..."
          output_subdir: "..."
          data: { ... }
          defaults:
            covariance: { ... }
            returns: { ... }
            backtest: { ... }
          strategies:
            "Strategy Name":
              covariance: { ... }   # overrides
              returns: { ... }
              backtest: { ... }

    Or flat (no 'experiment' wrapper — auto-detected).
    """
    raw = _load_raw(path)

    # Unwrap optional top-level 'experiment' key
    if "experiment" in raw and isinstance(raw["experiment"], dict):
        raw = raw["experiment"]

    name = raw.get("name", Path(path).stem)
    output_subdir = raw.get("output_subdir", name)

    # Data spec
    data = _build_data_spec(raw.get("data", {}))

    # Defaults
    defaults = raw.get("defaults", {})
    covariance = _build_covariance_spec(defaults.get("covariance", {}))
    returns = _build_return_spec(defaults.get("returns", {}))
    backtest = _build_backtest_spec(defaults.get("backtest", {}))

    # Strategies: raw dicts to be deep-merged at runtime
    strategies = raw.get("strategies", {})

    return ExperimentSpec(
        name=name,
        output_subdir=output_subdir,
        data=data,
        covariance=covariance,
        returns=returns,
        backtest=backtest,
        strategies=strategies,
    )


def load_spec_from_dict(d: dict) -> ExperimentSpec:
    """Build an ExperimentSpec from an in-memory dict (same schema as YAML)."""
    if "experiment" in d and isinstance(d["experiment"], dict):
        d = d["experiment"]

    name = d.get("name", "experiment")
    output_subdir = d.get("output_subdir", name)

    data = _build_data_spec(d.get("data", {}))
    defaults = d.get("defaults", {})
    covariance = _build_covariance_spec(defaults.get("covariance", {}))
    returns = _build_return_spec(defaults.get("returns", {}))
    backtest = _build_backtest_spec(defaults.get("backtest", {}))
    strategies = d.get("strategies", {})

    return ExperimentSpec(
        name=name,
        output_subdir=output_subdir,
        data=data,
        covariance=covariance,
        returns=returns,
        backtest=backtest,
        strategies=strategies,
    )


def resolve_strategy(
    spec: ExperimentSpec,
    strategy_name: str,
) -> tuple:
    """Resolve a single strategy by deep-merging overrides with defaults.

    Returns (CovarianceSpec, ReturnSpec, BacktestSpec) for the strategy.
    """
    from dataclasses import asdict

    overrides = spec.strategies.get(strategy_name, {})

    # Convert defaults to dicts for merging
    cov_base = asdict(spec.covariance)
    ret_base = asdict(spec.returns)
    bt_base = asdict(spec.backtest)

    # Deep merge overrides
    cov_merged = deep_merge(cov_base, overrides.get("covariance", {}))
    ret_merged = deep_merge(ret_base, overrides.get("returns", {}))
    bt_merged = deep_merge(bt_base, overrides.get("backtest", {}))

    return (
        _build_covariance_spec(cov_merged),
        _build_return_spec(ret_merged),
        _build_backtest_spec(bt_merged),
    )
