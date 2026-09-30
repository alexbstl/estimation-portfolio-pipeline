"""
Spec loader: YAML/JSON → ExperimentSpec.

Handles deep merge of defaults + per-strategy overrides.

Unknown keys are refused, not dropped: a misspelt ``risk_aversoin: 20`` used
to run the default risk aversion without a word. The exceptions are the
covariance and returns blocks, whose undeclared keys are passed through to
the estimator as ``params`` by design (``estimation.base.instantiate`` warns
when the estimator does not take them).
"""
import copy
import difflib
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Union

import yaml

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

def _refuse_unknown(keys, known, section: str) -> None:
    """Raise on the first key not in ``known``, naming the nearest known one."""
    for key in keys:
        if key not in known:
            nearest = difflib.get_close_matches(str(key), sorted(known), n=1, cutoff=0)
            hint = f"; the nearest known field is {nearest[0]!r}" if nearest else ""
            raise ValueError(f"unknown key {key!r} in spec section {section!r}{hint}")


def _strict(cls, d: dict, section: str):
    """Build ``cls`` from ``d``, refusing any key it does not declare."""
    d = dict(d or {})
    _refuse_unknown(d, cls.__dataclass_fields__, section)
    return cls(**d)


def _with_params(cls, d: dict):
    """Build a covariance component sub-spec, keeping the keys it does not declare.

    Declared fields are set as usual; every other key -- plus an explicit
    ``params:`` mapping -- lands in ``params``, from where ``instantiate``
    hands it to a custom implementation's ``__init__``.
    """
    d = dict(d or {})
    params = dict(d.pop("params", None) or {})
    declared = cls.__dataclass_fields__
    params.update({k: v for k, v in d.items() if k not in declared})
    return cls(params=params, **{k: v for k, v in d.items() if k in declared})


def _build_data_spec(d: dict) -> DataSpec:
    """Build a DataSpec. The removed ``ibkr_base_url`` is still dropped quietly."""
    d = dict(d or {})
    d.pop("ibkr_base_url", None)
    if "min_price" in d:
        raise ValueError("data.min_price moved to backtest.eligibility.min_price on "
                         "2026-09-30: the price floor is judged per rebalance date "
                         "on the data up to it, not over the full sample (audit A09)")
    if d.get("price_source") == "ibkr":
        warnings.warn("price_source 'ibkr' is no longer supported — using 'yfinance'.")
        d["price_source"] = "yfinance"
    return _strict(DataSpec, d, "data")


_COV_METHOD_ALIASES = {"data_factor_model": "pca"}
_EXPOSURE_ALIASES = {"pca_raw": "raw"}


def _refuse_removed_frame(frame) -> None:
    """``covariance.frame`` (the k-frame presentation) was removed on 2026-09-25.

    A block that turns it on is refused, since dropping it would run a
    different model from the one the spec describes; ``frame: {enabled:
    false}`` — the pin every older spec carries — is exactly what now runs, so
    it is accepted and ignored.
    """
    enabled = frame is True or (isinstance(frame, dict) and frame.get("enabled"))
    if enabled:
        raise ValueError("covariance.frame (the k-frame presentation) was removed on "
                         "2026-09-25; see docs/decisions.md. Specs that use it are "
                         "kept, not runnable, under specs/archive/.")


def _refuse_removed_calibration(calibration) -> None:
    """``covariance.calibration`` (the ``vra`` rescaling) was removed on 2026-09-25.

    Refused when it names a method, for the reason ``_refuse_removed_frame``
    gives; ``method: none`` is what runs now and is accepted.
    """
    method = calibration.get("method", "none") if isinstance(calibration, dict) else None
    if method not in (None, "none"):
        raise ValueError(f"covariance.calibration (method {method!r}) was removed on "
                         "2026-09-25; see docs/decisions.md. Specs that use it are "
                         "kept, not runnable, under specs/archive/.")


def _build_covariance_spec(d: dict) -> CovarianceSpec:
    """Build a CovarianceSpec, translating legacy flat keys into component sub-specs.

    Legacy keys (still accepted so old experiment YAMLs keep working):
      factors.n_factors               -> factor_model.n_factors
      shrinkage.jse_pc1/shrink_all_pcs -> factor_model.*
      factor_cov.gamma_resid          -> factor_cov.gamma_pca
      poet_C / poet_n_resid_factors   -> residual.C / residual.n_factors
      exposure.method: pca_raw        -> raw
      method: data_factor_model       -> pca
    """
    d = dict(d or {})
    legacy_factors = d.pop("factors", None) or {}
    legacy_shrink = d.pop("shrinkage", None) or {}

    fm = dict(d.pop("factor_model", None) or {})
    if "n_factors" in legacy_factors:
        fm["n_factors"] = legacy_factors["n_factors"]
    for k in ("jse_pc1", "shrink_all_pcs"):
        if k in legacy_shrink:
            fm[k] = legacy_shrink[k]

    fc = dict(d.pop("factor_cov", None) or {})
    # The VIX block exponent was named gamma_resid until 2026-09-18, which read
    # as the idiosyncratic residual D; it is the exponent on the residual PCA
    # block of F, and D is never scaled by the VIX at all.
    if "gamma_resid" in fc:
        warnings.warn("covariance.factor_cov.gamma_resid is deprecated in favour "
                      "of gamma_pca (it is the residual *PCA block of F*, not D)",
                      UserWarning)
        fc.setdefault("gamma_pca", fc.pop("gamma_resid"))

    res = dict(d.pop("residual", None) or {})
    if "poet_C" in d:
        res["C"] = d.pop("poet_C")
    if "poet_n_resid_factors" in d:
        res["n_factors"] = d.pop("poet_n_resid_factors")

    exp = dict(d.pop("exposure", None) or {})
    if "method" in exp:
        exp["method"] = _EXPOSURE_ALIASES.get(exp["method"], exp["method"])

    idio = d.pop("idiosyncratic", None) or {}
    _refuse_removed_calibration(d.pop("calibration", None))
    _refuse_removed_frame(d.pop("frame", None))
    stress = d.pop("sector_stress", None) or {}
    if stress is True:
        stress = {"enabled": True}

    method = d.pop("method", CovarianceSpec.method)
    method = _COV_METHOD_ALIASES.get(method, method)

    params = dict(d.pop("params", None) or {})
    params.update(d)  # anything unrecognised is passed through to custom estimators

    return CovarianceSpec(
        method=method,
        factor_model=_with_params(FactorModelSpec, fm),
        exposure=_with_params(ExposureSpec, exp),
        factor_cov=_with_params(FactorCovSpec, fc),
        idiosyncratic=_with_params(IdiosyncraticSpec, idio),
        residual=_with_params(ResidualSpec, res),
        sector_stress=_strict(SectorStressSpec, stress, "covariance.sector_stress"),
        params=params,
    )


def _lift_legacy_warmup(cov: dict, bt: dict) -> None:
    """Move the legacy ``exposure.burn_in`` key onto ``backtest.warmup_weeks``, in place.

    ``burn_in`` used to live on the exposure sub-spec but is a backtest scheduling
    decision (how many weeks to skip before the first rebalance), so it now lives
    on ``BacktestSpec.warmup_weeks``. The covariance and backtest blocks are built
    independently, so this has to run before either is built rather than inside
    ``_build_covariance_spec``. Pops ``burn_in`` from ``cov["exposure"]`` when
    present and sets ``bt["warmup_weeks"]`` from it, unless ``bt`` already sets
    ``warmup_weeks`` explicitly (that wins).
    """
    exposure = cov.get("exposure")
    if not isinstance(exposure, dict) or "burn_in" not in exposure:
        return
    burn_in = exposure.pop("burn_in")
    warnings.warn(
        "covariance.exposure.burn_in is deprecated in favour of backtest.warmup_weeks",
        UserWarning,
    )
    if "warmup_weeks" not in bt:
        bt["warmup_weeks"] = burn_in


def _build_return_spec(d: dict) -> ReturnSpec:
    """Build a ReturnSpec; ``basis`` becomes a FactorModelSpec, the rest params.

    ``basis`` arrives either as a raw YAML mapping or, on the ``resolve_strategy``
    path, as the ``asdict`` of a previously built sub-spec — the same shape
    either way. ``null`` (or absent) means the risk model's own factors.
    """
    known = set(ReturnSpec.__dataclass_fields__.keys())
    top = {k: v for k, v in d.items() if k in known}
    # Anything outside known fields goes into params
    extra = {k: v for k, v in d.items() if k not in known}
    params = dict(top.pop("params", {}))
    params.update(extra)
    top["params"] = params
    basis = top.pop("basis", None)
    top["basis"] = _with_params(FactorModelSpec, basis) if basis else None
    return ReturnSpec(**top)


def _build_backtest_spec(d: dict) -> BacktestSpec:
    d = dict(d or {})
    constraints = _strict(ConstraintsSpec, d.pop("constraints", {}), "backtest.constraints")
    dynamic_ra = _strict(DynamicRASpec, d.pop("dynamic_ra", {}), "backtest.dynamic_ra")
    costs = _strict(CostsSpec, d.pop("costs", {}), "backtest.costs")
    eligibility = _strict(EligibilitySpec, d.pop("eligibility", {}), "backtest.eligibility")
    if constraints.dollar_neutral and constraints.long_only:
        raise ValueError("backtest.constraints: dollar_neutral needs long_only: false "
                         "(a long-only book cannot net to zero)")
    return _strict(BacktestSpec, {**d, "constraints": constraints, "dynamic_ra": dynamic_ra,
                                  "costs": costs, "eligibility": eligibility},
                   "backtest")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_EXPERIMENT_KEYS = {"name", "output_subdir", "data", "defaults", "evaluation", "strategies"}
_BLOCK_KEYS = {"covariance", "returns", "backtest"}


def load_spec(path: Union[str, Path]) -> ExperimentSpec:
    """Load an experiment spec from a YAML or JSON file.

    Expected structure::

        experiment:
          name: "..."
          output_subdir: "..."
          data: { ... }
          evaluation: { ... }
          defaults:
            covariance: { ... }
            returns: { ... }
            backtest: { ... }
          strategies:
            "Strategy Name":
              covariance: { ... }   # overrides
              returns: { ... }
              backtest: { ... }

    Or flat (no 'experiment' wrapper — auto-detected). With the wrapper, keys
    beside it (a ``standing_test:`` block, say) belong to other scripts and
    are not read here.
    """
    return load_spec_from_dict(_load_raw(path), default_name=Path(path).stem)


def load_spec_from_dict(d: dict, default_name: str = "experiment") -> ExperimentSpec:
    """Build an ExperimentSpec from an in-memory dict (same schema as YAML)."""
    if "experiment" in d and isinstance(d["experiment"], dict):
        d = d["experiment"]
    _refuse_unknown(d, _EXPERIMENT_KEYS, "experiment")

    name = d.get("name", default_name)
    output_subdir = d.get("output_subdir", name)

    data = _build_data_spec(d.get("data", {}))
    defaults = d.get("defaults") or {}
    _refuse_unknown(defaults, _BLOCK_KEYS, "defaults")
    cov_dict = copy.deepcopy(defaults.get("covariance") or {})
    bt_dict = copy.deepcopy(defaults.get("backtest") or {})
    _lift_legacy_warmup(cov_dict, bt_dict)
    covariance = _build_covariance_spec(cov_dict)
    returns = _build_return_spec(defaults.get("returns", {}))
    backtest = _build_backtest_spec(bt_dict)
    evaluation = _strict(EvaluationSpec, d.get("evaluation", {}), "evaluation")

    # Strategies stay raw dicts, deep-merged at runtime by ``resolve_strategy``
    # (which is where a bad key inside one of their blocks is refused).
    strategies = d.get("strategies") or {}
    for strategy_name, overrides in strategies.items():
        _refuse_unknown(overrides or {}, _BLOCK_KEYS, f"strategies.{strategy_name}")

    return ExperimentSpec(
        name=name,
        output_subdir=output_subdir,
        data=data,
        covariance=covariance,
        returns=returns,
        backtest=backtest,
        evaluation=evaluation,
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

    # Lift the legacy exposure.burn_in key on the override itself, before it is
    # merged with the resolved defaults — the merged backtest dict always has
    # a warmup_weeks entry (from the defaults), which would otherwise mask
    # whether this override explicitly set one.
    cov_override = copy.deepcopy(overrides.get("covariance") or {})
    bt_override = copy.deepcopy(overrides.get("backtest") or {})
    _lift_legacy_warmup(cov_override, bt_override)

    # Convert defaults to dicts for merging
    cov_base = asdict(spec.covariance)
    ret_base = asdict(spec.returns)
    bt_base = asdict(spec.backtest)

    # Deep merge overrides
    cov_merged = deep_merge(cov_base, cov_override)
    ret_merged = deep_merge(ret_base, overrides.get("returns", {}))
    bt_merged = deep_merge(bt_base, bt_override)

    return (
        _build_covariance_spec(cov_merged),
        _build_return_spec(ret_merged),
        _build_backtest_spec(bt_merged),
    )
