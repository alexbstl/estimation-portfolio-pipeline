"""
Built-in covariance estimators, assembled from components according to a
``CovarianceSpec``. Registered under the names used in experiment YAMLs.
"""
from dataclasses import replace

from ..specs import ExposureSpec
from .base import register_estimator
from .composite import FactorCovarianceEstimator
from .exposures import build_exposure_estimator
from .factor_cov import build_factor_cov
from .factor_models import build_factor_model
from .idio import SectorStress, build_idio_estimator
from .residual import build_residual_structure

_EXPOSURE_ALIASES = {"pca_raw": "raw"}


def _build_exposures(exposure_spec):
    """Build the exposure estimator from its sub-spec.

    ``burn_in`` sits on that sub-spec but belongs to the walk-forward loop --
    ``run_experiment.py`` reads it as ``warmup_weeks`` and no exposure estimator
    takes it as an argument. Reset it to the schema default so ``instantiate``
    reads it as an unused default rather than a setting that silently did not
    apply.
    """
    method = _EXPOSURE_ALIASES.get(exposure_spec.method, exposure_spec.method)
    return build_exposure_estimator(method,
                                    replace(exposure_spec, burn_in=ExposureSpec.burn_in))


def compose(spec) -> FactorCovarianceEstimator:
    """Build a ``FactorCovarianceEstimator`` exactly as the sub-specs describe."""
    residual = None
    if spec.residual.method not in (None, "none"):
        residual = build_residual_structure(spec.residual.method, spec.residual)
    stress = None
    if spec.sector_stress.enabled:
        ss = spec.sector_stress
        stress = SectorStress(lookback=ss.lookback, scale=ss.scale, cap=ss.cap)
    return FactorCovarianceEstimator(
        factor_model=build_factor_model(spec.factor_model.method, spec.factor_model),
        exposures=_build_exposures(spec.exposure),
        factor_cov=build_factor_cov(spec.factor_cov.method, spec.factor_cov),
        idio=build_idio_estimator(spec.idiosyncratic.method, spec.idiosyncratic),
        residual=residual,
        sector_stress=stress,
    )


@register_estimator("factor_model")
def _explicit(spec):
    """Fully explicit composition: every component taken from the spec."""
    return compose(spec)


@register_estimator("pca_kalman")
def _pca_kalman(spec):
    """PCA factors; exposures / F / D / residual step as specified (Kalman + GARCH by default)."""
    return compose(replace(spec, factor_model=replace(spec.factor_model, method="pca")))


register_estimator("data_factor_model")(_pca_kalman)


@register_estimator("poet")
def _poet(spec):
    """PCA factors + POET residual factors stacked into B/F."""
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="pca"),
        residual=replace(spec.residual, method="poet"),
    ))


@register_estimator("hybrid_fwl")
def _hybrid_fwl(spec):
    """ETF factors + PCA on residuals, with the fitted loadings used directly as exposures."""
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="fwl"),
        exposure=replace(spec.exposure, method="raw"),
    ))
