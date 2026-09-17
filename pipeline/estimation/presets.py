"""
Built-in covariance estimators, assembled from components according to a
``CovarianceSpec``. Registered under the names used in experiment YAMLs.
"""
from dataclasses import replace

from .base import register_estimator
from .calibration import build_calibration
from .composite import FactorCovarianceEstimator
from .exposures import build_exposure_estimator
from .factor_cov import build_factor_cov
from .factor_models import build_factor_model
from .frame import EigenFrame
from .idio import SectorStress, SpecificRiskShrinkage, build_idio_estimator
from .residual import build_residual_structure

_EXPOSURE_ALIASES = {"pca_raw": "raw"}

# The ``idiosyncratic`` fields that configure the D post-processor rather than
# the estimator itself. ``build_idio_estimator`` warns about any field a
# component does not accept unless it is still at its default, so they are
# handed to ``SpecificRiskShrinkage`` and reset before the estimator is built.
_SHRINK_FIELDS = ("shrink", "shrink_q", "shrink_groups")


def _idiosyncratic(spec):
    """``(estimator, shrinkage)`` from the ``idiosyncratic`` sub-spec.

    ``shrinkage`` is None for the default ``shrink: none``, in which case D is
    exactly what the estimator produced.
    """
    idio = spec.idiosyncratic
    shrinkage = None
    if idio.shrink not in (None, "none"):
        if idio.shrink != "group":
            raise ValueError(f"idiosyncratic shrink must be 'none' or 'group', "
                             f"got {idio.shrink!r}")
        shrinkage = SpecificRiskShrinkage(q=idio.shrink_q, groups=idio.shrink_groups)
    blank = type(idio)()
    estimator_spec = replace(idio, **{f: getattr(blank, f) for f in _SHRINK_FIELDS})
    return build_idio_estimator(idio.method, estimator_spec), shrinkage


def compose(spec) -> FactorCovarianceEstimator:
    """Build a ``FactorCovarianceEstimator`` exactly as the sub-specs describe."""
    residual = None
    if spec.residual.method not in (None, "none"):
        residual = build_residual_structure(spec.residual.method, spec.residual)
    calibration = None
    if spec.calibration.method not in (None, "none"):
        calibration = build_calibration(spec.calibration.method, spec.calibration)
    frame = None
    if spec.frame.enabled:
        frame = EigenFrame(rank=spec.frame.rank, shrink=spec.frame.shrink,
                           mp_scale=spec.frame.mp_scale)
    stress = None
    if spec.sector_stress.enabled:
        ss = spec.sector_stress
        stress = SectorStress(lookback=ss.lookback, scale=ss.scale, cap=ss.cap)
    exposure_method = _EXPOSURE_ALIASES.get(spec.exposure.method, spec.exposure.method)
    idio, idio_shrinkage = _idiosyncratic(spec)
    return FactorCovarianceEstimator(
        factor_model=build_factor_model(spec.factor_model.method, spec.factor_model),
        exposures=build_exposure_estimator(exposure_method, spec.exposure),
        factor_cov=build_factor_cov(spec.factor_cov.method, spec.factor_cov),
        idio=idio,
        residual=residual,
        idio_shrinkage=idio_shrinkage,
        sector_stress=stress,
        frame=frame,
        calibration=calibration,
    )


@register_estimator("factor_model")
def _explicit(spec):
    """Fully explicit composition: every component taken from the spec."""
    return compose(spec)


@register_estimator("pca")
def _pca(spec):
    """PCA factors; exposures / F / D / residual step as the spec says.

    With the default ``exposure: raw`` every part of Sigma = B F B' + D comes
    from the PCA loadings: B *is* L, the factor returns are the scores against
    L, and D is the variance of the residuals against L.
    """
    return compose(replace(spec, factor_model=replace(spec.factor_model, method="pca")))


register_estimator("data_factor_model")(_pca)


@register_estimator("pca_kalman")
def _pca_kalman(spec):
    """PCA factors with Kalman-filtered exposures — the pre-2026-09 default.

    Internally inconsistent, and kept only so the old behaviour stays runnable
    and comparable: the factor block uses the filtered B while the factor
    returns, the residuals and therefore D are all defined against the PCA
    loadings L, and the two differ by about 49% in norm. For filtered exposures
    that Sigma agrees with, use ``pca_kalman_consistent``.
    """
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="pca"),
        exposure=replace(spec.exposure, method="kalman"),
    ))


@register_estimator("pca_kalman_consistent")
def _pca_kalman_consistent(spec):
    """Kalman-filtered PCA loadings with the factor returns re-estimated on them.

    ``factor_model=pca_kalman`` does the whole job (see
    ``factor_models.KalmanPCAFactorModel``); the exposure step is ``raw``, which
    passes its B_T and the filtered path straight through.
    """
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="pca_kalman"),
        exposure=replace(spec.exposure, method="raw"),
    ))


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


@register_estimator("characteristic")
def _characteristic(spec):
    """Characteristic ("small Barra") exposures + PCA on the residuals.

    ``factor_model=characteristic`` builds X_t from market / sector / style
    characteristics and fits the factor returns by constrained weighted
    cross-sectional regression, then stacks ``n_factors`` residual PCA factors
    on top (see ``factor_models.CharacteristicFactorModel``). The exposure step
    is ``raw``, which passes ``[X_T | L]`` and the exposure path straight
    through.
    """
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="characteristic"),
        exposure=replace(spec.exposure, method="raw"),
    ))
