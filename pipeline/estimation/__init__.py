"""
Covariance estimation: Sigma_t = B_t F_t B_t' + diag(D_t).

Components (each with its own registry):
  factor_models  -> FactorModel      (pca, pca_kalman, fwl, characteristic)
  exposures      -> ExposureEstimator (raw, ols, kalman)
  factor_cov     -> FactorCovEstimator (sample, macro, ewma, ogarch, dcc)
  idio           -> IdioVarEstimator  (garch, sample) + SectorStress
  residual       -> ResidualStructure (poet)
  calibration    -> Calibration       (vra)
  frame          -> EigenFrame        (k-frame presentation; off by default)

``composite.FactorCovarianceEstimator`` chains them; ``presets`` registers the
named estimators used in specs; ``build_covariance_estimator(spec)`` is the
entry point used by the runner.
"""
from .base import (
    CovEstimate, CovarianceEstimator, register_estimator,
    build_covariance_estimator, list_covariance_estimators,
)
from .composite import FactorCovarianceEstimator
from .factor_models import FactorModel, FactorFit, register_factor_model, list_factor_models
from .exposures import ExposureEstimator, register_exposure_estimator, list_exposure_estimators
from .factor_cov import FactorCovEstimator, register_factor_cov, list_factor_covs
from .idio import IdioVarEstimator, SectorStress, register_idio_estimator, list_idio_estimators
from .residual import ResidualStructure, register_residual_structure, list_residual_structures
from .calibration import Calibration, register_calibration, list_calibrations
from .frame import (
    EigenFrame, register_frame_shrinkage, build_frame_shrinkage, list_frame_shrinkages,
)
# noqa: F401 — registers pca / pca_kalman / pca_kalman_consistent / poet /
# hybrid_fwl / characteristic / factor_model
from . import presets  # noqa: F401

__all__ = [
    "CovEstimate", "CovarianceEstimator", "register_estimator",
    "build_covariance_estimator", "list_covariance_estimators",
    "FactorCovarianceEstimator",
    "FactorModel", "FactorFit", "register_factor_model", "list_factor_models",
    "ExposureEstimator", "register_exposure_estimator", "list_exposure_estimators",
    "FactorCovEstimator", "register_factor_cov", "list_factor_covs",
    "IdioVarEstimator", "SectorStress", "register_idio_estimator", "list_idio_estimators",
    "ResidualStructure", "register_residual_structure", "list_residual_structures",
    "Calibration", "register_calibration", "list_calibrations",
    "EigenFrame", "register_frame_shrinkage", "build_frame_shrinkage",
    "list_frame_shrinkages",
]
