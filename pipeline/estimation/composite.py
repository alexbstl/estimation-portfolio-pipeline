"""
Composable factor-model covariance estimator.

    factor model  ->  f_t, loadings, residuals
    idiosyncratic ->  D_diag (+ weekly variance panel)      [specific-risk
                      shrinkage, then sector stress, rescale D_diag]
    exposures     ->  B_t                                    (uses the panel as obs noise)
    factor cov    ->  F_t
    residual      ->  optional stacking of extra factors (POET)
    frame         ->  optional k-frame presentation: B F B' rewritten as
                      Q Lambda Q' with Q orthonormal, with an optional
                      Marchenko-Pastur rank rule and eigenvector shrinkage
    calibration   ->  optional rescaling of F and D by the model's own recent
                      forecast bias (volatility regime adjustment)

Any component can be swapped by name in the spec.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .base import CovarianceEstimator, CovEstimate
from .calibration import Calibration
from .exposures import ExposureEstimator
from .factor_cov import FactorCovEstimator, apply_factor_var_scale
from .factor_models import FactorModel
from .frame import EigenFrame
from .idio import (IdioVarEstimator, SectorStress, SpecificRiskShrinkage,
                   apply_variance_shift)
from .residual import ResidualStructure


class FactorCovarianceEstimator(CovarianceEstimator):
    def __init__(self, factor_model: FactorModel, exposures: ExposureEstimator,
                 factor_cov: FactorCovEstimator, idio: IdioVarEstimator,
                 residual: Optional[ResidualStructure] = None,
                 idio_shrinkage: Optional[SpecificRiskShrinkage] = None,
                 sector_stress: Optional[SectorStress] = None,
                 frame: Optional[EigenFrame] = None,
                 calibration: Optional[Calibration] = None):
        self.factor_model = factor_model
        self.exposures = exposures
        self.factor_cov = factor_cov
        self.idio = idio
        self.residual = residual
        self.idio_shrinkage = idio_shrinkage
        self.sector_stress = sector_stress
        self.frame = frame
        self.calibration = calibration

    @property
    def n_factors(self) -> int:
        return self.factor_model.n_factors

    def prepare_walk_forward(self, data: dict, cache=None) -> None:
        self.factor_model.prepare(data, cache)
        self.factor_cov.prepare(data, cache)
        self.idio.prepare(data, cache)
        if self.idio_shrinkage is not None:
            self.idio_shrinkage.prepare(data)
        if self.sector_stress is not None:
            self.sector_stress.prepare(data)
        if self.calibration is not None:
            self.calibration.prepare(data)

    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        universe = list(train_weekly.columns)

        fit = self.factor_model.fit(train_weekly)
        D_diag, idio_panel = self.idio.estimate(train_weekly, train_daily, fit, date, step)
        # Variance the factor model moved out of its own factor block (the
        # characteristic model's `pca_variance: debiased`) lands in D here,
        # before the two post-processors, so that both see a name's whole
        # specific risk. A model that moved nothing returns the pair unchanged.
        D_diag, idio_panel = apply_variance_shift(D_diag, idio_panel, fit)
        shrink_meta = {}
        if self.idio_shrinkage is not None:
            D_diag, shrink_meta = self.idio_shrinkage.apply(D_diag, universe, fit)
        if self.sector_stress is not None:
            D_diag = self.sector_stress.apply(D_diag, universe, date)
        B_t, exposures = self.exposures.estimate(train_weekly, fit, idio_panel)
        F = apply_factor_var_scale(
            self.factor_cov.estimate(fit, date, train_daily), fit)
        # What the factor covariance did to F at this step, for the diagnostics
        # (the VIX estimator's ratio and log scales); empty for every estimator
        # that has nothing to report.
        factor_cov_meta = self.factor_cov.meta(fit, date)

        factor_returns = fit.factor_returns.values
        loadings = np.asarray(fit.loadings)
        if self.residual is not None:
            B_t, F, factor_returns, loadings = self.residual.absorb(fit, B_t, F)

        est = CovEstimate(
            B=B_t, F=F, D_diag=D_diag,
            factor_returns=factor_returns, loadings=loadings, exposures=exposures,
            universe=universe, K_primary=fit.K_primary, factor_live=fit.live_now,
            factor_names=list(fit.names),
            meta={**fit.meta, **factor_cov_meta, **shrink_meta},
            _daily_factor_fn=fit.daily_factor_fn,
            _realized_factor_fn=fit.realize_factor_returns,
        )
        # The frame presentation rewrites the finished factor block in its own
        # eigenframe; the calibration then scales what the optimizer will see.
        if self.frame is not None:
            self.frame.apply(est, train_weekly, names=fit.names)
        # Last, on the finished estimate: the calibration measures its own past
        # predictions against what the window has since realised.
        if self.calibration is not None:
            self.calibration.apply(est, train_weekly, date)
        return est

    def describe(self) -> str:
        parts = [f"factor_model={type(self.factor_model).__name__}",
                 f"exposures={type(self.exposures).__name__}",
                 f"factor_cov={type(self.factor_cov).__name__}",
                 f"idio={type(self.idio).__name__}"]
        if self.residual is not None:
            parts.append(f"residual={type(self.residual).__name__}")
        if self.idio_shrinkage is not None:
            parts.append(f"idio_shrinkage=q{self.idio_shrinkage.q}/"
                         f"{self.idio_shrinkage.groups}")
        if self.sector_stress is not None:
            parts.append("sector_stress=on")
        if self.frame is not None:
            parts.append(f"frame=rank:{self.frame.rank}/shrink:{self.frame.shrink_name}")
        if self.calibration is not None:
            parts.append(f"calibration={type(self.calibration).__name__}")
        return ", ".join(parts)
