"""
POET covariance estimator -- PCA factors + thresholded residual covariance.

Registered as covariance_method="poet".  Uses the same PCA factor extraction
as the default pca_kalman estimator, but replaces the diagonal GARCH D with
POET-thresholded residual covariance absorbed into additional factors.

The CovEstimate contract is unchanged: downstream code sees (B, F, D_diag)
with a larger K (original PCA factors + residual factors from POET).

Config fields (under filtering):
    poet_C:               threshold constant (default 0.5, higher = sparser)
    poet_n_resid_factors: number of residual factors (None = auto)
"""
import numpy as np
import pandas as pd

from .config import PipelineConfig
from .covariance import register_estimator, CovarianceEstimator, CovEstimate
from .poet import poet_threshold, absorb_into_factors
from .covariance_estimation_methods import FactorModelEstimator


@register_estimator("poet")
class POETEstimator(CovarianceEstimator):
    """PCA + POET thresholded residual covariance.

    Inherits PCA factor extraction from FactorModelEstimator, then:
    1. Computes residuals  e = r - loadings @ f  (using static PCA loadings)
    2. Applies POET thresholding to sample residual *correlation* matrix
    3. Absorbs off-diagonal structure into extra factors via eigendecomposition
    4. Returns augmented (B_aug, F_aug, D_diag) with K_total = K_pca + M_resid

    The stacking trick: any non-diagonal structure in D gets absorbed into
    [B | L_d] and block_diag(F, Lambda), so the CovEstimate contract stays
    (B, F, D_diag) -- downstream is blind to it.
    """

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K_pca = cfg.factors.n_factors
        self._K_total = self._K_pca  # updated after first POET fit

        # POET-specific config
        fc = cfg.filtering
        self._poet_C = getattr(fc, 'poet_C', 0.5)
        self._poet_n_resid = getattr(fc, 'poet_n_resid_factors', None)

        # Delegate PCA + GARCH to the existing estimator
        self._pca_est = FactorModelEstimator(cfg)

    @property
    def n_factors(self) -> int:
        return self._K_total

    # --- Walk-forward interface ---

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig, garch_cache: dict = None):
        self._pca_est.prepare_walk_forward(data, cfg, garch_cache)

    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        # Get base PCA estimate (with diagonal D from GARCH)
        base = self._pca_est.fit_window(train_weekly, train_daily, date, step)

        K = self._K_pca
        universe = base.universe
        N = len(universe)

        # Compute PCA residuals: e = r - loadings' @ f
        # Use static PCA loadings (not Kalman-filtered B_t) for residuals,
        # since loadings are the projection that defines the factor space
        weekly_vals = train_weekly[universe].fillna(0).values  # (T, N)
        factor_returns = base.factor_returns  # (T, K)
        loadings = base.loadings  # (N, K)
        if isinstance(loadings, pd.DataFrame):
            loadings = loadings.values

        fitted = factor_returns @ loadings.T  # (T, N)
        residuals = weekly_vals - fitted       # (T, N)

        # Apply POET thresholding (defaults: soft threshold on correlation matrix)
        D_poet = poet_threshold(residuals, C=self._poet_C,
                                thres="soft", matrix="cor")

        # Absorb into augmented factor structure
        B_aug, F_aug, _, M = absorb_into_factors(
            D_poet, base.B, base.F,
            n_resid_factors=self._poet_n_resid,
        )
        self._K_total = K + M

        # Use GJR-GARCH D (time-varying) instead of POET's sample diagonal.
        # POET captures off-diagonal residual structure → absorbed into factors.
        # GJR-GARCH captures volatility clustering + leverage → kept as idiosyncratic variance.
        D_diag_new = base.D_diag

        # Compute augmented factor returns for return estimators
        # Residual factor returns = residuals projected through POET eigenvectors
        eigvals, eigvecs = np.linalg.eigh(D_poet)
        idx = np.argsort(eigvals)[::-1]
        eigvecs_top = eigvecs[:, idx[:M]]         # (N, M)
        resid_factor_returns = residuals @ eigvecs_top  # (T, M)

        # Stack: [PCA factors | residual factors]
        factor_returns_aug = np.hstack([factor_returns, resid_factor_returns])
        loadings_aug = np.hstack([loadings, eigvecs_top])

        return CovEstimate(
            B=B_aug,
            F=F_aug,
            D_diag=D_diag_new,
            factor_returns=factor_returns_aug,
            loadings=loadings_aug,
            exposures=base.exposures,
            universe=universe,
            K_primary=K,  # return estimators model dynamics on first K factors only
        )

    # --- In-sample interface ---

    def fit(self, cfg: PipelineConfig, data: dict, factors: dict,
            filtered: dict) -> None:
        self._pca_est.fit(cfg, data, factors, filtered)

    def estimate(self, date) -> CovEstimate:
        # In-sample path doesn't have training windows for residual computation.
        # Returns base estimate (diagonal D). Full POET is walk-forward only.
        return self._pca_est.estimate(date)
