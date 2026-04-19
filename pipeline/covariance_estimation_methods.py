"""
Built-in CovarianceEstimator implementations.

Each class is decorated with @register_estimator("name"), making it
available as covariance_method="name" in FilterConfig automatically.

To add a new estimator from outside the package (e.g. in a notebook):

    from pipeline.covariance import register_estimator, CovarianceEstimator, CovEstimate

    @register_estimator("my_method")
    class MyEstimator(CovarianceEstimator):
        ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jse_shrinkage import shrink_and_project, shrink_factor_covariance

from .config import PipelineConfig
from .covariance import register_estimator, CovarianceEstimator, CovEstimate
from .filtering import (
    fit_garch_parallel, aggregate_garch_weekly, run_kalman_filter,
    fit_macro_factor_var_from_factors, predict_factor_cov, macro_weekly_diffs,
    compute_sector_stress, apply_sector_stress,
)


# ---------------------------------------------------------------------------
# Built-in estimator: PCA + Kalman loadings + GARCH idiosyncratic variance
# ---------------------------------------------------------------------------

@register_estimator("pca_kalman")
class FactorModelEstimator(CovarianceEstimator):
    """Default factor model estimator (covariance_method="pca_kalman").

    Produces (B_t, F_t, D_diag) via:
      - PCA for factor extraction
      - Kalman filter for time-varying factor loadings B_t
      - GARCH for per-asset idiosyncratic variance D_diag
      - Optional macro-conditioned F_t via rolling regression

    The class name is intentionally generic — future estimators (e.g. a direct
    Luenberger factor estimator that skips PCA entirely) implement the same
    CovarianceEstimator ABC and register under a different covariance_method string.
    """

    @staticmethod
    def _make_garch_cache_key(cfg: PipelineConfig) -> tuple:
        gc = cfg.filtering.garch
        bc = cfg.backtest
        return (gc.p, gc.o, gc.q, bc.window_type, bc.window_weeks, bc.garch_refit_freq)

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K = cfg.factors.n_factors
        self._shrinkage_cfg = cfg.shrinkage.to_dict()

        self._exposures = None
        self._garch_weekly = None
        self._F_static = None
        self._mfv_betas = None
        self._macro_diffs = None
        self._universe = None
        self._all_dates = None
        self._date_to_idx = None

        self._cached_garch_weekly = None
        self._cached_garch_params = None
        self._last_garch_refit = -cfg.backtest.garch_refit_freq

    @property
    def n_factors(self) -> int:
        return self._K

    # --- In-sample interface ---

    def fit(self, cfg: PipelineConfig, data: dict, factors: dict,
            filtered: dict) -> None:
        K = self._K
        self._universe = filtered["common_tickers"]
        self._exposures = filtered["filtered_exposures"]
        self._garch_weekly = filtered["garch_weekly"]

        pca_factors = factors["pca_factors"]
        F_raw = np.cov(pca_factors.T)[:K, :K]
        self._F_static, _ = shrink_factor_covariance(
            F_raw, pca_factors.values[:, :K],
            cfg=self._shrinkage_cfg, verbose=cfg.verbose,
        )

        weekly_ret = data["weekly_ret"][self._universe].fillna(0)
        weekly_ret = weekly_ret.dropna(thresh=int(0.95 * len(self._universe)))
        self._all_dates = weekly_ret.index
        n_filtered = self._exposures.shape[0]
        self._date_to_idx = {
            d: i for i, d in enumerate(self._all_dates) if i < n_filtered
        }

        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled:
            betas = filtered.get("macro_factor_var_betas")
            if betas is not None:
                if mfv.n_factors is not None:
                    betas = betas.iloc[:mfv.n_factors]
                self._mfv_betas = betas
                self._macro_diffs = macro_weekly_diffs(data["macro"])

        self._factor_arr = pca_factors.values[:, :K]

    def estimate(self, date) -> CovEstimate:
        t = self._date_to_idx.get(date)
        N = len(self._universe)

        B_t = self._exposures[t] if t is not None else np.zeros((N, self._K))

        if date in self._garch_weekly.index:
            D_diag = self._garch_weekly.loc[date].values
        else:
            D_diag = np.ones(N) * 1e-4

        if (self._mfv_betas is not None and self._macro_diffs is not None
                and date in self._macro_diffs.index):
            F_t = predict_factor_cov(
                self._F_static, self._mfv_betas, self._macro_diffs.loc[date]
            )
        else:
            F_t = self._F_static

        return CovEstimate(
            B=B_t, F=F_t, D_diag=D_diag,
            factor_returns=self._factor_arr,
            exposures=self._exposures,
            universe=list(self._universe),
        )

    # --- Walk-forward interface ---

    def reset_walk_forward(self):
        self._cached_garch_weekly = None
        self._cached_garch_params = None
        self._last_garch_refit = -self._cfg.backtest.garch_refit_freq

    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        cfg = self._cfg
        K = self._K
        gc = cfg.filtering.garch
        kc = cfg.filtering.exposure
        bc = cfg.backtest
        universe = train_weekly.columns
        N = len(universe)

        factor_returns, loadings = self._fit_pca_window(train_weekly, K)

        F_raw = np.cov(factor_returns.T)
        if F_raw.ndim == 0:
            F_raw = np.array([[F_raw]])
        F_static, _ = shrink_factor_covariance(
            F_raw, factor_returns.values, cfg=self._shrinkage_cfg, verbose=False,
        )

        if step - self._last_garch_refit >= bc.garch_refit_freq:
            cache_hit = False
            if self._garch_cache is not None and self._garch_cache_key is not None:
                group = self._garch_cache.get(self._garch_cache_key)
                if group is not None and step in group:
                    self._cached_garch_params, self._cached_garch_weekly = group[step]
                    cache_hit = True

            if not cache_hit:
                garch_daily, self._cached_garch_params = fit_garch_parallel(
                    universe, train_daily, p=gc.p, o=gc.o, q=gc.q, n_jobs=gc.n_jobs,
                    prev_params=self._cached_garch_params,
                )
                self._cached_garch_weekly = aggregate_garch_weekly(
                    garch_daily, train_weekly.index,
                )
                if self._garch_cache is not None and self._garch_cache_key is not None:
                    self._garch_cache.setdefault(self._garch_cache_key, {})[step] = (
                        self._cached_garch_params, self._cached_garch_weekly,
                    )

            self._last_garch_refit = step

        if self._cached_garch_weekly is not None and date in self._cached_garch_weekly.index:
            garch_common = self._cached_garch_weekly.columns.intersection(universe)
            D_diag = (self._cached_garch_weekly.loc[date, garch_common]
                      .reindex(universe).fillna(1e-4).values)
        else:
            D_diag = np.ones(N) * 1e-4

        # Per-sector stress on D_diag
        ss = cfg.filtering.sector_stress
        if ss.enabled and self._sector_stress_macro is not None and self._sector_stress_constituents is not None:
            multipliers = compute_sector_stress(
                self._sector_stress_macro, date,
                lookback=ss.lookback, scale=ss.scale,
            )
            D_diag = apply_sector_stress(
                D_diag, list(universe), self._sector_stress_constituents, multipliers,
            )

        B_t, exposures = self._estimate_exposures(
            train_weekly, factor_returns, loadings, universe, kc,
        )

        mfv = cfg.filtering.macro_factor_var
        F_use = F_static
        if mfv.enabled and self._macro_diffs is not None:
            macro_to_date = self._macro_data.loc[:date]
            mfv_betas = fit_macro_factor_var_from_factors(
                factor_returns, macro_to_date,
                rolling_window=cfg.filtering.macro_factor_var_window,
                n_factors=mfv.n_factors,
                ridge_alpha=mfv.ridge_alpha,
            )
            if mfv_betas is not None and date in self._macro_diffs.index:
                F_use = predict_factor_cov(F_static, mfv_betas, self._macro_diffs.loc[date])

        return CovEstimate(
            B=B_t, F=F_use, D_diag=D_diag,
            factor_returns=factor_returns.values,
            loadings=loadings.values if isinstance(loadings, pd.DataFrame) else loadings,
            exposures=exposures,
            universe=list(universe),
        )

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig, garch_cache: dict = None):
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled and "macro" in data:
            self._macro_diffs = macro_weekly_diffs(data["macro"])
            self._macro_data = data["macro"]
        # Sector stress: store macro and constituents for per-sector D_diag scaling
        ss = cfg.filtering.sector_stress
        if ss.enabled and "macro" in data:
            self._sector_stress_macro = data["macro"]
            self._sector_stress_constituents = data.get("constituents")
        else:
            self._sector_stress_macro = None
            self._sector_stress_constituents = None
        self._garch_cache = garch_cache
        self._garch_cache_key = self._make_garch_cache_key(cfg) if garch_cache is not None else None
        self.reset_walk_forward()

    @staticmethod
    def _fit_pca_window(weekly_returns, n_factors):
        ret_filled = weekly_returns.fillna(0)
        ret_demeaned = ret_filled - ret_filled.mean(axis=0)

        pca = PCA()
        pca.fit(ret_demeaned)

        scores, shrunk_components, _ = shrink_and_project(
            ret_demeaned, pca, n_factors, verbose=False,
        )

        factor_returns = pd.DataFrame(
            scores, index=weekly_returns.index,
            columns=[f"PC{i+1}" for i in range(n_factors)],
        )
        loadings = pd.DataFrame(
            shrunk_components.T, index=weekly_returns.columns,
            columns=[f"PC{i+1}" for i in range(n_factors)],
        )
        return factor_returns, loadings

    def _estimate_exposures(self, train_weekly, factor_returns, loadings,
                            universe, kc):
        """Estimate factor exposures B_t using the configured method.

        Returns (B_t, exposures) where B_t is the final (N, K) loading matrix
        and exposures is the full (T, N, K) array (or None for non-Kalman methods).
        """
        method = kc.exposure_method
        K = self._K

        if method == "kalman":
            exposures, _ = run_kalman_filter(
                train_weekly, factor_returns, universe,
                garch_weekly=self._cached_garch_weekly,
                n_factors=K, q_scale=kc.q_scale, a_diag=kc.a_diag,
            )
            B_t = exposures[-1]
            return B_t, exposures

        elif method == "pca_raw":
            # Use PCA loadings directly — no per-asset filtering.
            B_t = loadings.reindex(universe).fillna(0).values  # (N, K)
            T = len(train_weekly)
            exposures = np.broadcast_to(B_t[np.newaxis], (T, B_t.shape[0], K)).copy()
            return B_t, exposures

        elif method == "ols":
            # Per-asset OLS regression of asset returns on factor returns.
            Y = train_weekly[universe].fillna(0).values  # (T, N)
            X = factor_returns.values                     # (T, K)
            # OLS: B = (X'X)^{-1} X'Y  -> (K, N), transpose to (N, K)
            XtX_inv = np.linalg.inv(X.T @ X + 1e-8 * np.eye(K))
            B_t = (XtX_inv @ X.T @ Y).T  # (N, K)
            T = len(train_weekly)
            exposures = np.broadcast_to(B_t[np.newaxis], (T, B_t.shape[0], K)).copy()
            return B_t, exposures

        else:
            raise ValueError(f"Unknown exposure_method: {method!r}")
