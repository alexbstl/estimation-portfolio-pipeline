"""
Hybrid FWL (Frisch-Waugh-Lovell) covariance estimator.

Σ_t = B_t F_t B_t' + diag(D_diag)

where B_t = [B_etf | B_pca_resid] and F_t = block_diag(F_etf, F_pca_resid).

Stage 1: Regress asset returns on ETF factor returns (observable factors).
Stage 2: PCA on the residuals (latent factors orthogonal to ETFs by construction).
Stage 3: GARCH on final residuals for D_diag.

The FWL decomposition guarantees zero correlation between the two factor blocks,
eliminating cross-block multicollinearity.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import PipelineConfig
from .covariance import register_estimator, CovarianceEstimator, CovEstimate
from .filtering import fit_garch_parallel, aggregate_garch_weekly


@register_estimator("hybrid_fwl")
class HybridFWLEstimator(CovarianceEstimator):
    """FWL hybrid factor model: observable ETF factors + latent PCA on residuals.

    Config fields used:
      - factors.n_factors: number of *residual* PCA factors (K_pca)
      - factors.selection: factor count method (passed through to PCA)
      - filtering.garch: GARCH config for D_diag
      - filtering.exposure: not used (B_etf is OLS, B_pca is PCA loadings)
    """

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K_pca = cfg.factors.n_factors  # residual PCA factors
        self._K_etf = 0  # set dynamically per window

        # GARCH caching
        self._garch_cache = None
        self._garch_cache_key = None
        self._cached_garch_params = None
        self._cached_garch_weekly = None
        self._last_garch_refit = -cfg.backtest.garch_refit_freq

        # ETF data (set in prepare_walk_forward)
        self._etf_weekly_ret = None

    @property
    def n_factors(self) -> int:
        return self._K_etf + self._K_pca

    # ------------------------------------------------------------------
    # In-sample interface (not used for walk-forward, stub implementation)
    # ------------------------------------------------------------------

    def fit(self, cfg, data, factors, filtered):
        pass

    def estimate(self, date):
        raise NotImplementedError("HybridFWLEstimator only supports walk-forward mode")

    # ------------------------------------------------------------------
    # Walk-forward interface
    # ------------------------------------------------------------------

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig, garch_cache=None):
        """Store ETF returns for use in fit_window."""
        etf_wr = data.get("etf_weekly_ret")
        if etf_wr is None or etf_wr.empty:
            raise ValueError(
                "hybrid_fwl requires ETF return data. Run collect_data() with "
                "etf_tickers configured, or check that etf_returns_weekly.parquet exists."
            )
        self._etf_weekly_ret = etf_wr
        self._etf_daily_ret = data.get("etf_daily_ret", pd.DataFrame())
        self._garch_cache = garch_cache
        self._garch_cache_key = self._make_garch_cache_key(cfg) if garch_cache is not None else None
        self._cached_garch_params = None
        self._cached_garch_weekly = None
        self._last_garch_refit = -cfg.backtest.garch_refit_freq

    @staticmethod
    def _make_garch_cache_key(cfg: PipelineConfig) -> tuple:
        gc = cfg.filtering.garch
        bc = cfg.backtest
        return ("fwl", gc.p, gc.o, gc.q, bc.window_type, bc.window_weeks, bc.garch_refit_freq)

    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        cfg = self._cfg
        K_pca = self._K_pca
        gc = cfg.filtering.garch
        bc = cfg.backtest
        universe = train_weekly.columns
        N = len(universe)

        # --- Stage 1: ETF regression ---
        # Align ETF returns to the training window
        etf_weekly = self._etf_weekly_ret.reindex(train_weekly.index)
        # Drop ETFs that are all-NaN in this window (e.g. XLC before 2018)
        etf_weekly = etf_weekly.dropna(axis=1, how="all").ffill().fillna(0)
        K_etf = etf_weekly.shape[1]
        self._K_etf = K_etf
        etf_names = list(etf_weekly.columns)

        Y = train_weekly.fillna(0).values  # (T, N)
        X_etf = etf_weekly.values           # (T, K_etf)
        T = Y.shape[0]

        # OLS: B_etf = (X'X)^{-1} X'Y -> (K_etf, N), transpose to (N, K_etf)
        XtX_reg = X_etf.T @ X_etf + 1e-8 * np.eye(K_etf)
        B_etf = (np.linalg.solve(XtX_reg, X_etf.T @ Y)).T  # (N, K_etf)

        # ETF factor returns are the ETF returns themselves
        F_etf_returns = X_etf  # (T, K_etf)

        # Residuals: what ETFs don't explain
        residuals = Y - X_etf @ B_etf.T  # (T, N)

        # --- Stage 2: PCA on residuals ---
        resid_demeaned = residuals - residuals.mean(axis=0)

        # Clamp K_pca to rank of residuals
        effective_K_pca = min(K_pca, min(T, N) - 1, N - K_etf)
        effective_K_pca = max(effective_K_pca, 1)

        pca = PCA(n_components=effective_K_pca)
        pca_scores = pca.fit_transform(resid_demeaned)  # (T, K_pca)
        pca_loadings = pca.components_.T                 # (N, K_pca)

        # --- Combine ---
        K_total = K_etf + effective_K_pca
        B_combined = np.hstack([B_etf, pca_loadings])  # (N, K_total)

        # Factor covariance: block diagonal
        F_etf = np.cov(F_etf_returns.T) if K_etf > 1 else np.array([[np.var(F_etf_returns)]])
        F_pca = np.diag(pca.explained_variance_)  # diagonal by PCA construction

        F_combined = np.zeros((K_total, K_total))
        F_combined[:K_etf, :K_etf] = F_etf
        F_combined[K_etf:, K_etf:] = F_pca

        # Ensure PSD
        F_combined = (F_combined + F_combined.T) / 2
        min_eig = np.linalg.eigvalsh(F_combined).min()
        if min_eig < 1e-8:
            F_combined += (1e-8 - min_eig) * np.eye(K_total)

        # --- Stage 3: GARCH on final residuals for D_diag ---
        final_residuals = residuals - pca_scores @ pca_loadings.T  # (T, N)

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

        # Combined factor returns for return estimators (ETF + PCA residual)
        all_factor_returns = np.hstack([F_etf_returns, pca_scores])  # (T, K_total)

        # Daily factor projection function for return estimators.
        # FWL needs: (1) ETF daily returns as-is, (2) daily residual PCA scores.
        # Capture variables for the closure.
        _etf_daily = self._etf_daily_ret
        _B_etf = B_etf
        _pca_load = pca_loadings
        _universe = list(universe)
        _etf_names = etf_names

        def _daily_factor_fn(train_daily: pd.DataFrame) -> np.ndarray:
            """Project daily returns → [ETF returns | residual PCA scores]."""
            # ETF daily returns aligned to training window
            etf_d = _etf_daily.reindex(train_daily.index)
            etf_d = etf_d[_etf_names].ffill().fillna(0).values  # (T_d, K_etf)
            # Asset daily returns
            daily_vals = train_daily[_universe].fillna(0).values  # (T_d, N)
            # Residuals from ETF regression (using weekly B_etf)
            daily_resid = daily_vals - etf_d @ _B_etf.T  # (T_d, N)
            # Project residuals through PCA loadings
            daily_pca = daily_resid @ _pca_load  # (T_d, K_pca)
            return np.hstack([etf_d, daily_pca])  # (T_d, K_total)

        pca_loadings_df = pd.DataFrame(
            pca_loadings, index=universe,
            columns=[f"ResidPC{i+1}" for i in range(effective_K_pca)],
        )

        return CovEstimate(
            B=B_combined,
            F=F_combined,
            D_diag=D_diag,
            factor_returns=all_factor_returns,
            loadings=pca_loadings_df,
            exposures=None,
            universe=list(universe),
            K_primary=K_etf + effective_K_pca,
            _daily_factor_fn=_daily_factor_fn,
        )
