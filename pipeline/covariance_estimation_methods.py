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
from numba import njit
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jse_shrinkage import shrink_and_project, shrink_factor_covariance

from .config import PipelineConfig
from .covariance import register_estimator, CovarianceEstimator, CovEstimate
from .filtering import (
    fit_garch_parallel, aggregate_garch_weekly, run_kalman_filter,
    fit_macro_factor_var_from_factors, predict_factor_cov, macro_weekly_diffs,
)


# ---------------------------------------------------------------------------
# Numba-accelerated return estimator cores
# ---------------------------------------------------------------------------

@njit(cache=True)
def _return_kalman_core(factor_returns, a, Q, R):
    """JIT-compiled factor return Kalman filter.

    State:    μ_{t+1} = a · μ_t + η,   η ~ N(0, Q)
    Observed: f_t     = μ_t + ε,        ε ~ N(0, R)
    """
    T, K = factor_returns.shape
    x = np.zeros(K)
    P = np.eye(K) * 1e-4
    I_K = np.eye(K)
    mu_filtered = np.zeros((T, K))

    for t in range(T):
        x_pred = a * x
        P_pred = a * a * P + Q
        y = factor_returns[t] - x_pred
        S = P_pred + R
        K_gain = P_pred @ np.linalg.inv(S)
        x = x_pred + K_gain @ y
        P = (I_K - K_gain) @ P_pred
        mu_filtered[t] = x

    return mu_filtered


@njit(cache=True)
def _robust_kalman_core(factor_returns, a, Q, R, df):
    """JIT-compiled Student-t robust Kalman filter on expected factor returns.

    Identical to _return_kalman_core but scales the Kalman gain down for outliers
    using the score function of the Student-t distribution (single VB iteration):

        ν_t = (df + K) / (df + z_t²)    where z_t² = yᵀ S⁻¹ y  (Mahalanobis²)

    When the innovation y is consistent with the model (z_t² small), ν_t ≈ 1 and
    the update reduces to standard Kalman.  When z_t² is large (outlier), ν_t → 0
    and the gain shrinks toward zero — the outlier is mostly ignored.

    Mechanically: we inflate the effective observation noise by 1/ν_t before
    computing the gain, which is equivalent to treating the outlier as coming from
    a distribution with higher variance:

        S_robust = P_pred + R / ν_t       (larger → smaller gain)
        K_t      = P_pred @ inv(S_robust)

    This is the single fixed-point iteration of the variational Bayes (VB) update
    for a linear Gaussian state-space model with Student-t measurement noise.
    It is NOT the exact optimal filter — the true posterior is non-Gaussian and
    cannot be propagated in closed form (see Roth, Özkan & Gustafsson, ICASSP 2013).
    The approximation is cheap (one extra matrix inverse per step) and well-behaved.
    """
    T, K = factor_returns.shape
    x = np.zeros(K)
    P = np.eye(K) * 1e-4
    I_K = np.eye(K)
    mu_filtered = np.zeros((T, K))

    for t in range(T):
        x_pred = a * x
        P_pred = a * a * P + Q

        y = factor_returns[t] - x_pred
        S = P_pred + R

        z_sq = y @ np.linalg.inv(S) @ y        # Mahalanobis²
        nu_t = (df + K) / (df + z_sq)          # ∈ (0, 1] — shrinks for outliers

        K_gain = P_pred @ np.linalg.inv(P_pred + R / nu_t)

        x = x_pred + K_gain @ y
        P = (I_K - K_gain) @ P_pred
        mu_filtered[t] = x

    return mu_filtered


@njit(cache=True)
def _dual_kalman_core(factor_returns, a, Q, R):
    """JIT-compiled dual EKF with augmented state [μ_t; vec(C_t)].

    State dynamics:
        μ_{t+1} = a · μ_t + η,   η ~ N(0, q_mu·I)
        C_{t+1} = C_t + ξ,       ξ ~ N(0, q_C·I)
    Observation (nonlinear):
        f_t = C_t @ μ_t + ε,     ε ~ N(0, R)
    """
    T, K = factor_returns.shape
    state_dim = K + K * K

    A = np.eye(state_dim)
    for i in range(K):
        A[i, i] = a

    z = np.zeros(state_dim)
    for i in range(K):
        z[K + i * K + i] = 1.0

    P = np.eye(state_dim) * 1e-4
    I_state = np.eye(state_dim)

    mu_filtered = np.zeros((T, K))
    C_filtered = np.zeros((T, K, K))

    for t in range(T):
        z_pred = A @ z
        P_pred = A @ P @ A.T + Q

        mu_t = z_pred[:K]
        C_t = z_pred[K:].reshape(K, K)
        f_pred = C_t @ mu_t

        H = np.zeros((K, state_dim))
        H[:, :K] = C_t
        for i in range(K):
            for j in range(K):
                H[i, K + i * K + j] = mu_t[j]

        y = factor_returns[t] - f_pred
        S = H @ P_pred @ H.T + R
        K_gain = P_pred @ H.T @ np.linalg.inv(S)

        z = z_pred + K_gain @ y
        P = (I_state - K_gain @ H) @ P_pred

        mu_filtered[t] = z[:K]
        C_filtered[t] = z[K:].reshape(K, K)

    return mu_filtered, C_filtered


# ---------------------------------------------------------------------------
# Runner functions (prepare arrays, call JIT cores)
# ---------------------------------------------------------------------------

def run_return_kalman(factor_returns_arr, F_diag, cfg, freq_scale=1.0):
    """Kalman filter for expected factor returns.

    freq_scale: divides Q by this value (e.g. 5.0 for daily data with weekly-calibrated q_scale).
    """
    a = cfg.a_diag
    Q = np.ascontiguousarray((cfg.q_scale / freq_scale) * np.eye(factor_returns_arr.shape[1]), dtype=np.float64)
    R = np.ascontiguousarray(np.diag(F_diag), dtype=np.float64)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _return_kalman_core(arr, a, Q, R)


def run_robust_kalman(factor_returns_arr, F_diag, cfg, freq_scale=1.0):
    """Robust Student-t Kalman filter for expected factor returns.

    freq_scale: divides Q by this value (e.g. 5.0 for daily data with weekly-calibrated q_scale).
    """
    a = cfg.a_diag
    Q = np.ascontiguousarray((cfg.q_scale / freq_scale) * np.eye(factor_returns_arr.shape[1]), dtype=np.float64)
    R = np.ascontiguousarray(np.diag(F_diag), dtype=np.float64)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _robust_kalman_core(arr, a, Q, R, float(cfg.df))


def run_dual_kalman(factor_returns_arr, F_diag, cfg, freq_scale=1.0):
    """EKF with augmented state [μ_t; vec(C_t)] in factor space."""
    K = factor_returns_arr.shape[1]
    state_dim = K + K * K

    a = cfg.a_diag
    R = np.ascontiguousarray(cfg.r_scale * np.diag(F_diag), dtype=np.float64)

    Q = np.zeros((state_dim, state_dim))
    Q[:K, :K] = (cfg.q_mu / freq_scale) * np.eye(K)
    Q[K:, K:] = (cfg.q_C / freq_scale) * np.eye(K * K)
    Q = np.ascontiguousarray(Q, dtype=np.float64)

    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _dual_kalman_core(arr, a, Q, R)


@njit(cache=True)
def _robust_dual_kalman_core(factor_returns, a, Q, R, df):
    """JIT-compiled dual EKF with Student-t robust measurement updates.

    Identical to _dual_kalman_core but applies the VB outlier-robust gain
    scaling from _robust_kalman_core to the EKF innovation at each step:

        z_t²   = yᵀ S_t⁻¹ y          (Mahalanobis² using EKF innovation cov)
        ν_t    = (df + K) / (df + z_t²)   ∈ (0, 1]
        S_rob  = H P_pred Hᵀ + R / ν_t   (inflated obs noise for outliers)
        K_t    = P_pred Hᵀ S_rob⁻¹        (smaller gain for large innovations)

    This combines the adaptive uncertainty tracking of the dual EKF with the
    outlier protection of robust Kalman — doubly adaptive gain.
    """
    T, K = factor_returns.shape
    state_dim = K + K * K

    A = np.eye(state_dim)
    for i in range(K):
        A[i, i] = a

    z = np.zeros(state_dim)
    for i in range(K):
        z[K + i * K + i] = 1.0

    P = np.eye(state_dim) * 1e-4
    I_state = np.eye(state_dim)

    mu_filtered = np.zeros((T, K))
    C_filtered = np.zeros((T, K, K))

    for t in range(T):
        z_pred = A @ z
        P_pred = A @ P @ A.T + Q

        mu_t = z_pred[:K]
        C_t = z_pred[K:].reshape(K, K)
        f_pred = C_t @ mu_t

        H = np.zeros((K, state_dim))
        H[:, :K] = C_t
        for i in range(K):
            for j in range(K):
                H[i, K + i * K + j] = mu_t[j]

        y = factor_returns[t] - f_pred
        S = H @ P_pred @ H.T + R

        z_sq = y @ np.linalg.inv(S) @ y
        nu_t = (df + K) / (df + z_sq)

        S_rob = H @ P_pred @ H.T + R / nu_t
        K_gain = P_pred @ H.T @ np.linalg.inv(S_rob)

        z = z_pred + K_gain @ y
        P = (I_state - K_gain @ H) @ P_pred

        mu_filtered[t] = z[:K]
        C_filtered[t] = z[K:].reshape(K, K)

    return mu_filtered, C_filtered


def run_robust_dual_kalman(factor_returns_arr, F_diag, cfg, freq_scale=1.0):
    """Robust dual EKF: augmented [μ_t; vec(C_t)] state with Student-t VB gain scaling."""
    K = factor_returns_arr.shape[1]
    state_dim = K + K * K
    a = cfg.a_diag
    R = np.ascontiguousarray(cfg.r_scale * np.diag(F_diag), dtype=np.float64)
    Q = np.zeros((state_dim, state_dim))
    Q[:K, :K] = (cfg.q_mu / freq_scale) * np.eye(K)
    Q[K:, K:] = (cfg.q_C / freq_scale) * np.eye(K * K)
    Q = np.ascontiguousarray(Q, dtype=np.float64)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _robust_dual_kalman_core(arr, a, Q, R, float(cfg.df))


def run_luenberger(returns_arr, B_arr, cfg):
    """Luenberger observer for expected factor returns, projecting to asset space.

    The factor model gives us the output equation:
        r_t = B_t @ μ_f,t + ε_t          (N-dim, observed)

    where μ_f,t ∈ ℝ^K is the latent expected factor return vector and B_t ∈ ℝ^{N×K}
    are the Kalman-filtered PCA loadings. This defines a proper state-space observer:

        State dynamics:  μ_f,t = a · μ_f,{t-1} + η_t       (factor space, K-dim)
        Output equation: r_t   = B_t @ μ_f,t + ε_t          (asset space, N-dim)
        Observer update: x̂_t  = a·x̂_{t-1} + L·(r_t - B_t @ a·x̂_{t-1})

    The gain L: ℝ^N → ℝ^K maps asset-space innovations back to factor space.
    We use L = L_scalar * B_t.T / N, a scaled pseudo-inverse of B_t — this is
    a fixed-gain approximation to the optimal Kalman gain:

        K_t = P_pred @ B_t.T @ inv(B_t @ P_pred @ B_t.T + R)

    A Kalman filter computes K_t optimally at each step via the Riccati equation
    using the noise covariances (Q, R). The Luenberger observer uses a constant
    L_scalar instead — cheaper, no covariance tracking, but loses optimality.

    Note on PCA dependence: this observer still requires B_t from the Kalman-filtered
    PCA exposures. Skipping PCA entirely would require jointly estimating the factor
    structure and expected returns from raw asset returns (e.g., via EM or a full
    Bayesian factor model) — a natural extension but a different pipeline architecture.

    Output: μ_asset,t = B_t @ x̂_t   (project latent state back to asset space)
    """
    T, N = returns_arr.shape
    T_B, _, K = B_arr.shape
    T_eff = min(T, T_B)

    L_scalar = cfg.observer_gain
    a = cfg.a_diag

    x_hat = np.zeros(K)
    mu_estimates = np.zeros((T, N))

    for t in range(T_eff):
        B_t = B_arr[t]
        x_pred = a * x_hat
        innov = returns_arr[t] - B_t @ x_pred
        x_hat = x_pred + L_scalar * (B_t.T @ innov) / N
        mu_estimates[t] = B_t @ x_hat

    return mu_estimates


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

        F_diag = np.diag(self._F_static)
        factor_arr = pca_factors.values[:, :K]
        weekly_arr = weekly_ret.values

        rkc = cfg.portfolio.return_kalman
        self._mu_factor_all = run_return_kalman(factor_arr, F_diag, rkc)
        self._mu_factor_burn_in = rkc.burn_in

        rkc_robust = cfg.portfolio.robust_kalman
        self._mu_factor_robust_all = run_robust_kalman(factor_arr, F_diag, rkc_robust)

        lt3_cfg = cfg.portfolio.luenberger
        self._mu_asset_all = run_luenberger(weekly_arr, self._exposures, lt3_cfg)

        dkc = cfg.portfolio.dual_kalman
        dk_mu, dk_C = run_dual_kalman(factor_arr, F_diag, dkc)
        self._dk_mu_all = dk_mu
        self._dk_C_all = dk_C

        rdkc = cfg.portfolio.robust_dual_kalman
        rdk_mu, rdk_C = run_robust_dual_kalman(factor_arr, F_diag, rdkc)
        self._rdk_mu_all = rdk_mu
        self._rdk_C_all = rdk_C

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

        mu_factor = None
        if t is not None and t < self._mu_factor_all.shape[0]:
            mu_factor = self._mu_factor_all[t]

        mu_factor_robust = None
        if t is not None and t < self._mu_factor_robust_all.shape[0]:
            mu_factor_robust = self._mu_factor_robust_all[t]

        mu_asset = None
        if t is not None and t < self._mu_asset_all.shape[0]:
            mu_asset = self._mu_asset_all[t]

        if t is not None and t < self._dk_mu_all.shape[0]:
            dk_mu = self._dk_mu_all[t]
            dk_C = self._dk_C_all[t]
            mu_asset_dk = B_t @ dk_C @ dk_mu
        else:
            mu_asset_dk = None

        if t is not None and t < self._rdk_mu_all.shape[0]:
            mu_asset_robust_dk = B_t @ self._rdk_C_all[t] @ self._rdk_mu_all[t]
        else:
            mu_asset_robust_dk = None

        return CovEstimate(B=B_t, F=F_t, D_diag=D_diag, mu_factor=mu_factor,
                           mu_factor_robust=mu_factor_robust,
                           mu_asset=mu_asset, mu_asset_dk=mu_asset_dk,
                           mu_asset_robust_dk=mu_asset_robust_dk)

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
        mu_source = cfg.portfolio.mu_source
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

        F_diag = np.diag(F_static)
        factor_arr = factor_returns.values  # weekly factor returns (T_w, K)

        # Daily factor returns for mu_freq="daily" estimators:
        # project daily asset returns through PCA loadings (fitted on weekly data).
        # loadings is (N, K) from _fit_pca_window.
        daily_factor_arr = None   # computed lazily below

        def _get_daily_factor_arr():
            nonlocal daily_factor_arr
            if daily_factor_arr is None:
                daily_vals = train_daily[universe].fillna(0).values  # (T_d, N)
                daily_factor_arr = daily_vals @ loadings  # (T_d, K)
            return daily_factor_arr

        # Scale factor: daily expected return -> weekly (multiply by trading days/week)
        DAILY_TO_WEEKLY = 5.0

        if mu_source == "factor_kalman":
            rkc = cfg.portfolio.return_kalman
            if rkc.mu_freq == "daily":
                darr = _get_daily_factor_arr()
                # Scale R and Q by 1/5 for daily frequency, output × 5 for weekly.
                mu_filtered = run_return_kalman(darr, F_diag / DAILY_TO_WEEKLY, rkc, freq_scale=DAILY_TO_WEEKLY)
                mu_factor = mu_filtered[-1] * DAILY_TO_WEEKLY if len(mu_filtered) > 0 else np.zeros(K)
            else:
                mu_filtered = run_return_kalman(factor_arr, F_diag, rkc)
                mu_factor = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(K)
            mu_factor_robust = np.zeros(K)
            mu_asset = np.zeros(N)
            mu_asset_dk = np.zeros(N)
            mu_asset_robust_dk = np.zeros(N)

        elif mu_source == "robust_kalman":
            rkc_robust = cfg.portfolio.robust_kalman
            if rkc_robust.mu_freq == "daily":
                darr = _get_daily_factor_arr()
                mu_filtered = run_robust_kalman(darr, F_diag / DAILY_TO_WEEKLY, rkc_robust, freq_scale=DAILY_TO_WEEKLY)
                mu_factor_robust = mu_filtered[-1] * DAILY_TO_WEEKLY if len(mu_filtered) > 0 else np.zeros(K)
            else:
                mu_filtered = run_robust_kalman(factor_arr, F_diag, rkc_robust)
                mu_factor_robust = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(K)
            mu_factor = np.zeros(K)
            mu_asset = np.zeros(N)
            mu_asset_dk = np.zeros(N)
            mu_asset_robust_dk = np.zeros(N)

        elif mu_source == "luenberger":
            lt3_cfg = cfg.portfolio.luenberger
            returns_arr = train_weekly.values
            mu_asset_all = run_luenberger(returns_arr, exposures, lt3_cfg)
            mu_factor = np.zeros(K)
            mu_factor_robust = np.zeros(K)
            mu_asset = mu_asset_all[-1] if len(mu_asset_all) > 0 else np.zeros(N)
            mu_asset_dk = np.zeros(N)
            mu_asset_robust_dk = np.zeros(N)

        elif mu_source == "dual_kalman":
            dkc = cfg.portfolio.dual_kalman
            if dkc.mu_freq == "daily":
                darr = _get_daily_factor_arr()
                dk_mu, dk_C = run_dual_kalman(darr, F_diag / DAILY_TO_WEEKLY, dkc, freq_scale=DAILY_TO_WEEKLY)
                mu_asset_dk = B_t @ dk_C[-1] @ (dk_mu[-1] * DAILY_TO_WEEKLY) if len(dk_mu) > 0 else np.zeros(N)
            else:
                dk_mu, dk_C = run_dual_kalman(factor_arr, F_diag, dkc)
                mu_asset_dk = B_t @ dk_C[-1] @ dk_mu[-1] if len(dk_mu) > 0 else np.zeros(N)
            mu_factor = np.zeros(K)
            mu_factor_robust = np.zeros(K)
            mu_asset = np.zeros(N)
            mu_asset_robust_dk = np.zeros(N)

        elif mu_source == "robust_dual_kalman":
            rdkc = cfg.portfolio.robust_dual_kalman
            if rdkc.mu_freq == "daily":
                darr = _get_daily_factor_arr()
                rdk_mu, rdk_C = run_robust_dual_kalman(darr, F_diag / DAILY_TO_WEEKLY, rdkc, freq_scale=DAILY_TO_WEEKLY)
                mu_asset_robust_dk = B_t @ rdk_C[-1] @ (rdk_mu[-1] * DAILY_TO_WEEKLY) if len(rdk_mu) > 0 else np.zeros(N)
            else:
                rdk_mu, rdk_C = run_robust_dual_kalman(factor_arr, F_diag, rdkc)
                mu_asset_robust_dk = B_t @ rdk_C[-1] @ rdk_mu[-1] if len(rdk_mu) > 0 else np.zeros(N)
            mu_factor = np.zeros(K)
            mu_factor_robust = np.zeros(K)
            mu_asset = np.zeros(N)
            mu_asset_dk = np.zeros(N)

        else:
            mu_factor = np.zeros(K)
            mu_factor_robust = np.zeros(K)
            mu_asset = np.zeros(N)
            mu_asset_dk = np.zeros(N)
            mu_asset_robust_dk = np.zeros(N)

        return CovEstimate(B=B_t, F=F_use, D_diag=D_diag, mu_factor=mu_factor,
                           mu_factor_robust=mu_factor_robust,
                           mu_asset=mu_asset, mu_asset_dk=mu_asset_dk,
                           mu_asset_robust_dk=mu_asset_robust_dk)

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig, garch_cache: dict = None):
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled and "macro" in data:
            self._macro_diffs = macro_weekly_diffs(data["macro"])
            self._macro_data = data["macro"]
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
