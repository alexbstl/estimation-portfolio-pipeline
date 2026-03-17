"""
Pluggable covariance estimation for the factor model pipeline.

All estimators produce (B_t, F_t, D_diag) at each rebalance date,
which combine into Σ_t = B_t F_t B_t' + diag(D_diag).
"""
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jse_shrinkage import shrink_and_project, shrink_factor_covariance

from .config import PipelineConfig
from .filtering import (
    fit_garch_parallel, aggregate_garch_weekly, run_kalman_filter,
    fit_macro_factor_var_from_factors, predict_factor_cov, macro_weekly_diffs,
)


@dataclass
class CovEstimate:
    """Components of factor model covariance at time t."""
    B: np.ndarray       # (N, K) factor loadings
    F: np.ndarray       # (K, K) factor covariance
    D_diag: np.ndarray  # (N,) idiosyncratic variances
    mu_factor: np.ndarray = None  # (K,) filtered expected factor returns (optional)
    mu_asset: np.ndarray = None   # (N,) per-asset expected returns (optional, e.g. Luenberger)
    mu_asset_dk: np.ndarray = None  # (N,) dual Kalman: B @ C_t @ μ_t


def run_return_kalman(factor_returns_arr, F_diag, cfg):
    """Kalman filter for expected factor returns.

    State:     μ_f,t = a · μ_f,{t-1} + η_t,  η ~ N(0, Q)
    Observed:  f_t   = μ_f,t + ε_t,           ε ~ N(0, R)

    Parameters
    ----------
    factor_returns_arr : (T, K) array of realized factor returns
    F_diag : (K,) diagonal of factor covariance (used as observation noise R)
    cfg : ReturnKalmanConfig

    Returns
    -------
    mu_filtered : (T, K) filtered expected factor returns
    """
    T, K = factor_returns_arr.shape
    a = cfg.a_diag
    Q = cfg.q_scale * np.eye(K)
    R = np.diag(F_diag)

    # Initialize state
    x = np.zeros(K)          # prior mean
    P = np.eye(K) * 1e-4     # prior covariance (start uncertain but small)

    mu_filtered = np.zeros((T, K))

    for t in range(T):
        # Predict
        x_pred = a * x
        P_pred = a**2 * P + Q

        # Update
        y = factor_returns_arr[t] - x_pred  # innovation
        S = P_pred + R                       # innovation covariance
        K_gain = P_pred @ np.linalg.inv(S)   # Kalman gain
        x = x_pred + K_gain @ y
        P = (np.eye(K) - K_gain) @ P_pred

        mu_filtered[t] = x

    return mu_filtered


def run_dual_kalman(factor_returns_arr, F_diag, cfg):
    """EKF with augmented state [μ_t; vec(C_t)] in factor space.

    State dynamics:
        μ_{t+1} = a · μ_t + η,   η ~ N(0, q_mu·I)
        C_{t+1} = C_t + ξ,       ξ ~ N(0, q_C·I)

    Observation (nonlinear):
        f_t = C_t @ μ_t + ε,     ε ~ N(0, r_scale · diag(F_diag))

    Linearized via EKF:
        H_t = [C_t | (μ_t^T ⊗ I_K)]   (K × K(1+K))

    Parameters
    ----------
    factor_returns_arr : (T, K) realized factor returns
    F_diag : (K,) diagonal of factor covariance (observation noise scale)
    cfg : DualKalmanConfig

    Returns
    -------
    mu_filtered : (T, K) filtered expected factor returns
    C_filtered : (T, K, K) filtered observation matrices
    """
    T, K = factor_returns_arr.shape
    state_dim = K + K * K  # μ (K) + vec(C) (K²)

    a = cfg.a_diag
    R = cfg.r_scale * np.diag(F_diag)

    # Process noise
    Q = np.zeros((state_dim, state_dim))
    Q[:K, :K] = cfg.q_mu * np.eye(K)
    Q[K:, K:] = cfg.q_C * np.eye(K * K)

    # State transition
    A = np.eye(state_dim)
    A[:K, :K] *= a  # AR(1) for μ

    # Initialize: μ=0, C=I
    z = np.zeros(state_dim)
    z[K:] = np.eye(K).ravel()
    P = np.eye(state_dim) * 1e-4

    mu_filtered = np.zeros((T, K))
    C_filtered = np.zeros((T, K, K))

    for t in range(T):
        # Predict
        z_pred = A @ z
        P_pred = A @ P @ A.T + Q

        # Extract current estimates
        mu_t = z_pred[:K]
        C_t = z_pred[K:].reshape(K, K)

        # Predicted observation: f̂ = C_t @ μ_t
        f_pred = C_t @ mu_t

        # EKF Jacobian H = [∂h/∂μ | ∂h/∂vec(C)]
        # ∂h/∂μ = C_t  (K×K)
        # ∂h_i/∂C_{kl} = μ_l if k==i else 0  →  (μ^T ⊗ I_K)
        H = np.zeros((K, state_dim))
        H[:, :K] = C_t
        # Kronecker: μ^T ⊗ I_K
        for i in range(K):
            H[i, K + i * K: K + (i + 1) * K] = mu_t

        # Innovation
        y = factor_returns_arr[t] - f_pred
        S = H @ P_pred @ H.T + R
        K_gain = P_pred @ H.T @ np.linalg.inv(S)

        # Update
        z = z_pred + K_gain @ y
        P = (np.eye(state_dim) - K_gain @ H) @ P_pred

        mu_filtered[t] = z[:K]
        C_filtered[t] = z[K:].reshape(K, K)

    return mu_filtered, C_filtered


def run_luenberger_t3(returns_arr, garch_var_arr, cfg):
    """Luenberger observer on per-asset returns + Student-t(df) Monte Carlo.

    State:     x̂_{t+1} = x̂_t + L * (r_t - x̂_t)     (deterministic observer)
    Output:    For each asset at time t, draw n_draws from
               t(df) * scale + x̂_t,  where scale is set so that
               Var[draw] = garch_var_t.  Average draws → μ̂_t.

    For t(df), Var = scale² * df/(df-2), so scale = sqrt(var * (df-2)/df).

    Parameters
    ----------
    returns_arr : (T, N) array of realized asset returns
    garch_var_arr : (T, N) array of GARCH variance estimates per asset
    cfg : LuenbergerT3Config

    Returns
    -------
    mu_estimates : (T, N) filtered expected returns per asset
    """
    from scipy.stats import t as t_dist

    T, N = returns_arr.shape
    L = cfg.observer_gain
    df = cfg.df
    n_draws = cfg.n_draws
    rng = np.random.default_rng(cfg.seed)

    x_hat = np.zeros(N)  # initial state estimate
    mu_estimates = np.zeros((T, N))

    for t in range(T):
        # Observer update
        r_t = returns_arr[t]
        x_hat = x_hat + L * (r_t - x_hat)

        # Scale so that Var[draw] = garch_var
        var_t = np.maximum(garch_var_arr[t], 1e-10)
        scale = np.sqrt(var_t * (df - 2) / df)

        # Draw from t(df) centered at x_hat with the right variance
        draws = rng.standard_t(df, size=(n_draws, N)) * scale + x_hat
        mu_estimates[t] = draws.mean(axis=0)

    return mu_estimates


class CovarianceEstimator(ABC):
    """Base class for covariance estimation strategies."""

    @abstractmethod
    def fit(self, cfg: PipelineConfig, data: dict, factors: dict,
            filtered: dict) -> None:
        """Fit on full dataset (in-sample). Called once before estimate() loop."""
        ...

    @abstractmethod
    def estimate(self, date) -> CovEstimate:
        """Return covariance components for a given date (in-sample)."""
        ...

    @abstractmethod
    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        """Re-estimate on a training window (walk-forward). Returns estimate at window end."""
        ...

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig):
        """Optional setup before walk-forward loop. Default is no-op."""
        pass

    @property
    @abstractmethod
    def n_factors(self) -> int:
        ...


class PCAKalmanEstimator(CovarianceEstimator):
    """PCA factors + Kalman-filtered loadings + GARCH idiosyncratic variance.

    Optionally applies macro-conditioned factor variance regression to make
    the factor covariance diagonal time-varying.
    """

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K = cfg.factors.n_factors
        self._shrinkage_cfg = cfg.shrinkage.to_dict()

        # Populated by fit()
        self._exposures = None
        self._garch_weekly = None
        self._F_static = None
        self._mfv_betas = None
        self._macro_diffs = None
        self._universe = None
        self._all_dates = None
        self._date_to_idx = None

        # Walk-forward state
        self._cached_garch_weekly = None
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

        # Static factor covariance (with optional Ledoit-Wolf)
        pca_factors = factors["pca_factors"]
        F_raw = np.cov(pca_factors.T)[:K, :K]
        self._F_static, _ = shrink_factor_covariance(
            F_raw, pca_factors.values[:, :K],
            cfg=self._shrinkage_cfg, verbose=cfg.verbose,
        )

        # Date mapping
        weekly_ret = data["weekly_ret"][self._universe].fillna(0)
        weekly_ret = weekly_ret.dropna(thresh=int(0.95 * len(self._universe)))
        self._all_dates = weekly_ret.index
        n_filtered = self._exposures.shape[0]
        self._date_to_idx = {
            d: i for i, d in enumerate(self._all_dates) if i < n_filtered
        }

        # Macro-conditioned factor variance
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled:
            betas = filtered.get("macro_factor_var_betas")
            if betas is not None:
                if mfv.n_factors is not None:
                    betas = betas.iloc[:mfv.n_factors]
                self._mfv_betas = betas
                self._macro_diffs = macro_weekly_diffs(data["macro"])

        # Factor return Kalman filter (for mu_source="factor_kalman")
        rkc = cfg.portfolio.return_kalman
        factor_arr = pca_factors.values[:, :K]
        F_diag = np.diag(self._F_static)
        mu_filtered = run_return_kalman(factor_arr, F_diag, rkc)
        self._mu_factor_all = mu_filtered  # (T, K)
        self._mu_factor_burn_in = rkc.burn_in

        # Luenberger observer + t_3 draws (for mu_source="luenberger_t3")
        lt3_cfg = cfg.portfolio.luenberger_t3
        returns_arr = weekly_ret.values  # (T, N)
        # Align GARCH weekly with weekly_ret dates
        garch_aligned = self._garch_weekly.reindex(
            index=weekly_ret.index, columns=self._universe
        ).fillna(1e-4).values
        self._mu_asset_all = run_luenberger_t3(returns_arr, garch_aligned, lt3_cfg)

        # Dual Kalman: joint [μ; vec(C)] estimation (for mu_source="dual_kalman")
        dkc = cfg.portfolio.dual_kalman
        dk_mu, dk_C = run_dual_kalman(factor_arr, F_diag, dkc)
        self._dk_mu_all = dk_mu    # (T, K)
        self._dk_C_all = dk_C      # (T, K, K)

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

        # Factor return Kalman estimate
        mu_factor = None
        if t is not None and t < self._mu_factor_all.shape[0]:
            mu_factor = self._mu_factor_all[t]

        # Luenberger + t_3 asset-level estimate
        mu_asset = None
        if t is not None and t < self._mu_asset_all.shape[0]:
            mu_asset = self._mu_asset_all[t]

        # Dual Kalman: use C_t-adjusted μ and optionally B_effective = B @ C_t
        if t is not None and t < self._dk_mu_all.shape[0]:
            dk_mu = self._dk_mu_all[t]
            dk_C = self._dk_C_all[t]
            # Asset-level expected return: B_t @ C_t @ μ_t
            mu_asset_dk = B_t @ dk_C @ dk_mu
        else:
            mu_asset_dk = None

        return CovEstimate(B=B_t, F=F_t, D_diag=D_diag, mu_factor=mu_factor,
                           mu_asset=mu_asset, mu_asset_dk=mu_asset_dk)

    # --- Walk-forward interface ---

    def reset_walk_forward(self):
        """Reset cached state for a new walk-forward run."""
        self._cached_garch_weekly = None
        self._last_garch_refit = -self._cfg.backtest.garch_refit_freq

    def fit_window(self, train_weekly: pd.DataFrame, train_daily: pd.DataFrame,
                   date, step: int) -> CovEstimate:
        cfg = self._cfg
        K = self._K
        gc = cfg.filtering.garch
        kc = cfg.filtering.kalman
        bc = cfg.backtest
        universe = train_weekly.columns

        # 1. PCA with shrinkage
        factor_returns, loadings = self._fit_pca_window(train_weekly, K)

        # Static factor covariance
        F_raw = np.cov(factor_returns.T)
        if F_raw.ndim == 0:
            F_raw = np.array([[F_raw]])
        F_static, _ = shrink_factor_covariance(
            F_raw, factor_returns.values, cfg=self._shrinkage_cfg, verbose=False,
        )

        # 2. GARCH (periodic refit)
        if step - self._last_garch_refit >= bc.garch_refit_freq:
            garch_daily = fit_garch_parallel(
                universe, train_daily, p=gc.p, q=gc.q, n_jobs=gc.n_jobs,
            )
            self._cached_garch_weekly = aggregate_garch_weekly(
                garch_daily, train_weekly.index,
            )
            self._last_garch_refit = step

        # D_diag for this date
        N = len(universe)
        if self._cached_garch_weekly is not None and date in self._cached_garch_weekly.index:
            garch_common = self._cached_garch_weekly.columns.intersection(universe)
            D_diag = (self._cached_garch_weekly.loc[date, garch_common]
                      .reindex(universe).fillna(1e-4).values)
        else:
            D_diag = np.ones(N) * 1e-4

        # 3. Kalman filter → B_t
        exposures, _ = run_kalman_filter(
            train_weekly, factor_returns, universe,
            garch_weekly=self._cached_garch_weekly,
            n_factors=K, q_scale=kc.q_scale, a_diag=kc.a_diag,
        )
        B_t = exposures[-1]

        # 4. Macro-conditioned factor variance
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

        # 5. Factor return Kalman filter
        rkc = cfg.portfolio.return_kalman
        F_diag = np.diag(F_static)
        mu_filtered = run_return_kalman(factor_returns.values, F_diag, rkc)
        mu_factor = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(K)

        # 6. Luenberger observer + t_3 draws (asset-level)
        lt3_cfg = cfg.portfolio.luenberger_t3
        returns_arr = train_weekly.values
        garch_aligned = (self._cached_garch_weekly.reindex(
            index=train_weekly.index, columns=universe
        ).fillna(1e-4).values if self._cached_garch_weekly is not None
            else np.ones_like(returns_arr) * 1e-4)
        mu_asset_all = run_luenberger_t3(returns_arr, garch_aligned, lt3_cfg)
        mu_asset = mu_asset_all[-1] if len(mu_asset_all) > 0 else np.zeros(N)

        # 7. Dual Kalman: joint [μ; vec(C)]
        dkc = cfg.portfolio.dual_kalman
        dk_mu, dk_C = run_dual_kalman(factor_returns.values, F_diag, dkc)
        if len(dk_mu) > 0:
            mu_asset_dk = B_t @ dk_C[-1] @ dk_mu[-1]
        else:
            mu_asset_dk = np.zeros(N)

        return CovEstimate(B=B_t, F=F_use, D_diag=D_diag, mu_factor=mu_factor,
                           mu_asset=mu_asset, mu_asset_dk=mu_asset_dk)

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig):
        """Pre-compute macro diffs and store macro data for walk-forward."""
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled and "macro" in data:
            self._macro_diffs = macro_weekly_diffs(data["macro"])
            self._macro_data = data["macro"]
        self.reset_walk_forward()

    @staticmethod
    def _fit_pca_window(weekly_returns, n_factors):
        """Fit PCA on a window with optional JSE shrinkage."""
        from jse_shrinkage import shrink_and_project
        ret_filled = weekly_returns.fillna(0)
        ret_demeaned = ret_filled - ret_filled.mean(axis=0)

        pca = PCA()
        pca.fit(ret_demeaned)

        # Use the instance's shrinkage config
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


def build_estimator(cfg: PipelineConfig) -> CovarianceEstimator:
    """Factory: build a CovarianceEstimator from config."""
    method = cfg.filtering.covariance_method
    if method == "pca_kalman":
        return PCAKalmanEstimator(cfg)
    else:
        raise ValueError(f"Unknown covariance method: {method!r}")
