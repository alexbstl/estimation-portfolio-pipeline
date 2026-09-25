"""Macro-driven Kalman filter for factor returns.

State model with exogenous macro input:
    mu_{f,t+1} = a * mu_{f,t} + Phi @ z_t + eta_t,   eta ~ N(0, Q)
    f_t        = mu_{f,t} + eps_t,                     eps ~ N(0, R)

where z_t is the standardized macro state (from FRED), Phi is a
Lasso-regularized mapping from macro space to factor space, and a
is the AR(1) persistence parameter.

B is frozen between PCA refits — the Kalman tracks factor return
dynamics only, not loading rotation. GARCH handles idiosyncratic vol.

Phi can be fit on a short rolling window with exponential decay
weighting (phi_window, phi_decay) to make the macro->factor
relationship locally adaptive — a simple alternative to regime
switching.
"""
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit

from ..data.macro import AVAILABILITY_LAG_DAYS, MacroAvailabilityWarning
from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .basis import basis_for
from .macro_cols import DEFAULT_MACRO_COLS


DAILY_TO_WEEKLY = 5.0


_availability_warned = False


def warn_macro_availability_once(cols) -> None:
    """Say, once per process, that macro_kalman reads its inputs unlagged.

    It reads every macro column by observation date, as it always has
    (audit R04 left this estimator alone pending its retirement decision).
    For the columns with no entry in ``AVAILABILITY_LAG_DAYS`` (the weekly
    and monthly releases, the H.10 FX and EIA energy prints) the publication
    timing is not even modelled, so its results may use information that was
    not yet published.
    """
    global _availability_warned
    if _availability_warned:
        return
    _availability_warned = True
    unmodelled = [c for c in cols if c not in AVAILABILITY_LAG_DAYS]
    message = ("macro_kalman reads its macro columns by observation date, with "
               "no publication lag")
    if unmodelled:
        message += (f"; for {unmodelled} the release timing is not modelled at "
                    f"all (pipeline.data.macro.AVAILABILITY_LAG_DAYS)")
    warnings.warn(message + ".", MacroAvailabilityWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Numba core
# ---------------------------------------------------------------------------

@njit(cache=True)
def _macro_kalman_core(factor_returns, a, Q, R, macro_input):
    """Kalman filter with exogenous macro driving term.

    Parameters
    ----------
    factor_returns : (T, K) observed factor returns
    a : float, AR(1) persistence
    Q : (K, K) process noise
    R : (K, K) observation noise
    macro_input : (T, K) pre-computed Phi @ z_t for each timestep
                  (already in factor space, K-dim)

    Returns
    -------
    mu_filtered : (T, K) filtered factor return estimates
    """
    T, K = factor_returns.shape
    x = np.zeros(K)
    P = np.eye(K) * 1e-4
    I_K = np.eye(K)
    mu_filtered = np.zeros((T, K))

    for t in range(T):
        # Predict: AR(1) + macro driving term
        x_pred = a * x + macro_input[t]
        P_pred = a * a * P + Q

        # Update
        y = factor_returns[t] - x_pred
        S = P_pred + R
        K_gain = P_pred @ np.linalg.inv(S)
        x = x_pred + K_gain @ y
        P = (I_K - K_gain) @ P_pred
        mu_filtered[t] = x

    return mu_filtered


@njit(cache=True)
def _macro_robust_kalman_core(factor_returns, a, Q, R, macro_input, df):
    """Robust Student-t Kalman with exogenous macro input.

    Same as _macro_kalman_core but scales gain down for outliers
    using Student-t VB approximation.
    """
    T, K = factor_returns.shape
    x = np.zeros(K)
    P = np.eye(K) * 1e-4
    I_K = np.eye(K)
    mu_filtered = np.zeros((T, K))

    for t in range(T):
        x_pred = a * x + macro_input[t]
        P_pred = a * a * P + Q

        y = factor_returns[t] - x_pred
        S = P_pred + R
        S_inv = np.linalg.inv(S)
        maha_sq = float(y @ S_inv @ y)
        nu = (df + K) / (df + maha_sq)

        # Inflate observation noise for outliers
        S_robust = P_pred + R / nu
        K_gain = P_pred @ np.linalg.inv(S_robust)
        x = x_pred + K_gain @ y
        P = (I_K - K_gain) @ P_pred
        mu_filtered[t] = x

    return mu_filtered


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize columns to zero mean, unit variance."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(x, axis=0)
        sigma = np.nanstd(x, axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)
    return (x - mu) / sigma, mu, sigma


def _fit_phi_lasso(factor_returns: np.ndarray, macro_z: np.ndarray,
                   lasso_alpha: float, l1_ratio: float = 1.0,
                   sample_weight: np.ndarray = None) -> np.ndarray:
    """Fit Phi via Lasso or Elastic Net: factor_returns ~ macro_z @ Phi.T

    Parameters
    ----------
    factor_returns : (T, K)
    macro_z : (T, M) standardized macro state
    lasso_alpha : float, total penalty strength
    l1_ratio : float, 1.0 = pure Lasso, 0.0 = pure Ridge, between = Elastic Net
    sample_weight : (T,) or None, per-observation weights (e.g. exponential decay)

    Returns
    -------
    Phi : (K, M)
    """
    K = factor_returns.shape[1]
    M = macro_z.shape[1]

    # Handle NaN
    fr = np.nan_to_num(factor_returns, nan=0.0)
    mz = np.nan_to_num(macro_z, nan=0.0)

    # Drop rows where either is all zero
    row_ok = (np.abs(fr).sum(axis=1) > 1e-15) & (np.abs(mz).sum(axis=1) > 1e-15)
    if row_ok.sum() < 20:
        return np.zeros((K, M))

    fr = fr[row_ok]
    mz = mz[row_ok]
    sw = sample_weight[row_ok] if sample_weight is not None else None

    if lasso_alpha > 0:
        if l1_ratio < 1.0:
            from sklearn.linear_model import ElasticNet
            model = ElasticNet(alpha=lasso_alpha, l1_ratio=l1_ratio,
                               fit_intercept=False, max_iter=5000)
        else:
            from sklearn.linear_model import Lasso
            model = Lasso(alpha=lasso_alpha, fit_intercept=False, max_iter=5000)
        Phi = np.zeros((K, M))
        for k in range(K):
            model.fit(mz, fr[:, k], sample_weight=sw)
            Phi[k] = model.coef_
    else:
        if sw is not None:
            # Weighted least squares: W^{1/2} X beta = W^{1/2} y
            w_sqrt = np.sqrt(sw)[:, None]
            mz_w = mz * w_sqrt
            fr_w = fr * w_sqrt
        else:
            mz_w, fr_w = mz, fr
        try:
            Phi = np.linalg.lstsq(mz_w, fr_w, rcond=None)[0].T
        except np.linalg.LinAlgError:
            return np.zeros((K, M))

    return Phi


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

@register_return_estimator("macro_kalman")
class MacroKalmanEstimator(ReturnEstimator):
    """Kalman filter on factor returns with macro-driven state dynamics.

    State: mu_{f,t+1} = a * mu_{f,t} + Phi @ z_t + eta
    Obs:   f_t = mu_{f,t} + eps

    Parameters
    ----------
    a_diag : float
        AR(1) persistence on factor state.
    q_scale : float
        Process noise scaling.
    lasso_alpha : float
        L1 penalty for Phi regression. 0 = OLS.
    burn_in : int
        Steps before macro input is used (Phi fit on burn-in data).
    frequency : str
        "daily" or "weekly" for factor returns.
    robust : bool
        Use Student-t robust Kalman.
    df : float
        Degrees of freedom for robust Kalman.
    macro_cols : list or None
        Which macro columns to use. None = ``DEFAULT_MACRO_COLS`` (the 30
        daily/weekly series of the pre-2026-09 panel). Columns of the macro
        frame that are not in the list are ignored, so a series added for the
        risk side cannot silently enter the alpha model.
    macro_resample : str
        Resample frequency for macro data.
    refit_freq : int
        Refit Phi every this many steps. 0 = only at burn-in.
    phi_window : int or None
        If set, fit Phi on only the last phi_window observations (weeks)
        instead of the full training window. None = use full window.
    phi_decay : float or None
        If set, apply exponential decay weighting when fitting Phi.
        Weight for observation i steps from the end = exp(-phi_decay * i).
        Typical values: 0.01-0.05 (half-life 14-70 weeks).
        None = uniform weighting.
    """

    def __init__(
        self,
        a_diag: float = 0.99,
        q_scale: float = 1e-6,
        lasso_alpha: float = 0.01,
        burn_in: int = 26,
        frequency: str = "daily",
        robust: bool = True,
        df: float = 3.0,
        macro_cols: list = None,
        macro_resample: str = "W-FRI",
        refit_freq: int = 26,
        fit_a: bool = False,
        l1_ratio: float = 1.0,
        phi_window: int = None,
        phi_decay: float = None,
        **kwargs,
    ):
        self.a_diag = a_diag
        self.q_scale = q_scale
        self.lasso_alpha = lasso_alpha
        self.burn_in = burn_in
        self.frequency = frequency
        self.robust = robust
        self.df = df
        self.macro_cols = macro_cols
        self.macro_resample = macro_resample
        self.refit_freq = refit_freq
        self.fit_a = fit_a
        self.l1_ratio = l1_ratio
        self.phi_window = phi_window
        self.phi_decay = phi_decay

        # Fitted state
        self._Phi: Optional[np.ndarray] = None       # (K, M)
        self._a_fitted: Optional[float] = None        # fitted AR(1) coef
        self._macro_mu: Optional[np.ndarray] = None   # (M,)
        self._macro_sigma: Optional[np.ndarray] = None # (M,)
        self._fitted = False

    def _get_macro_weekly(self, macro: pd.DataFrame, date) -> Optional[pd.DataFrame]:
        """Extract and resample macro data up to current date."""
        if macro is None:
            return None
        # Whitelist, not "everything but cpi": a macro column added for the
        # risk side must never widen Phi on its own. See macro_cols.py.
        wanted = self.macro_cols if self.macro_cols is not None else DEFAULT_MACRO_COLS
        cols = [c for c in wanted if c in macro.columns]
        if not cols:
            return None
        warn_macro_availability_once(cols)
        m = macro[cols].loc[:date]
        m = m.resample(self.macro_resample).last().ffill()
        # Drop columns that are all-NaN in this window (e.g. SOFR before 2018)
        m = m.dropna(axis=1, how="all")
        # Ensure float dtype (resample can introduce None objects)
        m = m.astype(float)
        return m if not m.empty else None

    def _fit_phi(self, macro_weekly: pd.DataFrame, factor_returns: np.ndarray,
                 train_weekly: pd.DataFrame):
        """Fit Phi (and optionally a) mapping from macro state to factor returns.

        When fit_a=True, jointly estimates:
            f_{t+1} = a * f_t + Phi @ z_t + eps
        by stacking [f_t, z_t] as regressors. The fitted a is the average
        across factors, clipped to (-1, 1) for stationarity.
        """
        self._macro_cols = list(macro_weekly.columns)
        macro_vals = macro_weekly.values
        z, self._macro_mu, self._macro_sigma = _standardize(macro_vals)

        # Align macro with factor returns by date
        macro_dates = macro_weekly.index
        train_dates = train_weekly.index
        common = macro_dates.intersection(train_dates)

        K = factor_returns.shape[1]
        M = macro_weekly.shape[1]

        if len(common) < 20:
            self._Phi = np.zeros((K, M))
            self._fitted = True
            return

        macro_idx = np.array([macro_dates.get_loc(d) for d in common])
        train_idx = np.array([train_dates.get_loc(d) for d in common])

        n_fr = min(len(factor_returns), len(train_weekly))
        valid = train_idx < n_fr
        macro_idx = macro_idx[valid]
        train_idx = train_idx[valid]

        # Lag: regress f_{t+1} on [f_t, z_t]
        # Need at least 2 aligned points to form lags
        if len(macro_idx) < 3:
            self._Phi = np.zeros((K, M))
            self._fitted = True
            return

        aligned_z_lag = z[macro_idx[:-1]]       # z_t
        aligned_fr_next = factor_returns[train_idx[1:]]  # f_{t+1}
        aligned_fr_lag = factor_returns[train_idx[:-1]]   # f_t

        # Short-window: truncate to most recent phi_window observations
        T_aligned = len(aligned_z_lag)
        if self.phi_window is not None and T_aligned > self.phi_window:
            aligned_z_lag = aligned_z_lag[-self.phi_window:]
            aligned_fr_next = aligned_fr_next[-self.phi_window:]
            aligned_fr_lag = aligned_fr_lag[-self.phi_window:]
            T_aligned = self.phi_window

        # Exponential decay weighting: recent observations weighted more
        if self.phi_decay is not None and self.phi_decay > 0:
            # Weight[i] = exp(-decay * distance_from_end)
            # Last observation gets weight 1.0, first gets exp(-decay * (T-1))
            distances = np.arange(T_aligned)[::-1]  # T-1, T-2, ..., 0
            sample_weight = np.exp(-self.phi_decay * distances)
            sample_weight /= sample_weight.mean()  # normalize to mean 1
        else:
            sample_weight = None

        if self.fit_a:
            # Joint regression per factor: f_{k,t+1} = a_k * f_{k,t} + Phi_k @ z_t
            # Each factor gets its own lag (1 col) + macro (M cols) = M+1 regressors
            fr_lag = np.nan_to_num(aligned_fr_lag, nan=0.0)
            fr_next = np.nan_to_num(aligned_fr_next, nan=0.0)
            mz = np.nan_to_num(aligned_z_lag, nan=0.0)

            a_per_factor = np.zeros(K)
            Phi = np.zeros((K, M))

            if self.lasso_alpha > 0:
                if self.l1_ratio < 1.0:
                    from sklearn.linear_model import ElasticNet
                    model = ElasticNet(alpha=self.lasso_alpha, l1_ratio=self.l1_ratio,
                                       fit_intercept=False, max_iter=5000)
                else:
                    from sklearn.linear_model import Lasso
                    model = Lasso(alpha=self.lasso_alpha, fit_intercept=False, max_iter=5000)
            else:
                model = None

            for k in range(K):
                # X_k = [f_{k,t}, z_t], shape (T-1, 1+M)
                X_k = np.hstack([fr_lag[:, k:k+1], mz])
                y_k = fr_next[:, k]
                row_ok = (np.abs(X_k).sum(axis=1) > 1e-15) & (np.abs(y_k) > 1e-15)
                if row_ok.sum() < 20:
                    continue
                X_k = X_k[row_ok]
                y_k = y_k[row_ok]
                sw_k = sample_weight[row_ok] if sample_weight is not None else None

                if model is not None:
                    model.fit(X_k, y_k, sample_weight=sw_k)
                    coef = model.coef_
                else:
                    if sw_k is not None:
                        w_sqrt = np.sqrt(sw_k)[:, None]
                        X_k = X_k * w_sqrt
                        y_k = y_k * np.sqrt(sw_k)
                    try:
                        coef = np.linalg.lstsq(X_k, y_k, rcond=None)[0]
                    except np.linalg.LinAlgError:
                        continue
                a_per_factor[k] = coef[0]
                Phi[k] = coef[1:]

            self._a_fitted = float(np.clip(np.median(a_per_factor), -0.99, 0.99))
            self._Phi = Phi

            n_nonzero = np.count_nonzero(self._Phi)
            win_str = f" win={T_aligned}" if self.phi_window else ""
            dec_str = f" decay={self.phi_decay}" if self.phi_decay else ""
            print(f"  Macro Kalman fit: a={self._a_fitted:.3f}, "
                  f"Phi {n_nonzero}/{self._Phi.size} nonzero, "
                  f"|Phi|={np.linalg.norm(self._Phi):.4f}{win_str}{dec_str}")
        else:
            # Original: just fit Phi with lagged macro
            self._Phi = _fit_phi_lasso(aligned_fr_next, aligned_z_lag, self.lasso_alpha,
                                       self.l1_ratio, sample_weight=sample_weight)

            n_nonzero = np.count_nonzero(self._Phi)
            win_str = f" win={T_aligned}" if self.phi_window else ""
            dec_str = f" decay={self.phi_decay}" if self.phi_decay else ""
            print(f"  Macro Kalman fit: Phi {n_nonzero}/{self._Phi.size} nonzero, "
                  f"|Phi|={np.linalg.norm(self._Phi):.4f}{win_str}{dec_str}")

        self._fitted = True

    def _get_macro_input(self, macro_weekly: pd.DataFrame,
                         factor_returns_dates: pd.Index,
                         T: int, K_target: int = None) -> np.ndarray:
        """Build the (T, K_target) macro input array: Phi @ z_t for each timestep."""
        if not self._fitted or self._Phi is None:
            K = K_target if K_target is not None else 1
            return np.zeros((T, K))

        K_phi = self._Phi.shape[0]
        K = K_target if K_target is not None else K_phi
        macro_input = np.zeros((T, K))

        # Re-align to columns used during Phi fitting (columns may change
        # across windows as late-starting series become available)
        fit_cols = getattr(self, "_macro_cols", None)
        if fit_cols is not None:
            available = [c for c in fit_cols if c in macro_weekly.columns]
            if len(available) < len(fit_cols):
                # Some columns from fitting are missing — zero-fill them
                macro_weekly = macro_weekly.reindex(columns=fit_cols, fill_value=np.nan)
            else:
                macro_weekly = macro_weekly[fit_cols]

        macro_vals = macro_weekly.values
        z = (macro_vals - self._macro_mu) / self._macro_sigma
        z = np.nan_to_num(z, nan=0.0)

        # Align macro dates with factor return dates
        macro_dates = macro_weekly.index
        K_use = min(K_phi, K)  # use overlapping factors
        for t_idx, date in enumerate(factor_returns_dates[:T]):
            # Find closest macro date <= this date
            mask = macro_dates <= date
            if mask.any():
                m_idx = macro_dates[mask][-1]
                z_idx = macro_dates.get_loc(m_idx)
                phi_z = self._Phi @ z[z_idx]  # (K_phi,)
                macro_input[t_idx, :K_use] = phi_z[:K_use]

        return macro_input

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        # Everything about the factor space comes from the alpha basis (see
        # ``basis.py``) — by default the risk model's own, optionally a factor
        # model of the alpha model's own choosing.
        basis = basis_for(cov_est, kwargs)
        K_total = basis.K_total
        # Use only primary factors for dynamics (Kalman, Phi). Models that stack
        # extra factors (POET, the hybrids) set K_primary to indicate how many
        # factors have meaningful return dynamics.
        K = basis.K_primary
        F_diag = basis.factor_var[:K]
        macro = kwargs.get("macro")

        # Get macro data
        macro_weekly = self._get_macro_weekly(macro, date) if macro is not None else None

        # Fit/refit Phi
        # Also refit if K changed (e.g. FWL adds ETF factors as they become available)
        k_changed = self._fitted and self._Phi is not None and self._Phi.shape[0] != K
        should_fit = (
            step >= self.burn_in
            and macro_weekly is not None
            and (not self._fitted
                 or k_changed
                 or (self.refit_freq > 0 and step % self.refit_freq == 0))
        )
        if should_fit:
            # Fit Phi on primary factors only
            self._fit_phi(macro_weekly, basis.factor_returns[:, :K], train_weekly)

        # Run Kalman on primary factor returns only
        if self.frequency == "daily" and train_daily is not None:
            factor_arr = basis.daily_factor_returns(train_daily)[:, :K]
            freq_scale = DAILY_TO_WEEKLY
            # For daily, use daily dates for macro alignment
            daily_dates = train_daily.index
        else:
            factor_arr = basis.factor_returns[:, :K]
            freq_scale = 1.0
            daily_dates = None

        T_obs = factor_arr.shape[0]

        # Build macro input for each timestep
        if self._fitted and macro_weekly is not None:
            if daily_dates is not None:
                macro_input = self._get_macro_input(macro_weekly, daily_dates, T_obs, K_target=K)
            else:
                macro_input = self._get_macro_input(macro_weekly, train_weekly.index, T_obs, K_target=K)
            # Scale macro input for daily frequency
            macro_input = macro_input / freq_scale
        else:
            macro_input = np.zeros((T_obs, K))

        Q = np.ascontiguousarray(
            (self.q_scale / freq_scale) * np.eye(K), dtype=np.float64
        )
        R = np.ascontiguousarray(np.diag(F_diag), dtype=np.float64)
        arr = np.ascontiguousarray(factor_arr, dtype=np.float64)
        mi = np.ascontiguousarray(macro_input, dtype=np.float64)

        # Use fitted a if available, otherwise use configured a_diag
        a = self._a_fitted if self._a_fitted is not None else self.a_diag

        if self.robust:
            mu_filtered = _macro_robust_kalman_core(
                arr, a, Q, R, mi, self.df
            )
        else:
            mu_filtered = _macro_kalman_core(arr, a, Q, R, mi)

        # Extract last filtered state, scale to weekly
        if len(mu_filtered) > 0:
            mu_factor_primary = mu_filtered[-1] * freq_scale
        else:
            mu_factor_primary = np.zeros(K)

        # Zero-pad to K_total if covariance estimator added extra factors.
        # Residual factors (POET etc.) have no modeled return dynamics — mu=0.
        if K < K_total:
            mu_factor = np.zeros(K_total)
            mu_factor[:K] = mu_factor_primary
        else:
            mu_factor = mu_factor_primary

        # Project to asset space through the basis (full K_total columns)
        mu = basis.loadings @ mu_factor

        meta = {
            "mu_factor": mu_factor,
            "macro_kalman_fitted": self._fitted,
            "a_used": float(a),
        }
        if self._fitted and self._Phi is not None:
            meta["phi_norm"] = float(np.linalg.norm(self._Phi))
            meta["phi_nonzero"] = int(np.count_nonzero(self._Phi))
        if self.phi_window is not None:
            meta["phi_window"] = self.phi_window
        if self.phi_decay is not None:
            meta["phi_decay"] = self.phi_decay

        return ReturnEstimate(mu=mu, meta=meta,
                              factor_forecast=mu_factor_primary)
