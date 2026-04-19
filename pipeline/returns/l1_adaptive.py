"""L1 adaptive controller with macro state predictor.

True L1-style architecture (White/Lavretsky OBLTR) using observable
macro state from FRED as the plant. The key structural difference from
adaptive_filter.py: the prediction error comes from a *state predictor*
(reference model on macro dynamics), not from cross-sectional return
forecast errors.

Architecture:
    1. State predictor: AR(1) reference model on standardized macro state
       x_hat_{t+1} = A_m * x_t  (diagonal AR(1), fit on burn-in window)
    2. State predictor error: e_macro_t = x_t - x_hat_t  (macro innovation)
    3. Mapping to factor space: Phi estimated via regression of factor
       returns on macro innovations during burn-in
    4. Adaptation law: sigma_hat -= Gamma * Phi @ e_macro  (in factor space)
    5. Low-pass filter: c_t = alpha * c_{t-1} + (1-alpha) * sigma_hat_t
    6. Corrected return: mu_t = mu_base + B @ c_t

This has a real state predictor (A_m on observable macro dynamics),
so the separation of fast adaptation and bandwidth-limited control
has a meaningful robustness interpretation: only persistent macro
regime shifts pass through the low-pass filter to the portfolio.

The covariance correction and adaptive RA channels from adaptive_filter
are also available, driven by the macro innovation signal projected
to factor space.

See docs/l1_adaptive_math.md for the full mathematical description.
"""
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from . import (
    ReturnEstimate,
    ReturnEstimator,
    register_return_estimator,
    build_return_estimator,
)


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize columns to zero mean, unit variance. Returns (z, mu, sigma)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(x, axis=0)
        sigma = np.nanstd(x, axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)
    return (x - mu) / sigma, mu, sigma


def _fit_ar1_diag(z: np.ndarray) -> np.ndarray:
    """Fit diagonal AR(1) coefficients: z_t = a * z_{t-1} + eps.

    Parameters
    ----------
    z : (T, M) standardized macro state

    Returns
    -------
    a : (M,) diagonal AR(1) coefficients, clipped to (-1, 1) for stationarity.
    """
    M = z.shape[1]
    a = np.zeros(M)
    for j in range(M):
        col = z[:, j]
        mask = ~np.isnan(col[1:]) & ~np.isnan(col[:-1])
        if mask.sum() < 10:
            continue
        y = col[1:][mask]
        x = col[:-1][mask]
        # OLS: a_j = (x'y) / (x'x)
        denom = np.dot(x, x)
        if denom > 1e-12:
            a[j] = np.clip(np.dot(x, y) / denom, -0.99, 0.99)
    return a


def _fit_phi(factor_returns: np.ndarray, macro_innovations: np.ndarray,
             n_l1_factors: int = None, lasso_alpha: float = 0.0,
             ridge_alpha: float = 0.0, adaptive_lasso: bool = True,
             ) -> tuple[np.ndarray, np.ndarray]:
    """Regress factor returns on macro innovations to get mapping Phi.

    Parameters
    ----------
    factor_returns : (T, K) weekly factor returns
    macro_innovations : (T, M) macro innovations (aligned to same dates)
    n_l1_factors : int or None
        Only fit Phi for the top n_l1_factors PCA factors (by variance).
        None = all K factors.
    lasso_alpha : float
        L1 penalty for Lasso regression. 0 = OLS (no penalty).
    ridge_alpha : float
        L2 penalty for Ridge regression. 0 = OLS (no penalty).
        If both lasso_alpha and ridge_alpha are set, lasso takes precedence.

    Returns
    -------
    Phi : (K, M) mapping from macro innovations to factor return corrections
    valid_cols : (M,) bool mask of which macro columns had enough data
    """
    K = factor_returns.shape[1]
    M = macro_innovations.shape[1]
    K_fit = min(n_l1_factors, K) if n_l1_factors is not None else K

    # Identify macro columns that are mostly NaN (e.g., series that start late)
    col_valid = np.isnan(macro_innovations).mean(axis=0) < 0.5  # (M,)
    if col_valid.sum() == 0:
        return np.zeros((K, M)), col_valid

    # Use only valid macro columns for regression
    mi_clean = macro_innovations[:, col_valid]
    # Replace remaining NaN with 0 (rare gaps in otherwise-valid columns)
    mi_clean = np.nan_to_num(mi_clean, nan=0.0)
    fr_clean = np.nan_to_num(factor_returns[:, :K_fit], nan=0.0)

    # Drop rows where factor returns are all zero (missing data)
    row_mask = ~(np.abs(fr_clean).sum(axis=1) < 1e-15)
    if row_mask.sum() < 20:
        return np.zeros((K, M)), col_valid

    fr = fr_clean[row_mask]
    mi = mi_clean[row_mask]
    M_valid = mi.shape[1]

    if lasso_alpha > 0:
        from sklearn.linear_model import Lasso
        Phi_sub = np.zeros((K_fit, M_valid))
        if adaptive_lasso:
            # Adaptive Lasso: OLS first stage for weights, then weighted Lasso.
            # Weights = 1/|beta_OLS|, so large OLS coefficients get less penalty
            # and small ones get shrunk harder toward zero (oracle property).
            try:
                beta_ols = np.linalg.lstsq(mi, fr, rcond=None)[0].T  # (K_fit, M_valid)
            except np.linalg.LinAlgError:
                return np.zeros((K, M)), col_valid
            for k in range(K_fit):
                w_adapt = 1.0 / np.maximum(np.abs(beta_ols[k]), 1e-8)
                mi_scaled = mi / w_adapt
                model = Lasso(alpha=lasso_alpha, fit_intercept=False, max_iter=5000)
                model.fit(mi_scaled, fr[:, k])
                Phi_sub[k] = model.coef_ / w_adapt
        else:
            # Plain Lasso: uniform L1 penalty
            model = Lasso(alpha=lasso_alpha, fit_intercept=False, max_iter=5000)
            for k in range(K_fit):
                model.fit(mi, fr[:, k])
                Phi_sub[k] = model.coef_
    elif ridge_alpha > 0:
        # Ridge: closed-form (X'X + aI)^{-1} X'Y
        XtX = mi.T @ mi
        XtY = mi.T @ fr
        Phi_sub = np.linalg.solve(
            XtX + ridge_alpha * np.eye(M_valid), XtY
        ).T  # (K_fit, M_valid)
    else:
        # OLS: fr = mi @ Phi_sub'  → Phi_sub = lstsq(mi, fr).T
        try:
            Phi_sub = np.linalg.lstsq(mi, fr, rcond=None)[0].T  # (K_fit, M_valid)
        except np.linalg.LinAlgError:
            return np.zeros((K, M)), col_valid

    # Expand back to full K factors and M columns (zeros for unused)
    Phi = np.zeros((K, M))
    Phi[:K_fit, col_valid] = Phi_sub
    return Phi, col_valid


@register_return_estimator("l1_adaptive")
class L1AdaptiveEstimator(ReturnEstimator):
    """L1 adaptive controller with macro state predictor.

    Uses FRED macro data as the observable plant state with a diagonal
    AR(1) reference model. Macro innovations are mapped to factor space
    via a learned regression, then drive the adaptation law.

    Parameters
    ----------
    inner_method : str
        Name of the inner return estimator (e.g., "robust_dual_kalman").
    inner_params : dict or None
        Parameters forwarded to the inner estimator's constructor.
    alpha : float
        Low-pass filter coefficient in [0, 1). Higher = more filtering.
    adaptation_gain : float
        Step size for the adaptation law (Gamma).
    sigma_max : float
        Projection bound on the adaptive estimate (per factor dimension).
    burn_in : int
        Steps before corrections applied. Also the window for fitting
        A_m and Phi.
    macro_cols : list of str or None
        Which macro columns to use. None = all non-CPI columns
        (daily frequency only).
    macro_resample : str
        Resample macro to this frequency before computing innovations.
        Default "W-FRI" (weekly, aligned to return dates).
    n_l1_factors : int or None
        Only correct the top n PCA factors (by variance explained).
        None = all K factors. Reduces overfitting when macro dimension
        is small relative to K.
    lasso_alpha : float
        L1 penalty for Phi regression. 0 = OLS. Positive values
        zero out weak macro→factor links via Lasso.
    adaptive_lasso : bool
        If True (default), use adaptive Lasso (OLS first stage for
        weights). If False, use plain Lasso with uniform penalty.
    ridge_alpha : float
        L2 penalty for Phi regression. 0 = OLS. Shrinks all
        coefficients toward zero without zeroing any out.
    cov_correction : bool
        Enable covariance correction channel.
    cov_correction_scale : float
        Scaling for covariance inflation.
    adaptive_ra : bool
        Enable adaptive risk aversion channel.
    ra_sensitivity : float
        Exponent for RA scaling.
    ra_floor : float
        Minimum RA multiplier.
    ra_cap : float
        Maximum RA multiplier.
    """

    def __init__(
        self,
        inner_method: str = "robust_kalman",
        inner_params: dict = None,
        alpha: float = 0.95,
        adaptation_gain: float = 0.1,
        sigma_max: float = 0.15,
        burn_in: int = 26,
        macro_cols: list = None,
        macro_resample: str = "W-FRI",
        n_l1_factors: int = None,
        lasso_alpha: float = 0.0,
        adaptive_lasso: bool = True,
        ridge_alpha: float = 0.0,
        cov_correction: bool = True,
        cov_correction_scale: float = 1.0,
        cov_error_alpha: float = None,
        adaptive_ra: bool = True,
        ra_sensitivity: float = 0.5,
        ra_floor: float = 1.0,
        ra_cap: float = 3.0,
        **kwargs,
    ):
        self.inner = build_return_estimator(inner_method, inner_params or {})
        self.alpha = alpha
        self.adaptation_gain = adaptation_gain
        self.sigma_max = sigma_max
        self.burn_in = burn_in
        self.macro_cols = macro_cols
        self.macro_resample = macro_resample
        self.n_l1_factors = n_l1_factors
        self.lasso_alpha = lasso_alpha
        self.adaptive_lasso = adaptive_lasso
        self.ridge_alpha = ridge_alpha
        self.cov_correction = cov_correction
        self.cov_correction_scale = cov_correction_scale
        self.cov_error_alpha = cov_error_alpha if cov_error_alpha is not None else alpha
        self.adaptive_ra = adaptive_ra
        self.ra_sensitivity = ra_sensitivity
        self.ra_floor = ra_floor
        self.ra_cap = ra_cap

        # State (initialized on first call or after burn-in)
        self._sigma_hat: Optional[np.ndarray] = None    # (K,) adaptive estimate
        self._mu_correction: Optional[np.ndarray] = None # (K,) filtered correction
        self._error_cov: Optional[np.ndarray] = None     # (K,K) EMA of error outer product
        self._error_norm_ema: float = 0.0                 # scalar baseline for RA

        # Reference model (fit during burn-in)
        self._a_diag: Optional[np.ndarray] = None        # (M,) AR(1) coefficients
        self._Phi: Optional[np.ndarray] = None           # (K, M) macro→factor mapping
        self._macro_mu: Optional[np.ndarray] = None      # (M,) macro mean for standardization
        self._macro_sigma: Optional[np.ndarray] = None   # (M,) macro std for standardization
        self._prev_z: Optional[np.ndarray] = None        # (M,) previous standardized macro state
        self._fitted = False

    @property
    def requires_factors(self) -> bool:
        return self.inner.requires_factors

    def _get_macro_weekly(self, macro: pd.DataFrame, date) -> Optional[pd.DataFrame]:
        """Extract and resample macro data up to current date."""
        if macro is None:
            return None

        # Select columns
        if self.macro_cols is not None:
            cols = [c for c in self.macro_cols if c in macro.columns]
        else:
            # Default: all daily-frequency columns (exclude CPI which is monthly)
            cols = [c for c in macro.columns if c != "cpi"]

        if not cols:
            return None

        m = macro[cols].loc[:date]
        # Resample to weekly and forward-fill
        m_weekly = m.resample(self.macro_resample).last().ffill()
        # Drop columns that are all-NaN in this window (e.g. SOFR before 2018)
        m_weekly = m_weekly.dropna(axis=1, how="all")
        # Ensure float dtype (resample can introduce None objects)
        m_weekly = m_weekly.astype(float)
        return m_weekly if not m_weekly.empty else None

    def _fit_reference_model(self, macro_weekly: pd.DataFrame,
                             factor_returns: np.ndarray,
                             train_weekly: pd.DataFrame):
        """Fit AR(1) reference model and Phi mapping during burn-in.

        Parameters
        ----------
        macro_weekly : DataFrame (T_m, M) weekly macro data
        factor_returns : (T_f, K) weekly factor returns from cov_est
        train_weekly : DataFrame (T_w, N) weekly asset returns (for date alignment)
        """
        self._macro_cols = list(macro_weekly.columns)
        M = macro_weekly.shape[1]
        macro_vals = macro_weekly.values  # (T_m, M)

        # Standardize macro state
        z, self._macro_mu, self._macro_sigma = _standardize(macro_vals)

        # Fit diagonal AR(1): z_t = a * z_{t-1} + eps
        self._a_diag = _fit_ar1_diag(z)

        # Compute macro innovations for the overlapping period
        z_pred = z[:-1] * self._a_diag  # (T-1, M)
        innovations = z[1:] - z_pred     # (T-1, M)

        # Align factor returns with macro innovations by date
        macro_dates = macro_weekly.index[1:]  # dates for innovations
        train_dates = train_weekly.index

        # Find overlapping dates
        common = macro_dates.intersection(train_dates)
        if len(common) < 20:
            # Not enough overlap — use zero mapping
            K = factor_returns.shape[1]
            self._Phi = np.zeros((K, M))
            self._fitted = True
            return

        # Get indices for alignment
        macro_idx = np.array([macro_dates.get_loc(d) for d in common])
        train_idx = np.array([train_dates.get_loc(d) for d in common])

        # Align — factor_returns corresponds to train_weekly rows
        n_fr = min(len(factor_returns), len(train_weekly))
        valid = train_idx < n_fr
        macro_idx = macro_idx[valid]
        train_idx = train_idx[valid]

        aligned_innovations = innovations[macro_idx]
        aligned_factor_ret = factor_returns[train_idx]

        # Fit Phi: factor_returns ~ Phi @ macro_innovations
        self._Phi, valid_cols = _fit_phi(
            aligned_factor_ret, aligned_innovations,
            n_l1_factors=self.n_l1_factors, lasso_alpha=self.lasso_alpha,
            ridge_alpha=self.ridge_alpha, adaptive_lasso=self.adaptive_lasso,
        )

        active = [macro_weekly.columns[i] for i in range(M) if valid_cols[i]]
        n_nonzero = np.count_nonzero(self._Phi)
        n_total = self._Phi.size
        print(f"  L1 refit: {len(active)}/{M} macro cols, "
              f"Phi {n_nonzero}/{n_total} nonzero, |Phi|={np.linalg.norm(self._Phi):.4f}")

        # Store last standardized state for next step's prediction
        self._prev_z = z[-1].copy()
        self._fitted = True

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        K_total = cov_est.F.shape[0]
        K = cov_est.K_primary if cov_est.K_primary is not None else K_total
        B = cov_est.B  # (N, K_total)
        macro = kwargs.get("macro")

        # Initialize factor-space state on first call (use K_primary)
        if self._sigma_hat is None:
            self._sigma_hat = np.zeros(K)
            self._mu_correction = np.zeros(K)
            self._error_cov = np.zeros((K, K))

        # Get macro data
        macro_weekly = self._get_macro_weekly(macro, date) if macro is not None else None

        # Fit/refit reference model periodically after burn-in.
        # Refits every burn_in steps (~1 year) to track PCA rotation
        # changes and incorporate new macro series as they become available.
        if (step >= self.burn_in and macro_weekly is not None
                and (not self._fitted or step % self.burn_in == 0)):
            self._fit_reference_model(
                macro_weekly, cov_est.factor_returns[:, :K], train_weekly
            )

        # Compute macro innovation and update adaptation
        e_factor = None
        if self._fitted and self._prev_z is not None and macro_weekly is not None:
            # Re-align to columns used during fitting
            fit_cols = getattr(self, "_macro_cols", None)
            if fit_cols is not None:
                macro_aligned = macro_weekly.reindex(columns=fit_cols).iloc[-1].values
            else:
                macro_aligned = macro_weekly.iloc[-1].values
            z_current = (macro_aligned - self._macro_mu) / self._macro_sigma

            # State predictor error (macro innovation relative to AR(1))
            z_pred = self._a_diag * self._prev_z
            e_macro = z_current - z_pred  # (M,) macro innovation

            # Handle NaN in macro data (missing series)
            e_macro = np.nan_to_num(e_macro, nan=0.0)

            # Map to factor space
            e_factor = self._Phi @ e_macro  # (K,)

            # --- Adaptation law ---
            self._sigma_hat = self._sigma_hat - self.adaptation_gain * e_factor
            self._sigma_hat = np.clip(
                self._sigma_hat, -self.sigma_max, self.sigma_max
            )

            # --- Low-pass filter ---
            self._mu_correction = (
                self.alpha * self._mu_correction
                + (1.0 - self.alpha) * self._sigma_hat
            )

            # --- Covariance correction: EMA of error outer product ---
            self._error_cov = (
                self.cov_error_alpha * self._error_cov
                + (1.0 - self.cov_error_alpha) * np.outer(e_factor, e_factor)
            )

            # --- Adaptive RA: EMA of squared error norm ---
            e_norm_sq = float(np.dot(e_factor, e_factor))
            self._error_norm_ema = (
                self.cov_error_alpha * self._error_norm_ema
                + (1.0 - self.cov_error_alpha) * e_norm_sq
            )

            # Update prev state for next step
            self._prev_z = z_current.copy()

        # Get base estimate from inner estimator
        base_est = self.inner.estimate(
            cov_est, train_weekly, train_daily, date, step, **kwargs
        )

        # Apply return correction only after fitting
        if self._fitted and step >= self.burn_in:
            mu_corrected = base_est.mu + B[:, :K] @ self._mu_correction
        else:
            mu_corrected = base_est.mu

        # Build meta dict
        meta = {
            **base_est.meta,
            "l1_sigma_hat": self._sigma_hat.copy(),
            "l1_correction": self._mu_correction.copy(),
            "l1_macro_innovation_norm": float(np.linalg.norm(e_factor)) if e_factor is not None else 0.0,
            "l1_base_mu": base_est.mu.copy(),
        }

        # Add reference model diagnostics
        if self._fitted:
            meta["l1_ar1_coeffs"] = self._a_diag.copy()
            meta["l1_phi_norm"] = float(np.linalg.norm(self._Phi))

        # Covariance corrections
        if self.cov_correction and self._fitted and step >= self.burn_in:
            F_correction = self.cov_correction_scale * self._error_cov
            B_primary = B[:, :K]
            asset_var_correction = np.sum(
                (B_primary @ F_correction) * B_primary, axis=1
            )
            meta["F_correction"] = F_correction
            meta["D_correction"] = asset_var_correction

        # Adaptive risk aversion
        if self.adaptive_ra and self._fitted and step >= self.burn_in and e_factor is not None:
            e_norm_sq = float(np.dot(e_factor, e_factor))
            baseline = max(self._error_norm_ema, 1e-12)
            ratio = e_norm_sq / baseline
            ra_mult = min(self.ra_cap, max(self.ra_floor, ratio ** self.ra_sensitivity))
            meta["ra_multiplier"] = ra_mult

        return ReturnEstimate(mu=mu_corrected, meta=meta)
