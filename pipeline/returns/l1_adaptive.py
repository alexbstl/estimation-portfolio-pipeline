"""L1 adaptive controller driven by an observable macro state.

What it does: it wraps an inner return estimator and corrects it whenever the
macro economy surprises an AR(1) reference model. Unlike ``adaptive_filter``,
whose error comes from its own past return forecasts, the error here comes from
a real state predictor (White/Lavretsky OBLTR), so "fast adaptation plus a
bandwidth-limited control law" has its usual robustness reading: only persistent
macro regime shifts reach the portfolio.

Each step:

    z_t        = standardized macro state (FRED, resampled to macro_resample)
    e_macro_t  = z_t - A_m z_{t-1}          state-predictor error (AR(1) fit)
    e_factor_t = Phi @ e_macro_t            Phi regressed on the burn-in window

``A_m`` and ``Phi`` are fit on the burn-in window and refit every ``burn_in``
steps, to track PCA rotation and pick up macro series that start late.

Channels emitted (see ``adaptive_channels.AdaptiveChannels`` for the laws):

* mu — corrected by ``L_primary @ c_t``, the alpha basis's loadings;
* ``F_correction`` (or ``Sigma_correction``, when the alpha basis is not the
  risk model's) and ``D_correction`` — estimation risk from the error
  covariance (needs ``cov_correction``);
* ``ra_multiplier`` — raises risk aversion when macro innovations spike above
  their own baseline (needs ``adaptive_ra``).

All three switch on only once the reference model is fitted and ``burn_in``
steps have passed.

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
from .adaptive_channels import (
    AdaptiveChannels, covariance_channel, forwarded_factor_forecast,
)
from .basis import basis_for
from .macro_cols import DEFAULT_MACRO_COLS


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
        Low-pass filter coefficient in [0, 1). Higher = more smoothing.
    adaptation_gain : float
        Step size for the adaptation law (Gamma).
    sigma_max : float
        Projection bound on the adaptive estimate (per factor dimension).
    burn_in : int
        Steps before corrections applied. Also the window for fitting
        A_m and Phi.
    macro_cols : list of str or None
        Which macro columns to use. None = ``DEFAULT_MACRO_COLS`` (the 30
        daily/weekly series of the pre-2026-09 panel). Columns of the macro
        frame that are not in the list are ignored, so a series added for the
        risk side cannot silently enter the alpha model.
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
        self.burn_in = burn_in
        self.macro_cols = macro_cols
        self.macro_resample = macro_resample
        self.n_l1_factors = n_l1_factors
        self.lasso_alpha = lasso_alpha
        self.adaptive_lasso = adaptive_lasso
        self.ridge_alpha = ridge_alpha
        self.cov_correction = cov_correction
        self.adaptive_ra = adaptive_ra
        self.channels = AdaptiveChannels(
            alpha=alpha,
            adaptation_gain=adaptation_gain,
            sigma_max=sigma_max,
            cov_error_alpha=cov_error_alpha if cov_error_alpha is not None else alpha,
            cov_correction_scale=cov_correction_scale,
            ra_sensitivity=ra_sensitivity,
            ra_floor=ra_floor,
            ra_cap=ra_cap,
        )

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

        # Select columns. Whitelist, not "everything but cpi": a macro column
        # added for the risk side must never widen Phi on its own. See
        # macro_cols.py.
        wanted = self.macro_cols if self.macro_cols is not None else DEFAULT_MACRO_COLS
        cols = [c for c in wanted if c in macro.columns]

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

    def _macro_innovation(self, macro_weekly: pd.DataFrame) -> np.ndarray:
        """Error of the AR(1) state predictor, mapped to factor space by Phi.

        Also advances the stored macro state, so call it once per step.
        """
        # Re-align to the columns used when Phi was fit — the set can change
        # across windows as late-starting series become available.
        fit_cols = getattr(self, "_macro_cols", None)
        if fit_cols is not None:
            macro_now = macro_weekly.reindex(columns=fit_cols).iloc[-1].values
        else:
            macro_now = macro_weekly.iloc[-1].values

        z_current = (macro_now - self._macro_mu) / self._macro_sigma
        e_macro = z_current - self._a_diag * self._prev_z   # (M,) macro innovation
        e_macro = np.nan_to_num(e_macro, nan=0.0)           # missing series -> no surprise
        self._prev_z = z_current.copy()
        return self._Phi @ e_macro                          # (K,)

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        basis = basis_for(cov_est, kwargs)
        K = basis.K_primary
        L_primary = basis.loadings[:, :K]
        self.channels.start(basis.primary_factor_names())

        macro = kwargs.get("macro")
        macro_weekly = self._get_macro_weekly(macro, date) if macro is not None else None

        # Fit/refit the reference model periodically after burn-in (~1 year),
        # and whenever the basis has changed its factor count under us — Phi is
        # (K, M), so a stale K would emit an error vector of the wrong length.
        # A fixed-K basis (PCA) never triggers this.
        stale_K = self._Phi is not None and self._Phi.shape[0] != K
        if (step >= self.burn_in and macro_weekly is not None
                and (not self._fitted or stale_K or step % self.burn_in == 0)):
            self._fit_reference_model(macro_weekly, basis.factor_returns[:, :K], train_weekly)

        e_factor = None
        if self._fitted and self._prev_z is not None and macro_weekly is not None:
            e_factor = self._macro_innovation(macro_weekly)
            self.channels.update(e_factor)

        base_est = self.inner.estimate(cov_est, train_weekly, train_daily, date, step, **kwargs)

        live = self._fitted and step >= self.burn_in
        mu = base_est.mu + self.channels.mu_correction(L_primary) if live else base_est.mu

        F_correction = Sigma_correction = D_correction = None
        if self.cov_correction and live:
            F_correction, Sigma_correction, D_correction = covariance_channel(
                self.channels, L_primary, basis.is_risk_model)

        ra_multiplier = None
        if self.adaptive_ra and live and e_factor is not None:
            ra_multiplier = self.channels.ra_multiplier(e_factor)

        meta = {
            **base_est.meta,
            "l1_sigma_hat": self.channels.sigma_hat.copy(),
            "l1_correction": self.channels.correction.copy(),
            "l1_macro_innovation_norm": (float(np.linalg.norm(e_factor))
                                         if e_factor is not None else 0.0),
            "l1_base_mu": base_est.mu.copy(),
        }
        if self._fitted:
            meta["l1_ar1_coeffs"] = self._a_diag.copy()
            meta["l1_phi_norm"] = float(np.linalg.norm(self._Phi))

        return ReturnEstimate(
            mu=mu,
            meta=meta,
            F_correction=F_correction,
            D_correction=D_correction,
            ra_multiplier=ra_multiplier,
            Sigma_correction=Sigma_correction,
            factor_forecast=forwarded_factor_forecast(
                base_est.factor_forecast, self.channels, live),
        )
