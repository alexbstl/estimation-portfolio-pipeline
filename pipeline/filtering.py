"""
Filtering: GARCH(1,1) per-asset volatility, macro-conditioned factor variance,
Kalman filter for time-varying factor exposures.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from numba import njit, prange
from sklearn.linear_model import LinearRegression
from tqdm import tqdm

from .config import PipelineConfig


# --- Numba-accelerated Kalman core ---

@njit(cache=True, parallel=True)
def _kalman_core(Y, C, obs_noise, A, Q, n_factors, save_variances):
    """
    JIT-compiled Kalman filter over all assets (parallelized over assets).

    Y:         (T, N) observation matrix
    C:         (T, K) factor returns
    obs_noise: (T, N) GARCH variances
    A:         (K, K) state transition
    Q:         (K, K) process noise
    """
    n_dates, n_assets = Y.shape
    exposures = np.zeros((n_dates, n_assets, n_factors))
    if save_variances:
        variances = np.zeros((n_dates, n_assets, n_factors, n_factors))
    else:
        variances = np.empty((0, 0, 0, 0))  # placeholder

    I_K = np.eye(n_factors)

    # prange: each asset is independent — safe to parallelize
    for i in prange(n_assets):
        x_hat = np.zeros(n_factors)
        P = np.eye(n_factors)

        for t in range(n_dates):
            c_t = C[t]
            r_t = obs_noise[t, i]
            if r_t < 1e-8:
                r_t = 1e-8

            # Predict
            x_pred = A @ x_hat
            P_pred = A @ P @ A.T + Q

            # Update
            S_t = c_t @ P_pred @ c_t + r_t
            K_t = P_pred @ c_t / S_t
            innov = Y[t, i] - c_t @ x_pred

            x_hat = x_pred + K_t * innov
            P = (I_K - np.outer(K_t, c_t)) @ P_pred

            exposures[t, i, :] = x_hat
            if save_variances:
                variances[t, i, :, :] = P

    return exposures, variances


# --- GARCH ---

def fit_garch_single(ticker, daily_returns, p=1, o=0, q=1, starting_values=None):
    import warnings
    try:
        r = daily_returns[ticker].dropna() * 100
        if len(r) < 100:
            return ticker, None, None
        model = arch_model(r, vol="GARCH", p=p, o=o, q=q, rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=False, starting_values=starting_values)
        cond_var = res.conditional_volatility ** 2 / 100**2
        return ticker, cond_var, res.params.values.copy()
    except Exception:
        return ticker, None, None


def fit_garch_parallel(tickers, daily_returns, p=1, o=0, q=1, n_jobs=-1, prev_params=None):
    """Fit GARCH models in parallel. prev_params: dict {ticker: param_array} for warm starting."""
    prev = prev_params or {}
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(fit_garch_single)(t, daily_returns, p, o, q, prev.get(t))
        for t in tickers
    )
    garch_vars = {}
    new_params = {}
    for ticker, cond_var, params in results:
        if cond_var is not None:
            garch_vars[ticker] = cond_var
            new_params[ticker] = params
    return pd.DataFrame(garch_vars), new_params


def aggregate_garch_weekly(garch_daily, weekly_index):
    garch_weekly = garch_daily.resample("W-FRI").mean()
    garch_weekly = garch_weekly.reindex(weekly_index).ffill()
    return garch_weekly


# --- Kalman Filter ---

def run_kalman_filter(weekly_returns, factor_returns, tickers,
                      garch_weekly=None, n_factors=10,
                      q_scale=1e-4, a_diag=1.0,
                      save_variances=False):
    """
    Run Kalman filter per asset (numba-accelerated).
    Returns: exposures (T x N x K), dates, [variances (T x N x K x K) if save_variances]
    """
    common_idx = weekly_returns.index.intersection(factor_returns.index)
    C = np.ascontiguousarray(factor_returns.loc[common_idx].values, dtype=np.float64)
    A = np.ascontiguousarray(a_diag * np.eye(n_factors), dtype=np.float64)
    Q = np.ascontiguousarray(q_scale * np.eye(n_factors), dtype=np.float64)

    n_dates = len(common_idx)
    n_assets = len(tickers)

    # Build observation matrix Y: (T, N)
    Y = np.ascontiguousarray(
        weekly_returns.loc[common_idx, tickers].values, dtype=np.float64
    )

    # Build observation noise matrix
    if garch_weekly is not None:
        garch_aligned = garch_weekly.reindex(index=common_idx, columns=tickers).ffill()
        obs_noise = np.ascontiguousarray(garch_aligned.values, dtype=np.float64)
    else:
        obs_noise = np.ones((n_dates, n_assets), dtype=np.float64)

    # Replace NaN with fallback
    obs_noise = np.nan_to_num(obs_noise, nan=1e-4)

    exposures, variances = _kalman_core(Y, C, obs_noise, A, Q, n_factors, save_variances)

    if save_variances:
        return exposures, common_idx, variances
    return exposures, common_idx


# --- Macro-conditioned factor variance ---

def fit_macro_factor_var(std_returns, pca_factors, macro, common_idx, rolling_window=63):
    """Fit macro-conditioned factor variance regression. Returns betas DataFrame."""
    macro_weekly = (
        macro
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
        .reindex(std_returns.index)
        .ffill()
        .diff()
        .dropna()
    )
    macro_weekly.columns = [f"macro_{c}" for c in macro_weekly.columns]

    pca_factors_common = pca_factors.reindex(std_returns.index).ffill().dropna()
    macro_aligned = macro_weekly.reindex(pca_factors_common.index).ffill().dropna()
    cidx = pca_factors_common.index.intersection(macro_aligned.index)

    pc_vars = pca_factors_common.loc[cidx].rolling(rolling_window).var().dropna()
    macro_reg = macro_aligned.loc[pc_vars.index]

    beta_dict = {}
    for pc in pc_vars.columns:
        reg = LinearRegression()
        reg.fit(macro_reg.values, pc_vars[pc].values)
        beta_dict[pc] = dict(zip(macro_reg.columns, reg.coef_))
        beta_dict[pc]["intercept"] = reg.intercept_

    return pd.DataFrame(beta_dict).T


def fit_macro_factor_var_from_factors(factor_returns, macro, rolling_window=63,
                                      n_factors=None, ridge_alpha=0.0):
    """Fit macro-conditioned factor variance directly from PCA factor returns and macro data.

    Parameters
    ----------
    n_factors : int or None
        Number of leading PCs to regress. None = all columns in factor_returns.
    ridge_alpha : float
        Ridge regularization strength. 0 = OLS.
    """
    macro_weekly = (
        macro
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
        .ffill()
        .diff()
        .dropna()
    )
    macro_weekly.columns = [f"macro_{c}" for c in macro_weekly.columns]

    common_idx = factor_returns.index.intersection(macro_weekly.index)
    factor_aligned = factor_returns.loc[common_idx]
    macro_aligned = macro_weekly.loc[common_idx]

    # Only fit the first n_factors PCs
    if n_factors is not None:
        factor_aligned = factor_aligned.iloc[:, :n_factors]

    pc_vars = factor_aligned.rolling(rolling_window).var().dropna()
    macro_reg = macro_aligned.loc[pc_vars.index]

    if len(macro_reg) < 10:
        return None  # not enough data

    if ridge_alpha > 0:
        from sklearn.linear_model import Ridge
        RegClass = lambda: Ridge(alpha=ridge_alpha, fit_intercept=True)
    else:
        RegClass = lambda: LinearRegression()

    beta_dict = {}
    for pc in pc_vars.columns:
        reg = RegClass()
        reg.fit(macro_reg.values, pc_vars[pc].values)
        beta_dict[pc] = dict(zip(macro_reg.columns, reg.coef_))
        beta_dict[pc]["intercept"] = reg.intercept_

    return pd.DataFrame(beta_dict).T


def predict_factor_cov(F_static, betas, macro_t):
    """Predict time-varying factor covariance from macro factor variance betas + current macro.

    Only adjusts variances for PCs present in betas. Remaining PCs keep
    their static variance from F_static. Correlation structure is preserved.
    """
    K = F_static.shape[0]
    n_mfv = len(betas)  # number of PCs with macro factor variance estimates

    # Extract correlation from static F
    d_static = np.sqrt(np.maximum(np.diag(F_static), 1e-12))
    corr = F_static / np.outer(d_static, d_static)

    # Start with static variances for all factors
    predicted_vars = d_static ** 2

    # Overwrite first n_mfv factors with macro-conditioned variance predictions
    macro_cols = [c for c in betas.columns if c != "intercept"]
    for k in range(min(K, n_mfv)):
        row = betas.iloc[k]
        pred = row["intercept"]
        for col in macro_cols:
            if col in macro_t.index:
                pred += row[col] * macro_t[col]
        predicted_vars[k] = max(pred, 1e-8)

    # Reconstruct F_t = D_pred^{1/2} @ corr @ D_pred^{1/2}
    d_pred = np.sqrt(predicted_vars)
    F_t = np.outer(d_pred, d_pred) * corr
    F_t = (F_t + F_t.T) / 2
    min_eig = np.linalg.eigvalsh(F_t).min()
    if min_eig < 1e-8:
        F_t += (1e-8 - min_eig) * np.eye(K)

    return F_t


def macro_weekly_diffs(macro):
    """Compute weekly macro diffs for macro-conditioned factor variance prediction."""
    mw = (
        macro
        .astype(float)  # ensure numeric (resample can introduce None objects)
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
        .ffill()
        .diff()
        .dropna(how="all")
    )
    mw.columns = [f"macro_{c}" for c in mw.columns]
    return mw


# --- Sector stress on idiosyncratic variance ---

# Default sector → macro indicator mapping.
# Each entry maps a GICS sector name to a macro column used as a stress indicator.
# The indicator's z-score (rolling) scales D_diag for tickers in that sector.
DEFAULT_SECTOR_MACRO_MAP = {
    "Energy":                 "ovx",
    "Financials":             "ccc_oas",
    "Real Estate":            "treasury_10y",
    "Utilities":              "treasury_10y",
    "Information Technology":  "vix",
    "Health Care":            "vix",
    "Communication Services": "vix",
    "Consumer Discretionary": "continued_claims",
    "Consumer Staples":       "vix",
    "Industrials":            "vix",
    "Materials":              "wti_oil",
}


def compute_sector_stress(
    macro: pd.DataFrame,
    date,
    sector_map: dict = None,
    lookback: int = 52,
    scale: float = 1.0,
    cap: float = 3.0,
) -> dict:
    """Compute per-sector stress multipliers from macro indicators.

    For each sector, takes the z-score of its macro indicator over the
    lookback window, then converts to a multiplicative stress factor:
        multiplier = 1 + scale * max(z, 0)

    Only positive z-scores (elevated stress) inflate D_diag. Negative
    z-scores (calm periods) don't deflate — GARCH already captures that.

    Parameters
    ----------
    macro : DataFrame — raw macro data (daily frequency)
    date : Timestamp — current rebalance date
    sector_map : dict — sector name → macro column name
    lookback : int — weeks for z-score computation
    scale : float — sensitivity (higher = more stress inflation)

    Returns
    -------
    dict : sector name → multiplier (>= 1.0)
    """
    if sector_map is None:
        sector_map = DEFAULT_SECTOR_MACRO_MAP

    # Resample macro to weekly, take last value
    macro_to_date = macro.loc[:date]
    macro_weekly = macro_to_date.resample("W-FRI").last().ffill()

    if len(macro_weekly) < 10:
        return {s: 1.0 for s in sector_map}

    # Use last `lookback` weeks for z-score
    window = macro_weekly.iloc[-lookback:]

    multipliers = {}
    for sector, indicator in sector_map.items():
        if indicator not in window.columns:
            multipliers[sector] = 1.0
            continue

        vals = window[indicator].dropna()
        if len(vals) < 10:
            multipliers[sector] = 1.0
            continue

        current = vals.iloc[-1]
        mu = vals.mean()
        sigma = vals.std()
        if sigma < 1e-10:
            multipliers[sector] = 1.0
            continue

        z = (current - mu) / sigma
        # Only inflate on positive z (elevated stress), don't deflate
        multipliers[sector] = min(1.0 + scale * max(z, 0.0), cap)

    return multipliers


def apply_sector_stress(
    D_diag: np.ndarray,
    universe: list,
    sector_map_df: pd.DataFrame,
    multipliers: dict,
) -> np.ndarray:
    """Apply per-sector stress multipliers to D_diag.

    Parameters
    ----------
    D_diag : (N,) idiosyncratic variances
    universe : list of ticker names (length N)
    sector_map_df : DataFrame with columns ['ticker', 'sector']
    multipliers : dict sector → multiplier from compute_sector_stress

    Returns
    -------
    D_diag_stressed : (N,) with sector-specific scaling applied
    """
    D_out = D_diag.copy()
    ticker_to_sector = dict(zip(sector_map_df["ticker"], sector_map_df["sector"]))

    for i, ticker in enumerate(universe):
        sector = ticker_to_sector.get(ticker)
        if sector is not None and sector in multipliers:
            D_out[i] *= multipliers[sector]

    return D_out


# --- Full filtering pipeline ---

def run_filtering(cfg: PipelineConfig, data: dict, factors: dict, output_dir: Path):
    """
    Run GARCH + Kalman filtering pipeline.

    Returns dict with keys: garch_daily, garch_weekly, filtered_exposures,
                            filtered_variances, common_tickers, dates
    """
    filter_dir = output_dir / "filtered"
    filter_dir.mkdir(parents=True, exist_ok=True)
    verbose = cfg.verbose
    gc = cfg.filtering.garch
    kc = cfg.filtering.exposure

    universe = data["universe"]
    daily_ret = data["daily_ret"][universe].fillna(0)
    weekly_ret = data["weekly_ret"][universe].fillna(0)
    weekly_ret = weekly_ret.dropna(thresh=int(0.95 * len(universe)))

    # --- GARCH ---
    model_name = f"GJR-GARCH({gc.p},{gc.o},{gc.q})" if gc.o > 0 else f"GARCH({gc.p},{gc.q})"
    if verbose:
        print(f"Fitting {model_name} on {len(universe)} assets...")
    garch_daily, _ = fit_garch_parallel(universe, daily_ret, p=gc.p, o=gc.o, q=gc.q, n_jobs=gc.n_jobs)
    garch_daily.to_parquet(filter_dir / "garch_variance_daily.parquet")
    if verbose:
        print(f"  Successful fits: {garch_daily.shape[1]}/{len(universe)}")

    # Aggregate to weekly
    garch_weekly = aggregate_garch_weekly(garch_daily, weekly_ret.index)
    common = weekly_ret.columns.intersection(garch_weekly.columns)
    garch_weekly = garch_weekly[common]
    weekly_ret_common = weekly_ret[common]
    garch_weekly.to_parquet(filter_dir / "garch_variance_weekly.parquet")
    if verbose:
        print(f"  Weekly GARCH variance: {garch_weekly.shape}")

    # Standardized returns
    garch_vol_weekly = np.sqrt(garch_weekly.clip(lower=1e-8))
    std_returns = weekly_ret_common / garch_vol_weekly
    std_returns = std_returns.replace([np.inf, -np.inf], np.nan).fillna(0)
    std_returns.to_parquet(filter_dir / "standardized_returns.parquet")

    # --- Macro-conditioned factor variance (for future joint Kalman) ---
    pca_factors = factors["pca_factors"]
    pca_factors_common = pca_factors.reindex(std_returns.index).ffill().dropna()
    common_idx = std_returns.index.intersection(pca_factors_common.index)

    if verbose:
        print("Fitting macro-conditioned factor variance regression...")
    betas = fit_macro_factor_var(
        std_returns, pca_factors, data["macro"], common_idx,
        rolling_window=cfg.filtering.macro_factor_var_window
    )
    betas.to_parquet(filter_dir / "macro_factor_var_betas.parquet")
    if verbose:
        print(f"  Macro factor variance betas: {betas.shape}")

    # --- Exposure estimation ---
    n_factors = cfg.factors.n_factors
    exposure_method = kc.exposure_method
    factor_ret_kalman = pca_factors_common.iloc[:, :n_factors]
    variances = None
    kalman_dates = None

    if exposure_method == "kalman":
        if verbose:
            print(f"Running Kalman filter ({len(common)} assets, {n_factors} factors)...")
        exposures, kalman_dates, variances = run_kalman_filter(
            weekly_ret_common, factor_ret_kalman, common,
            garch_weekly=garch_weekly, n_factors=n_factors,
            q_scale=kc.q_scale, a_diag=kc.a_diag,
            save_variances=True,
        )
    elif exposure_method == "pca_raw":
        if verbose:
            print(f"Using raw PCA loadings ({len(common)} assets, {n_factors} factors)...")
        pca_loadings = factors["pca_loadings"].iloc[:, :n_factors]
        B_static = pca_loadings.reindex(common).fillna(0).values  # (N, K)
        T = len(weekly_ret_common)
        exposures = np.broadcast_to(B_static[np.newaxis], (T, len(common), n_factors)).copy()
    elif exposure_method == "ols":
        if verbose:
            print(f"Running OLS exposure regression ({len(common)} assets, {n_factors} factors)...")
        common_idx_ols = weekly_ret_common.index.intersection(factor_ret_kalman.index)
        Y = weekly_ret_common.loc[common_idx_ols].fillna(0).values  # (T, N)
        X = factor_ret_kalman.loc[common_idx_ols].values            # (T, K)
        K = n_factors
        XtX_inv = np.linalg.inv(X.T @ X + 1e-8 * np.eye(K))
        B_ols = (XtX_inv @ X.T @ Y).T  # (N, K)
        T = len(weekly_ret_common)
        exposures = np.broadcast_to(B_ols[np.newaxis], (T, len(common), K)).copy()
    else:
        raise ValueError(f"Unknown exposure_method: {exposure_method!r}")

    np.save(filter_dir / "filtered_exposures.npy", exposures)
    if variances is not None:
        np.save(filter_dir / "filtered_variances.npy", variances)
    if verbose:
        print(f"  Filtered exposures: {exposures.shape}")

    # --- Plots ---
    if cfg.save_plots and exposure_method == "kalman":
        _plot_filter_diagnostics(
            exposures, kalman_dates, common, garch_weekly,
            weekly_ret_common, factor_ret_kalman, kc, filter_dir
        )

    return {
        "garch_daily": garch_daily,
        "garch_weekly": garch_weekly,
        "filtered_exposures": exposures,
        "filtered_variances": variances,
        "common_tickers": common,
        "kalman_dates": kalman_dates,
        "macro_factor_var_betas": betas,
    }


def _plot_filter_diagnostics(exposures, dates, common, garch_weekly,
                             weekly_ret_common, factor_returns, kc, filter_dir):
    n_factors = exposures.shape[2]

    # Kalman exposures for first 3 assets
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    sample = list(common[:3])
    for ax, ticker in zip(axes, sample):
        idx = list(common).index(ticker)
        exp = exposures[:, idx, :]
        for f in range(min(5, n_factors)):
            ax.plot(dates, exp[:, f], linewidth=0.8, label=f"PC{f+1}", alpha=0.8)
        ax.set_title(f"Filtered Factor Exposures \u2014 {ticker}")
        ax.set_ylabel("Exposure")
        ax.legend(fontsize=7, ncol=5)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filter_dir / "kalman_exposures.png", dpi=150)
    plt.close()

    # Innovation diagnostics for last asset
    ticker = list(common)[-1]
    idx = len(common) - 1
    y = weekly_ret_common.loc[dates, ticker].values
    C = factor_returns.loc[dates].values
    A = kc.a_diag * np.eye(n_factors)
    Q = kc.q_scale * np.eye(n_factors)
    garch_obs = garch_weekly.reindex(index=dates, columns=common).ffill().values

    innovations = []
    x_hat = np.zeros(n_factors)
    P = np.eye(n_factors)
    for t in range(len(dates)):
        c_t = C[t]
        innov = y[t] - c_t @ (A @ x_hat)
        innovations.append(innov)
        r_t = max(garch_obs[t, idx], 1e-8)
        S_t = c_t @ (A @ P @ A.T + Q) @ c_t + r_t
        K_t = (A @ P @ A.T + Q) @ c_t / S_t
        x_hat = A @ x_hat + K_t * innov
        P = (np.eye(n_factors) - np.outer(K_t, c_t)) @ (A @ P @ A.T + Q)

    innovations = np.array(innovations)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(dates, innovations, linewidth=0.6)
    axes[0].set_title(f"Innovation Sequence \u2014 {ticker}")
    axes[0].axhline(0, color="red", linestyle="--", alpha=0.5)
    axes[0].grid(True, alpha=0.3)
    axes[1].hist(innovations, bins=50, edgecolor="black", alpha=0.7)
    axes[1].set_title("Innovation Distribution")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filter_dir / "innovation_diagnostics.png", dpi=150)
    plt.close()