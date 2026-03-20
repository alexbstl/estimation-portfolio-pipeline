# %% [markdown]
# # Shrinkage Estimators for Factor Model Covariance
#
# Three levels of shrinkage, independently configurable:
#
# 1. **JSE eigenvector shrinkage** (Goldberg-Kercheval 2023)
#    Shrinks PC1 loading vector toward uniform (grand mean) direction.
#    Only valid for the leading eigenvector; disabled for higher PCs by default.
#
# 2. **General eigenvector shrinkage**
#    Shrinks all PC loading vectors toward a target (uniform by default).
#    Uses the same JSE noise formula but applied to all PCs. Optional.
#
# 3. **Ledoit-Wolf covariance shrinkage**
#    Shrinks the full covariance matrix Σ toward a structured target
#    (scaled identity by default): Σ_shrunk = (1-α)Σ + α·μ·I
#    α estimated analytically (Ledoit-Wolf 2004) or set manually.

# %% Imports
import numpy as np


# %% --- Shrinkage Config ---

SHRINKAGE_CONFIG = {
    # JSE: PC1 only (Goldberg-Kercheval)
    "jse_pc1":          False,    # shrink PC1 toward uniform (off by default)

    # General eigenvector shrinkage for PC2+
    "shrink_all_pcs":   False,    # apply JSE formula to all PCs (not just PC1)

    # Ledoit-Wolf covariance shrinkage
    "ledoit_wolf":      False,    # shrink full covariance toward scaled identity
    "lw_alpha":         None,     # None = auto (analytical), float = manual override
}


# %% --- JSE Eigenvector Shrinkage ---

def eigenvector_noise_variance(eigenvalues, k, T):
    """
    Asymptotic variance of eigenvector k's components.

    For the k-th eigenvector, the average component variance is:
        ν²_k = (1/N) Σ_{j≠k} λ_k λ_j / (λ_k - λ_j)² · (1/T)

    where λ are eigenvalues and T is the sample size (number of observations).
    This follows from standard perturbation theory for sample covariance eigenvectors.

    Parameters
    ----------
    eigenvalues : array (P,) — all eigenvalues, sorted descending
    k : int — index of the eigenvector (0-based)
    T : int — number of observations (time periods)

    Returns
    -------
    nu_sq : float — average estimation noise variance for eigenvector k
    """
    P = len(eigenvalues)
    lam_k = eigenvalues[k]
    nu_sq = 0.0
    for j in range(P):
        if j == k:
            continue
        gap = lam_k - eigenvalues[j]
        if abs(gap) < 1e-12:
            return np.inf
        nu_sq += lam_k * eigenvalues[j] / (gap ** 2)
    nu_sq /= (P * T)
    return nu_sq


def jse_shrink_eigenvector(h, nu_sq):
    """
    Apply JSE shrinkage to a single eigenvector.

    h_shrunk = m(h) + c · (h - m(h))
    c = max(0, 1 - ν² / s²(h))

    Parameters
    ----------
    h : array (N,) — raw eigenvector
    nu_sq : float — estimation noise variance

    Returns
    -------
    h_shrunk : array (N,) — shrunk eigenvector
    c_jse : float — shrinkage coefficient (1 = no shrinkage, 0 = full shrinkage)
    """
    m_h = h.mean()
    s_sq = np.var(h)

    if s_sq < 1e-15:
        return h.copy(), 1.0

    c_jse = max(0.0, 1.0 - nu_sq / s_sq)
    h_shrunk = m_h + c_jse * (h - m_h)
    return h_shrunk, c_jse


def shrink_eigenvectors(components, eigenvalues, T, cfg=None, verbose=True):
    """
    Apply eigenvector shrinkage to PCA components.

    Parameters
    ----------
    components : array (K, N) — PCA components (rows are eigenvectors)
    eigenvalues : array (P,) — all eigenvalues (explained_variance_), sorted descending
    T : int — number of observations used to fit PCA
    cfg : dict — shrinkage config (uses SHRINKAGE_CONFIG if None)
    verbose : bool

    Returns
    -------
    shrunk_components : array (K, N) — shrunk eigenvectors
    shrinkage_coeffs : array (K,) — c_jse for each eigenvector
    """
    if cfg is None:
        cfg = SHRINKAGE_CONFIG

    K, N = components.shape
    shrunk = components.copy()
    coeffs = np.ones(K)  # 1.0 = no shrinkage

    do_pc1 = cfg.get("jse_pc1", True)
    do_all = cfg.get("shrink_all_pcs", False)

    for k in range(K):
        if k == 0 and do_pc1:
            nu_sq = eigenvector_noise_variance(eigenvalues, k, T)
            shrunk[k], coeffs[k] = jse_shrink_eigenvector(components[k], nu_sq)
        elif k > 0 and do_all:
            nu_sq = eigenvector_noise_variance(eigenvalues, k, T)
            shrunk[k], coeffs[k] = jse_shrink_eigenvector(components[k], nu_sq)

    if verbose:
        active = []
        if do_pc1:
            active.append("JSE on PC1")
        if do_all:
            active.append("JSE on all PCs")
        if not active:
            active.append("none")
        print(f"  Eigenvector shrinkage: {', '.join(active)}")
        for k in range(K):
            if coeffs[k] < 1.0:
                s_sq = np.var(components[k])
                nu_sq = eigenvector_noise_variance(eigenvalues, k, T)
                print(f"    PC{k+1}: c={coeffs[k]:.4f}  "
                      f"(signal s²={s_sq:.2e}, noise ν²={nu_sq:.2e}, "
                      f"λ={eigenvalues[k]:.2e})")

    return shrunk, coeffs


# %% --- Ledoit-Wolf Covariance Shrinkage ---

def ledoit_wolf_shrinkage(Sigma, T, alpha=None):
    """
    Shrink covariance matrix toward scaled identity (Ledoit-Wolf 2004).

    Σ_shrunk = (1 - α) Σ + α · μ · I

    where μ = trace(Σ) / N and α is estimated analytically or set manually.

    Parameters
    ----------
    Sigma : array (N, N) — sample covariance matrix
    T : int — number of observations
    alpha : float or None — shrinkage intensity.
            None = analytical Ledoit-Wolf estimate.
            float in [0, 1] = manual override.

    Returns
    -------
    Sigma_shrunk : array (N, N) — shrunk covariance matrix
    alpha_used : float — shrinkage intensity used
    """
    N = Sigma.shape[0]
    mu = np.trace(Sigma) / N  # target: μ·I

    if alpha is None:
        # Approximate Ledoit-Wolf without raw data: use 1/T scaling
        delta = Sigma - mu * np.eye(N)
        delta_sq_sum = np.sum(delta ** 2)

        if delta_sq_sum < 1e-15:
            alpha = 0.0
        else:
            alpha = min(1.0, (1.0 / T) * N / delta_sq_sum * np.sum(np.diag(Sigma) ** 2))

    alpha = np.clip(alpha, 0.0, 1.0)
    Sigma_shrunk = (1 - alpha) * Sigma + alpha * mu * np.eye(N)
    return Sigma_shrunk, alpha


def ledoit_wolf_from_returns(returns, alpha=None):
    """
    Compute Ledoit-Wolf shrunk covariance directly from a return matrix.

    Uses the exact Ledoit-Wolf 2004 analytical shrinkage formula with
    access to the raw data for proper variance-of-covariance estimation.

    Parameters
    ----------
    returns : array (T, N) — demeaned return matrix
    alpha : float or None — manual override, None = analytical

    Returns
    -------
    Sigma_shrunk : array (N, N)
    alpha_used : float
    """
    if hasattr(returns, 'values'):
        X = returns.values
    else:
        X = returns

    T, N = X.shape
    Sigma = (X.T @ X) / T
    mu = np.trace(Sigma) / N

    if alpha is not None:
        alpha = np.clip(alpha, 0.0, 1.0)
        Sigma_shrunk = (1 - alpha) * Sigma + alpha * mu * np.eye(N)
        return Sigma_shrunk, alpha

    # Exact Ledoit-Wolf analytical formula
    # δ² = ||Σ - μI||²_F / N²
    delta = Sigma - mu * np.eye(N)
    delta_sq = np.sum(delta ** 2) / (N ** 2)

    # β̄² = (1/T²N²) Σ_t ||x_t x_t' - Σ||²_F
    beta_sq = 0.0
    for t in range(T):
        x_t = X[t:t+1].T  # (N, 1)
        M_t = x_t @ x_t.T - Sigma
        beta_sq += np.sum(M_t ** 2)
    beta_sq /= (T ** 2 * N ** 2)

    # Shrinkage intensity
    alpha_lw = min(1.0, beta_sq / delta_sq) if delta_sq > 1e-15 else 0.0

    Sigma_shrunk = (1 - alpha_lw) * Sigma + alpha_lw * mu * np.eye(N)
    return Sigma_shrunk, alpha_lw


# %% --- Convenience: full shrinkage pipeline ---

def shrink_and_project(ret_demeaned, pca, n_factors, cfg=None, verbose=True):
    """
    Apply eigenvector shrinkage to PCA components, then re-project returns.

    Parameters
    ----------
    ret_demeaned : array or DataFrame (T, N) — demeaned returns
    pca : fitted sklearn PCA object
    n_factors : int — number of factors to keep
    cfg : dict — shrinkage config (uses SHRINKAGE_CONFIG if None)
    verbose : bool

    Returns
    -------
    factor_returns : array (T, K) — projected scores using shrunk loadings
    shrunk_components : array (K, N) — shrunk eigenvectors
    coeffs : array (K,) — shrinkage coefficients
    """
    if cfg is None:
        cfg = SHRINKAGE_CONFIG

    T = ret_demeaned.shape[0]
    components_k = pca.components_[:n_factors]
    all_eigenvalues = pca.explained_variance_

    shrunk_components, coeffs = shrink_eigenvectors(
        components_k, all_eigenvalues, T, cfg=cfg, verbose=verbose
    )

    if hasattr(ret_demeaned, 'values'):
        X = ret_demeaned.values
    else:
        X = ret_demeaned
    factor_returns = X @ shrunk_components.T

    return factor_returns, shrunk_components, coeffs


def shrink_factor_covariance(F, factor_returns, cfg=None, verbose=True):
    """
    Optionally apply Ledoit-Wolf shrinkage to the factor covariance matrix.

    Parameters
    ----------
    F : array (K, K) — sample factor covariance
    factor_returns : array (T, K) — factor return series (for LW with raw data)
    cfg : dict — shrinkage config
    verbose : bool

    Returns
    -------
    F_shrunk : array (K, K) — shrunk factor covariance
    alpha : float or None — LW intensity (None if not applied)
    """
    if cfg is None:
        cfg = SHRINKAGE_CONFIG

    if not cfg.get("ledoit_wolf", False):
        return F, None

    alpha_override = cfg.get("lw_alpha", None)
    F_shrunk, alpha = ledoit_wolf_from_returns(factor_returns, alpha=alpha_override)

    if verbose:
        print(f"  Ledoit-Wolf on factor covariance: α={alpha:.4f}")

    return F_shrunk, alpha


# %% --- Standalone test ---
if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    from sklearn.decomposition import PCA

    DATA_DIR = Path("data")

    weekly_ret = pd.read_parquet(DATA_DIR / "returns_weekly.parquet")
    prices = pd.read_parquet(DATA_DIR / "prices.parquet")

    # Clean universe
    MIN_WEEKS = 3 * 52
    MAX_MISSING = 0.20
    missing = prices.isna().mean()
    valid_history = weekly_ret.count()[weekly_ret.count() >= MIN_WEEKS].index
    clean_missing = missing[missing <= MAX_MISSING].index
    universe = valid_history.intersection(clean_missing)

    ret = weekly_ret[universe].fillna(0)
    ret = ret.dropna(thresh=int(0.95 * len(universe)))
    ret_demeaned = ret - ret.mean(axis=0)

    print(f"Returns: {ret_demeaned.shape}")

    pca = PCA()
    pca.fit(ret_demeaned)
    K = 10

    # --- Test 1: JSE PC1 only (default) ---
    print(f"\n{'='*50}")
    print("Test 1: JSE on PC1 only (default)")
    print('='*50)
    cfg1 = {"jse_pc1": True, "shrink_all_pcs": False, "ledoit_wolf": False}
    scores1, shrunk1, coeffs1 = shrink_and_project(ret_demeaned, pca, K, cfg=cfg1)

    raw_scores = pca.transform(ret_demeaned)[:, :K]
    for k in range(K):
        corr = np.corrcoef(raw_scores[:, k], scores1[:, k])[0, 1]
        tag = " ← shrunk" if coeffs1[k] < 1.0 else ""
        print(f"  PC{k+1}: corr={corr:.6f}  c={coeffs1[k]:.4f}{tag}")

    # --- Test 2: JSE on all PCs ---
    print(f"\n{'='*50}")
    print("Test 2: JSE on all PCs")
    print('='*50)
    cfg2 = {"jse_pc1": True, "shrink_all_pcs": True, "ledoit_wolf": False}
    scores2, shrunk2, coeffs2 = shrink_and_project(ret_demeaned, pca, K, cfg=cfg2)

    # --- Test 3: No eigenvector shrinkage ---
    print(f"\n{'='*50}")
    print("Test 3: No eigenvector shrinkage")
    print('='*50)
    cfg3 = {"jse_pc1": False, "shrink_all_pcs": False, "ledoit_wolf": False}
    scores3, shrunk3, coeffs3 = shrink_and_project(ret_demeaned, pca, K, cfg=cfg3)
    print(f"  All coefficients = 1.0: {all(c == 1.0 for c in coeffs3)}")

    # --- Test 4: Ledoit-Wolf on factor covariance ---
    print(f"\n{'='*50}")
    print("Test 4: Ledoit-Wolf on factor covariance")
    print('='*50)
    F_raw = np.cov(raw_scores.T)
    cfg4 = {"jse_pc1": True, "shrink_all_pcs": False, "ledoit_wolf": True, "lw_alpha": None}
    F_shrunk, alpha = shrink_factor_covariance(F_raw, raw_scores, cfg=cfg4)
    print(f"  F_raw condition number:    {np.linalg.cond(F_raw):.2e}")
    print(f"  F_shrunk condition number: {np.linalg.cond(F_shrunk):.2e}")
    print(f"  F_raw diagonal:    {np.diag(F_raw)[:5].round(6)}")
    print(f"  F_shrunk diagonal: {np.diag(F_shrunk)[:5].round(6)}")

    # --- Test 5: Ledoit-Wolf with manual alpha ---
    print(f"\n{'='*50}")
    print("Test 5: Ledoit-Wolf with manual α=0.5")
    print('='*50)
    cfg5 = {"ledoit_wolf": True, "lw_alpha": 0.5}
    F_manual, alpha_m = shrink_factor_covariance(F_raw, raw_scores, cfg=cfg5)
    print(f"  α used: {alpha_m}")
    print(f"  Condition number: {np.linalg.cond(F_manual):.2e}")
