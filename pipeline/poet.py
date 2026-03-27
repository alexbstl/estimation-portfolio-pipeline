"""
POET (Principal Orthogonal complEment Thresholding) for residual covariance.

Fan, Liao & Mincheva (2013): "Large covariance estimation by thresholding
principal orthogonal complements."  JRSSB 75(4), 603-680.

Matches the R CRAN POET package (v2.0) defaults:
  - Thresholds the *correlation* matrix of residuals (matrix='cor')
  - Soft thresholding by default
  - Adaptive entry-specific threshold: tau_ij = C * sqrt(theta_ij) * omega_T
  - omega_T = sqrt(log(p)/T) + 1/sqrt(p)

To keep the CovEstimate contract unchanged (B, F, D_diag), we absorb the
thresholded off-diagonal structure into additional "residual factors" via
eigendecomposition:

    D_poet ~ L_d @ Lambda @ L_d' + diag(d_resid)

Then stack:  B_aug = [B | L_d],  F_aug = block_diag(F, Lambda),  D_diag = d_resid.

Downstream code (optimizer, Kalman, etc.) sees the same interface -- just K_total
is larger.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Thresholding functions (matching R POET package)
# ---------------------------------------------------------------------------

def _soft_threshold(z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Soft thresholding: sign(z) * max(|z| - tau, 0)."""
    return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)


def _hard_threshold(z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Hard thresholding: z * I(|z| >= tau)."""
    return z * (np.abs(z) >= tau)


def _scad_threshold(z: np.ndarray, tau: np.ndarray, a: float = 3.7) -> np.ndarray:
    """SCAD thresholding (Fan & Li, 2001). a=3.7 is the standard default."""
    abs_z = np.abs(z)
    sign_z = np.sign(z)

    # Region 1: |z| <= 2*tau  ->  soft threshold
    r1 = sign_z * np.maximum(abs_z - tau, 0.0)
    # Region 2: 2*tau < |z| <= a*tau  ->  ((a-1)*z - sign(z)*a*tau) / (a-2)
    r2 = ((a - 1) * z - sign_z * a * tau) / (a - 2)
    # Region 3: |z| > a*tau  ->  z (no shrinkage)
    r3 = z

    result = np.where(abs_z <= 2 * tau, r1,
                      np.where(abs_z <= a * tau, r2, r3))
    return result


def _alasso_threshold(z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Adaptive lasso thresholding: sign(z) * max(|z| - tau^2/|z|, 0).

    This is the generalized shrinkage from Fan et al. (2013).
    """
    abs_z = np.abs(z)
    # Avoid division by zero
    penalty = np.where(abs_z > 1e-15, tau ** 2 / abs_z, np.inf)
    return np.sign(z) * np.maximum(abs_z - penalty, 0.0)


_THRESHOLD_FNS = {
    "soft": _soft_threshold,
    "hard": _hard_threshold,
    "scad": _scad_threshold,
    "alasso": _alasso_threshold,
}


# ---------------------------------------------------------------------------
# Adaptive threshold calibration (Fan, Liao & Mincheva, 2013, Section 3)
# ---------------------------------------------------------------------------

def _compute_threshold_matrix(residuals: np.ndarray, C: float = 0.5) -> np.ndarray:
    """Compute adaptive threshold tau_ij = C * sqrt(theta_ij) * omega_T.

    omega_T = sqrt(log(p) / T) + 1/sqrt(p)  (minimax-optimal rate)
    theta_ij = (1/T) sum_t (u_it * u_jt - sigma_ij)^2  (entry-level variance)

    Parameters
    ----------
    residuals : (T, N) standardized residuals (correlation scale)
    C : threshold constant (default 0.5)

    Returns
    -------
    tau : (N, N) threshold matrix
    """
    T, N = residuals.shape
    omega_T = np.sqrt(np.log(N) / T) + 1.0 / np.sqrt(N)

    # sigma_ij = sample covariance (on standardized residuals = correlation)
    sigma = (residuals.T @ residuals) / T  # (N, N)

    # theta_ij = (1/T) sum_t (u_it*u_jt - sigma_ij)^2
    # Vectorized: theta = E[(u_i*u_j)^2] - sigma_ij^2
    # E[(u_i*u_j)^2] via loop (O(T*N^2) but N~600, T~104 is fast)
    theta = np.zeros((N, N))
    for t in range(T):
        outer = np.outer(residuals[t], residuals[t])
        theta += (outer - sigma) ** 2
    theta /= T

    tau = C * np.sqrt(theta) * omega_T
    return tau


# ---------------------------------------------------------------------------
# Main POET function
# ---------------------------------------------------------------------------

def poet_threshold(residuals: np.ndarray, C: float = 0.5,
                   thres: str = "soft",
                   matrix: str = "cor",
                   min_variance: float = 1e-6) -> np.ndarray:
    """Apply POET thresholding to residual covariance.

    Matches R CRAN POET package defaults.

    Parameters
    ----------
    residuals : (T, N) matrix of factor model residuals (e = r - B @ f)
    C : threshold constant (larger = more aggressive thresholding, default 0.5)
    thres : thresholding function ("soft", "hard", "scad", "alasso")
    matrix : what to threshold ("cor" = correlation matrix, "vad" = covariance)
    min_variance : floor for diagonal entries

    Returns
    -------
    D_poet : (N, N) thresholded residual covariance, PSD-enforced
    """
    T, N = residuals.shape
    threshold_fn = _THRESHOLD_FNS.get(thres)
    if threshold_fn is None:
        raise ValueError(f"Unknown thresholding function: {thres!r}. "
                         f"Available: {list(_THRESHOLD_FNS)}")

    # Sample residual covariance
    S = np.cov(residuals.T)  # (N, N)

    if matrix == "cor":
        # Threshold the correlation matrix, then transform back
        d = np.sqrt(np.maximum(np.diag(S), min_variance))
        D_inv = 1.0 / d
        R = S * np.outer(D_inv, D_inv)  # correlation matrix
        np.fill_diagonal(R, 1.0)

        # Standardize residuals for threshold calibration
        resid_std = residuals * D_inv[np.newaxis, :]
        tau = _compute_threshold_matrix(resid_std, C=C)

        # Threshold off-diagonals of correlation matrix
        R_thresh = threshold_fn(R, tau)
        np.fill_diagonal(R_thresh, 1.0)

        # Transform back to covariance scale
        D_poet = R_thresh * np.outer(d, d)

    elif matrix == "vad":
        # Threshold covariance directly
        tau = _compute_threshold_matrix(residuals, C=C)
        D_poet = threshold_fn(S, tau)
        np.fill_diagonal(D_poet, np.maximum(np.diag(S), min_variance))

    else:
        raise ValueError(f"Unknown matrix type: {matrix!r}. Use 'cor' or 'vad'.")

    # Enforce symmetry
    D_poet = (D_poet + D_poet.T) / 2

    # Enforce PSD via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(D_poet)
    if eigvals.min() < min_variance:
        eigvals = np.maximum(eigvals, min_variance)
        D_poet = eigvecs @ np.diag(eigvals) @ eigvecs.T
        D_poet = (D_poet + D_poet.T) / 2

    return D_poet


# ---------------------------------------------------------------------------
# Absorb non-diagonal D into augmented factor structure
# ---------------------------------------------------------------------------

def absorb_into_factors(D_poet: np.ndarray, B: np.ndarray, F: np.ndarray,
                        n_resid_factors: int = None,
                        min_eigenvalue_ratio: float = 0.01) -> tuple:
    """Decompose thresholded D into residual factors + diagonal, then stack with B/F.

    D_poet ~ L_d @ Lambda @ L_d' + diag(d_resid)

    Returns augmented (B_aug, F_aug, D_diag_new, M) where:
      B_aug = [B | L_d]          shape (N, K + M)
      F_aug = block_diag(F, Lambda)  shape (K+M, K+M)
      D_diag_new = d_resid       shape (N,)
      M = number of residual factors extracted

    Parameters
    ----------
    D_poet : (N, N) thresholded residual covariance from poet_threshold()
    B : (N, K) original factor loadings
    F : (K, K) original factor covariance
    n_resid_factors : number of residual factors to extract (None = auto)
    min_eigenvalue_ratio : keep eigenvalues > this fraction of the largest
    """
    N = D_poet.shape[0]
    K = B.shape[1] if B is not None else 0

    eigvals, eigvecs = np.linalg.eigh(D_poet)
    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Auto-select number of residual factors
    if n_resid_factors is None:
        # Keep eigenvalues that explain meaningful variance relative to the largest
        threshold = eigvals[0] * min_eigenvalue_ratio
        n_resid_factors = max(1, int((eigvals > threshold).sum()))
        # Cap at reasonable fraction of N
        n_resid_factors = min(n_resid_factors, N // 10, 50)

    M = n_resid_factors

    # Residual factors: top M eigenvectors of D_poet
    L_d = eigvecs[:, :M]           # (N, M)
    Lambda = np.diag(eigvals[:M])  # (M, M)

    # Residual diagonal: diag(D_poet) - diag(L_d @ Lambda @ L_d')
    D_approx = L_d @ Lambda @ L_d.T
    d_resid = np.diag(D_poet) - np.diag(D_approx)
    d_resid = np.maximum(d_resid, 1e-8)  # floor

    # Stack into augmented factor model
    B_aug = np.hstack([B, L_d])  # (N, K + M)

    F_aug = np.zeros((K + M, K + M))
    F_aug[:K, :K] = F
    F_aug[K:, K:] = Lambda

    return B_aug, F_aug, d_resid, M
