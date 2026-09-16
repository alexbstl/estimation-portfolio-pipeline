"""
Numba JIT cores and runner functions for return estimation.

These are preserved exactly from the legacy covariance estimation module.
Each core is a pure Numba function; each runner prepares arrays and calls the core.
"""
import numpy as np
from numba import njit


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


# ---------------------------------------------------------------------------
# Runner functions (prepare arrays, call JIT cores)
# ---------------------------------------------------------------------------

def run_return_kalman(factor_returns_arr, F_diag, q_scale, a_diag, freq_scale=1.0):
    """Kalman filter for expected factor returns.

    freq_scale: divides Q by this value (e.g. 5.0 for daily data with weekly-calibrated q_scale).
    """
    Q = np.ascontiguousarray((q_scale / freq_scale) * np.eye(factor_returns_arr.shape[1]), dtype=np.float64)
    R = np.ascontiguousarray(np.diag(F_diag), dtype=np.float64)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _return_kalman_core(arr, a_diag, Q, R)


def run_robust_kalman(factor_returns_arr, F_diag, q_scale, a_diag, df, freq_scale=1.0):
    """Robust Student-t Kalman filter for expected factor returns.

    freq_scale: divides Q by this value (e.g. 5.0 for daily data with weekly-calibrated q_scale).
    """
    Q = np.ascontiguousarray((q_scale / freq_scale) * np.eye(factor_returns_arr.shape[1]), dtype=np.float64)
    R = np.ascontiguousarray(np.diag(F_diag), dtype=np.float64)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _robust_kalman_core(arr, a_diag, Q, R, float(df))


def _dual_kalman_noise(K, q_mu, q_C, freq_scale):
    """Block-diagonal process noise for the augmented [μ; vec(C)] state."""
    state_dim = K + K * K
    Q = np.zeros((state_dim, state_dim))
    Q[:K, :K] = (q_mu / freq_scale) * np.eye(K)
    Q[K:, K:] = (q_C / freq_scale) * np.eye(K * K)
    return np.ascontiguousarray(Q, dtype=np.float64)


def run_dual_kalman(factor_returns_arr, F_diag, a_diag, q_mu, q_C, r_scale, freq_scale=1.0):
    """EKF with augmented state [μ_t; vec(C_t)] in factor space."""
    R = np.ascontiguousarray(r_scale * np.diag(F_diag), dtype=np.float64)
    Q = _dual_kalman_noise(factor_returns_arr.shape[1], q_mu, q_C, freq_scale)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _dual_kalman_core(arr, a_diag, Q, R)


def run_robust_dual_kalman(factor_returns_arr, F_diag, a_diag, q_mu, q_C, r_scale,
                           df, freq_scale=1.0):
    """Robust dual EKF: augmented [μ_t; vec(C_t)] state with Student-t VB gain scaling."""
    R = np.ascontiguousarray(r_scale * np.diag(F_diag), dtype=np.float64)
    Q = _dual_kalman_noise(factor_returns_arr.shape[1], q_mu, q_C, freq_scale)
    arr = np.ascontiguousarray(factor_returns_arr, dtype=np.float64)
    return _robust_dual_kalman_core(arr, a_diag, Q, R, float(df))


def run_luenberger(returns_arr, B_arr, observer_gain, a_diag):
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

    Output: μ_asset,t = B_t @ x̂_t   (project latent state back to asset space)
    """
    T, N = returns_arr.shape
    T_B, _, K = B_arr.shape
    T_eff = min(T, T_B)

    L_scalar = observer_gain
    a = a_diag

    x_hat = np.zeros(K)
    mu_estimates = np.zeros((T, N))

    for t in range(T_eff):
        B_t = B_arr[t]
        x_pred = a * x_hat
        innov = returns_arr[t] - B_t @ x_pred
        x_hat = x_pred + L_scalar * (B_t.T @ innov) / N
        mu_estimates[t] = B_t @ x_hat

    return mu_estimates
