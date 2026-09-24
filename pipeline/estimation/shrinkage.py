"""
Shrinkage estimators for the factor model covariance.

1. **JSE eigenvector shrinkage** (Goldberg-Kercheval 2023)
   Shrinks the PC1 loading vector toward the uniform (grand mean) direction.
   Only valid for the leading eigenvector; disabled for higher PCs by default.

2. **General eigenvector shrinkage**
   Shrinks all PC loading vectors toward a target (uniform by default).
   Uses the same JSE noise formula but applied to all PCs. Optional.

3. **Ledoit-Wolf nonlinear eigenvalue shrinkage** (Ledoit-Wolf 2020)
   Keeps the sample *eigenvectors* and replaces each sample *eigenvalue* by
   its asymptotically optimal counterpart, so the correction is strong on the
   small, badly estimated eigenvalues and weak on the well-separated large
   ones. See ``nonlinear_eigenvalue_shrinkage``;
   ``factor_cov.eig_shrink: nonlinear`` applies it inside a full block of F.

Ledoit-Wolf *linear* shrinkage toward a scaled identity lived here too until
2026-09-25; it was scored and rejected (``docs/decisions.md``).
"""

import numpy as np


# --- Shrinkage Config ---

SHRINKAGE_CONFIG = {
    # JSE: PC1 only (Goldberg-Kercheval)
    "jse_pc1":          False,    # shrink PC1 toward uniform (off by default)

    # General eigenvector shrinkage for PC2+
    "shrink_all_pcs":   False,    # apply JSE formula to all PCs (not just PC1)
}


# --- JSE Eigenvector Shrinkage ---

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


# --- Nonlinear eigenvalue shrinkage (Ledoit-Wolf 2020) ---

def nonlinear_eigenvalue_shrinkage(eigenvalues, n: int) -> np.ndarray:
    """Ledoit-Wolf (2020) analytical nonlinear shrinkage of a sample spectrum.

    Linear shrinkage (Ledoit-Wolf 2004) pulls every eigenvalue the
    same fraction of the way toward the grand mean. That is the wrong shape:
    the *large*, well-separated eigenvalues of a sample covariance are close to
    their population values and want almost no correction, while the small ones
    are biased down hard by the same Marchenko-Pastur spreading that biases the
    large ones up. Nonlinear shrinkage replaces each sample eigenvalue by its
    own asymptotically optimal value, leaving the sample *eigenvectors* alone.

    The oracle. With ``q = p / n`` the concentration ratio, the Ledoit-Peche
    oracle says the best possible replacement for sample eigenvalue ``lam_i``,
    given that the eigenvectors are the sample ones, is

        d_i = lam_i / [ (pi q lam_i f(lam_i))^2
                        + (1 - q - pi q lam_i Hf(lam_i))^2 ]              (*)

    where ``f`` is the density of the limiting sample spectral distribution at
    ``lam_i`` and ``Hf`` its Hilbert transform there — the imaginary and real
    parts of the Stieltjes transform of the sample spectrum, evaluated on the
    real axis. Both are unknown, and the contribution of Ledoit-Wolf (2020) is
    that they can be *estimated straight off the sample eigenvalues*, with a
    kernel, instead of by numerically inverting the Marchenko-Pastur equation
    (their earlier QuEST procedure).

    The kernel estimates. Bandwidth ``h = n ** (-1/3)``, applied
    multiplicatively so that each eigenvalue carries its own window
    ``h_j = h lam_j`` — the spacing of a sample spectrum scales with the
    eigenvalue, so a single additive bandwidth would over-smooth the bottom and
    under-smooth the top. With ``x_ij = (lam_i - lam_j) / (h lam_j)`` and the
    Epanechnikov kernel ``k(x) = (3 / (4 sqrt 5)) (1 - x^2 / 5)_+`` on
    ``[-sqrt 5, sqrt 5]``,

        f(lam_i)  = (1/p) sum_j k(x_ij) / (h lam_j)
        Hf(lam_i) = (1/p) sum_j hk(x_ij) / (h lam_j)
        hk(x)     = -3x / (10 pi)
                    + (3 / (4 sqrt 5 pi)) (1 - x^2/5) log|(sqrt5 - x)/(sqrt5 + x)|

    ``hk`` is the Hilbert transform of the Epanechnikov kernel, which is why it
    is this kernel rather than a Gaussian: the transform is available in closed
    form. At ``|x| = sqrt 5`` the logarithm is singular but the factor in front
    of it vanishes, and the limit is the first term alone.

    Not trace-preserving, by design. (*) is a per-eigenvalue statement about
    what minimises the loss in that direction; nothing in it constrains
    ``sum_i d_i`` to equal ``sum_i lam_i``, and rescaling to make it would
    reintroduce exactly the uniform, shape-blind correction nonlinear shrinkage
    exists to avoid. In practice the trace moves by well under a percent (it
    raises the bottom of the spectrum by more than it lowers the top).

    Small ``p``. The derivation is asymptotic in ``p`` and ``n`` together, and
    the pipeline's use of it is at ``p = 17``, which is small enough that the
    limiting spectral density is a fiction and the kernel estimate of it is
    doing little more than interpolating 17 points. It is used there for its
    *shape* rather than its optimality — raise the small eigenvalues, barely
    move the well-separated ones — and that shape is what the measured
    per-direction bias asks for; see ``factor_cov.shrink_block_eigenvalues``.

    Parameters
    ----------
    eigenvalues : array (p,) — sample eigenvalues, any order, strictly positive
    n : int — the degrees of freedom the sample covariance was formed with
        (``T - 1`` for a demeaned window of T observations)

    Returns
    -------
    array (p,) — the shrunk eigenvalues, in the order they came in

    The estimator is equivariant to scale (multiply the input by ``c`` and the
    output multiplies by ``c``), because ``h`` is dimensionless, ``x`` is
    dimensionless and both ``lam f`` and ``lam Hf`` are.
    """
    lam = np.asarray(eigenvalues, dtype=float)
    p = len(lam)
    if p < 2 or n < 2 or not np.all(np.isfinite(lam)) or lam.min() <= 0:
        # Nothing the kernel can say: one point has no spectrum around it, and a
        # non-positive eigenvalue has no bandwidth ``h lam_j`` to smooth with.
        return lam.copy()

    q = p / float(n)
    h = float(n) ** (-1.0 / 3.0)
    bandwidth = h * lam[None, :]                       # (1, p): h lam_j
    x = (lam[:, None] - lam[None, :]) / bandwidth      # x_ij

    epanechnikov = np.maximum(1.0 - x ** 2 / 5.0, 0.0) * (3.0 / (4.0 * np.sqrt(5.0)))
    f = np.mean(epanechnikov / bandwidth, axis=1)

    root5 = np.sqrt(5.0)
    singular = np.isclose(np.abs(x), root5)
    with np.errstate(divide="ignore", invalid="ignore"):
        hk = (-3.0 * x / (10.0 * np.pi)
              + (3.0 / (4.0 * root5 * np.pi)) * (1.0 - x ** 2 / 5.0)
              * np.log(np.abs((root5 - x) / (root5 + x))))
    hk = np.where(singular, -3.0 * x / (10.0 * np.pi), hk)
    Hf = np.mean(hk / bandwidth, axis=1)

    return lam / ((np.pi * q * lam * f) ** 2
                  + (1.0 - q - np.pi * q * lam * Hf) ** 2)


# --- Convenience: full shrinkage pipeline ---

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
