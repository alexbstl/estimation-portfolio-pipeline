# POET: Principal Orthogonal complEment Thresholding

Fan, Liao & Mincheva (2013). "Large covariance estimation by thresholding principal orthogonal complements." *JRSSB* 75(4), 603-680.

## Motivation

The standard PCA factor model decomposes the covariance as:

$$\Sigma = B F B^\top + D$$

where $B \in \mathbb{R}^{N \times K}$ are factor loadings, $F \in \mathbb{R}^{K \times K}$ is factor covariance, and $D$ is the residual (idiosyncratic) covariance.

The common simplification is $D = \text{diag}(d_1, \ldots, d_N)$ — residuals are uncorrelated conditional on the K factors. This is false in practice. With K=10 PCA factors on ~660 S&P 500 names:

| Metric | Value |
| --- | --- |
| Residual pairs with \|corr\| > 0.1 | 41.6% |
| Residual pairs with \|corr\| > 0.2 | 10.9% |
| Mean \|off-diagonal correlation\| | 0.10 |
| Frobenius norm (off-diag / diag) | 1.84x |
| Effective rank of D | 54 / 660 |

Adding more PCA factors (K=20, 30, 50) does not reduce these numbers — the residual correlations are non-factorial.

POET replaces the diagonal assumption with adaptive soft-thresholding of the sample residual covariance, preserving large cross-correlations while zeroing out noise.

## Algorithm

### 1. Factor extraction

Fit PCA with K factors on the T x N return matrix R:

$$R = F_{\text{scores}} \cdot L^\top + E$$

where $F_{\text{scores}} \in \mathbb{R}^{T \times K}$ are factor return scores, $L \in \mathbb{R}^{N \times K}$ are loadings, and $E \in \mathbb{R}^{T \times N}$ are residuals.

### 2. Sample residual covariance

$$\hat{\Sigma}_u = \frac{1}{T} E^\top E$$

### 3. Adaptive thresholding

POET thresholds the residual *correlation* matrix (R CRAN default `matrix='cor'`), then transforms back to covariance scale.

First, standardize:

$$\hat{R}_{ij} = \frac{\hat{\sigma}_{u,ij}}{\sqrt{\hat{\sigma}_{u,ii} \cdot \hat{\sigma}_{u,jj}}}$$

Compute entry-specific thresholds:

$$\tau_{ij} = C \cdot \sqrt{\hat{\theta}_{ij}} \cdot \omega_T$$

where:
- $C > 0$ is a tuning constant (default 0.5)
- $\hat{\theta}_{ij} = \frac{1}{T} \sum_{t=1}^T \left( \tilde{e}_{ti} \tilde{e}_{tj} - \hat{R}_{ij} \right)^2$ is the entry-level variance (on standardized residuals $\tilde{e}$)
- $\omega_T = \sqrt{\frac{\log N}{T}} + \frac{1}{\sqrt{N}}$ is the minimax-optimal rate

Apply soft thresholding to off-diagonals:

$$s_{ij}^{\text{soft}}(\hat{R}_{ij}, \tau_{ij}) = \text{sign}(\hat{R}_{ij}) \cdot \max\left(|\hat{R}_{ij}| - \tau_{ij},\ 0\right)$$

Preserve the diagonal (marginal variances are unbiased):

$$\hat{D}^{\text{POET}}_{ii} = \hat{\sigma}_{u,ii}$$

Transform back to covariance scale:

$$\hat{D}^{\text{POET}}_{ij} = s_{ij}^{\text{soft}} \cdot \sqrt{\hat{\sigma}_{u,ii} \cdot \hat{\sigma}_{u,jj}} \quad (i \neq j)$$

### 4. PSD enforcement

If $\lambda_{\min}(\hat{D}^{\text{POET}}) < \epsilon$, clip eigenvalues:

$$\hat{D}^{\text{POET}} \leftarrow V \cdot \text{diag}(\max(\lambda_i, \epsilon)) \cdot V^\top$$

The R package instead uses a minimum-C approach (`POETCmin`): find the smallest C such that the thresholded matrix is PD. We use eigenvalue clipping for simplicity and because the subsequent factor absorption step handles conditioning anyway.

## Integration: Factor Absorption

The pipeline contract requires `D_diag` to be a *vector*. To preserve the contract while capturing non-diagonal D, we absorb the off-diagonal structure into additional factors.

Eigendecompose the thresholded residual covariance:

$$\hat{D}^{\text{POET}} = \sum_{m=1}^{N} \lambda_m v_m v_m^\top$$

Keep the top M eigenvectors (auto-selected or configured):

$$\hat{D}^{\text{POET}} \approx L_d \Lambda L_d^\top + \text{diag}(d_{\text{resid}})$$

where $L_d \in \mathbb{R}^{N \times M}$, $\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_M)$, and $d_{\text{resid},i} = \hat{D}^{\text{POET}}_{ii} - [L_d \Lambda L_d^\top]_{ii}$.

Stack with the original factor model:

$$B_{\text{aug}} = [B \mid L_d] \in \mathbb{R}^{N \times (K+M)}$$

$$F_{\text{aug}} = \begin{pmatrix} F & 0 \\ 0 & \Lambda \end{pmatrix} \in \mathbb{R}^{(K+M) \times (K+M)}$$

$$D_{\text{diag,new}} = d_{\text{resid}} \in \mathbb{R}^N$$

The full covariance is now:

$$\Sigma = \underbrace{B F B^\top}_{K \text{ market factors}} + \underbrace{L_d \Lambda L_d^\top}_{M \text{ residual factors}} + \underbrace{\text{diag}(d_{\text{resid}})}_{\text{truly idiosyncratic}}$$

Downstream code sees `CovEstimate(B_aug, F_aug, D_diag_new)` — same interface, just K_total = K + M.

## Thresholding Functions

Four options (matching R CRAN POET):

| Name | Formula | Properties |
| --- | --- | --- |
| `soft` (default) | $\text{sign}(z) \max(\|z\| - \tau, 0)$ | Continuous, biased |
| `hard` | $z \cdot \mathbb{1}(\|z\| \geq \tau)$ | Discontinuous, unbiased |
| `scad` | Piecewise (Fan & Li, 2001) | Nearly unbiased, continuous |
| `alasso` | $\text{sign}(z) \max(\|z\| - \tau^2/\|z\|, 0)$ | Adaptive, oracle properties |

Soft thresholding is the default. All satisfy the theoretical conditions for POET's convergence rate.

## Tuning C

| C | Effect | Frobenius improvement vs diagonal D |
| --- | --- | --- |
| 0.10 | Barely thresholds — almost full residual covariance | +71% |
| 0.25 | Moderate thresholding | +48% |
| 0.50 | R default | +17% |
| 0.75 | Aggressive — ~94% entries zeroed | +4% |
| 1.00 | Very sparse | +1% |

Most of the Frobenius improvement comes from the factor absorption step, not the thresholding itself. With T=104 weeks and N=660, the residual correlations are large enough to survive soft thresholding at moderate C. The eigendecomposition captures the dominant structure regardless of C.

Fan et al. suggest cross-validating C. The R package also provides `POETCmin` — the minimum C for PSD guarantee.

## Empirical: Residual Structure (2024-2026 window)

With K=10 PCA factors (96.2% variance explained):

```
K    VarExpl  MeanCorr  >0.1    >0.2   EffRank
5    0.951    0.1075    44.0%   13.5%   47.5
10   0.962    0.1000    41.6%   10.9%   54.1
15   0.969    0.0989    41.3%   10.6%   56.6
20   0.974    0.0997    41.8%   10.9%   56.6
30   0.981    0.1019    43.2%   11.6%   54.4
50   0.991    0.1155    49.1%   16.7%   44.1
```

Mean |residual correlation| is flat at ~0.10 across K. The residual structure is non-factorial — it cannot be removed by adding more PCA components. POET targets exactly this regime.

## Implementation

- Thresholding and factor absorption: [`pipeline/estimation/poet.py`](../pipeline/estimation/poet.py)
  (`poet_threshold`, `absorb_into_factors`)
- The `ResidualStructure` component that wires them into the composite estimator:
  [`pipeline/estimation/residual.py`](../pipeline/estimation/residual.py) (`POETResidual`)
- Spec keys: `covariance.residual.method: poet`, `covariance.residual.C`,
  `covariance.residual.n_factors` (`null` = auto-select M). The `poet` preset is
  `pca_kalman` with that residual step switched on.
- Experiment spec: [`specs/poet_sweep.yaml`](../specs/poet_sweep.yaml)

## References

- Fan, Liao & Mincheva (2013). "Large covariance estimation by thresholding principal orthogonal complements." *JRSSB* 75(4), 603-680.
- Fan & Li (2001). "Variable selection via nonconcave penalized likelihood and its oracle properties." *JASA* 96(456), 1348-1360.
- R package: `POET` on CRAN (v2.0). Defaults: `C=0.5`, `thres='soft'`, `matrix='cor'`.
