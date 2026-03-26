# L1 Adaptive Controller (Macro State Predictor) — Mathematical Description

## Setup

This controller uses **observable macro state** from FRED as the plant, with a diagonal AR(1) reference model. The key structural difference from the adaptive filter: the prediction error comes from a *state predictor* on macro dynamics, not from cross-sectional return forecast errors.

## Variable Glossary

| Symbol | Dimension | Source | Description |
| --- | --- | --- | --- |
| $N$ | scalar | data | Number of assets in universe |
| $K$ | scalar | PCA | Number of PCA factors |
| $M$ | scalar | FRED | Number of macro series (default 6: 10Y, 2Y, breakeven, VIX, WTI, OVX) |
| $x_t$ | $M$ | FRED | Raw macro state vector |
| $z_t$ | $M$ | standardized | Standardized macro state (zero mean, unit variance) |
| $A_m$ | $M \times M$ | fit (diag) | Reference model: diagonal AR(1) coefficients on macro state |
| $\Phi$ | $K \times M$ | fit (regularized) | Mapping from macro innovations to factor return space |
| $e_{\text{macro},t}$ | $M$ | computed | Macro innovation (state predictor error): $z_t - A_m z_{t-1}$ |
| $e_t$ | $K$ | computed | Factor-space error signal: $\Phi \, e_{\text{macro},t}$ |
| $B_t$ | $N \times K$ | PCA | Factor loadings from covariance estimator |
| $F_t$ | $K \times K$ | PCA | Factor covariance matrix from PCA |
| $D_t$ | $N$ | GJR-GARCH | Idiosyncratic variance (diagonal of $D$) |
| $f_t$ | $K$ | PCA | Weekly factor returns (used to fit $\Phi$) |
| $\mu_{\text{base},t}$ | $N$ | inner estimator | Base asset return forecast (e.g., from robust dual Kalman) |
| $\hat{\sigma}_t$ | $K$ | state | Adaptive disturbance estimate (clipped to $\pm\sigma_{\max}$) |
| $c_t$ | $K$ | state | Low-pass filtered correction (applied to returns) |
| $\Sigma_{e,t}$ | $K \times K$ | state | EMA of factor-space error outer product (drives cov correction) |
| $\bar{E}_t$ | scalar | state | EMA of $\|e_t\|^2$ (baseline for adaptive RA) |
| $\Gamma$ | scalar | param | Adaptation gain (step size) |
| $\alpha$ | scalar | param | Low-pass filter bandwidth |
| $\alpha_{\text{cov}}$ | scalar | param | EMA decay for $\Sigma_{e,t}$ and $\bar{E}_t$ (defaults to $\alpha$) |
| $\sigma_{\max}$ | scalar | param | Projection bound on $\hat{\sigma}_t$ |
| $\lambda$ | scalar | param | Covariance correction scale |

---

At each rebalance step $t$, we observe:

- $x_t \in \mathbb{R}^M$ — macro state vector (treasury yields, VIX, oil, etc.)
- $B_t \in \mathbb{R}^{N \times K}$ — factor loadings (from covariance estimator)
- $\mu_{\text{base},t} \in \mathbb{R}^N$ — asset return forecast (from inner estimator)

---

## Reference Model (State Predictor)

The macro state is standardized to zero mean, unit variance:

$$z_t = \frac{x_t - \bar{x}}{\sigma_x}$$

where $\bar{x}, \sigma_x$ are estimated from the burn-in window.

The reference model is a diagonal AR(1):

$$\hat{z}_{t+1} = A_m z_t, \quad A_m = \text{diag}(a_1, \ldots, a_M)$$

Each $a_j$ is fit via OLS on the burn-in window and clipped to $(-1, 1)$ for stationarity:

$$a_j = \text{clip}\left(\frac{\sum_t z_{j,t} z_{j,t-1}}{\sum_t z_{j,t-1}^2}, -0.99, 0.99\right)$$

This is the simplest possible reference model that captures the autoregressive structure of macro variables (rates are persistent, VIX is mean-reverting, etc.).

---

## State Predictor Error (Macro Innovation)

$$e_{\text{macro},t} = z_t - A_m z_{t-1} \in \mathbb{R}^M$$

This is the part of the macro state that the reference model didn't predict — the macro *innovation* or *surprise*. In L1 terms, this is the state predictor error that drives adaptation.

---

## Mapping to Factor Space

We need to connect macro innovations to factor return corrections. During burn-in, we estimate $\Phi \in \mathbb{R}^{K \times M}$ by regressing factor returns on macro innovations:

$$f_t \approx \Phi^\top e_{\text{macro},t}$$

where $f_t$ are weekly factor returns from the covariance estimator. Each row $\Phi_k$ is fit independently (one regression per factor).

### Regularization of $\Phi$

With $M = 6$ macro series and $K = 10$ PCA factors, the system is underdetermined in the factor direction — most macro→factor links are noise. Regularization controls which entries of $\Phi$ survive.

The implementation supports three options, selected via `lasso_alpha` and `ridge_alpha`:

**Adaptive Lasso** (`lasso_alpha > 0`, default). Two-stage procedure (Zou 2006):

1. Fit OLS to get initial estimates $\hat{\beta}^{\text{OLS}}_k$ for each factor $k$
2. Solve the weighted Lasso with adaptive weights $w_j = 1 / |\hat{\beta}^{\text{OLS}}_{k,j}|$:

$$\Phi_k = \arg\min \| f_{k} - E_{\text{macro}} \beta \|^2 + \lambda \sum_{j=1}^{M} w_j |\beta_j|$$

Large OLS coefficients receive less penalty; small ones are shrunk aggressively to zero. This has the oracle property: asymptotically, it selects the correct support and estimates the nonzero coefficients as efficiently as if the true support were known in advance.

**Ridge** (`ridge_alpha > 0`). Standard L2 penalty — shrinks all coefficients toward zero without producing exact zeros:

$$\Phi_k = \arg\min \| f_{k} - E_{\text{macro}} \beta \|^2 + \alpha_{\text{ridge}} \| \beta \|^2$$

**OLS** (both penalties = 0). Unregularized least squares. Tends to overfit when $M$ is close to the number of observations.

An optional `n_l1_factors` parameter restricts $\Phi$ to only the top PCA factors (by variance explained), zeroing out corrections to minor factors regardless of the regression method.

The factor-space error signal is:

$$e_t = \Phi \, e_{\text{macro},t} \in \mathbb{R}^K$$

---

## Optimizer Objective

The controller adjusts three inputs to the mean-variance optimizer:

$$\max_w \; \mu_t^\top w - \frac{\text{RA}_t}{2} w^\top \Sigma_t w \quad \text{s.t.} \quad \mathbf{1}^\top w = 1, \; \text{+ additional constraints}$$

where $\Sigma_t = B_t F_t^{\text{corrected}} B_t^\top + \text{diag}(D_t^{\text{corrected}})$. Channel 1 adjusts $\mu_t$, Channel 2 adjusts $\Sigma_t$ (via $F_t$ and $D_t$), and Channel 3 adjusts $\text{RA}_t$.

---

## Channel 1: Return Correction

**Adaptation law** (in factor space):

$$\hat{\sigma}_t = \text{clip}\Big(\hat{\sigma}_{t-1} - \Gamma \cdot e_t, -\sigma_{\max}, +\sigma_{\max}\Big)$$

**Low-pass filter** (bandwidth-limited control — the defining L1 feature):

$$c_t = \alpha \cdot c_{t-1} + (1 - \alpha) \cdot \hat{\sigma}_t$$

The filter bandwidth has a concrete interpretation: only persistent macro regime shifts (not transient data releases or revisions) pass through to the portfolio correction.

**Corrected return forecast**:

$$\mu_t = \mu_{\text{base},t} + B_t \cdot c_t$$

---

## Channel 2: Covariance Correction

EMA of the macro-driven error outer product in factor space:

$$\Sigma_{e,t} = \alpha_{\text{cov}} \Sigma_{e,t-1} + (1 - \alpha_{\text{cov}}) e_t e_t^\top$$

where $\alpha_{\text{cov}}$ defaults to $\alpha$ (the main filter bandwidth) but can be set independently via `cov_error_alpha`. Also used in Channel 3.

Applied as additive inflation to the factor covariance and idiosyncratic variance:

$$F_t^{\text{corrected}} = F_t + \lambda \Sigma_{e,t}$$

$$D_t^{\text{corrected}} = D_t + \text{diag}\left(B_t \lambda \Sigma_{e,t} B_t^\top\right)$$

When macro surprises are large, the optimizer sees a larger covariance and takes more conservative positions.

---

## Channel 3: Adaptive Risk Aversion

We track the baseline level of macro-driven error via an EMA of the squared norm:

$$\bar{E}_t = \alpha_{\text{cov}} \bar{E}_{t-1} + (1 - \alpha_{\text{cov}}) \|e_t\|^2$$

The RA multiplier compares the current error to this baseline:

$$m_t^{\text{RA}} = \text{clip}\left(\left(\frac{\|e_t\|^2}{\bar{E}_t}\right)^{\gamma_{\text{RA}}}, m_{\text{floor}}, m_{\text{cap}}\right)$$

The effective risk aversion is:

$$\text{RA}_t = \text{RA}_{\text{base}} \times m_t^{\text{VIX}} \times m_t^{\text{RA}}$$

where $m_t^{\text{VIX}}$ is the optional VIX-based dynamic RA (identity if disabled). When macro surprises spike above the historical baseline, $m_t^{\text{RA}} > 1$ and the optimizer takes smaller positions.

---

## Why This is Closer to True L1

In the White/Lavretsky framework, the L1 robustness guarantee comes from the separation:

1. **State predictor** with known reference dynamics $A_m$ — here, AR(1) on observable macro
2. **Fast adaptation** $\hat{\sigma}_t$ driven by state predictor error
3. **Bandwidth-limited control** $c_t$ via low-pass filter — only persistent model mismatch affects the output

The adaptive filter (`adaptive_filter`) lacks element (1): its "error" is the return forecast residual, which has no state predictor or reference dynamics. Here, the macro AR(1) provides a real $A_m$, and the prediction error is a genuine state predictor error on an observable system.

Formal robustness guarantees still require characterizing the plant (factor return dynamics) and proving the filter bandwidth keeps the closed loop stable. We don't have that — but the architecture is structurally correct.

---

## Parameters

| Parameter | Symbol | Default | Effect |
| --- | --- | --- | --- |
| `alpha` | $\alpha$ | 0.95 | Low-pass filter bandwidth. |
| `adaptation_gain` | $\Gamma$ | 0.1 | Step size for adaptation law. |
| `sigma_max` | $\sigma_{\max}$ | 0.15 | Projection bound on $\hat{\sigma}_t$. |
| `burn_in` | — | 26 | Steps for fitting $A_m$ and $\Phi$. |
| `macro_cols` | — | all daily | Which FRED series to use as state. |
| `lasso_alpha` | $\lambda$ | 0.01 | Adaptive Lasso penalty for $\Phi$. 0 = OLS. |
| `ridge_alpha` | $\alpha_{\text{ridge}}$ | 0.0 | Ridge penalty for $\Phi$. 0 = OLS. Lasso takes precedence. |
| `n_l1_factors` | — | None (all $K$) | Restrict $\Phi$ to top $n$ PCA factors. |
| `cov_correction_scale` | $\lambda_{\text{cov}}$ | 1.0 | Covariance inflation scaling. |
| `adaptive_ra` | — | True | Enable adaptive RA channel. |
| `ra_sensitivity` | $\gamma_{\text{RA}}$ | 0.5 | Exponent for RA scaling. |

---

## Implementation

- L1 adaptive estimator: [`pipeline/returns/l1_adaptive.py`](../pipeline/returns/l1_adaptive.py)
- Adaptive filter (cross-sectional error variant): [`pipeline/returns/adaptive_filter.py`](../pipeline/returns/adaptive_filter.py)
- Backtest applies corrections from meta: [`pipeline/backtest.py`](../pipeline/backtest.py)
