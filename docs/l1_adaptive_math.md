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

**Lasso** (`lasso_alpha > 0`, `adaptive_lasso = false`). Uniform L1 penalty — zeros out weak macro→factor links:

$$\Phi_k = \arg\min \| f_{k} - E_{\text{macro}} \beta \|^2 + \lambda \sum_{j=1}^{M} |\beta_j|$$

This is the default and empirically best-performing option. The uniform penalty both selects variables and shrinks surviving coefficients, providing additional regularization on the corrections. With $\lambda = 0.01$, typically 10–20 of 60 entries in $\Phi$ survive.

**Adaptive Lasso** (`lasso_alpha > 0`, `adaptive_lasso = true`). Two-stage procedure (Zou 2006):

1. Fit OLS to get initial estimates $\hat{\beta}^{\text{OLS}}_k$ for each factor $k$
2. Solve the weighted Lasso with adaptive weights $w_j = 1 / |\hat{\beta}^{\text{OLS}}_{k,j}|$:

$$\Phi_k = \arg\min \| f_{k} - E_{\text{macro}} \beta \|^2 + \lambda \sum_{j=1}^{M} w_j |\beta_j|$$

Has the oracle property (asymptotically selects the correct support with optimal efficiency). In practice, the adaptive weights dominate the penalty level, making the result insensitive to $\lambda$ — effectively a thresholded OLS. Tested but underperforms plain Lasso on this dataset.

**Ridge** (`ridge_alpha > 0`). Standard L2 penalty — shrinks all coefficients toward zero without producing exact zeros:

$$\Phi_k = \arg\min \| f_{k} - E_{\text{macro}} \beta \|^2 + \alpha_{\text{ridge}} \| \beta \|^2$$

Tested but underperforms Lasso: retaining small nonzero entries in $\Phi$ lets noise leak into the correction, increasing vol and drawdown without improving Sharpe.

**OLS** (both penalties = 0). Unregularized least squares. Overfits when $M$ is close to the number of observations.

An optional `n_l1_factors` parameter restricts $\Phi$ to only the top PCA factors (by variance explained), zeroing out corrections to minor factors regardless of the regression method. Empirically, Lasso variable selection outperforms manual factor truncation.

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
| `macro_cols` | — | `None` = `DEFAULT_MACRO_COLS` | Which FRED series to use as state. The default is the pinned 30-column whitelist in `pipeline/returns/macro_cols.py`, not "whatever is in the frame": a macro series added for the risk side (the Cboe implied-vol block, say) is ignored unless named here. |
| `lasso_alpha` | $\lambda$ | 0.0 (= OLS); 0.01 recommended | Lasso penalty for $\Phi$. |
| `adaptive_lasso` | — | True | Use adaptive Lasso (OLS-weighted penalty) instead of plain. Set `false` for the configuration below. |
| `ridge_alpha` | $\alpha_{\text{ridge}}$ | 0.0 | Ridge penalty for $\Phi$. 0 = OLS. Lasso takes precedence. |
| `n_l1_factors` | — | None (all $K$) | Restrict $\Phi$ to top $n$ PCA factors. |
| `cov_correction_scale` | $\lambda_{\text{cov}}$ | 1.0 | Covariance inflation scaling. |
| `adaptive_ra` | — | True | Enable adaptive RA channel. |
| `ra_sensitivity` | $\gamma_{\text{RA}}$ | 0.5 | Exponent for RA scaling. |

---

## Empirical Results

Champion configuration: plain Lasso ($\lambda = 0.01$), $\alpha = 0.95$, $\Gamma = 0.1$, all three channels enabled, RA = 18, inner estimator = robust dual Kalman (daily).

| Configuration | Ann. Return | Ann. Vol | Sharpe | Max DD |
| --- | --- | --- | --- | --- |
| No controller (baseline) | 13.21% | 15.85% | 0.833 | -46.32% |
| **L1 macro, Lasso 0.01** | **15.04%** | **16.06%** | **0.937** | **-38.36%** |
| L1 macro, OLS (no regularization) | 15.83% | 18.06% | 0.877 | -50.13% |
| L1 macro, adaptive Lasso 0.01 | 13.91% | 15.58% | 0.893 | -42.04% |
| L1 macro, Ridge 0.01 | 16.00% | 17.99% | 0.889 | -49.88% |

Key findings from the hyperparameter sweep:

- **Lasso sparsity is the critical ingredient.** OLS overfits ($\Phi$ has 60 nonzero entries); Lasso at $\lambda = 0.01$ retains ~10–20. The sparsity zeros out noise in the macro→factor mapping, reducing vol and drawdown while preserving return signal.
- **Plain Lasso outperforms adaptive Lasso.** The adaptive weights make the penalty level irrelevant (results are flat across $\lambda \in [0.005, 0.05]$), while plain Lasso provides a tunable knob. The uniform shrinkage on surviving coefficients acts as additional regularization.
- **Ridge underperforms Lasso.** Without exact zeros, small noisy $\Phi$ entries leak through, increasing vol and drawdown.
- **Covariance correction and adaptive RA contribute marginally** (Sharpe 0.937 → 0.924 without both). The return correction channel does most of the work.
- **Manual factor truncation (`n_l1_factors`) underperforms Lasso variable selection.** Lasso discovers which macro→factor links matter; manual truncation to the top $K$ factors discards potentially useful links to minor factors.
- **RA = 18 is optimal for this controller.** Lower RA (10, 15) allows more aggressive positions but the Sharpe degrades — the controller improves $\mu$ enough that conservative sizing is beneficial.

---

## Implementation

- L1 adaptive estimator: [`pipeline/returns/l1_adaptive.py`](../pipeline/returns/l1_adaptive.py)
- Adaptive filter (cross-sectional error variant): [`pipeline/returns/adaptive_filter.py`](../pipeline/returns/adaptive_filter.py)
- Shared controller channels (return / covariance / RA): [`pipeline/returns/adaptive_channels.py`](../pipeline/returns/adaptive_channels.py)
- Backtest applies the `F_correction` / `D_correction` / `ra_multiplier` fields of `ReturnEstimate`: [`pipeline/backtest.py`](../pipeline/backtest.py)
- Experiment spec: [`specs/l1_adaptive_experiment.yaml`](../specs/l1_adaptive_experiment.yaml)
