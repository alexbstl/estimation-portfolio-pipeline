# L1 Adaptive Controller (Macro State Predictor) — Mathematical Description

## Setup

This controller uses **observable macro state** from FRED as the plant, with a diagonal AR(1) reference model. The key structural difference from the adaptive filter: the prediction error comes from a *state predictor* on macro dynamics, not from cross-sectional return forecast errors.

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

$$\Phi = \arg\min \sum_t \| f_t - \Phi e_{\text{macro},t} \|^2$$

where $f_t$ are weekly factor returns from the covariance estimator.

The factor-space error signal is:

$$e_t = \Phi \, e_{\text{macro},t} \in \mathbb{R}^K$$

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

Applied as additive inflation to the factor covariance and idiosyncratic variance:

$$F_t^{\text{corrected}} = F_t + \lambda \Sigma_{e,t}$$

$$D_t^{\text{corrected}} = D_t + \text{diag}\left(B_t \lambda \Sigma_{e,t} B_t^\top\right)$$

When macro surprises are large, the optimizer sees a larger covariance and takes more conservative positions.

---

## Channel 3: Adaptive Risk Aversion

$$\bar{E}_t = \alpha_{\text{cov}} \bar{E}_{t-1} + (1 - \alpha_{\text{cov}}) \|e_t\|^2$$

$$m_t^{\text{RA}} = \text{clip}\left(\left(\frac{\|e_t\|^2}{\bar{E}_t}\right)^{\gamma_{\text{RA}}}, m_{\text{floor}}, m_{\text{cap}}\right)$$

Spikes RA when macro surprises exceed historical baseline.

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
| `cov_correction_scale` | $\lambda$ | 1.0 | Covariance inflation scaling. |
| `adaptive_ra` | — | True | Enable adaptive RA channel. |
| `ra_sensitivity` | $\gamma_{\text{RA}}$ | 0.5 | Exponent for RA scaling. |

---

## Implementation

- L1 adaptive estimator: [`pipeline/returns/l1_adaptive.py`](../pipeline/returns/l1_adaptive.py)
- Adaptive filter (cross-sectional error variant): [`pipeline/returns/adaptive_filter.py`](../pipeline/returns/adaptive_filter.py)
- Backtest applies corrections from meta: [`pipeline/backtest.py`](../pipeline/backtest.py)
