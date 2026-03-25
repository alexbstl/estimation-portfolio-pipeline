# L1 Adaptive Controller — Mathematical Description

## Setup

We work in **factor space** (dimension K). At each rebalance step t, the pipeline produces:
- `f_t ∈ ℝ^K` — realized factor returns (observed from data)
- `B_t ∈ ℝ^{N×K}` — factor loadings (from covariance estimator)
- `F_t ∈ ℝ^{K×K}` — factor covariance (from covariance estimator)
- `D_t ∈ ℝ^N` — idiosyncratic variances (from covariance estimator)
- `μ_base,t ∈ ℝ^N` — asset return forecast (from inner estimator, e.g. robust dual Kalman)

The inner estimator's factor-space prediction is recovered via:

$$\hat{\mu}_{f,t} = (B_t^\top B_t)^{-1} B_t^\top \mu_{\text{base},t}$$

(least-squares projection from asset space back to factor space)

---

## Return Correction

**Prediction error** (computed at step t using the prediction from step t-1):

$$e_t = \hat{\mu}_{f,t-1} - \bar{f}_t$$

where $\bar{f}_t$ is the mean realized factor return over the rebalance interval (last `rebalance_freq` rows of the factor return matrix).

**Adaptation law** (estimate of persistent model mismatch):

$$\hat{\sigma}_t = \text{clip}\Big(\hat{\sigma}_{t-1} - \Gamma \cdot e_t,\ -\sigma_{\max},\ +\sigma_{\max}\Big)$$

- $\Gamma$ (`adaptation_gain`) controls step size
- Clipping is the projection operator — prevents unbounded drift

**Low-pass filter** (the defining feature of L1 adaptive control):

$$c_t = \alpha \cdot c_{t-1} + (1 - \alpha) \cdot \hat{\sigma}_t$$

- $\alpha \in [0, 1)$ is the bandwidth parameter
- Half-life $\approx \log 2 \,/\, (1 - \alpha)$ steps
- $\alpha = 0.95$ → only persistent bias passes through; transient errors are filtered out

**Corrected return forecast**:

$$\mu_t = \mu_{\text{base},t} + B_t \cdot c_t$$

The correction lives in factor space ($c_t \in \mathbb{R}^K$) and is projected to asset space through the loadings. Only applied after burn-in.

---

## Covariance Correction

The prediction errors also inform the **uncertainty** of the return estimate. We maintain an EMA of the error outer product:

$$\Sigma_{e,t} = \alpha_{\text{cov}} \cdot \Sigma_{e,t-1} + (1 - \alpha_{\text{cov}}) \cdot e_t e_t^\top$$

This is a running estimate of the covariance of the inner estimator's prediction errors — how wrong the model is, and in which factor directions.

**Factor covariance correction**:

$$F_t^{\text{corrected}} = F_t + \lambda \cdot \Sigma_{e,t}$$

where $\lambda$ (`cov_correction_scale`) controls how aggressively estimation risk inflates the covariance.

**Idiosyncratic variance correction** (projection of factor estimation risk to asset level):

$$D_t^{\text{corrected}} = D_t + \text{diag}\!\left(B_t \cdot \lambda \Sigma_{e,t} \cdot B_t^\top\right)$$

The corrected $F_t$ and $D_t$ are what the optimizer sees, so:

$$\Sigma_t^{\text{corrected}} = B_t \, F_t^{\text{corrected}} \, B_t^\top + \text{diag}\!\left(D_t^{\text{corrected}}\right)$$

The net effect: when the model is wrong (large $\|e_t\|$), the optimizer sees a larger covariance → takes smaller, more diversified positions. When the model is accurate, $\Sigma_{e,t} \approx 0$ and the correction vanishes.

---

## Summary of State

Three persistent vectors + one matrix, all in K-dimensional factor space:

| State | Dimension | Role |
|---|---|---|
| $\hat{\mu}_{f,t}$ | K | Previous prediction (for computing $e_{t+1}$) |
| $\hat{\sigma}_t$ | K | Adaptive disturbance estimate |
| $c_t$ | K | Filtered return correction |
| $\Sigma_{e,t}$ | K × K | Prediction error covariance (drives cov correction) |

---

## Parameters

| Parameter | Symbol | Default | Effect |
|---|---|---|---|
| `alpha` | $\alpha$ | 0.8 | Low-pass filter bandwidth. Higher = more filtering, more robust. |
| `adaptation_gain` | $\Gamma$ | 0.1 | Step size for adaptation law. |
| `sigma_max` | $\sigma_{\max}$ | 0.05 | Projection bound on $\hat{\sigma}_t$. |
| `burn_in` | — | 26 | Steps before corrections are applied. |
| `cov_correction_scale` | $\lambda$ | 1.0 | Scaling for covariance inflation. Higher = more conservative. |
| `cov_error_alpha` | $\alpha_{\text{cov}}$ | = $\alpha$ | EMA decay for error covariance. |

Stability constraint: $\Gamma \cdot (1 - \alpha) \lesssim 0.1$

---

## Connection to OBLTR

In the White/Lavretsky framework, the separation between fast adaptation ($\hat{\sigma}$ updates at every step) and bandwidth-limited control ($c_t$ filtered through $\alpha$) is what provides robustness. We omit the explicit reference model dynamics ($A_m$) because there's no known "true" plant model for factor returns — the inner estimator serves that role. The covariance correction is an extension beyond standard L1: it feeds estimation risk back into the risk model, which classical OBLTR doesn't address since aerospace plants have known dynamics.

---

## Implementation

- Return correction + covariance correction: [`pipeline/returns/l1_adaptive.py`](../pipeline/returns/l1_adaptive.py)
- Backtest applies F/D corrections: [`pipeline/backtest.py`](../pipeline/backtest.py) (lines 152–165)
- Experiment spec: [`specs/l1_adaptive_experiment.yaml`](../specs/l1_adaptive_experiment.yaml)
