# Adaptive Filter — Mathematical Description

## Setup

We work in **asset space** (dimension $N$) for the prediction error, then project to **factor space** (dimension $K$) for compact state representation. At each rebalance step $t$, the pipeline produces:

- $B_t \in \mathbb{R}^{N \times K}$ — factor loadings (from PCA via covariance estimator)
- $F_t \in \mathbb{R}^{K \times K}$ — factor covariance (from PCA)
- $D_t \in \mathbb{R}^N$ — idiosyncratic variances (from GJR-GARCH)
- $\mu_{\text{base},t} \in \mathbb{R}^N$ — asset return forecast (from inner estimator, e.g. robust dual Kalman)
- $r_t \in \mathbb{R}^N$ — realized weekly asset returns (observed from data)

## Variable Glossary

| Symbol | Dimension | Source | Description |
| --- | --- | --- | --- |
| $N$ | scalar | data | Number of assets in universe |
| $K$ | scalar | PCA | Number of PCA factors |
| $r_t$ | $N$ | data | Realized weekly asset returns |
| $B_t$ | $N \times K$ | PCA | Factor loadings from covariance estimator |
| $F_t$ | $K \times K$ | PCA | Factor covariance matrix |
| $D_t$ | $N$ | GJR-GARCH | Idiosyncratic variances (diagonal of $D$) |
| $\mu_{\text{base},t}$ | $N$ | inner estimator | Base asset return forecast |
| $e_{\text{asset},t}$ | $N$ | computed | Cross-sectional prediction error in asset space |
| $e_t$ | $K$ | computed | Factor-space projection of error (via least-squares) |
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

## Cross-Sectional Prediction Error

The error signal drives all three feedback channels. It is computed in **asset space** and **cross-sectionally demeaned**: we measure whether the model correctly predicted *relative* asset returns, not factor return levels.

PCA factors have arbitrary mean returns (rotation artifacts with no economic meaning). Demeaning strips out this level and focuses on the cross-sectional ranking — analogous to an information coefficient (IC) feedback loop rather than a level-prediction loop.

**Step 1 — Realized asset returns** (average across time):

$$r_{\text{realized},t} = \frac{1}{n}\sum_{i=1}^{n} r_{t-n+i} \quad \in \mathbb{R}^N$$

where $r_i \in \mathbb{R}^N$ are actual weekly asset return vectors and $n$ = `rebalance_freq`. This gives one scalar per asset: its average return over the rebalance interval. We use actual returns rather than the factor model's reconstruction $B_t \bar{f}_t$ so the error captures everything the model gets wrong: factor return forecasts, factor structure ($B_t$), *and* idiosyncratic effects the model ignores.

**Step 2 — Cross-sectional demeaning** (average across assets, then subtract):

For any $N$-vector $x$, define $\overline{x} = \frac{1}{N}\sum_{j=1}^{N} x_j$ (the scalar cross-sectional mean). Then:

$$\tilde{r}_{\text{pred},t} = \mu_{\text{base},t-1} - \overline{\mu_{\text{base},t-1}} \cdot \mathbf{1}_N \quad \in \mathbb{R}^N$$

$$\tilde{r}_{\text{real},t} = r_{\text{realized},t} - \overline{r_{\text{realized},t}} \cdot \mathbf{1}_N \quad \in \mathbb{R}^N$$

Both vectors now sum to zero. The demeaning strips out the market level (which the model has no edge predicting) and isolates the cross-sectional structure: which assets does the model expect to *outperform or underperform* relative to the average?

**Step 3 — Asset-space error**:

$$e_{\text{asset},t} = \tilde{r}_{\text{pred},t} - \tilde{r}_{\text{real},t} \quad \in \mathbb{R}^N$$

This measures "which assets did the model rank incorrectly?" — analogous to the residual that would drive a zero IC score.

**Factor-space projection** (for compact state):

$$e_t = (B_t^\top B_t)^{-1} B_t^\top e_{\text{asset},t}$$

All subsequent state updates use $e_t \in \mathbb{R}^K$.

---

## Optimizer Objective

The controller adjusts three inputs to the mean-variance optimizer:

$$\max_w \; \mu_t^\top w - \frac{\text{RA}_t}{2} w^\top \Sigma_t w \quad \text{s.t.} \quad \mathbf{1}^\top w = 1, \; \text{+ additional constraints}$$

where $\Sigma_t = B_t F_t^{\text{corrected}} B_t^\top + \text{diag}(D_t^{\text{corrected}})$. Channel 1 adjusts $\mu_t$, Channel 2 adjusts $\Sigma_t$ (via $F_t$ and $D_t$), and Channel 3 adjusts $\text{RA}_t$.

---

## Channel 1: Return Correction

**Adaptation law** (estimate of persistent cross-sectional model mismatch):

$$\hat{\sigma}_t = \text{clip}\Big(\hat{\sigma}_{t-1} - \Gamma \cdot e_t,\ -\sigma_{\max},\ +\sigma_{\max}\Big)$$

- $\Gamma$ (`adaptation_gain`) controls step size
- $\sigma_{\max}$ (`sigma_max`, default 0.15) is the projection bound — should be ~3-4x typical weekly factor return std (~0.02-0.04) to allow meaningful corrections without runaway drift

**Low-pass filter** (bandwidth-limited control, inspired by L1 adaptive control):

$$c_t = \alpha \cdot c_{t-1} + (1 - \alpha) \cdot \hat{\sigma}_t$$

- $\alpha \in [0, 1)$ is the bandwidth parameter
- Half-life $\approx \log 2 / (1 - \alpha)$ steps
- $\alpha = 0.95$ → only persistent bias passes through; transient errors are filtered out

**Corrected return forecast**:

$$\mu_t = \mu_{\text{base},t} + B_t \cdot c_t$$

The correction lives in factor space ($c_t \in \mathbb{R}^K$) and is projected to asset space through the loadings. Only applied after burn-in.

---

## Channel 2: Covariance Correction

The cross-sectional prediction errors inform the **uncertainty** of the return estimate. We maintain an EMA of the error outer product in factor space:

$$\Sigma_{e,t} = \alpha_{\text{cov}} \cdot \Sigma_{e,t-1} + (1 - \alpha_{\text{cov}}) \cdot e_t e_t^\top$$

where $\alpha_{\text{cov}}$ defaults to $\alpha$ (the main filter bandwidth) but can be set independently via `cov_error_alpha`. Also used in Channel 3.

This is a running estimate of the covariance of the model's cross-sectional ranking errors — which factor directions the model is systematically misjudging.

**Factor covariance correction**:

$$F_t^{\text{corrected}} = F_t + \lambda \Sigma_{e,t}$$

where $\lambda$ (`cov_correction_scale`) controls how aggressively estimation risk inflates the covariance.

**Idiosyncratic variance correction** (projection of factor estimation risk to asset level):

$$D_t^{\text{corrected}} = D_t + \text{diag}\left(B_t \lambda \Sigma_{e,t} B_t^\top\right)$$

The corrected $F_t$ and $D_t$ are what the optimizer sees:

$$\Sigma_t^{\text{corrected}} = B_t F_t^{\text{corrected}} B_t^\top + \text{diag}\left(D_t^{\text{corrected}}\right)$$

When the model is wrong (large $\|e_t\|$), the optimizer sees a larger covariance → takes smaller, more diversified positions. When the model is accurate, $\Sigma_{e,t} \approx 0$ and the correction vanishes.

---

## Channel 3: Adaptive Risk Aversion

We track the baseline level of cross-sectional prediction error via an EMA of the squared error norm:

$$\bar{E}_t = \alpha_{\text{cov}} \cdot \bar{E}_{t-1} + (1 - \alpha_{\text{cov}}) \cdot \|e_t\|^2$$

The RA multiplier compares the current error to this running baseline:

$$m_t^{\text{RA}} = \text{clip}\left(\left(\frac{\|e_t\|^2}{\bar{E}_t}\right)^{\gamma_{\text{RA}}}, m_{\text{floor}}, m_{\text{cap}}\right)$$

where:

- $\gamma_{\text{RA}}$ (`ra_sensitivity`, default 0.5) controls responsiveness. Square-root scaling ($\gamma = 0.5$) dampens extreme spikes.
- $m_{\text{floor}}$ (`ra_floor`, default 1.0) — never reduces RA below baseline.
- $m_{\text{cap}}$ (`ra_cap`, default 3.0) — limits maximum RA inflation.

The effective risk aversion used by the optimizer is:

$$\text{RA}_t = \text{RA}_{\text{base}} \times m_t^{\text{VIX}} \times m_t^{\text{RA}}$$

where $m_t^{\text{VIX}}$ is the optional VIX-based dynamic RA multiplier (identity if disabled). The adaptive filter multiplier composes multiplicatively — when both are active, the optimizer becomes doubly conservative during stressed markets with poor model fit.

---

## Summary of State

Three persistent vectors, one matrix, and one scalar — one in asset space, the rest in K-dimensional
factor space:

| State | Dimension | Keyed by | Role |
|---|---|---|---|
| $\mu_{\text{base},t}$ | N | ticker | Previous asset-space prediction (for computing $e_{t+1}$) |
| $\hat{\sigma}_t$ | K | factor name | Adaptive disturbance estimate (clipped to $\pm\sigma_{\max}$) |
| $c_t$ | K | factor name | Filtered return correction |
| $\Sigma_{e,t}$ | K × K | factor name | Cross-sectional prediction error covariance (drives cov correction) |
| $\bar{E}_t$ | 1 | — | EMA of $\|e_t\|^2$ (baseline for RA scaling) |

Neither N nor K is fixed across steps: the backtest re-picks the active sub-universe at every
rebalance, and a factor model whose columns follow the cross-section gains and loses factors with
it. So every row above is stored keyed by name and reindexed onto the current step's universe and
factor space before it is used — see the README's *Carrying state across a changing cross-section*.
A name with no prediction from last step is left out of $e_t$ entirely rather than entering it with
$\mu_{\text{base}} = 0$, which after demeaning would be a claim rather than an absence.

---

## Parameters

| Parameter | Symbol | Default | Effect |
|---|---|---|---|
| `alpha` | $\alpha$ | 0.8 | Low-pass filter bandwidth. Higher = more filtering, more robust. |
| `adaptation_gain` | $\Gamma$ | 0.1 | Step size for adaptation law. |
| `sigma_max` | $\sigma_{\max}$ | 0.15 | Projection bound on $\hat{\sigma}_t$. ~3-4x weekly factor return std. |
| `burn_in` | — | 26 | Steps before corrections are applied. |
| `cov_correction` | — | True | Enable covariance correction (F and D inflation). |
| `cov_correction_scale` | $\lambda$ | 1.0 | Scaling for covariance inflation. Higher = more conservative. |
| `cov_error_alpha` | $\alpha_{\text{cov}}$ | = $\alpha$ | EMA decay for error covariance and RA baseline. |
| `adaptive_ra` | — | True | Enable adaptive risk aversion multiplier. |
| `ra_sensitivity` | $\gamma_{\text{RA}}$ | 0.5 | Exponent for RA scaling (0.5 = sqrt, dampens spikes). |
| `ra_floor` | $m_{\text{floor}}$ | 1.0 | Minimum RA multiplier. |
| `ra_cap` | $m_{\text{cap}}$ | 3.0 | Maximum RA multiplier. |

Stability constraint: $\Gamma \cdot (1 - \alpha) \lesssim 0.1$

---

## Connection to OBLTR

In the White/Lavretsky framework, the separation between fast adaptation ($\hat{\sigma}$ updates at every step) and bandwidth-limited control ($c_t$ filtered through $\alpha$) is what provides robustness. We omit the explicit reference model dynamics ($A_m$) because there's no known "true" plant model for factor returns — the inner estimator serves that role.

The cross-sectional demeaning is a domain-specific adaptation: in aerospace, prediction errors are physically meaningful (tracking error in position/velocity). In finance with PCA factors, only the *relative* prediction matters — the level is a rotation artifact. Demeaning ensures the error signal reflects cross-sectional model quality (analogous to IC) rather than factor return magnitude.

The covariance correction and adaptive RA extend beyond standard L1: they feed estimation risk back into the risk model and optimizer constraints, which classical OBLTR doesn't address since aerospace plants have known dynamics.

---

## Implementation

- Adaptive filter estimator (all three channels): [`pipeline/returns/adaptive_filter.py`](../pipeline/returns/adaptive_filter.py)
- Shared controller channels (return / covariance / RA): [`pipeline/returns/adaptive_channels.py`](../pipeline/returns/adaptive_channels.py)
- Backtest applies the `F_correction` / `D_correction` / `ra_multiplier` fields of `ReturnEstimate`: [`pipeline/backtest.py`](../pipeline/backtest.py)
- Experiment spec: [`specs/adaptive_filter_experiment.yaml`](../specs/adaptive_filter_experiment.yaml)
