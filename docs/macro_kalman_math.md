# Macro-Driven Kalman Filter — Mathematical Description

## Overview

A single Kalman filter on factor returns with exogenous macro input in the state transition. The macro signal enters via a Lasso-regularized mapping $\Phi$ from standardized FRED variables to factor space. An optional AR(1) persistence term captures return momentum independent of macro — but see the note on fitting $a$ below. Factor loadings $B$ are frozen between PCA refits — the Kalman tracks factor return dynamics only, not loading rotation. GARCH handles idiosyncratic vol.

This replaces the dual Kalman (which jointly estimated $\mu$ and $C$) with a simpler single-state model where the macro driving term substitutes for the time-varying $C$ matrix.

---

## Variable Glossary

| Symbol | Dimension | Source | Description |
| --- | --- | --- | --- |
| $N$ | scalar | data | Number of assets in universe |
| $K$ | scalar | PCA | Number of PCA factors |
| $M$ | scalar | FRED | Number of macro series |
| $\mu_{f,t}$ | $K$ | state | Latent expected factor return (Kalman state) |
| $f_t$ | $K$ | observation | Observed factor returns (weekly or daily) |
| $a$ | scalar | param or fit | AR(1) persistence on factor state |
| $z_t$ | $M$ | FRED | Standardized macro state vector |
| $\Phi$ | $K \times M$ | fit (Lasso) | Mapping from macro space to factor return space |
| $Q$ | $K \times K$ | param | Process noise covariance |
| $R$ | $K \times K$ | PCA | Observation noise covariance (from factor covariance diagonal) |
| $P_t$ | $K \times K$ | state | State error covariance |
| $K_t$ | $K \times K$ | computed | Kalman gain |
| $\nu$ | scalar | param | Student-t degrees of freedom (robust variant) |
| $B$ | $N \times K$ | PCA | Factor loadings (frozen between refits) |
| $F$ | $K \times K$ | PCA | Factor covariance matrix |
| $D$ | $N$ | GJR-GARCH | Idiosyncratic variance |

---

## State-Space Model

**State equation** (predict):

$$\mu_{f,t+1} = a \cdot \mu_{f,t} + \Phi \, z_t + \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q)$$

**Observation equation** (update):

$$f_t = \mu_{f,t} + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, R)$$

The state $\mu_{f,t}$ is the latent expected factor return. The AR(1) term $a \cdot \mu_{f,t}$ captures return persistence (momentum). The macro driving term $\Phi \, z_t$ injects information from observable economic variables. The observation $f_t$ is the realized factor return (PCA-projected from asset returns).

> **Empirical note on $a$:** When `fit_a=True`, the fitted $a$ is consistently near zero (median exactly 0, mean $\approx -0.005$) across all champion configurations. Weekly factor returns show no meaningful AR(1) persistence — the macro driving term $\Phi z_t$ carries essentially all predictive content. The state equation in practice reduces to $\mu_{f,t+1} \approx \Phi z_t + \eta_t$.

**Critical: the macro term is predictive, not contemporaneous.** $z_t$ at time $t$ drives $\mu_{f,t+1}$ — this week's macro state predicts next week's expected return. The regression to fit $\Phi$ must use lagged macro: $f_{t+1} \sim z_t$. See [Fitting $\Phi$ and $a$](#fitting-phi-and-a) below.

---

## Kalman Filter Recursion

**Initialize**:

$$\mu_{f,0} = 0, \quad P_0 = 10^{-4} I_K$$

**Predict**:

$$\hat{\mu}_{f,t} = a \cdot \mu_{f,t-1} + \Phi \, z_t$$

$$\hat{P}_t = a^2 P_{t-1} + Q$$

**Innovation**:

$$y_t = f_t - \hat{\mu}_{f,t}$$

$$S_t = \hat{P}_t + R$$

**Update**:

$$K_t = \hat{P}_t \, S_t^{-1}$$

$$\mu_{f,t} = \hat{\mu}_{f,t} + K_t \, y_t$$

$$P_t = (I_K - K_t) \hat{P}_t$$

---

## Robust Variant (Student-t)

When `robust=True`, the Kalman gain is downweighted for outlier observations using a variational Bayes approximation to a Student-t observation model.

**Mahalanobis distance**:

$$d_t^2 = y_t^\top S_t^{-1} y_t$$

**Scaling factor** (VB weight):

$$\nu_t = \frac{\nu + K}{\nu + d_t^2}$$

For typical observations ($d_t^2 \approx K$), $\nu_t \approx 1$ and the filter behaves normally. For outliers ($d_t^2 \gg K$), $\nu_t < 1$ and the effective observation noise is inflated:

$$S_t^{\text{robust}} = \hat{P}_t + R / \nu_t$$

$$K_t = \hat{P}_t \, (S_t^{\text{robust}})^{-1}$$

This makes the filter resistant to fat-tailed returns (earnings surprises, flash crashes) without discarding the observation entirely.

---

## Fitting $\Phi$ and $a$

### Standardization

The raw macro series $x_t$ are standardized to zero mean, unit variance using statistics from the training window:

$$z_t = \frac{x_t - \bar{x}}{\sigma_x}$$

### Temporal Alignment (Lag Structure)

The state equation uses $z_t$ to predict $\mu_{f,t+1}$, so $\Phi$ must capture the *predictive* relationship from macro to returns. All regressions use a one-period lag:

$$f_{k,t+1} \sim z_t \quad \text{(and optionally } f_{k,t}\text{)}$$

Fitting $\Phi$ on contemporaneous data ($f_t \sim z_t$) captures same-period correlation rather than predictive power. In practice, this caused the Kalman state to echo current returns rather than forecast future ones, creating a feedback loop that locked in positions and amplified concentration.

### Mode 1: Fixed $a$, Lasso $\Phi$ (`fit_a=False`, default)

Each row $\Phi_k$ is fit independently via Lasso on the lagged relationship:

$$\Phi_k = \arg\min_\beta \| f_{k,t+1} - Z_t \beta \|^2 + \lambda \sum_{j=1}^{M} |\beta_j|$$

The AR parameter $a$ is set manually via `a_diag`. With $M = 6$ macro series and $K = 10$ factors, $\Phi$ has 60 entries. At $\lambda = 0.01$, typically 10–20 survive.

### Mode 2: Joint Estimation of $a$ and $\Phi$ (`fit_a=True`)

When `fit_a=True`, each factor $k$ is fit jointly:

$$f_{k,t+1} = a_k \cdot f_{k,t} + \Phi_k \, z_t + \varepsilon_t$$

The design matrix per factor is $X_k = [f_{k,t}, \, z_t]$, shape $(T\text{-}1, 1\text{+}M)$. Only the own-lag is included — no cross-factor terms. Lasso is applied to the full regressor set, allowing it to zero out $a_k$ if persistence is absent.

The scalar $a$ used in the Kalman filter is the median of $\{a_k\}$ across factors, clipped to $(-1, 1)$ for stationarity:

$$a = \text{clip}\left(\text{median}(a_1, \ldots, a_K), -0.99, 0.99\right)$$

**Empirical finding**: the fitted $a$ values are near zero, indicating minimal factor return persistence at the weekly frequency. The macro driving term carries the predictive content, not momentum.

### Alignment and Refit

Macro data is resampled to weekly frequency (`W-FRI` by default) and aligned with factor returns by date. $\Phi$ (and $a$ if `fit_a=True`) is first fit after `burn_in` steps and refitted every `refit_freq` steps thereafter. Between refits, $\Phi$, $a$, and the standardization parameters ($\bar{x}$, $\sigma_x$) are frozen.

### Short-Window Adaptive $\Phi$ (`phi_window`, `phi_decay`)

The full-window $\Phi$ captures the *average* macro→factor relationship over the entire training period. If this relationship is regime-dependent (e.g., rising rates hurt growth stocks in expansion but help in flight-to-quality), the average washes out to near-zero, producing a static cross-sectional ranking that freezes the portfolio.

Two parameters make $\Phi$ locally adaptive:

**`phi_window`** (int or None): Truncate the regression to the most recent `phi_window` weekly observations. This forces $\Phi$ to reflect the *current* macro→factor regime rather than the long-run average. With `refit_freq=13` and `phi_window=52`, the filter re-estimates $\Phi$ every 6 months using only the last year of data.

**`phi_decay`** (float or None): Apply exponential decay weighting to observations when fitting $\Phi$. Observation $i$ steps from the window end receives weight:

$$w_i = \exp(-\lambda \cdot i)$$

where $\lambda$ = `phi_decay`. The half-life in weeks is $\ln(2) / \lambda$:

| `phi_decay` | Half-life (weeks) | Effect |
| --- | --- | --- |
| 0.01 | 69 | Gentle downweighting |
| 0.02 | 35 | Moderate — 1yr-old data at 35% weight |
| 0.05 | 14 | Aggressive — 6mo-old data at 23% weight |

Weights are normalized to mean 1 before passing to the regression, so the effective sample size is reduced but the penalty scale is unchanged.

The two parameters compose naturally: `phi_window=52` + `phi_decay=0.03` uses only the last year of data, with a 23-week half-life within that window.

This is a simple alternative to Markov-switching $\Phi$ — it achieves local adaptivity without explicit regime identification, at the cost of being continuously adaptive rather than discretely switching.

---

## Signal Scaling and Risk Aversion

The optimizer solves:

$$\max_w \; \mu^\top w - \frac{\text{RA}}{2} \, w^\top \Sigma w$$

The mu signal must be the right magnitude relative to the risk penalty for the optimizer to balance return and risk. The diagnostic ratio $\text{mu\_std} / (\text{RA} \cdot \bar{\sigma}^2)$ measures this balance:

| Ratio | Regime | Optimizer behavior |
| --- | --- | --- |
| $\ll 1$ | Risk-dominated | Optimizer ignores mu, produces min-variance portfolio |
| $\approx 1$ | Balanced | Optimizer trades off return vs risk |
| $\gg 1$ | Return-dominated | Optimizer chases mu, ignores risk, concentrates |

With AR persistence $a = 0.99$, the Kalman state accumulated without bound (ratio $\approx 73$), producing concentrated portfolios frozen into a few names. With $a$ near zero (fitted or fixed at 0), the ratio is $\approx 1$, and the optimizer produces meaningful diversified portfolios.

This interaction between state dynamics and risk aversion means RA cannot be tuned independently of $a$ — they jointly determine the signal-to-risk balance.

---

## Daily vs Weekly Frequency

When `frequency="daily"`, the filter runs on daily factor returns (projected via $B$: `daily_ret @ loadings`). The macro input and process noise are scaled by $1/5$ to account for the daily-to-weekly frequency ratio:

$$\Phi^{\text{daily}} z_t = \frac{\Phi \, z_t}{5}, \quad Q^{\text{daily}} = \frac{Q}{5}$$

The final filtered state is scaled back to weekly: $\mu_f^{\text{weekly}} = 5 \cdot \mu_{f,T}^{\text{daily}}$.

Daily estimation provides more data points per window and faster adaptation to regime changes, at the cost of noisier observations.

---

## Asset-Space Projection

The filtered factor return estimate is projected to asset space via frozen loadings:

$$\mu_t = B \, \mu_{f,T}$$

where $T$ is the last observation in the training window. This $\mu_t \in \mathbb{R}^N$ is the expected asset return vector passed to the optimizer.

---

## Parameters

| Parameter | Symbol | Default | Effect |
| --- | --- | --- | --- |
| `a_diag` | $a$ | 0.99 | AR(1) persistence (ignored if `fit_a=True`). |
| `fit_a` | — | `False` | Jointly estimate $a$ from data via lagged regression. |
| `q_scale` | $Q$ scaling | $10^{-6}$ | Process noise. Higher = filter trusts observations more. |
| `lasso_alpha` | $\lambda$ | 0.01 | Lasso penalty for $\Phi$ (and $a$ if `fit_a`). Higher = more sparsity. 0 = OLS. |
| `burn_in` | — | 26 | Steps before macro input is used ($\Phi$ fit on burn-in data). |
| `frequency` | — | `daily` | `daily` or `weekly` for factor return observations. |
| `robust` | — | `True` | Use Student-t robust Kalman variant. |
| `df` | $\nu$ | 3.0 | Degrees of freedom for robust variant. Lower = heavier tails. |
| `macro_cols` | — | `DEFAULT_MACRO_COLS` | Which FRED columns to use as macro state. The default is the pinned 30-column whitelist in `pipeline/returns/macro_cols.py`, not "whatever is in the frame": a macro series added for the risk side (the Cboe implied-vol block, say) is ignored unless named here. |
| `macro_resample` | — | `W-FRI` | Resample frequency for macro alignment. |
| `refit_freq` | — | 26 | Refit $\Phi$ (and $a$) every $n$ steps. 0 = only at burn-in. |
| `phi_window` | — | None (full) | Fit $\Phi$ on last $n$ weeks only. None = full training window. |
| `phi_decay` | $\lambda$ | None | Exponential decay rate for observation weighting. Half-life = $\ln 2 / \lambda$ weeks. |
| `l1_ratio` | — | 1.0 | 1.0 = pure Lasso, 0.0 = pure Ridge, in between = elastic net. |

---

## Relationship to Other Estimators

The estimators below were the macro Kalman's relatives until they were scored and removed on
2026-09-25 (`docs/decisions.md`); the comparison is kept because it says what the macro term adds.

| Estimator | State | Driving term | Complexity |
| --- | --- | --- | --- |
| `factor_kalman` (removed) | $\mu_f$ | None (pure AR) | Simplest |
| `robust_kalman` (removed) | $\mu_f$ | None (pure AR, Student-t) | + robustness |
| **`macro_kalman`** | $\mu_f$ | $\Phi \, z_t$ (macro) | + exogenous signal |
| `dual_kalman` (removed) | $(\mu_f, C)$ | None (AR on both) | + time-varying loadings |
| `l1_adaptive` (removed) | correction to $\mu$ | macro innovation $e_t$ | + adaptive control |

The macro Kalman is structurally simpler than the L1 adaptive controller: instead of a separate correction loop on top of a base estimator, the macro signal is integrated directly into the state dynamics. There is no adaptation gain, no low-pass filter, and no projection bound — the Kalman gain handles the signal/noise tradeoff automatically via $P_t$ and $S_t$.

---

## Empirical Results

### Fixed universe (early experiments)

Results with `fit_a=True`, `lasso_alpha=0.01`, daily frequency, robust Student-t ($\nu = 3$), no turnover constraint, `max_position=0.03`, fixed ~87-ticker universe:

| Configuration | Ann. Return | Ann. Vol | Sharpe | Max DD |
| --- | --- | --- | --- | --- |
| Macro Kalman, $a$ fitted, RA=3 | 17.01% | 18.50% | 0.920 | -48.58% |
| Macro Kalman, $a = 0$, RA=3 | 16.59% | 18.54% | 0.895 | -48.61% |
| Macro Kalman, $a = 0.5$, RA=3 | 17.84% | 20.16% | 0.885 | -55.94% |
| Macro Kalman, $a = 0.99$, RA=3 | 16.84% | 22.43% | 0.751 | -61.85% |
| Baseline (robust Kalman), RA=3 | 14.05% | 19.77% | 0.711 | -57.45% |
| EW Benchmark | 16.57% | 19.91% | 0.832 | -53.67% |

### Dynamic universe with short-window adaptive $\Phi$

Results with dynamic S&P 500 universe (332–496 active tickers per step, mean 434), `fit_a=True`, `lasso_alpha=0.01`, daily frequency, robust Student-t ($\nu = 3$), `max_position=0.03`, RA=2:

| Configuration | Ann. Return | Ann. Vol | Sharpe | Max DD |
| --- | --- | --- | --- | --- |
| Full window (no short-window) | 12.31% | 23.29% | 0.529 | -50.73% |
| $W = 26$, $\lambda_d = 0.03$, refit every 4 | **19.03%** | **22.05%** | **0.863** | -42.34% |
| EW Benchmark | 14.31% | 17.68% | 0.810 | -35.96% |

Key findings:

- **Short-window $\Phi$ is critical** — moving from full-window to $W = 26$ with decay $\lambda_d = 0.03$ raises Sharpe from 0.529 to 0.863 (+63%).
- **Full-window $\Phi$ causes frozen portfolios** — when $\Phi$ averages over the entire training history, the macro→factor mapping is effectively static. 83% of rebalance steps had zero turnover, and top-20 holdings had Jaccard similarity of 0.94 across consecutive steps.
- **Short-window $\Phi$ captures regime shifts** — with $W = 26$ and exponential decay (half-life $\approx 23$ weeks), the macro→factor mapping adapts to local market conditions. All steps have nonzero turnover, mean turnover 0.30.
- **Dynamic universe matters** — expanding from ~87 fixed tickers to 332–496 active S&P 500 members provides broader diversification and captures index composition changes.
- **The macro signal adds real value** — the champion (Sharpe 0.863) beats the equal-weight benchmark (0.810) by 0.053.

---

## Implementation

- Macro Kalman estimator: [`pipeline/returns/macro_kalman.py`](../pipeline/returns/macro_kalman.py)
- Numba JIT cores: `_macro_kalman_core`, `_macro_robust_kalman_core` (same file)
- Lasso fitting: `_fit_phi_lasso` (same file)
- Mu diagnostics: [`scripts/dump_mu_diag.py`](../scripts/dump_mu_diag.py)
- Experiment specs: [`specs/macro_kalman_*.yaml`](../specs/)
