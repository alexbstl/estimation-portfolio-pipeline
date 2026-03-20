# Factor Model Portfolio Pipeline

A quantitative portfolio construction pipeline for S&P 500 equities. Implements PCA-based factor models with pluggable exposure estimation (Kalman, OLS, raw PCA), GARCH/GJR-GARCH volatility, pluggable return estimation (Black-Litterman, Kalman, dual EKF, Luenberger, robust dual EKF), constrained mean-variance optimization with transaction cost penalties, and a walk-forward out-of-sample backtest engine.

---

## Quick Start

```bash
# Run all strategies (downloads data on first run, ~5-10 min)
python run_comparison.py

# Force re-run with different risk aversion
python run_comparison.py --force-backtest --risk-aversion 5.0

# Use a custom config
python run_comparison.py --config configs/my_strategies.yaml

# Analyze results
jupyter notebook compare_strategies.ipynb
```

All outputs (data, factors, filtered states, weights, plots) are saved to `./output/`. Strategy comparison results go to `output/backtest_compare/`. See [Strategy Comparison](#strategy-comparison) for the config-driven runner and `compare_strategies.ipynb` for analysis/plotting.

---

## Setup

```bash
./setup.sh                    # creates .venv, installs from requirements.txt
source .venv/bin/activate
```

- **Python**: 3.13 (3.11+ should work)
- **Key packages**: `cvxpy`, `clarabel`, `arch`, `scipy`, `joblib`, `yfinance`, `numba`
- **Solver**: CLARABEL (primary), SCS (fallback)

**Note**: PiHole blocks `fc.yahoo.com` — whitelist required for yfinance data downloads.

---

## Pipeline Architecture

```
Data Collection --> Factor Construction --> Filtering --> Portfolio --> Backtest
     |                     |                    |             |            |
  yfinance            PCA + Sector       GARCH/GJR-GARCH  mu_source     Walk-Forward
  FRED macro          JSE shrinkage       Kalman filter   cvxpy opt    Re-estimation
                                          Macro F_t var   tc_penalty   OOS metrics
```

### Pipeline API

```python
from pipeline import PipelineConfig, run_pipeline

config = PipelineConfig(...)
result = run_pipeline(config, output_dir="./output", skip_data_collection=True)

# Access results
result["portfolio"]["metrics"]   # in-sample performance
result["backtest"]["metrics"]    # OOS walk-forward performance
```

Data staleness check: when `skip_data_collection=True`, cached data older than `max_data_age_days` (default 7) is automatically re-downloaded.

---

## Pipeline Stages

### 1. Data Collection (`pipeline/data.py`)

- Downloads S&P 500 constituents from Wikipedia (503 tickers with GICS sector/industry)
- **Historical constituents**: point-in-time S&P 500 membership from two sources, merged automatically:
  - [hanshof/sp500_constituents](https://github.com/hanshof/sp500_constituents) — daily snapshots from 1996, downsampled to weekly
  - [riazarbi/sp500-scraper](https://github.com/riazarbi/sp500-scraper) — iShares IVV monthly holdings, fills gap to present
- Daily prices via yfinance (auto_adjust=True), start date configurable (default 2010-01-01)
- Computes daily and weekly (W-FRI) returns
- Macro data from FRED: treasury yields (DGS10, DGS2), breakeven inflation (T10YIE), CPI, VIX, WTI oil, OVX
- Universe filter: minimum history (default 156 weeks / 3 years), maximum missing data (default 20%) -> ~450-470 tickers

### 2. Factor Construction (`pipeline/factors.py`)

- **Sector factors**: equal-weighted mean return per 11 GICS sectors
- **PCA factors**: with optional JSE eigenvector shrinkage (Goldberg-Kercheval 2023)
  - Selection modes: `"fixed"` (k=10), `"variance"` (cumulative variance >= threshold), `"both"`
- **Macro factors**: FRED series resampled to W-FRI, first-differenced

### 3. Filtering (`pipeline/filtering.py`)

- **GARCH / GJR-GARCH**: per-asset conditional variance via `arch` library, parallel fitting with joblib. `GarchConfig(o=0)` = standard GARCH(1,1); `o=1` = GJR-GARCH(1,1,1) with leverage term `gamma * eps^2 * I[eps<0]`; `o=2` = GJR with two asymmetric lags.
- **Exposure estimation**: pluggable B_t via `exposure_method` — Kalman filter (default, numba JIT `@njit`), OLS regression, or raw PCA loadings
- **Macro-conditioned factor variance**: linear regression of rolling PC variances on macro diffs, producing time-varying F_t (not Hoff-Niu EM — see notes)

### 4. Covariance Estimation (`pipeline/covariance.py`)

Pluggable covariance estimation via `CovarianceEstimator` ABC. All estimators produce `CovEstimate(B, F, D_diag)` at each rebalance, combining into:

```
Sigma_t = B_t F_t B_t' + diag(D_diag)
```

**Current implementation**: `FactorModelEstimator` (`covariance_method="pca_kalman"`) — PCA factors + Kalman-filtered loadings + GARCH idiosyncratic variance + optional macro-conditioned F_t. Alternative estimators implement the `CovarianceEstimator` ABC and register under a different `covariance_method` string (see `EXTENDING.md`).

The estimator also produces optional return estimates for each `mu_source`:
- `mu_factor`: Kalman-filtered expected factor returns
- `mu_factor_robust`: Robust Student-t Kalman expected factor returns
- `mu_asset`: Luenberger observer (fixed-gain state-space update)
- `mu_asset_dk`: Dual Kalman EKF (augmented state)
- `mu_asset_robust_dk`: Robust dual Kalman EKF (Student-t VB gain scaling)

### 5. Portfolio Construction (`pipeline/portfolio.py`)

- **Return estimation** (`mu_source`): pluggable expected return signal (see [Return Estimation](#return-estimation))
- **Optimization**: constrained mean-variance via parametric cvxpy (CLARABEL solver), risk aversion as `cp.Parameter` for dynamic RA
- **Transaction cost penalty**: optional L1 penalty `tc_penalty * ||w - w_prev||_1` in the objective
- **Tax-aware sell penalty**: positions held < `holding_threshold_weeks` (default 52w) incur `tc_penalty * tax_multiplier` on sells; mature positions pay base `tc_penalty` only
- **Dynamic risk aversion**: VIX-conditioned RA via power law `RA_t = base_ra * clamp((VIX_t / VIX_median)^gamma, floor, cap)` where VIX_median is the rolling in-sample median
- **LQR smoothing** (optional): dynamic trade smoothing via discrete algebraic Riccati equation (DARE). Off by default (`smooth_oos=False`); enable for regime-switching experiments where `lqr_lambda > 0` adds a risk-aversion term.
- **Risk metrics**: Sharpe, max drawdown, historical/Cornish-Fisher/Student-t/FHS VaR and ES, turnover, short-term holding stats

### 6. Walk-Forward Backtest (`pipeline/backtest.py`)

At each rebalance date, the backtest re-estimates everything from scratch on the training window:
1. PCA (with JSE shrinkage) on rolling/expanding window
2. GARCH refit (periodic, every `garch_refit_freq` steps)
3. Exposure estimation on training window (Kalman / OLS / raw PCA)
4. Factor model covariance reconstruction
5. Return estimation (BL / Kalman / dual Kalman / Luenberger / robust variants)
6. Constrained optimization with optional transaction cost penalty
7. LQR smoothing on the full OOS weight sequence (optional, off by default)

---

## Return Estimation

The `mu_source` parameter controls how expected returns are computed:

| `mu_source` | Method | Description |
|-------------|--------|-------------|
| `"bl"` | Black-Litterman | Implied equilibrium returns: `mu = lambda_ra * Sigma @ w_eq`. For minvar equilibrium, this is degenerate (constant across assets). |
| `"risk_only"` | Zero returns | `mu = 0`. Pure risk minimization — the optimizer only minimizes portfolio variance. |
| `"factor_kalman"` | Factor return Kalman | State-space model: latent expected factor returns evolve as AR(1), observed factor returns are noisy. `mu = B_t @ mu_factor_t`. |
| `"robust_kalman"` | Robust Student-t Kalman | Same state-space model as factor_kalman, but the Kalman gain is scaled by `nu_t = (df+K)/(df+z^2)` to downweight outlier observations. |
| `"luenberger"` | Luenberger observer | Fixed-gain state-space observer on factor returns projected to asset space. Effectively a momentum signal (L=0.3, a=1.0 random walk). |
| `"dual_kalman"` | Dual EKF | Augmented state `[mu_t; vec(C_t)]` jointly estimates expected factor returns AND the observation matrix via Extended Kalman Filter. `mu = B_t @ C_t @ mu_t`. |
| `"robust_dual_kalman"` | Robust Dual EKF | Dual EKF with Student-t VB gain scaling. Combines Riccati uncertainty tracking with outlier-robust measurement updates. |

### Factor Return Kalman Filter

State-space model for expected factor returns (`mu_source="factor_kalman"`):

```
State:    mu_{t+1} = a * mu_t + eta_t,   eta_t ~ N(0, Q),  Q = q_scale * I_K
Observed: f_t      = mu_t + eps_t,        eps_t ~ N(0, R),  R = diag(sigma^2_{f,1}, ..., sigma^2_{f,K})
```

- `mu_t` (K x 1) — latent expected factor return (state)
- `a` — scalar persistence (`a_diag`; 1.0 = random walk, <1 = mean-reverting)
- `eta_t` — process noise; `Q = q_scale * I_K` controls how fast expected returns drift
- `eps_t` — observation noise; `R` is the factor variance diagonal from GARCH
- Gain `K_t = P_pred @ inv(P_pred + R)` — optimal Gaussian gain, adapts to signal-to-noise ratio

The robust variant (`robust_kalman`) uses the same model but scales the gain by `nu_t = (df + K) / (df + z_t^2)` where `z_t^2 = y' S^{-1} y` (Mahalanobis distance). When `z_t^2` is large (outlier week), `nu_t -> 0` and the state estimate ignores the observation.

### Dual Kalman (EKF) Details

The dual Kalman filter operates in factor space (K + K^2 dimensional state):

```
State:       z = [mu_t; vec(C_t)]
Dynamics:    mu_{t+1} = a * mu_t + eta_t,   eta_t ~ N(0, q_mu * I_K)
             C_{t+1} = C_t + xi_t,          xi_t  ~ N(0, q_C * I_{K^2})
Observation: f_t = C_t @ mu_t + eps_t,      eps_t ~ N(0, r_scale * R)     (nonlinear -> EKF)
```

where `R = diag(sigma^2_{f,1}, ..., sigma^2_{f,K})` from GARCH.

Key parameters:
- `q_mu`: process noise variance for expected returns (how fast they drift)
- `q_C`: process noise variance for observation matrix (how fast factor structure rotates)
- `a_diag`: mean reversion strength (<1 = mean-reverting, 1 = random walk)
- `r_scale`: observation noise scaling (multiplied by GARCH factor variances)

The observation matrix C starts at identity and evolves to capture rotation/scaling in how latent expected returns map to realized factor returns. Asset-level expected returns are `B_pca @ C_t @ mu_t`.

### Robust Dual Kalman

Same augmented state as dual EKF, but the innovation covariance is inflated by `1/nu_t` before computing the gain:

```
nu_t = (df + K) / (df + z_t^2)     z_t^2 = y' S^{-1} y  (Mahalanobis^2)
S_robust = H P_pred H' + R / nu_t
```

When the innovation is large (outlier week), `nu_t -> 0` and the gain shrinks — the state estimate ignores observations that look like outliers. "Doubly adaptive": Riccati uncertainty + outlier robustness.

---

## Risk Metrics

`performance_metrics()` computes:

| Metric | Method |
|--------|--------|
| Ann. Return, Ann. Vol, Sharpe | Standard annualized (freq=52 for weekly) |
| Max Drawdown | Peak-to-trough on cumulative returns |
| Hist VaR (5%) | Empirical 5th percentile of weekly returns |
| Hist ES (5%) | Mean of returns at or below VaR |
| CF VaR (5%) | Cornish-Fisher adjusted quantile (corrects for skew/kurtosis) |
| CF ES (5%) | Average CF VaR across the lower tail (numerically integrated) |
| t VaR (5%) | Parametric Student-t VaR (MLE fit of df, loc, scale) |
| t ES (5%) | Student-t Expected Shortfall |
| FHS VaR (5%) | Filtered Historical Simulation: GARCH-standardized residuals rescaled by current conditional volatility |
| FHS ES (5%) | FHS Expected Shortfall |
| Avg/Med Turnover | Mean and median weekly L1 turnover (requires weights) |
| ST Turnover % | Fraction of turnover from positions held < 52 weeks |
| ST Weight % | Fraction of portfolio weight in positions held < 52 weeks |

The Cornish-Fisher expansion adjusts the normal quantile for non-Gaussian tails:

```
z_CF = z_alpha + (z^2 - 1)*S/6 + (z^3 - 3z)*K/24 - (2z^3 - 5z)*S^2/36
```

where S = skewness, K = excess kurtosis.

---

## Configuration Reference

```python
PipelineConfig(
    data=DataConfig(
        start_date="2010-01-01",
        min_weeks=156,
        max_missing=0.20,
        use_historical_constituents=False,  # point-in-time S&P 500 membership
    ),
    factors=FactorConfig(
        n_factors=10,
        var_threshold=0.80,
        selection="both",          # "fixed", "variance", "both"
    ),
    shrinkage=ShrinkageConfig(
        jse_pc1=False,
        shrink_all_pcs=False,
        ledoit_wolf=False,
    ),
    filtering=FilterConfig(
        garch=GarchConfig(
            p=1, o=0, q=1,        # o=0: GARCH(1,1); o=1: GJR-GARCH(1,1,1)
            n_jobs=-1,
        ),
        exposure=ExposureConfig(exposure_method="kalman", q_scale=1e-4, a_diag=1.0, burn_in=104),
        macro_factor_var=MacroFactorVarConfig(
            enabled=False,         # time-varying F_t via macro regression
            n_factors=None,        # how many PCs (None=all)
            ridge_alpha=0.0,       # regularization
        ),
        covariance_method="pca_kalman",
    ),
    portfolio=PortfolioConfig(
        mu_source="bl",            # "bl", "risk_only", "factor_kalman", "robust_kalman",
                                   # "luenberger", "dual_kalman", "robust_dual_kalman"
        return_kalman=ReturnKalmanConfig(
            q_scale=1e-6,          # process noise
            a_diag=0.99,           # mean reversion
            burn_in=52,
        ),
        robust_kalman=RobustKalmanConfig(
            q_scale=1e-6,
            a_diag=0.99,
            burn_in=52,
            df=3,                  # Student-t degrees of freedom
        ),
        dual_kalman=DualKalmanConfig(
            a_diag=0.99,
            q_mu=1e-6,
            q_C=0.01,             # observation matrix evolution speed
            r_scale=1.0,
            burn_in=52,
        ),
        robust_dual_kalman=RobustDualKalmanConfig(
            a_diag=0.99,
            q_mu=1e-6,
            q_C=1e-8,
            r_scale=1.0,
            burn_in=52,
            df=3.0,                # Student-t degrees of freedom
        ),
        luenberger=LuenbergerConfig(
            observer_gain=0.3,
            a_diag=1.0,
        ),
        tau=0.05,                  # BL prior uncertainty
        lambda_ra=3.0,             # BL implied return scaling
        risk_aversion=None,        # optimizer risk penalty (defaults to lambda_ra)
        tc_penalty=0.0,            # L1 transaction cost in objective
        tax_multiplier=1.0,        # sell penalty multiplier for young positions (1.0=off)
        holding_threshold_weeks=52,  # positions held >= this get base tc_penalty only
        benchmark="equal",         # tracking benchmark: "mktcap", "equal"
        q_track=1.0,               # LQR tracking penalty
        r_trade=10.0,              # LQR trade cost
        lqr_lambda=0.0,            # LQR risk aversion (used when smooth_oos=True)
        strategies=["mktcap", "equal", "minvar"],
        constraints=ConstraintsConfig(
            long_only=True,
            dollar_neutral=False,
            max_position=0.05,
            factor_exp_limit=0.20,
            turnover_limit=0.30,
        ),
        dynamic_ra=DynamicRAConfig(
            enabled=False,
            gamma=2.0,             # power-law exponent (>1 = convex in VIX)
            cap=20.0,              # max RA multiplier
            floor=0.0,             # min RA multiplier (0.0 = no floor)
        ),
    ),
    backtest=BacktestConfig(
        strategy="mktcap",         # "mktcap", "equal", "minvar", "meanvar", "tracking"
        window_type="rolling",     # "rolling" or "expanding"
        window_weeks=260,
        rebalance_freq=1,
        garch_refit_freq=13,
        smooth_oos=False,          # LQR smoothing on OOS weights (off by default)
    ),
    save_plots=True,
    verbose=True,
)
```

---

## OOS Performance Comparison

Walk-forward backtest, mean-variance with tax-aware sell penalty (`tc_penalty=0.0002`, `tax_multiplier=2.0`), long/short (`long_only=false`, `max_position=0.03`), GJR-GARCH(1,1,1), point-in-time constituents, rolling window.

| Strategy | Sharpe | Ann. Return | Ann. Vol | Max DD | ST Wt% |
|----------|--------|-------------|----------|--------|--------|
| Robust Kalman inv 5yr daily RA15 | **1.015** | 14.33% | 14.13% | -21.99% | 12.8% |
| Robust Kalman inv 5yr | 0.931 | 15.13% | 16.26% | **-17.80%** | 11.9% |
| Robust Kalman inv 3yr daily RA15 | 0.915 | 12.56% | 13.73% | -19.83% | 10.4% |
| 3yr dynRA γ=2.0 | 0.902 | **15.82%** | 17.54% | -22.81% | **9.9%** |
| EW Benchmark | 0.898 | 15.45% | 17.21% | -23.06% | 89.7% |

Best risk-adjusted: 5yr daily RA15 (Sharpe 1.015). Best drawdown: 5yr weekly (−17.80%). Best raw return: 3yr dynRA γ=2.0 (15.82%). Lowest short-term tax exposure: 3yr dynRA (9.9% of portfolio in positions held < 1yr).

The "daily" variants estimate mu on daily factor returns (weekly PCA), rebalance weekly. The "weekly" variants estimate mu on weekly factor returns, rebalance fortnightly.

Run `python run_comparison.py --config configs/final_refinement.yaml --force-backtest` to regenerate, then `final_refinement.ipynb` for full analysis with RSP benchmark.

### Caveats

- **Survivorship bias (mitigated)**: historical constituent data from hanshof/riazarbi provides point-in-time S&P 500 membership from 1996. Non-members get `w=0` at each rebalance, and the ticker universe is built as the union of all historical + current constituents. Residual bias from delisted tickers with missing price data — compare EW benchmark against RSP ETF in `final_refinement.ipynb`.
- **Transaction costs in objective only**: `tc_penalty` penalizes turnover in the optimizer objective but costs are not deducted from OOS returns. Tax-aware sell penalty discourages short-term trades but does not model actual tax payments.
- **Market cap proxy**: latest price used instead of shares outstanding x price
- **Gross of fees and slippage**

---

## Mathematical Details

### Covariance Decomposition

```
Sigma_t = B_t F_t B_t' + D_t
```

- `B_t` (N x K) — factor exposures per asset (Kalman-filtered, OLS, or raw PCA depending on `exposure_method`)
- `F_t` (K x K) — factor return covariance (static with Ledoit-Wolf/JSE, or time-varying via macro regression)
- `D_t` (N x N diagonal) — GARCH conditional variances (idiosyncratic risk)

Positive definiteness enforced by adding `(1e-8 - min_eigenvalue) * I` when needed.

### JSE Eigenvector Shrinkage

Following Goldberg-Kercheval (2023), the leading eigenvector is shrunk toward uniform:

```
h_shrunk = m(h) * 1  +  c * (h - m(h) * 1)
c = max(0, 1 - nu^2 / s^2(h))
```

### GJR-GARCH

```
sigma^2_t = omega + alpha * eps^2_{t-1} + gamma * eps^2_{t-1} * I[eps_{t-1} < 0] + beta * sigma^2_{t-1}
```

`gamma > 0` means negative shocks increase variance more than positive shocks of equal size. Set `GarchConfig(o=1)` to enable; `o=0` is standard GARCH (gamma=0).

### cvxpy Optimization

Parametric cvxpy problems (one per strategy) avoid recompilation. Risk aversion is a `cp.Parameter` updated per-step for dynamic RA. Risk term uses Cholesky factorization:

```
max  mu' w  -  (ra_t / 2) * (||F_chol B' w||^2 + ||sqrt(D) w||^2)  -  tc * ||w - w_prev||_1
     - sell_penalty' * max(w_prev - w, 0)    [tax-aware: higher penalty for young positions]
s.t. sum(w) = 1, w >= 0, w <= max_pos, ||B'w||_inf <= factor_limit, ||w - w_prev||_1 <= turnover
```

When `dynamic_ra.enabled=true`, `ra_t = base_ra * clamp((VIX_t / VIX_median)^gamma, floor, cap)` at each step. When `tax_multiplier > 1.0`, the sell penalty vector is position-age-dependent: young positions (< `holding_threshold_weeks`) pay up to `tc_penalty * tax_multiplier`, linearly decreasing to `tc_penalty` at maturity.

### Black-Litterman (No Views)

```
pi = lambda_ra * Sigma @ w_eq
```

For minvar equilibrium, `Sigma @ w_minvar` is proportional to a constant vector, making BL degenerate (equivalent to `mu_source="risk_only"`).

### Dual Kalman EKF Jacobian

The observation `f_t = C_t @ mu_t` is bilinear in the augmented state `[mu; vec(C)]`. The EKF linearization:

```
H = [C_t | (mu_t^T kron I_K)]    (K x K(1+K))
```

State dimension: K + K^2 = 110 for K=10 factors. Full asset-level (N x K observation matrix) would require a 4520-dimensional state — the factor-space formulation keeps it tractable.

---

## Strategy Comparison

The primary entry point is `run_comparison.py`, a config-driven runner that executes all strategies defined in a YAML config file and saves results to parquet.

```bash
python run_comparison.py                                    # default config
python run_comparison.py --config configs/my_strategies.yaml
python run_comparison.py --force-backtest                   # re-run all backtests
python run_comparison.py --force-redownload                 # re-download market data
python run_comparison.py --risk-aversion 5.0                # override RA for all strategies
```

### YAML Config Format

Configs live in `configs/`. Each config has `data`, `defaults`, and `strategies` sections. Strategies inherit all defaults and override only what differs:

```yaml
defaults:
  mu_source: bl
  strategy: meanvar
  covariance_method: pca_kalman
  garch: { p: 1, o: 0, q: 1 }
  window_weeks: 260
  risk_aversion: 3.0
  constraints: { long_only: true, max_position: 0.05, turnover_limit: 0.30 }
  # ... full defaults for all estimator configs

strategies:
  BL (baseline):
    mu_source: bl

  Robust DK GJR:
    mu_source: robust_dual_kalman
    garch: { o: 1 }

  DK GJR 2yr:
    mu_source: dual_kalman
    garch: { o: 1 }
    window_weeks: 104
    dual_kalman: { q_mu: 1.0e-6, burn_in: 26 }
```

Strategy names are arbitrary strings — they become column names in the output parquets and labels in the notebook. Each strategy inherits all `defaults` and can override any parameter. Deep merge is recursive (nested dicts merge field-by-field).

### Available Parameters

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| **Top-level** | | | |
| `output_subdir` | string | | Subdirectory name under `output/backtest_compare/` |
| **Data** | | | |
| `data.start_date` | string | `2010-01-01` | Earliest date for price download |
| `data.use_historical_constituents` | bool | `false` | Use point-in-time S&P 500 membership |
| `data.min_price` | float | `1.0` | Minimum stock price filter |
| `data.max_weekly_return` | float | `1.0` | Clip weekly returns to ±this value (penny stock filter) |
| `data.min_weeks` | int | `156` | Minimum weeks of data required per ticker |
| `data.max_missing` | float | `0.20` | Max fraction of missing data per ticker |
| **Return estimation** | | | |
| `mu_source` | string | `bl` | `bl`, `risk_only`, `factor_kalman`, `robust_kalman`, `luenberger`, `dual_kalman`, `robust_dual_kalman` |
| `strategy` | string | `meanvar` | `meanvar`, `minvar`, `equal`, `tracking` |
| **Covariance** | | | |
| `covariance_method` | string | `pca_kalman` | Covariance estimator (extensible via ABC) |
| `n_factors` | int | `10` | Number of PCA factors |
| `var_threshold` | float | `0.80` | Cumulative variance threshold for factor selection |
| `factor_selection` | string | `both` | `fixed`, `variance`, `both` |
| `shrinkage` | dict | | `{jse_pc1, shrink_all_pcs, ledoit_wolf, lw_alpha}` |
| **GARCH** | | | |
| `garch` | dict | | `{p, o, q}` — `o=0`: GARCH, `o=1`: GJR-GARCH |
| **Exposure estimation (B_t)** | | | |
| `exposure.exposure_method` | string | `kalman` | `kalman` (per-asset Kalman filter), `ols` (OLS regression), `pca_raw` (raw PCA loadings) |
| `exposure` | dict | | `{exposure_method, q_scale, a_diag, burn_in}` — q_scale/a_diag/burn_in only used when `exposure_method=kalman` |
| **Window geometry** | | | |
| `window_type` | string | `rolling` | `rolling`, `expanding` |
| `window_weeks` | int | `260` | Training window size (5yr=260, 3yr=156, 2yr=104) |
| `rebalance_freq` | int | `1` | Weeks between rebalances (1=weekly, 2=fortnightly) |
| `garch_refit_freq` | int | `13` | Steps between GARCH refits |
| `smooth_oos` | bool | `false` | Apply LQR smoothing to OOS weights |
| **Optimization** | | | |
| `risk_aversion` | float | `3.0` | Mean-variance risk penalty |
| `tc_penalty` | float | `0.0` | L1 transaction cost in objective |
| `tax_multiplier` | float | `1.0` | Sell penalty multiplier for positions held < `holding_threshold_weeks` (1.0=off, 2.0=2x cost) |
| `holding_threshold_weeks` | int | `52` | Positions held >= this use base `tc_penalty` only |
| `lambda_ra` | float | `3.0` | BL implied return scaling |
| `tau` | float | `0.05` | BL prior uncertainty |
| `benchmark` | string | `equal` | Tracking benchmark: `mktcap`, `equal` |
| `lqr_lambda` | float | `0.0` | LQR risk aversion (0=off) |
| `q_track` | float | `1.0` | LQR tracking penalty |
| `r_trade` | float | `10.0` | LQR trade cost |
| **Dynamic Risk Aversion** | | | |
| `dynamic_ra.enabled` | bool | `false` | Enable VIX-conditioned risk aversion |
| `dynamic_ra.gamma` | float | `2.0` | Power-law exponent (>1 = convex in VIX) |
| `dynamic_ra.cap` | float | `20.0` | Max RA multiplier |
| `dynamic_ra.floor` | float | `0.0` | Min RA multiplier (0.0 = no floor, allows sub-base RA in calm markets) |
| **Constraints** | | | |
| `constraints.long_only` | bool | `true` | Long-only constraint |
| `constraints.dollar_neutral` | bool | `false` | Dollar-neutral (weights sum to 0) |
| `constraints.max_position` | float | `0.05` | Maximum absolute weight per asset |
| `constraints.factor_exp_limit` | float | `0.20` | Maximum factor exposure |
| `constraints.turnover_limit` | float | `0.30` | Maximum L1 turnover per rebalance |
| **Return estimator configs** | | | |
| `return_kalman` | dict | | `{q_scale, a_diag, burn_in, mu_freq}` |
| `robust_kalman` | dict | | `{q_scale, a_diag, burn_in, df, mu_freq}` |
| `luenberger` | dict | | `{observer_gain, a_diag}` |
| `dual_kalman` | dict | | `{a_diag, q_mu, q_C, r_scale, burn_in, mu_freq}` |
| `robust_dual_kalman` | dict | | `{a_diag, q_mu, q_C, r_scale, burn_in, df, mu_freq}` |
| `macro_factor_var` | dict | | `{enabled, n_factors, ridge_alpha}` |

`mu_freq` controls whether the Kalman filter estimates on daily or weekly factor returns (`"weekly"` default, `"daily"` for intra-week signal). Daily mu still produces weekly portfolio returns — only the estimation frequency changes.

See `configs/default_comparison.yaml` for a full example with 19 strategies.

### Outputs

Results are saved to `output/backtest_compare/<output_subdir>/`:

- `all_oos_returns.parquet` — weekly OOS returns for all strategies
- `metrics.parquet` — performance metrics table
- `timings.parquet` — per-strategy wall-clock times
- `params.parquet` — resolved parameters per strategy
- Per-strategy subdirectories with:
  - `oos_weights.parquet` — portfolio weights at each rebalance date
  - `oos_returns.parquet` — weekly portfolio returns
  - `holding_stats.parquet` — per-step ST Turnover Frac and ST Weight Frac
  - `params.parquet` — resolved parameters for this strategy

### GARCH Cache

When running multiple strategies, GARCH fits are cached and shared across strategies with matching GARCH parameters and window geometry. This typically gives ~3-4x speedup (e.g., 19 strategies with 3 distinct GARCH configs only fit GARCH 3 times).

### Analysis Notebook

`compare_strategies.ipynb` loads pre-computed parquets and displays performance metrics, cumulative returns, and drawdowns. It also downloads the RSP ETF (point-in-time equal-weight S&P 500) to estimate survivorship bias. The notebook contains no backtest logic — it is a pure analysis/plotting layer.

`survivorship_bias.ipynb` compares our synthetic EW benchmark against the RSP ETF to quantify the survivorship bias in our backtest.

### Single-Strategy Run Scripts

Individual run scripts are available for running a single strategy configuration:

| Script | mu_source | Key Features |
| ------ | --------- | ------------ |
| `run_bl_minvar.py` | bl | Baseline, downloads data |
| `run_bl_minvar_lqr.py` | bl | Tuned LQR (q_track=5, r_trade=3, smooth_oos=True) |
| `run_bl_meanvar_lqr.py` | bl | Decoupled risk_aversion=5.0, lqr_lambda=2.0 |
| `run_bl_minvar_macrovar.py` | bl | Macro factor variance enabled |
| `run_bl_minvar_tc.py` | bl | Tracking strategy + tc_penalty |
| `run_factor_kalman.py` | factor_kalman | Factor-return Kalman filter for mu |
| `run_robust_kalman.py` | robust_kalman | Student-t robust Kalman (df=3) |
| `run_luenberger.py` | luenberger | Luenberger observer (EMA on per-asset returns) |
| `run_dual_kalman.py` | dual_kalman | Dual EKF (q_C=0.01) |
| `run_gjr_garch.py` | bl | GJR-GARCH(1,1,1) volatility model |

### Usage

```bash
# Config-driven comparison (recommended)
python run_comparison.py --force-backtest

# Single strategy with live progress
python -u run_dual_kalman.py
```

---

## Output Structure

```
output/
├── config.json                    # full PipelineConfig (single-strategy runs)
├── data/
│   ├── constituents.parquet
│   ├── prices.parquet
│   ├── returns_daily.parquet
│   ├── returns_weekly.parquet
│   └── macro.parquet
├── factors/
│   ├── pca_factors_fixed.parquet
│   ├── pca_loadings.parquet
│   └── *.png
├── filtered/
│   ├── filtered_exposures.npy     # (T x N x K)
│   ├── filtered_variances.npy
│   ├── garch_variance_weekly.parquet
│   ├── macro_factor_var_betas.parquet
│   └── *.png
├── portfolio/
│   ├── weights_<strategy>.parquet
│   ├── backtest_returns.parquet
│   └── *.png
├── backtest/                      # single-strategy run output
│   ├── oos_weights.parquet
│   ├── oos_weights_smoothed.parquet  # only when smooth_oos=True
│   ├── oos_returns.parquet
│   └── *.png
└── backtest_compare/              # run_comparison.py output
    ├── all_oos_returns.parquet     # weekly OOS returns, all strategies
    ├── metrics.parquet            # performance metrics table
    ├── timings.parquet            # per-strategy wall-clock times
    └── <Strategy_Name>/
        └── backtest/
            ├── oos_weights.parquet
            ├── oos_returns.parquet
            └── holding_stats.parquet  # per-step ST turnover/weight fractions
```

---

## Key Design Decisions

- **Pluggable covariance estimation**: `CovarianceEstimator` ABC produces `CovEstimate(B, F, D_diag)` — extensible to Fama-French, Hoff-Niu EM, etc.
- **Parametric cvxpy**: one problem structure per strategy, update parameters weekly via `cp.Parameter`
- **Numba JIT Kalman**: `@njit(cache=True)` on the Kalman inner loop (~100x speedup)
- **Periodic GARCH refit**: every 13 steps (quarterly) instead of weekly (>3x speedup)
- **Transaction cost penalty**: L1 penalty in the objective for trade smoothing
- **LQR smoothing optional**: off by default (`smooth_oos=False`); available for regime-switching experiments
- **Data staleness check**: cached data older than 7 days is automatically re-downloaded
- **Cornish-Fisher risk metrics**: non-Gaussian VaR/ES without Monte Carlo

---

## Known Limitations / Future Work

### Data

- [x] **Point-in-time constituent data** — historical S&P 500 membership from hanshof (1996, daily) + riazarbi (2006, monthly), merged with automatic gap-filling. Non-members masked to `w=0` at each rebalance.
- [ ] Shares outstanding for true market cap weights (currently proxied by latest price)

### Covariance / Factor Model

- [ ] **PCA frequency as configurable parameter** — currently PCA runs on weekly returns (`_fit_pca_window`); daily data is only used for GARCH. Running PCA on daily returns would allow much shorter lookback windows (~63 days vs 260 weeks), making the estimator more adaptive to regime changes. Tradeoff: daily PCA extracts noisier factors and would need stronger shrinkage or fewer factors. Expose as `pca_frequency: Literal["weekly", "daily"] = "weekly"` in `FilterConfig`.
- [ ] Proper Hoff-Niu EM for matrix-variate covariance regression
- [ ] Fama-French factor model with lagged terms as alternative estimator
- [ ] Full N-asset dual Kalman (currently factor-space K x K only)

### Optimization / Risk

- [ ] Robust/stochastic optimization (CVaR objective)
- [x] Filtered Historical Simulation for conditional VaR/ES — implemented in `performance_metrics()` via GARCH-standardized residuals
- [x] Dynamic risk aversion — VIX-conditioned RA via power law `RA_t = base_ra * (VIX_t/VIX_med)^gamma`
- [ ] Regime-switching LQR — modulate `lqr_lambda` by volatility regime so LQR adds risk aversion in high-vol periods (`smooth_oos=True`, `lqr_lambda > 0`). Currently LQR with `lqr_lambda=0` is just a turnover smoother that adds lag.

### Survivorship Bias

Largely mitigated via historical constituent data. The pipeline downloads point-in-time S&P 500 membership snapshots from two open-source repositories:

- **hanshof/sp500_constituents**: daily membership from 1996-01-02, downsampled to weekly
- **riazarbi/sp500-scraper**: iShares IVV monthly holdings from 2006, used to fill recent gaps

At each rebalance, non-members are masked to `w=0` via `get_constituent_mask()`. The ticker universe is the union of all historical + current constituents, so delisted companies are included in the price download (subject to yfinance availability).

**Residual bias**: some delisted tickers may have incomplete price histories in yfinance, and the hanshof data trails present by several months (filled by riazarbi). Compare the EW benchmark against RSP ETF in the analysis notebooks to estimate remaining bias.

---

## References

### Factor Model & Covariance Estimation

- **Connor, G. & Korajczyk, R.** (1986). "Performance measurement with the arbitrage pricing theory: A new framework for analysis." *Journal of Financial Economics*, 15(3), 373–394. — Asymptotic PCA for factor extraction from asset returns.
- **Bai, J. & Ng, S.** (2002). "Determining the number of factors in approximate factor models." *Econometrica*, 70(1), 191–221. — Information criteria for selecting the number of PCA factors.
- **Fan, J., Fan, Y. & Lv, J.** (2008). "High dimensional covariance matrix estimation using a factor model." *Journal of Econometrics*, 147(1), 186–197. — Factor model covariance estimation (Σ = BFBᵀ + D) for high-dimensional portfolios.
- **Goldberg, L. & Kercheval, A.** (2023). "James-Stein for the leading eigenvector." *PNAS*, 120(2). — JSE shrinkage of the leading PCA eigenvector toward uniform, reducing estimation error in the market factor.
- **Menchero, J., Orr, D. & Wang, J.** (2011). "The Barra US Equity Model (USE4)." MSCI Barra Research Notes. — Industry-standard factor model risk methodology.

### Robust Kalman Filtering

- **Roth, M., Özkan, E. & Gustafsson, F.** (2013). "A Student's t filter for heavy tailed process and measurement noise." *IEEE ICASSP*, 5770–5774. — Single variational Bayes iteration for Student-t Kalman filtering. Our `_robust_kalman_core` implements this: gain scaling by ν_t = (df + K) / (df + z_t²).
- **Agamennoni, G., Nieto, J. & Nebot, E.** (2012). "Approximate inference in state-space models with heavy-tailed noise." *IEEE Transactions on Signal Processing*, 60(10), 5024–5037. — Extended treatment of approximate nonlinear filtering with Student-t noise.

### GARCH / GJR-GARCH

- **Bollerslev, T.** (1986). "Generalized autoregressive conditional heteroskedasticity." *Journal of Econometrics*, 31(3), 307–327. — GARCH(p,q) model.
- **Glosten, L., Jagannathan, R. & Runkle, D.** (1993). "On the relation between the expected value and the volatility of the nominal excess return on stocks." *Journal of Finance*, 48(5), 1779–1801. — GJR-GARCH with asymmetric leverage term γ·ε²·I[ε<0].

### Portfolio Optimization

- **Black, F. & Litterman, R.** (1992). "Global portfolio optimization." *Financial Analysts Journal*, 48(5), 28–43. — Bayesian prior on expected returns from equilibrium.
- **Jagannathan, R. & Ma, T.** (2003). "Risk reduction in large portfolios: Why imposing the wrong constraints helps." *Journal of Finance*, 58(4), 1651–1683. — Long-only constraint as implicit covariance shrinkage.
- **DeMiguel, V., Garlappi, L. & Uppal, R.** (2009). "Optimal versus naive diversification: How inefficient is the 1/N portfolio?" *Review of Financial Studies*, 22(5), 1915–1953. — Equal-weight benchmarking and estimation error in mean-variance.

### Risk Measurement

- **Cornish, E. & Fisher, R.** (1938). "Moments and cumulants in the specification of distributions." *Revue de l'Institut International de Statistique*, 5, 307–320. — Cornish-Fisher expansion for non-Gaussian quantiles.
- **Barone-Adesi, G., Giannopoulos, K. & Vosper, L.** (1999). "VaR without correlations for portfolios of derivative securities." *Journal of Futures Markets*, 19(5), 583–602. — Filtered Historical Simulation: GARCH-standardized residuals rescaled by current conditional volatility for conditional VaR/ES.
