# Factor Model Portfolio Pipeline

A quantitative portfolio construction pipeline for S&P 500 equities. Implements PCA-based factor models with Kalman-filtered time-varying exposures, GARCH volatility, pluggable return estimation (Black-Litterman, Kalman, dual EKF), constrained mean-variance optimization with transaction cost penalties, and a walk-forward out-of-sample backtest engine.

---

## Quick Start

```bash
conda activate factor_model_geometry

# First run — downloads data
python run_bl_minvar.py

# Subsequent runs — reuse cached data
python run_dual_kalman.py
```

All outputs (data, factors, filtered states, weights, plots) are saved to `./output/`. See [Run Scripts](#run-scripts) for experiment configurations.

---

## Setup

```bash
# Option 1: pip + pyenv (recommended for new machines)
./setup.sh                    # creates .venv, installs from requirements.txt
source .venv/bin/activate

# Option 2: existing conda env
conda activate factor_model_geometry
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
  yfinance            PCA + Sector         GARCH(1,1)    mu_source     Walk-Forward
  FRED macro          JSE shrinkage       Kalman filter   cvxpy opt    Re-estimation
                                          Macro F_t var   LQR (opt)    OOS metrics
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

---

## Pipeline Stages

### 1. Data Collection (`pipeline/data.py`)

- Downloads S&P 500 constituents from Wikipedia (503 tickers with GICS sector/industry)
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

- **GARCH(1,1)**: per-asset conditional variance via `arch` library, parallel fitting with joblib
- **Kalman filter**: time-varying factor exposures per asset, numba JIT-compiled (`@njit`) for ~100x speedup
- **Macro-conditioned factor variance**: linear regression of rolling PC variances on macro diffs, producing time-varying F_t (not Hoff-Niu EM — see notes)

### 4. Covariance Estimation (`pipeline/covariance.py`)

Pluggable covariance estimation via `CovarianceEstimator` ABC. All estimators produce `CovEstimate(B, F, D_diag)` at each rebalance, combining into:

```
Sigma_t = B_t F_t B_t' + diag(D_diag)
```

**Current implementation**: `FactorModelEstimator` (`covariance_method="pca_kalman"`) — PCA factors + Kalman-filtered loadings + GARCH idiosyncratic variance + optional macro-conditioned F_t. Alternative estimators implement the `CovarianceEstimator` ABC and register under a different `covariance_method` string (see `EXTENDING.md`).

The estimator also produces optional return estimates for each `mu_source`:
- `mu_factor`: Kalman-filtered expected factor returns
- `mu_asset`: Luenberger observer + t_3 draws
- `mu_asset_dk`: Dual Kalman EKF (augmented state)

### 5. Portfolio Construction (`pipeline/portfolio.py`)

- **Return estimation** (`mu_source`): pluggable expected return signal (see [Return Estimation](#return-estimation))
- **Optimization**: constrained mean-variance via parametric cvxpy (CLARABEL solver)
- **Transaction cost penalty**: optional L1 penalty `tc_penalty * ||w - w_prev||_1` in the objective
- **LQR rebalancing**: legacy dynamic trade smoothing via discrete algebraic Riccati equation (DARE)
- **Risk metrics**: Sharpe, max drawdown, historical VaR/ES, Cornish-Fisher VaR/ES

### 6. Walk-Forward Backtest (`pipeline/backtest.py`)

At each rebalance date, the backtest re-estimates everything from scratch on the training window:
1. PCA (with JSE shrinkage) on rolling/expanding window
2. GARCH refit (periodic, every `garch_refit_freq` steps)
3. Kalman filter on training window
4. Factor model covariance reconstruction
5. Return estimation (BL / Kalman / dual Kalman / Luenberger)
6. Constrained optimization with optional transaction cost penalty
7. LQR smoothing on the full OOS weight sequence (optional)

---

## Return Estimation

The `mu_source` parameter controls how expected returns are computed:

| `mu_source` | Method | Description |
|-------------|--------|-------------|
| `"bl"` | Black-Litterman | Implied equilibrium returns: `mu = lambda_ra * Sigma @ w_eq`. For minvar equilibrium, this is degenerate (constant across assets). |
| `"risk_only"` | Zero returns | `mu = 0`. Pure risk minimization — the optimizer only minimizes portfolio variance. |
| `"factor_kalman"` | Factor return Kalman | State-space model: latent expected factor returns evolve as AR(1), observed factor returns are noisy. `mu = B_t @ mu_factor_t`. |
| `"luenberger_t3"` | Luenberger observer | Deterministic observer (EMA) on per-asset returns + Student-t(3) Monte Carlo draws with GARCH variance. Effectively a momentum signal. |
| `"dual_kalman"` | Dual EKF | Augmented state `[mu_t; vec(C_t)]` jointly estimates expected factor returns AND the observation matrix via Extended Kalman Filter. `mu = B_t @ C_t @ mu_t`. |

### Dual Kalman (EKF) Details

The dual Kalman filter operates in factor space (K + K^2 dimensional state):

```
State:       z = [mu_t; vec(C_t)]
Dynamics:    mu_{t+1} = a * mu_t + eta      (AR(1), mean-reverting)
             C_{t+1} = C_t + xi             (random walk)
Observation: f_t = C_t @ mu_t + eps          (nonlinear -> EKF)
```

Key parameters:
- `q_mu`: process noise for expected returns (how fast they change)
- `q_C`: process noise for observation matrix (how fast factor structure rotates)
- `a_diag`: mean reversion strength (<1 = mean-reverting, 1 = random walk)
- `r_scale`: observation noise scaling (multiplied by factor variance)

The observation matrix C starts at identity and evolves to capture rotation/scaling in how latent expected returns map to realized factor returns. Asset-level expected returns are `B_pca @ C_t @ mu_t`.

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
    ),
    factors=FactorConfig(
        n_factors=10,
        var_threshold=0.80,
        selection="both",          # "fixed", "variance", "both"
    ),
    shrinkage=ShrinkageConfig(
        jse_pc1=True,
        shrink_all_pcs=False,
        ledoit_wolf=False,
    ),
    filtering=FilterConfig(
        garch=GarchConfig(p=1, q=1, n_jobs=-1),
        kalman=KalmanConfig(q_scale=1e-4, a_diag=1.0, burn_in=104),
        macro_factor_var=MacroFactorVarConfig(
            enabled=False,         # time-varying F_t via macro regression
            n_factors=None,        # how many PCs (None=all)
            ridge_alpha=0.0,       # regularization
        ),
        covariance_method="pca_kalman",
    ),
    portfolio=PortfolioConfig(
        mu_source="bl",            # "bl", "risk_only", "factor_kalman", "luenberger_t3", "dual_kalman"
        return_kalman=ReturnKalmanConfig(
            q_scale=1e-6,          # process noise
            a_diag=0.99,           # mean reversion
            burn_in=52,
        ),
        dual_kalman=DualKalmanConfig(
            a_diag=0.99,
            q_mu=1e-6,
            q_C=0.01,             # observation matrix evolution speed
            r_scale=1.0,
            burn_in=52,
        ),
        luenberger_t3=LuenbergerT3Config(
            observer_gain=0.3,
            df=3,
            n_draws=100,
            seed=42,
        ),
        tau=0.05,                  # BL prior uncertainty
        lambda_ra=3.0,             # BL implied return scaling
        risk_aversion=None,        # optimizer risk penalty (defaults to lambda_ra)
        tc_penalty=0.0,            # L1 transaction cost in objective
        benchmark="equal",         # tracking benchmark: "mktcap", "equal"
        q_track=1.0,               # LQR tracking penalty
        r_trade=10.0,              # LQR trade cost
        lqr_lambda=0.0,            # LQR risk penalty (legacy)
        strategies=["mktcap", "equal", "minvar"],
        constraints=ConstraintsConfig(
            long_only=True,
            dollar_neutral=False,
            max_position=0.05,
            factor_exp_limit=0.20,
            turnover_limit=0.30,
        ),
    ),
    backtest=BacktestConfig(
        strategy="mktcap",         # "mktcap", "equal", "minvar", "tracking"
        window_type="rolling",     # "rolling" or "expanding"
        window_weeks=260,
        rebalance_freq=1,
        garch_refit_freq=13,
    ),
    save_plots=True,
    verbose=True,
)
```

---

## OOS Performance Comparison

Walk-forward backtest, 2017-01-06 to 2026-03-13, minvar long-only, weekly rebalance, rolling 260-week window.

| mu_source | Sharpe | Ann. Return | Ann. Vol | Max DD | CF VaR (5%) | CF ES (5%) |
|-----------|--------|-------------|----------|--------|-------------|------------|
| `bl` / `risk_only` (minvar) | 0.959 | ~15% | ~16% | -30% | — | — |
| `factor_kalman` | 0.928 | 15.10% | 16.28% | -30.58% | -3.91% | -6.92% |
| `dual_kalman` (q_C=0.01) | **1.024** | **17.16%** | 16.75% | **-24.68%** | -3.82% | **-6.25%** |
| `luenberger_t3` | 0.887 | 18.10% | 20.42% | -31.48% | — | — |
| EW Benchmark | 0.894 | 16.62% | 18.59% | -36.01% | -3.63% | -8.95% |

The dual Kalman with `q_C=0.01` achieves the best risk-adjusted performance by jointly tracking expected factor returns and factor rotation dynamics.

### Caveats

- **Survivorship bias**: uses current S&P 500 constituents (no point-in-time data)
- **No transaction costs**: turnover constraint (30% L1) limits trading but costs are not deducted from returns
- **Market cap proxy**: latest price used instead of shares outstanding x price
- **Gross of fees and slippage**

---

## Mathematical Details

### Covariance Decomposition

```
Sigma_t = B_t F_t B_t' + D_t
```

- `B_t` (N x K) — Kalman-filtered factor exposures, time-varying per asset
- `F_t` (K x K) — factor return covariance (static with Ledoit-Wolf/JSE, or time-varying via macro regression)
- `D_t` (N x N diagonal) — GARCH conditional variances (idiosyncratic risk)

Positive definiteness enforced by adding `(1e-8 - min_eigenvalue) * I` when needed.

### JSE Eigenvector Shrinkage

Following Goldberg-Kercheval (2023), the leading eigenvector is shrunk toward uniform:

```
h_shrunk = m(h) * 1  +  c * (h - m(h) * 1)
c = max(0, 1 - nu^2 / s^2(h))
```

### cvxpy Optimization

Parametric cvxpy problems (one per strategy) avoid recompilation. Risk term uses Cholesky factorization:

```
max  mu' w  -  (ra / 2) * (||F_chol B' w||^2 + ||sqrt(D) w||^2)  -  tc * ||w - w_prev||_1
s.t. sum(w) = 1, w >= 0, w <= max_pos, ||B'w||_inf <= factor_limit, ||w - w_prev||_1 <= turnover
```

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

## Run Scripts

| Script | mu_source | Key Features |
|--------|-----------|-------------|
| `run_bl_minvar.py` | bl | Baseline, downloads data |
| `run_bl_minvar_lqr.py` | bl | Tuned LQR (q_track=5, r_trade=3) |
| `run_bl_meanvar_lqr.py` | bl | Decoupled risk_aversion=5.0, lqr_lambda=2.0 |
| `run_bl_minvar_macrovar.py` | bl | Macro factor variance enabled |
| `run_bl_minvar_tc.py` | bl | Tracking strategy + tc_penalty |
| `run_factor_kalman.py` | factor_kalman | Factor-return Kalman filter for μ |
| `run_luenberger.py` | luenberger_t3 | Luenberger observer (EMA on per-asset returns) |
| `run_dual_kalman.py` | dual_kalman | Dual EKF (q_C=0.01) |

### Usage

```bash
# Run with live progress (use -u for unbuffered output with conda)
# With conda
conda run -n factor_model_geometry python -u run_dual_kalman.py

# With venv (after running setup.sh)
source .venv/bin/activate
python run_dual_kalman.py
```

---

## Output Structure

```
output/
├── config.json                    # full PipelineConfig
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
│   ├── weights_lqr.parquet
│   ├── backtest_returns.parquet
│   └── *.png
└── backtest/
    ├── oos_weights.parquet
    ├── oos_weights_lqr.parquet
    ├── oos_returns.parquet
    └── *.png
```

---

## Key Design Decisions

- **Pluggable covariance estimation**: `CovarianceEstimator` ABC produces `CovEstimate(B, F, D_diag)` — extensible to Fama-French, Hoff-Niu EM, etc.
- **Parametric cvxpy**: one problem structure per strategy, update parameters weekly via `cp.Parameter`
- **Numba JIT Kalman**: `@njit(cache=True)` on the Kalman inner loop (~100x speedup)
- **Periodic GARCH refit**: every 13 steps (quarterly) instead of weekly (>3x speedup)
- **Transaction cost penalty**: L1 penalty in the objective replaces LQR for trade smoothing
- **Cornish-Fisher risk metrics**: non-Gaussian VaR/ES without Monte Carlo

---

## Known Limitations / Future Work

- [ ] Point-in-time constituent data (eliminate survivorship bias)
- [ ] Shares outstanding for true market cap weights
- [ ] Proper Hoff-Niu EM for matrix-variate covariance regression
- [ ] Fama-French factor model with lagged terms as alternative estimator
- [ ] Filtered Historical Simulation for conditional VaR/ES
- [ ] Full N-asset dual Kalman (currently factor-space K x K only)
- [ ] Robust/stochastic optimization (CVaR objective)
