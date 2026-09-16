# Factor Model Portfolio Pipeline

A quantitative portfolio construction pipeline for S&P 500 equities. Implements PCA-based factor models with pluggable covariance estimation, pluggable return estimation, constrained mean-variance optimization, and a walk-forward out-of-sample backtest engine.

The pipeline is spec-driven: experiments are defined in YAML/JSON files that specify covariance, return estimation, and backtest parameters. Strategies within an experiment inherit shared defaults and override only what differs.

---

## Quick Start

```bash
# Run an experiment (downloads data on first run, ~5-10 min per strategy)
python run_experiment.py specs/example_experiment.yaml

# Force re-run
python run_experiment.py specs/example_experiment.yaml --force-backtest

# Fetch only new dates (incremental update, ignores the 7-day staleness gate)
python run_experiment.py specs/example_experiment.yaml --update-data

# Force data re-download
python run_experiment.py specs/example_experiment.yaml --force-redownload

# Run 4 strategies at a time in separate processes (default 1 = sequential)
python run_experiment.py specs/example_experiment.yaml --jobs 4

# Ignore the on-disk GARCH fit cache (neither read nor written)
python run_experiment.py specs/example_experiment.yaml --no-cache
```

`--force-backtest` re-runs the backtests but never triggers a data download.

GARCH fits are cached on disk in `output/cache/garch/` (one file per fitted
window), so strategies that share a training window reuse them — across
processes with `--jobs`, and across runs.

All outputs (data, weights, returns, metrics) are saved to `./output/`. Strategy comparison results go to `output/backtest_compare/<experiment_name>/`.

### Live trading

Trade execution lives in `trading/` — see [Trading](#trading-trading) below. The
old `rebalance.py` script is kept for reference in `archive/legacy_scripts/`.

---

## Setup

```bash
./setup.sh                    # creates .venv, installs from requirements.txt
source .venv/bin/activate
```

- **Python**: 3.13 (3.11+ should work)
- **Key packages**: `cvxpy`, `clarabel`, `arch`, `scipy`, `joblib`, `yfinance`, `numba`
- **Solver**: CLARABEL (primary), SCS (fallback)

---

## Architecture

```
specs/                          # Experiment definitions (YAML/JSON)
pipeline/
  specs/                        # Spec dataclasses + loader
    schema.py                   # DataSpec, CovarianceSpec, ReturnSpec, BacktestSpec, ExperimentSpec
    loader.py                   # YAML/JSON parsing, deep merge, strategy resolution
  returns/                      # Pluggable return estimators
    __init__.py                 # ReturnEstimator ABC, registry, build_return_estimator()
    cores.py                    # Numba JIT Kalman cores (preserved from original)
    factor_state.py             # FactorStateEstimator base for the Kalman family
    factor_kalman.py            # Standard Kalman on factor returns
    robust_kalman.py            # Student-t robust Kalman
    dual_kalman.py              # EKF with augmented state [mu, vec(C)]
    robust_dual_kalman.py       # Dual EKF + Student-t VB gain
    luenberger.py               # Fixed-gain observer
    black_litterman.py          # Equilibrium prior (no views)
    risk_only.py                # Zero mu (pure variance minimization)
    adaptive_channels.py        # Return / covariance / RA channels shared by the controllers
    adaptive_filter.py          # EMA-filtered integral controller (L1-inspired)
    l1_adaptive.py              # L1 adaptive controller with macro state predictor
    macro_kalman.py             # Macro state predictor + Kalman on factor returns
  estimation/                   # Pluggable covariance estimation (composable components)
    base.py                     # CovarianceEstimator ABC, CovEstimate, registries
    composite.py                # FactorCovarianceEstimator (chains the components)
    factor_models.py            # FactorModel: pca, fwl (ETF factors + residual PCA)
    exposures.py                # ExposureEstimator: kalman, ols, raw (+ numba Kalman core)
    factor_cov.py               # FactorCovEstimator: sample, macro-conditioned F_t
    idio.py                     # IdioVarEstimator: garch, sample (+ SectorStress)
    residual.py                 # ResidualStructure: poet
    poet.py                     # POET thresholding + factor absorption
    shrinkage.py                # Goldberg-Kercheval eigenvector + Ledoit-Wolf shrinkage
    presets.py                  # Registers pca_kalman / poet / hybrid_fwl / factor_model
  covariance.py                 # Compatibility shim re-exporting pipeline.estimation
  backtest.py                   # Walk-forward OOS engine
  cache.py                      # DiskCache: on-disk GARCH fit cache shared across processes
  portfolio.py                  # Factor-model Sigma + parametric cvxpy optimizer
  metrics.py                    # performance_metrics (Sharpe, drawdown, VaR/ES, turnover)
  data/                         # Data layer (S&P 500 / prices / macro / ETF)
    config.py                   # DataConfig
    constituents.py             # Wikipedia current + point-in-time historical membership
    prices.py                   # yfinance / Alpaca daily closes + merge_price_sources()
    macro.py                    # FRED series
    etf.py                      # Sector/market ETF closes (observable factors)
    universe.py                 # compute_returns + clean-universe filter
    store.py                    # collect_data / update_data / load_data (parquet layout)
  sector_analysis.py            # Sector exposure reporting
run_experiment.py               # Main entry point
trading/                        # Live execution (Alpaca, IBKR)
tests/                          # Unit tests for specs, estimation, and return estimators
archive/                        # Legacy scripts, configs, notebooks
```

### Data Flow

```
ExperimentSpec (YAML)
  |
  +--> CovarianceEstimator.fit_window(train_weekly, train_daily, date, step)
  |      |
  |      +--> CovEstimate(B, F, D_diag, factor_returns, loadings, exposures, universe)
  |
  +--> ReturnEstimator.estimate(cov_est, train_weekly, train_daily, date, step, macro=...)
  |      |
  |      +--> ReturnEstimate(mu, meta, F_correction, D_correction, ra_multiplier)
  |             the last three are optional correction channels (meta is diagnostics only)
  |
  +--> Apply corrections: F += F_correction, D += D_correction, RA *= ra_multiplier
  |
  +--> solve_optimization(mu, B, F, D_diag, RA, ...) --> weights
         |
         +--> OOS returns + metrics
```

The covariance estimator and return estimator are **completely decoupled**. The return estimator receives a `CovEstimate` and training data — it is blind to which covariance method produced them. The backtest loop has zero dispatch logic.

### Optimizer Objective

At each rebalance, the optimizer solves:

```
max  mu'w - (RA/2) w'Sigma w
s.t. 1'w = 1, min_pos <= w_i <= max_pos, + additional constraints
```

where `Sigma = B F B' + diag(D)`. The pipeline provides four adaptable inputs to this objective:

| Input | Source | Adaptable by |
| --- | --- | --- |
| `mu` (expected returns) | Return estimator | All return estimators; adaptive controllers correct via `B @ c_t` |
| `F` (factor covariance) | Covariance estimator (PCA) | Controllers via the `F_correction` field |
| `D` (idiosyncratic variance) | Covariance estimator (GJR-GARCH) | Controllers via the `D_correction` field |
| `RA` (risk aversion) | Config + dynamic | VIX-based scaling, controllers via the `ra_multiplier` field |

**Constraints**: `long_only: true` (default) enforces `w >= 0`. When `long_only: false`, weights are bounded by `min_position` (default: `-max_position`). Set `min_position` to a small negative value (e.g., `-0.01`) to allow limited short-selling without mirroring the long cap.

---

## Experiment Spec Format

Specs live in `specs/`. Each spec has `data`, `defaults`, and `strategies` sections:

```yaml
experiment:
  name: my_experiment
  output_subdir: my_output

  data:
    source: sp500
    start_date: "2010-01-01"
    use_historical_constituents: true

  defaults:
    covariance:
      method: pca_kalman
      factor_model:  { method: pca, n_factors: 10 }
      exposure:      { method: kalman, burn_in: 104 }
      factor_cov:    { method: sample }
      idiosyncratic: { method: garch, refit_freq: 13 }
      residual:      { method: none }

    returns:
      method: robust_kalman
      frequency: daily
      params:
        q_scale: 1.0e-6
        a_diag: 0.99
        burn_in: 26
        df: 3

    backtest:
      strategy: meanvar
      window_weeks: 104
      risk_aversion: 15.0
      constraints:
        max_position: 0.03

  strategies:
    "Baseline":
      {}    # inherits all defaults

    "RA18":
      backtest:
        risk_aversion: 18.0

    "3yr window":
      covariance:
        exposure: { burn_in: 78 }
      returns:
        params: { burn_in: 39 }
      backtest:
        window_weeks: 156

    "POET":
      covariance:
        method: poet
        residual: { method: poet, C: 0.5, n_factors: 10 }

    "FWL hybrid":
      covariance:
        method: hybrid_fwl
        factor_model: { n_factors: 5 }   # residual PCA factors on top of the ETF block

    "Sector stress":
      covariance:
        sector_stress: { enabled: true, lookback: 52, scale: 1.0, cap: 3.0 }

    "BL Minimum Variance":
      returns:
        method: bl
        params: {}
      backtest:
        risk_aversion: 3.0
```

Legacy covariance keys are still accepted and mapped onto the sub-specs:
`factors.n_factors` -> `factor_model.n_factors`, `shrinkage.jse_pc1` /
`shrinkage.shrink_all_pcs` -> `factor_model.*`, `shrinkage.ledoit_wolf` /
`shrinkage.lw_alpha` -> `factor_cov.*`, `poet_C` / `poet_n_resid_factors` ->
`residual.C` / `residual.n_factors`, `method: data_factor_model` ->
`pca_kalman`, and `exposure.method: pca_raw` -> `raw`.

Each strategy deep-merges with defaults. Covariance, returns, and backtest are independently overridable. You only need to specify values that differ from the schema defaults.

See `specs/example_experiment.yaml` for a complete example.

### Schema Defaults

Only override what you need — everything below is applied automatically:

| Section | Parameter | Default |
| ------- | --------- | ------- |
| **covariance** | `method` | `pca_kalman` (also `poet`, `hybrid_fwl`, `factor_model`) |
| covariance.factor_model | `method` / `n_factors` | `pca` / `10` |
| covariance.factor_model | `jse_pc1` / `shrink_all_pcs` | `false` / `false` |
| covariance.exposure | `method` / `q_scale` / `a_diag` / `burn_in` | `kalman` / `1e-4` / `1.0` / `104` |
| covariance.factor_cov | `method` / `ledoit_wolf` / `lw_alpha` | `sample` / `false` / `null` |
| covariance.factor_cov | `window` / `n_factors` / `ridge_alpha` (macro only) | `63` / `null` / `0.0` |
| covariance.idiosyncratic | `method` / `p` / `o` / `q` / `refit_freq` | `garch` / `1` / `1` / `1` / `13` |
| covariance.residual | `method` / `C` / `n_factors` | `none` / `0.5` / `null` |
| covariance.sector_stress | `enabled` / `lookback` / `scale` / `cap` | `false` / `52` / `1.0` / `3.0` |
| **returns** | `method` / `frequency` | `bl` / `weekly` |
| **backtest** | `strategy` / `window_type` / `window_weeks` / `rebalance_freq` | `meanvar` / `rolling` / `260` / `1` |
| backtest | `risk_aversion` / `tc_penalty` | `3.0` / `0.0` |
| backtest.constraints | `long_only` / `max_position` / `min_position` / `turnover_limit` | `true` / `0.05` / `null` / `0.30` |
| backtest.constraints | `dollar_neutral` / `factor_exp_limit` | `false` / `0.20` |

---

## Return Estimators

All return estimators implement the `ReturnEstimator` ABC and register via `@register_return_estimator("name")`.

| Name | Method | Requires Factors | Description |
|------|--------|:---:|-------------|
| `bl` | Black-Litterman | No | Implied equilibrium: `mu = lambda_ra * Sigma @ w_eq` |
| `risk_only` | Zero returns | No | `mu = 0`, pure risk minimization |
| `factor_kalman` | Kalman filter | Yes | AR(1) state-space on factor returns |
| `robust_kalman` | Student-t Kalman | Yes | Kalman with VB outlier-robust gain scaling |
| `luenberger` | Luenberger observer | Yes | Fixed-gain observer, momentum-like signal |
| `dual_kalman` | Dual EKF | Yes | Augmented `[mu; vec(C)]` state, jointly estimates returns + observation matrix |
| `robust_dual_kalman` | Robust dual EKF | Yes | Dual EKF with Student-t VB gain scaling |
| `adaptive_filter` | Adaptive filter | * | EMA-filtered integral controller (L1-inspired): corrects any inner estimator via cross-sectional prediction error feedback. Also emits covariance and RA corrections. |
| `l1_adaptive` | L1 adaptive (macro) | * | True L1 architecture with FRED macro state predictor (AR(1) reference model), macro innovations mapped to factor space via Lasso-regularized regression. Champion config: Sharpe 0.937, DD -38.36% (vs baseline 0.833, -46.32%). |
| `macro_kalman` | Macro-driven Kalman | Yes | Kalman filter on factor returns with exogenous macro driving term: `mu_{f,t+1} = a * mu_f,t + Phi @ z_t + eta`. Phi is Lasso-regularized (macro→factor mapping), `a` can be fitted from data (`fit_a: true`). Short-window adaptive Phi (`phi_window`, `phi_decay`) captures regime-dependent relationships. Champion config: W26/d0.03/rf4 Sharpe 0.863 at RA=2 with dynamic universe (vs EW 0.810). |

\* Inherits `requires_factors` from the inner estimator.

### Adaptive Filter

Wraps any inner return estimator with an EMA-filtered integral controller inspired by L1 adaptive control. Uses cross-sectional demeaned prediction error (relative ranking accuracy, not factor levels):

```
e_asset_t = demean(mu_prev) - demean(r_realized)  # cross-sectional error
e_factor_t = B+ @ e_asset_t                        # project to factor space
sigma_hat_t = clip(sigma_hat_{t-1} - Gamma*e_factor_t)  # adaptation law
correction_t = alpha * correction_{t-1} + (1-alpha) * sigma_hat_t  # low-pass filter
mu_corrected = mu_base + B @ correction_t           # corrected output
```

Three feedback channels: (1) return correction via adaptation + low-pass filter, (2) covariance correction via EMA of error outer product (the `F_correction`, `D_correction` fields), (3) adaptive risk aversion via error norm ratio (the `ra_multiplier` field).

Key parameters: `alpha` (filter bandwidth, 0.98 recommended), `adaptation_gain` (step size), `inner_method`/`inner_params` (wrapped estimator), `cov_correction_scale` (estimation risk scaling), `adaptive_ra` (enable RA feedback).

See [`docs/adaptive_filter_math.md`](docs/adaptive_filter_math.md) for full mathematical description.

### L1 Adaptive Controller (Macro)

True L1 adaptive control architecture using observable macro state from FRED. Unlike the adaptive filter (which uses cross-sectional return error), this has a real state predictor:

```
z_t = standardize(macro_t)                      # standardized macro state (M,)
e_macro_t = z_t - A_m * z_{t-1}                 # state predictor error (macro innovation)
e_factor_t = Phi @ e_macro_t                     # map to factor space (K,)
sigma_hat_t = clip(sigma_hat_{t-1} - Gamma*e_factor_t)  # adaptation law
correction_t = alpha * correction_{t-1} + (1-alpha) * sigma_hat_t  # low-pass filter
mu_corrected = mu_base + B @ correction_t        # corrected output
```

Where `A_m` is a diagonal AR(1) model fit on macro state during burn-in, and `Phi` is a Lasso-regularized regression mapping from macro innovations to factor returns (`lasso_alpha=0.01` zeros out ~80% of entries). Same three feedback channels as adaptive_filter (return, covariance, RA). `A_m` and `Phi` are refit every `burn_in` steps to track PCA rotation and incorporate late-starting macro series.

Key parameters: `lasso_alpha` (L1 penalty for Phi, 0.01 recommended), `alpha` (filter bandwidth, 0.95), `adaptation_gain` (step size, 0.1), `inner_method`/`inner_params` (wrapped estimator).

See [`docs/l1_adaptive_math.md`](docs/l1_adaptive_math.md) for full mathematical description.

### Macro-Driven Kalman Filter

Single Kalman filter on factor returns with macro state as an exogenous driving term:

```
State:    mu_{f,t+1} = a * mu_{f,t} + Phi @ z_t + eta_t
Observed: f_t        = mu_{f,t} + eps_t
```

Where `z_t` is the standardized macro state from FRED (rates, credit spreads, VIX, oil, USD, jobless claims, etc.), `Phi` is a Lasso-regularized mapping from macro space to factor space, and `a` is the AR(1) persistence parameter.

Key design decisions:
- **Predictive lag**: `Phi` is fit on `f_{t+1} ~ z_t` (lagged macro predicts next-period returns), not contemporaneous. Fitting without the lag causes the Kalman state to echo current returns instead of forecasting, creating a lock-in feedback loop.
- **Fitted persistence** (`fit_a: true`): jointly estimates `a` and `Phi` per factor via `f_{k,t+1} = a_k * f_{k,t} + Phi_k @ z_t`. Empirically, fitted `a ≈ 0` — weekly factor returns have no persistence, and the macro driving term carries all predictive content.
- **Signal scaling**: with `a ≈ 0`, mu dispersion is comparable to the risk penalty term, allowing the optimizer to meaningfully balance return vs risk. High `a` (e.g., 0.99) causes state accumulation and requires very high RA to compensate, which then kills the signal.

**Macro data**: the pipeline pulls 32 FRED series covering rates, curve shape, credit, equity vol, commodities, FX, activity, and liquidity (canonical list in `DataConfig.fred_series`). Old experiment specs pin `macro_cols` to the original 6 series for reproducibility. New experiments use all 31 (excluding CPI, the only monthly series) by default.

| Series Group | Variables |
| --- | --- |
| Rates | 10Y, 2Y, 30Y, 3M Treasury, 10Y TIPS, Fed Funds, Breakeven Inflation |
| Curve | 10Y-2Y spread, 10Y-3M spread |
| Credit | HY OAS, BBB spread, TED spread |
| Equity vol | VIX |
| Commodities | WTI oil, OVX |
| FX | Trade-weighted USD |
| Activity | Initial jobless claims |
| Liquidity | Fed balance sheet |

**Short-window adaptive Phi**: The full-window Phi captures the *average* macro→factor relationship, which washes out regime-dependent effects and produces a static cross-sectional ranking that freezes the portfolio. Two parameters make Phi locally adaptive:

- `phi_window` (int): fit Phi on only the last N weeks of data (e.g., 26)
- `phi_decay` (float): exponential decay weighting — recent observations count more (half-life = ln2/decay weeks)

Combined with frequent refitting (`refit_freq: 4`), this captures regime-dependent macro→factor relationships without explicit regime identification.

Key parameters: `fit_a` (estimate AR persistence from data), `lasso_alpha` (L1 penalty for Phi, 0.01), `macro_cols` (which FRED series to use, default all non-CPI), `refit_freq` (refit Phi every n steps), `phi_window` (short window for Phi fit), `phi_decay` (exponential decay rate).

See [`docs/macro_kalman_math.md`](docs/macro_kalman_math.md) for full mathematical description.

### Factor Return Kalman Filter

State-space model (`factor_kalman` / `robust_kalman`):

```
State:    mu_{t+1} = a * mu_t + eta_t,   eta_t ~ N(0, Q),  Q = q_scale * I_K
Observed: f_t      = mu_t + eps_t,        eps_t ~ N(0, R),  R = diag(F)
```

The robust variant scales the Kalman gain by `nu_t = (df + K) / (df + z_t^2)` where `z_t^2` is the Mahalanobis distance. Outlier weeks get `nu_t -> 0`, shrinking the gain toward zero.

### Dual Kalman (EKF)

Augmented state `z = [mu_t; vec(C_t)]` (dimension K + K^2):

```
mu_{t+1} = a * mu_t + eta,    C_{t+1} = C_t + xi
f_t = C_t @ mu_t + eps        (nonlinear -> EKF linearization)
```

Asset-level expected returns: `mu_asset = B_pca @ C_t @ mu_t`.

### Daily vs Weekly Estimation

Set `frequency: daily` in the return spec to estimate mu on daily factor returns (projected through weekly PCA loadings). The daily estimate is scaled by 5x for weekly portfolio construction. This provides more responsive signal at the cost of higher noise.

---

## Covariance Estimation

All covariance estimators implement the `CovarianceEstimator` ABC and produce `CovEstimate`:

```python
@dataclass
class CovEstimate:
    B: np.ndarray           # (N, K) factor loadings
    F: np.ndarray           # (K, K) factor covariance
    D_diag: np.ndarray      # (N,) idiosyncratic variances
    factor_returns: np.ndarray  # (T_w, K) weekly factor returns
    loadings: np.ndarray    # (N, K) PCA loadings
    exposures: np.ndarray   # (T, N, K) time-varying exposures
    universe: list          # ticker list
    K_primary: int          # number of "real" factors (None = all K)
```

Covariance: `Sigma_t = B_t F_t B_t' + diag(D_diag)`.

When a covariance estimator stacks extra factors (e.g., POET residual factors), `K > K_primary`. Return estimators that model dynamics use only the first `K_primary` factors for state estimation, zero-pad to K, and project through the full B. The optimizer always sees all K factors.

### Component model

`pipeline/estimation/` breaks the estimate into five independently swappable
components, each with its own registry. `FactorCovarianceEstimator` chains them
for one training window:

```
factor model  ->  f_t, loadings, residuals        (factor_models.py)
idiosyncratic ->  D_diag (+ weekly variance panel) (idio.py; sector stress rescales)
exposures     ->  B_t                             (exposures.py; the panel is obs. noise)
factor cov    ->  F_t                             (factor_cov.py)
residual      ->  optional extra stacked factors  (residual.py)
```

| Component | Spec section | Registered methods |
| --- | --- | --- |
| `FactorModel` | `factor_model` | `pca` (optional JSE eigenvector shrinkage), `fwl` (observable ETF factors + PCA on the residuals) |
| `ExposureEstimator` | `exposure` | `kalman` (per-asset numba Kalman on loadings), `ols`, `raw` (use the factor model's loadings directly) |
| `FactorCovEstimator` | `factor_cov` | `sample` (block-aware, optional Ledoit-Wolf), `macro` (leading factor variances regressed on weekly macro diffs) |
| `IdioVarEstimator` | `idiosyncratic` | `garch` (per-asset GJR-GARCH, periodic refit with a shared cache), `sample` (residual variance) |
| `ResidualStructure` | `residual` | `none`, `poet` |

`sector_stress` is a post-processor on `D_diag`: it inflates the idiosyncratic
variance of each GICS sector by `1 + scale * max(z, 0)` (capped), where `z` is
the rolling z-score of that sector's macro stress indicator.

### Presets

`method` names a registered whole estimator. The built-ins assemble the
components above; everything not fixed by the preset is still read from the
sub-specs.

| Registry key | Composition |
| --- | --- |
| `pca_kalman` (alias `data_factor_model`) | `factor_model=pca`, everything else as specified (Kalman exposures + GARCH D by default) |
| `poet` | `pca_kalman` + `residual=poet` |
| `hybrid_fwl` | `factor_model=fwl`, `exposure=raw` (the FWL loadings are the exposures) |
| `factor_model` | Fully explicit: every component taken from the spec |

POET addresses the diagonal-D assumption: with K=10 PCA factors on ~660 S&P 500 names, 41% of residual pairs have |correlation| > 0.1 — structure that cannot be removed by adding more PCA components. POET soft-thresholds the residual correlation matrix and absorbs the surviving structure into M extra "residual factors" stacked into B and F. The optimizer sees K+M factors. Return estimators that model dynamics (Kalman, dual Kalman, macro) use `K_primary=K` to estimate only on the real PCA factors, zero-padding residual factors to mu=0. Simple estimators (BL, risk_only) are blind to the distinction.

See [`docs/poet_math.md`](docs/poet_math.md) for the full algorithm and [`EXTENDING.md`](EXTENDING.md) for how to add custom covariance and return estimators.

---

## Pipeline Stages

### 1. Data Collection (`pipeline/data/`)

- S&P 500 constituents from Wikipedia (503 tickers with GICS sector/industry)
- **Historical constituents**: point-in-time membership from hanshof/sp500_constituents + riazarbi/sp500-scraper
- Daily prices via yfinance (default) or the Alpaca Data API. Set `price_source` in data config:
  - `yfinance` (default): free, no auth, rate-limited
  - `alpaca`: REST API, requires `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` env vars (or `ALPACA_PAPER_API_KEY`/`ALPACA_LIVE_API_KEY` variants). IEX feed provides split+dividend-adjusted daily bars back to ~2016; older history is automatically backfilled from yfinance and merged (`merge_price_sources`)
  - The IBKR price-download path has been removed; `price_source: ibkr` in an old spec is mapped to `yfinance` with a warning
- **Incremental update** (`update_data`, `--update-data`): appends new bars for cached tickers, re-scrapes the current constituents, refreshes the historical snapshots (monthly cache gate), and backfills full history for any newly-added constituent before recomputing returns
- Macro from FRED: 32 series covering rates (10Y, 5Y, 2Y, 1Y, 30Y, 3M, TIPS 10Y/5Y, Fed Funds), inflation (breakeven, 5y5y fwd), curve spreads (10Y-2Y, 10Y-3M), credit (HY/IG/BBB/BB/CCC OAS, TED), VIX, commodities (WTI, OVX, natgas), FX (USD index, JPY, EUR), funding/liquidity (SOFR, reverse repo, Fed balance sheet), activity (initial + continued jobless claims), CPI (monthly, excluded from high-freq models by default)
- **Superset universe**: all tickers ever in S&P 500 (current + historical). With `use_historical_constituents: true`, downloads ~1000 tickers; ~700 have valid data. The walk-forward backtest dynamically selects the active sub-universe per step based on constituent membership and data availability.

### 2. Covariance Estimation (`pipeline/estimation/`)

Per training window, on the active sub-universe:

- **Factor model**: PCA (optional JSE eigenvector shrinkage) or the FWL hybrid (ETF regression + PCA on the residuals)
- **GARCH / GJR-GARCH**: per-asset conditional variance, parallel fitting with joblib, refit every `refit_freq` steps and memoised in a cache shared across strategies
- **Exposure estimation**: pluggable B_t — Kalman (default), OLS, or raw loadings
- **Factor covariance**: sample (block-aware, optional Ledoit-Wolf) or macro-conditioned via rolling regression of PC variances on macro diffs
- **Residual structure**: optional POET stacking of extra factors

### 3. Portfolio Construction (`pipeline/portfolio.py`, `pipeline/metrics.py`)

- Constrained mean-variance via parametric cvxpy (CLARABEL solver)
- Transaction cost penalty: L1 `tc_penalty * ||w - w_prev||`
- Tax-aware sell penalty: young positions pay higher turnover cost
- Dynamic risk aversion: VIX-conditioned `RA_t = base_ra * (VIX/VIX_med)^gamma`
- Risk metrics: Sharpe, max DD, Hist/CF/Student-t/FHS VaR and ES, turnover

### 4. Walk-Forward Backtest (`pipeline/backtest.py`)

**Dynamic universe**: the active ticker set changes at each rebalance step based on S&P 500 constituent membership (point-in-time) and data availability in the training window (>=50% coverage). PCA, covariance, return estimation, and optimization all run on the active sub-universe. The CVXPY problem is cached by active count and rebuilt when it changes. Weights are scattered back to a full-universe DataFrame for return computation.

At each rebalance date:

1. Determine active tickers (constituent mask + data coverage)
2. PCA on active training window (with JSE shrinkage)
3. GARCH refit (periodic, every `refit_freq` steps)
4. Exposure estimation (Kalman / OLS / raw PCA)
5. Covariance reconstruction -> `CovEstimate`
6. Return estimation via pluggable `ReturnEstimator`
7. Constrained optimization on active sub-universe -> weights

---

## Risk Metrics

| Metric | Method |
|--------|--------|
| Ann. Return, Ann. Vol, Sharpe | Standard annualized (freq=52) |
| Max Drawdown | Peak-to-trough on cumulative returns |
| Hist VaR/ES (5%) | Empirical quantile and tail mean |
| CF VaR/ES (5%) | Cornish-Fisher adjusted (skew/kurtosis) |
| t VaR/ES (5%) | Parametric Student-t (MLE fit) |
| FHS VaR/ES (5%) | Filtered Historical Simulation (GARCH-standardized) |
| Avg/Med Turnover | Weekly L1 turnover |
| ST Turnover/Weight % | Fraction from positions held < 52 weeks |

---

## Outputs

```
output/
├── data/                       # downloaded market data
│   ├── prices.parquet
│   ├── returns_daily.parquet
│   ├── returns_weekly.parquet
│   └── macro.parquet
└── backtest_compare/
    └── <experiment_name>/
        ├── all_oos_returns.parquet   # weekly OOS returns, all strategies
        ├── metrics.parquet           # performance metrics table
        ├── timings.parquet           # per-strategy wall-clock times
        └── <Strategy_Name>/
            └── backtest/
                ├── oos_weights.parquet
                ├── oos_returns.parquet
                ├── mu_diagnostics.parquet
                └── holding_stats.parquet
```

---

## Mathematical Details

### Covariance Decomposition

```
Sigma_t = B_t F_t B_t' + D_t
```

- `B_t` (N x K) — factor exposures (Kalman-filtered, OLS, or raw PCA)
- `F_t` (K x K) — factor covariance (static or macro-conditioned)
- `D_t` (N x N diagonal) — GARCH conditional variances

### JSE Eigenvector Shrinkage

Following Goldberg-Kercheval (2023), the leading eigenvector is shrunk toward uniform:

```
h_shrunk = m(h) * 1  +  c * (h - m(h) * 1)
c = max(0, 1 - nu^2 / s^2(h))
```

Currently off by default (`jse_pc1: false`).

### GJR-GARCH

```
sigma^2_t = omega + alpha * eps^2_{t-1} + gamma * eps^2_{t-1} * I[eps < 0] + beta * sigma^2_{t-1}
```

`gamma > 0` means negative shocks increase variance more. Set `o: 1` in the idiosyncratic spec to enable.

### cvxpy Optimization

```
max  mu' w  -  (ra / 2) * (||F_chol B' w||^2 + ||sqrt(D) w||^2)  -  tc * ||w - w_prev||_1
s.t. sum(w) = 1,  w <= max_pos,  ||B'w||_inf <= factor_limit,  ||w - w_prev||_1 <= turnover
```

Risk aversion is a `cp.Parameter` updated per-step for dynamic RA.

### Black-Litterman (No Views)

```
pi = lambda_ra * Sigma @ w_eq
```

### Dual Kalman EKF Jacobian

The observation `f_t = C_t @ mu_t` is bilinear. EKF linearization:

```
H = [C_t | (mu_t^T kron I_K)]    (K x K(1+K))
```

State dimension: K + K^2 = 110 for K=10 factors.

---

## Caveats

- **Survivorship bias (mitigated)**: point-in-time constituent data from hanshof/riazarbi. Non-members masked to w=0. Residual bias from delisted tickers with missing yfinance data.
- **Transaction costs in objective only**: tc_penalty penalizes turnover but costs are not deducted from OOS returns.
- **Market cap proxy**: latest price used instead of shares outstanding x price.
- **Gross of fees and slippage**.

---

## Trading (`trading/`)

Broker-agnostic rebalance logic in `trading/common.py`, with broker-specific execution scripts:

### Shared (`trading/common.py`)

- `find_latest_weights(base_dir, strategy)` — load most recent OOS weights from pipeline output
- `compute_orders(target_weights, account_value, current_positions, prices)` — compute order list (sells-first, then buys by value)
- `print_target_summary()`, `print_orders()`, `list_strategies()` — display helpers

### Alpaca (`trading/trade_alpaca.py`)

- REST API — no local gateway needed, just env vars
- Supports paper and live trading (`--live` flag, with confirmation prompt)
- Fractional shares for buys; short sells rounded to whole shares (Alpaca restriction)
- `--offline` mode for portfolio preview without connecting

```bash
export ALPACA_PAPER_API_KEY=...
export ALPACA_PAPER_SECRET_KEY=...
python trading/trade_alpaca.py --weights-dir output/backtest_compare/champions --strategy "GE 1.25 RA2"
python trading/trade_alpaca.py ... --execute   # submit orders
```

### IBKR (`trading/trade_ibkr.py`)

- Client Portal Gateway REST API (requires Gateway running + browser auth)
- Same CLI interface as Alpaca script

### Alpaca as a Data Source
Alpaca can also be used as a price data source for the pipeline itself, in place of the default yfinance. Set `price_source: alpaca` in your experiment spec's `data:` section. The IEX feed provides split+dividend-adjusted daily bars back to ~2016; older history is automatically backfilled from yfinance and the two are merged, with Alpaca trusted wherever it has a value. IBKR is execution-only — it is no longer available as a price source.

---

## References

### Factor Model & Covariance
- **Connor & Korajczyk** (1986). Asymptotic PCA for factor extraction.
- **Bai & Ng** (2002). Determining the number of factors.
- **Fan, Fan & Lv** (2008). Factor model covariance estimation.
- **Fan, Liao & Mincheva** (2013). POET: large covariance estimation by thresholding principal orthogonal complements.
- **Goldberg & Kercheval** (2023). James-Stein for the leading eigenvector.
- **Menchero, Orr & Wang** (2011). The Barra US Equity Model (USE4).

### Robust Kalman Filtering
- **Roth, Ozkan & Gustafsson** (2013). Student's t filter for heavy-tailed noise.
- **Agamennoni, Nieto & Nebot** (2012). Approximate inference with heavy-tailed noise.

### GARCH
- **Bollerslev** (1986). GARCH(p,q).
- **Glosten, Jagannathan & Runkle** (1993). GJR-GARCH with leverage.

### Portfolio Optimization
- **Black & Litterman** (1992). Bayesian equilibrium returns.
- **Jagannathan & Ma** (2003). Constraints as implicit shrinkage.
- **DeMiguel, Garlappi & Uppal** (2009). 1/N portfolio benchmarking.

### Risk Measurement
- **Cornish & Fisher** (1938). Non-Gaussian quantile expansion.
- **Barone-Adesi, Giannopoulos & Vosper** (1999). Filtered Historical Simulation.
