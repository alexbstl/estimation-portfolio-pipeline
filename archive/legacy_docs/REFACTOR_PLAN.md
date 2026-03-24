# Plan: Refactor Pipeline for Pluggable Covariance + Return Estimation

## Context

The current pipeline tangles covariance estimation, return estimation, and config into a monolithic `FactorModelEstimator.fit_window()` method. Adding a new return estimator requires changes in **9 places** across 5 files. The mu_source dispatch is duplicated verbatim in `backtest.py` and `portfolio.py`. Config is a single nested dataclass tree that knows about every estimator's hyperparameters. Data loading is S&P 500-specific.

**Goal**: A spec-driven pipeline where covariance estimators, return estimators, and backtest configs are independently pluggable, composable via YAML/JSON experiment files, and data-source agnostic.

**Design decisions**: Clean break (no backwards compat), decorator registry for both estimator types, YAML+JSON spec files, accept both in-memory dict and parquet directory for data.

---

## New Architecture Overview

```
ExperimentSpec (YAML/JSON)
  ├── data:        where to find prices/returns (parquet dir, or sp500 collector)
  ├── covariance:  how to estimate Σ_t (factor model, sample cov, etc.)
  ├── returns:     how to estimate μ_t (Kalman, BL, external .py, etc.)
  └── backtest:    how to construct portfolios (strategy, RA, constraints, window)

Walk-forward loop:
  for each rebalance date:
    cov_est  = cov_estimator.fit_window(train_weekly, train_daily, date, step)
    ret_est  = ret_estimator.estimate(cov_est, train_weekly, train_daily, date, step)
    w_opt    = solve_optimization(ret_est.mu, cov_est.B, cov_est.F, cov_est.D_diag, ...)
```

The key change: **CovEstimate no longer carries mu fields**. Covariance and return estimation are fully decoupled. The walk-forward loop calls them sequentially, passing intermediates through CovEstimate.

**Three covariance estimator types** (all produce the same CovEstimate interface):
- **DataFactorModel** — PCA-based latent factors (current implementation)
- **StructuralFactorModel** — named/economic factors loaded externally (stub initially)
- **HybridFactorModel** — structural factors + PCA on residuals (stub initially)
- Model-free estimators (e.g., shrunk sample covariance) can also register — they return `B=None` signaling no factor structure.

**Compatibility rule**: Return estimators declare whether they need factor structure. Factor-space estimators (Kalman, dual Kalman) are incompatible with factorless covariance. Asset-space estimators (BL, risk_only, Luenberger) work with any covariance. The spec loader validates this upfront before running anything.

**Blindness principle**: Return estimators and the backtest loop only see `CovEstimate` — they are completely agnostic to which covariance method produced it.

---

## File Layout

```
pipeline/
  specs/
    __init__.py              # ExperimentSpec, load_spec()
    schema.py                # CovarianceSpec, ReturnSpec, BacktestSpec, DataSpec dataclasses
    loader.py                # load_spec(path) → ExperimentSpec (YAML/JSON)

  data/
    __init__.py              # PipelineData dataclass + from_dict / from_parquet_dir / from_sp500
    sp500.py                 # S&P 500 collection (moved from data.py)
    transforms.py            # get_clean_universe, compute_returns, constituent_mask

  covariance/
    __init__.py              # CovarianceEstimator ABC, CovEstimate, registry, compatibility check
    data_factor_model.py     # @register("data_factor_model") — PCA-based (current FactorModelEstimator)
    structural_factor_model.py  # @register("structural_factor_model") — named/economic factors (stub)
    hybrid_factor_model.py   # @register("hybrid_factor_model") — structural + PCA residuals (stub)
    filtering.py             # GARCH, Kalman exposure filter (moved from pipeline/filtering.py)

  returns/
    __init__.py              # ReturnEstimator ABC, ReturnEstimate, registry
    cores.py                 # All Numba JIT cores (preserved as-is)
    factor_kalman.py         # @register("factor_kalman")
    robust_kalman.py         # @register("robust_kalman")
    dual_kalman.py           # @register("dual_kalman")
    robust_dual_kalman.py    # @register("robust_dual_kalman")
    luenberger.py            # @register("luenberger")
    black_litterman.py       # @register("bl")
    risk_only.py             # @register("risk_only")

  optimizer.py               # make_parametric_problem, solve_optimization (from portfolio.py)
  backtest.py                # run_walk_forward (refactored, no mu dispatch)
  portfolio.py               # run_portfolio (in-sample), performance_metrics, LQR, factor_model_cov

run_experiment.py            # New entry point: load spec → run
```

---

## Core New Abstractions

### CovEstimate (slimmed)

```python
@dataclass
class CovEstimate:
    B: np.ndarray              # (N, K) factor loadings
    F: np.ndarray              # (K, K) factor covariance
    D_diag: np.ndarray         # (N,) idiosyncratic variances

    # Intermediates for return estimators (computed by cov estimator, passed through):
    factor_returns: np.ndarray = None       # (T_w, K) weekly factor returns
    F_diag: np.ndarray = None               # (K,) diagonal of F (for Kalman R matrix)
    exposures: np.ndarray = None            # (T_w, N, K) time-varying exposures (for Luenberger)
    loadings: np.ndarray = None             # (N, K) raw PCA loadings (for daily projection)
    universe: list = None                   # ticker list (for alignment)

    def get_daily_factor_returns(self, train_daily):
        """Lazy projection: daily_ret @ loadings → (T_d, K)."""
        if self.loadings is None:
            raise ValueError("No loadings available for daily projection")
        daily_vals = train_daily[self.universe].fillna(0).values
        return daily_vals @ self.loadings
```

### ReturnEstimator ABC + ReturnEstimate

```python
@dataclass
class ReturnEstimate:
    mu: np.ndarray       # (N,) expected asset returns — always asset-space
    meta: dict = None    # optional diagnostics

class ReturnEstimator(ABC):
    @property
    def requires_factors(self) -> bool:
        """Whether this estimator needs factor structure (B, factor_returns).
        If True, incompatible with factorless covariance estimators."""
        return True  # most estimators need factors; BL/risk_only override to False

    @abstractmethod
    def estimate(self, cov_est: CovEstimate,
                 train_weekly: pd.DataFrame,
                 train_daily: pd.DataFrame,
                 date, step: int) -> ReturnEstimate:
        """Produce μ_t given covariance estimate and training data."""
        ...
```

Each concrete estimator handles its own:
- Weekly vs daily frequency selection
- Daily-to-weekly scaling (DAILY_TO_WEEKLY = 5.0)
- Factor-space → asset-space projection (via `cov_est.B`)

### ReturnEstimator Registry

Same `@register_return_estimator` / `build_return_estimator` pattern as existing covariance registry.

---

## Spec File Schema (YAML)

```yaml
experiment:
  name: "my_experiment"

  data:
    source: sp500                    # sp500 | parquet_dir
    path: ./data/
    start_date: "2010-01-01"
    use_historical_constituents: true
    min_price: 1.0
    max_weekly_return: 1.0

  defaults:
    covariance:
      method: data_factor_model    # data_factor_model | structural_factor_model | hybrid_factor_model
      factors:
        n_factors: 10
        var_threshold: 0.80
        # structural_factor_model would use:
        # source: ./data/ff5_factors.parquet
        # hybrid_factor_model would use:
        # structural_factors: [MKT, SMB, HML]
        # pca_residual_factors: 3
      exposure:
        method: kalman
        q_scale: 1.0e-4
        a_diag: 1.0
        burn_in: 104
      idiosyncratic:
        method: garch
        p: 1
        o: 1
        q: 1
        refit_freq: 13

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
      window_type: rolling
      window_weeks: 104
      rebalance_freq: 2
      risk_aversion: 15.0
      tc_penalty: 0.0002
      constraints:
        long_only: true
        max_position: 0.03
        turnover_limit: 0.30

  strategies:
    "Baseline":
      {}  # inherits all defaults

    "RA18":
      backtest:
        risk_aversion: 18.0

    "3yr window":
      covariance:
        exposure:
          burn_in: 78
      returns:
        params:
          burn_in: 39
      backtest:
        window_weeks: 156

    "Dual Kalman":
      returns:
        method: robust_dual_kalman
        params:
          q_mu: 1.0e-6
          q_C: 0.01
          df: 3.0
```

Each strategy deep-merges with defaults. Covariance, returns, and backtest are independently overridable.

---

## Data Interface

```python
@dataclass
class PipelineData:
    prices: pd.DataFrame           # (T, N) adjusted close
    daily_ret: pd.DataFrame        # (T_d, N) daily returns
    weekly_ret: pd.DataFrame       # (T_w, N) weekly returns
    universe: pd.Index             # clean ticker list
    macro: pd.DataFrame = None     # optional macro series
    constituents: pd.DataFrame = None
    hist_constituents: pd.DataFrame = None

    @classmethod
    def from_parquet_dir(cls, path, filters=None) -> "PipelineData": ...

    @classmethod
    def from_sp500(cls, spec, output_dir) -> "PipelineData": ...

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineData": ...
```

---

## Walk-Forward Loop (refactored backtest.py)

**Before** (mu dispatch in 3 places):
```python
est = estimator.fit_window(...)      # CovEstimate with mu baked in
if mu_source == "robust_kalman":     # 15-line dispatch block
    mu = est.B @ est.mu_factor_robust
elif ...
```

**After** (zero dispatch):
```python
cov_est = cov_estimator.fit_window(train_weekly, train_daily, date, step)
ret_est = ret_estimator.estimate(cov_est, train_weekly, train_daily, date, step)
mu = ret_est.mu
w_opt = solve_optimization(prob, params, mu, cov_est.B, cov_est.F, cov_est.D_diag, ...)
```

---

## What Gets Preserved vs Rewritten

### Preserved as-is
- All **Numba JIT cores**: `_return_kalman_core`, `_robust_kalman_core`, `_dual_kalman_core`, `_robust_dual_kalman_core`, `_kalman_core`, `run_luenberger` — moved to `returns/cores.py`
- All **runner functions**: `run_return_kalman`, `run_robust_kalman`, etc. — moved alongside cores
- **GARCH**: `fit_garch_parallel`, `aggregate_garch_weekly` — moved to `covariance/filtering.py`
- **Optimizer**: `make_parametric_problem`, `solve_optimization` — moved to `optimizer.py`
- **Metrics**: `performance_metrics`, `factor_model_cov`, LQR code — stay in `portfolio.py`
- **PCA**: `_fit_pca_window`, `_estimate_exposures` — stay in `covariance/pca_factor_model.py`
- **jse_shrinkage.py** — untouched at project root

### Rewritten
- **config.py** → replaced by `specs/schema.py` (4 spec dataclasses)
- **FactorModelEstimator.fit_window()** → delete ~70 lines of mu_source branches; add intermediate fields to CovEstimate
- **backtest.py** → remove mu_source dispatch; accept separate cov + return estimators
- **portfolio.py** → same mu_source dispatch removal for in-sample path
- **run_comparison.py** → replaced by `run_experiment.py` using spec loader
- **data.py** → split into `data/sp500.py` + `data/transforms.py` + `PipelineData`

### New code
- `specs/` module: ~250 lines (dataclasses + YAML/JSON loader + deep merge)
- `returns/` module: ~100 lines (ABC + registry) + ~50 lines per estimator × 7 = ~450 lines
- `data/interface.py`: ~100 lines (PipelineData + factory methods)
- `run_experiment.py`: ~150 lines (replaces run_comparison.py)

---

## Implementation Phases

### Phase 1: Create `specs/` module
Define `CovarianceSpec`, `ReturnSpec`, `BacktestSpec`, `DataSpec`, `ExperimentSpec` dataclasses. Write `load_spec(path)` that reads YAML/JSON, handles deep merge of defaults + strategy overrides. No behavior change — just spec parsing.

### Phase 2: Create `returns/` module
- Define `ReturnEstimator` ABC, `ReturnEstimate` dataclass, registry
- Move Numba cores + runner functions to `returns/cores.py`
- Implement all 7 return estimators as thin wrappers around existing runners
- Each estimator: ~50 lines (read config, pick weekly/daily, call core, project to asset space)

### Phase 3: Create `data/` module
- Define `PipelineData` dataclass with `from_parquet_dir`, `from_sp500`, `from_dict`
- Move S&P 500 collection to `data/sp500.py`
- Move `get_clean_universe`, return computation to `data/transforms.py`

### Phase 4: Slim `CovEstimate` + refactor `FactorModelEstimator`
- Remove 5 mu_* fields from `CovEstimate`
- Add intermediate fields (factor_returns, F_diag, exposures, loadings, universe)
- Delete mu_source branches from `fit_window()` (~70 lines)
- Delete return estimation from `fit()` (~20 lines)
- Move covariance ABC + registry to `covariance/__init__.py`

### Phase 5: Refactor backtest + portfolio loops
- `run_walk_forward()` takes `(cov_estimator, ret_estimator, backtest_spec, data)` instead of `(cfg, data)`
- Remove mu_source dispatch from both `backtest.py` and `portfolio.py`
- Replace with single `ret_estimator.estimate()` call

### Phase 6: Write `run_experiment.py`
- Load experiment spec → build estimators → load data → run strategies
- GARCH cache sharing across strategies with same covariance spec
- Output: same parquet files as before (oos_returns, metrics, etc.)

### Phase 7: Validation
- Run the current champion config (2yr daily RA18) through both old and new pipeline
- Verify identical OOS results (Sharpe 0.896, returns, weights)
- Run at least 3 strategies from final_refinement.yaml to confirm

---

## Files to Create/Modify

| File | Action | Description |
|------|--------|-------------|
| `pipeline/specs/__init__.py` | **Create** | ExperimentSpec, load_spec() |
| `pipeline/specs/schema.py` | **Create** | CovarianceSpec, ReturnSpec, BacktestSpec, DataSpec |
| `pipeline/specs/loader.py` | **Create** | YAML/JSON parsing + deep merge |
| `pipeline/data/__init__.py` | **Create** | PipelineData dataclass |
| `pipeline/data/sp500.py` | **Create** | Move from data.py |
| `pipeline/data/transforms.py` | **Create** | Move cleaning/universe functions |
| `pipeline/covariance/__init__.py` | **Create** | ABC + registry + compatibility validation |
| `pipeline/covariance/data_factor_model.py` | **Create** | PCA-based FactorModelEstimator (from covariance_estimation_methods.py, minus mu code) |
| `pipeline/covariance/structural_factor_model.py` | **Create** | Named/economic factors (stub, raises NotImplementedError) |
| `pipeline/covariance/hybrid_factor_model.py` | **Create** | Structural + PCA residuals (stub, raises NotImplementedError) |
| `pipeline/covariance/filtering.py` | **Create** | GARCH + exposure Kalman (from filtering.py) |
| `pipeline/returns/__init__.py` | **Create** | ReturnEstimator ABC + registry |
| `pipeline/returns/cores.py` | **Create** | Numba JIT cores (moved from covariance_estimation_methods.py) |
| `pipeline/returns/factor_kalman.py` | **Create** | FactorKalmanEstimator |
| `pipeline/returns/robust_kalman.py` | **Create** | RobustKalmanEstimator |
| `pipeline/returns/dual_kalman.py` | **Create** | DualKalmanEstimator |
| `pipeline/returns/robust_dual_kalman.py` | **Create** | RobustDualKalmanEstimator |
| `pipeline/returns/luenberger.py` | **Create** | LuenbergerEstimator |
| `pipeline/returns/black_litterman.py` | **Create** | BLEstimator |
| `pipeline/returns/risk_only.py` | **Create** | RiskOnlyEstimator |
| `pipeline/optimizer.py` | **Create** | Move from portfolio.py |
| `pipeline/backtest.py` | **Rewrite** | Remove mu dispatch, accept separate estimators |
| `pipeline/portfolio.py` | **Rewrite** | Remove mu dispatch, keep metrics/LQR |
| `run_experiment.py` | **Create** | New entry point |
| `pipeline/config.py` | **Delete** | Replaced by specs/ |
| `pipeline/covariance.py` | **Delete** | Replaced by covariance/ |
| `pipeline/covariance_estimation_methods.py` | **Delete** | Split into covariance/ + returns/ |
| `pipeline/filtering.py` | **Delete** | Moved to covariance/filtering.py |
| `pipeline/data.py` | **Delete** | Moved to data/ |

---

## Verification

1. Convert `configs/final_refinement.yaml` to new experiment spec format
2. Run champion strategy (2yr daily RA18) through new pipeline
3. Compare OOS weights and returns against cached results — must be **identical** (bitwise on weights, within float tolerance on returns)
4. Run full final_refinement experiment (all 19 strategies) and compare summary table
5. Test `from_parquet_dir` by exporting current data to parquets and reloading
