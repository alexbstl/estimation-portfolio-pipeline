# How to Extend the Pipeline

There are three independent extension points, each with a clear interface:

| What you want to add | Interface to implement | Files to touch |
|---|---|---|
| New return estimator | `mu_source` + `CovEstimate` field | `config.py`, `covariance.py`, `backtest.py`, `portfolio.py` |
| New covariance estimator | `CovarianceEstimator` ABC | `covariance.py` (`build_estimator`) |
| New portfolio strategy | `strategy` Literal | `config.py`, `portfolio.py`, `backtest.py` |

---

## Data flow

```text
Data (prices, macro)
  └─► Factors (PCA)
        └─► Filtering (GARCH/GJR-GARCH + exposure estimation)
              └─► CovarianceEstimator.fit_window()
                    └─► CovEstimate(B, F, D_diag, mu_*)
                          └─► solve_optimization()  →  weights
                                └─► [optional] LQR smoothing (smooth_oos=True)
                                      └─► backtest returns + metrics
```

At each rebalance step, `fit_window()` receives a training window of returns and
produces a `CovEstimate`. The backtest loop reads the `mu_source` config field to
pick which `mu_*` field to use as the expected-return vector `μ`, then calls the
parametric cvxpy solver.

---

## 1. Adding a new return estimator (`mu_source`)

A return estimator produces `μ ∈ ℝ^N` (expected asset returns) at each rebalance.
Everything else — covariance, constraints, optimization — stays the same.

> **Important:** Only create a new `mu_source` for a genuinely new mathematical
> formulation (different state-space, different noise model, etc.). To test
> hyperparameter variants of an existing estimator, use the kwargs override
> pattern in `compare_strategies.ipynb` instead — see
> [Comparing parameter variants](#comparing-parameter-variants) below.

### Step 1 — Add a config dataclass

```python
# pipeline/config.py

@dataclass
class MyEstimatorConfig:
    my_param: float = 0.5
    burn_in: int = 52
```

Add it to `PortfolioConfig`:

```python
@dataclass
class PortfolioConfig:
    mu_source: Literal[..., "my_estimator"] = "bl"   # add to Literal
    my_estimator: MyEstimatorConfig = field(default_factory=MyEstimatorConfig)
    ...
```

### Step 2 — Add a field to `CovEstimate`

```python
# pipeline/covariance.py

@dataclass
class CovEstimate:
    B: np.ndarray
    F: np.ndarray
    D_diag: np.ndarray
    mu_factor: np.ndarray = None
    mu_factor_robust: np.ndarray = None
    mu_asset: np.ndarray = None
    mu_asset_dk: np.ndarray = None
    mu_asset_robust_dk: np.ndarray = None
    mu_my_estimator: np.ndarray = None   # ← add this
```

### Step 3 — Implement the estimator function

```python
# pipeline/covariance_estimation_methods.py

def run_my_estimator(factor_returns_arr, cfg) -> np.ndarray:
    """Returns (T, K) array of estimated expected factor returns.

    T is the number of timesteps in the input window — the full filtered
    sequence is always returned, but callers use it differently:
      - fit()        stores the full array; estimate(date) indexes row t
      - fit_window() only uses the last row [-1] (estimate at window end)
    """
    T, K = factor_returns_arr.shape
    result = np.zeros((T, K))
    # ... your logic here ...
    return result
```

The output is in **factor space** `(T, K)`. It gets projected to asset space
via `μ_asset = B_t @ μ_factor` in the backtest loop. If your estimator works
directly in asset space `(T, N)`, store it in a separate `mu_asset_*` field
(see how `luenberger` and `dual_kalman` do it) and set it directly.

### Step 4 — Wire into `FactorModelEstimator`

In `fit()` (pre-compute for in-sample):

```python
mec = cfg.portfolio.my_estimator
self._mu_my_all = run_my_estimator(factor_arr, mec)
```

In `estimate()` (return for a specific date):

```python
mu_my = None
if t is not None and t < self._mu_my_all.shape[0]:
    mu_my = self._mu_my_all[t]
return CovEstimate(..., mu_my_estimator=mu_my)
```

In `fit_window()` (walk-forward, only compute what's needed):

```python
elif mu_source == "my_estimator":
    mec = cfg.portfolio.my_estimator
    mu_filtered = run_my_estimator(factor_arr, mec)
    mu_my = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(K)
    # zero out all other mu fields
    mu_factor = np.zeros(K); mu_factor_robust = np.zeros(K)
    mu_asset = np.zeros(N); mu_asset_dk = np.zeros(N)
    mu_asset_robust_dk = np.zeros(N)

return CovEstimate(..., mu_my_estimator=mu_my, ...)
```

> **Important:** Every branch in `fit_window()` must set **all** `mu_*` fields
> (zero them out for the ones not used). If you add a new field to `CovEstimate`,
> add it to every existing branch too. Current fields to zero:
> `mu_factor`, `mu_factor_robust`, `mu_asset`, `mu_asset_dk`, `mu_asset_robust_dk`.

### Step 5 — Handle it in the backtest and portfolio loops

Both `pipeline/backtest.py` and `pipeline/portfolio.py` have the same `mu_source`
dispatch block. Add your case to both:

```python
# pipeline/backtest.py  AND  pipeline/portfolio.py

elif pc.mu_source == "my_estimator" and est.mu_my_estimator is not None:
    mu = est.B @ est.mu_my_estimator   # factor-space → asset-space
```

### Step 6 — Export and add to config

```python
# pipeline/__init__.py
from .config import ..., MyEstimatorConfig
__all__ = [..., "MyEstimatorConfig"]
```

Add the new estimator to your YAML comparison config:

```yaml
# configs/default_comparison.yaml
defaults:
  my_estimator:
    my_param: 0.5
    burn_in: 52

strategies:
  My Estimator:
    mu_source: my_estimator
```

Update `_build_pipeline_config()` in `run_comparison.py` to parse the new
config section, following the pattern of existing estimators.

Alternatively, create a standalone run script:

```python
# run_my_estimator.py
from pipeline import PipelineConfig, MyEstimatorConfig, ...

config = PipelineConfig(
    portfolio=PortfolioConfig(
        mu_source="my_estimator",
        my_estimator=MyEstimatorConfig(my_param=0.5),
        ...
    ),
    ...
)
result = run_pipeline(config, output_dir="./output", skip_data_collection=True)
```

---

## 2. Adding a new covariance estimator

The covariance estimator controls `(B, F, D_diag)` — the factor loading matrix,
factor covariance, and idiosyncratic variances. It does not care about `mu_source`;
that is handled separately on top of whatever `(B, F, D_diag)` it produces.

### Implement the ABC

```python
# pipeline/covariance.py

class MyCovarEstimator(CovarianceEstimator):
    """Example: diagonal sample covariance (no factor structure)."""

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K = cfg.factors.n_factors

    @property
    def n_factors(self) -> int:
        return self._K

    def fit(self, cfg, data, factors, filtered) -> None:
        """Called once on the full dataset before in-sample estimation."""
        self._universe = filtered["common_tickers"]
        # store whatever you need for estimate()

    def estimate(self, date) -> CovEstimate:
        """In-sample point estimate for a given date."""
        N = len(self._universe)
        K = self._K
        return CovEstimate(
            B=np.eye(N, K),
            F=np.eye(K),
            D_diag=np.ones(N) * 1e-4,
        )

    def prepare_walk_forward(self, data: dict, cfg: PipelineConfig):
        """Optional setup called once before the walk-forward loop."""
        pass

    def fit_window(self, train_weekly, train_daily, date, step) -> CovEstimate:
        """Walk-forward: re-estimate on a training window, return estimate at window end."""
        N, K = train_weekly.shape[1], self._K
        cov = np.cov(train_weekly.T)
        D_diag = np.diag(cov)
        return CovEstimate(
            B=np.eye(N, K),
            F=np.eye(K),
            D_diag=D_diag,
        )
```

### Register with the decorator

```python
from pipeline.covariance import register_estimator, CovarianceEstimator, CovEstimate

@register_estimator("my_method")
class MyCovarEstimator(CovarianceEstimator):
    ...
```

That's it. No changes to `build_estimator` or any other source file. The decorator
adds the class to `_ESTIMATOR_REGISTRY` immediately when the class is defined —
whether that's in the package source, a script, or a notebook cell.

### Use it

```python
config = PipelineConfig(
    filtering=FilterConfig(
        covariance_method="my_method",   # selects your estimator
        ...
    ),
    ...
)
```

The `covariance_method` string is the only config change needed. Everything
downstream (backtest loop, optimizer) consumes `(B, F, D_diag)` generically.

---

## 3. Adding a new portfolio strategy

A strategy controls how equilibrium weights `w_eq` are computed. These feed
into the BL implied return `μ_BL = λ · Σ · w_eq`, which anchors the optimizer
when `mu_source="bl"`. For non-BL sources the strategy only affects the
optimization constraints, not `μ` itself.

### Step 1 — Add to the `strategy` Literal

```python
# pipeline/config.py

@dataclass
class BacktestConfig:
    strategy: Literal["mktcap", "equal", "minvar", "meanvar", "tracking", "my_strategy"] = "mktcap"
```

### Step 2 — Add equilibrium weight computation

```python
# pipeline/portfolio.py

def get_equilibrium_weights(strategy, tickers, prices, Sigma):
    ...
    elif strategy == "my_strategy":
        # compute w_eq ∈ ℝ^N, sums to 1
        w = my_weight_function(tickers, prices, Sigma)
        return w
```

That's it for most strategies. The optimizer objective, constraints, and
`mu_source` handling are all unchanged — they just see a different `w_eq`.

### Special case: strategy needs per-step data

If your strategy needs information that isn't available in `get_equilibrium_weights`
(e.g., a time-varying signal), handle it directly in the backtest loop:

```python
# pipeline/backtest.py  (inside the walk-forward loop)

if bc.strategy == "my_strategy":
    w_eq = my_signal_function(date, data, ...)
    mu = pc.lambda_ra * Sigma_t @ w_eq
```

---

## 4. Comparing parameter variants

To compare hyperparameter variants of an existing estimator (e.g., different
`q_mu` for dual Kalman), do **not** create a new `mu_source`. Instead, add
a new strategy entry in the YAML config that overrides the relevant parameters:

```yaml
# configs/default_comparison.yaml

strategies:
  Dual Kalman:
    mu_source: dual_kalman

  DK GJR 2yr qmu=1e-4:
    mu_source: dual_kalman
    garch:
      o: 1
    window_weeks: 104
    garch_refit_freq: 4
    exposure:
      burn_in: 52
    dual_kalman:
      q_mu: 1.0e-4
      burn_in: 26
```

Each strategy inherits all `defaults` from the config and overrides only what
differs. The deep merge is recursive — nested dicts like `garch` and
`dual_kalman` merge field-by-field, so you only need to specify the fields
that change.

This avoids the boilerplate of a new `mu_source` (config class, CovEstimate
field, fit/estimate/fit_window branches, dispatch in backtest+portfolio) for
what is mathematically the same estimator with different parameters.

---

## 5. LQR smoothing

LQR post-processing is off by default (`BacktestConfig.smooth_oos=False`).
When enabled, it applies a discrete-time LQR controller to smooth the raw OOS
weight sequence, penalizing trade size relative to tracking the optimizer output.

To enable:

```python
backtest=BacktestConfig(
    smooth_oos=True,           # enable LQR smoothing
    ...
),
portfolio=PortfolioConfig(
    q_track=1.0,               # tracking cost (higher = track optimizer more closely)
    r_trade=10.0,              # trade cost (higher = smoother, more lag)
    lqr_lambda=0.0,            # risk aversion in LQR cost (>0 adds Σ penalty)
    ...
),
```

When `lqr_lambda > 0`, the LQR cost includes a portfolio-variance term
`x'(q_track·I + lqr_lambda·Σ)x`, which tilts weights away from high-variance
positions. This is intended for regime-switching experiments where the LQR risk
aversion is modulated by a volatility regime indicator.

---

## Checklist

### New `mu_source`

- [ ] Config dataclass + add to `PortfolioConfig` and `mu_source` Literal
- [ ] New field in `CovEstimate`
- [ ] Estimator function (in `covariance_estimation_methods.py`)
- [ ] `FactorModelEstimator.fit()` — pre-compute in-sample
- [ ] `FactorModelEstimator.estimate()` — return field
- [ ] `FactorModelEstimator.fit_window()` — add branch, zero other fields in all branches
- [ ] `backtest.py` dispatch
- [ ] `portfolio.py` dispatch
- [ ] Export from `pipeline/__init__.py`
- [ ] Add to YAML config (`configs/default_comparison.yaml`) + `_build_pipeline_config()` in `run_comparison.py`

### New `CovarianceEstimator`

- [ ] Implement `CovarianceEstimator` ABC (all four methods)
- [ ] Register with `@register_estimator("my_method")`
- [ ] Use via `FilterConfig(covariance_method="my_method")`

### New `strategy`

- [ ] Add to `BacktestConfig.strategy` Literal
- [ ] Add to `get_equilibrium_weights` in `portfolio.py`
- [ ] If needed: handle in backtest loop directly

### Parameter variant (no new `mu_source`)

- [ ] Add strategy entry to YAML config (e.g., `configs/default_comparison.yaml`)
- [ ] Override only the fields that differ from defaults
