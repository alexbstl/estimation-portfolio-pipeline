# Extending the Pipeline

There are two independent extension points, each with a clear interface:

| What you want to add | Interface | Files to touch |
| --- | --- | --- |
| New return estimator | `ReturnEstimator` ABC | One file in `pipeline/returns/` |
| New covariance estimator | `CovarianceEstimator` ABC | One file in `pipeline/covariance_estimation_methods.py` (or new module) |

Both use a decorator registry pattern — no dispatch tables, no config changes.

### What the optimizer sees

At each rebalance step, the optimizer solves:

```
max  mu'w - (RA/2) w'Sigma w    s.t. 1'w = 1, min_pos <= w_i <= max_pos, + constraints
```

where `Sigma = B F B' + diag(D)`. When `long_only: true` (default), `min_pos = 0`. When `long_only: false`, `min_pos` defaults to `-max_position` but can be set independently via `min_position` (e.g., `-0.01` for limited short-selling). A return estimator can influence **four inputs** to this objective:

| Input | How to adapt | Mechanism |
| --- | --- | --- |
| `mu` (expected returns) | Return `ReturnEstimate(mu=...)` | Direct — all estimators do this |
| `F` (factor covariance) | Set `meta["F_correction"]` to a (K, K) additive term | Backtest applies: `F += F_correction` |
| `D` (idiosyncratic variance) | Set `meta["D_correction"]` to a (N,) additive term | Backtest applies: `D += D_correction` |
| `RA` (risk aversion) | Set `meta["ra_multiplier"]` to a scalar | Backtest applies: `RA *= ra_multiplier` |

The meta-dict corrections are optional — only set them if your estimator has a reason to adjust covariance or risk aversion. See `adaptive_filter.py` and `l1_adaptive.py` for examples.

---

## Adding a Return Estimator

### 1. Create the estimator

Create a file in `pipeline/returns/` (e.g., `my_estimator.py`):

```python
import numpy as np
from pipeline.returns import ReturnEstimate, ReturnEstimator, register_return_estimator


@register_return_estimator("my_method")
class MyReturnEstimator(ReturnEstimator):
    """My custom return estimator."""

    def __init__(self, alpha=0.5, lookback=52):
        self.alpha = alpha
        self.lookback = lookback

    @property
    def requires_factors(self) -> bool:
        # Return False if this works without factor structure (like BL).
        # Return True if it needs cov_est.B, cov_est.factor_returns, etc.
        return True

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        # cov_est: CovEstimate with B, F, D_diag, factor_returns, loadings, exposures, universe
        # train_weekly: DataFrame (T_w, N) weekly returns for training window
        # train_daily: DataFrame (T_d, N) or None
        # date: current rebalance date
        # step: walk-forward step index
        # kwargs: additional data (e.g., macro=DataFrame of FRED series)

        # Example: exponential moving average of factor returns
        factor_ret = cov_est.factor_returns  # (T_w, K) numpy array
        T, K = factor_ret.shape
        weights = np.exp(-self.alpha * np.arange(T)[::-1])
        weights /= weights.sum()
        mu_factor = weights @ factor_ret  # (K,)

        # Project to asset space
        mu = cov_est.B @ mu_factor  # (N,)

        return ReturnEstimate(mu=mu, meta={"mu_factor": mu_factor})
```

### 2. Register it

Add an import to `pipeline/returns/__init__.py`:

```python
from .my_estimator import MyReturnEstimator
```

### 3. Use it in a spec

```yaml
returns:
  method: my_method
  params:
    alpha: 0.3
    lookback: 26
```

That's it. The backtest loop will call `est.estimate(cov_est, ..., macro=macro)` and use the returned `mu`. The `**kwargs` always includes `macro` (a DataFrame of FRED macro series, or None if unavailable).

### Macro data and `macro_cols`

The pipeline downloads 19 FRED series (rates, credit, vol, commodities, FX, activity, liquidity — see `pipeline/config.py` for the full list). By default, macro-aware estimators (`macro_kalman`, `l1_adaptive`) use all columns except CPI.

**Important**: if you add new FRED series to `config.py`, existing experiment specs that don't specify `macro_cols` will silently pick up the new series on re-run, changing results. To ensure reproducibility, pin `macro_cols` in your spec to the exact series the experiment was designed for:

```yaml
returns:
  method: macro_kalman
  params:
    macro_cols: ["treasury_10y", "treasury_2y", "inflation_breakeven", "vix", "wti_oil", "ovx"]
```

To use the full expanded dataset, omit `macro_cols` (or set it to `null`).

### Key fields on CovEstimate

| Field | Shape | Description |
| --- | --- | --- |
| `B` | (N, K) | Factor loadings at window end |
| `F` | (K, K) | Factor covariance matrix |
| `D_diag` | (N,) | Idiosyncratic variances |
| `factor_returns` | (T_w, K) | Weekly factor returns (numpy array) |
| `loadings` | (N, K) | PCA loadings (for daily projection) |
| `exposures` | (T, N, K) | Time-varying exposure matrices |
| `universe` | list[str] | Ticker names (same order as B rows) |

For daily factor returns, call `cov_est.get_daily_factor_returns(train_daily)` which returns `(T_d, K)`.

---

## Adding a Covariance Estimator

### 1. Create the estimator

```python
import numpy as np
import pandas as pd
from pipeline.covariance import register_estimator, CovarianceEstimator, CovEstimate
from pipeline.config import PipelineConfig


@register_estimator("my_cov_method")
class MyCovEstimator(CovarianceEstimator):
    """Custom covariance estimator."""

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._K = cfg.factors.n_factors

    @property
    def n_factors(self) -> int:
        return self._K

    def fit(self, cfg, data, factors, filtered):
        """In-sample fit (called once). Store what you need."""
        pass

    def estimate(self, date) -> CovEstimate:
        """In-sample estimate at a date. Used by run_portfolio."""
        raise NotImplementedError("In-sample not implemented")

    def fit_window(self, train_weekly, train_daily, date, step) -> CovEstimate:
        """Walk-forward estimate on a training window.

        Must return a CovEstimate with at minimum: B, F, D_diag.
        For return estimators that need factors, also set factor_returns,
        loadings, exposures, and universe.
        """
        universe = train_weekly.columns
        N = len(universe)
        K = self._K

        # Your covariance estimation logic here...
        # Example: simple shrunk sample covariance
        ret = train_weekly.fillna(0).values
        T = ret.shape[0]
        sample_cov = (ret.T @ ret) / T

        # Diagonal extraction (no factor structure)
        D_diag = np.diag(sample_cov)
        B = np.zeros((N, K))  # or None for factorless
        F = np.eye(K) * 1e-4

        return CovEstimate(
            B=B, F=F, D_diag=D_diag,
            factor_returns=None,
            loadings=None,
            exposures=None,
            universe=list(universe),
        )

    def prepare_walk_forward(self, data, cfg, garch_cache=None):
        """Optional setup before the walk-forward loop."""
        pass
```

### 2. Register it

Import the class somewhere that gets loaded (e.g., add to `pipeline/covariance.py` at the bottom):

```python
from .my_cov_module import MyCovEstimator  # noqa: E402
```

### 3. Use it

Set `covariance_method: "my_cov_method"` in `FilterConfig` or the `method` field under `covariance` in a spec.

### Compatibility with return estimators

Return estimators that have `requires_factors = True` (Kalman, dual Kalman, Luenberger) need `CovEstimate.factor_returns` and `CovEstimate.B` to be populated. If your covariance estimator doesn't produce factors, pair it with `bl` or `risk_only` (which have `requires_factors = False`).

---

## Tips

- **Parameter filtering**: `build_return_estimator()` automatically drops `__init__` kwargs that the estimator doesn't accept. You can safely use the same `params` dict across different estimator types in a spec.
- **GARCH cache**: If your covariance estimator uses GARCH, accept `garch_cache` in `prepare_walk_forward()` to share fits across strategies with matching parameters.
- **Numba cores**: For performance-critical inner loops, see `pipeline/returns/cores.py` for examples of `@njit(cache=True)` Kalman implementations.
- **Testing**: Add tests to `tests/test_returns.py` — create a mock `CovEstimate` with small arrays and verify your estimator produces reasonable output.
- **Macro-aware estimators**: See `macro_kalman.py` for a clean example of an estimator that uses exogenous macro data via `kwargs.get("macro")`. Key patterns: resample macro to weekly, standardize, fit a sparse mapping via Lasso, align dates carefully (use lagged macro for predictive relationships).
- **Short-window adaptive parameters**: For time-varying relationships (e.g., macro→factor mappings), consider `phi_window` and `phi_decay` patterns from `macro_kalman.py`. Fitting on a short rolling window with exponential decay captures regime-dependent relationships without explicit regime identification.
- **Dynamic universe**: The backtest runs on a per-step active sub-universe (S&P 500 members with sufficient data in the training window). Return estimators receive `train_weekly` sliced to active tickers — `N` may change between steps. Don't cache state arrays sized to a previous step's `N`; use the dimensions from the current `cov_est` and `train_weekly`.

---

## Tutorial

See `Tutorial.ipynb` for a complete worked example that implements a custom momentum return estimator and an exponentially-weighted sample covariance estimator, writes a spec, and runs a backtest.
