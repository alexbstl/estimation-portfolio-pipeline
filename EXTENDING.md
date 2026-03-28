# Extending the Pipeline

Two independent extension points, each with a decorator registry — no dispatch tables, no config changes needed.

| What you want to add | Interface | Register in |
| --- | --- | --- |
| New return estimator | `ReturnEstimator` ABC | `pipeline/returns/__init__.py` |
| New covariance estimator | `CovarianceEstimator` ABC | `pipeline/covariance.py` |

---

## Core Contract

At each rebalance step, the pipeline calls two estimators in sequence:

```
cov_est  = cov_estimator.fit_window(train_weekly, train_daily, date, step)
ret_est  = ret_estimator.estimate(cov_est, train_weekly, train_daily, date, step)
```

Then the optimizer solves:

```
max  mu'w - (RA/2) w'Sigma w
s.t. 1'w = 1, min_pos <= w_i <= max_pos, sum(|w|) <= GE, ...
```

where `Sigma = B F B' + diag(D_diag)`.

The optimizer decomposes the quadratic form as:

```
w'Sigma w = ||F_chol B' w||^2 + ||sqrt(D_diag) * w||^2
```

All `sum_squares` calls — no `quad_form`. This is why the `CovEstimate` contract matters: `B`, `F`, and `D_diag` (a vector, not a matrix) are the three pieces the optimizer needs.

### What a return estimator can influence

| Input | How to adapt | Mechanism |
| --- | --- | --- |
| `mu` (expected returns) | Return `ReturnEstimate(mu=...)` | Direct — all estimators do this |
| `F` (factor covariance) | Set `meta["F_correction"]` to a (K, K) additive term | Backtest applies: `F += F_correction` |
| `D` (idiosyncratic variance) | Set `meta["D_correction"]` to a (N,) additive term | Backtest applies: `D += D_correction` |
| `RA` (risk aversion) | Set `meta["ra_multiplier"]` to a scalar | Backtest applies: `RA *= ra_multiplier` |

The meta-dict corrections are optional. See `adaptive_filter.py` and `l1_adaptive.py` for examples.

---

## Adding a Return Estimator

### Step 1: Create the estimator

Create a file in `pipeline/returns/` (e.g., `my_estimator.py`):

```python
import numpy as np
from pipeline.returns import ReturnEstimate, ReturnEstimator, register_return_estimator


@register_return_estimator("my_method")
class MyReturnEstimator(ReturnEstimator):
    """Exponential moving average of factor returns."""

    def __init__(self, alpha=0.5, lookback=52):
        self.alpha = alpha
        self.lookback = lookback

    @property
    def requires_factors(self) -> bool:
        # True  = needs cov_est.B, cov_est.factor_returns (Kalman, dual Kalman, etc.)
        # False = works without factor structure (BL, risk_only)
        return True

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        # cov_est fields: B, F, D_diag, factor_returns, loadings, exposures, universe
        # kwargs always includes macro=DataFrame (or None)

        factor_ret = cov_est.factor_returns  # (T_w, K) numpy array
        T, K = factor_ret.shape
        weights = np.exp(-self.alpha * np.arange(T)[::-1])
        weights /= weights.sum()
        mu_factor = weights @ factor_ret  # (K,)

        # Project to asset space: mu_asset = B @ mu_factor
        mu = cov_est.B @ mu_factor  # (N,)

        return ReturnEstimate(mu=mu, meta={"mu_factor": mu_factor})
```

**Important details:**

- `cov_est.factor_returns` shape is (T_w, K) where K might be larger than `n_factors` if the covariance estimator added residual factors (e.g., POET). Your estimator is blind to this — it just sees K columns.
- For daily factor returns, call `cov_est.get_daily_factor_returns(train_daily)` which returns `(T_d, K)`.
- `mu` must be (N,) in asset space. If you estimate in factor space, project via `cov_est.B @ mu_factor`.
- Dynamic universe: `N` may change between steps. Don't cache arrays sized to a previous step's `N`.

#### The K_primary pattern

When a covariance estimator stacks extra factors (e.g., POET residual factors), `K_total > K_primary`. Return estimators that model dynamics (Kalman filters, macro regression, etc.) should only estimate on the first `K_primary` factors — the residual factors are static and get `mu=0`.

```python
def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
    K_total = cov_est.F.shape[0]
    K = cov_est.K_primary if cov_est.K_primary is not None else K_total
    F_diag = np.diag(cov_est.F)[:K]  # only primary factor variances

    # Run dynamics on primary factors only
    mu_filtered = run_my_filter(cov_est.factor_returns[:, :K], F_diag, ...)
    mu_factor_primary = mu_filtered[-1] if len(mu_filtered) > 0 else np.zeros(K)

    # Zero-pad for stacked factors (residual factors get mu=0)
    if K < K_total:
        mu_factor = np.zeros(K_total)
        mu_factor[:K] = mu_factor_primary
    else:
        mu_factor = mu_factor_primary

    mu = cov_est.B @ mu_factor  # project through full B (N, K_total)
    return ReturnEstimate(mu=mu, meta={"mu_factor": mu_factor})
```

Simple estimators (like the EMA example above) that don't model dynamics can safely use all K factors — the stacked residual factor returns are valid observations, they just don't have persistent dynamics worth filtering.

### Step 2: Register the return estimator

Add one import to `pipeline/returns/__init__.py`:

```python
from .my_estimator import MyReturnEstimator
```

### Step 3: Use the return estimator in a spec

```yaml
returns:
  method: my_method
  params:
    alpha: 0.3
    lookback: 26
```

`build_return_estimator()` automatically drops `__init__` kwargs that the estimator doesn't accept, so the same `params` dict is safe across different estimator types.

### Macro data

The pipeline downloads 19 FRED series (rates, credit, vol, commodities, FX, activity, liquidity — see `pipeline/config.py`). Macro-aware estimators receive this via `kwargs.get("macro")`.

Pin `macro_cols` in specs for reproducibility:

```yaml
returns:
  method: macro_kalman
  params:
    macro_cols: ["treasury_10y", "vix", "wti_oil", "ovx"]
```

### CovEstimate fields your estimator receives

| Field | Shape | Description |
| --- | --- | --- |
| `B` | (N, K) | Factor loadings at window end |
| `F` | (K, K) | Factor covariance matrix |
| `D_diag` | (N,) | Idiosyncratic variances |
| `factor_returns` | (T_w, K) | Weekly factor returns (numpy array) |
| `loadings` | (N, K) | PCA loadings (for daily projection via `get_daily_factor_returns`) |
| `exposures` | (T, N, K) | Time-varying exposure matrices (or None) |
| `universe` | list[str] | Ticker names (same order as B rows) |
| `K_primary` | int or None | Number of "real" factors (e.g., PCA factors). If set, the remaining K - K_primary factors are stacked residual factors (e.g., from POET). If None, all K factors are primary. |

K may be larger than `n_factors` from config — covariance estimators can add extra factors (e.g., POET adds residual factors). The optimizer sees all K factors, but **return estimators that model dynamics (Kalman, dual Kalman, etc.) should only estimate on the first `K_primary` factors** and zero-pad the result to K_total before projecting through the full B. See the K_primary pattern below.

---

## Adding a Covariance Estimator

### Step 1: Create the estimator

Create a file (e.g., `pipeline/covariance_mymethod.py`):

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
        """In-sample fit (called once). Store what you need for estimate()."""
        pass

    def estimate(self, date) -> CovEstimate:
        """In-sample estimate at a date. Used by run_portfolio (not walk-forward)."""
        raise NotImplementedError("In-sample not implemented")

    def fit_window(self, train_weekly, train_daily, date, step) -> CovEstimate:
        """Walk-forward estimate on a training window.

        Parameters
        ----------
        train_weekly : DataFrame (T_w, N) weekly returns
        train_daily  : DataFrame (T_d, N) daily returns
        date         : current rebalance date
        step         : walk-forward step index (0, 1, 2, ...)

        Returns
        -------
        CovEstimate with B, F, D_diag at minimum.
        Populate factor_returns, loadings, universe for return estimators.
        """
        universe = train_weekly.columns
        N = len(universe)
        K = self._K

        # ... your estimation logic ...

        return CovEstimate(
            B=B,          # (N, K) factor loadings
            F=F,          # (K, K) factor covariance
            D_diag=D_diag,  # (N,) idiosyncratic variances
            factor_returns=factor_returns,  # (T_w, K) for return estimators
            loadings=loadings,             # (N, K) for daily projection
            exposures=None,                # (T, N, K) or None
            universe=list(universe),
        )

    def prepare_walk_forward(self, data, cfg, garch_cache=None):
        """Optional setup before the walk-forward loop.

        Called once with the full dataset. Use for:
        - Caching macro data for conditional F_t
        - Setting up GARCH cache for cross-strategy sharing
        """
        pass
```

### Step 2: Register the covariance estimator

Add one import at the bottom of `pipeline/covariance.py`:

```python
from .covariance_mymethod import MyCovEstimator  # noqa: E402
```

### Step 3: Wire config (if needed)

If your estimator needs custom config fields:

1. Add fields to `FilterConfig` in `pipeline/config.py`
2. Add matching fields to `CovarianceSpec` in `pipeline/specs/schema.py`
3. Forward them in `run_experiment.py` `_spec_to_pipeline_config()`

For simple estimators that only use `n_factors` and standard fields, no config changes are needed.

### Step 4: Use it in a spec

```yaml
covariance:
  method: my_cov_method
  factors:
    n_factors: 10
```

### Compatibility with return estimators

Return estimators declare `requires_factors`:

| `requires_factors` | Needs from CovEstimate | Examples |
| --- | --- | --- |
| `True` | `B`, `factor_returns` must be populated | Kalman, dual Kalman, Luenberger, macro_kalman |
| `False` | Only needs `B`, `F`, `D_diag` (for Sigma) | BL, risk_only |

If your covariance estimator doesn't produce factors (e.g., a model-free shrunk sample covariance), pair it with `requires_factors=False` estimators, or set `B=np.zeros((N,1))` and `factor_returns=np.zeros((T,1))` as stubs.

---

## The Stacking Pattern: Non-Diagonal D

The pipeline contract requires `D_diag` to be a *vector* (diagonal idiosyncratic variances). But what if your covariance estimator produces a non-diagonal residual covariance?

**Don't change the contract.** Instead, absorb the off-diagonal structure into additional factors via eigendecomposition:

```python
# D_full is (N, N) non-diagonal residual covariance
eigvals, eigvecs = np.linalg.eigh(D_full)
idx = np.argsort(eigvals)[::-1]

# Keep top M eigenvectors as "residual factors"
M = 30
L_d = eigvecs[:, idx[:M]]           # (N, M)
Lambda = np.diag(eigvals[idx[:M]])  # (M, M)

# Leftover diagonal
d_resid = np.diag(D_full) - np.diag(L_d @ Lambda @ L_d.T)
d_resid = np.maximum(d_resid, 1e-8)

# Stack with existing factors
B_aug = np.hstack([B, L_d])             # (N, K+M)
F_aug = np.block([                       # (K+M, K+M)
    [F,                np.zeros((K, M))],
    [np.zeros((M, K)), Lambda           ],
])
D_diag_new = d_resid                     # (N,)
```

Now `Sigma = B_aug @ F_aug @ B_aug' + diag(D_diag_new)` captures the off-diagonal residual structure, but the optimizer still sees the same `(B, F, D_diag)` contract with `sum_squares` decomposition — no `quad_form` needed.

**Also stack factor returns and loadings** so return estimators work:

```python
resid_factor_returns = residuals @ L_d  # (T, M)
factor_returns_aug = np.hstack([factor_returns, resid_factor_returns])
loadings_aug = np.hstack([loadings, L_d])
```

**Set `K_primary`** on the returned `CovEstimate` so return estimators know which factors have meaningful dynamics:

```python
return CovEstimate(
    B=B_aug, F=F_aug, D_diag=D_diag_new,
    factor_returns=factor_returns_aug,
    loadings=loadings_aug,
    universe=universe,
    K_primary=K,  # original factor count before stacking
)
```

Return estimators that model dynamics (Kalman, dual Kalman, macro) will use only the first `K_primary` factors for state estimation, zero-pad to `K_total`, and project through the full `B_aug`. Simple estimators (EMA, BL) can safely use all `K_total` factors.

See `pipeline/poet.py` (`absorb_into_factors`) and `pipeline/covariance_poet.py` for a complete implementation of this pattern.

---

## Example: POET Covariance Estimator

POET (Fan, Liao & Mincheva, 2013) is a concrete example of the stacking pattern. It:

1. Runs the standard PCA factor model (delegating to `FactorModelEstimator`)
2. Computes residuals `e = r - loadings @ f`
3. Soft-thresholds the residual *correlation* matrix (matching R CRAN POET defaults)
4. Absorbs the thresholded off-diagonal structure into M additional factors
5. Returns augmented `CovEstimate(B_aug, F_aug, D_diag_new)`

```yaml
covariance:
  method: poet
  factors:
    n_factors: 10
  poet_C: 0.5                    # threshold constant (higher = sparser)
  poet_n_resid_factors: null      # auto-select (or set e.g. 30)
```

The pipeline sees K_total = 10 + M factors. The optimizer, Kalman filters, and everything downstream is completely blind to the POET layer.

---

## Tips

- **GARCH cache**: If your covariance estimator uses GARCH, accept `garch_cache` in `prepare_walk_forward()` to share fits across strategies with matching parameters.
- **Numba cores**: For performance-critical inner loops, see `pipeline/returns/cores.py` for `@njit(cache=True)` Kalman implementations.
- **Short-window adaptive parameters**: For time-varying relationships (e.g., macro to factor mappings), consider `phi_window` and `phi_decay` patterns from `macro_kalman.py`.
- **Dynamic universe**: The backtest runs on a per-step active sub-universe. `N` may change between steps. Don't cache state arrays sized to a previous step's `N`.
- **Composing estimators**: POET delegates to `FactorModelEstimator` internally. This is a clean pattern — your new covariance estimator can wrap an existing one and post-process its output.

---

## Price Data Sources

The pipeline supports three price data sources, configured via `price_source` in the spec's `data:` section or `DataConfig`:

| Source | Auth | History | Notes |
|--------|------|---------|-------|
| `ibkr` (default) | Client Portal Gateway + browser auth | Full (depends on account) | Requires local Gateway running |
| `alpaca` | `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` env vars | ~2016–present (IEX feed) | No local process needed; auto-backfills older data from yfinance |
| `yfinance` | None | Full | Free, rate-limited |

All three produce the same `prices.parquet` → returns → backtest flow. When `alpaca` or `ibkr` can't provide full history back to `start_date`, the pipeline automatically merges yfinance (older) + broker API (recent).

Alpaca key variants: `ALPACA_PAPER_API_KEY`/`ALPACA_PAPER_SECRET_KEY` for paper, `ALPACA_LIVE_API_KEY`/`ALPACA_LIVE_SECRET_KEY` for live, with `ALPACA_API_KEY`/`ALPACA_SECRET_KEY` as fallback. Set `alpaca_paper: false` in the spec for live keys.

```yaml
experiment:
  data:
    source: sp500
    start_date: "2010-01-01"
    price_source: alpaca       # or ibkr, yfinance
    alpaca_paper: true          # use paper API keys
```

---

## Tutorial

See `Tutorial.ipynb` for a complete worked example that implements a custom momentum return estimator and an exponentially-weighted sample covariance estimator, writes a spec, and runs a backtest.
