# Extending the pipeline

Six extension points, each a decorator registry. Nothing else needs editing: no dispatch table, no
`if method == ...`.

| What you add | Base class | Decorator | Selected by |
| --- | --- | --- | --- |
| One covariance component | `FactorModel`, `ExposureEstimator`, `FactorCovEstimator`, `IdioVarEstimator`, `ResidualStructure` | `@register_factor_model`, `@register_exposure_estimator`, `@register_factor_cov`, `@register_idio_estimator`, `@register_residual_structure` | `covariance.<section>.method` |
| A whole covariance estimator | `CovarianceEstimator` | `@register_estimator` | `covariance.method` |
| A return estimator | `ReturnEstimator` (or `FactorStateEstimator`) | `@register_return_estimator` | `returns.method` |
| A named preset | — | `@register_estimator` in `presets.py` | `covariance.method` |
| A frame shrinkage | — (a plain function) | `@register_frame_shrinkage` | `covariance.frame.shrink` |

The contract the whole pipeline is built on:

```
cov_est = cov_estimator.fit_window(train_weekly, train_daily, date, step)   -> CovEstimate
basis   = AlphaBasis.from_cov_estimate(cov_est)      # or from a returns.basis fit
ret_est = ret_estimator.estimate(cov_est, train_weekly, train_daily, date, step,
                                 basis=basis, macro=...)                    -> ReturnEstimate
Sigma   = B F B' + diag(D_diag)
```

`D_diag` is a **vector**, not a matrix, because the optimizer writes the quadratic form as
`||F_chol B' w||^2 + ||sqrt(D_diag) * w||^2` — two `sum_squares` terms, no `quad_form`. If your
estimator produces a non-diagonal residual covariance, do not change the contract: absorb the
off-diagonal structure into extra stacked factors (see *Stacking* below).

---

## 1. Add a covariance component

Most extensions replace one step. Subclass the component's ABC, decorate it, and select it by name.

```python
# pipeline/estimation/my_factor_cov.py
import numpy as np
from pipeline.estimation import FactorCovEstimator, register_factor_cov


@register_factor_cov("decay")
class DecayFactorCov(FactorCovEstimator):
    """Geometrically weighted covariance of the window's factor returns."""

    def __init__(self, lam: float = 0.97):
        self.lam = lam

    def prepare(self, data: dict, cache=None) -> None:
        """Optional. Called once with the full data dict before the walk-forward loop.

        `cache` is the shared fit cache; ignore it unless the fits are expensive.
        """

    def estimate(self, fit, date, train_daily=None) -> np.ndarray:
        """Return F (K, K). `fit` is the FactorFit the factor model produced.

        `train_daily` is the window's daily returns, for dynamics that need more
        than 104 observations: `fit.daily_factor_returns(train_daily)` projects
        them onto the factors, and a weekly variance is 5 x a daily one.
        """
        fr = fit.factor_returns.values                     # (T, K)
        w = self.lam ** np.arange(len(fr))[::-1]
        w /= w.sum()
        x = fr - np.average(fr, axis=0, weights=w)
        return (x * w[:, None]).T @ x / (1 - (w ** 2).sum())
```

Import the module once so the decorator runs (the built-ins are pulled in by
`pipeline/estimation/__init__.py`), then select it:

```yaml
covariance:
  method: factor_model            # fully explicit composition
  factor_model:  { method: pca, n_factors: 10 }
  exposure:      { method: raw }
  factor_cov:    { method: decay }
  idiosyncratic: { method: garch }
```

`method: factor_model` reads every component from the spec. Any preset works too — `pca` and `poet`
fix only the factor model (and, for `poet`, the residual step), so `method: pca` with
`factor_cov: { method: decay }` is equally valid.

**Passing parameters from YAML.** A component is built from its sub-spec: every sub-spec field whose
name matches an `__init__` keyword is passed through, and `method` is dropped. Keys the sub-spec
dataclass does not declare are *not* discarded — the loader collects them into that block's `params`
mapping, and `instantiate` flattens `params` back into the keyword arguments. So `lam` is settable
with no schema change, either way round:

```yaml
factor_cov: { method: decay, lam: 0.9 }              # undeclared key -> params
factor_cov: { method: decay, params: { lam: 0.9 } }  # or spell params out
```

A declared field wins over a `params` key of the same name — it is the explicit one. Declaring the
field in `FactorCovSpec` ([`pipeline/specs/schema.py`](pipeline/specs/schema.py)) is still worth it
for a parameter you will keep, since the schema then documents its default; `params` is for
everything else.

A keyword the constructor does not accept is dropped, and the drop **warns** — naming the class, the
dropped keys and what it does accept — so a typo (`lamb: 0.9`) or a setting that will silently not
apply is visible instead of mysterious. The one silent case is a declared sub-spec field still at its
dataclass default: deep-merged specs always carry settings meant for other implementations (`q_scale`
reaching `OLSExposures`, say), and those are noise, not mistakes.

The other five components follow the same shape:

| ABC | Method to implement |
| --- | --- |
| `FactorModel` | `fit(train_weekly) -> FactorFit`, plus a `n_factors` property |
| `ExposureEstimator` | `estimate(train_weekly, fit, obs_var_weekly) -> (B_t, exposures_or_None)` |
| `FactorCovEstimator` | `estimate(fit, date, train_daily=None) -> F`, and optionally `meta(fit, date) -> dict` for what it did at this step (`vix` reports `vix_ratio` and its log scales) |
| `IdioVarEstimator` | `estimate(train_weekly, train_daily, fit, date, step) -> (D_diag, panel_or_None)` |
| `ResidualStructure` | `absorb(fit, B, F) -> (B_aug, F_aug, factor_returns_aug, loadings_aug)` |
| `Calibration` | `apply(est, train_weekly, date) -> None` (rescales `est.F` / `est.D_diag` in place, records in `est.meta`) |

A `FactorFit` may also carry `exposure_path` (T, N, K), the model's own path of loadings, which the
`raw` exposure estimator passes through instead of broadcasting the final ones (`pca_kalman` and
`characteristic` do this), `daily_factor_fn`, its own daily projection, `realized_factor_fn`, its
own answer for one week's factor returns (see below), and `meta`, a dict copied
onto `CovEstimate.meta` — the backtest writes its `r2_*` keys into the risk diagnostics
(`characteristic` reports the explained variance of its cross-sectional regression there).

`exposure_path` is **what each week's factor returns are the coefficients of**, which is not always
what `loadings` is. The characteristic model under its default `exposure_timing: lagged` regresses
week t on the exposures of t-1, so `exposure_path[-1]` is one week behind `loadings` on purpose:
the path is paired with the factor returns (the Luenberger observer and `AlphaBasis.exposures`
both do that), while `loadings` is the matrix `Sigma` is applied to and is always the window-end
exposures, known at T and forecasting T+1. A model in that position also sets `factor_live_now`
(below), because "which columns exist now" is then a question about `loadings`, not about the last
regression. A model whose regression and forecast read the same matrix reports neither and nothing
changes.

A `FactorFit` may also carry `blocks`, a list of `(slice, diagonal_only)` pairs saying that factors
in different blocks are uncorrelated by construction and that a `diagonal_only` block keeps only its
variances. Every `FactorCovEstimator` imposes it through `factor_cov._apply_blocks`, so a model that
reports blocks gets the structure honoured by `sample`, `vix`, `ewma`, `ogarch` and `dcc` alike —
there is nothing to add per estimator.

Since the characteristic model grew a third block (its sub-industry columns, on by default
since 2026-09-19), blocks also carry an optional **label** each: `block_labels`, parallel to `blocks`, one of `named`, `industry` or
`pca`. An estimator that only imposes the *shape* of F ignores them and keeps unpacking
`(slice, diagonal_only)`; one that treats blocks differently reads `FactorFit.labeled_blocks`, which
yields `(slice, diagonal_only, label)` — `VixScaledFactorCov` does, to give each block its own VIX
exponent. All three labels are now live there: since 2026-09-20 the calm-side exponent (and, for
symmetry, the tail one) resolves `named`, `industry` and `pca` separately, so a model that reports
an `industry` block gets a different calm response from the one the `named` block gets, and the
`vix_*` diagnostics carry one `vix_scale_<label>` per labelled block instead of a fixed
named/pca pair. The *body* exponent still gives `industry` whatever `named` gets.
**A fit that reports no labels is labelled by position**: first block `named`, the rest
`pca`. That is exactly the rule the VIX estimator applied when it keyed on the block index, so a
model written before labels existed needs no change. Set `block_labels` only when the positional rule
would say the wrong thing — for instance a named block that is not first, or (as here) two blocks
that are both named factors but want different covariance shapes.

A model whose factor **columns switch on and off** — dummies, whose column is all zero at a date
with nobody in it — sets `factor_live`, a boolean `(T, K)` mask of which weeks each column existed
in. A dead week's factor return is a structural zero, and averaging it into a variance is averaging
in a week the factor did not exist. `sample`, `ewma` and `vix` estimate a **diagonal-only** block's
variances over each column's live weeks (`factor_cov.apply_live_weeks`), and
`backtest.risk_diagnostics_row` writes NaN for a factor dead at the window end
(`FactorFit.live_now` -> `CovEstimate.factor_live`) so the per-factor bias is not a ratio of two
artefacts. `live_now` is the last row of `factor_live` unless the fit also sets `factor_live_now`,
which is for the case above — the last regression ran on a different matrix from the forecast, and
a dummy column can be live in one and dead in the other. Report `None` — the default — if your columns are fixed; `FactorFit.live_block(sl)` also
returns `None` for a block with no dead week, so the correction is a no-op bit for bit rather than
merely numerically. A *full* block's dead columns are left alone deliberately: its entries are
covariances, and a pairwise-complete covariance need not be PSD.

`FactorFit.realize_factor_returns(r_next)` is what the risk diagnostics score `diag(F)` against:
the factor returns *this model* would assign to one week's cross-section with the window-end
exposures held fixed. The default is the projection `r_next @ loadings`, which is exact for
orthonormal loadings; a model whose loadings are not orthonormal sets `realized_factor_fn`
(taking a Series on `universe`) to its own answer, exactly as `daily_factor_fn` overrides the
daily projection.

`FactorModel`, `FactorCovEstimator` and `IdioVarEstimator` all get an optional
`prepare(data, cache=None)`, where `cache` is the shared fit cache (`pipeline/cache.py`); a tuple
key's first part names the subdirectory the entries are filed under. Registering the same name
twice in any of these six registries raises `ValueError`.

---

## 2. Add a whole covariance estimator

When the estimate does not decompose into those six steps, register a `CovarianceEstimator`
directly. The registry passes the `CovarianceSpec` to a **builder function**; register a function,
not the class, and read what you need off the spec.

```python
import numpy as np
from pipeline.estimation import CovarianceEstimator, CovEstimate, register_estimator


class DiagonalCov(CovarianceEstimator):
    """Sample variances only — no factor structure, a stub B/F to satisfy the contract."""

    def __init__(self, n_factors=10, floor=1e-6):
        self._K = n_factors
        self._floor = floor

    @property
    def n_factors(self) -> int:
        """Nominal factor count — used only for the minimum-universe check."""
        return self._K

    def prepare_walk_forward(self, data: dict, cache=None) -> None:
        """Optional. Called once with the full data dict and the shared fit cache."""

    def fit_window(self, train_weekly, train_daily, date, step) -> CovEstimate:
        universe = list(train_weekly.columns)
        N, T = len(universe), len(train_weekly)
        D_diag = np.maximum(train_weekly.fillna(0).var(axis=0, ddof=1).values, self._floor)
        return CovEstimate(
            B=np.zeros((N, 1)), F=np.eye(1) * 1e-12, D_diag=D_diag,
            factor_returns=np.zeros((T, 1)), loadings=np.zeros((N, 1)),
            exposures=None, universe=universe, K_primary=1,
        )


@register_estimator("diagonal_only")
def _diagonal_only(spec):
    """spec is the resolved CovarianceSpec for this strategy."""
    return DiagonalCov(n_factors=spec.factor_model.n_factors,
                       floor=spec.params.get("floor", 1e-6))
```

```yaml
covariance:
  method: diagonal_only
  factor_model: { n_factors: 10 }
  floor: 1.0e-6          # unrecognised keys under `covariance:` become spec.params
```

You *can* decorate the class instead, but then it is constructed like a component: it receives the
`CovarianceSpec`'s **fields** as keyword arguments (`factor_model`, `exposure`, `params`, ...)
filtered to its `__init__` signature — never the spec object itself. A class whose `__init__` takes a
single `spec` argument therefore raises `TypeError` at build time. The function form above avoids the
whole question, and is what the built-in presets use.

An estimator without real factors must be paired with a return estimator whose `requires_factors` is
`False` (`bl`, `risk_only`); the factor-space estimators need `B` and `factor_returns` populated.

### Stacking: absorbing non-diagonal D

```python
eigvals, eigvecs = np.linalg.eigh(D_full)          # (N, N) residual covariance
idx = np.argsort(eigvals)[::-1][:M]
L_d, Lambda = eigvecs[:, idx], np.diag(eigvals[idx])

d_resid = np.maximum(np.diag(D_full) - np.diag(L_d @ Lambda @ L_d.T), 1e-8)
B_aug = np.hstack([B, L_d])                                   # (N, K+M)
F_aug = np.zeros((K + M, K + M)); F_aug[:K, :K] = F; F_aug[K:, K:] = Lambda
```

Stack the factor returns and loadings the same way (`np.hstack([factor_returns, residuals @ L_d])`,
`np.hstack([loadings, L_d])`) and set `K_primary=K` on the `CovEstimate`, so return estimators know
the last M factors have no modelled dynamics. This is exactly what
[`residual.py`](pipeline/estimation/residual.py) and
[`poet.py`](pipeline/estimation/poet.py) do — prefer writing it as a `ResidualStructure` component,
which composes with any factor model, over hard-coding it into one estimator.

---

## 3. Add a return estimator

### The plain route

```python
# pipeline/returns/exp_momentum.py
import numpy as np
from pipeline.returns import (
    ReturnEstimate, ReturnEstimator, basis_for, register_return_estimator,
)


@register_return_estimator("exp_momentum")
class ExpMomentumEstimator(ReturnEstimator):
    """Exponentially weighted mean of the window's factor returns."""

    def __init__(self, decay=0.05, scale=1.0):
        self.decay = decay
        self.scale = scale

    @property
    def requires_factors(self) -> bool:
        return True          # False for asset-space estimators (bl, risk_only)

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        basis = basis_for(cov_est, kwargs)               # the factor space to forecast in
        f = basis.factor_returns                         # (T, K)
        w = np.exp(-self.decay * np.arange(len(f))[::-1])
        mu_factor = self.scale * (w / w.sum()) @ f       # (K,)
        return ReturnEstimate(mu=basis.loadings @ mu_factor,   # (N,) asset space — always
                              meta={"mu_factor": mu_factor})
```

Add one import to `pipeline/returns/__init__.py` so the decorator runs, then:

```yaml
returns:
  method: exp_momentum
  params: { decay: 0.03, scale: 2.0 }
```

`build_return_estimator` drops `params` keys the constructor does not accept, so one shared `params`
block is safe across strategies that use different estimators. Unlike the estimation registries,
registering the same return-estimator name twice silently replaces the first.

The `basis=` keyword is the factor space to forecast in — an
[`AlphaBasis`](pipeline/returns/basis.py) carrying `factor_returns` (T, K), `loadings` (N, K, the
asset <- factor projection), `factor_var` (K, the Kalman observation noise), `K_primary`,
`universe`, an optional `exposures` path and `daily_factor_returns(train_daily)`. Take it with
`basis_for(cov_est, kwargs)`, which falls back to the risk model's own factors when the caller
passed none, and read **everything about the factor space from it** — never from `cov_est`, whose
factor space is the risk model's and may be a different one entirely (see the README's *Why the
alpha basis is separate*). The spec key is `returns.basis`.

Things that bite:

- `mu` must be `(N,)` in **asset** space. Estimate in factor space and project with
  `basis.loadings @ ...`.
- `N` changes between steps (the active universe moves). Never cache an array sized to a previous step.
- `basis.factor_returns` has `basis.K_total` columns, which may exceed `basis.K_primary` if the
  model stacked extra factors with no return dynamics. Daily factor returns come from
  `basis.daily_factor_returns(train_daily)`.
- `kwargs` carries `basis=AlphaBasis` and `macro=DataFrame` (or None).
- `basis.primary_factor_names()` gives the `K_primary` columns their **names** — `market`,
  `sector_Financials`, `momentum`, `ind_<slug>`, `ResidPC1` for the characteristic model. Since
  2026-09-21 the *default* basis has them too: a composed `CovEstimate` carries `factor_names`
  through from its `FactorFit`, so an estimator no longer has to be handed an explicit
  `returns.basis` to know what its columns are. Two bases still answer positionally (`f0..fk`): an
  eigenframe estimate, whose directions are mixtures of the named columns, and one assembled by
  hand. An estimator that needs real names — `factor_premia` has to tell a style from a residual PC,
  and the residual block sits *inside* `K_primary` — should raise on `f0` and name the settings that
  fix it rather than guess.

### The `FactorStateEstimator` route

If your estimator filters a latent state on factor returns, subclass `FactorStateEstimator` instead.
It owns the weekly/daily selection, the `K_primary` slice, the observation-noise scaling, the
zero-padding and the `B @ mu_factor` projection. You write one hook.

```python
# pipeline/returns/ema_state.py
import numpy as np
from pipeline.returns import register_return_estimator
from pipeline.returns.factor_state import FactorStateEstimator


@register_return_estimator("ema_state")
class EMAStateEstimator(FactorStateEstimator):
    """Toy filter: an EMA of the last `lookback` factor-return observations."""

    def __init__(self, alpha=0.2, lookback=52, frequency="weekly"):
        self.alpha = alpha
        self.lookback = lookback
        self.frequency = frequency          # "weekly" or "daily"

    def _filter_factor_state(self, factor_arr, F_diag, freq_scale):
        """factor_arr: (T, K_primary) observations. Return (K_primary,) weekly mu."""
        obs = factor_arr[-self.lookback:]
        state = np.zeros(factor_arr.shape[1])
        for row in obs:
            state = (1 - self.alpha) * state + self.alpha * row
        return state * freq_scale           # daily observations -> weekly units
```

`F_diag` is `diag(F)` for the primary factors, already divided by `freq_scale`; use it as observation
noise if your filter needs one. `freq_scale` is 5.0 for daily observations and 1.0 for weekly —
divide process noise by it and multiply the filtered state by it, as above.

### Emitting corrections

A return estimator may also steer the covariance and the risk aversion, through **named fields** on
`ReturnEstimate` (not through `meta`, which is diagnostics only):

| Field | Shape | The backtest does |
| --- | --- | --- |
| `F_correction` | (K, K) | `F += F_correction` |
| `Sigma_correction` | `RankKCorrection(L, C)` | widens `B` with `L` and `F` with `C`, i.e. `Sigma += L C L'` |
| `D_correction` | (N,) | `D_diag += D_correction` |
| `ra_multiplier` | scalar | `RA *= ra_multiplier`, composing with the VIX channel |

```python
L_primary = basis.loadings[:, :basis.K_primary]
return ReturnEstimate(
    mu=mu,
    F_correction=scale * error_cov,          # (K, K), risk basis only, or None
    D_correction=np.sum((L_primary @ (scale * error_cov)) * L_primary, axis=1),
    ra_multiplier=1.5,                       # or None
    meta={"error_norm": float(np.linalg.norm(e))},
)
```

`F_correction` lives in the **risk** model's factor space, so it may only be emitted when you
forecast in that space — `basis.is_risk_model`. Otherwise the same estimation risk has to be stated
in asset space as `Sigma_correction=RankKCorrection(L=basis.loadings[:, :K], C=error_cov)`; emit one
or the other, never both. `D_correction` is asset-space already and is the same either way.
[`adaptive_channels.py`](pipeline/returns/adaptive_channels.py) is the reference implementation —
`covariance_channel(channels, L_primary, basis.is_risk_model)` returns the right triple.

---

## 4. Add a preset

A preset is a registered whole estimator that fixes a couple of components and reads the rest from
the spec. They live in [`pipeline/estimation/presets.py`](pipeline/estimation/presets.py) and are
three lines each:

```python
# in pipeline/estimation/presets.py — `compose` is defined just above
from dataclasses import replace

from .base import register_estimator


@register_estimator("fwl_poet")
def _fwl_poet(spec):
    """FWL factor block with POET on its residuals."""
    return compose(replace(
        spec,
        factor_model=replace(spec.factor_model, method="fwl"),
        exposure=replace(spec.exposure, method="raw"),
        residual=replace(spec.residual, method="poet"),
    ))
```

`compose(spec)` builds a `FactorCovarianceEstimator` from the six sub-specs exactly as written, so a
preset is just "the spec, with these fields forced". Everything the preset does not pin — factor
count, exposure parameters, GARCH order, sector stress — still comes from the YAML.

---

## 5. Add a frame shrinkage

With `covariance.frame.enabled: true` the finished factor block is presented as
`Sigma = Q Lambda Q' + diag(D)` with `Q'Q = I` — see the README's *k-frame presentation*. A frame
shrinkage is a plain function that gets that frame and returns a new one, so a research idea can be
tried on the model's own orthonormal directions without touching any estimator. Registering one
from a notebook is enough; the registry is global, so the spec can name it as soon as the cell has
run.

```python
from pipeline.estimation import register_frame_shrinkage


@register_frame_shrinkage("flatten_tail")
def _flatten_tail(Q, lam, T, N, D):
    """Pull every eigenvalue past the second toward their common mean."""
    out = lam.copy()
    out[2:] = 0.5 * out[2:] + 0.5 * out[2:].mean()
    return Q, out
```

```yaml
covariance:
  frame: { enabled: true, rank: mp, shrink: flatten_tail }
```

The contract:

| Argument | Shape | What it is |
| --- | --- | --- |
| `Q` | (N, k) | the orthonormal frame, columns in descending eigenvalue order |
| `lam` | (k,) | the eigenvalues of `B F B'`, descending |
| `T` | int | the training window length, in weeks — the sample size behind the estimate |
| `N` | int | the number of assets |
| `D` | (N,) | the specific variances, after any dropped directions have been folded in |

Return `(Q', Lambda')` with `Q'` still orthonormal and `Lambda'` still non-negative: whatever comes
back is used as-is, and a frame that is not orthonormal is no longer a presentation of anything.
The hook runs *after* rank selection, so `k` is already the window's active count and may vary from
step to step. If your shrinkage moves a vector, re-orthonormalise — `frame._reorthonormalise_leading`
is the built-in `jse_pc1` hook's way of doing it for the leading column, projecting the moved vector
off the others so the rest of the frame is untouched.

To act on a whole *estimate* rather than the frame — a different rank rule, a different
presentation — subclass nothing: `EigenFrame` is an ordinary object the preset builds, and the step
that calls it is two lines in `composite.FactorCovarianceEstimator.fit_window`.

---

## 6. Test it

```bash
.venv/bin/python -m pytest tests -q            # no network
```

`tests/test_estimation.py` and `tests/test_returns.py` are the templates for a new component or
estimator; `tests/test_backtest.py` runs `run_walk_forward` end to end on synthetic data, which is
the cheapest way to check that a new estimator survives a real loop (changing universe, stacked
factors, benchmark steps).

Then the regression gate — the only thing that catches a silent numerical change:

```bash
python run_experiment.py specs/regression_small.yaml --force-backtest --jobs 4
python scripts/regression.py compare           # RESULT: PASS / FAIL, exit 0/1
```

It diffs `oos_weights`, `oos_returns` and `mu_diagnostics` per strategy plus the top-level
`metrics.parquet` against a frozen baseline in `output/regression_baseline/` (gitignored, so it is
local to your checkout). A pure refactor must print `PASS`. Adding a new estimator does not change
the existing strategies, so it must also print `PASS`.

**Re-baselining.** `python scripts/regression.py save` overwrites the baseline. Do it **only** for a
deliberate behaviour change — a bug fix that moves the numbers, a change of default, a fix to a
known data-layer issue — and then:

- re-baseline in its **own commit**, touching nothing else;
- put the reason in the commit message, with the before/after the `compare` run printed;
- never re-baseline to make a red gate go green while you are still working out why it went red.

The baseline records the commit it came from in `baseline.json`, so `compare` always tells you what
you are being measured against.
