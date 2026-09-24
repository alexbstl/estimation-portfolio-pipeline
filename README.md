# Factor Model Portfolio Pipeline

A spec-driven walk-forward backtester for S&P 500 factor portfolios. One YAML file describes an
experiment; the runner turns each strategy in it into a covariance estimator, a return estimator and
a set of backtest settings, then walks forward through history re-estimating everything at every
rebalance date and solving a constrained mean-variance problem. Covariance is always the factor form
`Sigma = B F B' + diag(D)`, assembled from six swappable components; expected returns come from a
separate registry of estimators that never learn how the covariance was made.

Live execution is a thin layer on top: `trading/` reads the weights the backtest wrote and submits
orders through Alpaca. That directory is excluded from git (it carries deployment details), so this
repository is the research side only. Everything below is checked against the code as of the
`rework/estimation-abstraction` branch.

---

## Quick start

```bash
./setup.sh                      # creates .venv, installs requirements.txt
source .venv/bin/activate
```

Python 3.13 (3.11+ should work). Key packages: `cvxpy` + `clarabel` (solver, with `scs` as
fallback), `arch` (GARCH), `numba` (filter cores), `scikit-learn` (PCA, Lasso), `yfinance`,
`joblib`, `pyarrow`.

```bash
python run_experiment.py specs/regression_small.yaml   # first run downloads ~15 years of prices
```

| Flag | Effect |
| --- | --- |
| `--force-backtest` | Re-run every backtest regardless of age. Never triggers a download. |
| `--update-data` | Incremental fetch now, ignoring the 7-day staleness gate. |
| `--force-redownload` | Re-download everything from scratch (also forces the backtests). |
| `--jobs N` | Run N strategies at a time in separate processes. |
| `--no-cache` | Neither read nor write the on-disk GARCH fit cache. |

Data is refreshed automatically when the cached parquet is more than 7 days old, and backtest
results younger than 1 day are reused unless `--force-backtest` is given.

Everything lands under `output/` (gitignored): market data in `output/data/`, results in
`output/backtest_compare/<output_subdir>/`, cached fits in `output/cache/` (GARCH parameters under
`garch/`, characteristic panels under `characteristic/`). Cached fits carry a digest of the returns
they were fitted to, so a data refresh invalidates the ones it touched rather than serving them
stale; `python scripts/cache_health.py` reports what the cache holds and how much of it today's
keys can still reach, and `--prune` deletes the rest.

### Tests and the regression gate

```bash
.venv/bin/python -m pytest tests -q            # 124 tests, no network
```

The pipeline has no analytic ground truth, so the guard against an accidental behaviour change is a
frozen set of backtest outputs:

```bash
python run_experiment.py specs/regression_small.yaml --force-backtest --jobs 4
python scripts/regression.py compare           # -> RESULT: PASS / FAIL, exit 0/1
```

`specs/regression_small.yaml` runs seven strategies on a coarse rebalance grid (minutes, not hours)
and touches every covariance preset, every exposure method, POET, FWL, sector stress and the
adaptive-controller correction path. `scripts/regression.py save` freezes the current run as the new
baseline. The baseline lives in `output/regression_baseline/` and so is **not** committed — it is a
local artefact, re-created by running the suite on a commit whose behaviour you trust.

---

## How one rebalance step works

This is the centre of the repo. The loop lives in [`pipeline/backtest.py`](pipeline/backtest.py) and
its module docstring is the canonical short version; what follows is the same thing at more length.

Before the loop, `run_walk_forward` takes the full universe (the superset of everything ever in the
index), fills missing returns with zero, optionally clips extreme weekly returns, and picks the
rebalance dates as `all_dates[window_weeks + warmup_weeks :: rebalance_freq]`. `warmup_weeks` is
passed by the runner as `backtest.warmup_weeks`, so that setting alone decides how much history is
skipped before trading starts, regardless of exposure method. `cov_estimator.prepare_walk_forward(data, ...)`
runs once, giving components a chance to grab macro, ETF or constituent data and the shared GARCH
cache.

**1. Window and active universe** — `select_window` cuts the training window at the rebalance date
(`window_weeks` back for a rolling window, everything for an expanding one) and works out which
tickers are *active*: an index member at that date under point-in-time membership, **and** with at
least 50% non-missing weekly returns inside the window (`MIN_DATA_COVERAGE`). Coverage is measured
on the raw returns, before NaNs are filled. Everything downstream runs in that sub-universe; weights
are scattered back into a full-universe vector only for storage.

**2. Degenerate cases short-circuit** — fewer active names than factors, or the `equal` benchmark
strategy, get 1/N over the actives and skip the rest.

**3. `CovEstimate`** — `cov_estimator.fit_window(train_weekly, train_daily, date, step)` produces
`B`, `F`, `D_diag` plus the factor returns the mu estimators need. Under the composite estimator
([`pipeline/estimation/composite.py`](pipeline/estimation/composite.py)) that is six components run
in this order:

1. [`FactorModel`](pipeline/estimation/factor_models.py) -> a `FactorFit`: factor returns (T, K),
   loadings (N, K), residuals (T, N), `K_primary`.
2. [`IdioVarEstimator`](pipeline/estimation/idio.py) -> `D_diag` (N,), the forecast weekly
   *residual* variance, and a weekly residual-variance panel (T, N), which an optional
   `SectorStress` then rescales per GICS sector.
3. [`ExposureEstimator`](pipeline/estimation/exposures.py) -> `B_t` (N, K), and the (T, N, K) path
   when it has one.
4. [`FactorCovEstimator`](pipeline/estimation/factor_cov.py) -> `F` (K, K).
5. An optional [`ResidualStructure`](pipeline/estimation/residual.py) stacks M extra factors into
   `B` and `F`.
6. An optional [`Calibration`](pipeline/estimation/calibration.py) rescales `F` and `D_diag` by the
   model's own recent forecast bias, and records the multiplier in `CovEstimate.meta`.

The idiosyncratic step runs before exposures on purpose: its variance panel is the per-period
observation noise for the Kalman exposure filter.

**4. `ReturnEstimate`** — `ret_estimator.estimate(cov_est, train_weekly, train_daily, date, step,
basis=..., macro=...)` produces `mu` (N,), always in asset space. It is blind to which factor model,
exposure filter or variance model produced the covariance, and it takes its own factor space from
the `AlphaBasis` rather than from the `CovEstimate` (see [*Why the alpha basis is separate*](#why-the-alpha-basis-is-separate)).
Besides `mu` the estimate may carry `F_correction` (K, K), `D_correction` (N,), `ra_multiplier`
(scalar) and `Sigma_correction` — the ways a return estimator is allowed to steer the rest of the
objective. `meta` is diagnostics only; nothing in the pipeline changes behaviour based on it.

**5. Sigma** — `apply_cov_corrections` adds `F_correction` to `F` and `D_correction` to `D_diag`
when present, then returns `Sigma_t = B F B' + diag(D)` with a small ridge if the smallest eigenvalue
falls below 1e-8. Doing it here, in the loop, is what keeps the two estimators ignorant of each
other. A controller that forecast in a *different* factor space from the risk model cannot add to
`F` — the columns mean different things — so it emits `Sigma_correction`, a rank-K asset-space term
`L C L'`, and `stack_correction` widens the inputs to `B_ext = [B | L]`, `F_ext = blockdiag(F, C)`.
That adds exactly `L C L'` to Sigma and carries it to the optimizer, whose objective is written on
`(B, F, D_diag)` and could not take a dense matrix. One side effect: `factor_exp_limit` then also
caps exposure to the alpha basis's factors.

**6. Risk aversion** — `risk_aversion_for_step` applies two multiplicative channels on top of the
configured `risk_aversion`: VIX relative to its in-window median raised to `dynamic_ra.gamma` and
clipped to `[floor, cap]`, and the return estimator's own `ra_multiplier`. With both off it returns
`None` and the optimizer keeps its default.

**7. Solve** — `solve_step` reindexes the previous step's weights onto the current active names,
builds the per-asset sell penalty when the strategy is tax-aware, and solves the cached CVXPY
problem ([`pipeline/portfolio.py`](pipeline/portfolio.py)). Problems are cached by
`(n_active, k_actual)` and rebuilt only when those change — `k_actual` can exceed the nominal factor
count when a residual step has stacked extra factors. The problem is

```
max   mu'w  -  (ra/2) * ( ||F_chol B' w||^2 + ||sqrt(D) * w||^2 )
              -  l2_reg * ||w - 1/N||^2                      (when l2_reg > 0)
              -  transaction-cost term                        (when tc_penalty > 0)
s.t.  sum(w) = 1
      w <= max_position           (per-asset upper bound, a Parameter)
      w >= 0                      (long_only) or w >= min_position
      ||B'w||_inf <= factor_exp_limit
      ||w||_1 <= gross_exposure
      ||w - w_prev||_1 <= turnover_limit
      sum(w) = 0                  (dollar_neutral)
```

The quadratic form is written as two `sum_squares` terms rather than a `quad_form`, which is exactly
why the contract is `(B, F, D_diag)` with `D_diag` a vector. The transaction-cost term is
`tc_penalty * ||w - w_prev||_1`, or, when `tax_multiplier > 1`, an asymmetric version: a flat buy
penalty plus a per-asset sell penalty that decays linearly from `tc_penalty * tax_multiplier` at
age 0 to plain `tc_penalty` once a position has been held `holding_threshold_weeks`. Risk aversion
is a `cp.Parameter`, updated per step. Solver order is CLARABEL warm-started, CLARABEL cold, SCS;
if all three fail the step falls back to the previous weights (1/N on the first step), and says so:
each distinct failure warns once with the step's N/K and the active constraint set, the count comes
back as `n_solver_fallbacks`, and the runner prints a per-strategy `SOLVER FALLBACKS` block. An
infeasible constraint set — `factor_exp_limit` against a factor model with a market column, say —
therefore announces itself instead of quietly freezing the portfolio.

**8. Record** — the step stores the optimal weights, an inverse-volatility (risk-parity) benchmark
computed from the same `Sigma_t`, one row of mu diagnostics, a risk-diagnostics row (what `Sigma_t`
predicted for the chosen weights, for equal weight and per factor, plus the realized factor moves of
the following week), and holding-age statistics (how much of the turnover and of the portfolio weight
sits in positions younger than `holding_threshold_weeks`).

After the loop, weights are forward-filled from rebalance dates to every week and multiplied by the
following week's realized returns; the equal-weight and risk-parity benchmark series are built the
same way, and [`pipeline/metrics.py`](pipeline/metrics.py) turns each series into the metrics table.

### Data flow

```
ExperimentSpec (YAML)  ->  resolve_strategy  ->  (CovarianceSpec, ReturnSpec, BacktestSpec)
  |
  +--> CovarianceEstimator.fit_window(train_weekly, train_daily, date, step)     [the RISK model]
  |      -> CovEstimate(B, F, D_diag, factor_returns, loadings, exposures, universe, K_primary)
  |
  +--> alpha_basis_for_step(est, train_weekly, alpha_factor_model)              [the ALPHA basis]
  |      -> AlphaBasis(factor_returns, loadings, factor_var, K_primary, universe, exposures)
  |             from the risk model's own CovEstimate by default;
  |             from returns.basis's FactorModel.fit(train_weekly) when set
  |
  +--> ReturnEstimator.estimate(cov_est, train_weekly, train_daily, date, step,
  |                             basis=..., macro=...)
  |      -> ReturnEstimate(mu, meta, F_correction, D_correction, ra_multiplier,
  |                        Sigma_correction)
  |             mu is required and comes out of the basis; the corrections are
  |             optional named fields; meta is diagnostics only
  |
  +--> apply_cov_corrections:  F += F_correction,  D_diag += D_correction,
  |                            (B, F) widened by Sigma_correction               ->  Sigma_t
  +--> risk_aversion_for_step: RA = base_ra * vix_channel * ra_multiplier
  |
  +--> solve_step -> weights on the active sub-universe -> scattered to the full universe
         |
         +--> forward-filled weights x realized returns -> OOS series -> performance_metrics
```

The alpha basis is an *input* to the return estimator, not something it reads off the risk model.
The corrections channel is the one deliberate path the other way, and is unchanged.

### Why the alpha basis is separate

The alpha model says what each stock is expected to return. The risk model says how stocks co-move.
Both are statements about assets, and they should meet only at the optimizer.

They used not to. Every factor-space return estimator took its factor returns, its loadings, its
`K_primary`, its daily projection and its Kalman observation noise (`diag(F)`) from the `CovEstimate`
the risk model had just produced. Changing `covariance.method` therefore silently changed the alpha
model too: `pca` -> `characteristic` moved `macro_kalman` from filtering 10 PCA factors to filtering
dozens of mixed characteristic ones (17-27 at the time; 61 since the 2026-09-19
column defaults). The resulting comparison could not be read, because two things had
moved at once — and, as it turned out, most of what looked like a better risk model was a different
(weaker, lower-volatility) alpha model. See `specs/characteristic_compare_fixed_alpha.yaml`.

`returns.basis` fixes that. It names a factor model of the alpha model's own, fitted on the same
training window and otherwise independent of the risk model:

```yaml
returns:
  method: macro_kalman
  basis: { method: pca, n_factors: 10 }   # the alpha model's factor space
```

Anything `covariance.factor_model` accepts works here. The default is `null`, which means "use the
risk model's own factors" — bit-for-bit what every estimator did before the key existed, so no
existing spec changes. `bl` and `risk_only` work in asset space and ignore the basis entirely.
The dataclass is [`AlphaBasis`](pipeline/returns/basis.py).

**Why the risk default and the alpha basis differ.** `covariance.method` defaults to `characteristic`
(a better-calibrated Sigma); `returns.basis` in `specs/champions.yaml` is pinned to `{ method: pca,
n_factors: 10 }` rather than left at `null`. Those are separate decisions for a reason: the risk model
was chosen to minimise `Sigma_t`'s own forecast error, a question the basis decoupling above made
answerable on its own. The alpha model, `macro_kalman`, was tuned — its Lasso penalty, its Phi decay,
its burn-in — against 10 clean orthogonal PCA factors; handing it dozens of mixed characteristic
ones instead (market, sectors, styles, sub-industries and residual PCs, none orthonormal) would
silently change what it is filtering along with the risk model, exactly the confound `returns.basis` exists to prevent. So the
risk default moved and the alpha basis stayed put: `specs/champions.yaml` sets `returns.basis`
explicitly instead of relying on `null` picking it up from whatever `covariance.method` happens to be.

---

## Experiment specs

A spec has four parts: `data` (shared by every strategy), `evaluation` (how the finished return
series are scored, also shared), `defaults` (the baseline covariance/returns/backtest
configuration), and `strategies` (per-strategy overrides). Each strategy
is **deep-merged** onto the defaults — nested dicts merge key by key, so a strategy that sets
`backtest.constraints.gross_exposure` inherits every other constraint. `resolve_strategy` returns
the three resolved dataclasses.

`specs/champions.yaml` is the spec the live deployment trades. Its defaults, written in current
keys:

```yaml
experiment:
  name: champions
  output_subdir: champions

  data:
    start_date: "2010-01-01"
    use_historical_constituents: true

  evaluation:
    benchmark: spy            # spy | qqq | equal | risk_parity | a strategy name
    extra_benchmarks: []      # more of the same, each adding a suffixed column group
    rank_by: "Info Ratio"     # metrics column the printed/saved tables sort on
    risk_free: treasury_3m    # macro column, annualised percent; "" = zero
    holdout_start: null       # a date splits the sample into selection + holdout

  defaults:
    covariance:
      method: characteristic
      # `industries` and `styles` unset = the defaults: the GICS sub-industry
      # block on and all five styles, so K_char = 56 (2026-09-19).
      # `pca_variance: debiased` is the default since 2026-09-20 (the residual
      # PCA block's variances calibrated out of sample, the difference handed
      # back to D).
      factor_model:  { method: characteristic, n_factors: 5, pca_variance: debiased }
      exposure:      { method: raw }
      # All of this is the schema default; champions.yaml sets no `factor_cov`
      # block at all. `gamma_calm_named` is the calm-side exponent and it is on
      # the NAMED block only — `gamma_calm_industry` and `gamma_calm_pca` stay
      # null, which means no calm term there (2026-09-20, the "simple model").
      factor_cov:
        method: vix
        gamma_named: 1.25
        gamma_pca: 0.75
        corr_shrink: 0.15
        gamma_calm_named: 2.5
        eig_shrink: nonlinear
      idiosyncratic: { method: garch, refit_freq: 13 }
      residual:      { method: none }

    returns:
      method: macro_kalman
      frequency: daily
      basis: { method: pca, n_factors: 10 }   # the alpha model's own factor space, held fixed
      params:
        q_scale: 1.0e-6
        burn_in: 26
        robust: true
        df: 3.0
        fit_a: true
        lasso_alpha: 0.02
        phi_window: 26
        phi_decay: 0.05
        refit_freq: 4

    backtest:
      strategy: meanvar
      window_weeks: 104
      rebalance_freq: 2
      risk_aversion: 2.0
      warmup_weeks: 104
      constraints:
        long_only: false
        min_position: -0.01
        max_position: 0.02
        gross_exposure: 1.25

  strategies:
    "GE 1.25 RA2": {}                                # inherits every default
    "GE 1.25 RA3":
      backtest: { risk_aversion: 3.0 }               # one key differs
    "LO minvar unconstrained":                       # a different estimator entirely
      returns:  { method: risk_only }
      backtest:
        strategy: minvar
        constraints: { long_only: true, max_position: null, gross_exposure: null,
                       turnover_limit: null, factor_exp_limit: null }
```

Neither block above sets `covariance.frame`, so both `covariance` defaults inherit the schema
default: the k-frame presentation on, with `rank: mp` and `shrink: jse_pc1` (see *The k-frame
presentation* below) — the live deployment trades the framed champion, not the plain named
characteristic model.

The file on disk uses current-style keys throughout, as above. Older specs under `specs/` still use
the pre-rework spelling (`method: data_factor_model`, `factors: { n_factors: 10 }`), which the loader
maps. The legacy keys it still accepts are `method: data_factor_model` -> `pca`, `factors.n_factors`
-> `factor_model.n_factors`, `shrinkage.jse_pc1` / `shrinkage.shrink_all_pcs` -> `factor_model.*`,
`shrinkage.ledoit_wolf` / `shrinkage.lw_alpha` -> `factor_cov.*`, `poet_C` / `poet_n_resid_factors` ->
`residual.C` / `residual.n_factors`, `exposure.method: pca_raw` -> `raw`, `exposure.burn_in` ->
`backtest.warmup_weeks` (with a deprecation warning, unless `backtest.warmup_weeks` is already set
explicitly), and `price_source: ibkr` -> `yfinance` with a warning. Unrecognised keys under
`covariance:` are collected into `covariance.params`, and
those under each of its six component blocks (`factor_model`, `exposure`, `factor_cov`,
`idiosyncratic`, `residual`, `calibration`) into that block's own `params` — both are handed to the custom
implementation's `__init__`, and a key it does not accept is dropped with a warning naming it.
Unrecognised keys under `returns:` are folded into `returns.params`; unrecognised keys anywhere else
are dropped silently (`factors.selection` in `specs/champion_sweep.yaml`, for instance, does nothing).

### Schema defaults

Generated from the dataclasses in [`pipeline/specs/schema.py`](pipeline/specs/schema.py). Override
only what differs.

| Section | Keys and defaults |
| --- | --- |
| `data` | `source: "sp500"`, `path: null`, `start_date: "2010-01-01"`, `use_historical_constituents: false`, `min_price: 1.0`, `max_weekly_return: 1.0`, `price_source: "yfinance"`, `alpaca_paper: true`, `fred_api_key: null`, `fred_series: null` |
| `covariance` | `method: "characteristic"`, `params: {}` |
| `covariance.factor_model` | `method: "pca"`, `n_factors: 5`, `jse_pc1: false`, `shrink_all_pcs: false`, `half_life: null`, `q_scale: 0.0001`, `a_diag: 1.0`, `styles: null`, `beta_shrink: 0.5`, `sector_fallback: "none"`, `industries: true`, `industry_min_members: 5`, `pca_variance: "debiased"`, `exposure_timing: "lagged"`, `params: {}` — `n_factors` is K (the total factor count) for `pca`-family models and k (the residual PCA count) for `characteristic`; specs that want a 10-factor PCA model set it explicitly. `styles: null` is the default **five** (`beta`, `momentum`, `reversal`, `volatility`, `rate_beta`) and `industries: true` adds the GICS sub-industry dummy block, both **since 2026-09-19** — that is `K_char = 1 + 12 + 5 + 38 = 56` on the real universe, against 17 before. A spec that wants the older, narrower model — every historical comparison under `specs/` does — pins `industries: false` and `styles: [beta, momentum, reversal, volatility]`, which is also what a run with no macro panel needs, since `rate_beta` is the one style that reads one. See [the characteristic model](#the-characteristic-small-barra-model) for why both are defaults and what the standing survivorship caveat is. `pca_variance: debiased` replaces the residual PCA block's in-sample eigenvalues by what each direction is worth out of sample and hands the difference back to `D` — **on by default since 2026-09-20**, as one of the four fields of the "simple model" (see [*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20) and [where the residual variance goes](#where-the-residual-variance-goes-d-or-the-residual-pca-block-measured-2026-09-20)). It is read only by the `characteristic` model; `pca_variance: sample` restores the pre-2026-09-20 split, which every historical comparison spec under `specs/` pins. `exposure_timing` (**2026-09-21**) is which week's exposures the weekly cross-sectional regression reads: `lagged` (**the default since 2026-09-21**) is the Barra/Fama-MacBeth convention `r_t` on `X_{t-1}`, exposures and weights both; `contemporaneous` is what the model did before that date, `r_t` on `X_t`, which lets `reversal` — a trailing four-week return *including* week t — sit inside its own regressor. It is a correctness switch rather than a knob and the forecast (`loadings = X_T`) is the same under both; every historical comparison spec under `specs/` pins `contemporaneous` because its rows were scored before the flip. A third value `lagged_styles`, which lagged only the five style columns, was measured and removed with the flip. See [exposure timing](#exposure-timing-exposure_timing-2026-09-21) below and `specs/exposure_timing_compare.yaml`. Two further styles exist and are **off** by default — `size` (log market cap) and `value` (book-to-market), both from the SEC EDGAR slice `fundamentals.parquet` joined by *filing* date — and so is `sector_fallback`, which with `"sic"` gives the ~150 names in the `Unknown` sector dummy the sector their SEC filer SIC code maps to. All three are priced in `specs/fundamentals_compare.yaml`; see [the fundamental styles](#the-fundamental-styles-and-the-sic-sector-fallback-both-off-by-default) |
| `covariance.exposure` | `method: "raw"`, `q_scale: 0.0001`, `a_diag: 1.0`, `params: {}` |
| `covariance.factor_cov` | `method: "vix"`, `ledoit_wolf: false`, `lw_alpha: null`, `eig_shrink: "nonlinear"`, `corr_shrink: 0.15`, `corr_eig_shrink: "none"`, `corr_eig_exempt_leading: true`, `window: 63`, `n_factors: null`, `ridge_alpha: 0.0`, `half_life: null`, `p: 1`, `o: 1`, `q: 1`, `refit_freq: 13`, `weekly_scale: null`, `gamma: 1.0`, `gamma_named: 1.25`, `gamma_market: null`, `gamma_industry: null`, `gamma_pca: 0.75`, `gamma_tail: null`, `gamma_tail_named: null`, `gamma_tail_market: null`, `gamma_tail_industry: null`, `gamma_tail_pca: null`, `knot: 1.4`, `width: 0.1`, `gamma_calm: null`, `gamma_calm_named: 2.5`, `gamma_calm_market: null`, `gamma_calm_industry: null`, `gamma_calm_pca: null`, `knot_calm: 1.0`, `width_calm: null`, `regime_method: "none"`, `regime_threshold: 1.4`, `regime_hysteresis: 0.15`, `regime_width: 0.15`, `regime_replace_exponent: false`, `industry_cov: "diagonal"`, `params: {}` — `half_life: null` means each estimator's own default: 26 weeks for `ewma`/`ogarch`/`dcc`, and no decay at all (a plain sample `F`) for `vix`. `vix`'s exponents on the VIX ratio are one per *block of F*: `gamma_named` over the named characteristic factors and `gamma_pca` over the residual PCA factors (they were called `gamma_named`/`gamma_resid` until 2026-09-18, which read as the idiosyncratic `D` — the loader still accepts the old names with a warning). Neither touches `D`, which the VIX never scales. `gamma` is what a factor model with no blocks (plain PCA) uses, and what either block exponent falls back to when set to `null`. `gamma_tail` (with `gamma_tail_named`/`gamma_tail_pca`, `knot` and `width`) optionally bends the response convex above a knot and is **off by default**. `gamma_calm` (with `gamma_calm_named`/`gamma_calm_industry`/`gamma_calm_pca`, `knot_calm` and `width_calm`, the last falling back to `width`) is its mirror image below a calm knot — a *steeper* exponent when the VIX sits under its window median, which is a concave bend — and is **on by default since 2026-09-20 at `gamma_calm_named: 2.5`, over the named block only**: `gamma_calm_industry` and `gamma_calm_pca` stay `null`, which means no calm term at all, so the sub-industry block and the residual PCA block keep one straight line on both sides of the knot. Unset, either term is identically zero and the estimator is the linear one term by term. Both hinges resolve over the same three block labels (`named`, `industry`, `pca`), each falling back to the scalar and then to that block's own `g_k` — and since 2026-09-21 the *body* exponent does too: `gamma_industry` is the sub-industry block's own, `null` meaning "inherit `gamma_named`", which is the estimator bit for bit and what those 38 columns took before it existed. It is the third of the named block's body exponents (`gamma_market` the market's, `gamma_named` the tilts'), it is an **instrument that stays off**, and each block's hinges fall back to *it* rather than to `gamma_named`, so moving one block's body cannot bend a curve nobody asked to bend; see [*The named exponent in three*](#the-named-exponent-in-three-market-tilts-industries-gamma_industry-measured-2026-09-21-instruments-off-by-default). `gamma_market` (with `gamma_calm_market` / `gamma_tail_market`) is the one field that cuts *across* those labels: it gives the column named `market` its own three exponents and leaves the sectors and styles on `gamma_named`, and is an **instrument that stays off** — `null` means "inherit the named block", which is the estimator bit for bit; see [*Splitting the named exponent*](#splitting-the-named-exponent-the-market-against-the-tilts-gamma_market-measured-2026-09-21-an-instrument-off-by-default). See [*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20). `industry_cov` is the shape of `F` over the characteristic model's sub-industry block (on by default since 2026-09-19), and nothing at all without it: `diagonal` gives the sub-industries their own diagonal-only block — variances kept, every covariance with the market, the sectors, the styles, the residual PCs and each other set to zero — and `full` folds them into the named block and estimates the whole 56 x 56 from 104 weekly observations, which was priced on 2026-09-19 and rejected (`Factor Bias Max` 21.6 against 2.0). Every factor-cov estimator honours it, because every one of them imposes `fit.blocks`. `ledoit_wolf` and `eig_shrink` are the two shrinkages of a *full* block of F's **eigenvalues** and are mutually exclusive (asking for both raises): linear toward a scaled identity, or Ledoit-Wolf (2020) nonlinear on the eigenvalues with the leading one kept — see "Shrinking a full block of F" below. `corr_shrink: delta` is the third and the only one that is not about the spectrum: it pulls the same block's *correlation* matrix a constant fraction of the way toward the identity with every variance left exactly as it was, composes with `eig_shrink` (which runs first) and is mutually exclusive with `ledoit_wolf` (which weakens the same correlations by adding a multiple of the identity). `corr_eig_shrink: "nonlinear"` is the fourth and the per-direction version of the third: the same Ledoit-Wolf (2020) nonlinear shrinkage applied to that block's *correlation* spectrum rather than its covariance one, with `R` renormalised to the unit diagonal afterwards so the variances still do not move and `corr_eig_exempt_leading: true` keeping `R`'s leading eigenvalue. It composes with both (eigenvalues of F, then of R, then the constant delta) and is refused with `ledoit_wolf` for the same reason `corr_shrink` is. It is an **instrument and stays off**: built and scored on 2026-09-21, it closes about a fifth of tradable minvar's stress excess at no cost in forecast variation and nothing worth having on the alpha rows — see "Per-direction correlation shrinkage" below. `ledoit_wolf` stays off; `eig_shrink: nonlinear` and `corr_shrink: 0.15` are **on by default since 2026-09-20**, and `eig_shrink: "none"` with `corr_shrink: 0.0` is the pre-2026-09-20 estimator bit for bit. Which estimators read them matters, because a constructor that does not take a field drops it: `corr_shrink` and `corr_eig_shrink` reach `sample` and `vix`, `eig_shrink` reaches `sample`, `macro` and `vix`, and the calm/tail exponents are `vix`-only — `ewma`, `ogarch` and `dcc` take none of them and are unaffected by the default change. **`vix` at `gamma_named: 1.25` / `gamma_pca: 0.75` is the default since 2026-09-18** — see "Factor covariance (F_t)" below; `method: "sample"` restores the plain sample covariance. Every exponent in this row, the calm hinge and `corr_shrink` were **re-scored as one family on 2026-09-21** after the exposure-timing fix (`specs/exponent_refit_1.yaml`, `specs/exponent_refit_2.yaml`) and **none of them moved**: the fitted values are all flatter than the defaults and each buys its pooled calibration by under-forecasting the tail — see [the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21), which also records the four different values `corr_shrink`'s four readings now point at. `half_life: null` on `vix` means no decay at all, and `half_life` is a hand-set constant wherever it is set — it has never been fitted. The `regime_*` fields are the **regime layer**, `vix`-only and **off by default**: `regime_method: vix_state` replaces the exponent's action on the named and sub-industry blocks' *variances* with state-conditional per-factor ones (the correlations pooled across states and left to `corr_shrink`), `vix_soft` does the same with a logistic weight, `regime_replace_exponent` zeroes those blocks' exponents so the states carry their whole response, and `none` is a no-op returning the same matrix. The per-factor stress/calm ratio is measured on the factor returns *net of the exponent's own response* (2026-09-21), so the two multipliers cannot both carry it. See [*The regime layer*](#the-regime-layer-state-conditional-variances-on-the-named-block-built-2026-09-20-re-measured-net-of-the-exponent-2026-09-21-off-by-default) |
| `covariance.idiosyncratic` | `method: "garch"`, `p: 1`, `o: 1`, `q: 1`, `refit_freq: 13`, `weekly_scale: null`, `scale_shrink: 0.5`, `n_jobs: -1`, `shrink: "none"`, `shrink_q: 0.1`, `shrink_groups: "sector_vol"`, `params: {}` — `shrink: group` turns on the cross-sectional shrinkage of D described below; `none` (the default) leaves D exactly as the estimator produced it. `scale_shrink` is how much of the measured daily -> weekly variance scale is the stock's own ratio rather than the panel's median (a declared field since 2026-09-20; it was reachable as `params.scale_shrink` before, at the same default) |
| `covariance.residual` | `method: "none"`, `C: 0.5`, `n_factors: null`, `params: {}` |
| `covariance.calibration` | `method: "none"`, `window: 26`, `mode: "total"`, `floor: 0.5`, `cap: 2.0`, `params: {}` |
| `covariance.frame` | `enabled: false`, `rank: "mp"`, `shrink: "jse_pc1"`, `mp_scale: 1.0` — the k-frame presentation; `rank: mp` picks the active factor count per window off the Marchenko-Pastur edge, `shrink` names a registered frame shrinkage (`jse_pc1` is the dispersion-bias correction of the leading frame vector, `jse_pc1_frame_eigs` its broken pre-2026-09-20 form, kept only for reproducibility). **Off by default**; set `frame: {enabled: true}` to turn it on. The 2026-09-17 note that the jse_pc1 hook was not working as intended is fixed as of 2026-09-20 — the noise level now comes from the bulk (`mean(D)`) and the frame is rebuilt around the corrected direction rather than projected back onto the old one; see [*The k-frame presentation*](#the-k-frame-presentation) |
| `covariance.sector_stress` | `enabled: false`, `lookback: 52`, `scale: 1.0`, `cap: 3.0` |
| `returns` | `method: "bl"`, `frequency: "weekly"`, `basis: null`, `params: {}` |
| `returns.basis` | `null` = the risk model's own factors. Otherwise a `FactorModelSpec`, same keys as `covariance.factor_model` |
| `backtest` | `strategy: "meanvar"`, `window_type: "rolling"`, `window_weeks: 260`, `rebalance_freq: 1`, `warmup_weeks: 104`, `risk_aversion: 3.0`, `tc_penalty: 0.0`, `l2_reg: 0.0`, `tax_multiplier: 1.0`, `holding_threshold_weeks: 52` |
| `backtest.constraints` | `long_only: true`, `dollar_neutral: false`, `max_position: 0.05`, `min_position: null`, `gross_exposure: null`, `factor_exp_limit: null`, `turnover_limit: 0.3` — `factor_exp_limit` is off by default (meaningless for a factor model with a market intercept column, see below); set it explicitly for a PCA-family model that wants it |
| `backtest.dynamic_ra` | `enabled: false`, `gamma: 2.0`, `cap: 20.0`, `floor: 0.0` |
| `evaluation` | `benchmark: "spy"`, `extra_benchmarks: []`, `rank_by: "Info Ratio"`, `risk_free: "treasury_3m"`, `holdout_start: null` — `holdout_start` is a date that splits the OOS sample into a selection and a holdout window; `null` is a single full-sample evaluation, unchanged from before the field existed. See [*Selection and holdout windows*](#selection-and-holdout-windows) |

`min_position: null` means `-max_position` when `long_only: false`. Four `DataSpec` fields exist in
the schema but are not read by `run_experiment.py`: `source`, `path`, `fred_api_key` and
`fred_series` — the FRED key and series list come from `DataConfig`
([`pipeline/data/config.py`](pipeline/data/config.py)) instead.

---

## Covariance estimation

`Sigma_t = B_t F_t B_t' + diag(D_t)`, produced per window as a `CovEstimate`
([`pipeline/estimation/base.py`](pipeline/estimation/base.py)):

| Field | Shape | Meaning |
| --- | --- | --- |
| `B` | (N, K) | factor exposures at the window end |
| `F` | (K, K) | factor covariance |
| `D_diag` | (N,) | idiosyncratic variances |
| `factor_returns` | (T, K) | weekly factor returns over the window |
| `loadings` | (N, K) | asset -> factor projection, used for the daily projection |
| `exposures` | (T, N, K) or None | the full path of loadings |
| `universe` | list | tickers, in the row order of `B` |
| `K_primary` | int | how many factors have modelled return dynamics |

`get_daily_factor_returns(train_daily)` projects daily asset returns to (T_d, K), either through
`loadings` or through a model-supplied function (the FWL model uses its own). The same projection
lives on `FactorFit` as `daily_factor_returns(train_daily)`, which is what a `factor_cov` estimator
calls when it fits dynamics on daily data — 104 weeks of history is about 520 daily observations.
A weekly variance is 5 x the daily one throughout, the convention
[`pipeline/returns/factor_state.py`](pipeline/returns/factor_state.py) already uses.

### Sigma must come from one estimate

`B`, `F` and `D` are not three independent choices. `F` is the covariance of the factor returns and
`D` the variance of the residuals *of some particular loading matrix*; if `B` is a different matrix,
`B F B' + diag(D)` is not the covariance of any model. Until 2026-09 the default did exactly that:
the factor block used the Kalman-filtered exposures while the factor returns, the residuals and
therefore `D` were all defined against the PCA loadings `L`, and the two differ by about 49% in norm
on real windows. A minimum-variance portfolio then hedges `B` and stays exposed through `L`, so its
realised variance is about twice what it forecast (`Vol Bias` 2.0-2.6 on the tradable minvar rows);
mean-variance portfolios, whose weights are driven by the return signal, were within 0.05 Sharpe
either way. Hence the default is now plain PCA with `raw` exposures, which is consistent by
construction, and a dynamic model has to produce every piece of Sigma itself — which is what
`factor_model: pca_kalman` does.

Consistency is necessary, not sufficient: `specs/dynamic_model_compare.yaml` shows that
`pca_kalman_consistent` *widens* the minvar under-forecast (`Vol Bias` 1.39 -> 2.63 long-only,
1.66 -> 4.08 long-short). Fitting ten exposures per stock on the same 104 weeks the residuals are
measured on moves 80% of the variance into the factor block and shrinks `D` by 2.6x, and `D` is the
part a 650-name minvar portfolio cannot diversify away. `half_life` keeps `D` intact and is the only
variant calibrated at `Vol Bias` ~1.02 on the mean-variance rows, at a cost of ~0.06 Sharpe.

### The components

Each has its own registry and its own block in `CovarianceSpec`.

| Component | Spec section | Registered names | What it does |
| --- | --- | --- | --- |
| `FactorModel` | `factor_model` | `pca`, `pca_kalman`, `fwl`, `characteristic` | Defines the factor space for the window: factor returns, loadings, residuals |
| `ExposureEstimator` | `exposure` | `raw`, `ols`, `kalman` | Turns those factor returns into `B_t` |
| `FactorCovEstimator` | `factor_cov` | `sample`, `macro`, `ewma`, `ogarch`, `dcc`, `vix` | Estimates `F` |
| `IdioVarEstimator` | `idiosyncratic` | `garch`, `sample` | Estimates `D_diag` and the weekly residual-variance panel; `shrink: group` then shrinks `D_diag` across the cross-section |
| `ResidualStructure` | `residual` | `none`, `poet` | Optionally absorbs residual structure into extra stacked factors |
| `EigenFrame` | `frame` | shrink: `none`, `jse_pc1`, `jse_pc1_frame_eigs` | Optionally rewrites the finished factor block as `Q Lambda Q'` with Q orthonormal, with a per-window rank rule and a shrinkage hook — see [*The k-frame presentation*](#the-k-frame-presentation) |
| `Calibration` | `calibration` | `none`, `vra` | Optionally rescales `F` and `D` by the model's own recent forecast bias |

- **`pca`** runs PCA on demeaned weekly returns and keeps `n_factors` components, optionally with
  James-Stein eigenvector shrinkage (`jse_pc1`, `shrink_all_pcs`). Following Goldberg & Kercheval
  (2023), the leading eigenvector is shrunk toward uniform by `c = max(0, 1 - nu^2 / s^2(h))`; off by
  default. See [`shrinkage.py`](pipeline/estimation/shrinkage.py). `half_life: <weeks>` makes the
  decomposition recency-weighted: every week gets `w_t = 0.5 ** ((T - 1 - t) / half_life)`,
  normalised to sum to one, and the loadings are the top eigenvectors of
  `sum_t w_t (x_t - xbar_w)(x_t - xbar_w)'`, so a factor structure that only appeared recently is not
  averaged away by two years of the old one. The factor returns stay the *unweighted* projection of
  every week in the window, so `F` and `D` are still measured on the full sample; `half_life: null`
  (the default) is the plain equal-weighted PCA and is bit-for-bit the old path.
- **`pca_kalman`** is the dynamic version that keeps Sigma one estimate. PCA as above, then the
  per-asset exposure Kalman smooths the loadings into a path `B_t`, with the weekly variance of the
  PCA residuals as observation noise (`D` does not exist yet at factor-model time), and then the
  factor returns are re-estimated cross-sectionally on the filtered loadings, one least-squares fit
  per week: `f_t = (B_t' B_t + 1e-8 I)^{-1} B_t' r_t`, `e_t = r_t - B_t f_t`. The fit reports
  `B_T`, those factor returns and those residuals, so `F` and `D` are defined against the same `B`
  the factor block uses. `q_scale` and `a_diag` are the filter's process noise and state decay.
  Because `B_T`'s columns are not orthonormal, the daily factor returns are a cross-sectional
  regression on `B_T`, not a projection through it. Use it through the `pca_kalman_consistent`
  preset, which pairs it with `raw` exposures.
- **`fwl`** is the Frisch-Waugh-Lovell hybrid: regress asset returns on the ETF block (OLS), then
  PCA the residuals, so the two factor blocks are orthogonal by construction. `n_factors` counts the
  *residual* PCA factors; the ETF count is however many ETF series have data in the window. It also
  reports a block structure that `sample` uses to keep the blocks uncorrelated.
- **`characteristic`** is the same hybrid with *known* exposures instead of an ETF block — see
  [the subsection below](#the-characteristic-small-barra-model). `n_factors` again counts the
  residual PCA factors, and here 0 is allowed.
- **`raw`** exposures (the default) use the factor model's own loadings, which is what keeps Sigma
  self-consistent; for a PCA model `ols` — a plain per-asset regression on the window's factor
  returns — is identical to it, because regressing on orthonormal scores recovers the loadings.
  **`kalman`** runs one K-state Kalman filter per asset over the window (a numba core, parallel over
  assets) with the idiosyncratic variance panel as observation noise; it leaves `F` and `D` defined
  against a different matrix, so prefer the `pca_kalman` *factor model* when you want filtered
  exposures. `raw` also passes through a path of loadings when the factor model estimated one.
- **`vix` at `gamma_named: 1.25` / `gamma_pca: 0.75` is the default `factor_cov` (2026-09-18)** — see its own bullet below for
  what it does. It is the only variant of the nine `specs/timing_compare.yaml` scored that raised the
  forecast's correlation with realized variance and the only one that held its ranking across the
  COVID split. `method: "sample"` restores the plain sample covariance described next.
- **`sample`** is the sample covariance of the window's factor returns, block-aware, with two
  optional shrinkages of a full block — `ledoit_wolf` (linear, toward a scaled identity) and
  `eig_shrink: nonlinear` (Ledoit-Wolf 2020, on the eigenvalues), described together in
  [*Shrinking a full block of F*](#shrinking-a-full-block-of-f-linear-vs-nonlinear-measured-2026-09-20)
  below, plus `corr_shrink` (the correlations, variances untouched). Each is applied *inside* each
  full block, never to a diagonal-only block (which is diagonal by construction) and never across
  blocks. `ledoit_wolf` is off by default; `eig_shrink: nonlinear` and `corr_shrink: 0.15` are on
  (2026-09-20). **`macro`** starts
  there and rescales the leading factor *variances* by a rolling regression of factor variances on
  weekly macro first differences, keeping the correlations fixed.
- The other three make `F` time-varying, because an equal-weighted `sample` over 104 weeks gets the
  *level* of factor risk roughly right and its *variation* almost not at all (Mincer-Zarnowitz slopes
  of 0.04-0.65 on the regression suite). **`ewma`** is the cheap version: the same weekly factor
  returns with weights `0.5 ** ((T - 1 - t) / half_life)`, `half_life` in weeks. **`ogarch`** fits one
  GJR-GARCH(`p`, `o`, `q`) per factor on the *daily* factor returns and puts its one-step-ahead
  conditional variance on the diagonal, scaled to the weekly frequency by
  `scale_k = var(weekly f_k) / var(daily f_k)` measured on the window and clipped to `[1, 10]`
  (`weekly_scale: 5.0` pins the i.i.d. multiplier instead), with the EWMA correlations of the
  weekly returns off-diagonal (for PCA factors the in-window sample correlation is exactly zero, the EWMA one is
  not). Each factor is fitted on the days its column was *live* (see "Dead weeks, and the variance
  around them" below), which matters only for a model with dummy exposures that switch on and off.
  **`dcc`** keeps those variances — the same per-factor
  scale on the `D` of `D R D` — and replaces the correlations with a DCC(1,1) forecast on the
  same fits' standardized residuals: `Q_t = (1 - a - b) Qbar + a e e' + b Q_{t-1}`, with `(a, b)` by
  Gaussian QMLE and correlation targeting. The recursion is run **inside each full block** of `F`, on
  the columns with a usable fit: the blocks are uncorrelated by construction and a diagonal-only
  block keeps no correlations at all, so those entries are discarded whatever the DCC says, and
  including their columns in the joint likelihood only distorts the `(a, b)` the kept entries are
  built from. The `arch` package ships no multivariate models, so DCC is
  implemented in [`factor_cov.py`](pipeline/estimation/factor_cov.py); if its optimiser does not
  converge the estimator falls back to `ogarch`'s correlations with a warning. Both GARCH estimators
  refit every `refit_freq` steps and share their fits — and the fitting and recursion code in
  [`garch.py`](pipeline/estimation/garch.py) — with the idiosyncratic GARCH, through the same
  on-disk cache.
- **`vix`** is the only `factor_cov` that looks outside the return panel:
  `F = (VIX_t / median(VIX over the window)) ** gamma x F_base`, with `F_base` the block-aware
  sample covariance, or the EWMA one when `half_life` is set. `VIX_t` is the last daily quote on or
  before the rebalance date and the median runs over the same daily quotes the window spans, so the
  multiplier is exactly 1 when the VIX sits at its own window median. Every other estimator here
  reports what the window has already shown; the VIX is the option market's forecast of the *next*
  month, and this is the cheapest possible way to use it. The multiplier is a single scalar, so it
  scales the *whole* of `F` — the level and the timing together — leaving the correlations and the
  relative factor variances exactly `F_base`'s; and because it multiplies, every zero survives, so
  the factor model's block structure and any diagonal-only block are untouched. Only `F` is scaled:
  `D` is never multiplied by anything the VIX does, so `Sigma = B F_t B' + D_t` carries the VIX
  response through its factor part alone. `gamma: 1.0` moves the factor *variance* one-for-one with
  the VIX ratio, `gamma: 0.5` moves the volatility with it; since 2026-09-18 `gamma` applies only to
  a factor model that reports no blocks (plain PCA), the block models taking one exponent per block
  (below). `specs/timing_compare.yaml` picked `gamma: 0.5` first, on three base rows; the
  owner's later regime analysis on the deployed champion rows bucketed the forecast bias by the VIX
  ratio and found 0.5 under-reacting at both ends — over-forecasting calm weeks (bias 0.6-0.9) and
  under-forecasting the top decile (bias 1.28-1.87) — while 1.0 sits closer to a bias of 1 throughout,
  which is why 1.0 is the default rather than 0.5. The per-factor regression of realized variance on
  the VIX ratio (`scripts/vix_gamma_fit.py`, `specs/vix_gamma_compare.yaml`) agrees: pooled over the
  named block it gives 1.28 on the first half of the rebalance dates and 1.26 on the second, and
  0.86 / 0.67 over the residual PCA block. It used to read "near 2" — that was the *old* realized
  factor return, `r_next @ loadings`, whose named block was the sum of ~500 stock returns and so
  moved with market variance rather than with a factor's; re-fitted on the model's own factor
  returns (2026-09-18) the elasticity is a little above 1 and, for the first time, stable across
  the COVID split.

  One exponent asserts that every factor responds to the VIX the same way, which the named factors
  (market, sectors, styles and, since 2026-09-19, the sub-industry dummies) and the residual PCA
  factors need not. `gamma_named` and `gamma_pca`
  give the factor model's two blocks of `F` their own exponents. **Both name blocks of `F`, not
  `D`** — `gamma_pca` was called `gamma_resid` until 2026-09-18, which read as the idiosyncratic
  residual; the loader still accepts the old spelling with a deprecation warning. With them set the
  multiplier is no longer a
  scalar and is applied as a *diagonal rescaling* — `S = diag(r ** (g_k / 2))` and `F = S F_base S`,
  with `r` the VIX ratio, `g_k = gamma_named` over the first block's columns and `gamma_pca` over
  the second's (a model reporting no blocks, e.g. plain PCA, has no such split and takes `gamma`
  for every column, as does either exponent set to `null`). Written that way an
  off-diagonal entry picks up `r ** ((g_i + g_j) / 2)`, the geometric mean of what its two variances
  picked up, so `F_base`'s correlations are preserved *exactly* whatever the two exponents are;
  every zero still survives, so the blocks do too; and equal exponents reproduce the scalar
  multiplier term by term. Every step records what it did, in `risk_diagnostics.parquet`:
  `vix_ratio` and the log multiplier on the factor variances — `vix_scale` when every factor gets
  the same one, `vix_scale_named` / `vix_scale_pca` when the blocks differ.
  `scripts/vix_gamma_fit.py` estimates the exponents from a finished
  `sample` run — the slope of `log(realized_var_k / pred_var_k)` on `log r` per factor, pooled per
  block with a factor fixed effect on the first half of the rebalance dates — and
  `specs/vix_gamma_compare.yaml` scores the candidate pairs.

  **`gamma_named: 1.25`, `gamma_pca: 0.75` is the default (2026-09-18).** The corrected
  factor-level fit is what picked them: run on realized factor returns from the model's own
  cross-sectional solve (rather than the old `r_next @ loadings`), `scripts/vix_gamma_fit.py` gives
  a named-block elasticity of 1.28 on the first half of the rebalance dates and 1.26 on the second,
  a residual-PCA one of 0.86 and 0.67, and no convex knee. On the portfolios the top-VIX-decile
  forecast bias goes 1.07 -> 0.99 (`GE 1.5 RA2`) and 1.09 -> 1.00 (`LO RA2`) while the calm
  quintiles are unchanged — checked for within-bucket cancellation (the slope *within* the tail
  bucket is flat, and the result survives dropping COVID). The cost on the champion is noise:
  `GE 1.25 RA3` moves 0.765 -> 0.755 Sharpe, with QLIKE 1.520 -> 1.492. Two things it does not fix:
  tradable `LO minvar`'s tail stays under-forecast at 1.34, which is a `D` / cross-term problem
  rather than an `F` exponent (see `TODO.md`); and the residual PCA exponent is immaterial on every
  metric measured (0.75 and 1.0 are indistinguishable), so it is simply set to the fitted value.
  The convex option below stays off.

  **Both exponents were fitted against a contaminated panel, and that middle sentence turned out to
  be wrong.** Every number here was fitted on factor returns from the *contemporaneous*
  cross-sectional regression and scored against a `D` fitted on a residual panel 47% too small (see
  [exposure timing](#exposure-timing-exposure_timing-2026-09-21)). Tradable `LO minvar`'s tail
  under-forecast was not a `D` / cross-term problem to be chased with an exponent: under
  `exposure_timing: lagged` its top-VIX-decile bias is 1.00 with no change to `F` at all.
  **Both exponents were re-fitted under the lagged timing on 2026-09-21 and both are kept**, not
  because they are confirmed but because the new estimates do not hold across the two calendar
  halves: the named block's bias-calibrated `g*` is 0.95 pooled but 1.09 (H1) against 0.77 (H2), and
  the residual-PCA one is -0.44 pooled and 0.15 against -1.59. The direction is not in doubt — both
  read as too steep, and the book they were fitted to protect is now over-forecast rather than
  under-forecast — so treat the values below as *standing* rather than as *fitted*, and read
  [the post-timing-fix refit](#the-post-timing-fix-refit-what-moved-and-which-constants-did-not-2026-09-21)
  for what a refit would cost. **The whole family was then re-scored** on
  `specs/exponent_refit_1.yaml` / `specs/exponent_refit_2.yaml` and both exponents are kept again,
  on better evidence than the half-disagreement: every lower value buys its pooled calibration by
  under-forecasting the tail, and 1.25 is the only setting with both alpha rows' stress quintile and
  top decile inside [0.95, 1.05]. The reason one number cannot come down is that it is three — the
  market column's own `g*` is 1.22 where the tilts' is 0.92 — see
  [the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

  **A convex response above a knot, as an option (2026-09-18, off by default).** A constant exponent
  is a *linear* response in `x = log r`: the log multiplier on factor k's variance is `g_k x`, so one
  number describes the whole range of r. The regime split says one number cannot — at `gamma: 1.0`
  the portfolio bias is at or below 1 through the first four quintiles of r (0.78-0.99 on the alpha
  rows: calm weeks are if anything *over*-forecast), while the top VIX decile is under-forecast at
  1.07 on the alpha rows and 1.49 on tradable minvar — so raising `gamma` would fix the tail by
  breaking the calm end further. A symmetric quadratic term in x would do the same,
  since it is large at both ends; what the diagnosis asks for is *one-sided*. Hence a softplus, the
  smooth hinge:

  ```
  phi_k(x) = g_k x + (g_tail_k - g_k) * w * softplus((x - x0) / w),   softplus(z) = log(1 + e^z)
  S = diag(exp(phi_k(x) / 2)),   F_t = S F_base S,   x = log r,   x0 = log(knot)
  ```

  The slope rolls from `g_k` below the knot to `g_tail_k` above it over `width` in log-ratio units
  (`width -> 0` is a hard hinge), and the curve is convex in x whenever `g_tail_k >= g_k` — the
  response may steepen with the VIX ratio, never flatten. It is the same diagonal rescaling as the
  block exponents, so correlations, zeros and the block structure survive it for the same reasons.
  The softplus is not zero at the knot (`w log 2` there): at `width: 0.1` and a tail excess of 1 that
  is a 1.07x on the variance at the knot and 1.03x one width below, while well above the knot the
  extra term is just `(g_tail_k - g_k)(x - x0)`. `knot` is in *ratio* units (1.4 = the VIX 40% above
  its window median); `gamma_tail` covers both blocks and `gamma_tail_named`/`gamma_tail_pca` one
  each, every one falling back to `gamma_tail` and then to that block's own `g_k` — which is no
  convexity, the default, and reproduces the linear estimator *term by term* rather than to rounding.
  `scripts/vix_gamma_fit.py --convex` fits `(g0, g_tail)` over a grid of knots and widths, picked by
  QLIKE, and `specs/vix_convex_compare.yaml` scores the champion rows at the candidate settings.
  **It was not adopted** (2026-09-18): the tail gain is real at the *portfolio* level and costs
  nothing in the calm buckets, but the factor-level fit argues against it — re-fitted on the
  corrected realized factor returns it wants a straight line, picking the grid's corner (the lowest
  knot, the widest width) with a tail slope *below* the body slope, which is a concave bend and the
  one shape the option forbids. The straight line it wants is steeper than 1 on the named block,
  which is what the block exponents above took instead; `gamma_tail` stays unset by default.

  **A steeper response below a calm knot, on by default over the named block (2026-09-20).** The
  tail hinge was aimed at stress weeks. The calm end has its own, opposite error. With the named
  block's correlation error corrected the market factor's forecast bias is **0.52 in the calmest
  quintile of `r` against 0.99 in the stressed one**, and the alpha rows sit at 0.77-0.81 in Q1:
  the equal-weighted 104-week base `F` still carries the stress weeks behind a calm window, and the
  response *below* the knot is too weak to take them out — at a typical calm ratio of 0.72 the
  multiplier is `0.72 ** 1.25 = 0.66` where the realized variances ask for about half. Raising
  `gamma_named` outright would buy that by breaking the tail, the one end already calibrated, so
  the correction is the same hinge mirrored:

  ```
  phi_k(x) = g_k x + (tail term) - (g_calm_k - g_k) wc softplus((x0c - x) / wc)
  x0c = log(knot_calm),   wc = width_calm (default: width)
  ```

  `phi_k` now has three slopes — `g_calm_k` far below the calm knot, `g_k` between the knots,
  `g_tail_k` far above the tail one. `g_calm_k >= g_k` makes the calm side steeper, which is a
  **concave** bend there (the opposite curvature to the tail's, and the right one: the discount
  grows with how calm the week is), while the slope stays between `g_k` and `g_calm_k` throughout,
  so the multiplier is still increasing in the VIX ratio. `knot_calm: 1.0` — the VIX exactly at its
  own window median, where the multiplier is 1 — is the natural divide and the default. Each hinge
  has died away where the other lives (the calm term is down to `wc e^{-(x - x0c)/wc}` a few widths
  above its knot), so turning the calm side on leaves the calibrated tail where it was; the two
  compose into a genuine three-slope response. Like the tail term it is not zero at its own knot —
  `-(g_calm - g) wc log 2`, which at `wc = 0.1` and an excess of 1.25 is a 0.92x on the variance
  at `r = 1`, decaying to 0.99x by `r = 1.35`. `gamma_calm` covers every block and
  `gamma_calm_named` / `gamma_calm_industry` / `gamma_calm_pca` one each, every one falling back to
  `gamma_calm` and then to that block's own `g_k` — which is no correction at all and reproduces
  the linear estimator *term by term* on that block. The default is `gamma_calm_named: 2.5` with
  the other two left unset, so only the market + sector + style block is steepened: the
  sub-industry dummies are *under*-forecast in calm weeks (pooled bias 1.10) where the market is
  over-forecast (0.62), and the residual PCA block's own fitted calm slope asks for no steepening.
  `scripts/vix_gamma_fit.py` reports the fitted calm-side slope per block and
  `specs/simple_model_compare.yaml` scores it; see
  [*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20).

  **The market column apart from the tilts, as a third option (2026-09-21, off by default).**
  Both hinges above bend the *same* exponent: `gamma_named` still multiplies the market factor and
  the sector and style tilts by the same power of `r` at every point of the curve. The market
  column is calibrated at 1.25 (bias-calibrated `g*` 1.24, per-bucket bias 0.99 in stress) and the
  tilts are not (`g*` 0.70, bias 0.65), so the two legs of minimum-variance's market hedge are held
  at the wrong relative size and the model predicts more cancellation between them than the market
  delivers. `gamma_market` (with `gamma_calm_market` and `gamma_tail_market`) gives that one
  column — found by *name*, not by position — its own three exponents; the cross term then picks up
  `r ** ((g_m + g_t) / 2)`, which is the only way a diagonal rescaling can predict less
  cancellation in stress than in calm. All three default to `null`, which is "inherit the named
  block" and leaves the estimator exactly as it was. Scored on `specs/split_gamma_compare.yaml` and
  **not adopted** — see
  [*Splitting the named exponent*](#splitting-the-named-exponent-the-market-against-the-tilts-gamma_market-measured-2026-09-21-an-instrument-off-by-default).

  **And the sub-industries apart from both, as a fourth (2026-09-21, off by default).**
  `gamma_industry` is the last of the three body exponents: with it set, `gamma_named` is the
  17 tilts alone. It exists because the named block's third group is the one that is
  *under*-forecast (pooled factor bias 1.32, `g*` 3.3), so lowering the tilts' exponent without it
  lowers theirs too — the coupling that priced the split at `Factor Bias Median` 1.227 -> 1.238.
  `null` is "inherit `gamma_named`", the estimator bit for bit, and the block's own hinges fall
  back to it rather than to `gamma_named`. Scored on `specs/three_gamma_compare.yaml` and **not
  adopted** — see
  [*The named exponent in three*](#the-named-exponent-in-three-market-tilts-industries-gamma_industry-measured-2026-09-21-instruments-off-by-default).

  **A regime layer on the named blocks' variances, as a third option (2026-09-20, off by
  default).** All three settings above are a *curve* in `r`: one exponent per block, bent at one
  or two knots, multiplying every factor of that block by the same power of `r`. So the relative
  sizes of the named variances are whatever the 104-week window said, in every state — and the
  measurement says they should not be (the tilt leg's realized variance relative to the market
  leg's is 0.47 in calm weeks and 0.20 in stress, against a predicted 0.43 throughout).
  `regime_method: "vix_state"` splits the weeks into calm and stress with a hysteresis threshold
  on the same `r`, gives each named factor its own stress/calm variance ratio `rho_k` (expanding
  history of factor returns *net of the exponent's own response*, James-Stein shrunk toward the
  block's pooled ratio) and applies `F -> diag(sqrt(m)) F diag(sqrt(m))` with `m` normalized so the
  window's own variance is preserved — the correlations pooled across states and left to
  `corr_shrink`. `regime_method: "vix_soft"` is the same with a logistic weight in place of the
  hard state. **It is built, scored twice and off** (`specs/regime_compare.yaml`); see
  [*The regime layer*](#the-regime-layer-state-conditional-variances-on-the-named-block-built-2026-09-20-re-measured-net-of-the-exponent-2026-09-21-off-by-default)
  for what it fixes, what it costs, and why crediting the exponent with its own response leaves the
  layer with a market correction and little else.
- **`garch`** fits a per-asset (GJR-)GARCH — `sigma^2_t = omega + alpha e^2_{t-1} +
  gamma e^2_{t-1} I[e<0] + beta sigma^2_{t-1}`, with `o: 1` enabling the leverage term — on the
  factor model's *daily residual* returns `r_d - B f_d`, not on total returns: D is what
  `B F B'` has not already accounted for. `D_i = scale_i x h_i,{T+1}`, on the same weekly scale as
  `F`. Five daily variances make a weekly one only if daily returns are serially uncorrelated;
  residual daily returns are mildly mean-reverting, so `scale_i` is measured on the window as
  `var(weekly resid_i) / var(daily resid_i)`, clipped to `[1, 10]` and shrunk halfway toward the
  cross-sectional median because 104 weekly points make a per-stock ratio noisy
  (`scale_shrink` moves that weight — 1.0 is each stock's own ratio, 0.0 the panel's median;
  `weekly_scale: 5.0` pins the old fixed multiplier). On 2025 windows D was 1.16-1.32x the weekly residual variance with the fixed 5 and
  is 0.88-0.97x with the measured scale. The parameters are re-optimised every `refit_freq` steps
  and memoised by (GARCH order, window dates, universe); the *variance path* is re-run at those
  fixed parameters at **every** step ([`garch.py`](pipeline/estimation/garch.py)), so D always ends
  at today's rebalance date instead of freezing between refits, and a name that joins the universe
  between refits is fitted at the step it appears rather than waiting for one. The weekly panel the
  exposure Kalman uses as observation noise is that daily path summed within each W-FRI week — a
  sum, because it is the variance of the week's return, so the scale above does not apply to it. An
  asset with fewer than 100 residual observations, or a fit that did not converge, falls back to the
  sample variance of its weekly residuals with a warning. **`sample`** is that fallback for every asset: the variance of the
  factor model's weekly residuals.
- **`poet`** soft-thresholds the residual *correlation* matrix (Fan, Liao & Mincheva 2013, matching
  the R CRAN POET defaults) and absorbs the surviving structure into M extra factors. See
  [`docs/poet_math.md`](docs/poet_math.md).
- **`vra`** is Barra's volatility regime adjustment, the last step and the only one that looks at
  how the model has actually been doing ([`calibration.py`](pipeline/estimation/calibration.py)).
  Every rebalance the estimator records what it forecast; one step later the week it forecast has
  happened and the record is scored against the training window's own returns. Over the trailing
  `window` realised steps, `lambda = sqrt(mean(realized^2 / predicted))` — Barra's bias statistic,
  as a root mean square because each ratio is already a squared return — clipped to `[floor, cap]`
  and applied as `F *= lambda^2`, `D *= lambda^2`. `mode: total` measures one lambda on the
  reference portfolio's total return `w' r` against `w' Sigma w`, so only the *level* of risk moves
  and a mean-variance portfolio sees it as a time-varying risk aversion. `mode: blocks` measures
  `lambda_F` on the reference portfolio's factor return `(w' B)(L' r)` against `w' B F B' w` and
  `lambda_D` on the pooled standardised residuals `mean_i((r - L L' r)_i^2 / D_i)`, so the balance
  between systematic and idiosyncratic risk moves too. Until `window` records have been realised
  lambda is 1. The forecast recorded is always the *unadjusted* one, so lambda measures the raw
  model's bias rather than the bias of its own previous correction.

  The reference portfolio is equal weight over the step's active names — a *model-level* choice, not
  the optimizer's. Scoring the model on the weights the optimizer picked would be circular: those
  weights were chosen by minimising this very covariance, so its errors would be measured on exactly
  the portfolio its errors produced. Equal weight depends on the universe and on nothing else, so
  lambda describes the covariance rather than the strategy. The residual half of `blocks` is
  cross-sectional for a related reason: the equal-weight portfolio lies almost entirely inside the
  factor span (the leading principal component is close to uniform), so the projection absorbs most
  of its idiosyncratic return and a residual-of-the-portfolio bias would sit on its floor whatever
  D did.

#### Shrinking a full block of F: linear vs nonlinear (measured 2026-09-20)

Three settings shrink a *full* block of `F` — under the default characteristic model that is the
18 x 18 named block (market + 12 sectors + 5 styles); the 38 sub-industries and the 5 residual PCs
are diagonal-only and none of them touches those. The first two answer the same question about the
block's **eigenvalues** incompatibly, so asking for both raises rather than composing; the third is
about its **correlations** and composes with the nonlinear one:

| | what it does | `factor_cov` |
| --- | --- | --- |
| linear | `(1 - a) S + a mu I` — every eigenvalue moved the same fraction of the way toward the grand mean `mu = trace(S)/K`, at the analytical Ledoit-Wolf (2004) intensity (about 0.12 here) or a manual `lw_alpha` | `ledoit_wolf: true` |
| nonlinear | keep the sample eigenvectors; replace each sample *eigenvalue* by its own asymptotically optimal value (Ledoit-Wolf 2020), with `lam_1` kept exactly | `eig_shrink: nonlinear` |
| correlations | `diag(sd) [ (1 - d) R + d I ] diag(sd)` — every *variance* exactly as it was, every off-diagonal times `1 - d`. The same matrix as `(1 - d) S + d diag(diag(S))`, which is how it is computed: PSD for free (a convex combination of the block and its own diagonal), no division by a standard deviation, and `d = 1` leaves a diagonal block | `corr_shrink: d` |
| correlations, per direction | the nonlinear shrinkage above applied to **`R`'s** spectrum instead of `F`'s, `R` renormalised to the unit diagonal afterwards and the variances put back untouched. The per-direction version of the row above, and an **instrument**: off by default, measured in [*Per-direction correlation shrinkage*](#per-direction-correlation-shrinkage-corr_eig_shrink-measured-2026-09-21-an-instrument-off-by-default) | `corr_eig_shrink: nonlinear`, `corr_eig_exempt_leading` |

`ledoit_wolf` is **off by default and stays off** — this section is why. `corr_eig_shrink` is
**off by default and was not adopted** — the section linked in its row is why. `eig_shrink:
nonlinear` and `corr_shrink: 0.15` are **on by default since 2026-09-20**. `corr_shrink` is priced in
[*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20)
rather than here, because the error it corrects is inseparable from the calm-variance one.

**Why the question is open.** `LO minvar tradable` under-forecasts in stress (portfolio bias 1.34
in the top VIX decile, 1.48 in the top quintile) and the shortfall is on the systematic side:
90% of the top-quintile gap is `w' B F B' w`. Inside it the bias falls monotonically with
eigenvalue *rank* — over all buckets the bottom-10 eigen-directions of `F_char` come in at 1.36
and the top-10 at 1.00, and the market factor / leading eigenvalue is calibrated (0.99 in the
stress bucket). A minimum-variance optimizer loads on exactly the directions whose sample
eigenvalues are smallest, so the shape of the miss is the shape of the estimator's own bias:
Marchenko-Pastur spreads a sample spectrum outward, and the bottom is spread *down*.

**The estimator.** With `q = p/n` and the sample eigenvalues `lam_i`, the Ledoit-Peche oracle
value is

```
d_i = lam_i / [ (pi q lam_i f(lam_i))^2 + (1 - q - pi q lam_i Hf(lam_i))^2 ]
```

with `f` the density of the limiting sample spectral distribution and `Hf` its Hilbert transform.
Ledoit-Wolf (2020)'s contribution is that both can be read off the sample eigenvalues with a
kernel rather than by inverting Marchenko-Pastur numerically: bandwidth `h = n^(-1/3)` scaled per
eigenvalue (`h_j = h lam_j`, because the spacing of a sample spectrum scales with the eigenvalue),
an Epanechnikov kernel, and its Hilbert transform in closed form — which is why it is that kernel
and not a Gaussian. Here it is applied to the sub-spectrum `lam_2 .. lam_K` at
`q = (K-1)/(T-1)` = 17/103: the leading eigenvalue is **kept exactly** (it is the market direction,
the one already calibrated, and the one the k-frame's James-Stein step is aimed at), and removing
it before estimating the bulk keeps a spike an order of magnitude clear of everything else from
smearing the kernel density across it. It is not trace-preserving — nothing in the per-eigenvalue
oracle constrains the trace, and rescaling to enforce it would put back the uniform correction the
method exists to avoid; on the real named block the trace rises about 0.5%. The asymptotics are
rough at K = 18 and the estimator is used for its *shape*: measured over the champion calendar it
takes ranks 2-6 to 0.93-0.99 of their sample value and raises ranks 7-18 by 1.05x to 1.54x, with
`eig_shrink_min_ratio` averaging 0.89 and `eig_shrink_max_ratio` 1.55. Every step records the
ratios in `risk_diagnostics.parquet` as `eig_ratio_j` (j counting from the largest, so
`eig_ratio_1` is 1.0) plus those two extremes.

**What it does to the directions it was aimed at.** `specs/eig_shrink_compare.yaml`, four base rows
x {default, `lw`, `eig`, `eig` + `pca_variance: debiased`}. Per-direction bias of `LO minvar
tradable` in the eigenbasis of `F_char` (scratchpad `eig_side_gap.py`, `bias = sqrt(mean realized /
mean predicted)`):

| | bottom-10, all | top-10, all | bottom-10, Q5 | top-10, Q5 | market factor, Q5 | cancellation pred / real, Q5 |
| --- | --- | --- | --- | --- | --- | --- |
| default | 1.355 | 0.999 | 1.433 | 1.137 | 0.990 | -0.798 / -0.479 |
| `lw` | **0.700** | 0.960 | **0.676** | 1.091 | 1.053 | -0.725 / -0.504 |
| `eig` | 1.156 | 1.019 | 1.219 | 1.159 | **0.994** | -0.794 / -0.487 |

Nonlinear shrinkage does exactly what it was built to do and nothing else: it *flattens* the rank
gradient (bottom-10 1.36 -> 1.16) while leaving the top of the spectrum, the market factor and the
market-hedge cancellation where they were. Linear shrinkage **inverts** the gradient instead —
the bottom-10 directions go from under-forecast at 1.36 to over-forecast at 0.70 — because one
intensity times `mu`, which is dominated by `lam_1`, is an enormous *additive* lift on an
eigenvalue two orders of magnitude below it. It also moves the market factor (0.990 -> 1.053),
which was the one thing already right. Neither touches the cross-direction remainder: the realized
covariance between directions `F` calls uncorrelated is 3.47 (x1e4) in Q5 under the default, 3.50
under `lw` and 3.36 under `eig`, roughly 70% of the stress gap in every case. That is a statement
about `F`'s *eigenvectors*, not its eigenvalues, and no eigenvalue shrinkage can reach it.

**What it does to the portfolios.**

| row | | Vol Bias | Top-decile bias | QLIKE | Factor Bias Min | Sharpe | Avg Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | default | 1.136 | 1.337 | 1.607 | 0.584 | 0.697 | 23.7 |
| | `lw` | **0.997** | **1.167** | 1.638 | **0.227** | 0.771 | 26.3 |
| | `eig` | 1.113 | 1.314 | 1.588 | 0.532 | 0.708 | 24.0 |
| | `eig` + debiased | 1.115 | 1.308 | **1.545** | 0.532 | 0.699 | 23.9 |
| `LS minvar unconstrained` | default | 1.436 | 1.758 | 1.953 | 0.584 | 0.850 | 92.3 |
| | `lw` | **1.021** | **1.172** | **1.666** | **0.227** | **1.018** | 61.3 |
| | `eig` | 1.290 | 1.577 | 1.759 | 0.532 | 0.891 | 81.2 |
| `GE 1.25 RA3` | default | 0.912 | 0.971 | 1.529 | 0.584 | 0.769 | 30.2 |
| | `lw` | 0.887 | 0.966 | 1.475 | **0.227** | 0.769 | 30.2 |
| | `eig` | 0.918 | 0.996 | 1.515 | 0.532 | 0.768 | 30.2 |
| `GE 1.5 RA2` | default | 0.924 | 0.979 | 1.477 | 0.584 | 0.812 | 30.2 |
| | `lw` | 0.895 | 0.986 | 1.552 | **0.227** | 0.826 | 30.2 |
| | `eig` | 0.927 | 0.984 | **1.439** | 0.532 | 0.819 | 30.2 |

Read across. **Nonlinear shrinkage is safe and small.** It moves minvar's bias 1.136 -> 1.113 and
its stress decile 1.337 -> 1.314 — a fifth of what `lw` does — improves `QLIKE` on three of the
four rows (and is the best setting measured on `GE 1.5 RA2`), costs nothing in Sharpe or turnover
anywhere, and leaves the market factor's per-bucket bias at 0.994 against 0.990. The factor-level
cost is a quarter of `lw`'s: `Factor Bias Min` 0.584 -> 0.532 against 0.227, and it is the *same*
factor in both cases (one style, already the worst-calibrated of the 18 at 0.600 under the
default) rather than a general degradation — the named block's median factor bias moves 0.973 ->
0.961 under `eig` and 0.938 under `lw`.

**Linear shrinkage is large and blunt.** It is the only setting that closes minvar's portfolio
bias, and on `LS minvar unconstrained` it is worth 0.17 of Sharpe and a third of the turnover.
But the per-direction table says it gets there by over-shooting the bottom of the spectrum rather
than by fixing it, it degrades the block's factor-level calibration by a factor of 2.6 on the worst
factor, and it *raises* `QLIKE` on two of the four rows including tradable minvar. A correction
that lands the portfolio number by breaking the factor numbers is the kind that does not survive a
regime it was not fitted on.

**Linear shrinkage is rejected; the nonlinear one was adopted later, alongside `corr_shrink`.**
On the evidence in this section alone `eig_shrink: nonlinear` is the better-behaved of the two but
barely earns its place: on the deployed champion (`GE 1.25 RA3`) it is indistinguishable from doing
nothing, and on tradable minvar it leaves 80% of the stress under-forecast in place. What put it in
the default on 2026-09-20 is the company it keeps — with `corr_shrink: 0.15` and the calm exponent
in front of it, it is the piece that keeps the block's rank gradient flat rather than inverted (see
the next section), and it improves `QLIKE` on every row it has been scored on. The
attribution says why: in the stress bucket the bottom-10 directions carry 0.34 of `LO minvar`'s
4.59 predicted characteristic variance, so even correcting them completely cannot close a gap of
5.0, and ~70% of that gap is the cross-direction remainder. **The next move is the eigenvectors,
not the eigenvalues** — see [*The k-frame presentation*](#the-k-frame-presentation) and `TODO.md`.

#### The two constant errors of the named block: `corr_shrink` and `gamma_calm` (measured 2026-09-20)

Two settings correct two errors the VIX-regime diagnosis found in the 18 x 18 named block. Both
errors are *constants* — the same in every VIX bucket and in both calendar halves — which is why
the corrections are constants too, and both were measured on `specs/simple_model_compare.yaml`
(four base rows x nine settings).

**Both are now defaults**, together with the two other corrections measured the same day. The
schema default is what the rest of this section calls the "simple model":

| field | default | what it does |
| --- | --- | --- |
| `factor_cov.corr_shrink` | **0.15** | pulls the named block's correlation matrix 15% of the way toward the identity, every variance untouched |
| `factor_cov.gamma_calm_named` | **2.5** | a steeper VIX exponent below `knot_calm: 1.0`, on the **named block only** |
| `factor_cov.gamma_calm_industry` | `null` | **no calm term** — the sub-industry block keeps its plain `gamma_named` line below `r = 1` as well as above it |
| `factor_cov.gamma_calm_pca` | `null` | no calm term either: the residual PCA block stays linear at `gamma_pca: 0.75` |
| `factor_cov.eig_shrink` | **`nonlinear`** | Ledoit-Wolf (2020) on the named block's eigenvalues, the leading one kept exactly |
| `factor_model.pca_variance` | **`debiased`** | the residual PCA block's variances calibrated out of sample, the difference handed back to `D` |
| `factor_cov.ledoit_wolf` | `false` | unchanged — the linear shrinkage is the rejected alternative to `eig_shrink` |
| `factor_cov.half_life` | `null` | unchanged — no decay, a plain sample base F |

Everything else is unchanged: `gamma_named: 1.25`, `gamma_pca: 0.75`, `gamma_tail` off, `frame`
off, `industries: true`, `rate_beta` in the default style set. `specs/champions.yaml` and
`specs/regression_small.yaml`'s `char macro` row follow the default; `specs/champions_vix.yaml`
pins the whole of it explicitly and has to be kept in step; **every other spec under `specs/` pins
the pre-2026-09-20 values**, because each is a historical comparison whose rows were scored against
the model of the day. Each of those files carries a header note saying which fields it pins and
which it does not (a field is pinned only where the estimator that row builds actually reads it —
`ewma`/`ogarch`/`dcc` take neither shrinkage, `macro` takes no `corr_shrink`, the calm exponents
are `vix`-only and need a factor model with blocks, and `pca_variance` is read only by the
characteristic model).

**Two deliberate differences from the rows below**, so the numbers here are close to but not equal
to row `F`'s:

1. **The sub-industry block is excluded from the calm exponent** (`gamma_calm_industry: null`).
   Every row in `simple_model_compare.yaml` put the calm steepening on the sub-industries as well,
   because there was no way not to — `gamma_calm_named` covered both blocks of named factors and
   `gamma_calm_industry` did not exist. That is the open "granularity" piece the first version of
   this section ended on, and the fix is one field: `_by_block` now resolves `named`, `industry`
   and `pca` separately, for the calm hinge and (for symmetry) the tail hinge, while the *body*
   exponent still gives the sub-industries `gamma_named` along with the market, sectors and styles.
   (That last clause held until 2026-09-21, when `gamma_industry` gave the block its own body
   exponent as well — still `null` by default, so this paragraph describes what runs.)
2. **The residual PCA block is left linear** (`gamma_calm_pca: null` rather than the rows' `1.0`).
   `1.0` against a body of `0.75` is a mild steepening; the block's own fitted calm slope (0.85
   against a body of 0.95) asks for none at all, and the block is immaterial on every portfolio
   metric either way.

| the error | what it looks like | the setting |
| --- | --- | --- |
| correlations too strong | the hedge `LO minvar tradable` actually holds — its market leg against the sector/style tilts it holds against that leg — has a predicted correlation of -0.85 to -0.87 in **every** bucket and a realized one of -0.33 to -0.76 (-0.65 pooled). F's correlations are window-sample and the VIX scaling `S F S` preserves them exactly, so the prediction is constant by construction | `corr_shrink: d` |
| calm variances too high | the market factor's forecast bias is **0.52 in the calmest quintile of `r` against 0.99 in the stressed one**; the alpha rows sit at 0.77-0.81 in Q1. A 104-week equal-weighted base F carries the stress weeks behind a calm window and `r ** 1.25` at `r = 0.72` (a 0.66x) does not take them out | `gamma_calm` |

**The two errors cancel, which is why they have to be scored together.** On a hedged book too much
correlation and too much variance pull the forecast in opposite directions, and `LO minvar
tradable`'s calm calibration today (Q1 bias 1.02) is the cancellation, not a success: `corr_shrink:
0.25` alone takes Q1 to 0.78, and `gamma_calm` alone takes it to 1.23. Together they land at 0.94.

**What the fits say, and where they disagree with the portfolios.**

`scripts/corr_shrink_fit.py` regresses the pooled realized off-diagonal correlations of the
standardized next-week factor returns on the predicted ones, through the origin, weighted by
`|predicted|`; `delta_hat = 1 - slope`. Standardizing by the realized volatility of the same `z` is
what makes it a statement about *correlations* rather than about the variance level:

| | All | pre-2020 | 2020+ | Q1 (calm) | Q5 (stress) |
| --- | --- | --- | --- | --- | --- |
| `delta_hat`, variance calibration divided out | **0.097** | 0.048 | 0.140 | 0.369 | 0.089 |
| the same on the raw cross-moment | 0.251 | 0.196 | 0.299 | 0.509 | 0.213 |

The gap between the two rows *is* the second error, showing up inside a correlation statistic. The
pairwise evidence for a correlation correction is `delta ~ 0.10`; the 0.25 the portfolio-level
family wants is 0.10 of correlation error plus a variance error wearing its clothes.

`scripts/vix_gamma_fit.py` fits the calm side as its own pooled slope on the weeks with `r < 1`,
and — because the bias statistic is an arithmetic mean where the log-space slope is a geometric one
— also reports `g*`, the exponent that would have made each side's pooled bias exactly 1. **Both
tables in this subsection are pre-flip**: they were measured on the contemporaneous regression, and
[the post-timing-fix refit](#the-post-timing-fix-refit-what-moved-and-which-constants-did-not-2026-09-21)
has the same fits under `exposure_timing: lagged`, where `delta_hat` changes sign and the calm-side
`g*` falls from 1.74 to 0.75 on the core:

| block | log slope, calm / body | `g*` calm / body+tail |
| --- | --- | --- |
| market only | 4.82 / 1.52 (H1 6.69 / 2.74, H2 2.82 / 1.05) | **4.99 / 1.19** |
| named core (market + sectors + styles) | 1.01 / 1.25 | **1.74 / 0.85** |
| named, all 56 columns | 0.82 / 1.16 | -0.99 / 2.07 |
| residual PCA | 0.85 / 0.95 | 4.87 / -1.54 |

Read down it: the calm side wants roughly **twice** the body exponent on the block the diagnosis is
about — which at `gamma_named: 1.25` is 2.5, the value scored below — and the market column alone
wants four times it. Read the third row and the warning is just as clear: pooled over all 56 named
columns the calm side wants *less* response, not more, because the 38 sub-industry dummies are
**under**-forecast in calm weeks (pooled bias 1.10) where the market is over-forecast (0.62).
`gamma_calm_named` cannot tell them apart, and that shows up below as `Factor Bias Median` moving
1.226 -> 1.331 wherever the calm exponent is on.

**Portfolio-level bias by VIX bucket** (`vix_regime_simple.py`; bias = `std(realized / sqrt(pred))`,
1.0 calibrated, above 1 under-forecast). A = default, B = `corr_shrink: 0.25`, C = `gamma_calm_named:
2.5` / `gamma_calm_pca: 1.0`, D = B + C, E = corr 0.25 + calm 2.0, F = corr 0.15 + calm 2.5,
G = `half_life: 26` + corr 0.25, H = D + `eig_shrink: nonlinear` + `pca_variance: debiased`,
I = H at the fitted `corr_shrink: 0.10`:

| | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A | 1.024 | 1.047 | 0.937 | 1.079 | 1.476 | 1.337 | 1.136 |
| | B | 0.779 | 0.831 | 0.741 | 0.821 | 1.131 | 1.001 | 0.880 |
| | C | 1.232 | 1.152 | 0.974 | 1.090 | 1.479 | 1.337 | 1.205 |
| | D | 0.940 | 0.915 | 0.771 | 0.830 | 1.134 | 1.001 | 0.934 |
| | F | **1.033** | **0.989** | 0.832 | 0.910 | **1.235** | **1.100** | **1.017** |
| | G | 0.881 | 0.909 | 0.745 | 0.827 | 1.074 | 0.864 | 0.902 |
| | H | 0.929 | 0.909 | 0.769 | 0.834 | 1.140 | 1.022 | 0.933 |
| | I | **1.075** | **1.029** | 0.861 | 0.953 | **1.285** | **1.159** | **1.059** |
| `LS minvar unconstrained` | A | 1.410 | 1.152 | 1.222 | 1.358 | 1.879 | 1.758 | 1.436 |
| | D | 1.029 | 0.843 | 0.822 | 0.834 | 1.134 | 1.007 | 0.950 |
| | F | 1.170 | 0.923 | 0.917 | 0.938 | 1.259 | 1.114 | 1.061 |
| | H | 0.982 | 0.847 | 0.805 | 0.833 | 1.128 | 1.003 | 0.938 |
| | I | 1.180 | 0.960 | 0.936 | 0.983 | 1.325 | 1.185 | 1.099 |
| `GE 1.25 RA3` | A | 0.771 | 0.934 | 0.887 | 0.915 | 0.973 | 0.971 | 0.912 |
| | C | 0.922 | 1.020 | 0.919 | 0.919 | 0.976 | 0.973 | 0.965 |
| | D | 0.900 | 0.991 | 0.882 | 0.877 | 0.963 | 0.951 | 0.935 |
| | H | 0.904 | 1.006 | 0.889 | 0.886 | 0.980 | 0.971 | 0.946 |
| | I | **0.908** | **1.015** | 0.905 | 0.912 | **0.986** | **0.987** | 0.959 |
| `GE 1.5 RA2` | A | 0.812 | 0.937 | 0.900 | 0.900 | 1.008 | 0.979 | 0.924 |
| | C | 0.970 | 1.026 | 0.934 | 0.916 | 1.008 | 0.972 | 0.981 |
| | D | 0.930 | 1.003 | 0.879 | 0.871 | 0.972 | 0.939 | 0.941 |
| | H | 0.943 | 1.015 | 0.892 | 0.889 | 0.985 | 0.954 | 0.955 |
| | I | **0.958** | **1.017** | 0.916 | 0.916 | **1.007** | **0.968** | 0.973 |

Three things to read off it.

1. **The alpha rows' calm end is fixed and their tail survives.** `GE 1.25 RA3` Q1 goes 0.771 ->
   0.908 and `GE 1.5 RA2` 0.812 -> 0.958 under `I`, while Q5 stays at 0.986 / 1.007 and the top
   decile at 0.987 / 0.968. That is the thing the calm exponent was built for, and it does it
   without touching the one end that was already right.
2. **Minimum-variance's stress under-forecast is more than halved, and by the correlation term.**
   `LO minvar tradable` Q5 1.476 -> 1.134 (D) and its top decile 1.337 -> 1.001;
   `LS minvar unconstrained` Q5 1.879 -> 1.128 (H). Every eigenvalue shrinkage measured before
   moved that number by a fifth as much.
3. **0.25 over-corrects minvar.** At `d = 0.25` minvar's middle buckets go to 0.77-0.93 — a
   systematic *over*-forecast where there was none. `F` and `I`, at the delta the pairwise fit
   actually supports, keep minvar's middle near 1 (0.86-1.07) and give back about a third of the
   stress gain.

**Portfolio-level cost.** Sharpe, turnover and the factor-level calibration:

| row | | Vol Bias | QLIKE | Factor Bias Min / Median / Max | Sharpe | Avg Turnover |
| --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A | 1.136 | 1.607 | 0.584 / 1.226 / 2.014 | 0.697 | 23.7 |
| | B | 0.880 | 1.557 | 0.584 / 1.226 / 2.014 | 0.772 | 25.8 |
| | C | 1.205 | 1.646 | 0.593 / 1.331 / 2.027 | 0.697 | 23.9 |
| | D | 0.934 | 1.524 | 0.593 / 1.331 / 2.027 | 0.772 | 26.0 |
| | F | **1.017** | 1.580 | 0.593 / 1.331 / 2.027 | 0.736 | 25.2 |
| | G | 0.902 | 1.676 | 0.579 / 1.240 / 2.004 | **0.840** | 26.6 |
| | H | 0.933 | **1.439** | 0.566 / 1.331 / 2.027 | 0.780 | 25.8 |
| | I | **1.059** | 1.492 | 0.566 / 1.331 / 2.027 | 0.723 | 24.8 |
| `LS minvar unconstrained` | A | 1.436 | 1.953 | 0.584 / 1.226 / 2.014 | 0.850 | 92.3 |
| | D | 0.950 | 1.500 | 0.593 / 1.331 / 2.027 | 0.940 | 63.0 |
| | H | 0.938 | **1.487** | 0.566 / 1.331 / 2.027 | 0.946 | **53.8** |
| | I | 1.099 | 1.603 | 0.566 / 1.331 / 2.027 | 0.947 | 63.0 |
| | G | 0.929 | 1.592 | 0.579 / 1.240 / 2.004 | **1.036** | 69.1 |
| `GE 1.25 RA3` | A | 0.912 | 1.529 | 0.584 / 1.226 / 2.014 | 0.769 | 30.2 |
| | D | 0.935 | 1.452 | 0.593 / 1.331 / 2.027 | 0.768 | 30.2 |
| | F | 0.941 | **1.378** | 0.593 / 1.331 / 2.027 | 0.759 | 30.2 |
| | H | 0.946 | 1.395 | 0.566 / 1.331 / 2.027 | 0.766 | 30.2 |
| | I | 0.959 | 1.456 | 0.566 / 1.331 / 2.027 | 0.752 | 30.2 |
| `GE 1.5 RA2` | A | 0.924 | 1.477 | 0.584 / 1.226 / 2.014 | 0.812 | 30.2 |
| | D | 0.941 | 1.393 | 0.593 / 1.331 / 2.027 | 0.819 | 30.2 |
| | H | 0.955 | 1.430 | 0.566 / 1.331 / 2.027 | 0.813 | 30.2 |
| | I | 0.973 | 1.417 | 0.566 / 1.331 / 2.027 | 0.815 | 30.2 |

Nothing here costs Sharpe: on the two minvar rows every setting *gains* (up to +0.14 on tradable
minvar and +0.19 on the unconstrained one, the latter with a third off the turnover), and on the two
alpha rows the spread is +-0.01, which is noise. QLIKE improves on every row under `D` and `H`. The
one real cost is the factor-level median: `Factor Bias Median` 1.226 -> 1.331 wherever the calm
exponent is on, which is the sub-industry columns being pushed further into under-forecast, and
`Factor Bias Min` 0.584 -> 0.566 wherever `eig_shrink` is on, which is the known cost of that
option and the same single style factor as before. `corr_shrink` is free at the factor level by
construction: it moves no variance, so `Factor Bias` cannot see it at all.

**Inside the named block: the market factor, the hedge, and the spectrum.** The same attribution
`eig_shrink` was scored on (`simple_side_gap.py`, `LO minvar tradable`, variances x 1e4):

| | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| market factor bias | A | **0.520** | 0.756 | 0.990 | 1.007 | 0.833 |
| | D | **0.638** | 0.764 | 0.991 | 1.007 | 0.869 |
| | G | 0.618 | 0.759 | **0.803** | **0.765** | 0.776 |
| | H | **0.640** | 0.769 | 0.995 | 1.011 | 0.873 |
| hedge cancellation, pred / real | A | -0.800 / -0.311 | -0.813 / -0.668 | -0.798 / -0.479 | -0.778 / -0.443 | **-0.801 / -0.523** |
| | D | -0.604 / -0.328 | -0.618 / -0.654 | -0.609 / -0.502 | -0.595 / -0.488 | **-0.608 / -0.534** |
| | G | -0.584 / -0.340 | -0.612 / -0.656 | -0.635 / -0.536 | -0.630 / -0.542 | -0.619 / -0.556 |
| | H | -0.595 / -0.330 | -0.611 / -0.650 | -0.605 / -0.503 | -0.593 / -0.491 | -0.603 / -0.532 |
| bias, bottom-10 / top-10 of F_char | A | 1.455 / 0.885 | 1.360 / 0.797 | 1.433 / 1.137 | 1.434 / 1.213 | **1.355 / 0.999** |
| | D | 0.920 / 1.033 | 0.646 / 0.836 | 0.794 / 1.088 | 0.693 / 1.179 | **0.754 / 1.004** |
| | H | 0.868 / 1.045 | 0.630 / 0.872 | 0.696 / 1.099 | 0.567 / 1.194 | 0.694 / 1.021 |

The first two rows are the case *for* these settings. `corr_shrink: 0.25` all but closes the
cancellation gap — the model predicted -0.80 against a realized -0.52 and now predicts -0.61
against -0.53 — which is the mechanism the portfolio numbers above are made of, and it does it
without moving the market factor's stress calibration (0.990 -> 0.991). The calm exponent lifts the
market factor's calm bias 0.520 -> 0.640 and leaves its stress bias at 0.99, which is precisely the
one-sided behaviour it was built for. `G` gets the same calm lift and pays for it in stress: the
market factor goes 0.990 -> 0.803 and the top decile 1.007 -> 0.765.

The third row is the caveat. `corr_shrink` is not an eigenvalue shrinkage, but it has one as a side
effect: weakening correlations lifts the small eigenvalues of the block, and at `d = 0.25` it
**inverts** the rank gradient — the bottom-10 directions of `F_char` go from under-forecast at 1.355
to over-forecast at 0.754, which is the same failure mode linear Ledoit-Wolf shrinkage was rejected
for (0.700). At `d = 0.10`-`0.15` the inversion is proportionally smaller, which is the second
independent reason to prefer `F` / `I` over `D` / `H`.

**`half_life: 26` is the other way to fix the calm end, and it is not better.** Row `G` replaces
the equal-weighted base F with an EWMA one — the direct answer to "the window carries its stress
weeks" — plus the same `corr_shrink: 0.25`. It is the best Sharpe on both minvar rows (0.840 and
1.036) and the best top-decile bias on tradable minvar (0.864), but it is the **worst QLIKE of the
nine on three of the four rows**, it drags the alpha rows' stress bucket down to 0.89-0.93 where
the calm exponent leaves it at 0.98-1.01, and its Mincer-Zarnowitz slope on the alpha rows falls to
0.19-0.20 against 0.30 for the default. It buys the level by making the *timing* worse, which is
the opposite of what the VIX estimator is there for.

**What was adopted, and why it is `F` rather than `D`/`H`/`I`.** The default is `corr_shrink:
0.15` with the calm exponent at 2.5 and both of `eig_shrink: nonlinear` and `pca_variance:
debiased` — row `F` plus the two shrinkages of `H`, at `F`'s delta. Three reasons for 0.15 over
0.25:

* the pairwise fit supports `delta ~ 0.10`, and the 0.25 the portfolio family wants is that plus a
  variance error wearing a correlation's clothes;
* at 0.25 the side effect on the spectrum **inverts** the block's eigen-rank gradient (bottom-10
  directions 1.355 under-forecast to 0.754 over-forecast), which is the failure mode linear
  Ledoit-Wolf was rejected for;
* at 0.25 minimum-variance's middle buckets go to a systematic over-forecast (0.77-0.93) where
  there was none. 0.15 keeps them near 1 and still takes about two-thirds of the stress gain.

The one open piece this section used to end on — *the calm exponent is right for the market and the
sector/style core and wrong for the sub-industry dummies, and `gamma_calm_named` covers both* — is
what `gamma_calm_industry` closes, and it is why the default excludes that block. What stays open
is one level up: whether the *right* granularity is per block at all, or per factor (the market
column alone wants a calm exponent of ~5.0 where the core wants 1.74), and the regime layer below.
See `TODO.md`.

**What the default actually runs, on the deployed rows.** `specs/champions.yaml` under the new
default, against row `A` of `specs/simple_model_compare.yaml`, which is the same four rows under
the pre-flip model (identical in every other respect — the minvar rows differ only in
`returns.basis`, which `risk_only` never reads):

| row | | Vol Bias | QLIKE | MZ Slope | `Factor Bias` min / med / max | Sharpe | Max DD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `GE 1.25 RA3` | before | 0.912 | 1.529 | 0.299 | 0.584 / 1.226 / 2.014 | 0.769 | -43.9 |
| | **after** | **0.952** | **1.416** | **0.347** | 0.566 / **1.226** / 2.014 | 0.759 | -45.0 |
| `LO minvar tradable` | before | 1.136 | 1.607 | 2.329 | 0.584 / 1.226 / 2.014 | 0.697 | -33.0 |
| | **after** | **1.011** | **1.487** | **1.256** | 0.566 / **1.226** / 2.014 | 0.738 | -31.9 |
| `LS minvar unconstrained` | before | 1.436 | 1.953 | 3.884 | 0.584 / 1.226 / 2.014 | 0.850 | -24.4 |
| | **after** | **1.031** | **1.549** | **1.197** | 0.566 / **1.226** / 2.014 | 0.953 | -23.7 |

`Factor Bias Median` is the line to read twice: it is **1.226, unchanged**, where every row of
`simple_model_compare.yaml` with the calm exponent on had it at 1.331. That difference is
`gamma_calm_industry: null` — the sub-industry columns are no longer steepened — and it is the one
factor-level cost the comparison could not avoid. `Factor Bias Min` 0.584 -> 0.566 is the known
`eig_shrink` cost, on the same single style factor as before.

Per VIX bucket (`vix_regime_champions.py`, the same statistic as the table above):

| row | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `GE 1.25 RA3` | before | 0.771 | 0.934 | 0.887 | 0.915 | 0.973 | 0.971 | 0.912 |
| | **after** | **0.901** | 1.011 | 0.900 | 0.899 | **0.982** | 0.981 | 0.952 |
| `GE 1.5 RA3` | after | 0.958 | 1.013 | 0.897 | 0.894 | 1.000 | 0.976 | 0.963 |
| `LO minvar tradable` | before | 1.024 | 1.047 | 0.937 | 1.079 | 1.476 | 1.337 | 1.136 |
| | **after** | 1.023 | 0.987 | 0.826 | 0.906 | **1.225** | **1.101** | **1.011** |
| `LS minvar unconstrained` | before | 1.410 | 1.152 | 1.222 | 1.358 | 1.879 | 1.758 | 1.436 |
| | **after** | 1.099 | 0.913 | 0.881 | 0.919 | **1.239** | **1.102** | **1.031** |

Row `F` of the table further up is the nearest thing in `simple_model_compare.yaml` and the
adopted default lands within 0.02 of it on every bucket of every row — `LO minvar tradable` `All`
1.011 against `F`'s 1.017, `GE 1.25 RA3` Q1 0.901 against 0.899. The two blocks taken out of the
calm exponent and the two shrinkages added on top very nearly cancel at the portfolio level; what
they do *not* cancel is `Factor Bias Median`, which is the whole point of taking them out.

And the market factor, the hedge and the spectrum on the same book (`champ_side_gap.py`,
`LO minvar tradable`, variances x 1e4), against rows `A` and `D` of the earlier table:

| | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| market factor bias | A (before) | 0.520 | 0.756 | 0.990 | 1.007 | 0.833 |
| | **after** | **0.640** | 0.769 | **0.995** | 1.011 | 0.873 |
| hedge cancellation, pred / real | A (before) | -0.800 / -0.311 | -0.813 / -0.668 | -0.798 / -0.479 | -0.778 / -0.443 | **-0.801 / -0.523** |
| | D (`d = 0.25`) | -0.604 / -0.328 | -0.618 / -0.654 | -0.609 / -0.502 | -0.595 / -0.488 | -0.608 / -0.534 |
| | **after (`d = 0.15`)** | -0.676 / -0.328 | -0.691 / -0.661 | -0.682 / -0.497 | -0.667 / -0.478 | **-0.681 / -0.533** |
| bias, bottom-10 / top-10 of F_char | A (before) | 1.455 / 0.885 | 1.360 / 0.797 | 1.433 / 1.137 | 1.434 / 1.213 | **1.355 / 0.999** |
| | D (`d = 0.25`) | 0.920 / 1.033 | 0.646 / 0.836 | 0.794 / 1.088 | 0.693 / 1.179 | 0.754 / 1.004 |
| | **after** | 0.945 / 1.053 | 0.830 / 0.824 | 0.939 / 1.115 | 0.923 / 1.191 | **0.861 / 1.022** |

The first row is the calm exponent doing exactly what it was built for: the market factor's calm
bias 0.520 -> 0.640 with its stress bias left at 0.99 and its top decile at 1.01. The second is
`corr_shrink` at 0.15 closing about half the cancellation gap where 0.25 closed nearly all of it
(-0.801 -> -0.681 against a realized -0.533). The third is the reason for stopping at 0.15: the
rank gradient is flattened rather than inverted — bottom-10 0.861 against top-10 1.022, where at
`d = 0.25` the bottom-10 falls to 0.754 and at `d = 0` it sat at 1.355. It has still crossed 1,
which is the honest reading and the residual cost of the pair.

**That guard has since been re-measured on the fixed model and 0.15 no longer clears it.** Under
`exposure_timing: lagged` the bottom-10 directions come in at **0.822 (H1) / 0.836 (H2)** against
this 0.85 line, where 0.10 reads 0.928 / 0.931 — while 0.15 keeps the smallest hedge-cancellation
gap on both halves, which is what it was adopted for. The field is kept at 0.15 and flagged; see
[the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21)
for the four readings that now point at four values.

**The regime layer was the next step**, and it is a different question from either of these: both
corrections here are *constants*, fitted because the errors they answer are constants, and what
they leave behind is the part that is not — state-conditional variances on the named block, with
the correlations pooled across states and shrunk (the pairwise evidence is that the correlation
error is a level error in every bucket, so there is nothing there for a regime to explain). It was
built and scored the same day, re-measured net of the exponent on 2026-09-21, and is
**off by default**; see
[*The regime layer*](#the-regime-layer-state-conditional-variances-on-the-named-block-built-2026-09-20-re-measured-net-of-the-exponent-2026-09-21-off-by-default)
below. Note also that `half_life` is a hand-set constant everywhere it appears in this pipeline and
has never been fitted; row `G` is the only place an EWMA base was priced at all.

#### Per-direction correlation shrinkage: `corr_eig_shrink` (measured 2026-09-21, an instrument, **off by default**)

`corr_shrink` above is a *constant*: it raises every small eigenvalue of the named block's
correlation matrix `R` by the same amount, whether the sample says that direction is
noise-depressed or not. `factor_cov.corr_eig_shrink: "nonlinear"` is the per-direction version —
the same Ledoit-Wolf (2020) nonlinear shrinkage `eig_shrink` applies to the block's *covariance*
spectrum, applied instead to `R`'s own — with `corr_eig_exempt_leading: true` keeping `R`'s leading
eigenvalue as the sample value. It is **an instrument, not an adopted correction**, and this
section is the measurement.

**Why `R` and not `F`.** What is left of `LO minvar tradable`'s stress under-forecast after the
simple model is the named block's **cross term**, not any factor's variance: minimum-variance holds
one unit of market against a basket of sector and style tilts, the model predicts the two cancel to
-0.68 of the gross legs and the market delivers -0.53, while the market factor's own bias in that
bucket is 1.00. A cancellation is a correlation statement, and a hedge is a *near-arbitrage
combination* — a direction that would be silent if the factors moved together. That is a small
eigenvalue of `R`, which is scale-free. It is **not** a small eigenvalue of `F`, whose spectrum is
dominated by the fact that the market factor's variance is an order of magnitude above a style's,
so `F`'s small eigenvalues are the low-variance factors wherever they point — which is why
`eig_shrink`, already in the default and aimed at `F`, does not reach this.

**The construction.** `R = D^-1/2 S D^-1/2`, eigendecompose, shrink (`lam_2 .. lam_K` at
`q = (K-1)/(T-1)`, or the whole spectrum with `corr_eig_exempt_leading: false`), **renormalise to
the unit diagonal**, recombine with the block's own `sd`. The renormalisation is not cosmetic: the
oracle is a statement about each eigenvalue separately, so `V diag(lam_tilde) V'` has a diagonal
that is no longer 1 and rebuilding `diag(sd) R diag(sd)` from it would move the block's variances —
the one thing this correction is not about. Order in `_shrink_full_block`: `eig_shrink` (the
covariance spectrum), then this (`R`'s spectrum), then the constant `corr_shrink` delta. All three
compose. Because every variance survives untouched and the VIX multiplier is a diagonal rescaling,
`R` of the scaled block is `R` of the base block, so the `corr_eig_ratio_j` diagnostics are exact
on the `vix` path rather than approximate.

**What it does to `R`'s spectrum** (`correig_ratios.py`, 332 windows, mean ratio `lam_tilde/lam` by
direction, 1 = largest):

| d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d11 | d12 | d13 | d14 | d15 | d16 | d17 | d18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.00 | 0.83 | 0.83 | 0.85 | 0.89 | 0.93 | 0.99 | 1.03 | 1.09 | 1.17 | 1.25 | 1.33 | 1.40 | 1.49 | 1.58 | 1.66 | 1.57 | 1.43 |

Monotone through the bulk, crossing 1 between d7 and d8, peaking at 1.66 on d16 and easing on the
last two. The per-direction spread across the 332 windows is 0.03-0.09, and **no direction in any
window leaves `[0.5, 2]`** — the largest ratio ever seen is 1.885 and the smallest 0.659. For
scale, a constant `d = 0.15` acts on the same spectrum as `lam -> (1 - d) lam + d`, which raises a
`lam = 0.2` direction by 1.60 and *lowers* the leading one (`lam ~ 8`) to 0.87. So the instrument's
marginal content over the constant is a shape: lower d2-d6 further, lift d9-d18 more steeply, and
leave d1 alone.

**Four base rows x five settings** (`specs/corr_eig_compare.yaml`, 331 scored rebalances,
2014-01 -> 2026-09; A = the deployed default, B = A + `corr_eig`, C = `corr_eig` with
`corr_shrink: 0.0`, D = B without the leading exemption, E = `corr_shrink: 0.25`, the uniform
alternative rejected on 2026-09-20):

| row | | Sharpe | IR vs SPY | Vol Bias | QLIKE | MZ Slope | % Out | Factor Bias Min / Med / Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | 0.733 | -0.449 | 1.026 | 1.521 | 1.272 | 19.6 | 0.562 / 1.227 / 2.151 |
| | **B `corr_eig`** | 0.743 | -0.442 | **0.966** | **1.472** | **1.155** | **17.1** | 0.562 / 1.227 / 2.151 |
| | C `corr_eig` only | 0.696 | -0.506 | 1.100 | 1.539 | 1.894 | 19.6 | 0.562 / 1.227 / 2.151 |
| | D no exempt | 0.746 | -0.444 | 0.957 | **1.461** | 1.132 | 17.9 | 0.562 / 1.227 / 2.151 |
| | E `d = 0.25` | **0.772** | -0.412 | 0.945 | 1.481 | 0.948 | 22.9 | 0.562 / 1.227 / 2.151 |
| `LS minvar unconstrained` | A default | **0.930** | -0.262 | 1.029 | 1.627 | 1.209 | 24.6 | 0.562 / 1.227 / 2.151 |
| | B `corr_eig` | 0.899 | -0.298 | 0.958 | 1.568 | **1.127** | **23.9** | 0.562 / 1.227 / 2.151 |
| | C `corr_eig` only | 0.858 | -0.329 | 1.172 | 1.634 | 2.563 | 29.6 | 0.562 / 1.227 / 2.151 |
| | D no exempt | 0.898 | -0.301 | 0.950 | 1.582 | 1.104 | 26.4 | 0.562 / 1.227 / 2.151 |
| | E `d = 0.25` | 0.928 | -0.267 | 0.931 | **1.532** | 0.876 | 26.8 | 0.562 / 1.227 / 2.151 |
| `GE 1.25 RA3` | A default | 0.799 | 0.232 | 0.964 | 1.283 | 0.339 | **21.4** | 0.562 / 1.227 / 2.151 |
| | B `corr_eig` | 0.792 | 0.229 | 0.962 | 1.264 | 0.353 | 22.1 | 0.562 / 1.227 / 2.151 |
| | C `corr_eig` only | 0.796 | 0.214 | 0.978 | 1.328 | 0.310 | 20.7 | 0.562 / 1.227 / 2.151 |
| | D no exempt | 0.796 | 0.238 | 0.959 | **1.261** | 0.350 | 22.1 | 0.562 / 1.227 / 2.151 |
| | E `d = 0.25` | **0.811** | **0.266** | 0.955 | 1.314 | 0.365 | 22.5 | 0.562 / 1.227 / 2.151 |
| `GE 1.5 RA2` | A default | 0.817 | 0.297 | 0.964 | 1.331 | 0.344 | **21.1** | 0.562 / 1.227 / 2.151 |
| | B `corr_eig` | 0.810 | 0.288 | 0.963 | 1.306 | 0.344 | 21.8 | 0.562 / 1.227 / 2.151 |
| | C `corr_eig` only | **0.829** | 0.304 | 0.980 | **1.282** | 0.299 | 20.7 | 0.562 / 1.227 / 2.151 |
| | D no exempt | 0.807 | 0.287 | 0.961 | 1.314 | 0.352 | 22.1 | 0.562 / 1.227 / 2.151 |
| | E `d = 0.25` | 0.826 | 0.316 | 0.955 | 1.305 | 0.365 | 23.6 | 0.562 / 1.227 / 2.151 |

**`Factor Bias Min / Median / Max` is identical on all twenty rows**, which is not a coincidence and
is worth stating plainly: every member of this family — the constant delta and the per-direction
one alike — leaves each factor's variance exactly as it was, so none of them can move a factor-level
calibration statistic at all. Whatever they buy or cost, they buy or cost it entirely in the
correlations.

Per VIX bucket (`vix_regime_correig.py`, `bias = std(realized / sqrt(pred))`):

| row | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | 1.018 | 0.987 | 0.925 | 0.783 | 1.317 | 1.158 | 1.026 |
| | **B `corr_eig`** | 0.948 | 0.927 | 0.858 | 0.750 | **1.250** | **1.115** | 0.966 |
| | C `corr_eig` only | 1.084 | 1.049 | 0.966 | 0.854 | 1.434 | 1.278 | 1.100 |
| | E `d = 0.25` | 0.923 | 0.904 | 0.858 | 0.725 | 1.220 | 1.065 | 0.945 |
| `LS minvar unconstrained` | A default | 1.088 | 0.881 | 0.907 | 0.807 | 1.320 | 1.155 | 1.029 |
| | B `corr_eig` | 0.984 | 0.848 | 0.833 | 0.752 | 1.246 | 1.103 | 0.958 |
| | E `d = 0.25` | 0.971 | 0.811 | 0.819 | 0.724 | 1.201 | 1.045 | 0.931 |
| `GE 1.25 RA3` | A default | 0.899 | 1.018 | 0.917 | 0.843 | 1.058 | 0.993 | 0.964 |
| | B `corr_eig` | 0.899 | 1.022 | 0.914 | 0.846 | 1.046 | 0.983 | 0.962 |
| | E `d = 0.25` | 0.892 | 1.012 | 0.903 | 0.837 | 1.047 | 0.977 | 0.955 |
| `GE 1.5 RA2` | A default | 0.919 | 0.996 | 0.897 | 0.832 | 1.094 | 1.000 | 0.964 |
| | B `corr_eig` | 0.918 | 0.996 | 0.900 | 0.837 | 1.082 | 0.987 | 0.963 |
| | E `d = 0.25` | 0.911 | 0.992 | 0.890 | 0.820 | 1.076 | 0.982 | 0.955 |

And the hedge, the market factor and the rank gradient on `LO minvar tradable`
(`correig_side_gap.py`, variances x 1e4):

| | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| market factor bias | A / B / C / E | 0.642 | 0.747 | 0.997 | 1.027 | 0.872 |
| hedge cancellation, pred / real | A default | -0.676 / -0.333 | -0.688 / -0.701 | -0.683 / -0.487 | -0.669 / -0.490 | **-0.682 / -0.528** |
| | **B `corr_eig`** | -0.623 / -0.321 | -0.639 / -0.684 | -0.647 / -0.485 | -0.634 / -0.486 | **-0.637 / -0.521** |
| | C `corr_eig` only | -0.734 / -0.312 | -0.749 / -0.687 | -0.757 / -0.487 | -0.745 / -0.485 | -0.747 / -0.524 |
| | E `d = 0.25` | -0.595 / -0.333 | -0.607 / -0.693 | -0.607 / -0.493 | -0.595 / -0.502 | -0.603 / -0.528 |
| bias, bottom-10 / top-10 of F_char | A default | 0.923 / 1.058 | 0.750 / 0.838 | 0.965 / 1.106 | 0.915 / 1.176 | **0.862 / 1.024** |
| | B `corr_eig` | 0.828 / 1.092 | 0.637 / 0.860 | 0.873 / 1.129 | 0.841 / 1.209 | **0.785 / 1.047** |
| | C `corr_eig` only | 1.136 / 1.098 | 0.899 / 0.821 | 1.060 / 1.165 | 1.033 / 1.236 | **1.012 / 1.061** |
| | E `d = 0.25` | 0.839 / 1.047 | 0.587 / 0.890 | 0.750 / 1.091 | 0.630 / 1.176 | 0.714 / 1.024 |

The market factor row is one row because it is *the same number* under all four: none of these
touches a variance. The hedge row is the mechanism working as designed but weakly — `corr_eig` on
top of `d = 0.15` moves the predicted cancellation -0.682 -> -0.637 against a realized -0.528,
about a third of what going to `d = 0.25` moves it, and `corr_eig` *alone* (row C, against the
`d = 0` baseline of -0.80 measured in the previous section) moves it only to -0.747. On the hedge
statistic the whole instrument is worth about an extra `delta` of 0.06. The rank-gradient row is
the cost: `B` pushes the bottom-10 directions from 0.862 to 0.785, further past 1 in the same
direction `d = 0.25` overshoots (0.714), though not as far. Row `C` is the one setting that leaves
that gradient flat and *uninverted* (1.012 / 1.061) — and it is also the worst row in the
experiment at the portfolio level, which is the clearest statement in this section that the
factor-direction gradient and the portfolio calibration are not the same objective.

**The three overfitting checks**, which are why this was scored at all.

*(i) Calendar halves* — pre-2020 (156 rebalances) against 2020+ (176), A -> B:

| row | half | Q5 bias | Q5 QLIKE | All bias | All QLIKE |
| --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | pre-2020 | 1.533 -> **1.443** | 2.163 -> **1.888** | 1.100 -> **1.035** | 1.510 -> **1.414** |
| | 2020+ | 1.158 -> 1.106 | 1.748 -> 1.794 | 0.954 -> 0.899 | 1.531 -> 1.525 |
| `GE 1.25 RA3` | pre-2020 | 1.263 -> 1.244 | 1.654 -> 1.563 | 1.000 -> 0.998 | 1.255 -> 1.226 |
| | 2020+ | 0.906 -> 0.902 | 1.143 -> 1.205 | 0.933 -> 0.931 | 1.308 -> 1.298 |

The *direction* is the same in both halves — the correction lowers the predicted cancellation and
therefore raises the forecast in both — so it is not a fit to one regime. But the *value* of it is
almost entirely pre-2020: in the second half tradable minvar's pooled bias was already 0.954, so
lifting it to 0.899 moves it further from 1, and its stress QLIKE gets marginally worse
(1.748 -> 1.794). Read honestly, the instrument corrects an error that the 2020+ sample does not
have much of.

*(ii) Week-to-week variation of the forecast* — `std(log pred_var_t)` and the mean absolute
week-to-week change in it, the two ways a shrinker can add motion the data does not support:

| row | | std log pred_var | pre-2020 | 2020+ | mean abs. weekly change |
| --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | 0.755 | 0.432 | 0.763 | 0.260 |
| | B `corr_eig` | 0.752 | 0.429 | 0.746 | 0.260 |
| | E `d = 0.25` | 0.770 | 0.440 | 0.783 | 0.261 |
| `GE 1.25 RA3` | A default | 0.995 | 0.559 | 0.969 | 0.295 |
| | B `corr_eig` | 0.984 | 0.553 | 0.958 | 0.289 |
| | E `d = 0.25` | 0.973 | 0.537 | 0.951 | 0.287 |

**It adds none.** Per-direction shrinkage leaves the forecast's week-to-week variation exactly where
the constant leaves it (0.755 -> 0.752 on minvar, the weekly change identical to three figures) and
slightly *reduces* it on the alpha rows. That is the single strongest piece of evidence against the
overfitting worry, and it is what the `MZ Slope` and `% Out` columns in the main table corroborate:
`B` moves minvar's MZ slope 1.272 -> 1.155 (toward 1, where `E` overshoots to 0.948) and gives it
the lowest `% Out` of any of the twenty rows, 17.1 against 19.6.

*(iii) How far it moves an eigenvalue* — **zero windows out of 332** have any of the 18 ratios
above 2 or below 0.5, on any row; the extremes ever observed are 1.885 and 0.659, and the
per-direction standard deviation across windows is 0.03-0.09. The shrinker is not chasing each
window's spectrum: it applies very nearly the same reshaping every week. Which is reassuring about
noise and, at the same time, the reason the instrument is not worth much — a nearly fixed
per-direction profile is only a slightly better-shaped constant.

**The verdict: built, measured, not adopted; default `"none"`.** The mechanism is real and behaves
exactly as the theory says — it closes about a fifth of tradable minvar's stress excess
(Q5 1.317 -> 1.250, top decile 1.158 -> 1.115), improves its QLIKE (1.521 -> 1.472), improves its
MZ slope and its `% Out`, costs nothing at the factor level by construction, and adds no
week-to-week variation. What it does not do is earn a place in a deployed model: on `GE 1.25 RA3`
it is worth 0.019 of QLIKE against 0.007 of Sharpe and 0.7 points of `% Out`, which is noise, and
on the two alpha rows the plain `d = 0.25` is the better trade if one is willing to pay for the
stress bucket in rank gradient. The one row it clearly helps is `LO minvar tradable`, which is a
diagnostic benchmark and not a deployed book. Row `C` settles the other question: **it cannot
replace the constant delta** — without `corr_shrink` it is worse than the default on every metric
on every row (minvar bias 1.100, QLIKE 1.539, MZ slope 1.894), because a uniform lift of *all* of
`R`'s small eigenvalues is most of what the hedge error asks for and the per-direction refinement
is the remainder. Row `D` settles the third: the leading exemption is not load-bearing here —
without it `R`'s `lam_1` is shrunk by about 5% (mean ratio 0.951) and every number moves by less
than its own noise. The exemption stays the default for consistency with `eig_shrink` and because
`R`'s leading eigenvalue is the average co-movement the market factor already calibrates, not
because the measurement demands it.

#### Splitting the named exponent: the market against the tilts, `gamma_market` (measured 2026-09-21, an instrument, **off by default**)

**Everything in this section was measured on the contaminated regression, and its direction
reverses on the fixed one.** Under `exposure_timing: contemporaneous` the market column was the
calibrated leg and the tilts were over-forecast, so the split was scored by lowering the tilts and
leaving the market. Under `lagged` the market column is the *under*-forecast one (stress bias 1.19
against the tilts' calibrated leg ratio of 0.334 predicted / 0.335 realized), so the same field was
re-scored in the opposite direction — `gamma_market: 1.55`, the market raised — and it is still not
adopted, because it improves the first calendar half's tail and overshoots the second's. Read the
numbers below as the record of the pre-flip measurement; the post-flip one is in
[the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

`gamma_named: 1.25` is one number for eighteen columns that are not one thing. The named block is
the market factor plus the sector and style **tilts**, and a minimum-variance book is one unit of
the first held against a basket of the second. Two measurements say the model holds the two legs at
the wrong *relative* size, and that this is what is left of tradable minvar's stress
under-forecast:

* the factor-level fit (`scripts/vix_gamma_fit.py`, on the deployed champion's own diagnostics with
  the VIX multiplier divided out). The pooled **bias-calibrated** exponent `g*` — the single
  exponent that would have made that group's forecast bias exactly 1 on the body-and-tail side of
  the calm knot — is **1.24 on the market column and 0.70 on the tilts**, against the 1.25 both get:

  | group | bias, calm | `g*` calm | bias, body+tail | `g*` body+tail | H1 `g*` body+tail | H2 `g*` body+tail |
  | --- | --- | --- | --- | --- | --- | --- |
  | `market` (1 column) | 0.628 | 4.93 | 1.295 | **1.240** | 1.477 | 0.771 |
  | `tilts` (17 sectors + styles) | 0.852 | 1.73 | 1.134 | **0.695** | 0.867 | 0.408 |
  | `industries` (38 dummies) | 1.242 | — | 1.488 | 3.32 | 3.10 | 3.50 |
  | `named (all)` | 1.109 | — | 1.365 | 2.28 | 2.12 | 2.45 |
  | `residual PCA` (5) | 0.895 | 1.15 | 1.112 | 0.698 | 1.042 | 0.147 |

  The market and the tilts are about 0.5 apart in the pooled fit and in the same order in both
  calendar halves, but the *level* of both moves a lot between them: H1 asks for 1.48 / 0.87 and H2
  for 0.77 / 0.41, so the gap between the two columns is the stable part and neither number on its
  own is. `named (all)` sits at 2.28 only because the 38 sub-industry dummies pull it there —
  they are the group the calm-side diagnosis already set apart, and they are why the body exponent
  is not simply refitted on the block as a whole.

* the portfolio-level attribution (`split_side_gap.py`, `LO minvar tradable`). In the top VIX
  quintile the **market leg is calibrated and the tilt leg is not**: bias 1.00 against 0.69. So the
  realized variance ratio `V_tilt / V_market` collapses to 0.19 in stress where the model predicts
  0.40, and the hedge cancellation the model expects (-0.68 of the two gross legs) is not what the
  market delivers (-0.49).

**Why one exponent cannot express it and two can.** `r ** g` multiplies the market term, the tilt
term *and* the covariance between them by the same number, so the predicted cancellation ratio
`2cov / (V_m + V_t)` is constant in `r` by construction — which the table above shows it being, at
-0.67 to -0.69 in every bucket. With two exponents the diagonal rescaling `S = diag(r ** (g_k / 2))`
gives the cross term `r ** ((g_m + g_t) / 2)`, the geometric mean of what the two variances picked
up, so with `g_t < g_m` the hedge grows *more slowly* than the market leg it is hedging. Nothing
else about the construction changes: correlations of `F_base` are preserved exactly, every zero
survives, and with all three `*_market` fields unset the exponent vector is what it was, entry for
entry.

`factor_cov.gamma_market` (with `gamma_calm_market` and `gamma_tail_market`) is that second
exponent. It is the one setting that cuts *across* the block labels — the column is found **by
name** (`factor_cov.MARKET_COLUMN`, the characteristic model's intercept), not by position, and a
factor model with no such column raises rather than having some other column singled out. Unset
means "inherit the named block"; unset hinges fall back to the market's *own* body exponent, so
moving `gamma_market` cannot bend a curve nobody asked to bend. `risk_diagnostics.parquet` gains a
`vix_scale_market` column when it is on, and `vix_scale_named` is then the tilts'.

**Four base rows x five settings** (`specs/split_gamma_compare.yaml`, 331 scored rebalances,
2014-01 -> 2026-09). A = the deployed default; B = `gamma_market: 1.25` / `gamma_named: 0.85` (the
market left exactly where it is, the tilts lowered); C = the fitted pair `1.25 / 0.70`; D = B +
`corr_eig_shrink: nonlinear`; E = `1.5 / 0.85`, the market raised as the first half's own fit asks.

| row | | Sharpe | IR vs SPY | IR vs minvar | Vol Bias | QLIKE | MZ Slope | % Out | Factor Bias Min / Med / Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | **0.733** | **-0.449** | — | 1.026 | 1.521 | 1.272 | **19.6** | 0.562 / **1.227** / 2.151 |
| | B split 0.85 | 0.721 | -0.462 | -0.428 | 1.019 | 1.531 | 1.133 | 20.7 | 0.585 / 1.238 / 2.178 |
| | C fitted pair | 0.720 | -0.464 | -0.397 | 1.016 | 1.522 | **1.083** | 20.7 | 0.595 / 1.248 / 2.191 |
| | D + `corr_eig` | 0.728 | -0.456 | -0.106 | 0.960 | **1.503** | 1.052 | **18.2** | 0.585 / 1.238 / 2.178 |
| | E market 1.5 | 0.716 | -0.466 | -0.411 | **0.991** | 1.525 | 0.879 | 27.5 | 0.585 / 1.238 / 2.178 |
| `LS minvar unconstrained` | A default | **0.930** | **-0.262** | **0.332** | 1.029 | 1.627 | **1.209** | 24.6 | 0.562 / **1.227** / 2.151 |
| | B split 0.85 | 0.920 | -0.268 | 0.203 | 1.027 | 1.622 | 1.300 | 18.9 | 0.585 / 1.238 / 2.178 |
| | C fitted pair | 0.910 | -0.269 | 0.162 | 1.028 | 1.596 | 1.395 | **17.5** | 0.595 / 1.248 / 2.191 |
| | D + `corr_eig` | 0.891 | -0.302 | 0.175 | 0.957 | **1.556** | 1.195 | 20.4 | 0.585 / 1.238 / 2.178 |
| | E market 1.5 | 0.902 | -0.267 | 0.138 | **1.003** | 1.596 | 1.320 | 30.7 | 0.585 / 1.238 / 2.178 |
| `GE 1.25 RA3` | A default | 0.799 | 0.232 | 0.459 | **0.964** | 1.283 | 0.339 | 21.4 | 0.562 / **1.227** / 2.151 |
| | B split 0.85 | **0.809** | 0.260 | 0.479 | 0.965 | 1.283 | 0.356 | **21.1** | 0.585 / 1.238 / 2.178 |
| | C fitted pair | **0.809** | 0.263 | 0.480 | 0.967 | 1.308 | **0.373** | **21.1** | 0.595 / 1.248 / 2.191 |
| | D + `corr_eig` | **0.809** | **0.266** | **0.481** | **0.964** | **1.263** | 0.368 | 22.1 | 0.585 / 1.238 / 2.178 |
| | E market 1.5 | 0.804 | 0.250 | 0.471 | 0.949 | 1.269 | 0.345 | 23.2 | 0.585 / 1.238 / 2.178 |
| `GE 1.5 RA2` | A default | 0.817 | 0.297 | 0.502 | **0.964** | 1.331 | 0.344 | **21.1** | 0.562 / **1.227** / 2.151 |
| | B split 0.85 | 0.828 | 0.320 | 0.519 | 0.967 | 1.316 | 0.368 | **21.1** | 0.585 / 1.238 / 2.178 |
| | C fitted pair | 0.824 | 0.316 | 0.514 | 0.968 | **1.298** | **0.380** | **21.1** | 0.595 / 1.248 / 2.191 |
| | D + `corr_eig` | 0.812 | 0.296 | 0.497 | 0.966 | 1.304 | 0.370 | 21.4 | 0.585 / 1.238 / 2.178 |
| | E market 1.5 | **0.832** | **0.321** | **0.521** | 0.950 | 1.335 | 0.343 | 22.1 | 0.585 / 1.238 / 2.178 |

Unlike the `corr_eig` family this one **does** move the factor-level statistics, and always in the
same direction: `Factor Bias Median` 1.227 -> 1.238 (B, D, E) or 1.248 (C), with `Min` and `Max`
moving with it. That is not a side effect, it is the change: lowering `gamma_named` lowers the
predicted variance of every tilt *and* of the 38 sub-industry dummies (there is no
`gamma_industry`, so the body exponent reaches them too), and those columns were already
under-forecast at the factor level (`industries` pooled bias 1.49 above). The split buys the
portfolio's leg ratio at the price of the factor-level median — the opposite trade from
`corr_shrink` / `corr_eig_shrink`, which cannot move a factor bias at all.

Per VIX bucket (`vix_regime_split.py`, `bias = std(realized / sqrt(pred))`):

| row | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | 1.018 | 0.987 | 0.925 | 0.783 | 1.317 | 1.158 | 1.026 |
| | B split 0.85 | 1.018 | 0.986 | 0.923 | 0.778 | 1.293 | 1.124 | 1.019 |
| | C fitted pair | 1.018 | 0.985 | 0.922 | 0.777 | 1.285 | 1.111 | 1.016 |
| | D + `corr_eig` | 0.948 | 0.926 | 0.857 | 0.746 | 1.231 | 1.086 | 0.960 |
| | E market 1.5 | 1.017 | 0.982 | 0.914 | 0.759 | **1.205** | **1.003** | 0.991 |
| `LS minvar unconstrained` | A default | 1.088 | 0.881 | 0.907 | 0.807 | 1.320 | 1.155 | 1.029 |
| | B split 0.85 | 1.088 | 0.881 | 0.907 | 0.808 | 1.314 | 1.156 | 1.027 |
| | C fitted pair | 1.089 | 0.881 | 0.907 | 0.809 | 1.315 | 1.165 | 1.028 |
| | D + `corr_eig` | 0.985 | 0.848 | 0.833 | 0.752 | 1.238 | 1.101 | 0.957 |
| | E market 1.5 | 1.088 | 0.878 | 0.899 | 0.792 | **1.235** | **1.061** | 1.003 |
| `GE 1.25 RA3` | A default | 0.899 | 1.018 | 0.917 | 0.843 | 1.058 | 0.993 | 0.964 |
| | B split 0.85 | 0.897 | 1.017 | 0.912 | 0.845 | 1.067 | 1.003 | 0.965 |
| | C fitted pair | 0.896 | 1.017 | 0.913 | 0.847 | 1.073 | 1.010 | 0.967 |
| | D + `corr_eig` | 0.896 | 1.021 | 0.914 | 0.847 | 1.058 | 0.996 | 0.964 |
| | E market 1.5 | 0.899 | 1.015 | 0.908 | 0.828 | 1.012 | 0.932 | 0.949 |
| `GE 1.5 RA2` | A default | 0.919 | 0.996 | 0.897 | 0.832 | 1.094 | 1.000 | 0.964 |
| | B split 0.85 | 0.916 | 0.999 | 0.894 | 0.835 | 1.106 | 1.020 | 0.967 |
| | C fitted pair | 0.915 | 1.000 | 0.895 | 0.835 | 1.110 | 1.026 | 0.968 |
| | D + `corr_eig` | 0.917 | 0.998 | 0.901 | 0.838 | 1.093 | 1.007 | 0.966 |
| | E market 1.5 | 0.915 | 0.997 | 0.887 | 0.820 | 1.051 | 0.950 | 0.950 |

The two minvar rows improve in the stress bucket and nowhere else, which is what a correction aimed
at the stress leg ratio should do. **The two alpha rows move the other way**: their stress bucket
was already at or a little above 1 (1.058 and 1.094) and B and C push it further out
(1.067 / 1.073 and 1.106 / 1.110). Only `E` — the market raised as well as the tilts lowered —
brings the alpha rows back (1.012 and 1.051), and it pays for that with `% Out` (21.4 -> 23.2 on
the champion, 19.6 -> 27.5 on minvar) and with an MZ slope on minvar that overshoots below 1
(1.272 -> 0.879).

**The mechanism, and how far it goes** (`split_side_gap.py` on `LO minvar tradable`, variances
x 1e4):

| | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| market-factor bias | A / B / C / D | 0.642 | 0.747 | **0.997** | **1.027** | 0.872 |
| tilt-leg bias | A default | 0.674 | 0.737 | **0.689** | 0.781 | 0.703 |
| | B split 0.85 | 0.674 | 0.766 | **0.781** | 0.919 | 0.751 |
| | C fitted pair | 0.674 | 0.777 | **0.815** | **0.973** | 0.768 |
| | D + `corr_eig` | 0.674 | 0.770 | 0.797 | 0.936 | 0.764 |
| leg ratio `V_t / V_m`, pred / real | A default | 0.433 / 0.477 | 0.438 / 0.426 | **0.397 / 0.190** | 0.370 / 0.214 | 0.417 / 0.271 |
| | B split 0.85 | 0.432 / 0.476 | 0.423 / 0.445 | **0.341 / 0.209** | 0.298 / 0.239 | 0.387 / 0.287 |
| | C fitted pair | 0.432 / 0.476 | 0.416 / 0.451 | **0.322 / 0.215** | 0.274 / 0.246 | 0.377 / 0.292 |
| leg-ratio bias (real / pred) | A default | 1.103 | 0.973 | **0.478** | 0.578 | 0.650 |
| | B split 0.85 | 1.103 | 1.052 | **0.614** | 0.801 | 0.742 |
| | C fitted pair | 1.103 | 1.083 | **0.669** | **0.898** | 0.775 |
| | D + `corr_eig` | 1.103 | 1.063 | 0.640 | 0.830 | 0.767 |
| hedge cancellation, pred / real | A default | -0.676 / -0.333 | -0.688 / -0.701 | **-0.683 / -0.487** | -0.669 / -0.490 | -0.682 / -0.528 |
| | B split 0.85 | -0.676 / -0.333 | -0.681 / -0.709 | **-0.652 / -0.497** | -0.624 / -0.500 | -0.666 / -0.536 |
| | C fitted pair | -0.675 / -0.333 | -0.679 / -0.712 | **-0.639 / -0.501** | -0.607 / -0.505 | -0.660 / -0.539 |
| | D + `corr_eig` | -0.623 / -0.321 | -0.633 / -0.693 | -0.617 / -0.497 | -0.592 / -0.500 | -0.622 / -0.530 |

**The market-factor row is one row under A, B, C and D**, because all four leave `gamma_market` at
1.25 — the value `gamma_named` already gave it. It is 0.997 in Q5 and 1.027 in the top decile under
every one of them, which is the precondition the whole construction rests on: the market column was
already calibrated, so the correction has to come out of the tilts and not out of the level.
It does. The tilt leg goes 0.689 -> 0.781 (B) -> 0.815 (C) in the stress quintile and
0.781 -> 0.919 -> 0.973 in the top decile, and the leg-ratio bias — the statistic that is 1 when the
two legs are held at the right relative size whatever their levels — goes **0.478 -> 0.614 -> 0.669**
in Q5 and **0.578 -> 0.801 -> 0.898** in the top decile. In the extreme bucket the fitted pair very
nearly closes the leg-size error outright. The predicted cancellation follows it down:
-0.683 -> -0.652 -> -0.639 against a realized -0.49 to -0.50, which is more than
`corr_eig_shrink` moved it (-0.682 -> -0.637) and is bought without touching a single correlation.

**Leg size against the eigenvector share.** The other half of the gap is the *cross-direction
remainder*: the realized covariance between the directions `F` calls uncorrelated, whose
expectation is zero if `F`'s eigenvectors are right and which no rescaling of variances can reach —
or so the previous sections assumed. On `F_char` (named + sub-industries), in the stress bucket:

| | | gap (real - pred) | of which cross-direction | share |
| --- | --- | --- | --- | --- |
| Q5 (stress) | A default | 2.548 | 1.656 | **65%** |
| | B split 0.85 | 2.134 | 0.120 | **6%** |
| | C fitted pair | 1.901 | -1.029 | -54% |
| Top decile | A default | 3.543 | 1.623 | **46%** |
| | B split 0.85 | 2.934 | -0.400 | -14% |
| | C fitted pair | 2.543 | -2.458 | -97% |

This is the finding the experiment was run for, and it is *not* the clean split the framing
expected. Under the default two thirds of the characteristic stress gap is cross-direction, and the
natural reading was that the split would close the leg-size third and leave the eigenvector two
thirds behind. It does not: **B closes the cross-direction remainder almost exactly** (1.656 ->
0.120 in Q5, 65% of the gap to 6%), and C overshoots it into negative territory. The reason is
that in the two-dimensional market/tilt subspace the leg sizes and the eigenvector orientation are
the *same statement* — an unequal diagonal rescaling rotates the principal axis between the two
legs — so "the eigenvectors are wrong" and "the legs are the wrong relative size" were two
descriptions of one error, and a second exponent fixes both. What survives in `B` is neither: a
**per-direction level** error concentrated in the top-10 directions of `F_char` (bias 1.148 in Q5,
1.208 in the top decile, against 0.974 / 0.900 on the bottom-10). That is a different problem from
the one this section opened with, and it is the one a later correction has to be aimed at.

**Overfitting checks.** The direction holds in both calendar halves on minvar (Q5 bias
1.533 -> 1.505 pre-2020, 1.158 -> 1.136 in 2020+ under B) and on the champion the sign flips
between them (1.263 -> 1.268 pre-2020, 0.906 -> 0.919 in 2020+ — away from 1 in the first half,
toward it in the second). Week-to-week variation of the forecast is essentially unchanged by B and
C (`std(log pred_var)` 0.755 -> 0.766 / 0.771 on minvar, 0.995 -> 0.990 / 0.988 on the champion)
and is the one thing `E` does move (0.812 on minvar, 1.010 on the champion), which is where its
`% Out` comes from.

**The verdict: built, measured, not adopted; all three fields default `null`.** The mechanism is
real, it is the best-evidenced of the three instruments in this family — the split is asked for by
the factor-level fit, by the portfolio leg ratio and by the hedge cancellation independently — and
it is the only one that improves the alpha rows' Sharpe and information ratio consistently
(`GE 1.25 RA3` 0.799 -> 0.809 and IR 0.232 -> 0.260, `GE 1.5 RA2` 0.817 -> 0.828 and 0.297 ->
0.320; `QLIKE` flat on the champion under B, 1.331 -> 1.316 / 1.298 on `GE 1.5 RA2`, and 1.283 ->
1.308 under C on the champion, the one place it costs anything). What holds it back is calibration,
and of the four criteria it was to be judged on it clears one, splits one and fails two:

* *minvar toward 1 without overshoot* — **yes**. Vol Bias 1.026 -> 1.019 / 1.016, Q5 1.317 ->
  1.293 / 1.285, no bucket crossing below the default's.
* *MZ slope not worse* — **mixed**. Better on minvar (1.272 -> 1.133 / 1.083) and on both alpha
  rows (0.339 -> 0.356 / 0.373), *worse* on unconstrained long-short minvar (1.209 -> 1.300 /
  1.395), which is the row where the covariance is the whole story.
* *the alpha rows' stress bucket stays in [0.95, 1.05]* — **no**. It starts at 1.058 / 1.094 and B
  and C push it to 1.067 / 1.106 and 1.073 / 1.110.
* *`Factor Bias Median` unchanged* — **no**, and it cannot be: 1.227 -> 1.238 / 1.248, because
  lowering `gamma_named` lowers 55 columns' variances and the sub-industries among them were
  already under-forecast.

So the honest reading is that the split is a **`LO minvar` correction with an alpha-row side
benefit**, priced in factor-level calibration, and the right next step is not to turn it on but to
give the sub-industry block its own body exponent so that lowering the tilts does not lower it too
— the `gamma_industry` that this section, like the calm-side one before it, keeps running into.
**That was built and scored the same day** ([*The named exponent in three*](#the-named-exponent-in-three-market-tilts-industries-gamma_industry-measured-2026-09-21-instruments-off-by-default)),
and it does exactly what this paragraph predicts and no more: holding the sub-industries at 1.25
takes `Factor Bias Median` back to 1.230 and `Max` to 2.151 at no portfolio cost — every number in
the tables above moves by less than 0.01 — which settles the fourth criterion below and leaves the
other three, the alpha rows' stress bucket included, exactly where they are.

The one row that would be worth revisiting first is `E`: raising the market to 1.5 as well is the
only setting that brings the alpha rows' stress bucket back inside [0.95, 1.05] and the only one
that takes tradable minvar's top decile to 1.003, and it is rejected here on `% Out` and on an MZ
slope that overshoots — both of which are about the *variation* it adds, not about its level.

#### The named exponent in three: market, tilts, industries (`gamma_industry`, measured 2026-09-21, instruments, **off by default**)

**Pre-flip, like the section above.** `gamma_industry` was re-scored under the fixed timing at the
new fit's own value (0.97 against `gamma_named`'s 1.25) and is a clean null there — `Vol Bias` and
`% Out` do not move at all and the stress bucket goes 1.046 to 1.047 — so it remains an instrument
for the reason this section gives plus one more: the block is diagonal-only and carries little of
any deployed book. See
[the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

The section above split `gamma_named` in two and ended on the reason it could not be adopted: the
sub-industry block. `gamma_named` covered the 38 dummies as well as the 17 tilts, so lowering it to
buy the hedge's leg ratio also lowered the variance of the one group of named columns that is
already **under**-forecast, and `Factor Bias Median` went 1.227 -> 1.238 (B) or 1.248 (C). That is
a coupling, not a trade-off, and `factor_cov.gamma_industry` removes it.

**The field.** The sub-industry block's own *body* exponent, resolved by block **label** (the fit's
`industry` block, not a column-name prefix), `null` by default and then `gamma_named` — which is
what those columns took from the day the block existed, so the default is the estimator entry for
entry. Its two hinges follow it: unset, `gamma_tail_industry` and `gamma_calm_industry` fall back to
`gamma_industry` rather than to `gamma_named`, which is the rule `gamma_market`'s hinges already
obeyed and the reason moving one block's body cannot bend a curve nobody asked to bend
(`_industry_body`). With it the named block's three groups each have a body exponent of their own,
as they already each had a calm and a tail one:

| group | columns | `g*` body+tail | what sets it |
| --- | --- | --- | --- |
| market | 1 | **1.24** | `gamma_market` |
| tilts (sectors + styles) | 17 | **0.70** | `gamma_named` |
| sub-industries | 38 | **3.3** | `gamma_industry` |
| residual PCA | 5 | 0.70 | `gamma_pca` |

**Why the industries are scored at 3.0 and not at the fitted 3.3.** 3.32 pooled (H1 3.10, H2 3.50)
is the least trustworthy number in that table. It is an average over 38 columns many of which are
live for only part of the calendar — a dummy with nobody in it takes its block's median variance
(`factor_cov.apply_live_weeks`), so not all of its rows are the column's own; a diagonal-only
block's variances are the noisiest quantity in F and the realized proxy is one squared weekly
return per column per date; and it is an extrapolation far outside the range every other group sits
in (0.70 to 1.24), where the linear-in-`log r` model is being read where the data is thinnest. At
the top-decile ratio of about 1.9, `r ** 3.3` is 8.1x against `r ** 3.0`'s 6.9x — a sixth of the
predicted variance riding on the last 0.3 of a noisy slope. 3.0 is the round number just inside the
half-sample interval, and if the block is ever given an exponent it wants refitting on its own run.

**Four base rows x six settings** (`specs/three_gamma_compare.yaml`, 331 scored rebalances,
2014-01 -> 2026-09; settings written as market / tilts / industries). A = the deployed default
(1.25 for all three); B and C are `split_gamma_compare`'s B and C with the industries **held** at
1.25; D is the fitted triple with the industries at 3.0; E raises the market to 1.5 as the first
calendar half's own fit asks; F is B plus `corr_eig_shrink: nonlinear`.

| row | | Sharpe | IR vs SPY | IR vs minvar | Vol Bias | QLIKE | MZ Slope | % Out | Factor Bias Min / Med / Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A 1.25/1.25/1.25 | **0.733** | **-0.449** | — | 1.026 | 1.521 | 1.272 | 19.6 | 0.562 / **1.227** / 2.151 |
| | B 1.25/0.85/1.25 | 0.721 | -0.460 | -0.409 | 1.019 | 1.545 | 1.144 | 20.7 | 0.585 / **1.230** / 2.151 |
| | C 1.25/0.70/1.25 | 0.720 | -0.461 | -0.371 | 1.016 | 1.538 | 1.102 | 20.7 | 0.595 / **1.230** / 2.151 |
| | D 1.25/0.70/3.00 | 0.711 | -0.464 | -0.344 | 1.018 | 1.514 | 1.145 | 20.7 | 0.595 / 1.262 / 2.138 |
| | E 1.50/0.85/1.25 | 0.717 | -0.464 | -0.393 | **0.991** | 1.538 | **0.882** | 27.5 | 0.585 / **1.230** / 2.151 |
| | F = B + `corr_eig` | 0.729 | -0.455 | **-0.101** | 0.960 | **1.495** | 1.050 | **18.2** | 0.585 / **1.230** / 2.151 |
| `LS minvar unconstrained` | A 1.25/1.25/1.25 | **0.930** | -0.262 | **0.332** | 1.029 | 1.627 | **1.209** | 24.6 | 0.562 / **1.227** / 2.151 |
| | B 1.25/0.85/1.25 | 0.924 | -0.265 | 0.209 | 1.027 | 1.632 | 1.293 | 18.9 | 0.585 / **1.230** / 2.151 |
| | C 1.25/0.70/1.25 | 0.915 | -0.264 | 0.169 | 1.028 | 1.605 | 1.384 | 17.5 | 0.595 / **1.230** / 2.151 |
| | D 1.25/0.70/3.00 | **0.930** | **-0.249** | 0.189 | 1.027 | 1.660 | 1.362 | **17.1** | 0.595 / 1.262 / 2.138 |
| | E 1.50/0.85/1.25 | 0.906 | -0.264 | 0.143 | **1.003** | 1.607 | 1.311 | 30.7 | 0.585 / **1.230** / 2.151 |
| | F = B + `corr_eig` | 0.893 | -0.300 | 0.180 | 0.957 | **1.549** | 1.196 | 20.4 | 0.585 / **1.230** / 2.151 |
| `GE 1.25 RA3` | A 1.25/1.25/1.25 | 0.799 | 0.232 | 0.459 | **0.964** | 1.283 | 0.339 | 21.4 | 0.562 / **1.227** / 2.151 |
| | B 1.25/0.85/1.25 | 0.809 | 0.260 | 0.479 | 0.965 | 1.282 | 0.356 | **21.1** | 0.585 / **1.230** / 2.151 |
| | C 1.25/0.70/1.25 | 0.808 | 0.263 | 0.480 | 0.967 | 1.307 | 0.372 | **21.1** | 0.595 / **1.230** / 2.151 |
| | D 1.25/0.70/3.00 | 0.801 | 0.254 | 0.471 | 0.967 | 1.293 | **0.389** | **21.1** | 0.595 / 1.262 / 2.138 |
| | E 1.50/0.85/1.25 | 0.802 | 0.249 | 0.470 | 0.949 | 1.266 | 0.348 | 23.2 | 0.585 / **1.230** / 2.151 |
| | F = B + `corr_eig` | **0.810** | **0.266** | **0.482** | **0.964** | **1.263** | 0.368 | 22.1 | 0.585 / **1.230** / 2.151 |
| `GE 1.5 RA2` | A 1.25/1.25/1.25 | 0.817 | 0.297 | 0.502 | 0.964 | 1.331 | 0.344 | **21.1** | 0.562 / **1.227** / 2.151 |
| | B 1.25/0.85/1.25 | 0.828 | **0.321** | 0.519 | **0.967** | 1.319 | 0.368 | **21.1** | 0.585 / **1.230** / 2.151 |
| | C 1.25/0.70/1.25 | 0.824 | 0.316 | 0.515 | 0.968 | 1.299 | 0.381 | **21.1** | 0.595 / **1.230** / 2.151 |
| | D 1.25/0.70/3.00 | 0.820 | 0.311 | 0.510 | 0.968 | 1.300 | **0.393** | **21.1** | 0.595 / 1.262 / 2.138 |
| | E 1.50/0.85/1.25 | **0.831** | **0.321** | **0.521** | 0.950 | 1.336 | 0.343 | 22.1 | 0.585 / **1.230** / 2.151 |
| | F = B + `corr_eig` | 0.812 | 0.296 | 0.497 | 0.966 | **1.299** | 0.369 | 21.4 | 0.585 / **1.230** / 2.151 |

**`Factor Bias Median` is the row this experiment was run for, and it answers the question
outright.** Under `split_gamma_compare` the split cost 1.227 -> 1.238 (B) / 1.248 (C) and `Max`
2.151 -> 2.178 / 2.191. With the sub-industries held at 1.25 the whole of `Max` and nearly all of
the median come back: **1.230 and 2.151 under B, C, E and F alike**, whatever the tilts' exponent
is. The 0.003 that remains is the 17 tilts' own contribution, and it is the size a 17-column change
out of 61 should be. So the 2026-09-21 reading was right: the sub-industry block *was* the
factor-level cost of the split, and one field removes it.

**And it costs nothing at the portfolio level, because it buys nothing there either.** Row for row
against `split_gamma_compare`, holding the industries at 1.25 moves tradable minvar's Sharpe by
0.000 (0.721 both ways), its Vol Bias by 0.000 (1.019), its stress bucket by 0.001 (1.294 against
1.293) and the champion's Sharpe by 0.000 (0.809). The sub-industry block is diagonal-only and
uncorrelated with everything else, a long-only minimum-variance book carries very little of it, and
it therefore cannot enter the hedge the split is about. That is exactly why it should be pinned:
it is a column of F the correction was never aimed at, and pinning it is free.

Per VIX bucket (`vix_regime_three.py`, `bias = std(realized / sqrt(pred))`):

| row | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A 1.25/1.25/1.25 | 1.018 | 0.987 | 0.925 | 0.783 | 1.317 | 1.158 | 1.026 |
| | B 1.25/0.85/1.25 | 1.018 | 0.986 | 0.923 | 0.779 | 1.294 | 1.126 | 1.019 |
| | C 1.25/0.70/1.25 | 1.018 | 0.986 | 0.922 | 0.777 | 1.286 | 1.114 | 1.016 |
| | D 1.25/0.70/3.00 | 1.019 | 0.987 | 0.922 | 0.778 | 1.290 | 1.120 | 1.018 |
| | E 1.50/0.85/1.25 | 1.018 | 0.983 | 0.914 | 0.759 | **1.205** | **1.004** | 0.991 |
| | F = B + `corr_eig` | 0.948 | 0.926 | 0.857 | 0.746 | 1.231 | 1.085 | 0.960 |
| `LS minvar unconstrained` | A 1.25/1.25/1.25 | 1.088 | 0.881 | 0.907 | 0.807 | 1.320 | 1.155 | 1.029 |
| | B 1.25/0.85/1.25 | 1.088 | 0.881 | 0.907 | 0.809 | 1.312 | 1.153 | 1.027 |
| | C 1.25/0.70/1.25 | 1.088 | 0.881 | 0.907 | 0.810 | 1.313 | 1.160 | 1.028 |
| | D 1.25/0.70/3.00 | 1.089 | 0.879 | 0.908 | 0.812 | 1.308 | 1.147 | 1.027 |
| | E 1.50/0.85/1.25 | 1.088 | 0.878 | 0.899 | 0.793 | **1.233** | **1.057** | 1.003 |
| | F = B + `corr_eig` | 0.984 | 0.848 | 0.833 | 0.753 | 1.238 | 1.101 | 0.957 |
| `GE 1.25 RA3` | A 1.25/1.25/1.25 | 0.899 | 1.018 | 0.917 | 0.843 | 1.058 | 0.993 | 0.964 |
| | B 1.25/0.85/1.25 | 0.898 | 1.018 | 0.913 | 0.845 | 1.066 | 1.002 | 0.965 |
| | C 1.25/0.70/1.25 | 0.897 | 1.018 | 0.914 | 0.848 | 1.072 | 1.009 | 0.967 |
| | D 1.25/0.70/3.00 | 0.899 | 1.018 | 0.916 | 0.847 | 1.067 | 1.003 | 0.967 |
| | E 1.50/0.85/1.25 | 0.899 | 1.015 | 0.908 | 0.828 | **1.012** | 0.932 | 0.949 |
| | F = B + `corr_eig` | 0.897 | 1.021 | 0.914 | 0.847 | 1.058 | 0.995 | 0.964 |
| `GE 1.5 RA2` | A 1.25/1.25/1.25 | 0.919 | 0.996 | 0.897 | 0.832 | 1.094 | 1.000 | 0.964 |
| | B 1.25/0.85/1.25 | 0.917 | 0.999 | 0.894 | 0.834 | 1.105 | 1.019 | 0.967 |
| | C 1.25/0.70/1.25 | 0.916 | 1.000 | 0.895 | 0.835 | 1.110 | 1.025 | 0.968 |
| | D 1.25/0.70/3.00 | 0.918 | 1.002 | 0.896 | 0.836 | 1.103 | 1.017 | 0.968 |
| | E 1.50/0.85/1.25 | 0.916 | 0.997 | 0.887 | 0.820 | **1.050** | 0.949 | 0.950 |
| | F = B + `corr_eig` | 0.918 | 0.998 | 0.901 | 0.838 | 1.092 | 1.007 | 0.966 |

Nothing here has moved from the two-exponent run by more than 0.01, which is the same finding read
at the portfolio level, and the conclusion the split section reached survives it unchanged: **the
alpha rows' stress bucket is still outside `[0.95, 1.05]` under B, C and D** (1.066 / 1.105,
1.072 / 1.110, 1.067 / 1.103 against A's 1.058 / 1.094), and **`E` is still the only setting that
brings it back** (1.012 / 1.050). The sub-industries were barely in that number to begin with: `C`
and `D` differ in nothing but that block's exponent, 1.25 against 3.00, and the alpha rows' stress
bucket moves 1.072 -> 1.067 and 1.110 -> 1.103 between them.

**The factor-level tables, which is where the exponents actually act** (`factor_group_bias.py`,
pooled `sqrt(mean(realized_var_k / pred_var_k))` over each group's columns and each bucket's dates;
`LO minvar tradable`'s diagnostics, but the groups are the factor model's and not the book's). Note
that these are the **applied** forecasts, VIX multiplier included — the number each setting actually
produced — where the `g*` table above and `scripts/vix_gamma_fit.py` report the same statistic with
the multiplier divided out, which is why the sub-industries read 1.315 pooled here and 1.49 there
(1.227 here if the calm side is excluded as it is there):

| group | setting | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| market (1 column) | A / B / C / D / F | 0.763 | 0.873 | 0.811 | 0.818 | 1.194 | 1.087 | 0.905 |
| | E `gamma_market: 1.5` | 0.762 | 0.870 | 0.803 | 0.801 | **1.121** | **0.991** | 0.881 |
| tilts (17) | A 1.25 | 1.200 | 1.039 | 0.995 | 0.958 | 0.879 | 0.866 | 1.020 |
| | B 0.85 | 1.201 | 1.044 | 1.010 | 0.990 | **0.984** | **1.010** | 1.049 |
| | C / D 0.70 | 1.201 | 1.046 | 1.015 | 1.003 | 1.029 | 1.072 | 1.062 |
| sub-industries (38) | A / B / C / E / F 1.25 | **1.457** | 1.329 | 1.369 | 1.238 | 1.156 | 1.148 | **1.315** |
| | D 3.00 | **1.960** | 1.502 | 1.366 | 1.090 | 0.762 | **0.649** | 1.398 |
| residual PCA (5) | every row | 0.986 | 0.926 | 1.000 | 0.980 | 0.990 | 0.981 | 0.977 |

Three things come off that table.

* **The tilts' exponent is where the fit and the calibration agree.** At 1.25 the 17 columns are
  over-forecast in stress (0.879 in Q5, 0.866 in the top decile) and under-forecast in calm
  (1.200); 0.85 takes the stress end to 0.984 / 1.010 without touching the calm end, and 0.70
  overshoots it to 1.029 / 1.072. **B is the better-calibrated of the two at factor level**, which
  is the opposite of the ordering the pooled `g*` implied and is worth more than it, the bias being
  the statistic the portfolios are judged on.
* **The market column is under-forecast in stress at *factor* level** (1.194 in Q5) even though its
  *portfolio leg* is calibrated (0.997, next table). Those are not in conflict — the leg is the
  book's exposure squared times the variance, and the book's market exposure is the one number the
  long-only constraint pins — but it is the fit's case for `E`, and `E` takes the factor-level
  stress bias to 1.121 / 0.991.
* **The sub-industry block's error is a *level* error, and an exponent is the wrong instrument for
  it.** Under-forecast in every bucket and **worst where it is calmest** — 1.457, 1.329, 1.369,
  1.238, 1.156 down the quintiles — which is a curve sloping the wrong way for `r ** g` to fix: any
  `g` large enough to lift the calm end lifts the stress end more. `D` demonstrates exactly that,
  taking Q1 to 1.960 and the top decile to 0.649 (a 35% *over*-forecast where there was a 15%
  under-forecast) and `Factor Bias Median` from 1.230 to 1.262 with `Min` at 0.595. **D is
  rejected, and the fitted 3.3 with it**: the 38 dummies want a scale on their variances — or a
  base F that estimates 38 part-time diagonal columns from 104 weeks better than this one does —
  not another curve in `r`.

**The mechanism at the portfolio level is the split's, unchanged** (`three_side_gap.py`,
`LO minvar tradable`, variances x 1e4). `A`, `B` and `D` all leave `gamma_market` at 1.25, so the
market-factor row is one row; the sub-industry leg is added because it is the block this section is
about, and it is the row `D` breaks:

| | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| market-factor bias | A / B / D | 0.642 | 0.747 | **0.997** | **1.027** | 0.872 |
| tilt-leg bias | A 1.25 | 0.674 | 0.737 | 0.689 | 0.781 | 0.703 |
| | B 0.85 | 0.675 | 0.766 | **0.779** | **0.916** | 0.750 |
| | D 0.70 | 0.676 | 0.778 | **0.799** | **0.949** | 0.761 |
| leg ratio `V_t / V_m`, pred / real | A | 0.433 / 0.477 | 0.438 / 0.426 | 0.397 / 0.190 | 0.370 / 0.214 | 0.417 / 0.271 |
| | B | 0.432 / 0.478 | 0.422 / 0.445 | 0.340 / 0.208 | 0.297 / 0.236 | 0.387 / 0.286 |
| | D | 0.434 / 0.482 | 0.415 / 0.451 | 0.317 / 0.204 | 0.267 / 0.228 | 0.374 / 0.285 |
| leg-ratio bias (real / pred) | A | 1.103 | 0.973 | **0.478** | 0.578 | 0.650 |
| | B | 1.105 | 1.052 | **0.611** | 0.795 | 0.740 |
| | D | 1.111 | 1.086 | **0.643** | **0.852** | 0.762 |
| hedge cancellation, pred / real | A | -0.676 / -0.333 | -0.688 / -0.701 | **-0.683 / -0.487** | -0.669 / -0.490 | -0.682 / -0.528 |
| | B | -0.676 / -0.333 | -0.681 / -0.709 | **-0.651 / -0.495** | -0.624 / -0.496 | -0.666 / -0.535 |
| | D | -0.676 / -0.333 | -0.678 / -0.711 | **-0.636 / -0.485** | -0.601 / -0.480 | -0.658 / -0.529 |
| sub-industry leg bias | A / B | 1.274 | 1.05 / 1.08 | 0.840 / 0.804 | 0.792 / 0.687 | 1.016 / 1.005 |
| | **D 3.00** | **1.733** | 0.942 | **0.449** | **0.321** | 0.796 |
| bias, bottom-10 / top-10 of F_char | A | 0.923 / 1.058 | 0.750 / 0.838 | **0.965 / 1.106** | 0.915 / 1.176 | 0.862 / 1.024 |
| | B | 0.924 / 1.060 | 0.777 / 0.890 | **0.927 / 1.151** | 0.872 / 1.211 | 0.860 / 1.061 |
| | D | 0.952 / 1.080 | 0.751 / 0.937 | 0.863 / 0.934 | 0.848 / 0.810 | 0.840 / 0.959 |

Read down the leg rows and `B` here is `split_gamma_compare`'s `B` to three decimals — the
sub-industry block genuinely was not in that mechanism. Read the last two rows and `D` is a
different kind of failure from the one the split table showed: it does flatten the top-10 gradient
(1.151 -> 0.934 in Q5, 1.211 -> 0.810 in the top decile), but by over-forecasting a block the book
barely holds, and the sub-industry leg it does that with goes from a calibrated 1.016 pooled to a
**3x over-forecast in the top decile (0.321)**. That is the same failure mode `corr_shrink: 0.25`
was rejected for on 2026-09-20: a statistic pushed through 1 rather than toward it.

**Overfitting checks.** The direction holds in both calendar halves on minvar (Q5 bias
1.533 -> 1.505 pre-2020 and 1.158 -> 1.137 in 2020+ under `B`, 1.499 / 1.135 under `D`; top decile
1.001 -> 0.971 / 0.962 and 1.198 -> 1.163 / 1.157), and on the champion the sign still flips
between them (1.263 -> 1.267 pre-2020, away from 1; 0.906 -> 0.918 in 2020+, toward it). Week-to-
week variation of the forecast is essentially unchanged by `B`, `C` and `D` (`std(log pred_var)`
0.755 -> 0.767 / 0.771 / 0.774 on minvar, 0.995 -> 0.990 / 0.988 / 0.990 on the champion) and `E`
is still the one setting that moves it (0.812 and 1.010), which is where its `% Out` comes from.
Turnover is flat on every row but the unconstrained long-short book, where the split costs it
(61.2 -> 63.9 under `B`, 65.1 under `C`, **67.3 under `D`**) — the one place the sub-industry
exponent is not free, because that book is the one that actually loads on those columns.

**The verdict: `gamma_industry` is adopted as the split's companion field and stays `null` as a
default; the three-group exponent is still not turned on.** Against the four criteria:

* *`Factor Bias Median` back at ~1.227* — **yes, and this was the open question.** 1.238 / 1.248
  under the two-exponent split, **1.230** under `B`, `C`, `E` and `F` here, with `Max` back at the
  default's 2.151. The sub-industries were the whole of it.
* *minvar toward 1 without overshoot* — **yes**, as before: Vol Bias 1.026 -> 1.019 / 1.016 / 1.018,
  Q5 1.317 -> 1.294 / 1.286 / 1.290, no bucket crossing below the default's.
* *MZ slope not worse on any row* — **no**, and this is unchanged too: better on tradable minvar
  (1.272 -> 1.144 / 1.102) and on both alpha rows (0.339 -> 0.356 / 0.372), *worse* on
  unconstrained long-short minvar (1.209 -> 1.293 / 1.384).
* *the alpha rows' stress bucket stays in `[0.95, 1.05]`* — **no**. 1.058 / 1.094 under `A`,
  1.066 / 1.105 under `B`, 1.072 / 1.110 under `C`, 1.067 / 1.103 under `D`. Only `E` clears it
  (**1.012 / 1.050**), and only `E` takes tradable minvar's top decile to 1.004 — at the same
  price it was rejected for before (`% Out` 21.4 -> 23.2 on the champion, 19.6 -> 27.5 on minvar,
  and an MZ slope of 0.882 on minvar, overshooting below 1).
* *Sharpe / turnover neutral or better* — **mixed, unchanged.** The alpha rows gain
  (`GE 1.25 RA3` 0.799 -> 0.809 and IR 0.232 -> 0.260, `GE 1.5 RA2` 0.817 -> 0.828 and 0.297 ->
  0.321), tradable minvar loses 0.012 of Sharpe, and the unconstrained book pays in turnover.

So the honest reading is that `gamma_industry` did exactly what it was built to do — it removed a
side effect — and that the side effect was never what was holding the split back. **The open
question is the one `E` raises**, and it is now the only one: raising the market column's exponent
as well as lowering the tilts' is the only setting that calibrates the alpha rows' stress bucket
and the only one that takes tradable minvar's top decile to 1.00, and what stands against it is the
week-to-week *variation* it adds rather than any level it gets wrong. `F` (`B` + `corr_eig_shrink`)
is the other row worth noting: best QLIKE and IR on the champion of any setting here (1.263 and
0.266) and the best `% Out` on minvar (18.2), but it pushes minvar's pooled bias through 1 to 0.960
and leaves the alpha rows' stress bucket exactly where `A` had it.

**What is left, and what it is made of.** The split section ended on a *per-direction* error in
the top ten eigen-directions of `F_char` (bias 1.151 in Q5 and 1.211 in the top decile under `B`,
against 0.927 / 0.872 on the bottom ten) and asked what it is. Table E of `three_side_gap.py`
answers it, and the first thing to say is that "the top ten directions of `F_char`" is not one kind
of thing: **`F_char` is block-diagonal**, so every eigenvector of it lies entirely inside the named
block or is a single sub-industry column, and which of the two fills a given rank changes from week
to week (rank 3 is a sub-industry column on 55% of the dates and a named-block direction on the
rest). Sorted that way the ten slots are **five named-block directions and a tail of single
sub-industry columns that the book has essentially no exposure to** — 0.004 of the 5.87 predicted
in the stress bucket, against the named directions' 5.866. So the whole of the surviving excess is
in the named block's own leading directions, and this is the table (`B`, variances x 1e4, squared
loadings averaged over the run — an eigenvector is a unit vector, so its squared entries are a
distribution over the 18 named columns):

| named dir | market | sectors | styles | largest columns | pred Q5 | share of Q5 gap | share of decile gap | Q1 | Q2 | Q3 | Q4 | Q5 | Top dec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.20 | 0.75 | 0.05 | `sector_Energy` .21, `sector_Utilities` .21, `market` .20 | 2.260 | 3% | 15% | 0.80 | 0.89 | 0.88 | 0.73 | **1.01** | **1.07** |
| 2 | 0.14 | 0.84 | 0.02 | **`sector_Energy` .50**, `market` .14 | 0.546 | **33%** | **34%** | 1.27 | 1.13 | 0.94 | 1.20 | **1.47** | **1.62** |
| 3 | **0.34** | 0.64 | 0.02 | `market` .34, `sector_Real Estate` .15, `sector_Utilities` .14 | 2.074 | 26% | 0% | 1.20 | 1.30 | 0.87 | 0.78 | 1.11 | 1.00 |
| 4 | 0.11 | 0.86 | 0.03 | **`sector_Materials` .13**, `market` .11, `sector_Information Technology` .10 | 0.828 | **40%** | **52%** | 0.80 | 0.77 | 0.79 | 1.03 | **1.38** | **1.69** |
| 5 | 0.03 | 0.96 | 0.01 | `sector_Materials` .29, `sector_Communication Services` .16 | 0.133 | -3% | -1% | 1.33 | 0.90 | 0.86 | 0.88 | 0.75 | 0.82 |
| sub-industry slots | — | — | — | one `ind_` column at a time | **0.004** | -0% | -0% | 1.40 | 1.28 | 1.46 | 1.17 | 0.87 | 0.77 |

Four readings:

* **Two directions carry it**: named 2 and named 4, 73% of the stress-bucket excess between them
  and 86% of the top decile's. They are the two most nearly *pure sector* directions of the five —
  market share 0.14 and 0.11 — and each is dominated by one sector: `Energy` at a squared share of
  0.50 in the first, `Materials` and `Information Technology` in the second.
* **The market is not in it, and neither are the styles.** Direction 1, the market-plus-sector
  mixture the leading eigenvalue always is, is calibrated in stress under `B` (1.01 in Q5, 1.07 in
  the decile) and contributes 3% of the excess; direction 3, the most market-heavy of the five
  (0.34), contributes 0% of the decile's. The styles' share of every one of the five is 0.05 or
  less, so no style is anywhere near this.
* **It is mostly a *regime* error, not a level one — which is the opposite of what the split
  section's phrase "per-direction level error" suggested.** Direction 4's bias runs
  0.80 / 0.77 / 0.79 / 1.03 / 1.38 / 1.69 across the buckets: a clean monotone ramp in the VIX
  ratio, over-forecast in the three calm buckets and 69% under-forecast in the top decile. That is
  exactly what an exponent on those directions is for and exactly what a scale would not fix.
  Direction 2 is the mixed case — a *level* of about 1.2 through Q1-Q4 with a stress steepening on
  top of it (1.47, 1.62) — so it wants both.
* **And the split *moved* the error here rather than leaving it.** Under `A` the same table puts
  153% of the stress excess on direction 3 (bias 1.485 in Q5, 1.589 in the decile) with
  directions 2 and 4 near calibrated (1.101 and 0.878); `B` fixes direction 3 (1.113 / 1.002) and
  pushes 2 and 4 out, because the exponent it lowered from 1.25 to 0.85 is the only thing that
  scales them and they were the columns that could least afford it. The market/tilt split is one
  number over seventeen tilt columns, and this is the same complaint one level further in: the
  tilts are not one thing either, and `Energy` and `Materials` are where that shows.

No fix is proposed here. The natural next unit is per-*sector* rather than per-column, and the
honest question before reaching for one is whether five directions with `Energy`, `Utilities`,
`Real Estate` and `Materials` at their heads are a fact about the market or a fact about a
104-week sample covariance of eighteen columns.

#### The regime layer: state-conditional variances on the named block (built 2026-09-20, re-measured net of the exponent 2026-09-21, **off by default**)

**Scored once more on the fixed model, and still off.** Every table in this section was produced
under `exposure_timing: contemporaneous`; `regime_method: vix_soft` was re-run under `lagged` as
part of the exponent refit and fails there the way the other tail corrections do — it buys QLIKE
(champion 1.284 -> 1.272, tradable minvar 1.571 -> 1.507) and the first half's tail, and overshoots
the second half's top decile (0.894 -> 0.787) while halving tradable minvar's MZ slope
(0.871 -> 0.551). The layer's own diagnosis — that what is left after the exponent is a *shape*
error the exponent cannot reach — survives the fix and is if anything sharpened by it; what does not
survive is any of these numbers. See
[the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

Everything in the section above is a *constant*, and both errors it answers are constants. What
they leave behind is not. The sharpest statement of it is the **leg-size** measurement
(`corr_legs.py`, then `regime_side_gap.py`): `LO minvar tradable` hedges its unit market exposure
with sector and style tilts, and the realized variance of the tilt leg relative to the market leg
collapses in stress while the model's does not.

| `LO minvar tradable` | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v_s / v_m` predicted | A (default) | 0.434 | 0.444 | 0.422 | 0.441 | **0.396** | **0.367** | 0.417 |
| `V_s / V_m` realized | | 0.472 | 0.369 | 0.362 | 0.372 | **0.196** | **0.217** | 0.270 |
| ratio bias (real / pred) | | 1.086 | 0.831 | 0.857 | 0.844 | **0.495** | **0.590** | 0.647 |

The legs move apart by a factor of 2.4 between the calmest and the most stressed quintile and `F`
lets them move apart by 1.16, because one exponent `gamma_named` multiplies all 18 named variances
by the same power of `r`. *One* exponent is a statement about the **level** of factor risk and this
is a statement about its **shape**, so no hinge or knot on `gamma_named` can reach it. **Two** can
reach part of it, and that is what `gamma_market` above is: giving the market column its own
exponent makes the leg ratio `r ** (g_t - g_m)`, which moves monotonically with the VIX and closes
about half of this table's Q5 error (ratio bias 0.478 -> 0.669 at the fitted pair). What it cannot
express is a ratio that is *flat in calm and collapses in stress* rather than sliding with a fixed
elasticity — which is what the table shows, 1.09 / 0.83 / 0.86 / 0.84 then 0.50 — and that is what
the layer below is for.

**What the layer is.** `factor_cov.regime_method` adds, on the named and sub-industry blocks only:

```
s_t in {calm, stress}   hysteresis threshold on r:   enter above `regime_threshold`,
                        leave below `regime_threshold - regime_hysteresis`
g_tk                    = f_tk / exp(phi_k(x_t) / 2)      the week's factor return NET of the
                          VIX exponent this block would have been given at that week's own ratio
rho_k                   = mean{g_tk^2 : t stress} / mean{g_tk^2 : t calm}, over the EXPANDING
                          history of weekly factor returns up to this rebalance, shrunk in logs
                          toward the block's pooled ratio, clipped to [1, 25]
m_k                     = c_k in calm, rho_k c_k in stress, with c_k = 1 / ((1 - pi_s) + pi_s rho_k)
F                       -> diag(sqrt(m)) F diag(sqrt(m))
```

`pi_s` is the stress fraction of the current window's own weeks, so `m_k` averages to 1 over the
window: the layer **redistributes** the window's variance between the states and adds no level.
The shrinkage weight is the empirical-Bayes / James-Stein one, `tau^2 / (tau^2 + sigma^2)` with
`sigma^2 = mean_k(2/n_s + 2/n_c)` the sampling variance of `log rho_hat` and `tau^2` the part of
the observed dispersion that noise cannot explain, so a block with few stress weeks is pooled
outright. **The correlations are not touched**: pooled across states and shrunk by `corr_shrink`,
because the correlation error was measured as a level error in every bucket and a state-conditional
18 x 18 correlation matrix from ~124 stress weeks is not estimable. `regime_method: vix_soft` is
the continuous cousin — a logistic stress weight `w_t = sigmoid((log r - log threshold) /
regime_width)` and `rho_k ** w_t` in place of the two levels — and is the per-factor VIX gamma done
as a two-point response; it converges on `vix_state` as the width goes to zero.
`regime_replace_exponent: true` zeroes the body, tail *and* calm exponents on exactly those blocks
— and therefore nets nothing, `phi_k` being identically zero there, which is right: with no
exponent left on a block there is nothing to divide out.
See [`pipeline/estimation/regime.py`](pipeline/estimation/regime.py) and `specs/regime_compare.yaml`.

**Why `rho_k` is measured net of the exponent** (the 2026-09-21 correction; the first scoring of
this layer did not, and that is the whole of what was wrong with it). The layer is a *second*
multiplier on the same variances the exponent already scales — the composed multiplier on factor
`k` is `exp(phi_k(x_t)) m_k` — so `rho_k` has to be the state response the exponent has **not**
already taken. Measured on the raw returns it is the whole of it and the two multiply: `r ** 1.25`
supplies about 2.4x of market variance between a calm week and a stressed one, the raw ratio came
out at `rho_market = 5.5`, and the product over-forecast the stress market variance by exactly that
2.4 (37.1 predicted against 15.5 realized, x 1e4). Dividing each past week's return by
`exp(phi_k(x_t) / 2)` — the same per-block curve, body exponent and both hinges, evaluated at that
week's own VIX ratio — leaves the ratio of what the exponent cannot explain. It is the exponent's
*shape in r* that is divided out, not its level, so the two measurements are of one curve and
cannot double-count it.

**The state series and `rho_k`** (`regime_state_summary.py`, 744 weekly factor returns 2012-01-20
to 2026-04-17). The state machine is unchanged by the netting. At the default `threshold: 1.4`,
`hysteresis: 0.15`: **124 weeks in stress (16.7%), 25 episodes, mean length 4.96 weeks** (median 2,
max 39). The dead band is doing its job — at zero hysteresis the same path gives 104 stress weeks
in 30 episodes of mean length 3.47, i.e. 60 state changes against 50. `threshold: 1.3` gives
154 weeks / 31 episodes and `1.6` gives 72 / 16.

`rho_k` at the last rebalance, named block, **net of the exponent** (James-Stein weight 0.970, all
18 columns estimable at `n_s = 124` against `n_c = 620`), with the raw ratio the first scoring used
beside it:

| factor | `rho_k` netted | raw | `m` calm | `m` stress |
| --- | --- | --- | --- | --- |
| **market** | **1.529** | 5.483 | 0.912 | 1.395 |
| `sector_Consumer Staples` | 1.238 | 4.160 | 0.958 | 1.187 |
| `sector_Energy` | 1.176 | 3.079 | 0.969 | 1.139 |
| `sector_Consumer Disc.` | 1.000 | 3.210 | 1.000 | 1.000 |
| `sector_Health Care` | 1.000 | 2.520 | 1.000 | 1.000 |
| `sector_Real Estate` | 1.000 | 2.469 | 1.000 | 1.000 |
| `rate_beta` | 1.000 | 2.348 | 1.000 | 1.000 |
| `momentum` | 1.000 | 2.323 | 1.000 | 1.000 |
| `sector_Info Tech` | 1.000 | 2.116 | 1.000 | 1.000 |
| `sector_Materials` | 1.000 | 2.059 | 1.000 | 1.000 |
| `sector_Utilities` | 1.000 | 1.981 | 1.000 | 1.000 |
| `sector_Comm. Svcs` | 1.000 | 1.892 | 1.000 | 1.000 |
| `sector_Industrials` | 1.000 | 1.752 | 1.000 | 1.000 |
| `sector_Unknown` | 1.000 | 1.506 | 1.000 | 1.000 |
| `sector_Financials` | 1.000 | 1.495 | 1.000 | 1.000 |
| `reversal` | 1.000 | 1.434 | 1.000 | 1.000 |
| `volatility` | 1.000 | 1.174 | 1.000 | 1.000 |
| `beta` | 1.000 | 1.000 | 1.000 | 1.000 |
| *pooled ratio* | *1.000* (floored) | *1.908* | | |

The sub-industry block: pooled 1.000 against a raw 1.429, James-Stein weight 0.658, 34 of 38
columns estimable, netted `rho_k` quantiles 1.00 / 1.00 / 1.00 / 1.00 / 1.14 (raw: 1.00 / 1.21 /
1.43 / 1.67 / 2.95).

**This is the real finding.** Netting does not merely scale the ratios down; on this model's
exponent it removes almost all of the *dispersion* the raw ratios showed. The calm-side hinge
(`gamma_calm_named: 2.5`) discounts sub-median weeks hard and `r ** 1.25` lifts stressed ones, so
the exponent alone already supplies a stress/calm variance ratio of roughly 2.5-3 on every named
column — more than the whole raw ratio of 15 of the 18. Those columns' netted ratios come out
*below* 1 and are floored there (`RHO_FLOOR`; a netted ratio under 1 means "the exponent has this
column covered", and cutting a factor's stress variance on that evidence is the one direction of
error a risk model cannot afford). What survives is the market at 1.53 and two sectors — so the
layer, correctly composed, is a **market correction**, not the 18-column per-factor model the raw
ratios suggested. The dispersion the leg-size table asked for was there; most of it was the
exponent's own curve reflected back.

**The shape error, and how much of it the netted layer closes.** Ratio bias
`(V_s/V_m) / (v_s/v_m)`, 1.0 meaning the model got the named block's *shape* right in that bucket:

| `LO minvar tradable` | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| ratio bias | A (default) | 1.086 | 0.844 | **0.495** | **0.590** | 0.647 |
| | B (`vix_state`) | 1.036 | 0.809 | **0.683** | **0.830** | 0.749 |
| | D (`vix_soft`) | 1.038 | 0.837 | **0.610** | **0.792** | 0.709 |
| | C (`replace_exponent`) | 0.876 | 0.752 | **0.830** | **1.030** | 0.754 |

About half the stress-bucket shape error, where the raw layer closed nearly all of it (0.891 under
`B`) — the difference is exactly the 15 floored columns. `C` is unchanged from the first scoring,
as it must be: with the exponent zeroed on these blocks there is nothing to net.

**And the level now composes.** The same attribution on the market leg alone (variances x 1e4):

| `LO minvar tradable` | | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- |
| predicted market variance | A | 2.975 | 6.912 | 15.676 | 17.889 | 6.798 |
| | B netted | 2.566 | 6.044 | **22.065** | **25.975** | 7.600 |
| | *B raw (was)* | *1.666* | *4.523* | ***37.127*** | ***46.490*** | *9.644* |
| | D netted | 2.612 | 6.690 | 19.589 | 24.514 | 7.299 |
| | C | 3.822 | 3.635 | 17.298 | 16.889 | 6.181 |
| realized market variance | (all) | 1.217 | 4.092 | 15.510 | 18.296 | 5.185 |
| market factor bias | A | 0.640 | 0.769 | **0.995** | **1.011** | 0.873 |
| | B netted | 0.689 | 0.823 | **0.838** | **0.839** | 0.826 |
| | *B raw (was)* | *0.855* | *0.951* | ***0.646*** | ***0.627*** | *0.733* |
| | D netted | 0.683 | 0.782 | **0.890** | **0.864** | 0.843 |
| | C | 0.564 | 1.061 | 0.947 | 1.041 | 0.916 |

The 2.4x stress over-forecast is gone (37.1 -> 22.1 against a realized 15.5) and what is left is a
1.4x, which is the market's own netted `rho` of 1.53 arriving on top of an exponent that was
already calibrated there (`A`'s stress market bias is 0.995). **The double-count is fixed and the
residual is a smaller one of the same sign**: whatever the layer adds to the market in stress, the
exponent has already added.

Portfolio-level bias by VIX bucket (`vix_regime_regime.py`; `bias = std(realized / sqrt(pred))`):

| row | | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A default | 1.023 | 0.987 | 0.826 | 0.906 | **1.225** | **1.101** | 1.011 |
| | B state | 1.040 | 1.008 | 0.846 | 0.950 | **1.114** | **0.996** | 1.004 |
| | C replace | 0.821 | 0.966 | 0.938 | 1.287 | 1.253 | 1.301 | 1.076 |
| | D soft | 1.040 | 1.003 | 0.833 | 0.904 | **1.152** | **1.006** | **1.001** |
| | E thr 1.3 | 1.062 | 1.023 | 0.863 | 0.919 | **1.049** | **0.961** | 0.994 |
| | F thr 1.6 | 1.030 | 1.001 | 0.835 | 0.940 | 1.193 | 0.957 | 1.015 |
| | G calm only | 1.121 | 1.110 | 0.964 | 1.216 | 1.359 | 1.419 | 1.169 |
| `LS minvar unconstrained` | A default | 1.099 | 0.913 | 0.881 | 0.919 | **1.239** | **1.102** | 1.031 |
| | B state | 1.110 | 0.932 | 0.900 | 0.956 | **1.142** | **1.010** | 1.024 |
| | D soft | 1.111 | 0.927 | 0.888 | 0.914 | **1.172** | **1.020** | **1.021** |
| | E thr 1.3 | 1.129 | 0.944 | 0.917 | 0.932 | 1.078 | 0.978 | 1.015 |
| | F thr 1.6 | 1.102 | 0.925 | 0.888 | 0.945 | 1.213 | 0.980 | 1.034 |
| `GE 1.25 RA3` | A default | 0.901 | 1.011 | 0.900 | 0.899 | **0.982** | **0.981** | 0.952 |
| | B state | 0.931 | 1.031 | 0.926 | 0.934 | **0.920** | 0.929 | 0.961 |
| | D soft | 0.925 | 1.027 | 0.914 | 0.901 | **0.946** | 0.937 | 0.956 |
| | E thr 1.3 | 0.950 | 1.044 | 0.936 | 0.912 | **0.881** | 0.903 | 0.958 |
| | F thr 1.6 | 0.924 | 1.027 | 0.919 | 0.929 | **0.958** | 0.904 | 0.965 |
| `GE 1.5 RA2` | A default | 0.949 | 1.015 | 0.904 | 0.907 | **0.999** | **0.960** | 0.965 |
| | B state | 0.973 | 1.035 | 0.931 | 0.936 | **0.938** | 0.920 | 0.973 |
| | D soft | 0.971 | 1.028 | 0.919 | 0.902 | **0.962** | 0.927 | 0.967 |
| | E thr 1.3 | 0.993 | 1.045 | 0.949 | 0.909 | **0.893** | 0.902 | 0.969 |
| | F thr 1.6 | 0.957 | 1.029 | 0.920 | 0.930 | **0.981** | 0.901 | 0.974 |

Read against the raw scoring this is a different layer. Minimum-variance's stress under-forecast
(1.225 / 1.239) is **reduced and no longer overshot** — 1.114 / 1.142 under `B`, top decile 1.101 ->
0.996 — where the raw layer drove it to 0.863 / 0.930 and the top decile to 0.743. And the alpha
rows' stress bucket, the one number the simple model got right and the raw layer broke (0.77-0.84),
is now 0.92-0.98: only `F` (threshold 1.6) keeps both alpha rows inside 0.95-1.05, with `D` just
outside on the champion (0.946) and inside on the higher-gross row (0.962).

Portfolio-level cost:

| row | | Vol Bias | QLIKE | MZ Slope | `Factor Bias` min / med / max | Sharpe | Max DD | Avg Turnover | % Out [0.8,1.25] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LO minvar tradable` | A | 1.011 | 1.487 | **1.256** | 0.566 / **1.226** / 2.014 | **0.738** | -31.9 | **25.2** | **20.4** |
| | B | 1.004 | 1.475 | 0.674 | 0.566 / **1.226** / 2.014 | 0.728 | -31.8 | 25.7 | 25.3 |
| | C | 1.076 | 1.553 | 0.659 | 0.591 / 1.299 / 2.557 | 0.717 | -32.0 | 26.4 | **17.1** |
| | D | **1.001** | 1.455 | 0.774 | 0.566 / **1.226** / 2.014 | 0.732 | -31.8 | 25.7 | 24.2 |
| | E | 0.994 | **1.429** | 0.717 | 0.566 / **1.226** / 2.014 | 0.707 | -31.9 | 26.2 | 26.8 |
| | F | 1.015 | 1.528 | 0.530 | 0.566 / **1.226** / 2.014 | 0.730 | **-31.7** | 25.7 | 29.7 |
| | G | 1.169 | 1.525 | 0.714 | 0.657 / 1.302 / 2.557 | 0.725 | -32.0 | 26.3 | 34.2 |
| `LS minvar unconstrained` | A | 1.031 | **1.549** | **1.197** | 0.566 / **1.226** / 2.014 | **0.953** | -23.7 | **59.3** | **26.4** |
| | B | 1.024 | 1.580 | 0.850 | 0.566 / **1.226** / 2.014 | 0.928 | -21.9 | 60.7 | 32.7 |
| | C | 1.110 | 1.647 | 0.863 | 0.591 / 1.299 / 2.557 | 0.850 | **-18.6** | 63.8 | 18.6 |
| | D | **1.021** | 1.554 | 0.993 | 0.566 / **1.226** / 2.014 | 0.942 | -22.0 | 60.1 | 33.8 |
| | E | **1.015** | 1.562 | 0.872 | 0.566 / **1.226** / 2.014 | 0.906 | -21.6 | 62.5 | 28.6 |
| | F | 1.034 | 1.616 | 0.827 | 0.566 / **1.226** / 2.014 | 0.933 | -20.6 | 60.5 | 35.7 |
| `GE 1.25 RA3` | A | **0.952** | **1.416** | 0.347 | 0.566 / **1.226** / 2.014 | 0.759 | -45.0 | 30.2 | 23.0 |
| | B | 0.961 | 1.445 | 0.267 | 0.566 / **1.226** / 2.014 | 0.766 | -45.1 | 30.2 | 22.7 |
| | C | 1.028 | 1.565 | 0.341 | 0.591 / 1.299 / 2.557 | **0.782** | -46.9 | 30.2 | **11.5** |
| | D | 0.956 | 1.450 | 0.299 | 0.566 / **1.226** / 2.014 | 0.767 | -45.2 | 30.2 | 22.7 |
| | E | 0.958 | 1.445 | 0.271 | 0.566 / **1.226** / 2.014 | 0.772 | -44.9 | 30.2 | 23.4 |
| | F | 0.965 | 1.447 | 0.256 | 0.566 / **1.226** / 2.014 | 0.764 | **-44.8** | 30.2 | 22.3 |
| `GE 1.5 RA2` | A | **0.965** | 1.429 | 0.328 | 0.566 / **1.226** / 2.014 | **0.815** | -46.4 | 30.2 | 22.7 |
| | B | 0.973 | 1.429 | 0.267 | 0.566 / **1.226** / 2.014 | 0.802 | -46.5 | 30.2 | 21.6 |
| | C | 1.023 | 1.516 | 0.350 | 0.591 / 1.299 / 2.557 | 0.806 | -46.6 | 30.2 | 12.6 |
| | D | 0.967 | **1.406** | 0.295 | 0.566 / **1.226** / 2.014 | 0.813 | -46.5 | 30.2 | 22.7 |
| | E | 0.969 | 1.455 | 0.276 | 0.566 / **1.226** / 2.014 | 0.803 | -46.4 | 30.2 | 22.3 |
| | F | 0.974 | 1.439 | 0.266 | 0.566 / **1.226** / 2.014 | 0.809 | **-46.1** | 30.2 | 22.3 |

Two things in that table are new and both matter. `Factor Bias` min / median / max is **exactly the
default's** on every netted variant — 0.566 / 1.226 / 2.014, the number the deployment is judged on
— because the layer now moves three of 56 characteristic columns instead of all of them; the raw
layer moved the median to 1.240. And the **MZ slope collapses anyway**, 1.256 -> 0.53-0.77 on
tradable minvar and 1.197 -> 0.83-0.99 on the long-short book: the week-to-week variation the layer
adds to the forecast is not variation the realized variance rewards, which is the same verdict the
raw layer got and is not a double-counting artefact. The long-short book's **maximum drawdown still
improves**, -23.7% -> -20.6 / -22.0%, though less than the raw layer's -18.6%.

**The decision: `regime_method` stays `"none"`.** The netting was the right correction and it did
what it was predicted to do — the composition error is gone, `Factor Bias` is untouched, minvar's
stress bucket moves toward 1 without overshooting, and `replace_exponent` is unaffected. What it
also did is show how little is left once the exponent is credited with its own response: a pooled
ratio of 1.0, three columns above the floor, and a layer whose whole content is "the market is
~1.5x more variable in stress than `r ** 1.25` already says". On the scoring that buys, at best
(`D soft`), 0.01 of pooled vol bias and 0.03 of QLIKE on tradable minvar for 0.006 of Sharpe, half
a point of turnover, a third of the MZ slope, and an alpha stress bucket at 0.946 instead of 0.982.
`F` (threshold 1.6) is the only variant that keeps both alpha rows inside 0.95-1.05 and it improves
almost nothing (minvar stress 1.225 -> 1.193, QLIKE 1.487 -> 1.528). **The next question is not
another threshold**: it is whether the exponent and the state are two parameterisations of one
response — the netted ratios say they very nearly are — and, if a state layer is wanted at all,
whether it should sit on the *correlations* or on `D`, where nothing has yet been credited with the
response. `TODO.md` carries it.

#### Where the residual variance goes: `D` or the residual PCA block (measured 2026-09-20)

`Sigma = X F_char X' + L F_pca L' + diag(D)` splits a stock's residual variance in two, and
[`scripts/residual_structure.py`](scripts/residual_structure.py)'s block D scores each half
separately against the week after each window. On the champion calendar, against the deployed
books:

| the week after each window | minvar (LO minvar tradable) | alpha (GE 1.25 RA3) |
| --- | --- | --- |
| realized `u^2` / `D` | 1.22 | 1.84 |
| realized `(Lg)^2` / `F_pca` | 0.42 | 0.42 |
| realized `e^2` / (`D` + `F_pca`) | 1.06 | 1.25 |

(`bias^2` statistics — the mean of a one-observation variance ratio; 1.0 is calibrated.) **The
total is about right and the split is wrong.** `F_pca` is the top-k eigenvalues of `E'E/T` measured
on the same window the eigenvectors `L` were chosen on, and a sample eigenvalue is the variance
along the direction *picked* to maximise it. Per direction, the week after the window realises
0.58 / 0.43 / 0.37 / 0.37 / 0.36 of the in-sample eigenvalue for k = 1..5 — and there is no
spectral gap for the choice of k to sit in (eigenvalue 5 is 0.029 of the residual trace,
eigenvalue 6 is 0.027), so what the block mostly holds is estimation noise. `D`, fitted on what is
left once those directions are removed, is short by the same amount.

`covariance.factor_model.pca_variance: debiased` (**off by default**) replaces the block's
variances with `spiked_oos_variance` in
[`factor_models.py`](pipeline/estimation/factor_models.py) — the spiked-covariance (BBP) estimate
of `v' Sigma v` for a *sample* eigenvector `v`, in units of the direction's own noise level
`L_k' diag(var(u)) L_k` rather than a flat `sigma^2` (the residual panel is heteroskedastic by two
orders of magnitude; a flat `sigma^2` puts the leading eigenvalue at 91 noise units where the
direction's own puts it at 17, and barely shrinks it at all). What the correction takes off the
block is handed straight back to `D`, `shift_i = sum_k (1 - scale_k) lambda_k L_ik^2`, so **each
name's total residual variance is unchanged** — the correction is a claim about where a name's
residual variance sits, not about how much of it there is. The alternative — refitting the GARCH
on `e - L g'` with `g'` the shrunk projection — leaves `(1 - sqrt(scale))^2 lambda` against the
`scale * lambda` the block claims, which sums to `lambda` only at `scale` of 0 or 1, and would
also invalidate every cached GARCH fit.

`factor_model.n_factors: 0` is the same reallocation taken all the way (no block, `D` fitted on
`e` directly), and is the comparison row for it. The per-name diagnosis behind all of this:

- **`D` is short across the whole cross-section, most where the optimizer looks.** Per name and
  pooled over 320 windows x ~430 names, `u^2/D` has a median of 0.596 against the 0.455 a
  calibrated forecast gives. By within-window decile of predicted `D` the bias runs monotonically
  from 2.81 (`bias^2`) in the lowest decile to 1.37 in the highest — the names a
  minimum-variance book overweights are the ones `D` understates most, which is the winner's curse
  the [specific-risk shrinkage](#specific-risk-shrinkage-optional-off-by-default) below exists for.
- **The daily -> weekly scale is not the level problem.** The measured `scale_i` averages 2.3, far
  below the i.i.d. 5.0, and by decile of it the bias runs 2.57 (lowest) to 1.55 (highest) — so the
  names whose *own* ratio came out low are the under-forecast ones, which argues for shrinking
  harder toward the median, not for a different level. `scale_shrink` 0.0 / 1.0 are the rows that
  price it.
- **The alpha book's extra shortfall is mostly concentration, not name selection.** Names the
  alpha book holds and minvar does not carry a 2.17 `bias^2` against 1.89 for minvar-only names,
  and its shorts 2.14 — a real but small effect. The portfolio-level gap (1.84 vs 1.22) is
  bigger than that because the alpha book holds 82 names against minvar's 282, and a mean of
  one-week squared ratios is dominated by its tail. Noted for champion re-selection rather than
  fixed here.

`specs/d_split_compare.yaml` is the comparison: the two deployed champions and the two minvar
baselines at `default` / `debiased` / `k0` / `scale_shrink 0.0` / `scale_shrink 1.0`.
`scripts/residual_structure.py` takes `--pca-variance`, `--n-factors` and `--scale-shrink` so the
same block D can be re-measured under each. What they measured (320 windows; `mean` is the
`bias^2` statistic, `med` the median of the ratio, which is 0.455 for a calibrated forecast and is
the robust reading — a squared weekly return is a one-observation variance and the mean is
dominated by a handful of crisis weeks):

| | | `u^2/D` mean | med | `(Lg)^2/F_pca` mean | med | total mean | med |
| --- | --- | --- | --- | --- | --- | --- | --- |
| minvar | default | 1.22 | 0.545 | 0.42 | 0.135 | 1.06 | 0.382 |
| | debiased, no floor | 1.08 | 0.482 | 1.61 | 0.490 | 1.03 | 0.372 |
| | **debiased** | **1.10** | **0.484** | **1.03** | 0.332 | **1.04** | 0.374 |
| | k0 | 1.07 | 0.379 | — | — | 1.07 | 0.379 |
| | scale_shrink 0.0 / 1.0 | 1.22 | 0.550 / 0.539 | 0.42 | 0.135 | 1.06 | 0.378 / 0.380 |
| alpha | default | 1.84 | 0.629 | 0.42 | 0.150 | 1.25 | 0.475 |
| | debiased, no floor | 1.43 | 0.518 | 1.37 | 0.410 | 1.62 | 0.593 |
| | **debiased** | **1.48** | **0.530** | **0.99** | 0.324 | 1.55 | 0.584 |
| | k0 | 2.37 | 0.899 | — | — | 2.37 | 0.899 |
| | scale_shrink 0.0 / 1.0 | 1.83 / 1.86 | 0.609 / 0.644 | 0.42 | 0.150 | 1.24 / 1.26 | 0.468 / 0.484 |

Read across: **`scale_shrink` moves nothing** — the daily -> weekly scale is not where D's level
is lost. **`k0` over-corrects** — handing the block's whole variance to D takes minvar's median to
0.379 (over-forecast) and makes the alpha book worse on every reading. **`debiased` fixes the
split**: D's `bias^2` falls from 1.22 to 1.10 (minvar) and 1.84 to 1.48 (alpha), and the PCA
block's goes from 0.42 — over-forecasting by 2.4x — to 1.03 and 0.99.

**The sub-threshold floor** (2026-09-20) is what makes that last number land. Without it the
correction over-shoots the other way, to 1.61 / 1.37, and the cause is identifiable: directions
3-5 sit at or below the BBP phase transition on most windows (the realised shrink is a median
0.52 / 0.35 / 0.21 / 0.16 / 0.14 for k = 1..5), and the single-spike asymptotics collapse a
sub-threshold direction to `sigma^2` where out of sample it still carries roughly 2.5x that. The
Donoho-Gavish-Johnstone shrinkers are not the fix — for Frobenius loss on Sigma theirs *is*
`spiked_oos_variance` term for term, and every loss they treat sends `cos^2` to 0 below the
transition. So the correction is floored on the fraction of its in-sample excess a direction keeps:

```
rho      = (oos variance - sigma^2) / (lambda - sigma^2)        = (ell - 1) cos^2 / (s - 1)
lambda'  = sigma^2 + max(rho, excess_floor) (lambda - sigma^2)
```

`rho` is exactly 0 below the transition and rises above it, so the floor binds only on the
sub-threshold branch. `excess_floor = 0.30` is the one *measured* number in the estimator, not a
derived one: over the champion calendar the five directions keep 0.57 / 0.23 / 0.38 / 0.32 / 0.21
of their excess, a median of 0.31, with none of the cliff the asymptotics put between k = 2 and
k = 3. It is measured rather than derived precisely because that is where the asymptotics are
silent — at `gamma` around 4 the transition sits nine noise units up, and a direction carrying
real but sub-detectable residual structure cannot be told from one carrying none.

The floor is set on the `bias^2` (mean) reading, and the median reading pays for it: 0.33 / 0.32
against the 0.455 a chi^2_1 ratio would give, where the un-floored version sat at 0.49 / 0.41 with
its mean 60% and 37% too low. The two readings cannot both be satisfied by a scalar here — the
`(Lg)^2/F_pca` ratio is more skewed than a chi^2_1 (its median is about 0.32 of its mean on every
setting, against 0.45 for `u^2/D`), because the block is a five-dimensional projection of a
fat-tailed residual panel rather than a cross-sectional average. The mean is the Barra bias
statistic and is the one the floor targets.

Portfolio-side (`specs/d_split_compare.yaml`) the change is small and points the right way on the
rows a covariance change should be judged on: `QLIKE` 1.607 -> **1.549** on `LO minvar tradable`
and 1.953 -> **1.898** on `LS minvar unconstrained` (the best of the five settings on both), with
`% out [0.8, 1.25]` 77.0 -> 72.9 on the latter; on the mean-variance rows it is 1.529 -> 1.513 on
`GE 1.25 RA3` and 1.473 -> 1.495 on `GE 1.25 RA2`. Sharpe moves by at most 0.015 anywhere.

**Both options are off by default and the decision is pending**; the criterion is block D's two
halves near calibrated *separately* without hurting the total, plus `QLIKE` on the champions.

`sector_stress` is a post-processor on `D_diag`, not a component: it multiplies each GICS sector's
idiosyncratic variance by `1 + scale * max(z, 0)` capped at `cap`, where `z` is the rolling z-score
of that sector's macro stress indicator (Energy -> OVX, Financials -> CCC OAS, and so on; the map is
`DEFAULT_SECTOR_MACRO_MAP` in [`idio.py`](pipeline/estimation/idio.py)).

#### Specific-risk shrinkage (optional, off by default)

`covariance.idiosyncratic.shrink: group` is the second post-processor on `D_diag`: Barra USE4's
Bayesian shrinkage of specific risk. With `sigma_i = sqrt(D_i)`, each name is put in a group — its
GICS sector crossed with terciles of `sigma` inside that sector — and pulled toward the group's mean
volatility `sigma_bar_g` by a weight set by how far out it sits, in units of the group's own spread
`Delta_g`:

```
v_i      = 1 / (1 + q |sigma_i - sigma_bar_g| / Delta_g)      q = shrink_q, 0 = no shrinkage
sigma_i' = v_i sigma_i + (1 - v_i) sigma_bar_g
D_i'     = sigma_i'^2
```

Group construction: a sector with at least 15 names is cut into three equal parts by `sigma`; a
smaller one stays a single group; a sector with fewer than 5 names joins a single pooled group (on
the real universe nothing does — 651 names fall into 36 groups). `Unknown` is a sector like any
other, and it is not a small bucket: `constituents.parquet` holds the *current* index members, so
the ~150 names that have since left the index are all unclassified and are shrunk toward each other
rather than toward their sector. `Delta_g` is floored at 5% of the group's mean volatility so
that a nearly homogeneous group cannot collapse onto its mean. `shrink_groups: sector` keeps every
sector whole instead. Each step records `dshrink_v_mean`, `dshrink_dlogd_mean`,
`dshrink_trace_ratio` and `dshrink_n_groups` in `risk_diagnostics.parquet`, the way a calibration
records `vra_*`.

**D is purely idiosyncratic**, and this step removes cross-sectional *estimation noise* from it and
nothing else. What that buys, and what it does not:

- **It can fix** GARCH sampling noise in the cross-section of D; the winner's curse an optimizer
  inflicts on it (a minimum-variance portfolio buys the names whose D came out lowest, which are low
  partly because they are wrong); the step-to-step stability of D, since a group mean moves far less
  than a single fit; and the *level* of D, but only together with the specific-risk bias adjustment
  (`calibration: {method: vra, mode: blocks}`).
- **It cannot fix** the cross term between the factor block and the residuals; correlation *between*
  residuals, which a diagonal D cannot represent at all (that is `residual: poet`); anything inside
  `B F B'`; or timing — the step sees only the current cross-section, never the regime.
- **What it makes inconsistent**: D stops being the model's own residual moment and becomes a
  *posterior*, so `diag(Sigma)` is no longer the variance the factor model would report for a stock
  and a per-stock bias table has to be read as posterior-vs-realized. The trace of Sigma is not
  preserved — shrinking volatilities toward a mean is a contraction, so `sum(D')` falls (shrink,
  then bias-adjust); `dshrink_trace_ratio` is by how much. And a sector prior plus a tuning constant
  `q` enter the covariance, neither of which the returns chose.

[`scripts/stock_bias_deciles.py`](scripts/stock_bias_deciles.py) is the instrument for deciding
whether it earns its place: it rebuilds the covariance along a strategy's walk-forward and reports
the per-stock bias of `diag(Sigma)`, `D` and `(B F B')_ii` by within-step decile of predicted D, for
all active names and for the ones the strategy held. `specs/dshrink_compare.yaml` is the comparison.

### Presets

`covariance.method` names a registered whole estimator. The built-ins in
[`presets.py`](pipeline/estimation/presets.py) fix one or two components and read the rest from the
sub-specs.

| Registry key | Composition |
| --- | --- |
| `characteristic` | `factor_model=characteristic`, `exposure=raw` — known characteristic exposures + residual PCA (`factor_model.n_factors: 5` by default, and since 2026-09-19 the sub-industry block and `rate_beta` too, so `K = 56 + 5 = 61`). The default (2026-09). |
| `pca` (alias `data_factor_model`) | `factor_model=pca`; everything else as specified — raw exposures + GARCH D by default. The pre-2026-09 default; still the one to use for a PCA risk model (set `factor_model.n_factors: 10` explicitly). |
| `pca_kalman` | `factor_model=pca`, `exposure=kalman` — kept runnable for comparison. Internally inconsistent: see above. |
| `pca_kalman_consistent` | `factor_model=pca_kalman`, `exposure=raw` — filtered loadings with the factor returns re-estimated on them |
| `poet` | `pca` + `residual=poet` |
| `hybrid_fwl` | `factor_model=fwl`, `exposure=raw` (the FWL loadings *are* the exposures) |
| `factor_model` | Fully explicit: every component read from the spec |

### The characteristic ("small Barra") model

`covariance.method: characteristic` replaces the estimated PCA loadings with exposures that are
*known* before any return is seen, and estimates only the factor returns. Three blocks:

```
Sigma = X F_char X'  +  L F_pca L'  +  diag(D)
```

**X (N, K_char)**, rebuilt every week of the window
([`characteristics.py`](pipeline/estimation/characteristics.py)):

| Column | What it is |
| --- | --- |
| `market` | 1 for every stock |
| `sector_*` | twelve 0/1 dummies, always: the 11 GICS sectors from `constituents` plus `Unknown`, which takes the historical index members that are not in today's `constituents`. The column set is fixed rather than "the sectors present", so `K_char` is the same number at every date (56 with the default columns, 17 with the sub-industry block and `rate_beta` off) and a factor return means the same thing across dates; a sector with nobody in it on some date is simply an all-zero column with a factor return of exactly 0, and the regression that estimates the factor returns drops it for that date only. |
| `beta` | slope of the stock's weekly return on SPY over 52 weeks, shrunk toward 1 by `beta_shrink` (0.5 = halfway) |
| `momentum` | cumulative return over weeks t-52 .. t-5 — twelve months skipping the last one |
| `reversal` | cumulative return over the last 4 weeks |
| `volatility` | standard deviation of the last 26 weekly returns |
| `rate_beta` | **a default since 2026-09-19.** Slope of the stock's weekly return on the weekly *change* in the 10-year Treasury yield (`treasury_10y` in `macro.parquet`) over 52 weeks — the same moment-difference regression as `beta`, on a different right-hand side, and not shrunk toward anything (a rate beta has no population anchor the way a market beta has 1). It is the one style that reads the macro panel, so a run without one names the other four: `styles: [beta, momentum, reversal, volatility]` |
| `size` | **optional, off by default.** `log(price * shares outstanding)` — log market capitalisation, with the share count from the latest SEC filing on or before the date and the price from the last daily close on or before it. Needs the EDGAR slice (`fundamentals.parquet`) |
| `value` | **optional, off by default.** `book equity / (price * shares)` — book-to-market from the same filing. Comes after `size` in the style order, so it is orthogonalized against it |
| `ind_*` | **a default since 2026-09-19** (`industries: true`). GICS sub-industry dummies — see below |

Styles are measured on the full weekly history available at t, not only on the window, so the
window's first week still has two years behind it. A stock with fewer than 26 of the last 26 weeks
gets 0 — the cross-sectional mean — for every style; fewer than 52 of the last 52 costs it `beta`
and `momentum` only. `size` and `value` carry no history requirement at all — they are a filed
number divided by a price, not a moment estimated from returns — so what they gate on instead is
having a filing: a name with none on or before t, or none inside 400 days of it, gets 0 there too. At each week every style is winsorized at +/- 3 standard deviations,
standardized, orthogonalized against the sector dummies and against the styles before it in that
list, and rescaled to unit standard deviation. Because the sector dummies sum to the market column,
that also makes every style orthogonal to `market` with mean exactly 0. The sub-industry dummies are
deliberately *not* part of that orthogonalization, so a style column is the same number whether the
industry block is on or off and the option only ever adds. `styles: [...]` picks the set and its
order is always the module's (`characteristics.STYLE_ORDER`), because each style is orthogonalized
against its predecessors; an unrecognised name raises rather than silently costing a factor.

**f (the factor returns)** are a weighted cross-sectional regression of each week's returns on that
week's X, with weights `1 / sigma_i` (the stock's trailing 26-week volatility, floored at 0.1%
weekly) and the usual identification constraint `sum_s n_s f_s = 0` over the sector factors, `n_s`
being the sector counts. Market and sector dummies are collinear by construction, and that
constraint is exactly what removes the redundancy: the market factor carries the universe's average
return and a sector factor is a deviation from it. It is imposed by substituting the last sector's
factor return out (`restriction_matrix` in
[`characteristic_panel.py`](pipeline/estimation/characteristic_panel.py)), which leaves the residual
identical to the unconstrained fit and only picks which coefficient vector is reported.

#### Exposure timing (`exposure_timing`, 2026-09-21)

**Which week's exposures the regression above reads, and the one look-ahead this model had in it.**
`r_t = X_t f_t + e_t` puts the response inside its own regressors. `reversal` at t is
`prod(1 + r) - 1` over weeks t-3..t, so a name's own week-t return is about half of its own
`reversal` exposure; `volatility` (26 weeks), `beta` and `rate_beta` (52 weeks each) each carry week
t as one of their observations. The standard practice — Barra USE4, and the two-pass procedure of
Fama-MacBeth before it — is `r_t = X_{t-1} f_t + e_t`, exposures known *before* the week whose
returns they are being paid for. `exposure_timing` is that choice, and **`lagged` is the default
since 2026-09-21**:

| value | the regression at t | cross-section |
| --- | --- | --- |
| `lagged` (default) | `r_t` on `X_{t-1}`, weights `1/sigma_{t-1}` too | names with a return at t **and** an exposure row at t-1 — a name that entered the index this week is dropped for that week, because it has nothing known before it |
| `contemporaneous` | `r_t` on `X_t` | members at t with a return at t |

A third value, **`lagged_styles`** — the five styles from t-1 with the market/sector/sub-industry
dummies, the weights and the cross-section still from t — was built alongside these two so that
"the dummies are a static classification, so lagging them cannot matter" would be a measurement
rather than an assertion. It is measured below and it was **removed with the flip**: it lands
consistently about 20% of the way back toward `contemporaneous` on every calibration number,
because its weights and its cross-section still see week t, which makes it a residue of the bug
rather than a third convention. Its columns are kept in the tables below as the record of that
measurement; no spec can ask for it.

**The forecast is unchanged.** `loadings` is `X_T` under all three: `X_T` is known at T and the
object being forecast is week T+1, so under `lagged` reporting it is the model's own convention one
step forward, not an exception to it. `realize_factor_returns` regresses `r_{T+1}` on `X_T` for the
same reason. What *does* move is `exposure_path[t]`, which records what the regression at t used and
is therefore one week behind `loadings` under `lagged` — deliberately: the path is what the factor
returns are coefficients of (`RawExposures` hands it to the Luenberger observer and to
`AlphaBasis.exposures`, both of which pair it with the same week's factor returns), while `loadings`
is what `Sigma` is applied to. The forecast panel also supplies `FactorFit.factor_live_now`, so
"which columns exist now" is asked of `X_T` rather than of the last regression.

**What the contamination was worth**, on the model's own panels over all 813 weekly dates it can
build one for (2011-02 to 2026-09; the same table on the 2014-onward backtest window is within a
few tenths):

| | contemporaneous | lagged | lagged_styles |
| --- | --- | --- | --- |
| `reversal` factor return, annualised | **+73.6%** | -1.9% | -1.7% |
| its t-statistic | **+64.4** | -2.57 | -2.34 |
| its AR(1) | +0.26 | -0.02 | -0.02 |
| its annualised factor vol | 4.52% | 2.94% | 2.82% |
| `beta` / `rate_beta` factor vol | 7.57% / 3.72% | 5.66% / 3.19% | 5.52% / 2.55% |
| corr(`reversal`, `market`) | -0.00 | **-0.37** | -0.37 |
| corr(`reversal`, `beta`) | -0.00 | **-0.35** | -0.36 |
| sub-industry mean \|annualised\| | 0.88% | 3.49% | 3.42% |
| cross-sectional R^2, mean | 0.587 | 0.432 | 0.433 |
| weekly residual variance, relative | 1.00 | **1.47** | 1.46 |
| names dropped per week | 0 | 0.4 | 0 |

A `reversal` premium of 74% a year at t = 64 is not a premium; it is the identity `r_t` appears on
both sides of, and the +0.26 AR(1) is the four-week overlap of consecutive exposures showing
through. Note the correlations: contemporaneously `reversal` is uncorrelated with everything, which
looked like a clean extra direction and was in fact the mechanical term swamping the real one;
lagged it is -0.37 against the market and -0.35 against `beta`, which is what a short-horizon
reversal factor is supposed to look like. The residual line is the one that reaches `D`: the weekly
residual panel `E` — what the residual PCA is fitted on, and what every weekly residual diagnostic
scores — was 32% smaller than it should have been, and the week's *summed daily* residual, which is
the quantity `D` is calibrated to, by the same 1.47. The daily panel alone moves only 1.08, because
a single day is a much smaller part of a four-week reversal than a whole week is.

**What it is worth in the risk model** (`specs/exposure_timing_compare.yaml`, four rows x three
timings, full walk-forward, 331 scored rebalances). The headline is the per-factor calibration and
the stress bucket:

| | contemporaneous | lagged | lagged_styles |
| --- | --- | --- | --- |
| Factor Bias min / median / max | 0.56 / 1.23 / 2.15 | **0.81 / 1.03 / 1.72** | 0.81 / 1.06 / 1.77 |
| `LO minvar tradable` Vol Bias | 1.026 | 0.918 | 0.937 |
| ...predicted vs realized vol | 11.39 vs 12.80 | **12.60 vs 12.45** | 12.29 vs 12.47 |
| ...VIX top-decile bias | 1.158 | **0.998** | 1.032 |
| ...VIX Q5 (stress) bias | 1.317 | 1.158 | 1.185 |
| ...VIX Q1 (calm) bias | 1.018 | 0.897 | 0.914 |
| `LO minvar tradable` Sharpe | 0.733 | 0.790 | 0.784 |
| `GE 1.25 RA3` Sharpe / IR vs SPY | 0.799 / 0.232 | 0.798 / 0.255 | 0.797 / 0.257 |

The per-factor bias statistic is the direct reading: a median of 1.23 and a maximum of 2.15 says the
named factors' variances were systematically under-forecast, which is what a factor return with an
identity baked into it does to `F`. And the tail under-forecast the VIX exponents were introduced to
chase — `LO minvar tradable` at 1.16 in the top VIX decile, which the notes in
`specs/champions_vix.yaml` attributed to "a D / cross-term problem" — is 1.00 under `lagged`. It was
the contaminated residual all along: `D` was fitted on a panel 47% too small, and the shortfall
showed up exactly where the residual matters most.

The cost is on the other side of the distribution. Every bucket moves down together, so the calm and
middle buckets go from slightly-under to over-forecast (`Q4` 0.78 -> 0.74), the share of rolling
52-step windows outside the [0.8, 1.25] calibration band rises on the long-only row (19.6% -> 24.3%)
and `LO minvar tradable`'s QLIKE is a touch worse (1.52 -> 1.57) even as its Mincer-Zarnowitz slope
improves (1.27 -> 0.87). That is what a level correction looks like when the level was wrong in one
direction: it is not free, and the fix for the residue is a *shape* question (the VIX exponents,
which were fitted against the contaminated factor returns and are now due a refit) rather than an
argument against the correction.

**What it does to the residual diagnostics** (`scripts/residual_structure.py
--exposure-timing lagged`, 332 windows, *the same saved champion books under both timings* so only
the model moves). Block D, the one out-of-sample number — the realized squared residual of the week
after each window over what the model forecast, whose mean is a bias^2 statistic:

| | contemporaneous | lagged |
| --- | --- | --- |
| `u^2 / D` minvar — mean (median) | 1.10 (0.37) | **0.76** (0.33) |
| `u^2 / D` alpha — mean (median) | 1.41 (0.60) | **0.90** (0.39) |
| `Lg^2 / F_pca` minvar / alpha, mean | 0.98 / 0.98 | 0.58 / 0.78 |
| `e^2 / (D + pca)` minvar / alpha, mean | 1.02 / 1.48 | 0.62 / 0.94 |

`D` was under-forecasting by exactly the shape the panel study predicts, and lagging fixes the
level and then some: the alpha book's 1.41 goes to 0.90, the minvar book's 1.10 to 0.76. The
residual-PCA block goes the other way, from calibrated to over-forecasting (0.98 -> 0.58), which is
what should happen when the block's variance is estimated on a residual panel that just grew 47%
while `pca_variance: debiased` keeps taking its out-of-sample haircut.

Blocks A and B say the residual is *cleaner*, not dirtier, once the contamination is out: the
number of residual correlation eigenvalues above the Marchenko-Pastur edge goes 11 -> 9 and the
variance they carry 0.308 -> 0.259, while the diffuse mean |correlation| goes 0.0949 -> 0.0912
against an unchanged 0.0786 noise floor. Block C is the one place it looks worse — the minvar
book's `resid_full / pred_diag_e` goes 0.95 -> 1.76 — and that number should be read with its
caveat: the weights are the *contemporaneous* champion's, so it is the old book measured against
the new residual model, not the book the lagged model would have held.

**`lagged` and `lagged_styles` were nearly the same thing**, as expected: the sector and
sub-industry dummies are a static classification, so for a name present at both dates they are the
same 0/1 row, and the two differ only in the entrants (`lagged` drops them, `lagged_styles` keeps
them at mean style exposures), in the weights, and in the ~3% of dates where a sub-industry crosses
`industry_min_members` between the weeks. But `lagged_styles` lands consistently about 20% of the
way back toward `contemporaneous` on every calibration number, for the mechanical reason that its
weights and cross-section still see week t — `Factor Bias` median 1.06 against `lagged`'s 1.03,
tradable minvar's top-decile bias 1.03 against 1.00, its Vol Bias 0.937 against 0.918. Twenty per
cent of a look-ahead is not a convention, and that is why the option went with the flip rather than
staying on as a middle setting: there is no question it is the right answer to.

**Caching.** The lagged timing is built by *pairing* two per-date panels
(`characteristic_panel.lagged_panel`), so it recomputes no exposures at all: a lagged run reads the
same `output/cache/characteristic/` entries a contemporaneous run wrote and adds one constrained
solve per date. The timing is appended to `panel_cache_key` only when it is not `contemporaneous`,
so every entry already on disk keeps its key to the character. The first weekly date of the panel
has no t-1 and falls back to its contemporaneous panel; in a run it never arrives, since a window's
first date is always `LOOKBACK_WEEKS` into the return panel.

#### The post-timing-fix refit: what moved, and which constants did not (2026-09-21)

Every fitted constant in the risk model was chosen against the contaminated regression, so each was
re-fitted under `exposure_timing: lagged` on a fresh `specs/champions.yaml` run the same day. **The
headline is that nothing moved**: five of the six constants are kept at their pre-flip values, four
of them because the evidence for a new value does not hold across the two calendar halves and one
because it was already right. What did move is the *diagnosis*, and in one case its sign.

**The one thing to read first: minimum-variance went from under- to over-forecast.** The whole
2026-09-20 apparatus — `corr_shrink`, the calm exponent, `eig_shrink` — was built against a
tradable minvar book whose stress bucket was under-forecast at 1.48 and whose top VIX decile was at
1.34. Under the honest regression that book is *over*-forecast nearly everywhere:

| `LO minvar tradable`, bias by VIX bucket | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- |
| contemporaneous (the pre-flip champion) | 1.018 | 0.783 | **1.317** | **1.158** | 1.026 |
| `lagged`, every constant unchanged | 0.897 | 0.739 | **1.158** | **0.998** | 0.918 |

and on the per-direction attribution (`scratchpad/refit_side_gap.py`, variances x 1e4) the stress
gap `mean(realized) - mean(predicted)` changes sign: **+2.89 -> -1.84** in Q5 and **+4.27 -> -4.24**
in the top decile. A correction fitted to close a tail under-forecast is now pushing on a tail
over-forecast, which is why every exponent below reads as too steep.

**The hedge error is gone, and it was the tilt leg.** The error `corr_shrink` was adopted for — the
model predicting more cancellation between minvar's market leg and its sector/style tilt leg than
the market delivers — closes on the timing fix alone, at the deployed `corr_shrink: 0.15`:

| `LO minvar tradable`, named block, pooled | contemporaneous | `lagged` |
| --- | --- | --- |
| cancellation predicted / realized | -0.681 / -0.533 | **-0.593 / -0.607** |
| ...the gap | **0.148** | **-0.014** |
| tilt leg / market leg, predicted / realized | 0.417 / 0.270 | 0.334 / **0.431** |
| `bias market` / `bias named` | 0.873 / 1.000 | 0.802 / 0.816 |

Read the third row for the mechanism. The *realized* tilt leg was understated, because four of the
five styles carried their own week's return and the cross-sectional regression was handing that
variance to `reversal` instead of to the leg; correct the timing and the realized leg grows from
0.27 to 0.43 of the market leg, the realized cancellation strengthens from -0.53 to -0.61, and the
prediction the model was already making turns out to be right. **The "leg-size finding" reverses**:
the model used to think the tilt leg was half again bigger than it delivered, and now thinks it is
smaller.

**The constants, one at a time.** Each was re-fitted with the criterion it was originally set by, and
each criterion's answer is recorded whether or not it moved the default:

| constant | default | what the refit says | decision |
| --- | --- | --- | --- |
| `factor_cov.gamma_named` | **1.25, kept** | bias-calibrated `g*` on the named block's body is **0.95** pooled, but **1.087 (H1) / 0.769 (H2)** — the halves disagree by 0.32, past the ~0.3 bar a body exponent has to clear | **kept, flagged** |
| `factor_cov.gamma_pca` | **0.75, kept** | `g*` is -0.44 pooled and **0.152 / -1.590** by half; the block is immaterial on every portfolio metric either way | **kept, flagged** |
| `factor_cov.gamma_calm_named` | **2.5, kept** | `g*` on the calm side is **0.745** pooled and **1.306 / 0.388** by half — a disagreement of 0.92 — and *dropping* the term moves `Vol Bias` away from 1 on every row, so the per-factor fit and the portfolio disagree in sign | **kept, flagged** |
| `factor_cov.corr_shrink` | **0.15, kept** | the pairwise `delta_hat` **changes sign**: -0.106 pooled (-0.191 pre-2020, -0.033 2020+), i.e. the block's correlations are now *under*-predicted. But the hedge cancellation is exactly calibrated at 0.15 (above), the eigen-rank gradient is flattest at 0.10, and the level is best at 0.00 — the three readings the 0.15 compromise was struck between now point at three different values | **kept, flagged** |
| `idiosyncratic.scale_shrink` | **0.5, kept** | the empirical daily->weekly variance ratio moves **2.42 -> 3.61** (median; IQR 1.97-2.85 -> 2.97-4.16), so `D`'s level rose about 1.49x with no parameter change — the shrink target is the *window's own panel median*, not the 5.0 i.i.d. convention, so it re-measured itself | **kept, flagged** |
| `factor_model.pca_variance` | **`debiased`, kept** | block D under `lagged`, `debiased` against `sample`: `u^2/D` 0.77 / 0.96 against 0.84 / 1.16 and the residual-PCA block `Lg^2/F_pca` **0.72 / 0.80 against 0.29 / 0.34**. `debiased` is closer to a calibrated 1 on both halves, decisively on the block | **kept** |
| `factor_model.industries` | **`true`, kept** | with the block off, **34 of 38** sub-industries have a median within-correlation z above 2 (30 above 3); with it on, 4 of 38. Tradable minvar's residual-vs-diagonal ratio is worse without it (1.30 against 1.20) | **kept** |
| `factor_model.n_factors` | **5, kept** | no criterion was ever registered for it; block D says the residual-PCA block is not badly mis-sized under `lagged` | **kept, flagged** |

**The residual side, before and after** (`scripts/residual_structure.py`, block D, 331 windows; the
mean is a bias^2 statistic, so 1 is calibrated, and each column uses *its own* champion book rather
than the other timing's):

| | contemporaneous | `lagged` |
| --- | --- | --- |
| `u^2 / D` minvar / alpha, mean | 1.10 / 1.41 | **0.77 / 0.96** |
| `Lg^2 / F_pca` minvar / alpha, mean | 0.98 / 0.98 | 0.72 / 0.80 |
| `e^2 / (D + pca)` minvar / alpha, mean | 1.02 / 1.48 | 0.68 / 0.95 |

The first row is the fix doing what the panel study said it would: `D` was fitted on a residual
panel 47% too small and the alpha book's out-of-sample 1.41 goes to 0.96. The middle row is the one
the first reading of this got wrong — measured against the *contemporaneous* champion's weights the
residual-PCA block looked badly over-forecasting at 0.58, and against the book the lagged model
actually holds it is 0.72. Block C's one apparent regression disappears the same way: tradable
minvar's `resid_full / pred_diag_e` was reported at 1.76 under the old book and is **1.20** under
the right one, against 0.95 before the fix.

**What survives from before the fix, and what was an artefact.** The sub-industry block survives and
is stronger — 34 of 38 significant without it, against 30 of 38 measured on the contaminated
residual. `pca_variance: debiased` survives, and its margin over `sample` widens. The eigen-rank
gradient survives essentially unchanged (bottom-10 / top-10 direction bias 0.861 / 1.022 before,
0.851 / 0.980 after), so the mild inversion `corr_shrink: 0.15` carries is not new and is not an
argument for moving it. What was an artefact is the *tail under-forecast* the VIX exponents and the
calm term were fitted to chase, the hedge-cancellation error `corr_shrink` was adopted for, and the
leg-size finding, which reverses.

**What is priced but not applied.** `gamma_named: 0.95` — the value the pooled `g*` asks for — was
measured on the deployed rows so that the flag above is actionable: it takes `GE 1.25 RA3`'s
`Vol Bias` 0.940 -> 0.965 and the share of rolling windows outside the calibration band
**24.3% -> 8.6%**, and tradable minvar's `Vol Bias` 0.918 -> 0.949, at +0.03 QLIKE and -0.005
Sharpe. It is not the default because a body exponent whose two halves read 1.09 and 0.77 is a
description of the calendar. Dropping the calm term is the other direction and is worse on every
row (`Vol Bias` 0.940 -> 0.888 on the champion, 0.918 -> 0.866 on minvar). Both belong in one
re-scored family with the VIX knot and the regime layer, not in a one-field flip.

**That family has since been scored, and it confirms the flag rather than acting on it.** The
section below is it: fifteen settings on four base rows, every table split by calendar half. The
0.95 priced here does improve `Vol Bias` and `% Out`, and the VIX buckets say it buys both by
under-forecasting the tail — so every default is kept, and the reason is now that one body exponent
is serving three groups of factors whose fitted elasticities are 1.22, 0.92 and 0.97. See
[the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

#### The post-timing-fix exponent refit: the family re-scored, and nothing moves (2026-09-21)

[The refit above](#the-post-timing-fix-refit-what-moved-and-which-constants-did-not-2026-09-21)
re-measured each constant with the criterion it was set by, kept all of them, and left one thing
open: the named block's exponents had been re-*fitted* but not re-*scored*, and the fitted value
(`gamma_named` `g*` 0.95 pooled) had only been priced as a one-field flip. That is not a fair test
of it, because the calm hinge is defined as a steepening *relative to the body* — lowering the body
at a fixed `gamma_calm_named: 2.5` makes the calm side relatively *steeper*, not flatter — so the
two cannot be read one at a time. `specs/exponent_refit_1.yaml` and `specs/exponent_refit_2.yaml`
score the whole family, fifteen settings on four base rows (331 rebalances, 2014-01-10 to
2026-09-04), with every table split at 2020-01-01. **Every default in the family is kept**, and the
reason is no longer "the two halves disagree" but a mechanism: *one body exponent is serving three
groups of factors that want three different numbers.*

**Stage 1: the body exponent against the calm hinge.** A = the deployed default; the others move
`gamma_named` to the pooled `g*` and below it, and `gamma_calm_named` with it.

| | `gamma_named` | `gamma_calm_named` | `gamma_pca` |
| --- | --- | --- | --- |
| A default | 1.25 | 2.5 | 0.75 |
| B | **0.95** (the pooled `g*`) | 2.5 | 0.75 |
| C | 0.95 | **off** | 0.75 |
| D | 0.95 | **1.5** | 0.75 |
| E | **0.75** | 2.5 | 0.75 |
| F | **1.10** | 2.5 | 0.75 |
| G | 0.95 | 2.5 | **0.4** |

**The pooled statistics and the VIX buckets disagree, and the buckets say where the pooled gain
comes from.** Every lower exponent improves `Vol Bias` and `% Out` monotonically, all the way down
to 0.75 — and buys all of it by under-forecasting the tail the exponent was calibrated on:

| `GE 1.25 RA3`, bias | Q1 (calm) | Q2 | Q3 | Q4 | Q5 (stress) | Top decile | All | QLIKE | % Out | Sharpe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A default | 0.879 | 0.984 | 0.879 | 0.823 | **1.046** | **0.990** | 0.940 | **1.284** | 24.3 | 0.798 |
| B 0.95 | 0.878 | 0.992 | 0.885 | 0.846 | 1.130 | 1.102 | 0.965 | 1.313 | 8.6 | 0.793 |
| C 0.95 calm off | 0.702 | 0.896 | 0.843 | 0.835 | 1.123 | 1.100 | 0.902 | 1.357 | 21.4 | 0.784 |
| D 0.95 calm 1.5 | 0.763 | 0.931 | 0.861 | 0.843 | 1.128 | 1.101 | 0.926 | 1.357 | 13.9 | 0.792 |
| E 0.75 | 0.877 | 0.999 | 0.891 | 0.862 | 1.195 | 1.192 | 0.986 | 1.278 | **2.5** | 0.793 |
| F 1.10 | 0.878 | 0.986 | 0.881 | 0.833 | 1.087 | 1.044 | 0.951 | 1.299 | 18.2 | 0.801 |
| G 0.95 pca 0.4 | 0.876 | 0.991 | 0.884 | 0.846 | 1.132 | 1.104 | 0.965 | 1.304 | 8.2 | 0.794 |

`A` is the only setting with **both** alpha rows' stress quintile *and* top decile inside
[0.95, 1.05] (`GE 1.5 RA2`: 1.068 / 1.004 at A against 1.147 / 1.112 at B), and it has the best
stress-bucket QLIKE of the seven on all four rows (`LO minvar tradable` Q5 2.057 against 2.282 at
B and 2.270 at E). Sharpe and turnover are flat across the whole family — 0.784 to 0.801 on the
champion, average turnover 30.19% on every row — so nothing here is a return question.

Two readings of the calm end are worth separating. The calm bucket does **not move at all** between
A, B, E and F (0.877-0.879): below the knot the calm hinge carries the slope and the body exponent
is invisible there, which is exactly what the hinge is for. And the two rows that weaken the hinge
are worse everywhere — `C` (off) takes the champion's calm bucket to 0.702 and `D` (1.5) to 0.763,
both with the tail no better than `B`'s. The calm term is the one part of this family whose sign is
not in question.

**Why the fitted 0.95 is not a value the single exponent can take.** `scripts/vix_gamma_fit.py`
pools the named block *excluding* the market column, whose factor return is a sum of ~500 stock
returns. Split into the three groups the estimator can actually address, its bias-calibrated
body-and-tail `g*` is not one number:

| group | `g*` pooled | H1 | H2 |
| --- | --- | --- | --- |
| market column | **1.221** | 1.445 | 0.777 |
| tilts (12 sectors + 5 styles) | 0.921 | 1.089 | 0.656 |
| sub-industries (38) | 0.969 | 1.086 | 0.832 |
| residual PCA (5) | -0.443 | 0.152 | -1.590 |

1.25 is about right for the market column and too steep for the other two, and the market leg is
the largest gross piece of a minimum-variance book. So the pooled 0.95 is an average over groups
that want different things, and paying it lowers the one column that does not want it. The factor
itself says so: at the default the **market column's own** stress bias is 1.188 pooled
(1.396 H1 / 1.019 H2) — already *under*-forecast — and `gamma_named: 0.95` takes it to 1.287
(1.492 / 1.123), while the calm end it cannot reach stays at 0.76.

| `LO minvar tradable`, market factor's own bias | Q1 (calm) | Q4 | Q5 (stress) | Top decile | All |
| --- | --- | --- | --- | --- | --- |
| A default 1.25 | 0.759 | 0.818 | **1.188** | **1.083** | 0.902 |
| B 0.95 | 0.760 | 0.840 | 1.287 | 1.216 | 0.935 |
| E 0.75 | 0.760 | 0.855 | 1.361 | 1.318 | 0.960 |

**By calendar half, the same disagreement that blocked the flip — now visible as buckets.** The
first half is under-forecast in stress at *every* exponent in the family and the second half is
over-forecast at the default, so the lower exponents are in band in H2 and further out in H1:

| `GE 1.25 RA3`, bias | H1 Q5 | H1 Top decile | H2 Q5 | H2 Top decile | distance from the band |
| --- | --- | --- | --- | --- | --- |
| A default | 1.202 | 1.054 | 0.939 | 0.894 | **0.223** |
| F 1.10 | 1.238 | 1.096 | **0.986** | **0.962** | 0.234 |
| B 0.95 | 1.276 | 1.138 | **1.033** | **1.034** | 0.314 |
| E 0.75 | 1.328 | 1.197 | 1.109 | 1.153 | 0.587 |

`F` and `B` are inside [0.95, 1.05] on both of H2's readings and outside on both of H1's; `A` is
marginally outside all four (by 0.004 to 0.152) and closest in total. `A` also has the best
`MZ Slope` on tradable minvar *in the first half* — 1.427 against 2.065 at B and 2.606 at E — where
the pooled MZ slope, which favours the lower exponents (0.871 at A against 0.984 at B), is the same
pooling artefact as `Vol Bias`: both halves are far from 1 in *opposite* directions (H1 1.427,
H2 0.239) and their average is not a calibration.

**Stage 2: the layers around it, at the default.** `corr_shrink` at 0.10 and 0.00 (the pairwise
fit's sign change points down and nowhere else); `gamma_market: 1.55` and `gamma_industry: 0.97`,
the two instruments that can move one group without the others, each set where the fit puts it;
`regime_method: vix_soft`; and the tail hinge, both as the scalar `gamma_tail: 1.25` usually
written and as a genuinely convex `gamma_tail_named: 1.55`.

| `GE 1.25 RA3` | Vol Bias | QLIKE | MZ | % Out | Q5 | Top dec | H1 Q5 / TD | H2 Q5 / TD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W = default | 0.940 | 1.284 | 0.428 | 24.3 | **1.046** | **0.990** | 1.202 / 1.054 | 0.939 / 0.894 |
| `corr_shrink: 0.10` | 0.942 | 1.260 | 0.408 | 23.2 | **1.046** | **0.991** | 1.210 / 1.066 | 0.932 / 0.885 |
| `corr_shrink: 0.0` | 0.951 | **1.246** | 0.389 | 22.1 | 1.054 | **1.000** | 1.223 / 1.093 | 0.936 / 0.868 |
| `gamma_market: 1.55` | 0.920 | 1.268 | 0.384 | 25.0 | **0.980** | 0.905 | 1.135 / 0.980 | 0.872 / 0.801 |
| `gamma_industry: 0.97` | 0.940 | 1.288 | 0.428 | 24.3 | **1.047** | **0.991** | 1.202 / 1.055 | 0.939 / 0.895 |
| `vix_soft` | 0.942 | 1.272 | 0.349 | 22.5 | **1.002** | 0.934 | 1.189 / 1.040 | 0.864 / 0.787 |
| `gamma_tail: 1.25` | 0.939 | 1.281 | 0.427 | 24.3 | **1.045** | **0.989** | 1.201 / 1.054 | 0.938 / 0.892 |
| `gamma_tail_named: 1.55` | 0.933 | 1.265 | 0.401 | 24.3 | **1.016** | 0.938 | 1.179 / 1.022 | 0.902 / 0.821 |

| `LO minvar tradable` | Vol Bias | QLIKE | MZ | % Out | Q1 (calm) | Q5 | Top dec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W = default | 0.918 | 1.571 | 0.871 | 24.3 | 0.897 | 1.158 | **0.998** |
| `corr_shrink: 0.10` | 0.943 | 1.528 | **0.961** | 24.3 | 0.924 | 1.183 | 1.023 |
| `corr_shrink: 0.0` | **1.001** | **1.498** | 1.185 | 21.8 | 0.984 | 1.240 | 1.077 |
| `gamma_market: 1.55` | 0.890 | 1.527 | 0.652 | 25.4 | 0.897 | 1.067 | 0.883 |
| `gamma_industry: 0.97` | 0.918 | 1.558 | 0.875 | 24.3 | 0.897 | 1.159 | 0.999 |
| `vix_soft` | 0.911 | 1.507 | 0.551 | 24.3 | 0.914 | 1.091 | 0.910 |
| `gamma_tail: 1.25` | 0.918 | 1.571 | 0.870 | 24.3 | 0.897 | 1.158 | 0.997 |
| `gamma_tail_named: 1.55` | 0.909 | 1.564 | 0.778 | 24.3 | 0.897 | 1.122 | 0.933 |

**The four instruments all stay off, and all four fail the same way.** `gamma_market`, `vix_soft`
and `gamma_tail_named` each improve the first half's tail and overshoot the second's — the
champion's top decile goes 1.054 -> 0.980 (H1) and 0.894 -> 0.801 (H2) under `gamma_market`,
1.040 -> 0.787 under `vix_soft`, 1.022 -> 0.821 under the named tail — so none improves the alpha
rows' bucket calibration *on both halves*, which is the condition they were scored against;
`gamma_market` raises `% Out` on all four rows besides, and `vix_soft` halves tradable minvar's MZ
slope (0.871 -> 0.551). What all three are doing is one trade: the first half is under-forecast in
stress and the second over-forecast, so any correction aimed at the tail's *average* moves the two
further apart.

`gamma_industry: 0.97` is a clean null. It is the fit's own pooled value for the 38 sub-industry
dummies, and it changes essentially nothing: `Vol Bias` and `% Out` do not move at all, the stress
bucket goes 1.046 -> 1.047, and the only visible effect is `Factor Bias Median` 1.028 -> 1.033 with
`Max` 1.717 -> 1.731. The block is diagonal-only and carries little of any of these books, so its
body exponent is immaterial at the portfolio level whatever the factor-level fit says.

And the tail row measures something other than it looks like. **`gamma_tail: 1.25` at this `W` is
the estimator bit for bit on the named and sub-industry blocks** — the scalar resolves per block and
1.25 is already their body exponent, so the softplus term is identically zero there. What it moves
is the residual PCA block (0.75 below the knot, 1.25 above it), and it shows that block for what
every previous scoring found it to be: immaterial, apart from `Factor Bias Min` 0.805 -> 0.794. The
convex named tail that row is normally for is `gamma_tail_named: 1.55`, and it fails with the rest.

**`corr_shrink` is the one field where the criterion comes apart, and it comes apart cleanly.** It
was adopted for the hedge-cancellation error and guarded by the eigen-rank gradient, and under the
fixed timing those two point at different values. `scratchpad/exponent_side_gap.py` rebuilds both on
each row's **own** book (variances x 1e4):

| `LO minvar tradable` | cancel pred / real, H1 | \|gap\| H1 | cancel pred / real, H2 | \|gap\| H2 | bias bot10 (H1 / H2) | bias top10 |
| --- | --- | --- | --- | --- | --- | --- |
| W = `corr_shrink: 0.15` | -0.490 / -0.503 | **0.013** | -0.617 / -0.592 | **0.025** | **0.822 / 0.836** | 0.959 / 1.041 |
| `corr_shrink: 0.10` | -0.521 / -0.508 | **0.013** | -0.650 / -0.595 | 0.055 | 0.928 / 0.931 | 0.954 / 1.046 |
| `corr_shrink: 0.0` | -0.581 / -0.518 | 0.063 | -0.714 / -0.598 | 0.116 | 1.221 / 1.161 | 0.975 / 1.062 |

The deployed 0.15 has the **smallest hedge gap on both halves** (tied with 0.10 in the first,
half the size in the second) and it is the only one of the three whose **gradient is now inverted
past the guard**: the bottom-10 eigen-directions of `F_char` come in at 0.822 / 0.836 against the
0.85 line the 0.15 compromise was stopped at, where before the timing fix the same statistic read
0.851. 0.10 is the value that clears the guard, at twice the hedge error. So there are now **four**
readings of this one field pointing at four values — the pairwise regression at or below **0.0**
(`delta_hat` -0.106 pooled, -0.191 pre-2020, -0.033 from 2020, re-confirmed on the fixed model),
the portfolio *level* at **0.0** (tradable minvar's `Vol Bias` 0.918 -> 1.001 and QLIKE
1.571 -> 1.498), the gradient at **0.10**, and the hedge at **0.15** — and no value satisfies the
conjunction the field was set by. It is **kept at 0.15 and flagged**, on the ground that the hedge
cancellation is the error it exists to correct and the gradient violation is 0.014 wide.

One thing that did settle. **The leg-size question is closed**: at the default the predicted ratio
of the tilt leg to the market leg is **0.334 against a realized 0.335** pooled (0.278 / 0.311 in
the first half, 0.350 / 0.342 in the second) and the two legs' biases are 0.872 and 0.873. The
model that used to think the tilt leg was half again bigger than it delivered, and then (on the
first reading of the timing fix) smaller, has it right.

**Every decision, and the criterion each was reached by:**

| field | default | what the family says | decision |
| --- | --- | --- | --- |
| `factor_cov.gamma_named` | **1.25** | pooled `g*` 0.95, but the default is the only setting with both alpha rows' stress quintile AND top decile in [0.95, 1.05], has the best stress-bucket QLIKE of the seven on all four rows, and the market column it shares with the tilts wants 1.22 where they want 0.92 | **kept, flagged** |
| `factor_cov.gamma_calm_named` | **2.5** | weakening it takes the champion's calm bucket 0.879 -> 0.702 (off) / 0.763 (1.5) with no gain in the tail; no setting reaches the calm band in the second half and the steepest available is the closest | **kept, flagged** |
| `factor_cov.gamma_pca` | **0.75** | `g*` is negative (-0.44); 0.4 against 0.75 moves `Vol Bias` not at all and QLIKE by 0.01-0.02. Immaterial, as at every previous scoring | **kept, flagged** |
| `factor_cov.corr_shrink` | **0.15** | four readings, four values (pairwise <= 0.0, level 0.0, gradient 0.10, hedge 0.15); it wins the hedge clause on both halves and now fails the gradient guard by 0.014 | **kept, flagged** |
| `factor_cov.gamma_market` | `null` | 1.55 improves H1's tail and overshoots H2's, and raises `% Out` on all four rows | **kept off** |
| `factor_cov.gamma_industry` | `null` | 0.97 is immaterial: `Vol Bias` and `% Out` unchanged, stress bucket 1.046 -> 1.047 | **kept off** |
| `factor_cov.regime_method` | `"none"` | `vix_soft` buys QLIKE and H1's tail with H2's top decile 0.894 -> 0.787 and minvar's MZ slope 0.871 -> 0.551 | **kept off** |
| `factor_cov.gamma_tail*` | `null` | the scalar at 1.25 is a no-op on the named block here; a real convex tail (1.55) overshoots the top decile on both halves | **kept off** |

**What this changes about the diagnosis.** The residual error after the timing fix is *not* the body
exponent's slope, and no setting of it is being left on the table: it is that there is **one** slope
where the factor-level fit reads three, and that the two calendar halves want opposite corrections
in the tail. Both of those are shape errors of a diagonal rescaling, so the next unit is not a
smaller `gamma_named` — it is a model that can hold the market column, the tilts and the
sub-industries at different elasticities *and* be flat in the tail across the halves, which is what
[the regime layer](#the-regime-layer-state-conditional-variances-on-the-named-block-built-2026-09-20-re-measured-net-of-the-exponent-2026-09-21-off-by-default)
was built for and what its own both-halves failure above says it does not yet do. See `TODO.md`.

#### The sub-industry block (`industries`, on by default since 2026-09-19)

`covariance.factor_model.industries` adds one 0/1 dummy per GICS sub-industry, nested inside
the sectors exactly as the sectors are nested inside the market. It was added off by default on
2026-09-18 and turned on a day later; **[why](#why-the-sub-industry-block-and-rate_beta-are-defaults)**
is at the end of this subsection. Two thresholds, both
`industry_min_members` (default 5):

* **which sub-industries get a column** is decided once, on the whole `constituents` table — 38 of
  the 127 sub-industries have five or more tickers in it, which with `rate_beta` takes `K_char` from
  17 to **56** (1 market + 12 sectors + 5 styles + 38 industries). The column set is fixed for the
  same reason the sector column set is: `K_char` must mean the same thing at every date.
* **whether a column is live at a date** is decided on that date's cross-section. A sub-industry
  with fewer than `industry_min_members` members there gets an all-zero column and its names are
  pooled into their sector — the same treatment an empty sector column gets. Measured on the real
  universe, 32–37 of the 38 are live at a given date and about 300 of ~500 names carry a
  sub-industry dummy; the rest are represented by their sector alone.

**Identification.** One weighted sum-to-zero restriction per level:
`sum_s n_s f_s = 0` over the sectors inside the market, as before, and `sum_i n_i f_i = 0` over each
sector's live sub-industries inside it. `restriction_matrix` takes a list of `(columns, counts)`
groups and substitutes the last column of each out, so nothing about the machinery is special-cased
for either level. For a sector whose live sub-industries cover all of its names the restriction is a
pure reparameterization — the residual is exactly the unconstrained one and the constraint only
picks which coefficient vector is reported. For a sector with pooled names it is a *genuine*
restriction: it gives up the contrast between the sector's pooled names and the average of its named
sub-industries, which would otherwise be estimated off whatever handful of names happened to be
pooled and would make every sub-industry factor return in the sector depend on them. A sector whose
*only* live sub-industry covers all of it is dropped at that date — that column simply is the sector
column, and the pair would be singular. A name in the `Unknown` sector never gets a sub-industry
dummy, because "not in today's `constituents`" has no sub-industry under it.

**The shape of F.** The industry columns are reported inside the **named** block for the purposes of
the VIX exponent — they are observable-exposure factors like the sectors, so they take `gamma_named`
— but they get their **own diagonal-only block** of `F` (`factor_cov.industry_cov: diagonal`, the
default). Each sub-industry keeps its variance; every covariance, with the market, the sectors, the
styles, the residual PCs and each other, is zero. That is not cosmetic: `F` is estimated on
T = 104 weekly observations, and a full 56 × 56 named block is 1540 covariances from 104 weeks,
where most of the off-diagonal is estimation noise the optimizer is free to arbitrage. The prior is
also the natural one — a sub-industry factor is by construction a *deviation* from its sector, so
being uncorrelated with the level it deviates from is what the restriction already says.
`industry_cov: full` estimates the whole thing instead, and is there to price that choice rather
than assume it. The block structure is reported by the factor model and imposed by every
`factor_cov` estimator through `_apply_blocks`, so one setting covers `sample`, `vix`, `ewma`,
`ogarch` and `dcc` alike. Blocks now carry a **label** (`FactorFit.block_labels`, one of `named`,
`industry`, `pca`); a fit that reports none is labelled by position — first block `named`, the rest
`pca` — which is exactly what the VIX estimator assumed when it keyed on the index.

**Dead weeks, and the variance around them.** A dummy column that is not live at a date is all zero
there and its factor return that week is a structural zero — not a week the factor happened not to
move. A sample variance taken over the padded series is therefore not the factor's variance: with
`T_live` of `T` weeks live it is roughly `T_live / T` of it, too small when the column is live at
the window end and meaningless when it is not. Measured, that took `Factor Bias Max` in
`risk_metrics.parquet` from 1.12 to 15.3. So the factor model reports which weeks each column
existed in (`FactorFit.factor_live`, a boolean `(T, K)` mask derived from the per-date panels' own
`live_columns`) and a **diagonal-only block's variances are estimated over each column's live weeks**
(`factor_cov.live_variances`, and `apply_live_weeks` which applies it after the block shape is
imposed) — on the EWMA path with the window's own weights restricted to those weeks and
renormalized, so the decay is still measured from the end of the window. `sample`, `ewma` and `vix`
all do this.

`ogarch`/`dcc` read their variances off GARCH fits on the *daily* factor returns, and get the same
repair on the daily calendar. A dead week is a run of exact zeros there too — the cross-sectional
solve drops the column, so `DatePanel.f_daily` is zero for every day of that week — so each column's
GJR-GARCH is fitted on **the days of its live weeks** (`FactorFit.live_days`, the daily image of
`factor_live` under the same day→week map `daily_factor_returns` uses), and a column with fewer than
`factor_cov.MIN_LIVE_DAYS` of them, or one dead at the window end, takes the block median exactly as
above (`factor_cov.apply_live_days`). Measured on a real window, a sub-industry fitted through the
padding forecast under half the variance the live days give, and a column dead through the whole
window came back at the `_ensure_psd` floor of 1e-8 — which is what put `Factor Bias Max` at **327**
on every `ogarch`/`dcc` row of `specs/corr_dynamic.yaml`, against 2.01 on `sample`/`vix`. The fits
are cached under `output/cache/factor_garch` keyed by `FACTOR_GARCH_VERSION`, a digest of the
live mask and a digest of the daily factor returns themselves, so entries written before this —
or before a data refresh moved the returns — are recomputed rather than reused.

`dcc` had a second, quieter failure from the same zeros: an all-zero standardized-residual column
gives `np.corrcoef` a NaN row of `Qbar`, every log-likelihood in `dcc_correlation_forecast`
evaluates to `-inf`, and L-BFGS-B stops after three function evaluations **reporting success** — so
`(a, b)` was the literal `(0.02, 0.95)` it is seeded with and the DCC was never estimated at all.
Restricting the recursion to the full blocks and to the columns with a usable fit removes the zero
columns that cause it; on a 2020 window that is `(0.020, 0.950)` at 3 evaluations before against
`(0.023, 0.886)` at 39 after. It also costs about 2.5x the runtime, the optimiser now having
something to do.

**A column with too few live weeks is pooled**, because "estimate it on its live weeks" is only an
answer when there are some. A sub-industry column's live count over a 104-week window is sharply
bimodal — about 30% of the (window, column) pairs are dead in all 104 weeks and most of the rest are
live in all 104 — but the handful in between are where the damage is: a column live in *one* week
has no variance at all, and the padded estimate that would stand in for it is ~1e-8 against a block
median of ~1e-4, a forecast three orders of magnitude too small on a factor the optimizer is free to
load up on. Below `factor_cov.MIN_LIVE_WEEKS` (26, half a year) a column takes the **median of the
block's estimable variances** instead: a sub-industry factor is by construction a deviation from its
sector, so the other sub-industries of the same window are the right reference class for one with no
history of its own here. The bimodality means the threshold itself barely matters (2 against 26
moves 0.8% of the pairs).

A **full** block's dead columns are deliberately left alone: its entries are covariances, and a
pairwise-complete covariance need not be positive semi-definite. That is visible rather than
hypothetical — `industry_cov: full` puts the sub-industries in the named block and keeps
`Factor Bias Max` at 21.6, which is one more reason the default is `diagonal`.

On the real universe every *sector* column is live in every week, so until 2026-09-19 nothing on the
default path reached any of this: a fit whose columns never die reports nothing to correct and takes
exactly the code path it had, bit for bit, which is why the commit that added the repair was 0 diff
against the regression gate. With the sub-industry block now on by default, the default path is the
one this machinery is for.

The same mask makes the **factor-level diagnostics** readable: `risk_diagnostics_row` writes NaN for
both `pred_var_factor_k` and `realized_var_factor_k` on a week factor *k*'s column is dead at the
window end (`CovEstimate.factor_live`), so `factor_risk_metrics` scores each factor only over the
weeks it existed rather than dividing one artefact by another. The portfolio-level columns are
untouched: a dead column contributes nothing to `B F B'` either way. Together the two halves take
the sub-industry rows' `Factor Bias Max` from **15.3 to 2.02** (median 1.20, min 0.59) against
1.12 / 0.96 / 0.59 with the block off, and the portfolio bias is unmoved (0.913 -> 0.917 on
`GE 1.25 RA3`), which is what it should be: these are diagonal entries carrying small exposure.

#### The six annual fundamental styles (off by default; Stage C, 2026-09-24)

`profitability`, `investment`, `accruals`, `earnings_yield`, `payout` and `leverage`
(`characteristics.ANNUAL_STYLES`) are optional styles built from each company's latest 10-K on or
before the weekly date (the columns are defined in [Data](#data)). The four ratios are finished in
the data layer and change only when a 10-K is filed; `earnings_yield` (net income / market cap)
and `payout` (dividends + buybacks / market cap) divide by the same `price_t x shares` that
`size` uses, so they move with the price every week. All six carry forward at most 400 days, then
take the treatment every style gets — winsorized at 3 sd, standardized, orthogonalized against the
sector dummies and every style before them in `STYLE_ORDER` (the five defaults, `size`, `value`,
then these six in the order listed), rescaled — and a name with no value at a date gets exposure 0.
Naming any of them puts them in the risk model **and** the alpha basis. `DEFAULT_STYLES` is
unchanged. `weekly_fundamental_values` builds only the fundamental styles a spec names, so a
`fundamentals.parquet` from before 2026-09-24 still serves `size`/`value` and an annual style
against it raises a sentence asking for a re-pull. The panel cache key's fundamentals digest hashes
every column of the frame, so the new columns re-key the panels of any run using a fundamental
style and leave every other key alone.

Coverage, as the share of point-in-time constituent-weeks from 2012 with a value (385,781
constituent-weeks): `investment` 82%, `profitability` 76%, `payout` 72% (68% before the
dividend-tag fallback, see [Data](#data)), `earnings_yield` 67%,
`accruals` 65%, `leverage` 59% (for reference `size` 76%). It rises through the sample — about
50-64% in 2012, 65-94% by 2023 — because the missing names are mostly the ones that have left the
index and that SEC's current ticker files no longer reach. What they are worth is Stage C's
read-out (see [*Stage C*](#stage-c-six-fundamental-premia-pre-registered-2026-09-24)).

##### The six on the risk side (`specs/fund_risk_compare.yaml`, 2026-09-24; **not adopted**)

Stage C scored the six as premia; this scores them as **risk factors**. The four base rows every
covariance decision is taken on, with the champion's `macro_kalman` alpha on the 10-factor PCA
basis held fixed, so only `factor_model.styles` moves: **A** the five defaults (K_char 56),
**B** + all six (62), **C** + `profitability`, `investment`, `payout` — the three whose Stage C
premium had |t| > 1.2 (59), **D** + `leverage` alone, the one with no premium claim (57). `payout`
uses the dividend-tag fallback.

| row | Vol Bias | QLIKE | MZ slope | % Out | F.Bias min / med / max | Sharpe | Turnover | IR vs LO minvar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LO minvar A / B / C / D | 0.918 / 0.925 / 0.919 / 0.915 | 1.571 / 1.530 / **1.523** / 1.536 | 0.871 / 0.890 / 0.921 / 0.875 | 24.3 all four | 0.805 / 1.028 / 1.717 (A) | 0.790 / 0.766 / 0.771 / 0.779 | 29.3 / 29.2 / 29.3 / 29.2 | — |
| LS minvar unc A / B / C / D | 0.919 / 0.936 / 0.926 / 0.918 | 1.599 / **1.473** / 1.570 / 1.581 | 1.293 / 1.517 / 1.530 / 1.316 | 23.6 / 23.2 / 22.1 / 23.6 | | 0.905 / **0.838** / 0.890 / 0.879 | 75.9 / **85.5** / 81.7 / 77.2 | 0.156 / 0.032 / 0.157 / 0.095 |
| GE 1.25 RA3 A / B / C / D | 0.940 / 0.942 / 0.942 / 0.940 | 1.284 / 1.257 / 1.281 / 1.257 | 0.428 / 0.431 / 0.428 / 0.432 | 24.3 / 24.3 / 23.9 / 24.3 | | 0.798 / 0.798 / 0.803 / 0.794 | 30.2 all four | 0.441 / 0.439 / 0.446 / 0.436 |
| GE 1.5 RA2 A / B / C / D | 0.947 / 0.949 / 0.949 / 0.946 | 1.311 / **1.372** / 1.319 / 1.294 | 0.439 / 0.450 / 0.441 / 0.437 | 24.6 / 23.2 / 24.3 / 23.9 | | 0.828 / 0.823 / 0.827 / 0.828 | 30.2 all four | 0.486 / 0.481 / 0.485 / 0.485 |

Factor Bias min / median / max (the same on every row of a style set): A 0.805 / 1.028 / 1.717,
B 0.785 / 1.020 / 1.656, C 0.804 / 1.026 / 1.668, D 0.802 / 1.029 / 1.687.

**By VIX bucket** (portfolio bias; quintiles of `r = VIX / median(VIX, 104w)`, 331 rebalances,
halves split at 2020-01-01), the rows the stress criterion is about:

| | Q1 calm | Q5 stress | top decile | Q5 H1 / H2 | top decile H1 / H2 |
| --- | --- | --- | --- | --- | --- |
| GE 1.25 RA3 A / B / C / D | 0.879 / 0.882 / 0.878 / 0.879 | 1.046 / 1.048 / 1.051 / 1.049 | 0.990 / 0.998 / 0.998 / 0.994 | A 1.202 / 0.939, B 1.210 / 0.936 | A 1.054 / 0.894, B 1.071 / 0.894, C 1.069 / 0.894, D 1.062 / 0.894 |
| GE 1.5 RA2 A / B / C / D | 0.911 / 0.911 / 0.915 / 0.907 | 1.068 / 1.073 / 1.069 / 1.072 | 1.004 / 1.007 / 1.004 / 1.006 | A 1.224 / 0.962, B 1.230 / 0.965 | A 1.066 / 0.906, B 1.072 / 0.909 |
| LO minvar A / B / C / D | 0.897 / 0.893 / 0.893 / 0.894 | 1.158 / 1.162 / 1.160 / 1.163 | 0.998 / 1.005 / 1.001 / 1.006 | A 1.302 / 1.059, B 1.325 / 1.047 | A 0.862 / 1.054, B 0.882 / 1.052 |
| LS minvar A / B / C / D | 0.963 / 0.981 / 0.960 / 0.958 | 1.140 / 1.187 / 1.172 / 1.150 | 0.988 / 1.065 / 1.042 / 1.001 | A 1.310 / 1.025, B 1.326 / 1.098 | A 0.858 / 1.100, B 0.888 / 1.212 |

The bucket QLIKE says where B's minvar gain comes from: calm and middle buckets (LO Q2 1.777 →
1.511), while the stress end gets *worse* (LO top decile 1.812 → 2.046, H1 2.001 → 2.352).

**The six as factors** (B, factor-level, `LO minvar B all six`'s diagnostics). They are real
risk factors, not near-zero-variance columns — but small ones. Realized factor vol per sd of
exposure is 1.1-1.6%/yr (`profitability` 1.14, `accruals` 1.29, `investment` 1.31, `leverage`
1.34, `payout` 1.35, `earnings_yield` 1.65) against 2.4-5.4% for the defaults (`beta` 5.41,
`momentum` 4.59, `reversal` 2.85, `rate_beta` 2.85, `volatility` 2.44); each is 2-3% of the summed
predicted style variance, 15% together. Each is mildly over-forecast, stably across halves:
factor bias 0.88-0.95 pooled (`investment` 0.876, `profitability` 0.915, `leverage` 0.942,
`payout` 0.945, `earnings_yield` 0.940, `accruals` 0.947), H1 0.82-0.95, H2 0.92-1.04 — the
same range as `reversal` (0.918) and `volatility` (0.973). Adding them barely moves the defaults'
own bias (e.g. `momentum` 1.085 → 1.092). Their VIX exponents (`scripts/vix_gamma_fit.py
--styles ...`, total elasticity, H1 / H2) are 0.88-1.64 / 0.37-0.90 — `profitability` 0.98 /
0.37, `investment` 1.45 / 0.40, `accruals` 0.97 / 0.40, `earnings_yield` 1.64 / 0.44, `payout`
1.13 / 0.90, `leverage` 0.88 / 0.72 — the same shape as the default tilts (`momentum` 1.66 /
0.54, `volatility` 1.42 / 0.52, `rate_beta` 0.71 / 0.43): a steeper response pre-2020 than after,
so they sit comfortably inside the tilt group's single `gamma_named` (pooled tilts 1.48 / 0.90
under A, 1.42 / 0.76 under B).

**Residual** (`scripts/residual_structure.py --every 4` and `residual_clusters.py --stage1-only
--every 4`, B's styles, the champion's weights): nothing the five did not already leave. Top
residual eigenvalue 0.040 → 0.038 of N, eigenvalues above the MP edge 9 (e) / 8 (u) unchanged,
mean |corr| 0.0913 → 0.0909 against a noise level of 0.0786; `resid_full / pred_diag` 1.372 →
1.349 (minvar) and 2.638 → 2.559 (alpha), `resid_u / pred_diag` 1.292 → 1.278 and 1.215 → 1.197;
the same 21 baskets flag (every one a default-style quintile, three REIT/hotel sub-industries and
the low-variance corner), none of the six's 30 quintile baskets does; the deployed weights'
residual co-movement 1.200 → 1.172 (minvar) and 1.926 → 1.887 (alpha).

**Against the bar**, no set is adopted. (1) The alpha rows' stress bucket is outside [0.95, 1.05]
in H1 for *every* set, the default included (GE 1.25 RA3 Q5 H1 1.20, top decile H2 0.89), and
every addition moves H1 slightly further out (top decile 1.054 → 1.062-1.071); (2) calm and `% Out`
are no worse and Factor Bias median is within 0.01 — both pass; (3) the minvar QLIKE is better
on every set (LO 1.571 → 1.52-1.54), but B's gain is bought in calm weeks and costs the stress end,
and on `GE 1.5 RA2` B's QLIKE is worse (1.311 → 1.372); (4) B is not Sharpe/turnover-neutral on
the unconstrained book (Sharpe 0.905 → 0.838, turnover 75.9 → 85.5%, IR vs floor 0.156 → 0.032).
`C` is the only set that passes (2)-(4) — LO QLIKE 1.523, LS Sharpe 0.890, alpha rows flat — and
it fails (1) exactly as the default does, with a ~3% QLIKE gain on one book, turnover +5.8 points
on the unconstrained one, and exposures that are 0 for 18-28% of constituent-weeks. That is not
worth a default. The six stay optional.

#### The fundamental styles and the SIC sector fallback (both off by default)

`size`, `value` and `sector_fallback: sic` are the estimation-side half of the SEC EDGAR data
slice (see [Data](#data)); all three are off by default and priced in
`specs/fundamentals_compare.yaml`.

**The point-in-time rule.** Every number out of EDGAR is keyed by the date the filing carrying it
was *filed*, not by the period it covers, and the join to a weekly date is "the latest filing on or
before this Friday". A 10-Q covering the quarter to 30 June is filed in early August, so it does
not exist for the panel until then. The cost is a reporting lag — book equity is one quarter stale
by construction — and the alternative is not an estimate at all. A filing goes stale in the other
direction too: more than 400 days without one and the name is treated as having no fundamentals,
because a company that has stopped filing has stopped being a going concern in the panel.

**Two judgement calls that are worth knowing about.**

* **Shares against an adjusted price.** `prices.parquet` is split- *and* dividend-adjusted
  (`yfinance(auto_adjust=True)`); EDGAR's cover-page share count is raw. Multiplying the two would
  understate a post-split company's historical market cap by the split factor — a log-size error of
  1.4 for a 4-for-1 and 2.3 for a 10-for-1, on exactly the largest names, which are the ones that
  split. The split half is corrected: `pipeline.data.fundamentals.split_adjust_shares` re-derives
  the split history from the share series itself (a jump between consecutive filings within 3% of a
  round ratio) and restates every earlier count onto the latest filing's basis, so the split factors
  cancel and `adjusted price * adjusted shares` is the raw contemporaneous market cap. The
  **dividend half is not corrected** — the data layer keeps no dividend history — so market caps
  before about 2020 are too small by each name's cumulative dividend factor, which leaves `size`
  with a mild dividend-yield tilt in the early years that decays to nothing at the end of the
  sample. Recorded rather than repaired; the fix is a raw-close or dividend-factor column in
  `prices.py`.
* **Book equity, narrow first.** `us-gaap:StockholdersEquity` is equity attributable to the parent.
  Filings that tag only `...IncludingPortionAttributableToNoncontrollingInterest` fall back to it —
  the same line plus minority interests, within a per cent for most large caps, and the alternative
  is a hole. Negative book equity is kept as it is: a long buyback programme can take a healthy
  company's book below zero, so a negative book-to-market is information, and the cross-sectional
  winsorization is what keeps the tail in hand.

**What the comparison said (2026-09-20).** `specs/fundamentals_compare.yaml`, four champion rows
at six settings. These numbers predate the point-in-time identity fix in the data layer; see
[*what the identity fix did to them*](#what-the-identity-fix-did-to-these-numbers-2026-09-20)
immediately below — the short version is "almost nothing", and that is itself the finding. Sharpe:

| | default | `size` | `value` | `size+value` | `sic` | all three |
| --- | --- | --- | --- | --- | --- | --- |
| LO minvar tradable | 0.738 | 0.741 | **0.761** | 0.755 | 0.703 | 0.726 |
| LS minvar unconstrained | **0.953** | 0.941 | 0.944 | 0.934 | 0.703 | 0.678 |
| GE 1.25 RA3 | 0.759 | 0.756 | 0.762 | 0.765 | **0.783** | 0.780 |
| GE 1.5 RA2 | 0.815 | **0.820** | 0.812 | 0.817 | 0.819 | 0.810 |

and the risk-model side (`Factor Bias Max` is the same number for every row of a setting — it is a
property of `F`, not of the portfolio):

| | default | `size` | `value` | `size+value` | `sic` | all three |
| --- | --- | --- | --- | --- | --- | --- |
| Factor Bias Max | 2.014 | 2.006 | 2.073 | 2.034 | 2.027 | 2.044 |
| QLIKE, LO minvar tradable | 1.487 | 1.476 | 1.510 | **1.454** | 1.472 | 1.553 |
| Vol Bias, LO minvar tradable | 1.011 | 1.012 | 1.014 | 1.015 | **1.000** | 1.006 |
| `% Out [0.8,1.25]`, LS minvar unconstrained | 26.4 | 23.8 | 23.8 | **20.8** | 39.4 | 33.1 |

##### What the identity fix did to these numbers (2026-09-20)

The table above was computed against a `fundamentals.parquet` keyed by ticker alone, so every
recycled symbol carried a present-day company's shares, book equity and SIC code (see the data
section). `specs/fundamentals_pit.yaml` re-runs the two settings that fix can move — `sic` and
`size+value`, plus `all` — on three champion shapes, against the repaired slice:

| Sharpe | default | `size+value` | `sic` | all three |
| --- | --- | --- | --- | --- |
| LO minvar tradable | 0.738 | 0.755 | 0.703 → **0.700** | 0.726 → **0.722** |
| LS minvar unconstrained | **0.953** | 0.934 | 0.703 → **0.701** | 0.678 → **0.676** |
| GE 1.25 RA3 | 0.759 | 0.765 | 0.783 → **0.782** | 0.780 → **0.777** |

| risk | default | `size+value` | `sic` | all three |
| --- | --- | --- | --- | --- |
| QLIKE, LO minvar tradable | 1.487 | 1.454 | 1.472 → **1.439** | 1.553 → **1.536** |
| `% Out [0.8,1.25]`, LS minvar unconstrained | 26.4 | 20.8 | 39.4 → **39.8** | 33.1 (unchanged) |

`size+value` is **bit-identical**: not one of the names whose identity was wrong ever carried a
market capitalisation that reached a portfolio. The `sic` rows move by 0.001–0.004 Sharpe, and
`QLIKE` on the tradable minvar book improves from 1.472 to 1.439 — better than the default's 1.487,
which is the one place the repaired classification shows up as a cleaner risk model. Coverage over
the backtest's own constituent-weeks is unchanged to three decimals (93.1% with a share count,
97.3% with a book equity), because a recycled symbol is never an index member at the dates it has
data for.

That is the useful negative result. The `sic` setting's damage to the minimum-variance rows —
**0.953 → 0.701** on `LS minvar unconstrained`, `% Out [0.8,1.25]` 26.4 → 39.8 — was the obvious
suspect for "sixteen names are filed under the wrong company's SIC code". It is not: with those
sixteen gone the damage is the same size. What remains is the coarseness of SIC itself, and the
fact that an unconstrained minimum-variance book optimises directly against the sector structure,
so a name confidently placed in the wrong sector costs more than a name honestly placed in
`Unknown`. **`sector_fallback` stays off by default.**

Two SIC ranges were corrected in the same pass, from the GICS definitions rather than from the
backtest: **5160** (wholesale chemicals, where Ashland files) → Materials rather than Consumer
Staples with the rest of the 5100s, and **6324** (hospital and medical service plans — the
managed-care insurers, Molina) → Health Care rather than Financials. A third candidate was
checked and **left alone**: 3663 is broadcast and communications *equipment*, and GICS puts
equipment makers in Information Technology (Technology Hardware & Equipment → Communications
Equipment); Communication Services is the carriers and the media. Aviat Networks (AVNW) sells
microwave backhaul radios, so Information Technology is already right, and its weak correlation to
the IT sector in the diagnostics is small-cap idiosyncrasy rather than a mapping error.

Read together with the residual diagnostics, which are the more honest test of whether a style is
structure or decoration: `scripts/residual_structure.py --styles …,size,value` moves the residual's
mean absolute off-diagonal correlation **not at all** (0.0947 both ways, against a 0.0786 noise
floor), the variance above the Marchenko-Pastur edge from **0.308 to 0.302**, the minvar book's
`resid_full / pred_diag_e` from **0.955 to 0.934** and the alpha book's from **1.704 to 1.676**;
`garch_D / pred_diag` is 1.041 → 1.043 and 1.172 → 1.167. `scripts/residual_clusters.py
--stage1-only` agrees from the other direction: **12 of 100 baskets flagged before, 11 of 110
after**, with every flagged basket sitting where it was (Multi-Family Residential REITs 2.135 →
2.162, Hotels/Resorts/Cruise Lines 1.511 → 1.503, `rate_beta_q5` 1.221 → 1.203; sub-industries at
median *z* > 2 go 6 → 5 of 38), and **not one of the ten new `size_q*` / `value_q*` baskets flagged**
— all ten sit at or below the null (`frac_excess` 0.00–0.21 against a 0.5 threshold). So **size and
value remove essentially none of the residual co-movement the sub-industries left**, which is the
opposite of what the sub-industry block and `rate_beta` did on the same measurements. That is the
case for leaving them off, and it is a statement about *this* model: the 38 sub-industry dummies
already span most of what a size or value tilt would.

Two smaller findings from the same work, both now fixed or recorded:

* **Placeholder share counts matter a lot.** Before they were filtered, `Factor Bias Max` went from
  2.01 to **10.36** the moment `value` was added — one column carrying 99.8% of its squared length
  in a single stock. The cause was not the style: EDGAR cover pages carry stand-in share counts
  (Fox Corporation's *only* fact is the number `1`; Coca-Cola, Berkshire, Merck and fifty others
  each have one row of 0, 100, 1000 or 12345), which give those names a market capitalisation of
  about twenty dollars. `fundamentals.MIN_PLAUSIBLE_SHARES` drops them and the blow-up disappears
  entirely. The general lesson is the one `winsorize_and_standardize` already documents about
  itself: one pass at ±3 standard deviations is a guard, not a robust estimator, and a ratio whose
  denominator can be wrong by six orders of magnitude defeats it.
* **`sic` splits the rows.** It is the best setting on both mean-variance rows (`GE 1.25 RA3` 0.759
  → 0.783) and the worst on both minimum-variance ones (`LS minvar unconstrained` 0.953 → 0.703,
  and `% Out [0.8,1.25]` 26.4 → 39.4) — and, per the identity re-run above, it still is once the
  misidentified names are removed. That is what one would expect from a *coarse* classification:
  an alpha book is helped by the `Unknown` dummy no longer absorbing a fifth of the cross-section,
  and an unconstrained minimum-variance book is hurt by a name being confidently put in the wrong
  sector, because it optimises directly against the sector structure. Off by default until the
  minvar side is understood.

**The SIC fallback.** `factor_model.sector_fallback: sic` addresses the `Unknown` sector dummy —
the historical index members that are not in today's `constituents` and so have no GICS sector at
all. They share one dummy, which is not a sector: it is a box of unrelated businesses whose only
common feature is having left the index. With `sic` each of them takes the sector its SEC filer
SIC code maps to (`fundamentals.SIC_SECTOR_RANGES`, an explicit range table), and keeps **no**
sub-industry — SIC has nothing at GICS sub-industry granularity, and inventing one would put a
delisted name into a live sub-industry factor. The mapping is deliberately coarse and its docstring
says so: SIC is a 1987 taxonomy of what a filer *makes*, it has no Communication Services and no
Real Estate sector, and a filer's code is chosen at registration and then left alone for decades.
What makes it usable anyway is that last property — a code fixed at registration cannot encode
anything that happened after the date it is used at, which is exactly what today's GICS label does.
So it is a *partial* answer to the point-in-time classification caveat below: better than `Unknown`,
worse than a real dated GICS table.

#### Why the sub-industry block and `rate_beta` are defaults

Both were added off by default on 2026-09-18 and turned on on 2026-09-19. The comparison they were
judged on is `specs/industry_compare.yaml` — the champion rows and the tradable minvar floor,
unchanged in every other respect, at four settings (base / `rate` / `ind` / `ind+rate`) plus two
`industry_cov: full` rows. What it and the residual diagnostics under `scripts/` said:

* **The structure left in the residual was sub-industry shaped.** `scripts/residual_clusters.py`
  flagged **33 of the 38** sub-industries at a median within-group residual correlation *z* above 2
  — 30 of them above 3 (Regional Banks 0.52, Multi-Family REITs 0.48, Payments 0.31). With the
  block on: **5 of 38** above 2, and 3 above 3. That is the model's own assumption —
  `Sigma = B F B' + diag(D)`, a *diagonal* residual — becoming true, rather than a number that was
  tuned.
* **The portfolio-level residual ratio follows.** The residual co-movement of the deployed
  tradable-minvar book — `w' Cov(e) w / w' diag(Cov(e)) w`, 1.0 meaning a diagonal residual is the
  whole story — went **1.204 → 1.062 → 1.009** across base / block / block + `rate_beta`
  (`residual_clusters.py`). `residual_structure.py` reports the same quantity as
  `resid_full / pred_diag_e` and, run with no flags against the default model, puts its median at
  **1.002**. The out-of-sample level check `garch_D / pred_diag` went **0.91 → 0.97** on the same
  book: `D` stops being asked to carry structure a diagonal cannot represent.
* **`rate_beta` spans a direction nothing else did.** Its factor return is essentially uncorrelated
  with the market's (**0.04**), and it lowers the residual co-movement of rate-sensitive baskets
  that were not used to build it (Regional Banks 3.57 → 3.19, Payments 2.57 → 2.05). One column,
  and no GICS classification at all, so it carries none of the survivorship exposure below.
* **Portfolio-side the honest summary is small.** The sub-industry block alone is a wash on every
  champion row; `rate_beta` is about **+0.02** Sharpe on the mean-variance rows and **−0.03** on
  tradable minvar. The case for both is the risk model, not the return — which is why the decision
  was made on the calibration numbers above and recorded as such.
* **`industry_cov: full` was priced and rejected.** 1540 covariances from 104 weekly observations
  leaves `Factor Bias Max` at 21.6, against 2.0 for the diagonal block. `diagonal` stays the
  default; the `ind full` rows in `industry_compare.yaml` are what that costs.

**Survivorship, the standing caveat.** `constituents` is *today's* index membership
and *today's* classification. A name that has left the index is filed under `Unknown` and gets no
sub-industry; a name that has been reclassified is filed under its current sub-industry for its whole
history. That is the same trade the sector block already makes — point-in-time membership decides
who is in the cross-section, only the classification is current — but it is sharper with 38 boxes
than with 12, because a sub-industry is a smaller and more reclassifiable box. The fix is a
point-in-time GICS classification, which is queued behind the fundamentals data slice (see TODO);
until then the caveat is recorded rather than repaired, and it is the reason to read the block's
gains as a better-calibrated `Sigma` rather than as a discovery about history.

**L (N, k)** is PCA on what X leaves — `n_factors` residual factors, FWL-style, so the two blocks
are orthogonal by construction and `F = blockdiag(F_char, diag(F_pca))` under every `factor_cov`
method. `n_factors: 0` is allowed and leaves the characteristic block alone.

`factor_model.jse_pc1` acts on **this residual block only**, and since 2026-09-17 the residual
covariance is decomposed in full and truncated to k afterwards, so the James-Stein noise variance is
read off the whole residual spectrum rather than off the k kept eigenvalues (it had been the latter,
which understates the noise by orders of magnitude and made the correction a no-op). **Leave it
off here anyway**, for a structural reason the fix exposes rather than repairs. JSE shrinks the
leading eigenvector toward its own cross-sectional mean, `q <- m + c (q - m)`; on a latent PCA model
that mean *is* the market direction (measured `pc1_mean_abs` ~ 0.043 ~ 1/sqrt(N)), which is what
Goldberg-Kercheval is about. Here X's first column is `market`, 1 for every stock, and E is
orthogonal to it by construction, so the leading *residual* eigenvector has mean ~0
(`pc1_mean_abs` ~ 5e-4) — the target is not the market direction but the zero vector. Combined with
the correctly-sized noise (`jse_c` = 0 in 98% of windows), the step does not re-point ResidPC1, it
*erases* it: its predicted variance falls from ~1.4e-2 to the floor and `r2_total` drops from 0.707
to 0.687, which is an unintentional rank-one fold into D rather than a dispersion-bias correction.
`jse_c` and `pc1_mean_abs` are written per window into `backtest/risk_diagnostics.parquet` whenever
the flag is on, for this model and `pca` alike, so this is checkable rather than assumed — see
`specs/jse_model_compare.yaml`, which measures it. On a model whose market factor is already named
and removed, there is nothing left for JSE to correct.

The fit reports `B = [X_T | L]`, `K_primary = K_char + k` (so the return estimators model every
factor) and, in `meta`, `r2_char` and `r2_total` — the share of the window's total weekly return
variation the characteristic block explains, and the share after the residual PCA — plus
`r2_cross_section`, the median over the window's dates of the per-date regressions' own R², which is
measured on the full cross-section rather than on the window (a median because a handful of weeks
have a corrupt price series behind one name, and the enormous residual that leaves would set a
mean). All three land in `backtest/risk_diagnostics.parquet`.

**Everything before the residual PCA is computed per date, once.** X_t, f_t, e_t and that week's
daily regressions depend on the date, not on the window, and a 104-week window rebalanced every
week or two used to rebuild each of them about fifty times over a run.
[`characteristic_panel.py`](pipeline/estimation/characteristic_panel.py) computes a date's panel
once and `fit` stacks the cached pieces into a window, which brings the model's cost down to
roughly the PCA one's. Two consequences worth knowing:

* The factor returns are estimated on the **full valid cross-section** at each date — every
  point-in-time index member with a return that week, about 500 of them — not on the window's
  active sub-universe (about 460). Both halves of that rule depend only on the date, which is what
  makes a date's panel window-independent; what it drops relative to the actives is the window's
  own eligibility rule (data for at least half of *these* 104 weeks), so the cross-section is
  larger and the factor returns no longer move when a *portfolio's* eligibility rule does. The
  membership test is load-bearing, not a formality: the return panel keeps every ticker ever
  downloaded, and a reused symbol leaves a price series that alternates between two instruments
  (TIE's 2016 prices swing between $2 and $11,700), which without it would enter the
  standardization of every style column. A name the window holds but that date's cross-section does
  not gets an all-zero exposure row and a zero residual — its return in the window is a filled 0
  for the same reason — and `meta["n_absent"]` counts those entries. Returns entering the
  regression are clipped to `data.max_weekly_return`, the same clip the backtest applies, because
  the raw panel holds a few hundred-fold penny-stock artefacts.
* The panels are memoised in the shared on-disk fit cache, one entry per date under
  `output/cache/characteristic/` (~105 KB each, ~80 MB for the full history), alongside
  `output/cache/garch/`. They are deterministic, so parallel workers racing on the same date is
  harmless. `--no-cache` turns the disk cache off; the model then keeps its panels in memory for
  the run instead, so each date is still computed once rather than once per rebalance. Deleting
  `output/cache/characteristic/` forces a recompute without touching the GARCH fits. The key is
  `panel_cache_key` — the date, the cross-section, the style settings, the classification digest
  and, since 2026-09-21, a digest of the return slices the date actually reads
  (`panel_data_digest`), so a price refresh re-keys the dates it changed and leaves the rest
  readable. `python scripts/cache_health.py` says how many entries are still reachable.

**`factor_exp_limit` has to be off**, and is, by default. The optimizer constrains `||B' w||_inf <=
factor_exp_limit` alongside `sum(w) = 1`. The market column is 1 for every stock, so `B' w` contains
`sum(w) = 1` and any finite limit makes the constraint *infeasible* — every solve fails and the
backtest falls back to the previous weights, warning and counting it. `ConstraintsSpec.factor_exp_limit`
defaults to `null` for exactly this reason (it was 0.20 before 2026-09, back when `pca` was the
covariance default). The limit is still available and useful for a PCA-family model — set it
explicitly — where it is calibrated for unit-norm eigenvectors and rarely binds (`max |B' w| = 0.023`
against the old default of 0.20 on a real window, and dropping it leaves the `pca` solution
unchanged).

Two things to know about the daily path. X is neither orthonormal nor constant, so
`daily @ loadings` is *not* a valid projection: `daily_factor_returns` instead reads each day's
factor returns off the panel of the week it falls in — the same constrained weighted regression,
run on that day with the exposures held fixed inside the week, since the characteristics are
weekly — and projects the daily residuals onto L. But `GarchIdioVar` forms its daily residuals as
`daily - daily_factor_returns @ loadings.T`, i.e. against `X_T` rather than each day's own week;
the market and sector columns are constant and the standardized styles drift slowly, so the two
differ only in the style columns, and that is the one place the model's exposures are treated as
static.

### The k-frame presentation

**Off by default.** The jse_pc1 noise estimator that the 2026-09-17 note was waiting on was fixed
on 2026-09-20 (see *Shrinkage hook* below); whether the presentation goes back on by default is
what `specs/sys_jse_compare.yaml` is measuring. When enabled, `rank: mp` and `shrink: jse_pc1` are the settings — every covariance estimator gets
the k-frame presentation, MP rank selection and James-Stein shrinkage of the leading frame vector
unless a spec says otherwise. Set `covariance.frame.enabled: false` to fall back to the plain named
model (Sigma exactly what the components built, `B`/`loadings` the named exposures, `K_primary` the
named factor count); `rank: none` keeps every direction while still presenting the frame; `shrink:
none` skips the James-Stein step. Every historical comparison spec under `specs/` that predates this
default (`frame_compare.yaml`, `jse_ra_sweep.yaml`, `characteristic_compare*.yaml`,
`champions_characteristic.yaml`, `exposure_compare.yaml`, `dynamic_model_compare.yaml`,
`minvar_cov_compare.yaml`, `vra_compare.yaml`) pins `frame: {enabled: false}` explicitly so its
numbers keep meaning what they meant; `specs/champions.yaml` and `specs/regression_small.yaml`'s
`"char macro"` row take the new default.

`covariance.frame.enabled: true` rewrites the finished factor block in the coordinates the matrix
itself picks out. It is a *presentation*, not a different model: with `rank: none` and
`shrink: none` the covariance is the same matrix to machine precision, and the point of the step is
what the presentation then makes possible.

```
Sigma = B F B' + diag(D)   ->   Sigma = Q Lambda Q' + diag(D),   Q'Q = I_k
```

**The rotation, without an N x N matrix.** `B F B'` is (N, N) with N in the hundreds, but its rank
is at most K, so its eigenstructure can be read off a K x K matrix. Write `F = C C'` (Cholesky, or
an eigen square root when F is singular). The nonzero eigenvalues of `(B C)(B C)'` are those of the
K x K Gram matrix `M = C' B' B C`; with `M = V Lambda V'`,

```
Q = B C V Lambda^{-1/2}        Q'Q = Lambda^{-1/2} V' M V Lambda^{-1/2} = I
                               Q Lambda Q' = B C C' B' = B F B'
```

Only K x K work, never N x N. The factor returns move to the new coordinates as
`f_frame = f_named @ (B' Q)`, i.e. `f_frame_t = Q' (B f_named_t)`: the projection of the model's own
systematic return onto each frame direction. That transform reproduces the same systematic return
(`Q f_frame_t = B f_named_t`) and has in-window covariance exactly Lambda when F is the sample
covariance, so `AlphaBasis.from_cov_estimate` and every downstream estimator still see a consistent
factor space. `loadings` becomes Q, `K_primary` becomes the active count k, the daily projection is
the model's own composed with the same map, and the named `(B, F, names)` is kept in
`CovEstimate.meta["named"]` so nothing is lost.

**Rank rule (`rank: mp`).** Named factor models fix K by construction — the characteristic model's
K is `K_char + k`, one column per sector and style whether or not the window has evidence for it.
On the frame the question becomes answerable per window: a direction whose eigenvalue falls below
the Marchenko-Pastur upper edge for a pure-noise panel of the same shape is one that noise alone
would have produced (Marchenko & Pastur 1967),

```
lambda_+ = sigma^2 (1 + sqrt(N / T))^2 * mp_scale,      sigma^2 = mean(D)
```

with T the window length in weeks. `sigma^2` is the *specific* variance level, which is the only
noise scale the model itself states — the level the factor block sits on. Sub-edge directions are
dropped and their variance folded back into D as `D += diag(Q_drop Lambda_drop Q_drop')`, so
`trace(Sigma)` is preserved exactly and each asset keeps its total variance; what is given up is
the correlation those directions implied. The active count, the edge and the dropped eigenvalues
are recorded in `meta["frame"]`, and `K_primary` follows, so the CVXPY problem cache simply keys a
new (N, k). The leading direction is never dropped.

**Shrinkage hook (`shrink`).** A registry of callables `(Q, Lambda, T, N, D) -> (Q', Lambda')` —
or `(Q', Lambda', info)`, whose `jse_*` keys land on the per-rebalance `risk_diagnostics.parquet`
row — run after rank selection, so a research function can act on the frame directly rather than
on whatever eigenvectors happened to exist inside one block of the named model. `none` leaves the
frame exactly as the rotation built it. Registering one from a notebook is three lines — see
[`EXTENDING.md`](EXTENDING.md#5-add-a-frame-shrinkage).

`jse_pc1` is the **dispersion-bias correction** of the leading direction (Goldberg, Papanicolaou &
Shkolnik 2022; Goldberg & Kercheval 2023). In their asymptotics — N large against a fixed T, ours
being N ~ 660 against T = 104 — an estimated leading direction is the true one plus *isotropic*
noise, and isotropic noise has the same cross-sectional spread in every direction, so the estimate
is systematically **more dispersed** than the truth. A minimum-variance portfolio built on it
hedges a market that is not quite there and under-forecasts its own risk. The misalignment and the
noise's share of a component's cross-sectional variance are

```
sin^2(theta) = N l^2 / (T lambda_1 + N l^2),        nu^2 = sin^2(theta) / N
```

and the James-Stein rule shrinks `q_1` toward the constant vector `z = 1_N/sqrt(N)`:

```
q_1 <- <q_1,z> z + c (q_1 - <q_1,z> z)
c   = max(0, 1 - nu^2 / var_cs(q_1)) = max(0, 1 - sin^2(theta) / (1 - <q_1,z>^2))
```

— give up exactly the share of `q_1`'s off-`z` dispersion that isotropic noise alone accounts for.
`l^2` is the level of the bulk the spike sits on: in a full-spectrum PCA setting the mean of the
trailing sample eigenvalues, and here it comes from D, because in a factor model the trailing
spectrum *is* the specific block — the same noise level the MP edge above is measured against.
GPS's bulk is isotropic and every direction sits on the same noise; ours is a per-name GJR-GARCH
forecast, so the level used is the leading direction's own, `l^2 = q_1' D q_1 = sum_i q_1i^2 D_i`
(D is diagonal, so it is a dot product). It is `mean(D)` exactly when D is flat, and larger
whenever the direction loads on the volatile names — which it does, so the flat mean understates
the noise and under-shrinks. `mean(D)`, the literal GPS reading, is the documented fallback; both
are recorded (`jse_ell_sq_dir`, `jse_ell_sq_mean`) and `jse_ell_sq` is the one used. Lambda is
left alone: the sample-eigenvalue inflation `N l^2 / T` that the same asymptotics give is not
present in a `B F B'` whose B is observed and whose F is the covariance of cross-sectionally
estimated factor returns, and it is recorded but not applied (`jse_lambda1_noise`). `jse_c`,
`jse_hz` (`<q_1,z>`), `jse_ell_sq`, `jse_lambda_1`, `jse_sin_sq` and `jse_angle_moved` are written
to every `risk_diagnostics.parquet` row. On the real universe (N ~ 490, T = 104) the
direction's own level runs about 1.3x the flat mean, `c` sits at 0.89–0.99 (median 0.95), the
leading direction moves 0.1°–2.1° (median 1.2°), and `N l^2 / T` is about 1% of `lambda_1`.

The frame is then rebuilt **around** the corrected direction: it is kept exactly and the other
columns are Gram-Schmidted against it, which preserves the span (and so the trace) and moves them
as little as orthogonality allows. The other order — project the shrunk vector off the other
columns and keep them — is what the hook did before 2026-09-20, and for the characteristic model
it is an exact no-op: B has an all-ones market column, so the target `z` lies *inside* the frame's
span and that projection returns `q_1` unchanged. That, together with a `nu^2` taken from the k
retained frame eigenvalues with no bulk in it, is what made the old hook measure as nothing; it is
kept as `shrink: jse_pc1_frame_eigs` only so the runs that used it stay reproducible.

**Per-direction bias.** With Q orthonormal and Lambda diagonal the portfolio's predicted variance
splits with no cross terms, so the forecast error is attributable direction by direction. Writing
`a_j = w' q_j` and `b_j = q_j' r_next`, each rebalance row of `risk_diagnostics.parquet` carries
`pred_dir_j = a_j^2 lambda_j`, `real_dir_j = (a_j b_j)^2`, `pred_spec = sum_i w_i^2 D_i`,
`real_spec = (w'(r - Q Q' r))^2` and `real_cross`, the remainder of `(w' r)^2`. The evaluation step
turns them into `backtest/direction_bias.parquet` and a **Frame directions** line under the
calibration block. See *Risk-forecast diagnostics* below. The columns only appear when the frame is
on, which is what keeps the default run byte-identical.

### Stacked factors and `K_primary`

A residual step increases K without adding anything with return dynamics. `K_primary` records how
many of the K factors are "real": the optimizer always sees all K, but return estimators that filter
a state model only over the first `K_primary`, zero-pad the result to K, and project through the
full `B`. Estimators that do not model dynamics (`bl`, `risk_only`) are blind to the distinction.

POET is the reason this exists. With K=10 PCA factors on roughly 660 names, about 41% of residual
pairs still have `|correlation| > 0.1` — structure that does not go away by adding more principal
components, so the diagonal-`D` assumption is wrong. POET thresholds it and stacks what survives, and
everything downstream keeps the same `(B, F, D_diag)` contract.

---

## Return estimation

Every estimator subclasses `ReturnEstimator` and registers with
`@register_return_estimator("name")` ([`pipeline/returns/__init__.py`](pipeline/returns/__init__.py)).
`list_return_estimators()` is the authoritative list:

| Name | Needs factors | What it does |
| --- | :---: | --- |
| `bl` | No | Black-Litterman equilibrium prior, no views: `mu = lambda_ra * Sigma @ w_eq` |
| `risk_only` | No | `mu = 0` — pure variance minimisation |
| `factor_kalman` | Yes | Linear Kalman filter on factor returns |
| `robust_kalman` | Yes | Same, with a Student-t variational-Bayes gain that shrinks on outliers |
| `dual_kalman` | Yes | EKF on the augmented state `[mu; vec(C)]`; output is `C_T @ mu_T` |
| `robust_dual_kalman` | Yes | `dual_kalman` with the Student-t gain |
| `luenberger` | Yes | Fixed-gain observer on asset returns; needs `cov_est.exposures` |
| `macro_kalman` | Yes | Kalman on factor returns with a macro driving term |
| `factor_premia` | Yes | `mu = X_T @ pi_hat` from shrunk long-run premia on the risk model's *named* factors |
| `conditional_premia` | Yes | `factor_premia` plus `beta_k' z_t` from a ridge on a macro/VIX state (or a premium per VIX regime); `lam: .inf` is `factor_premia` exactly |
| `adaptive_filter` | inherited | Controller wrapping any inner estimator, driven by its own forecast error |
| `l1_adaptive` | inherited | Controller wrapping any inner estimator, driven by macro surprises |

Every factor-space estimator takes its factor returns, loadings, `K_primary`, daily projection and
observation noise from the [`AlphaBasis`](pipeline/returns/basis.py) it is handed, never from the
`CovEstimate` — that is the decoupling described in [*Why the alpha basis is separate*](#why-the-alpha-basis-is-separate).
With the default basis those are the risk model's own, so a Kalman-family estimator still reads only
`diag(F)` as observation noise: a richer factor covariance reaches the optimizer in full but reaches
`mu` only through its variances, and `F`'s correlations never affect the filtered state. With an
explicit `returns.basis` the observation noise is the sample variance of *that* model's factor
returns instead (see [`factor_state.py`](pipeline/returns/factor_state.py) and
[`macro_kalman.py`](pipeline/returns/macro_kalman.py)).

### The `FactorStateEstimator` boilerplate rule

`factor_kalman`, `robust_kalman`, `dual_kalman` and `robust_dual_kalman` differ only in which filter
they run. Everything around the filter lives once in
[`factor_state.py`](pipeline/returns/factor_state.py): pick weekly or daily observations
(`frequency`), slice to `K_primary`, take `diag(F)` as observation noise divided by the frequency
scale (a daily observation carries 1/5 of a week's variance), run the filter, rescale to weekly,
zero-pad to K, and project `mu = B @ mu_factor`. A subclass is an `__init__` plus a three-line
`_filter_factor_state` hook and nothing else. The numba filter cores are in
[`cores.py`](pipeline/returns/cores.py).

Every estimator in this family also reports the `K_primary`-long filtered state as
`ReturnEstimate.factor_forecast` — the `f_hat` of `mu = L f_hat`, in the order of
`AlphaBasis.primary_factor_names()`. Nothing in the pipeline reads it; it is written to
`backtest/factor_forecast.parquet` and scored against the factor returns the following weeks
actually delivered (see *Alpha-signal diagnostics*), which is the only way to ask whether a
factor-timing signal is wrong at the forecast or only at the implementation. An estimator that
does not forecast in factor space leaves it None and no file is written.

The state-space model behind the first two is

```
State:    mu_{t+1} = a * mu_t + eta_t,   eta ~ N(0, q_scale * I)
Observed: f_t      = mu_t + eps_t,       eps ~ N(0, diag(F))
```

and the robust variant scales the gain by `nu_t = (df + K) / (df + maha^2_t)`, so an outlier week
barely moves the state. `dual_kalman` makes the observation map `C_t` part of the state
(`f_t = C_t mu_t`, linearised by an EKF), giving a state of dimension `K + K^2`.

### Adaptive controllers

`adaptive_filter` and `l1_adaptive` wrap an inner estimator and correct it. They differ only in how
they measure the error:

- **`adaptive_filter`** compares last step's mu against what actually happened, cross-sectionally
  demeaned: `e_asset = demean(mu_{t-1}) - demean(r_realized)`, then `e_factor = lstsq(L_primary,
  e_asset)` with `L_primary` the alpha basis's loadings. Demeaning is the point — the level of a PCA factor return is a rotation artifact, the
  relative ranking is not, so the error reads like an information coefficient.
  [`docs/adaptive_filter_math.md`](docs/adaptive_filter_math.md).
- **`l1_adaptive`** compares the standardized macro state against a diagonal AR(1) reference model
  and maps the innovation into factor space: `e_macro = z_t - A_m z_{t-1}`, `e_factor = Phi e_macro`.
  `A_m` and `Phi` are fit on the burn-in window and refit every `burn_in` steps.
  [`docs/l1_adaptive_math.md`](docs/l1_adaptive_math.md).

From `e_factor` onward they are the same controller,
[`AdaptiveChannels`](pipeline/returns/adaptive_channels.py), with three channels off one state:

1. **Return** — an integral adaptation law with projection bounds, smoothed by a first-order
   low-pass filter: `sigma_hat_t = clip(sigma_hat_{t-1} - Gamma e_factor_t, +/- sigma_max)`,
   `c_t = alpha c_{t-1} + (1 - alpha) sigma_hat_t`. The caller adds `L_primary @ c_t` to the inner
   mu. `alpha` is the bandwidth knob; stability wants `Gamma * (1 - alpha)` below roughly 0.1.
2. **Covariance** — an EMA of the error outer product is estimation risk, so it inflates the factor
   covariance and its asset-space image inflates the idiosyncratic variances: `F += scale * Sigma_e`,
   `D += diag(L scale Sigma_e L')`, with `L` the alpha basis's loadings. Emitted as `F_correction` /
   `D_correction` when the alpha basis *is* the risk model's factor space. When it is not, the same
   statement cannot be added to `F`, so it travels as `Sigma_correction` — the rank-K asset-space
   term `L C L'`, which the loop stacks into `(B, F)`. Either way the total added to Sigma is
   `L C L' + diag(L C L')`.
3. **Risk aversion** — current error energy against its own EMA baseline:
   `ra_multiplier = clip((||e_factor||^2 / baseline)^ra_sensitivity, ra_floor, ra_cap)`, so risk
   aversion rises exactly when the model has started getting things wrong.

All three switch on only after `burn_in` steps (and, for `l1_adaptive`, once the reference model is
fitted).

#### Carrying state across a changing cross-section

These are the only alpha estimators that remember anything from one rebalance to the next, and the
things they remember are indexed by objects that come and go. `select_window` re-picks the active
sub-universe at every step from point-in-time index membership and data coverage, and the factor
model is refitted on that window. So both kinds of state are keyed by **name**, never by position,
and are aligned once at the top of a step:

- **Per-asset**, by ticker. `adaptive_filter` keeps last step's mu as a `pd.Series` and reindexes it
  onto the current universe. A name that has left the index is forgotten; a name that has just
  joined has no forecast to be scored and contributes no error term until it has been through one
  step (rather than being handed a fabricated mu of zero, which would show up as a real error).
- **Per-factor**, by factor name — `AdaptiveChannels.start`, on
  [`AlphaBasis.primary_factor_names()`](pipeline/returns/basis.py). A fixed-K model such as PCA
  never moves, but the characteristic model's columns follow the cross-section: a sub-industry below
  `industry_min_members` at this date is simply not there. A surviving factor keeps its adaptation
  state, a new one starts at zero with zero error covariance. A basis taken from a `CovEstimate` has
  no names to offer — the estimate does not carry them, and a rotation into the eigenframe would
  have invalidated them anyway — so its columns are labelled by position, which is the identity they
  always had.

When nothing moves, both alignments are exact no-ops and change no number. Holding the per-asset
state positionally is what used to raise `operands could not be broadcast together with shapes
(329,) (330,)` at the first membership change, which kept `adaptive_filter` out of the re-selection
sweep until 2026-09-21.

*Historical (pre-rework spec)*: the `l1_adaptive` configuration recorded in
[`docs/l1_adaptive_math.md`](docs/l1_adaptive_math.md) — plain Lasso 0.01, `alpha=0.95`, `Gamma=0.1`,
all three channels on, RA=18, inner `robust_dual_kalman` (daily) — reported Sharpe 0.937 and max
drawdown -38.36%, against 0.833 / -46.32% for the same inner estimator with no controller.

### Macro Kalman

A single Kalman filter on factor returns with the macro state as an exogenous input
([`macro_kalman.py`](pipeline/returns/macro_kalman.py)):

```
State:    mu_{f,t+1} = a * mu_{f,t} + Phi @ z_t + eta_t
Observed: f_t        = mu_{f,t} + eps_t
```

`z_t` is the standardized FRED macro state, `Phi` is a Lasso (or elastic-net) regression from macro
space to factor space, and `a` is the AR(1) persistence — `fit_a: true` estimates it jointly with
`Phi` per factor, and empirically it comes out near zero, which is to say weekly factor returns carry
no persistence and the macro term does the forecasting. `Phi` is fit on the *lagged* relation
(`f_{t+1} ~ z_t`); fitting it contemporaneously makes the state echo current returns instead of
predicting. `phi_window` and `phi_decay` restrict the fit to a short exponentially weighted window,
which is what keeps the cross-sectional ranking from freezing. `refit_freq` controls how often it is
refit. Full description in [`docs/macro_kalman_math.md`](docs/macro_kalman_math.md).

*Historical (pre-rework spec)*: the configuration `phi_window=26`, `phi_decay=0.03`, `refit_freq=4`,
`fit_a=true`, daily frequency, RA=2 on the dynamic universe reported Sharpe 0.863 against 0.810 for
the equal-weight benchmark; the same estimator with a full-window `Phi` reported 0.529. Numbers from
[`docs/macro_kalman_math.md`](docs/macro_kalman_math.md).

### Factor premia in the risk model's own basis

Everything above forecasts *timing*: what will this factor do next week. `factor_premia`
([`factor_premia.py`](pipeline/returns/factor_premia.py)) forecasts a **level** instead, and does it
in the columns the risk model actually prices:

```
mu = horizon_weeks * X_T @ pi_hat
```

`X_T` is the characteristic exposure matrix at the window end, and `pi_hat` is one shrunk long-run
premium per named factor. With `frame` off a composed characteristic estimate has `B = [X_T | L]` —
window-end exposures, then the residual-PCA loadings — so `basis.loadings @ mu_factor` with the
residual entries zeroed *is* `X_T pi`, exactly. That is the point: the pre-rework family forecast
ten PCA factors refitted every window in a space the risk model does not use, so most of what it bet
on the risk model was charging full specific risk for.

The premium per factor `k` is the textbook normal-normal posterior (Jorion 1986) over the factor's
own live history, which an expanding store
([`factor_history.py`](pipeline/returns/factor_history.py)) accumulates across walk-forward steps:

```
m_k    = mean(H_k)                      se_k^2 = var(H_k, ddof=1) / n_k
w_k    = tau_g^2 / (tau_g^2 + se_k^2)   pi_k   = w_k m_k + (1 - w_k) pi0_k
```

`pi0` and `tau` are set per group — `market`, `sector`, `style`, `industry` — by `prior`
(`zero` or `literature`) and `tau`, and a `tau` entry under a single factor's own *name* beats its
group's, which is how `tau: {reversal: 0}` pins one style. Units: a premium is a location parameter,
so an annualised parameter is divided by **52**, not by `sqrt(52)`. A style with weekly SD 0.5% and
`tau_style = 2%/yr` gets `w = 0.38` at `n = 104` and `w = 0.64` at `n = 300`; nine years of weekly
data is not much evidence about a mean, and the arithmetic says so.

Four things that are easy to get wrong here:

* **The market column is excluded by default.** It is 1 for every stock, so its premium is a
  constant added to every `mu`, and every champion constraint set carries `sum(w) = 1` — which makes
  that constant move exactly nothing. The cross-sectional market bet survives through the
  orthogonalised `beta` style. `include_market: true` restores it for a constraint set that does not
  sum to one; either way the premium is estimated and reported in `meta["premia"]`.
* **The residual PCs carry no premium.** They sit *inside* `K_primary` for the characteristic model,
  so the boundary is a fact about names, not positions — which is why `CovEstimate` carries
  `factor_names` at all. A residual PC is refitted on each window's residuals and is not the same
  object from one window to the next, so there is nothing to average.
* **Sector and sub-industry premia are relative.** The panel's identification restrictions make the
  sectors sum to zero inside the market and the sub-industries inside their sector, so those premia
  are contrasts, not returns. With `prior: zero` and `tau 1%/yr` most shrink to nearly nothing, and
  the per-factor `w` in `meta["premia"]` says so rather than leaving it assumed.
* **The usual factor-accuracy table is the wrong yardstick.** It correlates `f_hat_t` against
  `f_real_t` through time; a shrunk premium barely moves through time, so that correlation is ~0/0
  by construction. The measurements that apply are the asset-level IC and `premium_accuracy` (see
  *Alpha-signal diagnostics*), which compare levels.

The basis must be a named, window-independent one — `returns.basis: null`, a characteristic
covariance, `frame.enabled: false`. On a PCA or eigenframe basis the estimator raises at the first
factor name, and names the three settings, rather than averaging quantities that mean a different
thing every window. The premium store checks every overlapping week between consecutive windows for
exactly that reason. `specs/alpha_stageA.yaml` is the pre-registered protocol.

One limitation on the record: the warmup weeks before the first training window are never shown to
the store, so a premium's first estimate rests on 104 weeks rather than on everything the panel
holds. A pre-seed hook can come later.

**Every Stage A number read before 2026-09-21 was a reading of the exposure-timing bug, not of the
premia.** The history this estimator averages is the *realized factor returns* of the weekly
cross-sectional regression, and under `exposure_timing: contemporaneous` `reversal`'s realized
return is an identity worth +75% a year (see
[exposure timing](#exposure-timing-exposure_timing-2026-09-21)). `FPz GE1.25 RA3`'s shrunk premium
on `reversal` at the last rebalance was **+54.4%/yr**, against a realized `-0.08%/wk` with a
Newey-West t of -3.1 — the model was buying, hard, the one factor whose sign it had backwards.
The protocol was re-read under `lagged` over all 26 rows (2026-09-21, after the exponent refit
left the defaults unchanged), and the source-level answer inverts:

| on the selection window | contemporaneous | lagged |
| --- | --- | --- |
| Cross-factor Corr (premium levels) | **-0.109 ± 0.042** | **+0.445 ± 0.062** |
| Timing IR (its Newey-West t) | -0.80 (-2.34) | +0.72 (+2.08) at h = 1, +0.34 (+1.04) at h = 2 |
| asset-level IC at h = 2 (t) | -0.011 (-1.91, full sample) | +0.011 (+1.65, selection) |
| IC t in the two selection halves | -2.93 / -1.29 | **0.28 / 1.88** |
| transfer coefficient | 0.312 | 0.437 |
| `reversal` premium at the last date | +54.4%/yr | -1.59%/yr |
| `mu_std / ra_term_scale` | 2.50 | 0.091 |

The `mu` scale is the new binding constraint and the honest summary of what is left: with the fake
premium gone, `mu` is about a tenth of the risk term at RA 3, so the book is a minimum-variance
book with a tilt. **The pre-registered bar is not cleared** — it wants IC t > 2 in *both* halves of
the selection window and gets 0.28 / 1.88, with Timing t 1.04 at the holding horizon — so by the
protocol's own "stop at the first failure" everything below it is context rather than a result.

Three things the full grid adds. **The horizon is not the fix.** `horizon_weeks: 13` does what it
was expected to do to the scale — `mu_std / ra_term_scale` 0.09 -> **0.68** (`FPz`) and **1.57**
(`FPl`) — and makes the result *worse* on every reading: IC t by half -0.22 / 0.88, selection
Sharpe 0.867 -> 0.581, IR against the minimum-variance floor 0.385 -> -0.001. Scaling a premium up
does not create one. **Zero priors beat literature priors everywhere**: `FPz` is above `FPl` in all
nine cells of the 3 x 3 (selection IR vs floor 0.385 against 0.100 at the primary gross/RA, 0.454
against 0.315 at the best), which is what the honest-null argument for `FPz` predicted. And
**the portfolio bar, recomputed on this run, is cleared while the source bar is not**: equal
weight's IR against the tradable-minvar floor is **0.155** here (not the 0.364 the pre-flip run
gave — the floor itself moved with the timing fix), and every `FPz` cell but the `LO` and `h13` ones
is above it, the primary cell at 0.385 and the best at 0.454 (`FPz GE1.5 RA5`). A portfolio number
above a floor with no measurable source is what the whole Stage A apparatus exists to catch, so it
is read as context and not as a pass.

The holdout, read once: the primary cell is **Sharpe 0.585, IR against the floor -0.073**, and the
`h13` rows are the only `FP` rows positive there (+0.70 / +0.63) on a sample the selection window
says nothing good about. See TODO.

### Conditional premia: the Stage A premia given a state (Stage B)

`conditional_premia` ([`conditional_premia.py`](pipeline/returns/conditional_premia.py)) is a
subclass of `factor_premia` that asks whether the premium is the same number in every state. Per
named factor,

```
f_{k,s+1} - pi_k = beta_k' z_s + e          mu_{k,t} = pi_k + beta_k' z_t
beta_k = (Z'Z + lam * 52 * I)^{-1} Z' y_k    (ridge, no intercept: the level is Stage A's pi_k)
```

`z` is standardised, built from `macro.loc[:date]` resampled `W-FRI` and forward-filled exactly as
`macro_kalman` does: `vix_ratio = log(VIX / trailing 104-week median)` (the `vix_ratio` convention,
logged so double and half are symmetric) plus the **13-week changes** of `term_spread_10y2y`,
`hy_oas` and `treasury_10y` (levels are not stationary over 2010-2026). `state_cols` names them;
`vix_ratio` is the one pseudo-column. Standardisation is over the expanding history `<= date`,
recomputed at each refit (every `refit_freq` = 13 steps) and held with the coefficients, so
`beta' z_t` is always in one set of units. Pairs are read off the premium store's own weekly
clock, so all targets are `<= date`.

**`lam` is in years of prior evidence that `beta = 0`.** With standardised columns `Z'Z ~ T I`, so
each coefficient is shrunk by `T / (T + 52 lam)`: at the ~500 pairs the selection window ends on,
`lam = 3, 10, 30` keep 0.76, 0.49, 0.24 of the OLS tilt, and `lam: .inf` is Stage A bit for bit
(returned as an exact zero, and tested as such). Below `min_pairs` (104) a factor keeps its Stage A
premium.

`conditioning: regime` is a different model rather than a setting: each factor's premium on calm
weeks (VIX ratio <= 1) and on stress weeks, each shrunk toward the pooled `pi_k` with Stage A's
normal-normal weight on `n` = weeks in that state, today's ratio picking which is applied. It is a
step function with no slope inside either half — it can say "momentum stops working above the
median", which no linear term can — at the cost of half the sample behind each number.

Stage A's `estimate` gained one hook for this, `condition(pi, ...)`, the identity there; the market
column is zeroed *after* it, so no conditioning can put the `sum(w) = 1` constant back.

**The read-out** (`specs/alpha_stageB.yaml`, 2026-09-23; bar pre-registered and unchanged from
Stage A; selection window 2014-2023-03, primary cell `CPz lam10 GE1.25 RA3`). The mu, and so every
source-level number, is the same at the three portfolio cells of a given estimator; only TC and the
portfolio differ.

| selection window | FPz (Stage A) | CPz lam30 | CPz lam10 | CPz lam3 | CP regime | CPz vix-only |
| --- | --- | --- | --- | --- | --- | --- |
| `mu_std / ra_term_scale` | 0.088 | 0.110 | 0.155 | 0.245 | 0.131 | 0.110 |
| IC t, h = 2 (halves) | 1.65 (0.28 / 1.88) | 1.53 (0.56 / 1.46) | 0.99 (0.19 / 1.05) | 0.53 (0.02 / 0.62) | 0.20 (0.71 / -0.17) | 2.28 (0.83 / 2.27) |
| IC t, h = 1 (halves) | 3.10 (1.55 / 2.70) | 2.46 (2.31 / 1.49) | 1.67 (1.87 / 0.82) | 0.83 (1.53 / 0.06) | 1.47 (1.14 / 1.04) | 3.15 (2.14 / 2.35) |
| Cross-factor Corr, h = 1 | 0.45 +/- 0.07 | 0.43 +/- 0.12 | 0.35 +/- 0.16 | 0.26 +/- 0.17 | 0.47 +/- 0.08 | 0.50 +/- 0.12 |
| Timing t, h = 1 / h = 2 | 2.08 / 1.04 | 0.98 / 1.43 | 0.69 / 1.26 | 0.46 / 1.12 | 1.35 / 0.25 | 0.39 / 1.74 |
| factor-forecast corr (time series, +/- SE) | -0.033 +/- 0.017 | +0.010 +/- 0.012 | +0.013 +/- 0.013 | +0.015 +/- 0.013 | -0.027 +/- 0.020 | -0.022 +/- 0.013 |
| IR vs `LO minvar tradable`, GE1.25 RA3 | 0.385 | 0.441 | 0.191 | 0.089 | -0.057 | 0.370 |

**No row clears the bar** (IC t > 2 in both selection halves at the h = 2 holding horizon *and*
Timing t > 2); none clears it at h = 1 either — `vix-only` passes the IC halves there (2.14 / 2.35)
and fails Timing (0.39), Stage A passes Timing (2.08) and fails a half (1.55). What the grid says:

* **Conditioning subtracts signal, monotonically in how much of it is allowed.** Every source number
  falls as `lam` falls — h = 1 IC t 3.10 (`lam = inf`) -> 2.46 -> 1.67 -> 0.83 (`lam = 3`), Timing
  t 2.08 -> 0.98 -> 0.69 -> 0.46 — and the one measurement a moving forecast newly makes possible,
  the time-series factor-forecast correlation, is within about one SE of zero at every `lam`. At
  `lam = 10` the average style tilt (1.3 bp/week) is as large as the average style premium it tilts
  (1.25 bp), so the state doubles the forecast's variance and adds nothing it can be scored on.
  `mu` gets bigger (0.09 -> 0.16 of the risk term) and worse.
* **Where the coefficients went**: the biggest `beta` norms are on the market (16 bp/week per SD at
  `lam = 10`, mostly `hy_oas` and `vix_ratio` — inert, the market column is excluded), then
  `sector_Energy` (term spread -, HY OAS +, 10-year +), Utilities (10-year +) and a handful of
  sub-industries. The styles get small ones (norm 1.3-5.6 bp; `beta` loads on `hy_oas` +4.3 bp,
  `momentum` and `volatility` on `vix_ratio` +1.4 bp) — of the order of one OLS standard error. The
  best single time-series correlations (the banks and `sector_Financials`, +0.16 +/- 0.07-0.10) are
  the two-SE tail of ~50 factors, not a finding.
* **The regime variant differs in kind, not degree.** The ridge rows lose signal smoothly and keep
  the premium ranking (cross-factor corr roughly intact); the regime split keeps the ranking too
  (0.47 +/- 0.08) but its IC is gone by h = 2 (0.20, halves 0.71 / -0.17, negative from h = 4),
  and it is the worst portfolio at every cell (IR vs floor -0.06 / -0.13 / -0.25). 57% of selection
  rebalances were "stress"; each state premium stands on ~280 weeks.
* **`vix-only` is the one row not worse than Stage A** — IC t 2.28 at h = 2, 3.15 at h = 1, and a
  decay that stays near t = 2 out to h = 8 where Stage A's falls to ~1 — but its Timing t fails at
  both horizons, its factor correlation is negative, its style tilt is half Stage A's premium, and it
  is one of nine signals in this file. It is the candidate the grid leaves, not a pass.

The portfolio reading is context only, since the source bar failed first. EW's IR against the floor
on this run is **0.155**; above it at the selection window are `CPz lam30` at all three cells
(0.548 at GE1.5 RA5, 0.441 at the primary gross/RA, 0.249 LO), `FPz` 0.385, `vix-only` 0.370,
`CPz lam10` at GE1.5 RA5 0.330 and at the primary cell 0.191; `lam3`, `h13` (0.025) and every
`regime` row are below it. `lam30` beating `FPz` in the portfolio while losing to it at the source
is the same pattern Stage A warned about. **The holdout, read once:** primary cell Sharpe 0.781, IR
vs floor +0.354 (`FPz` -0.073, EW +0.562, deployed +0.817); the `lam30` rows 0.27-0.39; regime
negative. Not re-run on it.

**The probe** (`PROBE CPz lam10 GE1.25 RA3 weekly`, `rebalance_freq: 1`, not ranked): TC rises
0.47 -> 0.54, but the h = 1 IC t *falls* to 1.10 (the weekly clock also refits every 13 *weeks* and
scores different dates), selection IR vs floor 0.144 against the biweekly row's 0.191. Turnover per
rebalance is unchanged at the 0.30 cap (29.4%), so annual one-way turnover roughly doubles (~15x vs
~8x); the backtest's returns are gross (`tc_penalty` 0), so at 5 bp one-way that is a further
~40 bp/yr the table does not charge. A weekly rebalance does not rescue this signal. The natural
probe — weekly `FPz`, whose h = 1 reading is the stronger one — was not in this pre-registration.

### The VIX tilt: two pre-registered hypotheses (2026-09-23)

Stage B left one candidate — `vix-only`, the Stage A premia conditioned on the VIX ratio alone — and
the user's call was to give it one honest test. `specs/alpha_vix_tilt.yaml` pre-registers it as
`VIXtilt GE1.25 RA3` (exactly Stage B's `CPz lam10 vix-only GE1.25 RA3`, bit for bit: same `mu`,
same returns). Alongside it, since 2026-09-23, `FPz GE1.25 RA3` — Stage A's plain, unconditioned
premia, previously carried here only as context — is pre-registered as a second hypothesis of its
own, so both accrue on the same new weeks and are logged side by side. `LO minvar tradable` and EW
remain context, not hypotheses. The header states the rule for each row, and what has already been
seen for each: `VIXtilt` **was the best of nine Stage B signals**, and its holdout was looked at
once in Stage B's read; `FPz` **was Stage A's one pre-specified primary cell**, not chosen from
competitors, but it was also the shared base every one of those nine Stage B variants (`VIXtilt`
included) was built from, and its own holdout was looked at once in Stage A's read. No window of
either can confirm its hypothesis.

**The corrected bar, per row.** A t of 2 is the right 5% test for a signal tested on its own
pre-specification — `FPz`'s case: **|t| > 1.96** (`alpha_diagnostics.multiple_comparison_bar(1)`).
`VIXtilt` was picked as the best of nine, and testing the best of nine at 5% is a false pass more
than a third of the time, so its bar is Bonferroni at `n = 9`: two-sided `0.05 / 9`, **|t| > 2.77**
(Šidák's 2.766 is the alternative, not used because it needs an assumption about how nine variants
of one estimator depend on each other). `FPz` carries 2.77 alongside its own 1.96 as the
conservative reading, since it was the shared base of those nine variants without itself being
chosen as the best of them; both bars are logged for it. `scripts/alpha_signal.py` prints each row's
own bar beside its t when the spec's `standing_test.n_signals` is a per-hypothesis mapping (as here),
a single number applying to every row, or via `--n-signals n`.

The row as it stands, with the bar applied (selection 2014-01 to 2023-03; `*` = clears 2.77):

| | `VIXtilt` | `FPz` (Stage A) |
| --- | --- | --- |
| IC t, h = 1: selection (halves) | **3.15\*** (2.14 / 2.35) | 3.10\* (1.55 / 2.70) |
| IC t, h = 2: selection (halves) | 2.28 (0.83 / 2.27) | 1.65 (0.28 / 1.88) |
| Cross-factor Corr, h = 1 | 0.50 +/- 0.12 | 0.45 +/- 0.07 |
| Timing IR (t), h = 1 / h = 2 | 0.13 (0.39) / 0.62 (1.74) | 0.72 (2.08) / 0.34 (1.04) |
| factor-forecast corr (time series), h = 1 | -0.022 +/- 0.013 | -0.033 +/- 0.017 |
| TC | 0.43 | 0.44 |
| `mu_std / ra_term_scale` | 0.110 | 0.089 |
| IR vs `LO minvar tradable` (EW's bar 0.155) | 0.370 | 0.385 |
| IR vs SPY | 0.227 | 0.148 |
| **holdout, seen once:** IC t h = 1 / h = 2 | 0.35 / 0.48 | 0.06 / 1.36 |
| **holdout, seen once:** IR vs floor / vs SPY | 0.383 / -0.556 (EW 0.562) | -0.073 / -1.037 |

Only the pooled h = 1 IC clears 2.77 for `VIXtilt`; `FPz`'s clears both its own bar (1.96) and the
conservative one (2.77) — but no half, no h = 2 number and no Timing t clears either row's bar. On
the holdout the IC is gone for both (t 0.35 / 0.06) and both books are below EW against the floor.
So the evidence today is: a cross-sectional ranking at one week that was real in-sample for the
*level* already, a conditioning term that has never been scored on data it did not help choose, and
a holdout that does not help either row — which is exactly what the standing test below now tracks
for both.

**Is the tilt what it claims to be?** (Context, *not* part of the hypothesis; selection window,
weekly returns bucketed by the VIX ratio at the rebalance they were held on, the `alpha_diagnostics`
quintiles.) The forecast moves the way the construction says it should — relative to `FPz`, the
style forecasts in `Q5 (stress)` against `Q1 (calm)` are momentum +1.2 / -0.5 bp/week, reversal
-1.2 / +0.6, volatility +0.7 / -0.3 — but **the biggest thing it times is `beta`**: +3.2 bp/week in
stress against -1.6 in calm. The book follows: `X_T'w` on momentum goes from -0.44 (calm) to -0.02
(stress) where `FPz`'s goes -0.45 to -0.35; on `beta` from -0.56 to -0.13 where `FPz`'s goes -0.12
to -0.58; reversal's gap to `FPz` narrows from +0.32 to +0.09 (the level itself rises in stress in
both books). Exposure timing does not flatter it against SPY: IR vs SPY / vs the floor is
0.41 / 0.48 in Q5 and -0.30 / +0.28 in the top decile — lower against SPY, not higher. The tilt's
own IR against `FPz` by bucket is 0.81, -0.87, -0.58, 0.04, 0.28 from calm to stress (0.11
overall): no monotone pattern, which is what a one-column conditioning term on ~48 rebalances a
bucket looks like when it is mostly noise.

#### Standing test

The only evidence that can move either hypothesis is data dated after 2026-09-23.
`scripts/standing_eval.py` accrues it, for both rows, on the same run:

```bash
python scripts/standing_eval.py specs/alpha_vix_tilt.yaml                 # weekly, e.g. Saturdays
python scripts/standing_eval.py specs/alpha_vix_tilt.yaml --update-data   # fetch inside the 7-day gate
python scripts/standing_eval.py specs/alpha_vix_tilt.yaml --no-run        # re-read what is on disk
```

Each run updates the data when it is older than the runner's 7-day gate (always, with
`--update-data`), re-runs the spec when the data now reaches past the saved backtests, and scores
**every hypothesis in `standing_test.hypotheses`** on **rebalances dated on or after `--since`**
(default, and earliest allowed: `standing_test.registered`) and the weeks held on their weights: IC
at h = 1 and h = 2 with Newey-West t, the Timing IR, and cumulative active return against the floor
and SPY. One row per hypothesis per run is appended to
`output/backtest_compare/alpha_vix_tilt/standing_eval.csv` (`date, hypothesis, data_end, since,
n_new_rebalances, n_new_weeks, IC1, t1, IC2, t2, TimingIR, active_vs_floor, active_vs_spy, bar,
bar_conservative`), so every reading ever taken is on file, and which row it belongs to is explicit
rather than inferred from run order. `bar` is that hypothesis's own Bonferroni bar (2.77 for
`VIXtilt`, 1.96 for `FPz`); `bar_conservative` is the extra 2.77 reading carried for `FPz` alone,
blank for `VIXtilt`. The selection and holdout numbers for each row are printed from the spec's
`standing_test.frozen` block (now keyed by hypothesis name), labelled already seen — read, never
recomputed, so no run can re-score history as new. (The runner's own holdout table now also
contains the new weeks; it is not the test.) A spec with one hypothesis still works: `hypothesis`
(scalar), a flat `frozen` dict and a scalar `n_signals` are read exactly as before.

**What counts as confirmation**, fixed in the spec before any new week exists, applied to each
hypothesis independently against its own bar: on **at least 52 new weeks**, IC t at h = 1 **above
that bar** (2.77 for `VIXtilt`, 1.96 for `FPz`), **and** cumulative active return against
`LO minvar tradable` **positive**. Both, for a given row, not either. 52 weeks is a floor for
reading the test, not a stopping rule; a failure retires that hypothesis, and the test is not
re-specified to rescue it — the other hypothesis keeps accruing on its own bar regardless. For
scale: if the selection-window effect were exactly real (`VIXtilt` t 3.15 on 241 rebalances, so t
grows as `0.20 sqrt(n)`), 52 weeks — 26 biweekly rebalances — would be expected to show a t of about
**1.0**, and reaching 2.77 would take about **190 rebalances, seven years**; `FPz`'s lower bar
(1.96, off its own t 3.10) would be reached sooner, but still not inside a year. A year of new data
can show the sign going the wrong way for either row; it is unlikely to confirm the effect. The
honest expectation is several years of accrual, with the 52-week reading a check that nothing has
gone the wrong way.

### Stage C: six fundamental premia, pre-registered (2026-09-24)

Stages A and B priced the risk model's own columns, every one of which is a function of the return
panel. Stage C asks the Stage A question — *is there a detectable expected return here at all?* —
of six accounting characteristics from the 10-K, the anomalies with the longest out-of-sample
record in the literature. `specs/alpha_fundamentals.yaml` fixed the candidate set, the expected
signs, the bar and the reading order before anything was run:

| # | style | definition (see [Data](#data)) | expected premium |
| --- | --- | --- | --- |
| 1 | `profitability` | operating income / book equity | + (Novy-Marx 2013; FF 2015) |
| 2 | `investment` | log asset growth | − (Hou-Xue-Zhang 2015; FF 2015) |
| 3 | `accruals` | (net income − operating cash flow) / assets | − (Sloan 1996) |
| 4 | `earnings_yield` | net income / market cap | + |
| 5 | `payout` | (dividends + buybacks) / market cap | + (Boudoukh et al. 2007) |
| 6 | `leverage` | long-term debt / assets | none — a risk exposure |

**The bar.** Six signals scored together, so Bonferroni at `n = 6`: **|t| > 2.64**
(`multiple_comparison_bar(6)` = 2.638). A row passes the source level only with IC t > 2.64 at the
holding horizon (h = 2) in **both** selection halves **and** Timing IR t > 2.64; a single premium
"exists at the source" if its realized selection-window mean clears 2.64 with the expected sign.

**The rows.** `FPfund` = Stage A's `factor_premia` (zero prior, market excluded, h = 1) on a
characteristic model with eleven styles — the five defaults plus the six, so both the risk model
and the alpha basis carry them — at GE1.25 RA3 (primary), GE1.5 RA5 and LO RA3. `FPfund-only` pins
every premium but the six to zero (`tau` 0 for the five default styles, the sectors and the
sub-industries), so its `mu` *is* the six; `FPfund-only h13` is the same at thirteen weeks, since
these exposures move once a year. `FPz GE1.25 RA3` is Stage A verbatim, and reproduces its frozen
record exactly (IC h = 1 t 3.10, halves 1.55 / 2.70; Timing t 2.08; IR vs floor 0.385).

**1. Coverage, premia and calibration.** Coverage of constituent-weeks from 2012: `investment`
82%, `profitability` 76%, `payout` 68%, `earnings_yield` 67%, `accruals` 65%, `leverage` 59%. The
shrunk premia at the last date (2026-09-18; 766 weeks of factor returns from 2012-01; `tau_style`
2%/yr, so `w` ≈ 0.97 and the premium is essentially the sample mean):

| | m (bp/wk) | se | t | w | pi (%/yr) | sign vs expected |
| --- | --- | --- | --- | --- | --- | --- |
| `profitability` | +0.87 | 0.55 | 1.59 | 0.98 | +0.45 | right |
| `investment` | −0.86 | 0.69 | −1.25 | 0.97 | −0.43 | right |
| `accruals` | −0.12 | 0.64 | −0.19 | 0.97 | −0.06 | right |
| `earnings_yield` | +0.35 | 0.80 | 0.44 | 0.96 | +0.18 | right |
| `payout` | +1.27 | 0.63 | 2.00 | 0.97 | +0.64 | right |
| `leverage` | −0.09 | 0.63 | −0.14 | 0.97 | −0.05 | (none) |

Every sign is the literature's; not one t clears even 2, and the magnitudes are a quarter to a
half per cent a year per standard deviation of exposure. The six factor returns are nearly
uncorrelated with each other and with the defaults (largest |corr| 0.26, earnings yield with
profitability; 0.22 with volatility and momentum).

The risk model with the six added is **not** broken, and is if anything slightly better on the
like-for-like book: `LO minvar tradable` Vol Bias 0.918 → 0.925 and QLIKE 1.571 → **1.492** with
the eleven-style model; `Factor Bias Max` 1.717 → 1.663, median 1.028 → 1.018; `% Out [0.8,
1.25]` unchanged at 24.3. On the alpha books `FPfund GE1.25 RA3` has Vol Bias 0.894 / QLIKE 1.487
against `FPz`'s 0.908 / 1.528. Residual structure (`scripts/residual_structure.py --every 4`,
champion calendar, default vs eleven styles): the six take a little off the residual and nothing
more — top residual eigenvalue 0.040 → 0.038 of N, `resid_full / pred_diag` 1.372 → 1.344 on the
minvar book and 2.638 → 2.551 on the alpha book, `resid_u / pred_diag` 1.292 → 1.279 and
1.215 → 1.194. `scripts/residual_clusters.py --stage1-only --every 4`: the same 21 baskets flag with and
without the six (every one of them a quintile of a *default* style, three REIT/hotel
sub-industries, and the low-residual-variance corner), each with a slightly smaller excess (e.g.
`beta_q1` 1.46 → 1.41); none of the 30 new quintile baskets of the six flags; the residual
co-movement ratio of the deployed weights goes 1.200 → 1.171 (minvar) and 1.926 → 1.876 (alpha).
The six do not name any of the residual structure that was already there.

**2. Source level, selection window (2014-01 → 2023-03).** Per-factor `premium_accuracy` at h = 1
(the forecast is the shrunk premium applied at each rebalance, the realization the factor's next
week; bp/week):

| | Forecast | Realized | NW t | forecast and realized agree |
| --- | --- | --- | --- | --- |
| `profitability` | +0.56 | +1.68 | 1.67 | yes |
| `investment` | −1.12 | −0.14 | −0.11 | yes |
| `accruals` | −0.79 | −1.50 | −1.46 | yes |
| `earnings_yield` | −0.08 | +0.16 | 0.11 | no (realized has the expected sign) |
| `payout` | +1.12 | +0.98 | 0.85 | yes |
| `leverage` | +0.08 | −0.88 | −0.70 | no |

No factor clears 2.64 (nor 1.96). The rows (IC t by selection half; `*` = clears 2.64):

| | IC t h=1 (H1 / H2) | IC t h=2 (H1 / H2) | IC t h=4 / 8 / 13 | Timing IR (t) h=1 / h=2 | cross-factor corr | ts corr | TC | bar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FPfund` (all three cells) | 3.05\* (1.48 / 2.69\*) | 1.40 (−0.04 / 1.79) | 0.76 / 0.59 / 0.43 | 0.75 (2.15) / 0.37 (1.11) | 0.43 ± 0.07 | −0.040 ± 0.016 | 0.51 / 0.52 / 0.46 | fail |
| `FPfund-only` (h1 and h13) | −0.14 (−0.18 / −0.00) | −0.06 (−0.23 / 0.14) | 0.09 / −0.11 / 0.04 | 0.09 (0.28) / −0.09 (−0.26) | 0.68 ± 0.32 | −0.081 ± 0.023 | 0.64 / 0.68 | fail |
| `FPz` (Stage A) | 3.10\* (1.55 / 2.70\*) | 1.65 (0.28 / 1.88) | 1.07 / 1.08 / 0.87 | 0.72 (2.08) / 0.34 (1.04) | 0.45 ± 0.07 | −0.033 ± 0.017 | 0.44 | fail |
| deployed | −0.09 (0.29 / −0.31) | 0.14 (1.24 / −0.76) | −0.44 / 0.76 / 0.83 | — | — | — | 0.37 | fail |

(The three `FPfund` cells share one `mu` and so one IC; `ts corr` is the factor-forecast
time-series correlation, which a static premium makes ~0 by construction.) **No row passes.** The
six-only forecast has **no cross-sectional ranking power at any horizon** — IC ≈ 0 at h = 1
through 13, in both halves. Added to Stage A's premia they subtract slightly (IC h = 2 t 1.65 →
1.40).

**3. Portfolio level, selection window**, IR against `LO minvar tradable` (EW's bar on this run:
**0.155**): `FPfund GE1.25 RA3` 0.310, `FPfund GE1.5 RA5` 0.371, `FPfund LO RA3` 0.147,
`FPfund-only GE1.25 RA3` −0.036, `FPfund-only h13` 0.002, `FPz` 0.385, deployed 0.290,
`LS minvar GE1.25` −0.168, `LO minvar tradable (fund risk)` −0.446. The `FPfund` long-short rows
clear EW, but by less than `FPz` without the six; the rows whose `mu` is the six alone do not.

**4. Holdout (2023-04 → 2026-09), read once.** IR vs floor / vs SPY: `FPfund GE1.25` 0.246 /
−0.792, `FPfund GE1.5 RA5` 0.275 / −0.770, `FPfund LO` −0.002 / −1.061, `FPfund-only` 0.545 /
−0.738, `FPfund-only h13` 0.489 / −0.689, `FPz` −0.073 / −1.037; EW 0.562 / −0.807, deployed
0.817. IC t h = 1 / h = 2: `FPfund` 0.30 / 1.53, `FPfund-only` 0.60 / 0.91. Nothing in the
holdout clears EW against the floor, and nothing is re-run because of it.

**The read.** In this universe, at the source, **no fundamental premium is detectable**: every
last-date premium has the literature's sign, and every magnitude is a fraction of
its standard error (the best, `payout` and `profitability`, sit at t ≈ 1.6-2.0 on the full weekly
history and below 1.7 on the selection window, against a bar of 2.64). The six-only forecast ranks
nothing at one week or at a quarter. For S&P 500 names over 2012-2026 that is a plausible outcome — these
premia were documented on broader, smaller-cap samples over earlier decades — but it is now
measured here rather than assumed. Adding the six to the **risk model** costs nothing and helps a little (QLIKE 1.571 → 1.492
on the tradable minvar book, a slightly smaller residual on both deployed books), which made them
candidates for the risk side rather than the alpha side; that separate comparison has since been
run and did not adopt them (see [*The six on the risk
side*](#the-six-on-the-risk-side-specsfund_risk_compareyaml-2026-09-24-not-adopted)). **Stage C is closed as a failure to clear its bar.**

### Daily vs weekly

`returns.frequency: daily` estimates mu on daily factor returns projected through the weekly factor
model, then scales the filtered state back up by 5. More responsive, noisier. `factor_premia`
accepts `frequency` and ignores it: a premium is a weekly mean of weekly factor returns and has no
daily form.

---

## Data

[`pipeline/data/`](pipeline/data/) collects everything into parquet under `output/data/`.

- **Constituents** — the current S&P 500 list is scraped from Wikipedia (ticker, name, GICS sector
  and sub-industry). Point-in-time membership comes from two public mirrors,
  hanshof/sp500_constituents (daily snapshots from 1996, resampled to Fridays) and
  riazarbi/sp500-scraper (monthly iShares IVV holdings from 2006), merged and cached for 30 days.
  `get_constituent_mask(date, ...)` finds the latest snapshot at or before a date; a snapshot older
  than 90 days warns.
- **Prices** — daily closes. `price_source: yfinance` (default, free, rate-limited, downloaded in
  small batches with retries) or `price_source: alpaca` (IEX daily bars back to about 2016, needs
  `ALPACA_API_KEY` + `ALPACA_SECRET_KEY`, or the `ALPACA_PAPER_*` / `ALPACA_LIVE_*` variants). When
  Alpaca cannot reach `start_date`, yfinance supplies the older history and `merge_price_sources`
  overlays Alpaca wherever it has a value.
- **Macro** — 35 FRED series (count them in `DataConfig.fred_series`): rates (10Y, 5Y, 2Y, 1Y, 30Y,
  3M, TIPS 10Y/5Y, Fed Funds), inflation (breakeven, 5y5y forward), curve spreads (10Y-2Y, 10Y-3M),
  credit (HY/IG/BBB/BB/CCC OAS), VIX, the Cboe implied-vol block (VXN on the Nasdaq-100, RVX on the
  Russell 2000, 3-month VIX, GVZ on gold; EVZ on EUR/USD belongs here but FRED discontinued it in
  2025-03), commodities (WTI, OVX, natural gas), FX (trade-weighted USD, JPY, EUR), funding and
  liquidity (SOFR, reverse repo, Fed balance sheet), activity (initial and continued jobless
  claims), and CPI. The implied-vol block is there for the *risk* side — per-factor VIX gammas and
  sector implied-vol regressors.
  What the alpha estimators read is a separate decision from what is downloaded:
  `macro_kalman` and `l1_adaptive` default to `DEFAULT_MACRO_COLS`
  ([`pipeline/returns/macro_cols.py`](pipeline/returns/macro_cols.py)), a pinned 30-column
  whitelist — the panel as it stood before the implied-vol block, minus monthly CPI. Columns
  outside it (the implied-vol series, CPI) are ignored by default, so a series added for the
  risk side cannot silently widen Phi and move every backtest. Older specs pin `macro_cols` to a
  shorter list for reproducibility.
- **Fundamentals** — SEC EDGAR, free and keyless, into `fundamentals.parquet` (long: `ticker`,
  `cik`, `name_at_time`, `filed`, `shares`, `book_equity`, the six annual columns below, `sic`,
  `valid_from`, `valid_to`).
  Four endpoints: `files/company_tickers.json`
  **and** `include/ticker.txt` for ticker -> CIK (both are current-listings-only and incomplete
  about different companies — over the 1005-name superset the JSON resolved 646 and the older
  tab-separated file 692, their union 721, so the module merges them), `companyfacts/CIK##########.json` for the XBRL facts, and
  `submissions/CIK##########.json` for the filer's SIC code. Two facts are kept —
  `dei:EntityCommonStockSharesOutstanding` (units `shares`) and `us-gaap:StockholdersEquity`
  (units `USD`, falling back to `...IncludingPortionAttributableToNoncontrollingInterest` where a
  filing carries only the wider tag). **Everything is keyed by the FILING date, never the period
  end**: a balance sheet dated 30 June is not knowledge anyone had on 30 June, and the
  point-in-time join downstream is "the latest filing on or before this Friday". EDGAR requires a
  contact `User-Agent`; the pipeline reads it from `SEC_USER_AGENT` and fails with the line to run
  if it is unset. Raw JSON is cached gzipped under `output/cache/edgar/` (company facts on a 7-day
  gate, submissions on 90 days), requests are throttled to SEC's 10/s, and a failed fetch falls
  back to the cache rather than dropping the company — the same hardening `macro.py` has.
  `data.fundamentals: false` skips the slice. It feeds the optional `size` / `value` styles, the
  six optional annual styles and the optional `factor_model.sector_fallback: sic`; **nothing in
  the default risk model reads it**.

  **The annual columns (2026-09-24).** Six more numbers per company, from the **10-K only**
  (`form == "10-K"` and `fp == "FY"`; 10-Qs and 10-K/A amendments are ignored), one per 10-K and
  keyed by that 10-K's filing date like everything else (`fundamentals.extract_annual_fundamentals`):
  `profitability` = `OperatingIncomeLoss` (else `NetIncomeLoss`) / book equity, NaN when equity
  <= 0; `investment` = `log(Assets_t / Assets_{t-1y})`, last year from the same 10-K's
  comparative balance sheet (restated, and public on the same day) or else the previous 10-K;
  `accruals` = (`NetIncomeLoss` - `NetCashProvidedByUsedInOperatingActivities`) / `Assets`;
  `leverage` = `LongTermDebt` (else `LongTermDebtNoncurrent`) / `Assets`; `net_income` and
  `payout_amount` = `PaymentsOfDividendsCommonStock` (else `PaymentsOfDividends`) +
  `PaymentsForRepurchaseOfCommonStock` in dollars (one leg missing counts as 0, both missing is NaN), which the market cap divides at the
  weekly date. USD only; a flow must span a fiscal year (340-390 days, so a three-month Q4 fact
  sharing the year-end is never picked); a ratio's numerator and denominator must be the same
  fiscal year; total assets below $10m are a unit error (`MIN_PLAUSIBLE_ASSETS`) and blank the
  three ratios they divide. The parquet regenerates from the cached company facts with no network;
  the pre-existing columns come back bit-identical, and 13 rows are new (10-Ks of a partnership,
  SUN, that files no share count). Coverage of the annual rows: 10,099 10-Ks over 682 tickers;
  `investment` is formed on 99.7% of them, `profitability` 92%, `payout` 90%, `net_income` 89%,
  `accruals` 79%, `leverage` 70%.

  **The dividend tag (fixed 2026-09-24, after Stage C was scored).** 174 of 670 filers tag
  dividends only as the wider `PaymentsOfDividends` and never as `...CommonStock`, so until the
  fallback their `payout` counted buybacks alone. The fallback is per filing, like every other one
  in the extraction: a 10-K that reports the common-stock line keeps it. Regenerated from the
  cache, it changes `payout_amount` on 2,644 10-K rows of 257 filers (553 rows go from NaN to a
  value; on rows that already had one the median rises 1.8x) and nothing else in the frame; 10-K
  rows with a payout 85% → 90%, constituent-weeks from 2012 with a `payout` exposure 68.0% →
  72.1% (2012 50% → 55%, 2026 81% → 85%). Stage C's numbers are the pre-fix ones. A handful of
  rows (13 since 2012; GE, CCI, CTVA, AEP) carry a *negative* payment — a filer's sign error on
  either leg, present before the fix too; winsorization bounds them and nothing flips them.

  **A ticker is not an identity (fixed 2026-09-20).** SEC's two ticker files say who holds a
  symbol *today*, and symbols get recycled, so before this fix every ticker resolved to its
  present-day holder no matter which decade the join was about: `STI` was SunTrust from 2006 to
  2019 and returned Solidion Technology's shares, book equity, name and SIC code; `SE` returned
  Sea Ltd's rather than Spectra Energy's; `PX` Ridgepost Capital's rather than Praxair's. Each
  row now carries the `cik` it came from, that filer's `name_at_time` on the filing date, and the
  window the identity owns the ticker for (`valid_from` / `valid_to`, `NaT` for "always"), and the
  downstream join in `characteristics._asof_panel` is on `(ticker, date)`. Identity is resolved
  against the ticker's **index-membership window** (`sp500_historical_constituents.parquet`): a
  filer whose EDGAR filing history is disjoint from that window cannot be the index member, so the
  ticker is **unresolved** and contributes no filings and no SIC code — mean exposure and the
  `Unknown` sector, never a different company's numbers. `fundamentals.TICKER_CIK_OVERRIDES` names
  the right CIK where it is known, as a former holder (used inside the window only) or a successor
  entity (Ashland Global really is Ashland; used throughout), and an entry is applied only once
  its CIK has been confirmed against that filer's own EDGAR name history. **41 of the 716**
  superset tickers with a cached filer fail the window test; 8 are resolved by a confirmed
  override and 33 are unresolved, 13 of them pending one submissions fetch each for a CIK the
  table already names. The membership snapshots are monthly and have gaps, so the window is
  sometimes short — that is why the successor kind exists, and why the test is deliberately
  conservative: a missing identity is recoverable, a wrong one is invisible. The known remaining
  hole is on the other side: a *current* member whose symbol moved to a reincorporated holding
  company (XOM → a CIK first filing 2026-07, DIS → 2018-06, DD → 2016-03, GOOGL → 2015-10, and
  22 more) keeps the successor's CIK and so has fundamentals only back to the reorganisation.

  Measured on the 2026-09-20 pull (1005-name superset, about ten minutes at the rate limit,
  171 MB of gzipped JSON cache): **684 of 1005** tickers resolved, 41,979 filings,
  2009-04-15 → 2026-09-18, every one carrying a SIC code, 90% a share count and 99% a book equity.
  (Before the identity fix: 714 tickers and 42,361 filings, 30 of them another company's.) The
  ~290 names that resolve to nothing are almost all renamed or acquired — SEC's ticker files are
  current listings only — and 33 more are the unresolved recycled symbols above.
- **ETFs** — 13 tickers (SPY, the 11 sector SPDRs, GLD) downloaded via yfinance as the observable
  factor block for `fwl`. GLD stands in for gold since the FRED London-fix series was withdrawn.
- **Benchmarks** — `DataConfig.benchmark_tickers` (SPY, QQQ) is downloaded the same way into its
  own `benchmark_*.parquet` files, for the evaluation layer only. It is deliberately separate from
  `etf_tickers`: `FWLFactorModel.prepare` turns *every* column of the ETF weekly returns into a
  factor, and a benchmark must not become one.
- **Universe** — `get_clean_universe` keeps tickers with at least `min_weeks` (156) weekly
  observations, at most `max_missing` (0.20) missing days inside their own listed span, a median
  price at or above `min_price`, and at most `max_discontinuities` price-level discontinuities
  (see below). With `use_historical_constituents: true` the download covers the *superset* —
  everything ever in the index — and the walk-forward loop picks the active subset per step, which
  is how index additions and removals stay point-in-time.
- **Price health** (`flag_price_discontinuities`, `scripts/price_health.py`) — the download keys on
  the *listing symbol*, and listing symbols get recycled, so a few columns hold two different
  instruments' price levels **interleaved within the same weeks**: TIE trades around \$3 through
  2014 with scattered closes at \$16,100, CBE around \$68 with closes at \$0.002. A listing-*gap*
  test does not find that — the two levels interleave rather than abut, so each one looks
  continuous and both halves clear `max_missing`. A robust *level* test does: every close against
  the median of the surrounding 21 trading days, **the day itself excluded**, flagged when it is
  more than `5x` off.

  Why 5x: a genuine one-day 5x move in an S&P 500 name is a bankruptcy or a squeeze, and the worst
  real one in the panel is GME's 6.1x over the January 2021 squeeze, correctly labelled a *spike*.
  The defects this is aimed at clear the bar by orders of magnitude (1e3 to 1e7 for the interleaved
  listings), so there is no calibration cliff anywhere near it. The report separates a lone
  **spike** the level reverts across (a bad print) from a **shift** it changes across (a splice or
  an unadjusted corporate action) and calls a ticker **mixed** when it has both — which is the
  signature of two interleaved listings, since whichever one is the local majority keeps changing.
  Read `max_ratio` knowing that a shift of factor r registers as `(r + 1) / 2`, because the window
  straddles the boundary: a 25:1 split reads 13x, a 10:1 reads 5.5x, and below about 9:1 a shift
  stops clearing the default threshold.

  On the 2026-09-21 panel (1005 tickers) **20 tickers flag**, 9 of them in the 674-name clean
  universe: TIE, BOL, CFC, AAZ, BMC, PTV, NCC, GME and MI. `max_discontinuities: 0` with
  `discontinuity_action: "drop_ticker"` (the defaults) takes the universe to **665**.
  `"mask_days"` instead blanks the flagged closes of tickers whose flags are *all* spikes covering
  at most `discontinuity_repair_max_fraction` (5%) of their closes and lets `max_missing` judge
  what is left, which keeps NCC and GME and lands at **667**. `drop_ticker` is the default because
  a dropped name costs breadth while a repaired-but-still-wrong name costs correctness, and because
  blanking a *shift* never repairs it — deleting the boundary day only moves the boundary. Setting
  `max_discontinuities: null` restores the pre-2026-09 universe exactly.

  **`BKNG` was the row to read first** on that panel: a *current* index member whose only flag was
  a single 25:1 level shift on 2026-03-30 showing up as a -96% weekly return. That was not a
  recycled listing but the incremental update's own doing, and it is fixed at the source — see the
  next bullet. A *current member* flagged here is always either a false positive or a live data
  bug, so that is still the row to read first.
- **Incremental update** (`update_data`, `--update-data`) appends new bars for the tickers already
  cached, re-scrapes the current constituents every run, refreshes the historical snapshots on
  their monthly gate, backfills full history for any ticker that has newly entered the superset,
  then recomputes returns and re-fetches macro, fundamentals and ETF data. The fundamentals are
  re-pulled in full rather than appended, which costs nothing inside the EDGAR cache's own 7-day
  gate.

  **The price download starts 30 trading days *before* the last cached date** (`PRICE_OVERLAP_DAYS`),
  and that overlap is what keeps the file on one adjustment scale. yfinance serves *adjusted*
  closes: every split and every ex-dividend retro-divides the entire history it hands out,
  including the part already in `prices.parquet`. An append-only update therefore glues the old
  scale to the new one — loudly for a split (BKNG's 2026-03-30 25:1 sat in the file as 4062.14 on
  03-27 against 164.70 on 03-30, a -96% week that never happened) and quietly for every quarterly
  dividend, a few tenths of a percent of fake return on each ex-date. That quiet version is also
  why a market cap built from an adjusted price drifts.

  No split calendar is needed to repair it, because the vendor's adjustment *is* a single
  multiplier: `price_adjustment_report` reads it straight off the ratio `new / cached` across the
  overlap, per ticker (tolerance 1e-4 relative, at least 3 comparable closes).

  | overlap ratio | what it means | what happens |
  |---|---|---|
  | 1 everywhere | nothing went ex since the last run | append, as before |
  | a constant `c != 1` | the vendor re-adjusted after the cache was written | multiply the cached column by `c` — exact, for a split and a dividend alike — then append |
  | not constant | the action fell *inside* the overlap and an earlier run already appended across it, so the column mixes two scales | re-download that ticker's full history and replace the column, with a warning |

  What was done comes back in the bundle as **`price_adjustments`** (`factor`, `n_overlap`,
  `action`, `through`), printed in verbose mode; tickers whose overlap agrees are absent from it.
  **A run that rescales or re-downloads changes returns history, so the regression baseline has to
  be re-saved after it** (re-run `specs/regression_small.yaml`, then
  `python scripts/regression.py save`) — deliberately, and after reading the report, since
  the same thing would happen if a column had been silently corrupted. The one blind spot is the
  "data is up to date" branch: it downloads nothing, so it measures nothing, and a re-adjustment
  that lands there is caught by the next run that has a bar to fetch — which is the run that would
  otherwise have appended across it.

  **The first update after this change is expensive, and only the first.** Measured on 2026-09-21,
  updating the 2026-04-15 panel: **655 of 1005 columns needed something**, 5 a plain rescale
  (PSX 0.9876, EQT 0.9941, EBAY 0.9942, WMT 0.9957, COST 0.9970 — all ex-dividends that landed
  after the cache was written) and **650 a full re-download**, because the cache had been appended
  to daily *through* the overlap window and so already carried the break inside it. 478 of the 655
  factors sit in (0.9, 1) — ordinary dividend drift the panel had been quietly accumulating — and
  the tail is the real corporate actions: BKNG 25:1, KLAC 10:1, CVNA 5:1, CRWD 4:1, APH and MNST
  2:1, FDX's spin-off, DD 2.975 and the reverse splits POM 18x and NCRA 30x. Afterwards BKNG runs
  161.69 (03-27) → 163.89 (03-30) instead of 4062.14 → 164.70, `scripts/price_health.py
  --members-only` flags **no current index member**, and the clean universe is 665 (663 before,
  +BKNG +EMC +GENZ +KVUE, −MI −NFX). Once a cache has been through this, later updates see a
  constant factor or none at all, and the re-download branch should be rare.
- **Fit cache** — [`pipeline/cache.py`](pipeline/cache.py) is a dict-like on-disk cache under
  `output/cache/`. Values are written to a temp file and moved into place with `os.replace`,
  so a reader never sees a half-written entry, and the file name is a sha1 of a canonical key string
  (never `hash()`, which Python randomises per process). A tuple key's first part names a
  subdirectory, so each kind of entry has a folder of its own — `garch/` (idiosyncratic GARCH
  parameters per window), `factor_garch/` (the O-GARCH/DCC factor fits) and `characteristic/` (one
  panel per weekly date) — and one kind can be dropped without touching the others. That makes fits
  shared across `--jobs` workers and reused on later runs. `--no-cache` turns it off.

  **A data refresh invalidates the fits it touched, automatically** (since 2026-09-21). Every key
  carries `cache.array_digest` of the *numbers* the fit consumed, not only of the dates and names
  labelling them: the weekly history, the week's daily block and the SPY weeks for a characteristic
  panel (`characteristic_panel.panel_data_digest`), the window's `(T_d, N)` daily slice for an
  idiosyncratic GARCH refit, the `(T_d, K)` daily factor returns for a factor-GARCH one. Before
  that, a window was identified by its rows and columns alone, so the 650-column price
  re-download of 2026-09-21 left every cached panel and fit stale but still reachable, and it had
  to be cleared by hand — a cache's worst failure mode: no error, a wrong answer. The cost is one
  sha1 per fit (a couple of ms against fits measured in seconds; the cold regression suite ran
  74.5s → 74.6s across the change), and it re-keys only the entries whose slice actually moved.
  Neither `PANEL_VERSION` nor `FACTOR_GARCH_VERSION` was bumped for it: those mark a change in
  what is *computed*, and bumping one would discard the entries the digest says are still good.

  The entries a refresh orphans are never read again and never deleted either, so
  [`scripts/cache_health.py`](scripts/cache_health.py) reports entry counts and sizes per kind,
  and — by rebuilding today's keys for a spec's characteristic configuration — how many panels are
  still reachable against how many are orphaned. `--prune` deletes the orphans (194 MB on the first
  run after the digest landed). Only the panels are checked: the GARCH keys need a window's active
  sub-universe and its fitted factor returns, so establishing reachability there would mean running
  the walk-forward, and those kinds are reported as counts and sizes only.

Known data-layer issues that are documented rather than fixed are listed in [`TODO.md`](TODO.md).

---

## Outputs

```
output/                                  (gitignored in full)
├── data/
│   ├── constituents.parquet
│   ├── sp500_historical_constituents.parquet
│   ├── fundamentals.parquet
│   ├── prices.parquet
│   ├── returns_daily.parquet
│   ├── returns_weekly.parquet
│   ├── macro.parquet
│   ├── etf_prices.parquet
│   ├── etf_returns_daily.parquet
│   ├── etf_returns_weekly.parquet
│   ├── benchmark_prices.parquet         # SPY/QQQ — evaluation only, never a factor
│   ├── benchmark_returns_daily.parquet
│   └── benchmark_returns_weekly.parquet
├── cache/                               # one pickle per cached fit, a folder per kind
│   ├── garch/                           #   idiosyncratic GARCH parameters, per window
│   ├── factor_garch/                    #   factor GARCH fits (ogarch / dcc)
│   └── characteristic/                  #   characteristic panel, per weekly date
├── regression_baseline/<experiment>/    # frozen comparison target + baseline.json
└── backtest_compare/<output_subdir>/
    ├── all_oos_returns.parquet          # weekly OOS returns, all strategies + benchmarks
    ├── metrics.parquet                  # the absolute metrics table below
    ├── relative_metrics.parquet         # the benchmark-relative table below
    ├── risk_metrics.parquet             # the risk-forecast table below
    ├── alpha_metrics.parquet            # IC / ICIR / TC per strategy (see below)
    ├── timings.parquet                  # per-strategy wall-clock seconds
    └── <Strategy_Name>/
        ├── stock_bias_deciles.parquet   # only if scripts/stock_bias_deciles.py was run
        └── backtest/
            ├── oos_weights.parquet      # rebalance dates x full universe
            ├── oos_returns.parquet      # strategy + EW_Bench + RP_Bench
            ├── mu_diagnostics.parquet   # one row per step
            ├── risk_diagnostics.parquet # one row per step: predicted vs realized risk
            ├── holding_stats.parquet    # ST turnover / weight fractions
            ├── mu.parquet               # rebalance dates x universe: the mu the optimizer saw
            ├── sigma.parquet            # the same shape: sqrt(diag(Sigma_t)) after corrections
            ├── factor_forecast.parquet  # f_hat beside the next 8 weeks of realized factor returns
            └── alpha_*.parquet          # only if scripts/alpha_signal.py was run
```

Strategy directory names are the strategy label with spaces and punctuation replaced.

`performance_metrics` ([`pipeline/metrics.py`](pipeline/metrics.py)) reports, per return series:

| Metric | Method |
| --- | --- |
| Ann. Return, Ann. Vol, Sharpe | Annualised at 52 weeks; Sharpe is excess-of-zero |
| Excess Sharpe | Sharpe of the return net of the risk-free rate (added by `evaluate`, not by `performance_metrics`) |
| Max Drawdown | Peak-to-trough on the cumulative series |
| Hist VaR / ES (5%) | Empirical quantile and tail mean |
| CF VaR / ES (5%) | Cornish-Fisher quantile, adjusted for skew and excess kurtosis |
| t VaR / ES (5%) | Parametric Student-t, MLE fit |
| FHS VaR / ES (5%) | Filtered historical simulation: GARCH(1,1) standardised residuals rescaled by current vol |
| Avg / Med Turnover | Weekly L1 turnover (needs the weights frame) |
| ST Turnover %, ST Weight % | Share of turnover and of weight in positions younger than the holding threshold |
| Avg HHI, Avg Gini, Eff N | Concentration of the weight vector |

The last five are `NaN` unless `weights` / `holding_stats` are passed — `run_experiment.py` passes
them, `run_walk_forward`'s own printed table does not.

[`pipeline/evaluation.py`](pipeline/evaluation.py) adds the second table, `relative_metrics.parquet`,
scoring every series against the benchmark named by `evaluation.benchmark` — `spy`/`qqq` from the
benchmark parquets, `equal`/`risk_parity` from the backtest's own benchmark columns, or another
strategy in the same experiment. Each row uses only the weeks the two series share, and the
benchmark does not get a row of its own:

| Metric | Method |
| --- | --- |
| Active Ret, Tracking Err | Annualised mean and std of `r - b` |
| Info Ratio | Their ratio; `NaN` when the tracking error is zero |
| Beta, Alpha | OLS of excess strategy on excess benchmark (excess = net of the risk-free rate); alpha annualised |
| Corr | Correlation of the two return series |
| Up / Down Capture | Mean strategy return as a percent of the mean benchmark return, over the weeks the benchmark rose / fell |
| Active Hit % | Share of weeks with `r > b` |
| Max Rel DD | Max drawdown of the compounded ratio `(1+r)/(1+b)` |

`evaluation.extra_benchmarks` is a list of further benchmark names, each resolved the same way.
Each one appends a second copy of those columns to the same table, suffixed with the benchmark's
resolved name — `Info Ratio vs LO minvar tradable` beside the primary `Info Ratio` — and
`run_experiment.py` prints it as its own `RELATIVE TO ...` table under the primary one. The primary
benchmark keeps the unsuffixed columns and stays the one `rank_by` sorts on; a strategy name that
this experiment does not run warns and is skipped rather than failing the evaluation, and a strategy
that is its own extra benchmark gets `NaN` (not the degenerate zero-tracking-error self-comparison).

The point is a second question, not a second opinion. `Info Ratio` against SPY asks whether the whole
apparatus beat owning the market; against the minimum-variance portfolio built from the *same* risk
model under the *same* constraints (the `LO minvar tradable` row of `specs/champions.yaml`) it asks
whether the alpha process earns the active risk it takes over the floor the risk model alone already
reaches. A strategy can pass the first and fail the second.

`evaluation.risk_free` names a macro column holding an annualised yield in percent; it is resampled
to W-FRI, forward-filled and divided by `100 * 52`. An empty string, a missing column or a column
with no numeric values (the current `treasury_3m`) means a zero rate — the last two warn. All three
tables are sorted by `evaluation.rank_by` descending: whichever table owns that column is sorted and
the others follow the same order, so `metrics.parquet` ends up in `Info Ratio` order by default.

### Selection and holdout windows

`evaluation.holdout_start` is a date. Set it and `evaluate` scores three windows instead of one — the
**selection** window (weeks before the date), the **holdout** window (from the date on) and the
**full** sample — writing each window's three tables beside the full-sample ones:

```
metrics.parquet            relative_metrics.parquet            risk_metrics.parquet            # full sample
metrics_selection.parquet  relative_metrics_selection.parquet  risk_metrics_selection.parquet
metrics_holdout.parquet    relative_metrics_holdout.parquet    risk_metrics_holdout.parquet
```

Two rules make the split mean something:

- **`rank_by` ranks on the selection window, and every other table follows that order.** The holdout
  window never decides which row is on top. `run_experiment.py` prints the full-sample tables as
  usual and then a compact `SELECTION vs HOLDOUT` block — Sharpe, information ratio against the
  primary benchmark, information ratio against the first extra benchmark (the minimum-variance floor
  in every spec that names one), `Vol Bias`, max drawdown and average turnover, each in both windows
  side by side.
- **Nothing in the pipeline tunes, filters or ranks on the holdout window.** That is the whole point
  of the field, and it only holds if the holdout is read once — after the choice is made. Re-running
  a sweep with a different grid because the holdout disliked the winner spends the sample and leaves
  you where you started.

Why it exists: every champion this project has picked was picked on the full sample, which is also
the sample its hyperparameters were tuned on, so the winning row's margin over the field mixes signal
with selection luck and there is nothing left over to separate them. `specs/reselection.yaml` is the
first spec to use it (selection 2014-01 to 2023-03, holdout 2023-04 onward).

Two mechanical notes. Every per-strategy frame the evaluation reads is dated — returns by week,
weights and risk diagnostics by rebalance date — so one half-open `[start, end)` date filter cuts all
of them to the same window, and a window's turnover, `Vol Bias` and drawdown are that window's own.
The per-step `risk_diagnostics_rolling.parquet` is written by the full-sample pass only: it is a
property of the run rather than of a window, and a window pass would otherwise overwrite it with a
truncated copy. The risk *table's* rolling-calibration columns are per window either way, and on a
short window they are mostly `NaN` — the calibration is a trailing 52 rebalance rows, which a
three-year holdout at `rebalance_freq: 2` barely reaches.

With `holdout_start` unset there is one window, the numbers are exactly what they were before the
field existed, and the same three files are written.

### Risk-forecast diagnostics

Sharpe scores mu and Sigma together. `risk_metrics.parquet`
([`pipeline/risk_diagnostics.py`](pipeline/risk_diagnostics.py)) scores Sigma on its own: how well
the covariance the optimizer saw at each rebalance predicted the risk that actually turned up. Its
input is the per-step `risk_diagnostics.parquet` the walk-forward loop writes — `w' Sigma_t w` for
the chosen weights, the same for equal weight over the active names, `diag(F)` per primary factor,
and the squared realized factor return of the following week.

**Bias statistic** (`Vol Bias`, Barra's B). Divide each realized return by the volatility that was
predicted for it and take the standard deviation of the result. A risk model that is right produces
a standardised series with unit variance, so 1.0 is unbiased. Above 1 the model under-forecast risk
— realized moves were larger than it expected — and below 1 it over-forecast. `Factor Bias
Min/Max/Median` are the same statistic per primary factor, computed as `sqrt(mean(realized /
predicted))` because the realized factor variance is already squared.

**QLIKE** (Patton 2011). `mean(x - log x - 1)` with `x = realized^2 / predicted` — the Gaussian
quasi-likelihood loss, zero when the forecast equals the realized square and positive otherwise,
steeply so above 1 (under-forecast) and gently below it (over-forecast). It is here because a
squared weekly return is an unbiased but very noisy proxy for that week's variance, and QLIKE is
one of the two loss functions (with MSE) whose *ranking* of two models survives that noise. It is a
loss, so lower is better, and only comparable across models scored on the same returns — the
absolute level is dominated by the proxy noise and is never near zero.

**Mincer-Zarnowitz slope** (`MZ Slope`, with `MZ Intercept`). Regress realized squared returns on
the predicted variance with an intercept. Slope 1 and intercept 0 is ideal: the forecast is not only
right on average but moves one-for-one with realized variance as conditions change. A slope well
below 1 means the model's variation over time is mostly noise — its level may be fine while its
timing is not. `Log Var Ratio`, the mean of `log(realized^2 / predicted)`, is the same average bias
in log space, where over- and under-forecasts weigh symmetrically.

**Rolling calibration** (`Roll Bias Last`, `Roll Bias Min`, `Roll Bias Max`, `% Out [0.8,1.25]`).
The three scores above judge a whole run at once, which hides a model that was calibrated in 2018
and is not in 2025. `add_rolling_calibration` recomputes the bias statistic over the trailing 52
*rebalance rows* (not weeks) and writes the augmented per-step frame to
`backtest/risk_diagnostics_rolling.parquet` — `rolling_bias_52` for the portfolio and
`rolling_factor_bias_52` for the primary factors pooled, both NaN until 52 scored rows exist. The
four table columns are where that series stands now, how far it wandered, and the share of steps
outside `[0.8, 1.25]` (symmetric in the ratio: `1 / 0.8 = 1.25`). It runs in the evaluation step,
not the backtest, because it needs the realized OOS returns; the `risk_diagnostics.parquet` the
backtest wrote is never rewritten, which is what keeps the regression gate on it meaningful.
`run_experiment.py` prints the same four numbers as a one-line-per-strategy **Calibration** block
under the risk table, on the cached path as well as after a live run.

**Per-direction decomposition** (k-frame models only). A model presented as a k-frame
(`covariance.frame.enabled`, see above) writes `pred_dir_j` / `real_dir_j` per frame direction plus
`pred_spec` / `real_spec` / `real_cross` into `risk_diagnostics.parquet`. Because Q is orthonormal
and Lambda diagonal, the predicted pieces sum to `w' Sigma w` with no cross term and the realized
pieces sum to `(w' r)^2`, so the gap between them is attributable direction by direction.
`direction_bias(risk_diag)` reports, per direction and for the specific and cross parts, the bias
`sqrt(mean(real) / mean(pred))` and that piece's share of the total gap; the shares sum to 1 and a
negative one is a direction that was over-forecast and is offsetting the others. It is written to
`backtest/direction_bias.parquet` next to the rolling frame, and `run_experiment.py` prints the top
three directions plus the specific and cross parts as a **Frame directions** line under the
calibration block. The minvar rows are the ones to read: with no return signal, every weight came
from Sigma. Under `rank: mp` the active rank varies from window to window, so a direction column is
NaN on the steps that did not have it and is averaged over the steps that did (`n` counts them).

**Horizon convention.** `pred_var_port` is a *one-week* variance formed at a rebalance date, but the
weights are held for `rebalance_freq` weeks. It is scored against the first held week — the week
immediately following the rebalance date — which is the only week it was a forecast for; the later
held weeks are ignored. `Pred Vol` and `Realized Vol` are annualised percentages over exactly those
weeks, so they are directly comparable.

**What a realized factor return is** (2026-09-18). The per-factor rows used to *project* the next
week's asset returns onto `CovEstimate.loadings`, which inverts a factor model only when the
loadings are orthonormal. It was therefore exact for PCA, wrong in the hundreds for the FWL model's
non-orthonormal ETF block, and meaningless for the characteristic model, whose market column is all
ones — the projection was the *sum* of several hundred weekly returns while `F[0, 0]` is the
variance of one cross-sectional regression coefficient. Each factor model now answers for itself
(`FactorFit.realize_factor_returns`): PCA still projects, the FWL model reads its ETF block off the
*observed* ETF returns of that week, `pca_kalman` regresses on its filtered loadings, and the
characteristic model re-runs its own constrained weighted cross-sectional regression on the week's
returns with the window-end exposures held fixed. So `Factor Bias` is a real forecast error of
`diag(F)` under every factor model. What stays approximate is the exposure *timing* — the exposures
are the window's last, not the ones the model would estimate at the following date. A model
presented as a k-frame is the exception that needs no model of its own: its factors are the frame's
directions and its loadings Q are orthonormal by construction, so the realized return of direction
j is `q_j' r_next`, exactly as in the per-direction decomposition above. And the
diagnostics measure the corrected `Sigma_t`, after an adaptive controller's `F_correction` /
`D_correction` — deliberately, since that is what the optimizer used.

### Alpha-signal diagnostics

Sharpe scores mu and Sigma together, and the constraint set on top of both. The risk diagnostics
above pull Sigma out of that; `alpha_metrics.parquet`
([`pipeline/alpha_diagnostics.py`](pipeline/alpha_diagnostics.py)) pulls mu out of it. The question
it exists to answer is the one a portfolio-level ranking cannot: when a re-selection has *zero* rank
correlation between its selection and its holdout window — which is what
`specs/reselection.yaml` produced — is that because the signals have no edge, or because they have
one and the implementation throws it away?

Its inputs are three per-step files the walk-forward loop writes next to the risk ones:

| File | What it holds |
| --- | --- |
| `mu.parquet` | rebalance date x universe: the mu the optimizer was handed, NaN for a name that was not active that step (absence, not a forecast of zero) |
| `sigma.parquet` | the same shape: `sqrt(diag(Sigma_t))` *after* an adaptive controller's corrections — the per-name volatility mu was actually priced against |
| `factor_forecast.parquet` | one row per step: `f_hat_<factor>`, and `f_real_w<h>_<factor>` for `h = 1..8`, the realized factor returns of the following weeks measured in **the alpha basis as it stood at that date** |

The last one is written only by an estimator that forecasts in factor space
(`ReturnEstimate.factor_forecast`) — the Kalman family and the two adaptive controllers, which
report the sum of the inner forecast and their own factor-space correction. `bl`, `risk_only` and
`luenberger` write none, and are simply absent from the factor tables. Holding the loadings fixed
across the eight weeks is what makes the horizon-`h` realization the simple sum of the stored
weeks: the basis is refit every window and a PCA eigenvector can rotate or flip sign between steps,
so a realization taken from a later window's basis would be a different factor.

**Factor-forecast accuracy** (`factor_accuracy.parquet`). The alpha here is a factor-timing signal:
`mu = L f_hat` over the ten PCA factors `returns.basis` pins. So the first question is whether
`f_hat` beats zero at all — per factor and pooled, by `Corr` with what the factor went on to do, by
sign `Hit` rate, and by a Mincer-Zarnowitz regression of realized on forecast (`MZ Slope` 1 and
`MZ Intercept` 0 for a forecast that is scaled right). `Corr SE` is a **circular block bootstrap**
standard error over blocks of eight weeks of consecutive rebalance rows, which is what makes `Corr`
readable against zero: the rows are serially dependent, the filter state persists, and a naive
standard error understates by enough to matter. The pooled row standardises each factor first —
PC1's weekly return is an order of magnitude larger than PC10's, so a pooled correlation on the raw
levels would be PC1's with noise added — which also leaves the pooled `MZ Slope` with nothing to
say, and it is reported as NaN rather than as a second copy of `Corr`.

**Information coefficient** (`IC`, `ICIR`, `t-stat`). The same question one level down and across
stocks: each rebalance, the Spearman rank correlation between mu over the active universe and what
those names went on to return over the holding horizon. `ICIR` is `IC / std(IC)` per rebalance, not
annualised. The `t-stat` is the mean over a **Newey-West** standard error at four rebalances, and it
— not ICIR — is the "different from zero" number: a filtered signal's IC is autocorrelated, and the
ordinary standard error flatters it. Because every factor-space estimator builds mu as exactly
`L f_hat` with the stacked residual factors zeroed, the asset-level IC *is* the factor forecast seen
through L; the two would separate only for an estimator that added an asset-space term, and there
is none.

**Premium accuracy** (`premium_accuracy.parquet`). The table above is the wrong yardstick for a
forecast that is a *premium* rather than a timing call: `factor_premia`'s `f_hat` barely moves
between rebalances, so correlating it with `f_real` through time is ~0/0 by construction. This one
asks the question a premium makes — about **levels**. Per factor: `Forecast` (the mean `f_hat`),
`Realized` (the mean realization, divided by the horizon so both are weekly), the `NW t` of that
realized mean against zero, `Sign` agreement between the two, and the annualised `Sharpe` of the
factor itself, which is the size of the prize. On the `Pooled` row: `Cross-factor Corr`, the
correlation between the K forecast levels and the K realized levels with a block-bootstrap
`Corr SE` — did the model rank the *factors* right, which is the whole claim — and `Timing IR` /
`Timing t`, the annualised information ratio of holding the forecast as a portfolio in factor space
(`r_t = sum_k f_hat_k f_real_k`). A factor whose forecast is identically zero (the market under
`include_market: false`, the residual PCs) is reported but left out of the pooled numbers: it is an
exclusion, not a prediction of zero. For a timing signal the two tables agree; for a premium only
this one is meaningful.

**Transfer coefficient** (`TC`). What survives the optimizer. The unconstrained mean-variance book
on a diagonal risk model is `w_i ∝ mu_i / sigma_i^2`, i.e. `w_i sigma_i ∝ mu_i / sigma_i`, so
`TC = corr_i(mu_i / sigma_i, w_i sigma_i)` (Clarke, de Silva & Thorley 2002) is 1 for that book by
construction and falls as position bounds, the gross cap, the turnover limit and the sell penalty
bind. A strategy with a positive IC and a TC of 0.1 has an implementation problem; one with an IC
of zero has nothing to implement. Two things to know before reading a number off it: these are
total weights (active weights against a cash benchmark — a different benchmark is a different
measurement, since `w_i sigma_i` is not shift-invariant in `w_i`), and a book that ignores mu
entirely does not score zero but `corr(mu_i/sigma_i, sigma_i)`. 1 is the value the measure pins
down, and TC is read against it.

**The fundamental law** (`grinold_kahn.parquet`). `IR ≈ IC × sqrt(BR) × TC` (Grinold & Kahn 2000
with the CdST transfer coefficient), against the realized information ratio — under **two** breadth
assumptions, because the breadth count is the weak part. The textbook `BR = N × rebalances/year`
treats every active name at every rebalance as an independent bet, which for a factor-timing signal
is close to nonsense: however many hundred names the book holds, the model has made exactly ten
distinct forecasts, and counting names inflates `sqrt(BR)` by `sqrt(N/K)` — a factor of seven at
N ≈ 440, K = 10. The second row sets `BR = K × rebalances/year`, the honest upper bound, itself
generous (the PCA factors are orthogonal only in the window they were fitted on, and one filter
driven by a handful of macro series produces all ten forecasts). Read the *ratio* of realized to
predicted, never the levels.

Every measurement is also reported by **VIX bucket** (the ratio of the VIX to its trailing 104-week
median, cut at its own quintiles with the top decile as an overlapping sixth bucket — the
convention [`scripts/vix_gamma_fit.py`](scripts/vix_gamma_fit.py) established), by **calendar half**
(pre-2020 / 2020+), by **selection and holdout window** when the spec set
`evaluation.holdout_start`, on exactly the cut `pipeline/evaluation.py` makes, and — with the same
`holdout_start` — by **selection-window half** (`Window halves`: `selection H1` / `selection H2`).
The halves exist because a pre-registered bar wants a t-statistic above 2 in two disjoint samples
that are *both inside* the selection window, and the 2020 calendar split cannot serve: with a 2023
holdout the `2020+` half straddles the cut, so "both calendar halves" would be partly a statement
about the one sample a bar may not be tuned on. The cut is at the midpoint by count, so the two
halves rest on the same number of rebalances. `by_horizon` asks the decay question: the same
forecast scored against a longer and longer realization, `h = 1..8` weeks.

`run_experiment.py` writes `alpha_metrics.parquet` in the evaluation step — on the cached path as
well as after a live run — and prints one compact line per strategy under the risk block; a
strategy whose mu carries no cross-sectional information (`risk_only`) is left out rather than given
a row of NaN. The full set of tables is
[`scripts/alpha_signal.py`](scripts/alpha_signal.py):

```
python scripts/alpha_signal.py output/backtest_compare/champions
python scripts/alpha_signal.py output/backtest_compare/reselection --strategy "MK GE1.25 RA2"
python scripts/alpha_signal.py output/backtest_compare/alpha_vix_tilt --n-signals 9   # Bonferroni bar beside every t
```

which prints the six tables per strategy and writes them into that strategy's own `backtest/`
directory (`alpha_signal.parquet`, `factor_accuracy.parquet`, `premium_accuracy.parquet`,
`alpha_by_horizon.parquet`, `alpha_by_group.parquet`, `grinold_kahn.parquet`). It re-runs nothing:
it is a pure reader of what the backtest already wrote.

---

## Caveats

- **Survivorship bias is mitigated, not eliminated.** Point-in-time membership masks non-members to
  zero weight, but delisted tickers whose price history yfinance no longer serves simply never enter
  the universe.
- **Transaction costs live in the objective only.** `tc_penalty` discourages turnover; nothing is
  deducted from the reported OOS returns.
- **Gross of fees, slippage and market impact.** No capacity model.
- **Returns are simple weekly returns on Friday closes.** A rebalance dated Friday uses that week's
  completed bar; live trading before the close necessarily works off an unfinished one.

---

## Live trading

`trading/` holds the execution layer and is excluded from git, so it is not part of this repository's
history. `trading/common.py` is broker-agnostic: find the latest weights a backtest wrote, turn a
target weight vector plus an account value into an order list (sells first, then buys by value), and
print the summaries. `trading/trade_alpaca.py` submits those orders through the Alpaca REST API,
paper by default and live behind a `--live` flag and a confirmation prompt, with an `--offline` mode
for previewing. `trading/trade_ibkr.py` is the same interface against the IBKR Client Portal Gateway;
IBKR is execution-only and is no longer a price source for the pipeline.

The directory also carries the cron scripts that run the daily data refresh and the biweekly trade.
They run on a separate trading node, not on the development machine, and the crontab lives on that
node rather than in this repo.

---

## References

All citations live in [`docs/sources.md`](docs/sources.md), organized by topic.

---

See [`EXTENDING.md`](EXTENDING.md) for how to add a component, an estimator or a preset, and
[`Notebooks/Tutorial.ipynb`](Notebooks/Tutorial.ipynb) for an executable walkthrough of one
rebalance step.
