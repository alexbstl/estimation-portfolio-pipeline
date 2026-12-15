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
| `--force-backtest` | Re-run every backtest even when its saved run matches (see [Run identity](#run-identity)). Never triggers a download. |
| `--update-data` | Incremental fetch now, ignoring the 7-day staleness gate. |
| `--force-redownload` | Re-download everything from scratch (also forces the backtests). |
| `--jobs N` | Run N strategies at a time in separate processes. |
| `--reuse-across-environments` | Reuse a saved backtest whose only difference is the numerical package versions; each such row prints the versions that differ. |
| `--no-cache` | Neither read nor write the on-disk fit cache. |

Data is refreshed automatically when the cached parquet is more than 7 days old. A strategy's saved
backtest is reused only when its run manifest matches the current spec, code, input data and
numerical environment ([Run identity](#run-identity)); `--force-backtest` reruns everything.

Everything lands under `output/` (gitignored): market data in `output/data/`, results in
`output/backtest_compare/<output_subdir>/`, cached fits in `output/cache/` (GARCH parameters under
`garch/<namespace>/`, characteristic panels under `characteristic/<namespace>/`). Cached fits carry
a digest of the returns they were fitted to, so a data refresh invalidates the ones it touched
rather than serving them stale, and sit under a namespace hashed from the code and packages that
fitted them ([Run identity](#run-identity)); `python scripts/cache_health.py` reports what the
cache holds, which namespaces are stale, and how much of today's namespace today's keys can still
reach, and `--prune` deletes the rest.

### Tests and the regression gate

```bash
.venv/bin/python -m pytest tests -q            # no network
```

The pipeline has no analytic ground truth, so the guard against an accidental behaviour change is a
frozen set of backtest outputs:

```bash
python run_experiment.py specs/regression_small.yaml --force-backtest --jobs 4
python scripts/regression.py compare           # -> RESULT: PASS / FAIL, exit 0/1
```

`specs/regression_small.yaml` runs eight strategies on a coarse rebalance grid (minutes, not hours):
every live return estimator (`macro_kalman`, `risk_only`, `factor_premia`), the default
characteristic risk model, the deployed `LO minvar tradable` floor, raw and OLS exposures, POET, FWL
and sector stress. `scripts/regression.py save` freezes the current run as the new
baseline. The baseline lives in `output/regression_baseline/` and so is **not** committed — it is a
local artefact, re-created by running the suite on a commit whose behaviour you trust.

### Run identity

Each strategy's `backtest/manifest.json` says what its output was computed from
([`pipeline/run_manifest.py`](pipeline/run_manifest.py)):

- **spec** — the resolved strategy (covariance, returns, backtest, and the data fields that shape the
  panel) as canonical JSON, and its sha1. The `evaluation:` block is not in it: it only scores
  finished returns. Credentials are never recorded.
- **inputs** — a digest of each loaded input the backtest reads: `weekly_ret`, `daily_ret`, `macro`,
  `prices`, the universe list, the constituents and membership tables, fundamentals, and the ETF and
  benchmark returns (`null` when absent).
- **code** — sha1 over the contents of every `.py` under `pipeline/` plus `run_experiment.py`, so an
  uncommitted edit has its own identity; the git revision and a dirty flag for the record.
- **dependencies** — the numerical environment: python, numpy, pandas, scipy, scikit-learn, cvxpy,
  the solvers it hands problems to (clarabel, scs) and arch.
- **the run** — command line, start/end, runtime, panel end date, solver fallbacks, and the sha1 of
  every file the run wrote.

**A run owns a complete output set.** The runner writes a strategy into a clean staging directory
(`backtest.tmp-<pid>` beside `backtest/`), writes the manifest there last, and only then swaps it
into place. So a published `backtest/` holds exactly the files its manifest lists: an optional
output the new run did not produce (risk diagnostics after a row turns equal-weight, the signal
files, a factor forecast) is gone, not left behind to be scored against the new portfolio, and a
run that fails leaves the previous one untouched. Everything that reads a strategy's outputs goes
through `run_manifest.manifest_outputs`, never through what happens to be on disk. Files derived
later (`risk_diagnostics_rolling.parquet`, the `scripts/alpha_signal.py` tables) live in the
strategy directory beside `backtest/`, not in it.

Without `--force-backtest` a strategy is **reused only if** its manifest exists, its spec sha1,
code sha1, every input digest and every package version equal the current ones, the files it lists
are unchanged, and no file it does not list is in `backtest/`; otherwise it is rerun. The runner
prints one line per strategy, `reused` or `rerun` and why (`spec changed: backtest.risk_aversion
20.0 -> 25.0`, `inputs changed: weekly_ret, daily_ret`, `code changed: pipeline/backtest.py`,
`environment changed: cvxpy 1.7.0 -> 1.8.0`, `no manifest`). A result computed under other package
versions is not the same result, so an upgrade reruns by default; `--reuse-across-environments` is
the explicit override, and each row it reuses says which versions differ. An evaluation-only change
reuses every row and re-scores it. `scripts/regression.py save` records each row's identity in
`baseline.json`, and `compare` says whether it matches, with the environment reported apart from
spec, code and inputs; a mismatch is information, not a failure — the numbers decide.

**Fit caches are versioned by the code that produced them.** A cached fit is only reusable by the
code that produced it. Each kind of fit declares a `FitIdentity` beside its key — the source files
it runs through and the packages it runs on (`GarchIdioVar.FIT`: `idio.py`, `garch.py`, numpy,
scipy, pandas, arch; `characteristic_panel.PANEL_FIT`: the panel, style and membership modules,
numpy, pandas) — and its entries are filed under `output/cache/<kind>/<namespace>/`, the namespace
a short hash of those files' contents and those versions. Editing the GARCH fitter or upgrading
`arch` therefore starts the GARCH fits in a fresh namespace and leaves the panels alone. A kind
with no declared identity is refused. Old namespaces stay on disk; `scripts/cache_health.py` lists
each with its size and whether it is current, and says how to delete the stale ones.

What a manifest does not do (the remaining limitation): it **fingerprints** the inputs, it does
not snapshot them. It can tell
that today's panel is not the one a result came from, but it cannot restore that panel; a vendor
refresh still makes an old result unreproducible.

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
least 50% non-missing weekly returns inside the window (`MIN_DATA_COVERAGE`), **and** tradable at that
date — it has a daily price on the rebalance date or at most `backtest.max_stale_days` (default 1)
trading days before it (`has_current_price`). Coverage is measured on the raw returns, before NaNs
are filled. The tradability test exists because the price vendor stops serving a symbol when it
delists or changes ticker: before it, a dead name stayed active on its history, its zero-filled
returns made it look like the least risky name in the universe, and minvar bought it at a price
that no longer existed (audit V01, 2026-09-24). The test reads the raw daily panel cut at the
rebalance date, so it uses only what was known then, and counts days on that panel's own calendar,
so a market holiday is not a missing day. It used to read the weekly panel, which labels a week's
last close with the Friday: a feed that stopped on Tuesday still looked current on Friday (audit
R01). A price within the tolerance is a data-quality test, not an executable fill. A name that
fails the test cannot be bought and is not in that step's estimation sub-universe. Everything downstream runs in that sub-universe; weights are scattered back
into a full-universe vector only for storage.

**2. Degenerate cases short-circuit** — fewer active names than factors, or the `equal` benchmark
strategy, get 1/N over the actives and skip the rest.

**3. `CovEstimate`** — `cov_estimator.fit_window(train_weekly, train_daily, date, step)` produces
`B`, `F`, `D_diag` plus the factor returns the mu estimators need. Under the composite estimator
([`pipeline/estimation/composite.py`](pipeline/estimation/composite.py)) that is five components run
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

**7. Solve** — `solve_step` reindexes the book held going into this step — the previous target,
drifted by the weeks held since (see below) — onto the current active names, makes the *forced*
trades (below), builds the per-asset sell penalty when the strategy is tax-aware, and solves the cached CVXPY
problem ([`pipeline/portfolio.py`](pipeline/portfolio.py)). Problems are cached by
`(n_active, k_actual)` and rebuilt only when those change — `k_actual` can exceed the nominal factor
count when a residual step has stacked extra factors. The problem is

```
max   mu'w  -  (ra/2) * ( ||F_chol B' w||^2 + ||sqrt(D) * w||^2 )
              -  l2_reg * ||w - 1/N||^2                      (when l2_reg > 0)
              -  transaction-cost term                        (when tc_penalty > 0)
s.t.  sum(w) = 1                  (sum(w) = 0 instead when dollar_neutral)
      w <= max_position           (per-asset upper bound, a Parameter)
      w >= 0                      (long_only) or w >= min_position
      ||B'w||_inf <= factor_exp_limit
      ||w||_1 <= gross_exposure
      ||w - w_prev||_1 <= turnover_limit + |net - sum(w_prev)|
```

`dollar_neutral` needs `long_only: false`; the loader refuses the pair.

**Forced trades and the turnover budget (2026-09-24, audit V02).** Some trades are not the
optimizer's choice: a held name that is no longer active is sold (`exit`: it left the index or lost
its price), a position that drift has carried past its bound is cut back to it (`limit`), and a
position with no price in some week is sold to cash on the spot (`unpriced`, see below). `w_prev` in
the problem is the book *after* the exits and limit cuts (`forced_book`), and the turnover limit
binds on the discretionary trades from there. The cash the forced trades raised has to be put back
to work to restore `sum(w) = net`; that much is added to the limit rather than charged to it
(`turnover_budget`), because charging it would make the solve infeasible whenever the forced trades
exceed the limit (this is what gave `GE unconstrained RA2` its two solver fallbacks in March 2020:
cutting a drifted book back inside ±2% used up the whole budget). Nothing is hidden by the
exemption: every trade, forced or not, goes into the ledger and into the reported turnover, and the
forced part is reported on its own as `Forced Turnover`.

**Every solve is checked, and a fallback is a valid book (2026-09-30, audit finding 10).** A
solver's vector is not a feasibility certificate, so each returned book is checked against every
constraint the problem states — `sum(w) = net`, the position bounds, the turnover budget (with the
forced-trade exemption), `gross_exposure` and `factor_exp_limit` — within `SOLUTION_TOL` (1e-6), and
a book that misses any is a failed attempt, as is any status but `optimal` / `optimal_inaccurate`
(`portfolio.ConstraintSet`). The solvers are tried in order (CLARABEL warm, CLARABEL cold, SCS); if
none passes, the book held is `fallback_book`'s: the drifted book trimmed into its bounds, else the
same scaled toward cash to meet the gross and factor limits, else cash — each checked with cash
allowed and the turnover budget waived, so an invalid book is never exported as a target. Every
rebalance gets a row in `solver_log.parquet` (date, status, solver, reason, violated constraint,
fallback used), which the manifest lists. The `equal` strategy and the too-few-names fallback cap
each name at `max_position`, holding the rest in cash.

**The first rebalance starts from cash (2026-09-24, audit V03).** Nothing is held before the first
trade, so the first solve starts from zero weights with the turnover limit off, and the ledger
records the whole target as that rebalance's trade (it counts in the reported turnover like any
other). It used to start from 1/N at net one, which anchored every book's first rebalances to
equal weight and made a dollar-neutral first solve infeasible (net one to net zero is at least 1.0
of turnover against a 0.3 limit).

The quadratic form is written as two `sum_squares` terms rather than a `quad_form`, which is exactly
why the contract is `(B, F, D_diag)` with `D_diag` a vector. The transaction-cost term is
`tc_penalty * ||w - w_prev||_1`, or, when `tax_multiplier > 1`, an asymmetric version: a flat buy
penalty plus a per-asset sell penalty that decays linearly from `tc_penalty * tax_multiplier` at
age 0 to plain `tc_penalty` once a position has been held `holding_threshold_weeks`. Risk aversion
is a `cp.Parameter`, updated per step. Solver order is CLARABEL warm-started, CLARABEL cold, SCS;
if all three fail the step keeps the book it holds (cash, on the first step), and says so:
each distinct failure warns once with the step's N/K and the active constraint set, the count comes
back as `n_solver_fallbacks`, and the runner prints a per-strategy `SOLVER FALLBACKS` block. An
infeasible constraint set — `factor_exp_limit` against a factor model with a market column, say —
therefore announces itself instead of quietly freezing the portfolio.

**8. Record** — the step stores the optimal weights, an inverse-volatility (risk-parity) benchmark
computed from the same `Sigma_t`, one row of mu diagnostics, a risk-diagnostics row (what `Sigma_t`
predicted for the chosen weights, for equal weight and per factor, plus the realized factor moves of
the following week), and holding-age statistics (how much of the turnover and of the portfolio weight
sits in positions younger than `holding_threshold_weeks`).

After the loop, `backtest_returns` turns the targets into a weekly return series. Between two
rebalances the book holds its shares, so its weights drift: after a trade to `w` and a week of
returns `r`, `w_i <- w_i (1 + r_i) / (1 + w'r)`. A name with no return that week (no price) is sold
at its last price and its value held as cash; the policy and its limits (no delisting returns, no
execution price) are written once, in the `drift_between` docstring in
[`pipeline/backtest.py`](pipeline/backtest.py). The first
rebalance week has no return, since nothing was held going into it. The drifted book at each
rebalance date is the `w_prev` the solve sees and is saved as `pre_trade_weights.parquet`, so the
turnover limit, the trading penalties and the reported turnover all measure real trades (before
2026-09-24 the targets were forward-filled and re-applied every week, an unrecorded weekly
rebalance). Every trade the simulation makes is recorded in `trades.parquet`, one row per name
traded (date, ticker, signed weight, kind: `rebalance`, `exit`, `limit` or `unpriced`), and the
reported turnover is read from it. The two backtest benchmarks are built the same way, on the
strategy's own active names and rebalance dates and held with drift between them: `RP_Bench` is
inverse volatility, and `EW_Bench` is 1/N (since 2026-09-30, audit A14; before, it was each week's
mean return over every name with a price, members or not, re-traded to 1/N weekly for free). Both
are gross. [`pipeline/metrics.py`](pipeline/metrics.py) turns each series into the metrics table.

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
         +--> targets held and drifted between rebalances -> OOS series -> performance_metrics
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
existing spec changes. `risk_only` works in asset space and ignores the basis entirely.
The dataclass is [`AlphaBasis`](pipeline/returns/basis.py).

**Why the risk default and the alpha basis differ.** `covariance.method` defaults to `characteristic`
(a better-calibrated Sigma); `returns.basis` in the `macro_kalman` specs (the old
`specs/champions.yaml`, `specs/champions_vix.yaml`, `regression_small.yaml`'s `char macro`) is pinned
to `{ method: pca, n_factors: 10 }` rather than left at `null`. Those are separate decisions for a reason: the risk model
was chosen to minimise `Sigma_t`'s own forecast error, a question the basis decoupling above made
answerable on its own. The alpha model, `macro_kalman`, was tuned — its Lasso penalty, its Phi decay,
its burn-in — against 10 clean orthogonal PCA factors; handing it dozens of mixed characteristic
ones instead (market, sectors, styles, sub-industries and residual PCs, none orthonormal) would
silently change what it is filtering along with the risk model, exactly the confound `returns.basis` exists to prevent. So the
risk default moved and the alpha basis stayed put: those specs set `returns.basis`
explicitly instead of relying on `null` picking it up from whatever `covariance.method` happens to be.
(`specs/champions.yaml` no longer runs `macro_kalman` since 2026-09-24; see below.)

---

## Experiment specs

A spec has four parts: `data` (shared by every strategy), `evaluation` (how the finished return
series are scored, also shared), `defaults` (the baseline covariance/returns/backtest
configuration), and `strategies` (per-strategy overrides). Each strategy
is **deep-merged** onto the defaults — nested dicts merge key by key, so a strategy that sets
`backtest.constraints.gross_exposure` inherits every other constraint. `resolve_strategy` returns
the three resolved dataclasses.

`specs/champions.yaml` is the **risk-only book set** (since 2026-09-24): four minimum-variance
books on the default risk model, with `LO minvar tradable` the candidate for deployment, and equal
weight beside them as the bar. Its six `macro_kalman` alpha rows were removed that day by the owner's
decision — the estimator has no measurable forecast power and the audit found its implementation
defective (see [`docs/decisions.md`](docs/decisions.md), *Return estimators*). The trading node
still runs the old champion, `GE 1.25 RA3` on `macro_kalman`, from `main` until the deployment is
decided; this branch's file is not what trades. The example below is the *old* champion spec, kept
because it shows how a spec's pieces fit together; the file on disk is shorter:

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
      # the NAMED block only — the sub-industries never take it and
      # `gamma_calm_pca` stays null, which means no calm term there
      # (2026-09-20, the "simple model").
      factor_cov:
        method: vix
        gamma_named: 1.25
        gamma_pca: 0.75
        corr_shrink: 0.10         # 0.15 until the 2026-09-24 re-fit (rule 2)
        gamma_calm_named: 3.0     # 2.5 until the 2026-09-24 re-fit (rule 2)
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

The file on disk uses current-style keys throughout, as above. Older specs under `specs/` still use
the pre-rework spelling (`method: data_factor_model`, `factors: { n_factors: 10 }`), which the loader
maps. The legacy keys it still accepts are `method: data_factor_model` -> `pca`, `factors.n_factors`
-> `factor_model.n_factors`, `shrinkage.jse_pc1` / `shrinkage.shrink_all_pcs` -> `factor_model.*`, `factor_cov.gamma_resid` ->
`factor_cov.gamma_pca` (with a warning), `poet_C` / `poet_n_resid_factors` ->
`residual.C` / `residual.n_factors`, `exposure.method: pca_raw` -> `raw`, `exposure.burn_in` ->
`backtest.warmup_weeks` (with a deprecation warning, unless `backtest.warmup_weeks` is already set
explicitly), and `price_source: ibkr` -> `yfinance` with a warning. Unrecognised keys under
`covariance:` are collected into `covariance.params`, and
those under each of its five component blocks (`factor_model`, `exposure`, `factor_cov`,
`idiosyncratic`, `residual`) into that block's own `params` — both are handed to the custom
implementation's `__init__`, and a key it does not accept is dropped with a warning naming it.
Unrecognised keys under `returns:` are folded into `returns.params`; unrecognised keys anywhere else
are dropped silently (`factors.selection` in `specs/champion_sweep.yaml`, for instance, does nothing).

### Schema defaults

Generated from the dataclasses in [`pipeline/specs/schema.py`](pipeline/specs/schema.py). Override
only what differs.

| Section | Keys and defaults |
| --- | --- |
| `data` | `source: "sp500"`, `path: null`, `start_date: "2010-01-01"`, `use_historical_constituents: false`, `max_weekly_return: 1.0`, `price_source: "yfinance"`, `alpaca_paper: true`, `fred_api_key: null`, `fred_series: null`, `availability_lag: true` — read FRED series by publication date (see *Macro* under the data section) |
| `covariance` | `method: "characteristic"`, `params: {}` |
| `covariance.factor_model` | `method: "pca"`, `n_factors: 5`, `jse_pc1: false`, `shrink_all_pcs: false`, `half_life: null`, `q_scale: 0.0001`, `a_diag: 1.0`, `styles: null`, `beta_shrink: 0.5`, `industries: true`, `industry_min_members: 5`, `pca_variance: "debiased"`, `exposure_timing: "lagged"`, `params: {}` — `n_factors` is K (the total factor count) for `pca`-family models and k (the residual PCA count) for `characteristic`; specs that want a 10-factor PCA model set it explicitly. `styles: null` is the default **five** (`beta`, `momentum`, `reversal`, `volatility`, `rate_beta`) and `industries: true` adds the GICS sub-industry dummy block, both **since 2026-09-19** — that is `K_char = 1 + 12 + 5 + 38 = 56` on the real universe, against 17 before. A spec that wants the older, narrower model — every historical comparison under `specs/` does — pins `industries: false` and `styles: [beta, momentum, reversal, volatility]`, which is also what a run with no macro panel needs, since `rate_beta` is the one style that reads one. See [the characteristic model](#the-characteristic-small-barra-model) for why both are defaults and what the standing survivorship caveat is. `pca_variance: debiased` replaces the residual PCA block's in-sample eigenvalues by what each direction is worth out of sample and hands the difference back to `D` — **on by default since 2026-09-20**, as one of the four fields of the "simple model" (see [*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20) and [where the residual variance goes](#where-the-residual-variance-goes-d-or-the-residual-pca-block-measured-2026-09-20)). It is read only by the `characteristic` model; `pca_variance: sample` restores the pre-2026-09-20 split, which every historical comparison spec under `specs/` pins. `exposure_timing` (**2026-09-21**) is which week's exposures the weekly cross-sectional regression reads: `lagged` (**the default since 2026-09-21**) is the Barra/Fama-MacBeth convention `r_t` on `X_{t-1}`, exposures and weights both; `contemporaneous` is what the model did before that date, `r_t` on `X_t`, which lets `reversal` — a trailing four-week return *including* week t — sit inside its own regressor. It is a correctness switch rather than a knob and the forecast (`loadings = X_T`) is the same under both; every historical comparison spec under `specs/` pins `contemporaneous` because its rows were scored before the flip. A third value `lagged_styles`, which lagged only the five style columns, was measured and removed with the flip. See [exposure timing](#exposure-timing-exposure_timing-2026-09-21) below and `specs/exposure_timing_compare.yaml`. Further styles exist and are **off** by default — `size` (log market cap) and `value` (book-to-market), both from the SEC EDGAR slice `fundamentals.parquet` joined by *filing* date (priced in `specs/archive/fundamentals_compare.yaml`), and the six annual 10-K styles (`specs/alpha_fundamentals.yaml`); see [the fundamental styles](#the-fundamental-styles-off-by-default) |
| `covariance.exposure` | `method: "raw"`, `q_scale: 0.0001`, `a_diag: 1.0`, `params: {}` |
| `covariance.factor_cov` | `method: "vix"`, `eig_shrink: "nonlinear"`, `corr_shrink: 0.1`, `corr_eig_shrink: "none"`, `corr_eig_exempt_leading: true`, `window: 63`, `n_factors: null`, `ridge_alpha: 0.0`, `half_life: null`, `gamma: 1.0`, `gamma_named: 1.25`, `gamma_pca: 0.75`, `gamma_calm: null`, `gamma_calm_named: 3.0`, `gamma_calm_pca: null`, `knot_calm: 1.0`, `width_calm: 0.1`, `industry_cov: "diagonal"`, `params: {}` — **`vix` at `gamma_named: 1.25` / `gamma_pca: 0.75` is the default since 2026-09-18**; `method: "sample"` restores the plain sample covariance. `vix`'s exponents on the VIX ratio are one per *block of F*: `gamma_named` over the named characteristic factors (and the sub-industry block), `gamma_pca` over the residual PCA factors (`gamma_pca` was `gamma_resid` until 2026-09-18; the loader still accepts the old name with a warning). Neither touches `D`, which the VIX never scales. `gamma` is what a factor model with no blocks (plain PCA) uses, and what either block exponent falls back to when `null`. `gamma_calm` (all blocks) / `gamma_calm_named` / `gamma_calm_pca` with `knot_calm` and `width_calm` steepen the response below a calm knot — **on by default since 2026-09-20, over the named block only, at `gamma_calm_named: 3.0` since the 2026-09-24 re-fit on the live model (2.5 before)**: the sub-industry block never takes `gamma_calm_named` and `gamma_calm_pca` stays `null`, so those two keep one straight line on both sides of the knot. `eig_shrink: nonlinear` (Ledoit-Wolf 2020 on a full block's eigenvalues, the leading one kept) is **on by default since 2026-09-20**; `corr_shrink` (the same block's correlations pulled toward the identity, variances untouched) was on at 0.15 from 2026-09-20 and is **0.10 since the 2026-09-24 re-fit** (see [the re-fit](#re-fitted-on-the-live-model-2026-09-24)); `eig_shrink: "none"` with `corr_shrink: 0.0` and `gamma_calm_named: null` is the pre-2026-09-20 estimator bit for bit. `corr_eig_shrink: "nonlinear"` is the per-direction version of `corr_shrink` and an **instrument that stays off** (see "Per-direction correlation shrinkage" below). `corr_shrink` and `corr_eig_shrink` reach `sample` and `vix`; `eig_shrink` also reaches `macro`; the exponents are `vix`-only. Every exponent, the calm hinge and `corr_shrink` were **re-scored as one family on 2026-09-21** after the exposure-timing fix and none of them moved then; the two named-block constants were re-fitted on 2026-09-24 on the risk-only candidate — see [the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21). `half_life: null` on `vix` means no decay at all (a plain sample base `F`); it is a hand-set constant wherever it is set and has never been fitted. `industry_cov` is the shape of `F` over the characteristic model's sub-industry block: `diagonal` gives the sub-industries their own diagonal-only block, `full` folds them into the named block and was priced on 2026-09-19 and rejected (`Factor Bias Max` 21.6 against 2.0). Removed options (`ledoit_wolf`, `ewma` / `ogarch` / `dcc`, `gamma_tail*`, `gamma_market`, `gamma_industry`, `regime_*`) are in [`docs/decisions.md`](docs/decisions.md) |
| `covariance.idiosyncratic` | `method: "garch"`, `p: 1`, `o: 1`, `q: 1`, `refit_freq: 13`, `weekly_scale: null`, `scale_shrink: 0.5`, `n_jobs: -1`, `shrink: "none"`, `shrink_q: 0.1`, `shrink_groups: "sector_vol"`, `params: {}` — `shrink: group` turns on the cross-sectional shrinkage of D described below; `none` (the default) leaves D exactly as the estimator produced it. `scale_shrink` is how much of the measured daily -> weekly variance scale is the stock's own ratio rather than the panel's median (a declared field since 2026-09-20; it was reachable as `params.scale_shrink` before, at the same default) |
| `covariance.residual` | `method: "none"`, `C: 0.5`, `n_factors: null`, `params: {}` |
| `covariance.sector_stress` | `enabled: false`, `lookback: 52`, `scale: 1.0`, `cap: 3.0` |
| `returns` | `method: "risk_only"`, `frequency: "weekly"`, `basis: null`, `params: {}` — the default was `bl` until it was removed (2026-09-25); no spec relied on it |
| `returns.basis` | `null` = the risk model's own factors. Otherwise a `FactorModelSpec`, same keys as `covariance.factor_model` |
| `backtest` | `strategy: "meanvar"`, `window_type: "rolling"`, `window_weeks: 260`, `rebalance_freq: 1`, `warmup_weeks: 104`, `risk_aversion: 3.0`, `tc_penalty: 0.0`, `l2_reg: 0.0`, `tax_multiplier: 1.0`, `holding_threshold_weeks: 52`, `max_stale_days: 1`, `terminal_return: 0.0` (what a held position earns in the week its feed stops for good; see [*Terminal returns*](#terminal-returns)) — a name is bought only if it has a daily price on the rebalance date or at most `max_stale_days` trading days before it (see step 1 of [*How one rebalance step works*](#how-one-rebalance-step-works)) |
| `backtest.constraints` | `long_only: true`, `dollar_neutral: false`, `max_position: 0.05`, `min_position: null`, `gross_exposure: null`, `factor_exp_limit: null`, `turnover_limit: 0.3` — `factor_exp_limit` is off by default (meaningless for a factor model with a market intercept column, see below); set it explicitly for a PCA-family model that wants it |
| `backtest.dynamic_ra` | `enabled: false`, `gamma: 2.0`, `cap: 20.0`, `floor: 0.0` |
| `backtest.eligibility` | `min_history_weeks: 156`, `max_missing: 0.2`, `min_price: null`, `exclude_unclassified: false` (a sensitivity switch: drop names with no sector in today's GICS table; see *Historical classifications* under [Data](#data)) — judged at each rebalance date on the data up to it (audit A09; see *Universe and eligibility* under [Data](#data)). `data.min_price` moved here on 2026-09-30 and is off by default because the price panel is split-adjusted back from today |
| `backtest.costs` | `bps_per_side: 5.0`, `borrow_bps_per_year: 30.0` — debited from the realised returns (see [*Costs in the P&L*](#costs-in-the-pl)); **5 bp per side is a large-cap assumption** (half-spread plus commission for S&P 500 names at modest size) and is optimistic for anything smaller, larger or stressed; 30 bp a year is general-collateral borrow on the short gross exposure. Both 0 reproduce the gross series. Not the optimizer's `tc_penalty`, which never reaches the P&L |
| `evaluation` | `benchmark: "spy"`, `extra_benchmarks: []`, `rank_by: "Info Ratio"`, `risk_free: "treasury_3m"`, `holdout_start: null` — `holdout_start` is a date that splits the OOS sample into a selection and a holdout window; `null` is a single full-sample evaluation, unchanged from before the field existed. See [*Selection and holdout windows*](#selection-and-holdout-windows) |

`min_position: null` means `-max_position` when `long_only: false`. Four `DataSpec` fields exist in
the schema but are not read by `run_experiment.py`: `source`, `path`, `fred_api_key` and
`fred_series` — the FRED key and series list come from `DataConfig`
([`pipeline/data/config.py`](pipeline/data/config.py)) instead.


#### Champions, net of costs (2026-09-30)

`specs/champions.yaml` rerun after the economics-and-eligibility batch: costs in the P&L (5 bp per
side, 30 bp a year borrow), point-in-time eligibility, the investable `EW_Bench`, checked solves and
finished weeks only (the partial week of 2026-09-25 is out). **The primary numbers are net**;
gross in the second column. In brackets, the gross closing run of 2026-09-24 (the next table).
No solver fallbacks: every book passed its constraint checks on the first solver.

| row | Sharpe (net) | Sharpe (gross) | Ann. Vol | Max DD | Avg Turnover | Forced | Cost %/yr | Break-even bps | IR vs floor | Vol Bias | QLIKE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `LO minvar tradable` (candidate, the floor) | **0.777** | 0.808 (0.801) | 13.13 (13.13) | -27.40 (-27.36) | 30.45 (30.29) | 0.60 (0.59) | 0.40 | 108.5 | — | 0.968 (0.970) | 1.470 (1.501) |
| `LS minvar GE 1.25` | 0.768 | 0.802 (0.794) | 13.08 (13.08) | -27.61 (-27.75) | 31.15 (31.01) | 0.64 (0.63) | 0.44 | 104.1 | -0.089 | 0.982 (0.983) | 1.416 (1.400) |
| `LO minvar unconstrained` | 0.732 | 0.785 (0.772) | 12.69 (12.71) | -23.67 (-23.91) | 51.80 (51.53) | 0.03 (0.04) | 0.68 | 59.0 | -0.344 | 0.983 (0.984) | 1.531 (1.567) |
| `LS minvar unconstrained` | 0.799 | 0.893 (0.877) | 12.67 (12.66) | -22.25 (-21.72) | 80.12 (79.08) | 0.11 (0.11) | 1.20 | 43.9 | -0.017 | 1.008 (1.008) | 1.540 (1.576) |
| `EW` (the bar) | 0.722 | 0.725 (0.723) | 17.65 (17.65) | -37.67 (-37.67) | 4.17 (4.15) | 0.09 (0.09) | 0.05 | 994.7 | 0.254 | — | — |

Costs change the order: gross, `LS minvar unconstrained` led (0.893); net, it pays 1.20% a year
for 80% turnover per rebalance and its break-even is 44 bp per side, so it falls to 0.799 and its
IR against the candidate turns negative. The candidate pays 0.40% a year and survives up to
108 bp per side before its excess return over T-bills is gone. Break-even is per side on every
ledger trade, borrow held at 30 bp.

**Rerun after the second closing batch (2026-09-30):** macro release calendars, DD's 2019-06-03
correction, recycled-symbol columns blanked, A11. Net / gross Sharpe: candidate `LO minvar
tradable` **0.781** / 0.811 (vol 13.13, max DD -27.40, turnover 30.44, 0.40%/yr, break-even
109.1 bp, Vol Bias 0.967, QLIKE 1.468); `LS minvar GE 1.25` 0.764 / 0.798 (IR vs floor -0.144);
`LO minvar unconstrained` 0.738 / 0.792 (-0.329); `LS minvar unconstrained` 0.794 / 0.888
(-0.040, 1.20%/yr, break-even 43.5 bp); `EW` 0.722 / 0.725. The order is unchanged and no solve
fell back. The sensitivity table below predates this rerun. After the IR/TT relabel (same day,
*Symbols that moved*): candidate 0.781 / 0.812 (QLIKE 1.492); `LS minvar GE 1.25` 0.766 (IR vs
floor -0.134); `LO minvar unconstrained` 0.739 (-0.328); `LS minvar unconstrained` 0.790
(-0.047); `EW` 0.722 (0.250). After the renamed-company and iShares-code relabels (same day,
*Renamed companies and iShares codes*), with 27 more active names in 2014 (348 -> 375), 30 in
2017 (399 -> 429), 17 in 2020 (444 -> 461): candidate net / gross **0.757** / 0.787 (vol
13.17, max DD -27.63, turnover 30.46, Vol Bias 0.967, QLIKE 1.452); `LS minvar unconstrained`
0.763; `LS minvar GE 1.25` 0.738; `LO minvar unconstrained` 0.699; `EW` 0.716. The candidate
holds the newly priced members (ELV, RTX, META, HON, LIN, ...) at 5.4% of the book on average.
After the 2026-12-14 data fixes (*Renamed companies with no column yet*, *Columns that held a
different company*, the ISIN-mapped iShares codes under *Constituents*), with 5 more active
names in 2014 (375 -> 380), 2 in 2017, 4 in 2020: candidate net / gross **0.762** / 0.792 (vol
13.17, max DD -27.66, turnover 30.31, Vol Bias 0.964, QLIKE 1.450); `LS minvar unconstrained`
0.764 (IR vs floor -0.064); `LS minvar GE 1.25` 0.748 (-0.095); `LO minvar unconstrained` 0.700
(-0.420); `EW` 0.710 (0.253). Through 2014-04 the candidate holds the members the parser used to
drop or that were priced as another company (Express Scripts, Apple, Mosaic, Vertex, BB&T, ...)
at 2.0% of the book.

**Two measured limitations** (`specs/champions_sensitivity.yaml`, the candidate's row reproduces the
table above exactly):

| candidate variant | Sharpe (net) | Max DD | Ann. Vol | Vol Bias | QLIKE |
|---|---|---|---|---|---|
| as above (`terminal_return: 0.0`, all names) | 0.777 | -27.40 | 13.13 | 0.968 | 1.470 |
| every stop at -30% (`terminal_return: -0.30`) | 0.771 | -27.40 | 13.14 | 0.968 | 1.462 |
| unclassified names excluded (`exclude_unclassified: true`) | 0.811 | -27.51 | 13.15 | 0.969 | 1.432 |

*Delisting returns.* Only four held positions ever lost their feed between rebalances — HOLX, EQR
and AVB (the 2026 vendor-stale names, not delistings) and ESRX (acquired by Cigna in 2018), 3.3% of
the book in total; a name that leaves the index is sold at a real price at the next rebalance
(`exit`) before its feed ends. Charging -30% to all four costs 0.006 of Sharpe and nothing in
drawdown; on `EW` 0.001. That is the upper bound on the terminal-return assumption. It does not
bound the larger survivorship gap: 279 names in the membership history had no vendor prices at
all; after the 2026-09-30 relabels (*Renamed companies and iShares codes*, Data section) 194
symbols remain that are gone (acquired, merged, failed) and never enter the universe, about 101
per snapshot in 2014 and 35 in 2020.

*Historical classifications.* 12% of the active names (19.8% in 2014, 3.6% in 2026) have no sector in
today's GICS table. Excluding them *raises* the candidate's Sharpe by 0.034 and leaves its vol and
calibration unchanged (Vol Bias 0.968 -> 0.969, QLIKE 1.470 -> 1.432); the names that later left the
index were, on this sample, a drag. Excluding them is a survivorship choice of its own, so it stays
a sensitivity, not a default.

**Champion numbers, closing run of the audit batch (2026-09-24).** The panel repaired (partial
vendor days dropped, so it ends 2026-09-24; Berkshire and Brown-Forman members historically through
`TICKER_ALIASES`) and the constants at rule 2's `corr_shrink: 0.10`, `gamma_calm_named: 3.0` (see
[the re-fit](#re-fitted-on-the-live-model-2026-09-24)). Commit `e3e8d5d`; artifacts and manifest
under `audit/2026-09-24/artifacts/after/champions_final/`. Calm and top-decile bias are
sqrt(mean(r^2/s2)) on the first held week, buckets of the VIX ratio (`scripts/bucket_bias.py`). In
brackets, the data-refresh run (the next table), where it had the column:

| row | Sharpe | Ann. Vol | Max DD | Avg Turnover | Forced | IR vs floor | Vol Bias | calm Q1 bias | top-decile bias | MZ slope | QLIKE | % Out [0.8,1.25] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `LO minvar tradable` (candidate, the floor) | 0.801 (0.789) | 13.13 (13.17) | -27.36 (-27.78) | 30.29 (30.29) | 0.59 (0.73) | — | 0.970 (0.982) | 0.943 | 1.013 | 1.131 | 1.501 (1.537) | 24.9 (23.1) |
| `LS minvar GE 1.25` | 0.794 (0.796) | 13.08 (13.10) | -27.75 (-27.40) | 31.01 (31.25) | 0.63 (0.80) | -0.070 (0.017) | 0.983 (1.004) | 0.981 | 1.014 | 1.219 | 1.400 (1.470) | 25.6 (25.6) |
| `LO minvar unconstrained` | 0.772 (0.764) | 12.71 (12.72) | -23.91 (-23.64) | 51.53 (52.58) | 0.04 (0.03) | -0.273 (-0.218) | 0.984 (1.004) | 0.955 | 1.001 | 1.008 | 1.567 (1.638) | 24.6 (24.2) |
| `LS minvar unconstrained` | 0.877 (0.858) | 12.66 (12.67) | -21.72 (-21.89) | 79.08 (92.45) | 0.11 (0.13) | 0.116 (0.076) | 1.008 (1.060) | 1.036 | 1.062 | 1.466 | 1.576 (1.582) | 27.0 (12.8) |
| `EW` (the bar) | 0.723 (0.723) | 17.65 (17.67) | -37.67 (-37.71) | 4.15 (4.15) | 0.09 (0.09) | 0.224 (0.233) | — | — | — | — | — | — |

No solver fallbacks, and the candidate holds no name without a daily price within `max_stale_days`
of any of its 332 rebalances. The candidate is inside 0.06 of 1 in the calm quintile, the stress
decile and pooled, with an MZ slope of 1.13. What is left on it is the middle of the VIX range
(Q3 0.81, Q4 1.08), and on `LS minvar unconstrained` an MZ slope of 1.47. These are gross-return
backtests.

**Champion numbers after the data refresh (2026-09-24).** `--update-data` with no FRED key (macro
skipped, cached panel kept): the price panel now runs to 2026-09-24 (its index carries one
spurious 2026-09-25 row, a single BRIXX print), `BNY` has its own vendor history from 2010-01-04
and the `BK -> BNY` splice is that column (weekly returns continuous, +3.1% the week of the
2026-05-21 ticker change), one membership snapshot (2026-09-24) was appended from the current
list, and nine current members enter the clean universe (665 -> 674: BE, CASY, ECHO, FERG, FLEX,
MRVL, P, VEEV, VMRK). In brackets, the same code before the refresh (the next table):

| row | Sharpe | Ann. Vol | Max DD | Avg Turnover | Forced | IR vs floor | Vol Bias | QLIKE | % Out [0.8,1.25] |
|---|---|---|---|---|---|---|---|---|---|
| `LO minvar tradable` (candidate, the floor) | 0.789 (0.789) | 13.17 (13.09) | -27.78 (-27.50) | 30.29 (30.40) | 0.73 (0.72) | — | 0.982 (0.984) | 1.537 (1.541) | 23.1 (22.9) |
| `LS minvar GE 1.25` | 0.796 (0.819) | 13.10 (13.01) | -27.40 (-26.94) | 31.25 (31.39) | 0.80 (0.83) | 0.017 (0.158) | 1.004 (1.007) | 1.470 (1.463) | 25.6 (25.7) |
| `LO minvar unconstrained` | 0.764 (0.777) | 12.72 (12.80) | -23.64 (-24.33) | 52.58 (53.39) | 0.03 (0.03) | -0.218 (-0.130) | 1.004 (1.010) | 1.638 (1.526) | 24.2 (25.4) |
| `LS minvar unconstrained` | 0.858 (0.979) | 12.67 (12.62) | -21.89 (-20.94) | 92.45 (94.34) | 0.13 (0.13) | 0.076 (0.335) | 1.060 (1.057) | 1.582 (1.493) | 12.8 (11.1) |
| `EW` (the bar) | 0.723 (0.727) | 17.67 (17.68) | -37.71 (-37.71) | 4.15 (4.17) | 0.09 (0.09) | 0.233 (0.243) | — | — | — |

No solver fallbacks. The candidate's numbers barely move; the long-short books move most, which
is the nine added names entering the full-sample universe (today's members given their whole price
history, the standing A09 caveat) more than the five new weeks.

**Champion numbers after the constants re-fit's rule 1 (2026-09-24, `corr_shrink: 0.0`,
`gamma_calm_named: 2.0`, since replaced by rule 2's 0.10 / 3.0; see [the re-fit](#re-fitted-on-the-live-model-2026-09-24)).** Same data as
the tables below. In brackets, the run before the re-fit (the next table):

| row | Sharpe | Ann. Vol | Max DD | Avg Turnover | Forced | IR vs floor | Vol Bias | QLIKE | % Out [0.8,1.25] |
|---|---|---|---|---|---|---|---|---|---|
| `LO minvar tradable` (candidate, the floor) | 0.789 (0.801) | 13.09 (13.04) | -27.50 (-27.33) | 30.40 (30.43) | 0.72 (0.57) | — | 0.984 (0.923) | 1.541 (1.526) | 22.9 (24.3) |
| `LS minvar GE 1.25` | 0.819 (0.829) | 13.01 (13.00) | -26.94 (-27.43) | 31.39 (31.07) | 0.83 (0.62) | 0.158 (0.168) | 1.007 (0.933) | 1.463 (1.433) | 25.7 (24.6) |
| `LO minvar unconstrained` | 0.777 (0.800) | 12.80 (12.70) | -24.33 (-24.37) | 53.39 (51.86) | 0.03 (0.03) | -0.130 (-0.120) | 1.010 (0.934) | 1.526 (1.544) | 25.4 (24.3) |
| `LS minvar unconstrained` | 0.979 (0.965) | 12.62 (12.58) | -20.94 (-21.99) | 94.34 (75.99) | 0.13 (0.11) | 0.335 (0.371) | 1.057 (0.946) | 1.493 (1.552) | 11.1 (23.6) |
| `EW` (the bar) | 0.727 (0.727) | 17.68 (17.68) | -37.71 (-37.71) | 4.17 (4.17) | 0.09 (0.09) | 0.243 (0.239) | — | — | — |

No solver fallbacks. All four minvar books move toward a Vol Bias of 1 (0.923-0.946 -> 0.984-1.057);
the candidate gives up 0.012 of Sharpe for it.

**Champion numbers, risk-only book set (2026-09-24, macro rows removed).** A fresh
`specs/champions.yaml` run on the same code and data as the table after it, with the six
`macro_kalman` rows removed and an `EW` row added. `IR vs floor` is each row's information ratio
against `LO minvar tradable`:

| row | Sharpe | Ann. Vol | Max DD | Avg Turnover | Forced | IR vs floor | Vol Bias | QLIKE | % Out [0.8,1.25] |
|---|---|---|---|---|---|---|---|---|---|
| `LO minvar tradable` (candidate, the floor) | 0.801 | 13.04 | -27.33 | 30.43 | 0.57 | — | 0.923 | 1.526 | 24.3 |
| `LS minvar GE 1.25` | 0.829 | 13.00 | -27.43 | 31.07 | 0.62 | 0.168 | 0.933 | 1.433 | 24.6 |
| `LO minvar unconstrained` | 0.800 | 12.70 | -24.37 | 51.86 | 0.03 | -0.120 | 0.934 | 1.544 | 24.3 |
| `LS minvar unconstrained` | 0.965 | 12.58 | -21.99 | 75.99 | 0.11 | 0.371 | 0.946 | 1.552 | 23.6 |
| `EW` (the bar) | 0.727 | 17.68 | -37.71 | 4.17 | 0.09 | 0.239 | — | — | — |

The four minvar rows reproduce the previous run exactly (0 difference on every metric), which is
what removing rows that share nothing with them should do. `EW` has no risk forecast to score.

**Champion numbers after the 2026-09-24 audit fixes and the availability batch** (the last run with
the macro rows; `GE 1.25 RA3` is what the trading node still runs). A fresh
`specs/champions.yaml` run (commit `858d51e`) with everything in TODO.md's *Audit 2026-09-24*:
tradability tested on the daily panel as of each rebalance, the trade ledger with forced trades
outside the turnover budget, the cash start, a terminal turnover period, and FRED's VIX and 10-year
yield read one business day late. Turnover is every trade in the ledger, the first build included,
averaged over the rebalance periods plus the terminal one; `Forced` is its part no solve chose. In
brackets, the run before the availability batch (preserved, with manifests, under
`audit/2026-09-24/artifacts/before/champions/` and `.../after/champions/`):

| row | Sharpe | Ann. Vol | Avg Turnover | Forced | Vol Bias | QLIKE |
|---|---|---|---|---|---|---|
| `GE 1.25 RA3` (deployed) | 0.796 (0.792) | 21.82 (22.01) | 33.67 (33.68) | 2.00 (2.01) | 0.925 (0.938) | 1.313 (1.274) |
| `GE 1.25 RA2` | 0.821 (0.812) | 22.37 (22.46) | 33.73 (33.74) | 2.03 (2.03) | 0.926 (0.942) | 1.279 (1.261) |
| `GE 1.5 RA3` | 0.820 (0.809) | 22.07 (22.32) | 33.93 (33.97) | 2.30 (2.31) | 0.937 (0.950) | 1.305 (1.394) |
| `GE 2.0 RA2` | 0.833 (0.837) | 23.47 (23.53) | 34.50 (34.49) | 2.82 (2.81) | 0.962 (0.974) | 1.290 (1.290) |
| `GE unconstrained RA2` | 0.818 (0.807) | 24.54 (24.89) | 37.45 (37.48) | 5.01 (5.03) | 0.986 (0.997) | 1.200 (1.171) |
| `Long-only max2%` | 0.809 (0.807) | 22.04 (22.11) | 33.49 (33.50) | 1.67 (1.68) | 0.909 (0.926) | 1.360 (1.335) |
| `LO minvar tradable` (floor) | 0.801 (0.797) | 13.04 (13.09) | 30.43 (30.44) | 0.57 (0.57) | 0.923 (0.921) | 1.526 (1.538) |
| `LO minvar unconstrained` | 0.800 (0.792) | 12.70 (12.76) | 51.86 (52.67) | 0.03 (0.21) | 0.934 (0.927) | 1.544 (1.598) |
| `LS minvar GE 1.25` | 0.829 (0.825) | 13.00 (13.00) | 31.07 (31.05) | 0.62 (0.60) | 0.933 (0.927) | 1.433 (1.449) |
| `LS minvar unconstrained` | 0.965 (0.971) | 12.58 (12.57) | 75.99 (76.68) | 0.11 (0.29) | 0.946 (0.938) | 1.552 (1.507) |

No row has a solver fallback. On the floor no rebalance holds a name without a daily price within
`max_stale_days` of the date (0 of 332). The lag alone was measured on the floor: the same run with
`data.availability_lag: false` gives Sharpe 0.797, vol 13.09, Vol Bias 0.921, QLIKE 1.538 against
0.801, 13.04, 0.923, 1.526 with it, so the lag is a small improvement there, not a cost. These are
gross-return backtests: trading costs are not deducted. `GE 1.25 RA3` still does not clearly beat
the floor on Sharpe, and four other mean-variance rows are above it; one pairwise comparison does
not settle alpha selection (see TODO.md).

Every Sharpe, bias and turnover figure quoted in the dated sections below was measured before these
fixes, on the forward-filled accounting and a GARCH cache that could serve one factor model's fits
to another; compare them with each other, not with runs made after 2026-09-24.

### What runs, what is an instrument, and what was removed

The **defaults** are what `specs/champions.yaml` runs: the characteristic risk model with the
VIX-scaled "simple model" factor covariance, GARCH specific risk, and `risk_only` (no return
signal; `macro_kalman` was disabled there on 2026-09-24 and stays registered). Everything below the defaults falls into one of two
groups.

**Instruments** — built, scored, *not* adopted, and kept because they answer a question the
defaults cannot. Each is off unless a spec turns it on:

| Option | What it is for |
| --- | --- |
| `factor_cov.corr_eig_shrink: nonlinear` | per-direction shrinkage of the named block's correlations (see "Per-direction correlation shrinkage") |
| `idiosyncratic.shrink: group` | Barra USE4 specific-risk shrinkage of D toward its sector x volatility group |
| `sector_stress` | per-sector macro stress on D |
| `factor_model.styles`: `size`, `value`, and the six annual 10-K styles | optional fundamental styles from the EDGAR slice |
| `residual: poet` | POET residual factors stacked on the factor block |
| `factor_model.jse_pc1` / `shrink_all_pcs` | James-Stein shrinkage of a PCA model's own eigenvectors |
| `factor_cov.method: sample \| macro`, `exposure: ols \| kalman`, `pca`, `pca_kalman`, `hybrid_fwl` | the earlier risk models, kept registered as comparison baselines |
| alpha diagnostics, standing tests, `evaluation.holdout_start`, `scripts/` | the evaluation machinery (see *Outputs*) |

**Removed** (2026-09-25) — built, scored and rejected, then deleted so that what is left is what
runs: Ledoit-Wolf linear shrinkage, the `ewma` / `ogarch` / `dcc` factor covariances, the VIX tail
hinge, the market / industry exponent splits, the regime layer, the k-frame presentation, the SIC
sector fallback, the `vra` calibration, and the `bl`, Kalman-family, `luenberger`,
`adaptive_filter` and `l1_adaptive` return estimators. [`docs/decisions.md`](docs/decisions.md)
has one line per option: what it was, the number that rejected it, and the commit where it was
scored. The specs that scored them are under [`specs/archive/`](specs/archive/README.md) and are
not runnable.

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
[`macro_kalman`](pipeline/returns/macro_kalman.py) also uses.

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
| `FactorCovEstimator` | `factor_cov` | `sample`, `macro`, `vix` | Estimates `F` |
| `IdioVarEstimator` | `idiosyncratic` | `garch`, `sample` | Estimates `D_diag` and the weekly residual-variance panel; `shrink: group` then shrinks `D_diag` across the cross-section |
| `ResidualStructure` | `residual` | `none`, `poet` | Optionally absorbs residual structure into extra stacked factors |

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
  what it does. It is the only variant of the nine `specs/archive/timing_compare.yaml` scored that raised the
  forecast's correlation with realized variance and the only one that held its ranking across the
  COVID split. `method: "sample"` restores the plain sample covariance described next.
- **`sample`** is the sample covariance of the window's factor returns, block-aware, with optional
  shrinkages of a full block — `eig_shrink: nonlinear` (Ledoit-Wolf 2020, on the eigenvalues,
  described in [*Shrinking a full block of F*](#shrinking-a-full-block-of-f-linear-vs-nonlinear-measured-2026-09-20)
  below) and `corr_shrink` (the correlations, variances untouched). Each is applied *inside* each
  full block, never to a diagonal-only block (which is diagonal by construction) and never across
  blocks; both are on by default (2026-09-20). **`macro`** starts there and rescales the leading
  factor *variances* by a rolling regression of factor variances on weekly macro first differences,
  keeping the correlations fixed. An equal-weighted `sample` over 104 weeks gets the *level* of
  factor risk roughly right and its *variation* almost not at all (Mincer-Zarnowitz slopes of
  0.04-0.65 on the regression suite); the trailing time-varying alternatives — `ewma`, and GARCH
  variances with EWMA (`ogarch`) or DCC (`dcc`) correlations — were built and scored against `vix`
  and removed ([`docs/decisions.md`](docs/decisions.md)).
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
  (below). `specs/archive/timing_compare.yaml` picked `gamma: 0.5` first, on three base rows; the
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
  `specs/exponent_refit_1.yaml` / `specs/archive/exponent_refit_2.yaml` and both exponents are kept again,
  on better evidence than the half-disagreement: every lower value buys its pooled calibration by
  under-forecasting the tail, and 1.25 is the only setting with both alpha rows' stress quintile and
  top decile inside [0.95, 1.05]. The reason one number cannot come down is that it is three — the
  market column's own `g*` is 1.22 where the tilts' is 0.92 — see
  [the exponent refit](#the-post-timing-fix-exponent-refit-the-family-re-scored-and-nothing-moves-2026-09-21).

  **A steeper response below a calm knot, on by default over the named block (2026-09-20).** The
  calm end of the curve has its own error. With the named
  block's correlation error corrected the market factor's forecast bias is **0.52 in the calmest
  quintile of `r` against 0.99 in the stressed one**, and the alpha rows sit at 0.77-0.81 in Q1:
  the equal-weighted 104-week base `F` still carries the stress weeks behind a calm window, and the
  response *below* the knot is too weak to take them out — at a typical calm ratio of 0.72 the
  multiplier is `0.72 ** 1.25 = 0.66` where the realized variances ask for about half. Raising
  `gamma_named` outright would buy that by breaking the tail, the one end already calibrated, so
  the correction is a one-sided softplus hinge below a calm knot:

  ```
  phi_k(x) = g_k x - (g_calm_k - g_k) wc softplus((x0c - x) / wc),   softplus(z) = log(1 + e^z)
  S = diag(exp(phi_k(x) / 2)),   F_t = S F_base S,   x = log r,   x0c = log(knot_calm),   wc = width_calm
  ```

  `phi_k` has two slopes — `g_calm_k` far below the calm knot, `g_k` above it. `g_calm_k >= g_k`
  makes the calm side steeper, which is a **concave** bend there (the discount grows with how calm
  the week is), while the slope stays between `g_k` and `g_calm_k` throughout, so the multiplier is
  still increasing in the VIX ratio. It is the same diagonal rescaling as the block exponents, so
  correlations, zeros and the block structure survive it. `knot_calm: 1.0` — the VIX exactly at its
  own window median, where the multiplier is 1 — is the natural divide and the default. The term is
  not zero at its own knot — `-(g_calm - g) wc log 2`, which at `wc = 0.1` and an excess of 1.25 is
  a 0.92x on the variance at `r = 1`, decaying to 0.99x by `r = 1.35`. `gamma_calm` covers every
  block and `gamma_calm_named` / `gamma_calm_pca` one each, every one falling back to `gamma_calm`
  and then to that block's own `g_k` — which is no correction at all and reproduces the linear
  estimator *term by term* on that block. The sub-industry block has no field of its own: it takes
  `gamma_calm` if that is set and never `gamma_calm_named`. The default is `gamma_calm_named: 3.0`
  (2.5 until the 2026-09-24 re-fit) alone, so only the market + sector + style block is steepened: the sub-industry dummies are
  *under*-forecast in calm weeks (pooled bias 1.10) where the market is over-forecast (0.62), and
  the residual PCA block's own fitted calm slope asks for no steepening.
  `scripts/vix_gamma_fit.py` reports the fitted calm-side slope per block and
  `specs/simple_model_compare.yaml` scores it; see
  [*The two constant errors of the named block*](#the-two-constant-errors-of-the-named-block-corr_shrink-and-gamma_calm-measured-2026-09-20).

  A convex tail hinge above a stress knot (`gamma_tail`), separate exponents for the market column
  and the sub-industry block (`gamma_market`, `gamma_industry`) and a two-state regime layer on the
  named variances (`regime_method`) were all built on this estimator, scored and removed; see
  [`docs/decisions.md`](docs/decisions.md).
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
#### Shrinking a full block of F: linear vs nonlinear (measured 2026-09-20)

These settings shrink a *full* block of `F` — under the default characteristic model that is the
18 x 18 named block (market + 12 sectors + 5 styles); the 38 sub-industries and the 5 residual PCs
are diagonal-only and none of them touches those. The first two answer the same question about the
block's **eigenvalues**; the linear one was measured here, rejected and removed on 2026-09-25 (its
rows below are the record). The correlation settings compose with the nonlinear one:

| | what it does | `factor_cov` |
| --- | --- | --- |
| linear (removed) | `(1 - a) S + a mu I` — every eigenvalue moved the same fraction of the way toward the grand mean `mu = trace(S)/K`, at the analytical Ledoit-Wolf (2004) intensity (about 0.12 here) | was `ledoit_wolf: true` |
| nonlinear | keep the sample eigenvectors; replace each sample *eigenvalue* by its own asymptotically optimal value (Ledoit-Wolf 2020), with `lam_1` kept exactly | `eig_shrink: nonlinear` |
| correlations | `diag(sd) [ (1 - d) R + d I ] diag(sd)` — every *variance* exactly as it was, every off-diagonal times `1 - d`. The same matrix as `(1 - d) S + d diag(diag(S))`, which is how it is computed: PSD for free (a convex combination of the block and its own diagonal), no division by a standard deviation, and `d = 1` leaves a diagonal block | `corr_shrink: d` |
| correlations, per direction | the nonlinear shrinkage above applied to **`R`'s** spectrum instead of `F`'s, `R` renormalised to the unit diagonal afterwards and the variances put back untouched. The per-direction version of the row above, and an **instrument**: off by default, measured in [*Per-direction correlation shrinkage*](#per-direction-correlation-shrinkage-corr_eig_shrink-measured-2026-09-21-an-instrument-off-by-default) | `corr_eig_shrink: nonlinear`, `corr_eig_exempt_leading` |

`ledoit_wolf` was **rejected and removed** — this section is why ([`docs/decisions.md`](docs/decisions.md)). `corr_eig_shrink` is
**off by default and was not adopted** — the section linked in its row is why. `eig_shrink:
nonlinear` is **on by default since 2026-09-20**; `corr_shrink` was on at 0.15 from then until the
2026-09-24 re-fit set it to 0.10. `corr_shrink` is priced in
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
the one already calibrated, and the one James-Stein shrinkage of the leading eigenvector is aimed at), and removing
it before estimating the bulk keeps a spike an order of magnitude clear of everything else from
smearing the kernel density across it. It is not trace-preserving — nothing in the per-eigenvalue
oracle constrains the trace, and rescaling to enforce it would put back the uniform correction the
method exists to avoid; on the real named block the trace rises about 0.5%. The asymptotics are
rough at K = 18 and the estimator is used for its *shape*: measured over the champion calendar it
takes ranks 2-6 to 0.93-0.99 of their sample value and raises ranks 7-18 by 1.05x to 1.54x, with
`eig_shrink_min_ratio` averaging 0.89 and `eig_shrink_max_ratio` 1.55. Every step records the
ratios in `risk_diagnostics.parquet` as `eig_ratio_j` (j counting from the largest, so
`eig_ratio_1` is 1.0) plus those two extremes.

**What it does to the directions it was aimed at.** `specs/archive/eig_shrink_compare.yaml`, four base rows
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
not the eigenvalues** — see `TODO.md`. (The k-frame presentation with James-Stein shrinkage of the
leading frame vector was one attempt at that; it was scored and removed, see
[`docs/decisions.md`](docs/decisions.md).)

#### Re-fitted on the live model (2026-09-24)

**Why.** The two constants above were adopted from `specs/simple_model_compare.yaml` under the
contemporaneous exposure timing that was replaced on 2026-09-21. Re-run on the live (lagged) model,
that comparison reversed on the minimum-variance books: the candidate `LO minvar tradable`
under-forecast its own volatility (Vol Bias 0.923), the calm hinge alone scored 1.019 there and
the adopted-like row 0.925. Until this re-fit the defaults were "adopted under the old model, not
confirmed under the live one".

**How.** `specs/constants_refit.yaml`, on today's default base with nothing else pinned
(characteristic model, lagged exposures, debiased residual-PCA variances, nonlinear eigenvalue
shrinkage, `gamma_named` 1.25 / `gamma_pca` 0.75, calm hinge on the named block only):
`corr_shrink` in {0, 0.05, 0.10, 0.15, 0.25} x `gamma_calm_named` in {off, 2.0, 2.5, 3.0}, on three
risk-only books (`LO minvar tradable`, `LS minvar GE 1.25`, `LS minvar unconstrained`), 60 rows, no
solver fallbacks. Two rules were applied to this one run, and both stay in the record: **rule 1**,
written before the run, and **rule 2**, the owner's amendment after seeing what rule 1 left
unscored. **Rule 2's choice, `corr_shrink 0.10`, `gamma_calm_named 3.0`, is the default.**

**Rule 1.** The rule was written in the spec's header before the run: on the candidate, the
Vol Bias closest to 1 subject to (a) QLIKE no worse than the old default's by more than 0.02,
(b) `% Out [0.8,1.25]` no worse than the old default's, (c) on each LS book |Vol Bias - 1| no
worse than the old default's by more than 0.03; within 0.01 of the best, fewer corrections win.
`scripts/refit_select.py` applies it; the saved tables are under
`audit/2026-09-24/artifacts/after/constants_refit/`.

**Rule 1's result: `corr_shrink 0.0`, `gamma_calm_named 2.0`** (the default from 0a33771 until the
amendment, the same day). The candidate book, closest to 1 first
(`fails`: which of a / b / c the setting breaks):

| corr_shrink | calm | Vol Bias | QLIKE | % Out | LS GE 1.25 bias | LS unc bias | fails |
|---|---|---|---|---|---|---|---|
| 0.05 | 3.0 | 1.000 | 1.545 | 24.6 | 1.016 | 1.049 | b |
| 0.00 | 2.5 | 1.007 | 1.523 | 24.6 | 1.030 | 1.080 | b |
| **0.00** | **2.0** | **0.984** | **1.541** | **22.9** | **1.007** | **1.057** | **chosen** |
| 0.05 | 2.5 | 0.976 | 1.541 | 23.2 | 0.992 | 1.024 | |
| 0.10 | 3.0 | 0.971 | 1.527 | 25.4 | 0.984 | 1.005 | b |
| 0.00 | 3.0 | 1.032 | 1.524 | 27.5 | 1.054 | 1.106 | bc |
| 0.05 | 2.0 | 0.954 | 1.547 | 23.9 | 0.970 | 1.002 | a |
| 0.00 | off | 0.953 | 1.543 | 22.1 | 0.976 | 1.025 | |
| 0.10 | 2.5 | 0.948 | 1.535 | 24.3 | 0.961 | 0.981 | |
| 0.15 | 3.0 | 0.946 | 1.518 | 24.3 | 0.956 | 0.969 | |
| 0.15 | 2.5 (old default) | 0.923 | 1.526 | 24.3 | 0.933 | 0.946 | |

(the other nine settings are further from 1 and are in `selection.txt`.) The two settings closer to
1 than the winner both fail (b); within 0.01 of it only `0.05 / 2.5` is admissible, and it carries
two corrections to the winner's one.

**What the rule does not score.** Per VIX-ratio bucket on the candidate (`scripts/bucket_bias.py`,
sqrt(mean(r^2/s2)) on the first held week):

| bucket | n | old default 0.15 / 2.5 | winner 0.0 / 2.0 | neither 0.0 / off |
|---|---|---|---|---|
| all | 331 | 0.929 | 0.991 | 0.960 |
| Q1 (calm) | 67 | 0.848 | 0.875 | 0.786 |
| Q2 | 66 | 0.958 | 1.003 | 0.952 |
| Q3 | 66 | 0.773 | 0.837 | 0.817 |
| Q4 | 66 | 1.054 | 1.145 | 1.136 |
| Q5 (stress) | 66 | 0.985 | 1.063 | 1.062 |
| top decile | 34 | 0.988 | 1.080 | 1.080 |

The winner lifts the calm and middle buckets toward 1 and pays at the stress end, which moves from
calibrated (0.99) to an 8% under-forecast (1.08) — the same stress reading as no correction at all,
so the stress calibration of the old default came from `corr_shrink`. The MZ slope rises 1.02 ->
1.44 on the candidate. On the portfolios: `LO minvar tradable` Sharpe 0.801 -> 0.789,
`LS minvar GE 1.25` 0.829 -> 0.819, `LS minvar unconstrained` 0.965 -> 0.979 with its turnover
76.0 -> 94.3. These are the costs of the pre-stated rule's choice, reported beside it rather than
used to overturn it.

**Rule 2 (amended after rule 1's result, because rule 1 did not score the stress end or the
conditional slope).** Recorded, dated, in the spec's header. On the candidate, choose the setting
with the smallest *worst-of* |bias - 1| over three groups of weeks — all weeks, the calm VIX
quintile (Q1) and the top VIX decile — subject to (a) MZ slope within [0.85, 1.15], (b) QLIKE no
worse than the pre-refit default's (0.15 / 2.5) by more than 0.02, (c) on each LS book the all-weeks
bias no further from 1 than the pre-refit default's by more than 0.03; within 0.01 of the best,
fewer corrections win. "bias" is the bucket table's sqrt(mean(r^2/s2)) throughout. It was applied
to the same 60 rows, not a re-run: the run predates the 2026-09-24 panel repairs (partial vendor
days dropped, BRK-B / BF-B membership), which is acceptable for choosing a constant.
`scripts/refit_select.py` (rule 2 by default, `--rule 1` for the first) prints every row and the
candidate's table, saved as `selection_rule2.txt` beside the artifacts. The candidate, best
worst-of first (`fails`: which of a / b / c the setting breaks):

| corr_shrink | calm | all | Q1 (calm) | top decile | worst | MZ slope | QLIKE | % Out | LS GE 1.25 all | LS unc all | fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 3.0 | 1.006 | 0.974 | 1.046 | 0.046 | 1.263 | 1.545 | 24.6 | 1.025 | 1.061 | a |
| **0.10** | **3.0** | **0.977** | **0.941** | **1.016** | **0.059** | **1.128** | **1.527** | **25.4** | **0.992** | **1.016** | **chosen** |
| 0.00 | 2.5 | 1.014 | 0.940 | 1.080 | 0.080 | 1.439 | 1.523 | 24.6 | 1.039 | 1.095 | ac |
| 0.00 | 3.0 | 1.038 | 1.010 | 1.081 | 0.081 | 1.435 | 1.524 | 27.5 | 1.064 | 1.120 | ac |
| 0.15 | 3.0 | 0.951 | 0.912 | 0.988 | 0.088 | 1.022 | 1.518 | 24.3 | 0.963 | 0.979 | |
| 0.05 | 2.5 | 0.982 | 0.907 | 1.046 | 0.093 | 1.264 | 1.541 | 23.2 | 1.001 | 1.037 | a |
| 0.10 | 2.5 | 0.954 | 0.875 | 1.015 | 0.125 | 1.128 | 1.535 | 24.3 | 0.969 | 0.992 | |
| 0.00 | 2.0 (rule 1) | 0.991 | 0.875 | 1.080 | 0.125 | 1.442 | 1.541 | 22.9 | 1.016 | 1.072 | a |
| 0.15 | 2.5 (pre-refit) | 0.929 | 0.848 | 0.988 | 0.152 | 1.020 | 1.526 | 24.3 | 0.941 | 0.956 | |

(the other eleven settings have a worst-of above 0.15 and are in `selection_rule2.txt`.) The only
setting with a smaller worst-of, `0.05 / 3.0`, fails the MZ band (1.26); nothing admissible is within
0.01 of the winner, so the tie-break does not act. The winner sits near the band's upper edge
(1.13 against 1.15). Per bucket on the candidate (`bucket_bias_rule2.csv`):

| bucket | pre-refit 0.15 / 2.5 | rule 1 0.0 / 2.0 | rule 2 0.10 / 3.0 |
|---|---|---|---|
| all | 0.929 | 0.991 | 0.977 |
| Q1 (calm) | 0.848 | 0.875 | 0.941 |
| Q2 | 0.958 | 1.003 | 1.017 |
| Q3 | 0.773 | 0.837 | 0.808 |
| Q4 | 1.054 | 1.145 | 1.087 |
| Q5 (stress) | 0.985 | 1.063 | 1.009 |
| top decile | 0.988 | 1.080 | 1.016 |

Read across: `corr_shrink` is what holds the stress end (0.10 keeps the top decile at 1.02 where 0.0
lets it go to 1.08) and the steeper calm exponent puts back the level it takes off, lifting the
calm quintile to 0.94. What neither rule fixes is Q3 (0.81) and Q4 (1.09), a mid-VIX pattern no
constant here addresses. On the portfolios, from the refit run: `LO minvar tradable` Sharpe 0.801
(the same as the pre-refit default), `LS minvar GE 1.25` 0.826, `LS minvar unconstrained` 0.970 with
turnover 80.3 (76.0 pre-refit, 94.3 under rule 1).

#### The two constant errors of the named block: `corr_shrink` and `gamma_calm` (measured 2026-09-20)

Two settings correct two errors the VIX-regime diagnosis found in the 18 x 18 named block. Both
errors are *constants* — the same in every VIX bucket and in both calendar halves — which is why
the corrections are constants too, and both were measured on `specs/simple_model_compare.yaml`
(four base rows x nine settings).

**Both became defaults on 2026-09-20**, together with the two other corrections measured the same
day, and **both were re-fitted on the live model on 2026-09-24** (below): `corr_shrink` is now 0.10,
`gamma_calm_named` 3.0. The schema default is what the rest of this section calls the "simple model":

| field | default | what it does |
| --- | --- | --- |
| `factor_cov.corr_shrink` | **0.10** (0.15 until 2026-09-24) | pulls the named block's correlation matrix that fraction of the way toward the identity, every variance untouched |
| `factor_cov.gamma_calm_named` | **3.0** (2.5 until 2026-09-24) | a steeper VIX exponent below `knot_calm: 1.0`, on the **named block only** |
| (sub-industry block) | — | **no calm term** — the sub-industries never take `gamma_calm_named` and keep their plain `gamma_named` line below `r = 1` as well as above it |
| `factor_cov.gamma_calm_pca` | `null` | no calm term either: the residual PCA block stays linear at `gamma_pca: 0.75` |
| `factor_cov.eig_shrink` | **`nonlinear`** | Ledoit-Wolf (2020) on the named block's eigenvalues, the leading one kept exactly |
| `factor_model.pca_variance` | **`debiased`** | the residual PCA block's variances calibrated out of sample, the difference handed back to `D` |
| `factor_cov.half_life` | `null` | unchanged — no decay, a plain sample base F |

Everything else is unchanged: `gamma_named: 1.25`, `gamma_pca: 0.75`, `industries: true`, `rate_beta` in the default style set. `specs/champions.yaml` and
`specs/regression_small.yaml`'s `char macro` row follow the default; `specs/champions_vix.yaml`
pins the whole of it explicitly and has to be kept in step; **every other spec under `specs/` pins
the pre-2026-09-20 values**, because each is a historical comparison whose rows were scored against
the model of the day. Each of those files carries a header note saying which fields it pins and
which it does not (a field is pinned only where the estimator that row builds actually reads it —
`macro` takes no `corr_shrink`, the calm exponents
are `vix`-only and need a factor model with blocks, and `pca_variance` is read only by the
characteristic model).

**Two deliberate differences from the rows below**, so the numbers here are close to but not equal
to row `F`'s:

1. **The sub-industry block is excluded from the calm exponent.** Every row in
   `simple_model_compare.yaml` put the calm steepening on the sub-industries as well, because at
   the time `gamma_calm_named` covered both blocks of named factors. That was the open
   "granularity" piece the first version of this section ended on, and the fix is in `_by_block`,
   which resolves `named`, `industry` and `pca` separately: the sub-industries take the calm
   exponent only from the all-block `gamma_calm`, while the *body* exponent still gives them
   `gamma_named` along with the market, sectors and styles.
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
closed by keeping the sub-industries off `gamma_calm_named`. What stays open is one level up:
whether the *right* granularity is per block at all, or per factor (the market column alone wants a
calm exponent of ~5.0 where the core wants 1.74). See `TODO.md`.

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
`simple_model_compare.yaml` with the calm exponent on had it at 1.331. That difference is the
sub-industry columns no longer being steepened — and it is the one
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

Both corrections here are *constants*, fitted because the errors they answer are constants. The
part they leave behind that is not — state-conditional variances on the named block — was built as
a regime layer, scored, and removed ([`docs/decisions.md`](docs/decisions.md)). Note also that `half_life` is a hand-set constant everywhere it appears in this pipeline and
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
`dshrink_trace_ratio` and `dshrink_n_groups` in `risk_diagnostics.parquet`.

**D is purely idiosyncratic**, and this step removes cross-sectional *estimation noise* from it and
nothing else. What that buys, and what it does not:

- **It can fix** GARCH sampling noise in the cross-section of D; the winner's curse an optimizer
  inflicts on it (a minimum-variance portfolio buys the names whose D came out lowest, which are low
  partly because they are wrong); the step-to-step stability of D, since a group mean moves far less
  than a single fit. It cannot set the *level* of D on its own (a specific-risk bias adjustment,
  the `vra` calibration, was scored and removed — `docs/decisions.md`).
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
all active names and for the ones the strategy held. `specs/archive/dshrink_compare.yaml` is the comparison.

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
returns are coefficients of (`RawExposures` passes it through as `CovEstimate.exposures`, to be
paired with the same week's factor returns), while `loadings` is what `Sigma` is applied to. The forecast panel also supplies `FactorFit.factor_live_now`, so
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
re-scored family, not in a one-field flip.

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
two cannot be read one at a time. `specs/exponent_refit_1.yaml` and `specs/archive/exponent_refit_2.yaml`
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
fit's sign change points down and nowhere else). The same stage also scored four instruments since
removed — `gamma_market: 1.55`, `gamma_industry: 0.97`, `regime_method: vix_soft` and the tail hinge
(`gamma_tail: 1.25`, `gamma_tail_named: 1.55`); none improved the alpha rows' bucket calibration on
both calendar halves, and their rows and verdicts are in [`docs/decisions.md`](docs/decisions.md)
and `specs/archive/exponent_refit_2.yaml`.

| `GE 1.25 RA3` | Vol Bias | QLIKE | MZ | % Out | Q5 | Top dec | H1 Q5 / TD | H2 Q5 / TD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W = default | 0.940 | 1.284 | 0.428 | 24.3 | **1.046** | **0.990** | 1.202 / 1.054 | 0.939 / 0.894 |
| `corr_shrink: 0.10` | 0.942 | 1.260 | 0.408 | 23.2 | **1.046** | **0.991** | 1.210 / 1.066 | 0.932 / 0.885 |
| `corr_shrink: 0.0` | 0.951 | **1.246** | 0.389 | 22.1 | 1.054 | **1.000** | 1.223 / 1.093 | 0.936 / 0.868 |

| `LO minvar tradable` | Vol Bias | QLIKE | MZ | % Out | Q1 (calm) | Q5 | Top dec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W = default | 0.918 | 1.571 | 0.871 | 24.3 | 0.897 | 1.158 | **0.998** |
| `corr_shrink: 0.10` | 0.943 | 1.528 | **0.961** | 24.3 | 0.924 | 1.183 | 1.023 |
| `corr_shrink: 0.0` | **1.001** | **1.498** | 1.185 | 21.8 | 0.984 | 1.240 | 1.077 |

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

**What this changes about the diagnosis.** The residual error after the timing fix is *not* the body
exponent's slope, and no setting of it is being left on the table: it is that there is **one** slope
where the factor-level fit reads three, and that the two calendar halves want opposite corrections
in the tail. Both of those are shape errors of a diagonal rescaling, so the next unit is not a
smaller `gamma_named` — it is a model that can hold the market column, the tilts and the
sub-industries at different elasticities *and* be flat in the tail across the halves. The regime
layer and the exponent splits were both attempts at that and both failed the both-halves test
(`docs/decisions.md`). See `TODO.md`.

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
`factor_cov` estimator through `_apply_blocks`, so one setting covers `sample`, `macro` and `vix`
alike. Blocks now carry a **label** (`FactorFit.block_labels`, one of `named`,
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
renormalized, so the decay is still measured from the end of the window. Every factor covariance
estimator does this.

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

#### The fundamental styles (off by default)

`size` and `value` are the estimation-side half of the SEC EDGAR data slice (see [Data](#data));
both are off by default and priced in `specs/archive/fundamentals_compare.yaml`. That comparison
also scored a SIC-code sector fallback for the `Unknown` bucket (the `sic` columns below), which
was rejected and removed — see [`docs/decisions.md`](docs/decisions.md).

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

**What the comparison said (2026-09-20).** `specs/archive/fundamentals_compare.yaml`, four champion rows
at six settings. These numbers predate the point-in-time identity fix in the data layer; see
[*what the identity fix did to them*](#what-the-identity-fix-did-to-these-numbers-2026-09-20)
immediately below — the short version is "almost nothing", and that is itself the finding. Sharpe:

| | default | `size` | `value` | `size+value` | `sic` (removed) | all three |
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
section). `specs/archive/fundamentals_pit.yaml` re-runs the two settings that fix can move — `sic` and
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
`Unknown`. **The fallback was removed** ([`docs/decisions.md`](docs/decisions.md)); the `sic`
column stays in `fundamentals.parquet` as data.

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
  `output/cache/characteristic/<namespace>/` (~105 KB each, ~80 MB for the full history),
  alongside `output/cache/garch/<namespace>/`. They are deterministic, so parallel workers racing on the same date is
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
backtest holds a fallback book (the drifted book, or cash), warning, counting and logging it. `ConstraintsSpec.factor_exp_limit`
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

### Stacked factors and `K_primary`

A residual step increases K without adding anything with return dynamics. `K_primary` records how
many of the K factors are "real": the optimizer always sees all K, but return estimators that filter
a state model only over the first `K_primary`, zero-pad the result to K, and project through the
full `B`. An estimator that does not model dynamics (`risk_only`) is blind to the distinction.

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
| `risk_only` | No | `mu = 0` — pure variance minimisation (the default `returns.method`) |
| `macro_kalman` | Yes | Kalman on factor returns with a macro driving term — the old deployed alpha; disabled in `specs/champions.yaml` since 2026-09-24 (no forecast power, audit defects A04-A06), still registered |
| `factor_premia` | Yes | `mu = X_T @ pi_hat` from shrunk long-run premia on the risk model's *named* factors |
| `conditional_premia` | Yes | `factor_premia` plus `beta_k' z_t` from a ridge on a macro/VIX state (or a premium per VIX regime); `lam: .inf` is `factor_premia` exactly |
| `residual_momentum` | Yes | Stage D: the stock's summed characteristic-model residuals over weeks t-52..t-4 / their SD, as a hedged residual alpha |
| `industry_momentum` | Yes | Stage D: the sub-industry's cap-weighted return over weeks t-26..t-1, hedged on every block but the sub-industries |
| `earnings_drift` | Yes | Stage D: standardized unexpected earnings from the cached EDGAR facts, live 60 trading days after the filing, hedged |

The earlier family — `bl`, `factor_kalman`, `robust_kalman`, `dual_kalman`, `robust_dual_kalman`,
`luenberger` and the two adaptive controllers `adaptive_filter` / `l1_adaptive` — was scored and
removed; see [`docs/decisions.md`](docs/decisions.md).

Every factor-space estimator takes its factor returns, loadings, `K_primary`, daily projection and
observation noise from the [`AlphaBasis`](pipeline/returns/basis.py) it is handed, never from the
`CovEstimate` — that is the decoupling described in [*Why the alpha basis is separate*](#why-the-alpha-basis-is-separate).
With the default basis those are the risk model's own, so `macro_kalman` reads only `diag(F)` as
observation noise: a richer factor covariance reaches the optimizer in full but reaches `mu` only
through its variances. With an explicit `returns.basis` the observation noise is the sample variance
of *that* model's factor returns instead (see [`macro_kalman.py`](pipeline/returns/macro_kalman.py)).

A factor-space estimator also reports its `K_primary`-long forecast as
`ReturnEstimate.factor_forecast` — the `f_hat` of `mu = L f_hat`, in the order of
`AlphaBasis.primary_factor_names()`. Nothing in the pipeline reads it; it is written to
`backtest/factor_forecast.parquet` and scored against the factor returns the following weeks
actually delivered (see *Alpha-signal diagnostics*), which is the only way to ask whether a
factor-timing signal is wrong at the forecast or only at the implementation. An estimator that
does not forecast in factor space leaves it None and no file is written.

`ReturnEstimate` also carries optional correction channels — `F_correction`, `D_correction`,
`Sigma_correction` (a rank-K asset-space term the loop stacks into `(B, F)`) and `ra_multiplier` —
through which an estimator can steer the other inputs of the optimizer objective. They were built
for the adaptive controllers; no built-in estimator emits one now, and they remain as an extension
point (see [EXTENDING.md](EXTENDING.md)).

### Macro Kalman

**Disabled in `specs/champions.yaml` since 2026-09-24.** It has no measurable forecast power (see
*Alpha-signal diagnostics*) and the audit found three implementation defects that are not repaired:
Phi is carried across refitted PCA bases with no alignment (A04), the last *filtered* state is
returned as the forecast instead of the next prediction (A05), and weekly dynamics and a weekly
observation variance are applied to daily data (A06). It stays registered for
`specs/regression_small.yaml` and the standing test's context row; the trading node still runs it
from `main` until the deployment decision. What follows describes what it was meant to do.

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
premium per named factor. A composed characteristic estimate has `B = [X_T | L]` —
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

The basis must be a named, window-independent one — `returns.basis: null` and a characteristic
covariance. On a PCA basis the estimator raises at the first factor name, and names the two
settings, rather than averaging quantities that mean a different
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

### Stage D: three stock-specific signals, pre-registered (2026-09-30)

Stages A-C priced columns of the risk model. Stage D asks the same question of
three signals about the *stock*: residual momentum (Blitz, Huij & Martens
2011), industry momentum (Moskowitz & Grinblatt 1999; a factor-timing signal on
the sub-industry block by construction) and post-earnings drift on
standardized unexpected earnings (Bernard & Thomas 1989; Foster, Olsen &
Shevlin 1984). Each is turned into `mu` by one recipe
([`stock_signals.py`](pipeline/returns/stock_signals.py)): a median/MAD-clipped
z-score, Grinold's `0.02 x sqrt(D) x z`, residualised on the risk model's
exposures so that `B' mu = 0` (industry momentum keeps its sub-industry block).
The SUE panel is built from the cached EDGAR company facts through
`fundamentals.parquet`'s identities, split-adjusted and dated by filing
(`python -m pipeline.data.earnings`, [`earnings.py`](pipeline/data/earnings.py)).
Protocol, formulas and the one amendment (the robust clip, made before any
signal was scored):
[`docs/stage_d_preregistration.md`](docs/stage_d_preregistration.md); spec
`specs/alpha_stageD.yaml`; full tables
[`docs/stage_d_results.md`](docs/stage_d_results.md); family counted in
[`docs/trial_ledger.md`](docs/trial_ledger.md).

**The bar**: Bonferroni over three, t >= 2.39 on the purged selection window
at h = 4 weeks, and positive with t >= 1 in both selection halves.
`scripts/source_table.py` scores it (holdout only with `--read-holdout`).

| at h = 4, `LO minvar tradable` constraints, RA 3 | IC | NW t | halves (t) | TC | holdout t (read once) |
| --- | --- | --- | --- | --- | --- |
| residual momentum | -0.0056 | -1.11 | -1.53 / -0.09 | 0.44 | 1.02 |
| industry momentum | +0.0073 | 1.31 | -0.09 / 1.85 | 0.52 | -0.25 |
| earnings drift | +0.0025 | 0.58 | -0.14 / 1.07 | 0.54 | 0.50 |

**No signal passes, so the portfolio step was not run.** No selection-window t clears even
1.96 at any horizon from 1 to 8 weeks; residual momentum has the wrong sign
in-sample and industry momentum flips sign in the holdout. As books, all three
sit below the floor's own selection Sharpe (0.60-0.71 against 0.78) and below
EW against it (IR -0.51 / -0.05 / 0.01 against EW's 0.12). **Stage D is closed
as a failure to clear its bar.**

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
  than 90 days warns. The mirrors stop when their maintainers stop (the history ended 2026-03-17),
  so since 2026-09-24 each incremental update appends that day's Wikipedia list to the history as
  a snapshot whenever the history ends before it (`constituents.extend_membership`), and a
  re-download from the mirrors keeps those appended snapshots. The cached history is riazarbi's
  iShares files alone (229 monthly snapshots, 2006-10..2026-03, plus the appended 2026-09-24).
  Until 2014-02/04 those files list about 18 large members under another listing's code
  (`AAPL*`, `WFC*` for the Mexican listing; `AG4` Allergan, `DC7` Discover, `8686` Aflac,
  `0R01` Citigroup), which the parser used to skip. Since 2026-12-14 it maps each such row by
  its ISIN to the US symbol the same files write for it (`constituents.ishares_membership`): the
  rebuilt history gains 1,458 member-snapshots, 872 of them from 2010 (Apple, Wells Fargo, AIG,
  Prudential, Freeport, ADM, Mosaic, American Express, Travelers, Regions, Aflac, Citigroup to
  2011-04, Express Scripts, Tenet, Vertex; Allergan, Covidien, Discover, Raytheon, Time Warner and
  US Steel too, which the vendor no longer serves). Members per snapshot 2010 478.8 -> 494.8,
  2013 477.5 -> 496.2; priced members 2010 346.3 -> 357.3, 2013 371.8 -> 385.2. No snapshot lists
  a ticker twice.
- **Ticker changes** — the vendor serves a company under its current symbol only, so on a ticker
  change the old column stops and a new one starts. `TICKER_RENAMES` in
  [`pipeline/data/config.py`](pipeline/data/config.py) (`{old: new}`; `BK: BNY`, effective 2026-05-21)
  splices the price panel on load: the new column keeps its prices, the old history fills the
  rest, and the old column is dropped; the renamed names' daily and weekly returns are then
  recomputed from the spliced prices (`splice_renamed_panels`), since joining two return columns
  loses the return across the change (audit R03). Both constituents tables are mapped the same
  way. The cached `BK` column stops on 2026-04-15, five weeks before the change took effect; that
  stop is unexplained and open. Until a refresh
  downloads `BNY`, the splice is a rename of the `BK` column. The data dict also carries
  `last_price_date`, each ticker's last valid price (`universe.last_valid_date`), and
  `scripts/price_health.py` prints the columns that end more than a week before the panel does — a
  name the vendor has stopped serving. `last_price_date` covers the whole loaded panel, so it is
  for that script only and never classifies a past date; the backtest's own test
  (`backtest.max_stale_days`) is taken as of each rebalance date.
- **Symbols that moved** (2026-09-30; `SYMBOL_MOVES` in
  [`pipeline/data/config.py`](pipeline/data/config.py)) — the price vendor follows the
  *security*, the membership history the *symbol*. When a symbol passes to another company while
  its old holder trades on under a new one, the history's rows for the symbol before the move
  name a column that now holds the other company. Each entry `(symbol, before, column)` relabels
  those rows on load, in both membership tables (`universe.rename_tickers`, with the renames), and
  a snapshot that then lists the column twice keeps one row; the EDGAR windows are built from the
  same mapped tables, so the identity chains follow. One entry: `IR` before 2020-03-02 is `TT`.
  That day Ingersoll-Rand plc spun its industrial arm into Gardner Denver, which became Ingersoll
  Rand Inc and took IR, while Ingersoll-Rand plc became Trane Technologies and moved to TT; the
  cached `TT` column is Ingersoll-Rand from 2010, the `IR` column Gardner Denver from its 2017
  IPO. Before the fix the index's Ingersoll-Rand was unpriced for 2014-11..2020-02 (the `IR`
  column held a company not in the index, too young to be eligible) and Gardner Denver's column
  was nominally a member from 2017. After it, TT is a member from 2006-10 (the source's own
  2010-11..2014-10 rows already said TT: it wrote today's symbols until 2014-11-28; it has
  neither symbol for 2009-07..2010-10) and IR from 2020-03-31. The candidate now holds TT on 29 of 332 rebalances (at most 0.52%); its net
  Sharpe stays 0.781.
- **Renamed companies and iShares codes** (2026-09-30; more `SYMBOL_MOVES` rows). Of the
  membership history's index members, a mean of 147 per snapshot had no price in 2012, 135 in
  2014, 95 in 2017, 58 in 2020 (no price within two weeks of the snapshot; 279 of the 1,018
  price columns are empty). Two causes were mixed. (1) **A renamed company**: the history writes
  the symbol of the day, the vendor files the company's whole history under today's symbol
  (Anthem was a member as `ANTM` 2006-10..2022-05, the `ANTM` column is empty, `ELV` holds it).
  (2) **iShares holdings codes**: until the 2014-02-28 snapshot the holdings files the history is
  built from list some US companies under a foreign listing's code (`GEC` General Electric,
  `VISA` Visa, `MWZ` MetLife); five of the codes are another US company's symbol, so the member
  was priced as that company (`MTZ` M&T Bank priced as MasTec, `LOM` Lockheed as another `LOM`,
  `SWG`, `MPN`, `KTF`). 66 relabels, each with the CIK and the event, map both kinds to the
  column that holds the company. Each was verified against the member's own price in the
  holdings files (they carry name, ISIN and price for every row): monthly returns of the column
  and of the member correlate 0.97..1.00 over the old symbol's rows, and the filer carries both
  names in EDGAR. A relabel creates no duplicate snapshot rows on the cached history. After it,
  the unpriced members are 114 per snapshot in 2012, 107 in 2014, 63 in 2017, 41 in 2020.
  What remains is mostly **gone**: acquired, merged or failed companies the free vendor does
  not serve (TODO.md, *Survivorship*). `LIN`'s identity chain now starts with Praxair, whose
  rows are relabelled to it; and a history symbol relabelled on every row gets no filings of its
  own (`store._refresh_fundamentals`).
- **Renamed companies with no column yet** (2026-12-14; seven more `SYMBOL_MOVES` rows). Some
  renamed members trade on under a symbol that was neither a member nor in the panel, so there
  was no column to relabel to: Gap (`GPS` -> `GAP`), Alliance Data (`ADS` -> `BFH`), Fortune
  Brands Home & Security (`FBHS` -> `FBIN`), Wyndham Worldwide (`WYND`, `WYN` -> `TNL`), DeVry
  (`DV` -> Covista, `CVSA`; the `DV` column is DoubleVerify) and HollyFrontier (`HFC` -> HF
  Sinclair, `DINO`). The six columns were fetched into the cached panel the way an update
  backfills a new constituent (`store._add_new_tickers`), then relabelled and verified as above
  (correlation 0.999..1.000; EDGAR name history). 446 member-snapshots from 2010 gain a price;
  unpriced members per snapshot 2010 130.8 -> 127.8, 2014 107.2 -> 104.2, 2018 57.7 -> 53.8,
  2020 40.5 -> 37.1. `DINO`'s identity chain starts with HollyFrontier. Office Depot (`ODP`,
  11 snapshots from 2010) is gone: the ODP Corp filer has no listed ticker.
- **Columns that held a different company** (2026-12-14). Comparing each priced member's
  monthly returns with its own iShares price (by ISIN) found 584 member-snapshots from 2010
  priced from another company's column (per snapshot 2010 9.5, 2012 5.2, 2014 5.3, 2016 5.7,
  2018 1.8, 2019 0.9; none after). Three **collisions**, where a merger left the surviving
  security with the other party's symbol: the `JCI` column is Tyco's security before 2016-09,
  `CB` is ACE's before 2016-01, `DD` is Dow Chemical's before 2017-09 (0.998..0.999 with those
  companies, 0.55..0.82 with the ones the history names). `SYMBOL_MOVES` relabels TYC, ACE and
  DOW to the column and drops the rows of Johnson Controls Inc, Chubb Corp and E. I. du Pont
  (an entry with no column): those companies are gone and served by no column, so they were
  priced with the wrong company's returns and are lost either way. Moves now match the symbol
  as the history wrote it, so their order does not matter. `BBT` is relabelled to `TFC` (BB&T
  became Truist; the `BBT` column is Beacon Financial), and `QLG`, an iShares code for QLogic
  (`QLGC`, not served), is dropped. Eight **recycled** columns not caught before (BBBY, COL,
  HAR, WPI, GR, EP, FO, GENZ; correlation -0.23..0.38) get verified `"former"` entries in
  `TICKER_CIK_OVERRIDES` and are blanked on load (*Recycled symbols, price side* below; El Paso
  and Watson needed the last-10-K/10-Q rule). After: no such member-snapshot is priced; unpriced
  members 11,963 -> 12,121 (the eight blanked names, less the folded collision rows). DD's
  identity chain now starts with Dow Chemical; EP has El Paso's filings instead of Empire
  Petroleum's; COL, FO, GENZ, GR, HAR and WPI gain their own. The 2019-06-03 DD price correction is about the Corteva
  distribution and stays.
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
  `macro_kalman` defaults to `DEFAULT_MACRO_COLS`
  ([`pipeline/returns/macro_cols.py`](pipeline/returns/macro_cols.py)), a pinned 30-column
  whitelist — the panel as it stood before the implied-vol block, minus monthly CPI. Columns
  outside it (the implied-vol series, CPI) are ignored by default, so a series added for the
  risk side cannot silently widen Phi and move every backtest. Older specs pin `macro_cols` to a
  shorter list for reproducibility.
  **Publication timing (2026-09-24, audit R04; release calendars 2026-09-30, finding 6).** FRED
  dates a value by the period it describes, not the day it was published. `RELEASE_RULES` in
  [`pipeline/data/macro.py`](pipeline/data/macro.py) gives every downloaded series a rule from
  observation date to the first day it can be read: the daily market series (H.15 and derived
  spreads, ICE BofA, Cboe, SOFR, reverse repo) the next business day; EIA oil and gas on the
  Wednesday for the week through Tuesday; H.10 FX and the dollar index on the Monday for the week
  through Friday; the H.4.1 balance sheet on Thursday for Wednesday; initial claims on the Thursday
  after the week ending Saturday, continued claims a week later; CPI a conservative 23 business
  days after its month ends (later than every first print since 2010, the 2013 and 2025 shutdowns
  included). Release days roll forward over federal holidays, and `RELEASE_OUTAGES` holds back the
  claims backlog of the 2025 shutdown. Checked against ALFRED's vintages: claims and H.4.1 are
  never early. `available_macro` applies the rules, refuses a column without one, and **every macro
  reader goes through it**: the `vix` factor covariance and `rate_beta`, sector stress on `D`, the
  `macro` factor covariance, `macro_kalman` and `conditional_premia` (the walk-forward hands the
  return estimators the as-published panel), dynamic risk aversion and the evaluation's risk-free
  rate. **Revisions are not modelled**: the panel holds today's vintage of every value, so a revised
  claims or CPI number is read on its first-release day with its revised value; that needs
  ALFRED's history, which is not downloaded. `data.availability_lag: false` restores the
  observation-date reads, to measure what the timing does. On `specs/regression_small.yaml` it
  moved the macro rows: `char macro` Sharpe 0.794 -> 0.756, `pk macro` 0.821 -> 0.831, `fwl macro`
  0.773 -> 0.755, `char premia` 0.706 -> 0.737, the risk-only floor 0.739 -> 0.741.
  **Without a key.** The key comes from the `FRED_API_KEY` environment variable only. An
  incremental update (`--update-data`, or the 7-day staleness gate) with no key skips the macro
  step with one warning and keeps the cached `macro.parquet`, so prices, membership and
  fundamentals still refresh and the cached panel keeps loading offline; with no cache either,
  the download's own error stands.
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
  six optional annual styles; **nothing in the default risk model reads it**. The `sic` column is
  kept as data; the SIC-to-sector fallback that read it was removed (`docs/decisions.md`).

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

  **Share counts of multi-class filers (2026-09-26).** A company with several classes of common
  stock (Alphabet, Meta, Fox, News Corp, Brown-Forman, Berkshire, ...) reports the cover-page
  count *per class*, on the `us-gaap:StatementClassOfStockAxis` dimension, and many never file the
  undimensioned total; the company-facts API drops dimensioned facts, so 31 current members had no
  share count at all. For a filer missing the total on more than half its filings
  (`MULTI_CLASS_MIN_MISSING`), each such 10-K/10-Q is now read at the source — the filing index,
  then the XBRL instance (EDGAR's extracted `*_htm.xml` for inline filings) — and the per-class
  counts at the cover date are summed; the parsed result is cached per filing under
  `output/cache/edgar/cover/`. Where no class parses, the period's
  `us-gaap:WeightedAverageNumberOfSharesOutstandingBasic` stands in. The new column
  `shares_source` says which: `dei_total`, `dei_class_sum` or `weighted_basic`. **The class sum is
  a first-order approximation**: it counts every class as one share of the same company, so
  times the listed class's price it is the market cap only when the classes are worth about the
  same — true where they differ in votes (Alphabet, Meta, Fox), wrong where they differ in
  economic weight. The one such case here is handled by name: **Berkshire's Class A counts as
  1,500 Class B shares** (from the 2010-01-21 B split; earlier Berkshire filings use the weighted
  average, which Berkshire reports in A-equivalents, times 1,500), and Berkshire's undimensioned
  count, which is Class-A-scale, is never used. **No other conversion ratio is modelled.** Split
  adjustment runs on the combined series as before. Two known soft spots: an undimensioned
  "total" can itself be one class (News Corp's 2009-10 filings, years before FOX/FOXA entered the
  index), and a weighted average can count only the economic class (one TKO filing).
  Measured on the 2026-09-26 pull: 3,342 filings read, all 31 current members now have a count
  (current members with shares 472 → 503 of 503), and the frame's counts split 39,098
  `dei_total`, 3,500 `dei_class_sum`, 163 `weighted_basic`.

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
  superset tickers with a cached filer failed the window test on 2026-09-20; since 2026-09-26
  all 21 override entries are confirmed and applied, and 19 recycled symbols remain unresolved
  (no former CIK known). A ticker still in the index resolves to today's holder of the symbol
  whatever its filing dates (a company added this month need not have filed since), and the
  windows use the panel's spelling (`BRKB` is `BRK-B`, `BK` is `BNY`). The membership
  snapshots are monthly and have gaps, so the window is sometimes short — that is why the successor kind exists, and why the test is deliberately
  conservative: a missing identity is recoverable, a wrong one is invisible. The 19 recycled
  symbols that stayed unresolved until 2026-09-26 (ALTR, APC, CBH, DYN, HMA, LB, LIFE, MMI, MON,
  MOT, NU, NYX, PD, PLL, POM, S, SII, STR, XL) and PARA are now confirmed entries, each with what
  happened to the company and when; an acquisition ends a window (the acquirer is never used),
  a spin-off or split keeps the continuing parent. CBH, DYN and PD predate XBRL and contribute no
  rows.

  **One ticker, several filers: identity chains (2026-09-26).** A holding-company
  reorganisation moves a ticker to a new CIK while the business carries on: on 2026-07-01 XOM
  moved from Exxon Mobil Corp (CIK 34088) to ExxonMobil Holdings (2115436), which had one
  filing. `fundamentals.TICKER_CIK_CHAINS` lets a ticker resolve to a dated chain of filers,
  each link verified against EDGAR with its evidence (names, filing span, the 8-K12B / 25-NSE
  succession filings). Each link's facts are kept inside its dates — the old registrant often
  keeps filing as a subsidiary, Apache until 2024 — and every row keeps its own `cik`,
  `name_at_time` and `valid_from`/`valid_to`; the validity mask keeps the union of a ticker's
  windows, so the last number carries across the switch. A link is **`exchange`** when each
  share of the old filer became one share of the new (holding-company reorganisations, and
  mergers done through a new parent where the ticker's holders were exchanged one-for-one): one
  split basis, so a later split restates the earlier counts, but the link itself is never read
  as a split and the count jump of a merger is kept. A **`ratio`** link is an exchange at
  another ratio, carried in `Link.ratio`, which puts the old filer's share counts into
  new-company shares (book equity and the other totals are not scaled); no chain uses it since
  2026-12-14 (DD did, from DuPont at 1.282, until its column was found to be Dow Chemical's).
  Anything else is a **`handover`** (a recycled symbol, a re-listing after a buyout, a
  spin-off taking an old symbol): each side keeps its own basis. 23 chains: XOM, PSKY, APA,
  AVGO, BLK, CEG, CI, DD, DELL, DINO, DIS, ETN, FOX, FOXA, GOOG, GOOGL, HLT, ICE, LIN, MDT, Q,
  SNDK, TT; DD is Dow Chemical (exchange) then DowDuPont/DuPont de Nemours, because the DD
  column is Dow's security before 2017-09 and the history's DOW rows are relabelled to it (see
  *Columns that held a different company* above). DOW is a single dated link to Dow Inc from
  2019-04-01. IR is
  likewise Ingersoll Rand Inc alone from 2020-03-02, and TT is Ingersoll-Rand (Bermuda, then
  the Irish plc that became Trane Technologies) throughout, because the membership history's
  IR before the 2020 spin-off is relabelled TT (see *Symbols that moved* above).
  At every refresh
  `find_reorganisations` looks at the current members whose filer first filed more than a year
  after the ticker entered the index, finds predecessors by name in SEC's
  `cik-lookup-data.txt`, and accepts one only if it is the *single* candidate whose last
  10-K/10-Q falls within 120 days of the new filer's first filing and whose name agrees at the
  switch; the refresh prints what it accepted, with the instruction to promote it into the
  table, and every candidate it could not settle. On 2026-09-26 it found XOM and AVGO's 2018
  redomicile (both promoted) and has nothing left to settle.

  Measured on the 2026-09-20 pull (1005-name superset, about ten minutes at the rate limit,
  171 MB of gzipped JSON cache): **684 of 1005** tickers resolved, 41,979 filings,
  2009-04-15 → 2026-09-18, every one carrying a SIC code, 90% a share count and 99% a book equity.
  (Before the identity fix: 714 tickers and 42,361 filings, 30 of them another company's.) The
  ~290 names that resolve to nothing are almost all renamed or acquired — SEC's ticker files are
  current listings only — and 33 more are the unresolved recycled symbols above.
  Refreshed 2026-09-26 (1015 tickers after the spelling map): **707** resolved, 42,708 filings,
  and all 503 current members have filings. After the chains, the class sums and the recycled
  symbols (same day, same 1015): **723** tickers with facts, 43,920 filings, **503 of 503**
  current members with a share count (472 before), no unresolved recycled symbol, and the
  share of index members with a filed share count, averaged over the snapshots, 0.676 → 0.724.
  What remains is listed in TODO.md.
- **ETFs** — 13 tickers (SPY, the 11 sector SPDRs, GLD) downloaded via yfinance as the observable
  factor block for `fwl`. GLD stands in for gold since the FRED London-fix series was withdrawn.
- **Benchmarks** — `DataConfig.benchmark_tickers` (SPY, QQQ) is downloaded the same way into its
  own `benchmark_*.parquet` files, for the evaluation layer only. It is deliberately separate from
  `etf_tickers`: `FWLFactorModel.prepare` turns *every* column of the ETF weekly returns into a
  factor, and a benchmark must not become one.
- **Universe and eligibility (point in time since 2026-09-30, audit A09)** — the loaded universe is a
  *superset*: every ticker the vendor served a price for, less those with more than
  `max_discontinuities` price-level discontinuities (see below). That is the only full-sample
  filter, because it is about the vendor *series*, not the stock. Whether a stock may be held is
  decided at each rebalance date on the data up to it — `backtest.select_window` calls
  `universe.eligible_at` with `backtest.eligibility`: at least `min_history_weeks` (156) weekly
  returns, at most `max_missing` (0.20) missing days inside the listed span as known then, and a
  median price at or above `min_price` (**off by default**: the prices are adjusted back from
  today, so NVDA's 2014 adjusted close is about \$0.40 after its later 40:1 of splits, and a
  point-in-time floor on adjusted prices would exclude it for splits it had not made yet; index
  membership keeps penny stocks out). These tests used to run once over the whole sample, so a
  later collapse or later gaps removed a company from every earlier year. With
  `use_historical_constituents: true` the download covers everything ever in the index and the
  walk-forward loop picks the active subset per step, which is how index additions and removals
  stay point-in-time. On the 2026-09-24 panel the superset is 718 names (674 under the old
  full-sample filters); per year, about one member-name becomes eligible that the full-sample rule
  had removed (NFX: gappy only after 2014), and 1–33 recent listings are no longer eligible until
  they have three years of history (ABBV, ZTS, PSX, KMI in 2014); the window's own coverage test
  already kept most of those out, so the active set moves by at most 8 names (mean -3.7).
- **Historical classifications (measured, not fixed)** — the sector and sub-industry dummies come
  from *today's* GICS table, so a name that has left the index has no sector for its whole history
  (it is filed under `Unknown`) and a reclassified name carries today's label backwards. Historical
  GICS needs purchased data. `scripts/classification_coverage.py` counts the active names with no
  sector at the first rebalance of each year: 64 of 324 (19.8%) in 2014, falling to 18 of 497
  (3.6%) in 2026, 12.0% over all years weighted by active names. `backtest.eligibility.
  exclude_unclassified: true` removes them from the investable set; `specs/champions_sensitivity.yaml`
  measures what that does to the candidate (see
  [*Champions, net of costs*](#champions-net-of-costs-2026-09-30)).
- **Recycled symbols, price side** (2026-09-30; `universe.recycled_price_columns`) — the vendor
  serves a symbol's *current* holder only, so a symbol the index held for a company that has since
  gone (a `"former"` entry of `TICKER_CIK_OVERRIDES`) carries somebody else's prices. On load such
  a column is blanked, prices and returns, when it holds no price inside the former holder's
  membership window or keeps trading more than a year past that holder's last 10-K or 10-Q (from
  the cached submissions; until 2026-12-14 its last filing of any kind, which an acquired company
  filing debt reports as a subsidiary keeps alive for years). All 27 recycled columns in the panel
  qualified (25 with no price in their window; KG and SII run to 2026, their holders stopped
  filing in 2011): 188.7 column-years, 26 names out of the 718-name superset (MI was already out).
  No backtest number moved: point-in-time eligibility had already kept them out of every
  cross-section. Eight more found on 2026-12-14 (BBBY, COL, HAR, WPI, GR, EP, FO, GENZ; see
  *Columns that held a different company*) make 35, all blanked.
- **Dated price corrections** (2026-09-30; `prices.PRICE_CORRECTIONS`) — a vendor adjustment
  factor known to be wrong is corrected on load, never in `prices.parquet`, and only while the
  panel still shows the jump it was measured on. One entry: DD before 2019-06-03 x 1.0690, the
  DowDuPont Corteva distribution plus 1-for-3 reverse split, adjusted by the vendor at 2.1164
  instead of 3 x DD / (DD + CTVA) = 2.2624 (raw closes DWDP 30.52, DD 76.10, CTVA 24.81). DD's
  2019-06-03 return goes from +17.8% to +10.2%, the holder's actual return.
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
  parameters per window) and `characteristic/` (one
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
            ├── manifest.json            # run identity; written last, so present = completed
            ├── oos_weights.parquet      # rebalance dates x full universe: the targets
            ├── pre_trade_weights.parquet # the same shape: the drifted book just before each trade
            ├── trades.parquet           # the ledger: date, ticker, weight, kind of every trade
            ├── oos_returns.parquet      # <label>_OOS (gross), <label>_NET (net of costs), EW_Bench, RP_Bench
            ├── costs.parquet            # per week: gross, traded, short_exposure, trading_cost, borrow_cost, net
            ├── solver_log.parquet       # per rebalance: status, solver, reason, violated constraint, fallback
            ├── mu_diagnostics.parquet   # one row per step
            ├── risk_diagnostics.parquet # one row per step: predicted vs realized risk
            ├── holding_stats.parquet    # ST turnover / weight fractions
            ├── mu.parquet               # rebalance dates x universe: the mu the optimizer saw
            ├── sigma.parquet            # the same shape: sqrt(diag(Sigma_t)) after corrections
            ├── factor_forecast.parquet  # f_hat beside the next 8 weeks of realized factor returns
            └── alpha_*.parquet          # only if scripts/alpha_signal.py was run
```

Strategy directory names are the strategy label with spaces and punctuation replaced.

### Costs in the P&L

**The evaluation's primary numbers are net of costs.** `all_oos_returns.parquet` holds each
strategy's net series, so Sharpe, return, vol, drawdown, the tail measures and the whole relative
table are net; `Gross Sharpe` sits beside them. The benchmark columns (SPY, `EW_Bench`, `RP_Bench`)
are gross; the `EW` *strategy* row of a spec is a book like any other and is net. The risk-forecast
table scores the gross series, because the covariance forecasts what prices do to the book, not what
it pays to trade.

[`pipeline/costs.py`](pipeline/costs.py) is the one statement of the cost model, applied to the
realised returns from the trade ledger:

    net_t = gross_t - bps_per_side * 1e-4 * sum |trade weight| debited in week t
                    - borrow_bps_per_year * 1e-4 / 52 * short gross exposure held in week t

Every ledger trade pays, the forced ones included (exits, cuts to bounds, unpriced liquidations). A
trade dated `d` is made at the close of `d`, so it is debited from the first week after `d` — which
is how the first rebalance's purchase of the whole book from cash, which has no return week of its
own, is paid for. Borrow is charged on the short side of the *drifted* book held that week. Defaults
`backtest.costs: {bps_per_side: 5.0, borrow_bps_per_year: 30.0}`; 5 bp per side is a large-cap
assumption. `tc_penalty` is separate and only shapes the solve.

Three columns in `metrics.parquet` report what the costs did:

| Metric | Method |
| --- | --- |
| Gross Sharpe | Sharpe of the gross series (`costs.parquet`'s `gross`) |
| Cost %/yr | Mean weekly trading plus borrow cost, annualised |
| Break-even bps | The per-side trading cost at which the excess return over the risk-free rate is zero, borrow held at its configured rate: `mean(gross - borrow - rf) / (1e-4 * mean(traded))`. Negative when the book loses to the risk-free rate before any trading cost |

### Terminal returns

A held name whose price feed stops is sold to cash. `backtest.exit_returns` is the one statement of
what that sale earns. A *gap* (prices resume later) is a valuation at the last price and earns 0. A
*stop* (the name never has another price: a delisting, an acquisition, an unspliced ticker change)
earns `backtest.terminal_return` in the first week after its last return. The data has no delisting
returns, so the default is **0.0** — a sale at the last price, right for a cash acquisition or a
ticker change and optimistic for a failure. The literature's alternative is Shumway (1997): about
**-30%** for performance-related delistings on NYSE/AMEX. The panel cannot tell a failure from an
acquisition, so `specs/champions_sensitivity.yaml` charges -30% to *every* stop: an upper bound on
the damage, not an estimate. The measured bound is in
[*Champions, net of costs*](#champions-net-of-costs-2026-09-30).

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
| Avg / Med Turnover | Two-sided turnover per rebalance period: the sum of `|weight|` over every trade in the ledger (`trades.parquet`), a trade belonging to the period that ends at the first rebalance on or after it, so a position sold for want of a price is counted with its buy-back; the first rebalance, which buys the whole book from cash, counts like any other. The last book is held past the last rebalance to the end of the return series, so the periods end with a terminal, partial one there, and the mean is over the rebalance periods plus that one: every trade in the ledger is counted over the same sample as the returns (audit R02). A run saved without the ledger falls back to target minus the drifted pre-trade book, and before that to target minus previous target, and neither counts the first rebalance |
| Forced Turnover | The part of the turnover no solve chose: `exit`, `limit` and `unpriced` trades (NaN for a run saved without the ledger) |
| ST Turnover %, ST Weight % | Share of turnover and of weight in positions younger than the holding threshold |
| Avg HHI, Avg Gini, Eff N | Concentration of the weight vector |

The turnover, holding and concentration rows are `NaN` unless `weights` / `trades` /
`holding_stats` are passed — `run_experiment.py` passes them, `run_walk_forward`'s own printed table
does not.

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
with selection luck and there is nothing left over to separate them. `specs/archive/reselection.yaml` is the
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
`<strategy>/risk_diagnostics_rolling.parquet`, beside `backtest/` — `rolling_bias_52` for the portfolio and
`rolling_factor_bias_52` for the primary factors pooled, both NaN until 52 scored rows exist. The
four table columns are where that series stands now, how far it wandered, and the share of steps
outside `[0.8, 1.25]` (symmetric in the ratio: `1 / 0.8 = 1.25`). It runs in the evaluation step,
not the backtest, because it needs the realized OOS returns; the `risk_diagnostics.parquet` the
backtest wrote is never rewritten, which is what keeps the regression gate on it meaningful.
`run_experiment.py` prints the same four numbers as a one-line-per-strategy **Calibration** block
under the risk table, on the cached path as well as after a live run.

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
are the window's last, not the ones the model would estimate at the following date. And the
diagnostics measure the corrected `Sigma_t`, after any `F_correction` / `D_correction` the return
estimator emitted — deliberately, since that is what the optimizer used.

The same realization scores the alpha forecasts over weeks 1-8 (`factor_forecast.parquet`), and
each of those weeks is realized on its own date (2026-09-30, audit A11): `forward_week_returns`
is a dated frame and `realize_factor_returns(r, week=...)` carries the date down to the model.
Only the FWL model reads it — its ETF block is week *h*'s ETF returns, where before every week
got week 1's; every other model holds its window-end exposures and ignores the date.

### Alpha-signal diagnostics

Sharpe scores mu and Sigma together, and the constraint set on top of both. The risk diagnostics
above pull Sigma out of that; `alpha_metrics.parquet`
([`pipeline/alpha_diagnostics.py`](pipeline/alpha_diagnostics.py)) pulls mu out of it. The question
it exists to answer is the one a portfolio-level ranking cannot: when a re-selection has *zero* rank
correlation between its selection and its holdout window — which is what
`specs/archive/reselection.yaml` produced — is that because the signals have no edge, or because they have
one and the implementation throws it away?

Its inputs are three per-step files the walk-forward loop writes next to the risk ones:

| File | What it holds |
| --- | --- |
| `mu.parquet` | rebalance date x universe: the mu the optimizer was handed, NaN for a name that was not active that step (absence, not a forecast of zero) |
| `sigma.parquet` | the same shape: `sqrt(diag(Sigma_t))` *after* any correction the return estimator emitted — the per-name volatility mu was actually priced against |
| `factor_forecast.parquet` | one row per step: `f_hat_<factor>`, and `f_real_w<h>_<factor>` for `h = 1..8`, the realized factor returns of the following weeks measured in **the alpha basis as it stood at that date** |

The last one is written only by an estimator that forecasts in factor space
(`ReturnEstimate.factor_forecast`) — `macro_kalman` and the two premia estimators. `risk_only`
writes none, and is simply absent from the factor tables. Holding the loadings fixed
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
halves rest on the same number of rebalances. Both selection cuts are **purged** at the horizon
being scored: a forecast made at `d` and scored over `h` weeks is realized on the returns dated up
to `d + h` weeks, so a selection date is kept only when `d + h` weeks is before `holdout_start`,
and the dates in between belong to neither window (for a biweekly book scored at its holding
horizon, the last rebalance before the cut). Without it the last selection labels were partly
holdout returns. The holdout window itself is the plain date cut. `by_horizon` asks the decay
question: the same forecast scored against a longer and longer realization, `h = 1..8` weeks.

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

which prints the six tables per strategy and writes them into that strategy's directory, beside
`backtest/` (`alpha_signal.parquet`, `factor_accuracy.parquet`, `premium_accuracy.parquet`,
`alpha_by_horizon.parquet`, `alpha_by_group.parquet`, `grinold_kahn.parquet`). It re-runs nothing:
it is a pure reader of what the backtest already wrote.

---

## Caveats

- **Survivorship bias is mitigated, not eliminated.** Point-in-time membership masks non-members to
  zero weight, but delisted tickers whose price history yfinance no longer serves simply never enter
  the universe.
- **Costs are a flat per-side rate and a flat borrow fee.** The primary numbers are net of 5 bp per
  side on every ledger trade and 30 bp a year on the short side (see
  [*Costs in the P&L*](#costs-in-the-pl)); there is no spread model by name, no market impact, no
  hard-to-borrow fee and no capacity model. `Break-even bps` says how wrong the rate can be.
- **Returns are simple weekly returns on Friday closes, finished weeks only.** A rebalance dated
  Friday uses that week's completed bar. When the price panel ends before its last week's final
  trading day (a Thursday refresh), that week is left out of every weekly panel and the backtest
  (`universe.drop_incomplete_week`, with the NYSE full-day holidays in
  `pipeline/data/trading_calendar.py` deciding, so the Thursday before Good Friday is a finished
  week); the runner prints the dropped week and `data["incomplete_week"]` carries it (audit A10).
  Live trading before the close still works off an unfinished bar; the backtest does not simulate
  that execution delay.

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

See [`EXTENDING.md`](EXTENDING.md) for how to add a component, an estimator or a preset. Three
notebooks sit under [`Notebooks/`](Notebooks/):

- [`Tutorial.ipynb`](Notebooks/Tutorial.ipynb) goes through the default model one piece at a time
  at a single rebalance date. It covers the spec key by key; `B` block by block; `F` before and after
  shrinkage and VIX scaling; `D`; `Sigma`; `mu` from `risk_only` and `factor_premia`; and the solve.
  It then runs a short walk-forward (about two minutes) with its risk diagnostics, and closes with a
  worked custom `factor_cov` component and a worked custom return estimator. It is committed with its
  outputs.
- [`sector_analysis.ipynb`](Notebooks/sector_analysis.ipynb) breaks down a strategy's saved
  `oos_weights.parquet` by GICS sector and sub-industry (default `LO minvar tradable` from
  `specs/champions.yaml`).
- [`Macro_Data.ipynb`](Notebooks/Macro_Data.ipynb) examines the macro panel: stationarity,
  distributions, autocorrelation and seasonality, plus the VIX ratio the risk model reads.

The last two are committed without outputs. All three read only what is on disk, and they run in the
repo's venv (`source .venv/bin/activate`, then `jupyter lab` or `jupyter nbconvert --execute`).
