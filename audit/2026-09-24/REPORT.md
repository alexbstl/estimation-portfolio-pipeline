# Estimation and portfolio pipeline audit — 2026-09-24

**Assessment: the project is a useful research framework, but its current results are not reliable enough to establish an investable edge.** There are confirmed implementation errors in accounting, cache isolation, forecasting and diagnostics, plus material point-in-time data limitations. These affect different parts of the pipeline; they do not all affect every strategy. In particular, the macro forecast findings affect the macro champions, while the accounting, data and cache findings also matter to covariance-only comparisons.

Reviewed checkout: `97a0883dae3f16a906dcd1af36d1c592ccc062f9`. This audit adds evidence and reproducible checks only. It does not change model code, existing market data, saved backtests, baselines, or execution settings.

## Verification and scope

- Existing suite: **765 passed in 107.79 seconds**, using `.venv/bin/python -m pytest tests -q`.
- Independent audit: **19 correctness expectations fail**, reproduced on synthetic inputs. These are explicitly marked strict expected failures so that this audit does not make ordinary test discovery unusable. `--runxfail` exposes the actual failing assertions; an unexpected exception is not treated as a confirmed finding.
- All **518 strategies** in the top-level active YAML specs could be instantiated. There were 18 warnings about inherited characteristic-model options being discarded for PCA; no construction failures. This checks construction, not economic validity or full execution of every combination.
- Parsed 64 active Python files for syntax. Inspected the three active notebooks' code-cell/output structure; no stored error outputs. Did not execute notebooks or legacy archived programs.
- Existing saved regression outputs match the existing baseline exactly. **This was a comparison of files already on disk, not a fresh historical rerun.** The baseline checker itself has a correctness defect, described below.
- Read the active data, covariance, expected-return, optimization, walk-forward, evaluation and diagnostic implementations, relevant research documentation, runner and local execution scripts. Inspected the local saved data and selected current champion outputs.
- No market-data download, broker connection, order submission or live deployment was performed. Vendor history, every historical corporate action, and external trading-node state were not independently reconciled. A review and test suite cannot prove the absence of further defects.

Evidence: [audit/2026-09-24/test_correctness.py](../../audit/2026-09-24/test_correctness.py), [audit/2026-09-24/reproduction_results.txt](../../audit/2026-09-24/reproduction_results.txt), [audit/2026-09-24/saved_data_evidence.json](../../audit/2026-09-24/saved_data_evidence.json), [audit/2026-09-24/existing_baseline_comparison.txt](../../audit/2026-09-24/existing_baseline_comparison.txt), [audit/2026-09-24/spec_validation.txt](../../audit/2026-09-24/spec_validation.txt).

Priority P1 means correct before trusting affected model comparisons or execution. P2 means a material secondary correctness or completeness issue. Severity is conditional on using the affected feature.

## Findings to address first

### 1. P1 — GARCH cache entries are shared across different residual models (A03)

[pipeline/estimation/idio.py:185](../../pipeline/estimation/idio.py:185) builds the cache key from raw daily asset returns, dates, assets and GARCH order. But [pipeline/estimation/idio.py:212](../../pipeline/estimation/idio.py:212) fits GARCH to **residuals**. Different factor counts, factor models, characteristic sets or exposure timing can produce different residuals from identical raw prices and hit exactly the same key.

The reproduction asks for fits on residual panels scaled by 0.1 and 0.9. Only one fit runs: the second request gets the first panel's parameters. This can make comparisons depend on strategy order, pre-existing cache contents, or worker scheduling. Atomic file writes protect file integrity, not semantic correctness. The existing sequential/parallel test uses sample idiosyncratic variance, so it does not test this case.

**Change:** hash the actual ordered residual panel and its dates, plus the fitting/version configuration. Verify cold-cache, warm-cache, reversed-strategy-order and parallel runs agree across genuinely different risk models. Invalidate the affected existing cache before rerunning research comparisons.

### 2. P1 — The macro model carries coefficients between incompatible PCA bases (A04)

[pipeline/backtest.py:144](../../pipeline/backtest.py:144) refits the independent alpha factor model every rebalance. [pipeline/returns/macro_kalman.py:460](../../pipeline/returns/macro_kalman.py:460) refits Phi only on its schedule or when factor count changes. The champion uses `refit_freq: 4`; there is no loading alignment or coefficient transport between these fits.

PCA component identity can change by sign, rotation, reordering, and universe changes without changing K. Old Phi rows then refer to a different coordinate system. The reproduction uses two equivalent one-factor bases differing only by sign, while retaining the previous fit: the asset forecast changes from +1% to -1%.

**Change:** fit the mapping in the current basis every time, or freeze the basis with the mapping and explicitly define when both change. If transporting state, test sign flips, permutations, rotations and changing universes; matching columns called `PC1` is insufficient.

### 3. P1 — The reported macro forecast is a filtered current state, with inconsistent time units (A05, A06)

[pipeline/returns/macro_kalman.py:529](../../pipeline/returns/macro_kalman.py:529) returns the last **filtered** state as the future expected return. The stated model requires the next prediction `a*x_T + Phi*z_T`. The lagged regression at [pipeline/returns/macro_kalman.py:320](../../pipeline/returns/macro_kalman.py:320) is also inconsistent with applying the same-date macro input before assimilating that date's return.

The controlled case `a=0`, no macro input, returns a +0.5% forecast despite the model's next-period conditional expectation being exactly zero. Thus even without market data this does not implement the documented forecast equation.

The daily branch also applies weekly Phi/a dynamics to daily observations, divides macro input and Q by five, but leaves R equal to the **weekly** factor variance at [pipeline/returns/macro_kalman.py:511](../../pipeline/returns/macro_kalman.py:511). A weekly variance of 0.02 reaches the daily filter unchanged; under the simple five-independent-days convention already used by this code, it would be 0.004. A weekly persistence estimate likewise cannot simply be applied five times unchanged and retain its weekly interpretation.

**Change:** specify a single time grid, align the transition's predictors with its target, and return a genuine forecast over the portfolio holding horizon. Either fit daily dynamics consistently or retain a weekly state model with a justified daily observation equation. Test simulated known state processes; dividing R by five alone does not resolve the full temporal model.

### 4. P1 — The backtest implicitly trades weekly, and turnover ignores drift (A01, A02)

[pipeline/backtest.py:567](../../pipeline/backtest.py:567) forward-fills target **weights**, then applies them afresh every week. Between scheduled rebalances, a self-financing portfolio holds shares and its weights drift. The code instead restores target weights each week without recording those trades. [pipeline/backtest.py:258](../../pipeline/backtest.py:258) and [pipeline/metrics.py:73](../../pipeline/metrics.py:73) also compare new targets with previous targets, rather than the holdings immediately before the trade.

Two names start at 50/50. A rises 10% in week one, B rises 10% in week two. Holding the shares earns 10.00%; this code reports 10.25%. This is an accounting difference, not a statistical estimation issue. Additionally, the initial all-NaN shifted-weight row is summed to zero, creating a return observation before the strategy has held anything.

With the saved **GE 1.25 RA3** targets and current cached returns, a read-only calculation using drifting weights changes average two-sided turnover from **30.19% to 34.68% per rebalance**. The largest weekly return difference is **138.22 basis points**; average annualized arithmetic return changes by **-9.08 basis points**. These numbers hold targets fixed; they are not the result of rerunning an optimizer with corrected turnover constraints. The analogous long-only minimum-variance calculation changes turnover from 29.27% to 29.77%.

**Change:** use one holdings/NAV/cash ledger for realized returns, pre-trade weights, constraints, transaction costs and turnover. Reset holdings only on actual execution dates. Treat the initial period explicitly and model entries, exits and corporate actions.

### 5. P1 — Universe selection and classification are not point in time (A09; additional source evidence)

[pipeline/data/universe.py:129](../../pipeline/data/universe.py:129) evaluates history length, missingness, median prices and bad-price exclusions using the **entire** dataset before the historical simulation. A later collapse or vendor defect can erase a company from all earlier years. The reproduction changes only prices after day 30 and changes inclusion from `['A']` to `[]` even though the earlier information is identical. Historical membership masks do not undo this selection.

The default characteristic model also uses today's classifications at [pipeline/estimation/characteristics.py:543](../../pipeline/estimation/characteristics.py:543) and chooses its industry column set from today's constituents at [pipeline/estimation/characteristics.py:601](../../pipeline/estimation/characteristics.py:601). In the locally cached data, **59 of 328 active names on 2014-01-03 have no entry in today's classification table**, so they go to `Unknown`; in 2020 the count is 48 of 438. Reclassified surviving companies receive today's labels historically. This is documented in places, but remains a material limitation of the default risk-model comparisons.

**Change:** calculate eligibility at each decision date; distinguish vendor correction from ex-post exclusion; use dated security identifiers, listings, membership and classification histories. Measure coverage and performance sensitivity to missing/delisted names. Keep the current classification approximation explicitly separate from a claim of point-in-time historical validation.

### 6. P1 — Macro data uses observation dates and current vintages, not historical availability

[pipeline/data/macro.py:21](../../pipeline/data/macro.py:21) requests FRED observations without a historical real-time period; [pipeline/data/macro.py:86](../../pipeline/data/macro.py:86) stores the observation date and value. The macro consumers slice that index and resample it, with no per-series release timestamp or vintage control.

FRED explicitly says that the default real-time period gives what is known **today**, whereas historical periods retrieve what was known then. [FRED real-time documentation](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html). Availability also differs from observation date: the current continued-claims page labels an observation **2026-09-12** updated **2026-09-24**. The current resampling can make it available on September 18. [FRED continued claims](https://fred.stlouisfed.org/series/CCSA). The daily SOFR page likewise shows a September 23 observation published September 24. [FRED SOFR](https://fred.stlouisfed.org/series/SOFR).

The synthetic tests do not quantify historical revision effects; the fetch and alignment code establish that those protections are absent. The issue affects the default macro alpha input list, including continued claims and SOFR.

**Change:** build an as-of release/vintage table. A decision at time t can see only records released by t. Use conservative series-specific release lags when true vintage data is unavailable, and clearly label that approximation. Reassess macro alpha after the correction.

### 7. P1 — Data refresh and live timing do not match the historical trading assumption (A10)

[trading/cron_daily_update.sh:16](../../trading/cron_daily_update.sh:16) runs `--force-backtest` without `--update-data`. [run_experiment.py:360](../../run_experiment.py:360) preserves the seven-day data refresh gate. A job named daily update can therefore repeatedly refit using the same old prices. The local prices end on September 18 and the macro frame on September 17; those dates are observations, not proof that a remote node has the same state.

[pipeline/data/universe.py:23](../../pipeline/data/universe.py:23) also resamples a partial week to its upcoming Friday without marking it incomplete. The reproduction's Thursday data produces a Friday-dated return. [trading/cron_biweekly_trade.sh:2](../../trading/cron_biweekly_trade.sh:2) describes trading Friday before close using Thursday's run, whereas historical results use completed Friday bars and receive the following full close-to-close return. There is neither an execution-delay model nor an explicit partial-bar policy that reconciles the two.

**Change:** make refresh explicit, record last observed timestamps and bar-completion status, require a fresh successfully completed approved run, and simulate the same signal cutoff and execution time used by deployment. Also refresh macro/benchmark datasets independently: the early return in [pipeline/data/store.py:589](../../pipeline/data/store.py:589) skips those updates whenever stock prices are already current.

### 8. P1 — Recent output files are reused after changing the experiment (A17)

[run_experiment.py:552](../../run_experiment.py:552) checks only strategy output existence and modification age. Changing risk aversion, a model parameter, the source data, or code does not invalidate fresh output files. The reproduction changes RA to 99 and the runner prints that setting while reusing the previous output. `--update-data` alone can similarly leave a recent backtest in place. A CLI forced redownload does force the backtest; that exception does not solve ordinary reuse.

**Change:** persist a run identity containing the fully resolved strategy spec, relevant code/version information and input-data fingerprints. Separate evaluation-only changes from changes requiring a rerun. Reuse only completed matching runs. Write each run to a new directory and atomically publish its manifest after all artifacts are present.

### 9. P1 — POET adds residual variance a second time (A08)

[pipeline/estimation/residual.py:42](../../pipeline/estimation/residual.py:42) discards the `d_resid` produced by `absorb_into_factors`, and [pipeline/estimation/composite.py:89](../../pipeline/estimation/composite.py:89) retains the original D after adding residual eigenfactors. The added factors have positive diagonal variance; they are not exclusively off-diagonal corrections.

With sample D and all residual eigencomponents retained, the reproduction produces **twice** the intended marginal residual variance. This contradicts the covariance decomposition documented in [docs/poet_math.md:80](../../docs/poet_math.md:80). With fewer components the duplication is partial; with GARCH D its size varies.

**Change:** decide whether POET supplies the residual covariance itself or supplies a correlation shape scaled to GARCH marginals, and use the remaining diagonal consistently. Test both the covariance reconstruction and preservation of intended marginal variances.

### 10. P1 — Optimizer validity and fallback semantics are incomplete (A07)

[pipeline/portfolio.py:97](../../pipeline/portfolio.py:97) enforces `sum(w)=1` unconditionally and then adds `sum(w)=0` for dollar neutrality. Every such problem is infeasible; the reproduced output falls back to `[0.5, 0.5]`, a fully invested long portfolio.

The broader issue is accepting any non-None solver vector at [pipeline/portfolio.py:186](../../pipeline/portfolio.py:186) without explicit constraint-residual checks. Solver status can report reduced accuracy; a returned vector is not by itself a feasibility certificate. [CVXPY status documentation](https://www.cvxpy.org/tutorial/intro/).

On universe changes, [pipeline/backtest.py:258](../../pipeline/backtest.py:258) removes exited positions before the solve and passes `constituent_mask=None`. The forced-exit handling inside `solve_optimization` is consequently bypassed. A fallback can have net weight below or above one after this truncation; successful solves also omit exited positions from their turnover budget. Initial equal-weight and low-universe fallbacks can violate maximum-position limits. Current saved champion net weights inspected here are close to one; this is not a claim that these failures happened in those runs.

**Change:** validate feasible configurations before running, choose the correct net-exposure target, check the returned solution against every constraint, and explicitly account for mandatory liquidations. Persist solver status, residuals and fallback reasons in the run manifest. Do not export an invalid fallback as a tradable target.

## Other reproduced errors

| Check | Priority | Finding and required correction |
|---|---|---|
| A14 | P1 for EW comparisons | [pipeline/backtest.py:801](../../pipeline/backtest.py:801) averages returns over the full cleaned historical ticker superset. Nonmembers and missing returns filled with zero enter the benchmark. A one-member equal strategy earns 10%, while its purported EW benchmark earns 5% in the reproduction. Build benchmark holdings from the same dated investability rules and execution convention. |
| A16 | P1 for validation | [scripts/regression.py:95](../../scripts/regression.py:95) records index/column mismatches only as text; [scripts/regression.py:263](../../scripts/regression.py:263) does not make them failures. Deleting a weights row still returns PASS. Fail on schema/index changes unless explicitly approved, as well as numerical differences. Add an immutable, small portable fixture with provenance. |
| A18 | P1 when disabling clipping | `max_weekly_return: 0` means off in [pipeline/backtest.py:625](../../pipeline/backtest.py:625), but [pipeline/estimation/characteristic_panel.py:406](../../pipeline/estimation/characteristic_panel.py:406) unconditionally clips to `[0, 0]`. All characteristic factor returns and residuals become zero. Use the same explicit off behavior everywhere, including realizations. |
| A11 | P2 | [pipeline/estimation/factor_models.py:477](../../pipeline/estimation/factor_models.py:477) always realizes FWL ETF factors from the first row after the fitting window. [pipeline/backtest.py:342](../../pipeline/backtest.py:342) invokes that callback for eight different weeks. Week two's 7% ETF return is recorded as week one's 1%. Pass the realization date through the factor interface. This affects multiweek alpha diagnostics; the first-week risk realization is the intended row. |
| A15 | P2 | [pipeline/alpha_diagnostics.py:928](../../pipeline/alpha_diagnostics.py:928) splits groups by forecast date, while their forward labels can cross the holdout boundary. Selection-window IC and factor accuracy can consume holdout returns, especially at longer horizons. Purge labels whose realization end reaches the cutoff, including selection-half comparisons. |
| A12 | P2 | [pipeline/specs/loader.py:241](../../pipeline/specs/loader.py:241) silently drops unknown backtest fields. `risk_aversoin: 20` uses the default without rejecting the typo. Validate keys/types/ranges and cross-field constraints; require an explicit extension namespace for custom parameters. |
| A19 | P2 | [pipeline/data/store.py:723](../../pipeline/data/store.py:723) loads cached historical constituents whenever the file exists, even with `use_historical_constituents: false`. Honor the resolved config independently of cache history. |
| A13 | P2, execution | [trading/common.py:125](../../trading/common.py:125) rounds every fractional sell down as though it were an opening short. A requested full liquidation of a 0.5-share long creates no order. Separate reduction of existing longs from opening shorts and apply appropriate broker quantity rules to each leg. |

A02, the fabricated initial zero, is discussed with accounting above. The numbered checks are individual reproduced expectations, not a claim that each requires an independent architectural change.

## Completeness and methodological concerns

These are important limitations or design improvements, rather than all being additional demonstrated code failures.

**Economic P&L is incomplete.** The reported series is gross of transaction costs; `tc_penalty` modifies the objective but does not debit returns. There is no explicit borrow-fee, financing, spread, impact, short-availability or liquidity model. With two-sided turnover around 0.347 per biweekly rebalance, an *illustrative assumed* 10 basis points per dollar traded would cost roughly `0.347 * 26 * 0.001 = 0.90%` annually before borrow and impact. This is a sensitivity calculation, not an estimate of actual execution costs. Report a cost curve and the break-even cost at which claimed alpha disappears. The age-based tax penalty is a heuristic, not lot-level realized-gain tax accounting; sign changes and added lots also need distinct ages.

**Missing returns and terminal events need explicit policies.** [pipeline/backtest.py:623](../../pipeline/backtest.py:623) fills all missing returns with zero and uses the resulting panel for realized P&L as well as fitting. An unavailable held security therefore contributes no move; there is no terminal-loss, merger-consideration or delisting ledger. Clipping extreme *realized* returns at the data-cleaning bound changes economics too. Use flagged exclusions or independently repaired data for estimation; do not silently transform a genuine realized gain/loss. The global 156-week history requirement can exclude short-lived failed listings entirely. The README acknowledges unavailable delisted prices, but the implications are larger than a small coverage caveat.

**Fundamental style inputs need proper corporate-action accounting.** [pipeline/estimation/characteristics.py:503](../../pipeline/estimation/characteristics.py:503) uses dividend-adjusted prices for market capitalization; its own docstring acknowledges the resulting distortion. [pipeline/data/fundamentals.py:1074](../../pipeline/data/fundamentals.py:1074) infers splits from ratios of filed share counts. This cannot reliably distinguish a split from a round-sized issuance, merger or erroneous filing, and a split after the latest filing is not yet represented. Share classes can also require different market-cap treatment. Keep raw prices, explicit split factors, dividend history, class identifiers and filing acceptance times. The existing as-of filing join and identity overrides are useful, but do not prove these derived exposures are historically accurate.

**The selection history is already part of model development.** The README explicitly says prior champions were chosen on the full sample, and the repository contains repeated refinement grids. Turning on a holdout field now does not make a period that informed previous choices untouched. Preserve a trial ledger; use nested chronological selection, realistic costs, complexity ablations and prospective frozen evaluation. Significance should account for the family of models actually tried, not just the surviving rows. A future untouched interval is more informative than another refinement on the same history.

**Risk calibration should compare the same realized exposures.** Portfolio QLIKE on each optimizer's own weights combines covariance quality with a changing portfolio. Use identical fixed or externally defined test portfolios across covariance models, alongside portfolio-specific diagnostics. Extend evaluation to the actual multiweek holding horizon; the current one-week score intentionally ignores later held weeks. Compare a small set of simple covariance baselines before adding more fitted VIX exponents or shrinkage controls. Domain assumptions behind spiked-covariance and eigenvalue corrections should be stress-tested under heterogeneous residual risk, missingness and changing universes.

**Some diagnostics are approximations that need clearer contracts.** Inverse volatility is not generally equal-risk-contribution risk parity, despite the `RP_Bench` label. The transfer-coefficient implementation uses marginal-volatility scaling and total weights, so its interpretation under correlated factor risk and an equity benchmark is limited. Factor-forecast pooling mixes refitted PCA directions over time; invariance and stable-basis tests are needed. Annual arithmetic mean is not CAGR; report both. Drawdown calculations in [pipeline/metrics.py:34](../../pipeline/metrics.py:34) and [pipeline/evaluation.py:199](../../pipeline/evaluation.py:199) omit initial wealth as a high-water mark, understating a window that starts with a loss. Tail-metric fits need explicit short/constant-series handling and a Student-t ES guard when fitted degrees of freedom are at or below one. Alpha horizon lookup is fixed to eight stored weeks even though rebalance frequency is not bounded to eight.

**Configuration and artifact provenance are incomplete.** `DataSpec` advertises `source`, `path`, `fred_api_key` and `fred_series`, but [run_experiment.py:64](../../run_experiment.py:64) does not route these into loading/configuration. The documented `data.fundamentals: false` is not a declared DataSpec field and is silently discarded. Earlier start dates do not automatically backfill existing cached price histories. Optional output files are only written when present, so reusing a strategy directory after changing return method can leave stale factor forecasts or diagnostics behind. Strategy-label normalization can also collide. Use an immutable resolved-spec manifest and explicit artifact set per run. Pin dependencies: the inspected environment uses pandas 3.0.5, while requirements permit pandas 2.x with different missing-return defaults. Specify missing-data semantics rather than inheriting defaults. Remove and rotate the embedded FRED credential; its value is intentionally omitted from this report.

**Numerical failure must be visible.** [pipeline/estimation/garch.py:59](../../pipeline/estimation/garch.py:59) suppresses all fit warnings and accepts returned parameters without checking `convergence_flag`; nonconvergence is not necessarily an exception. Record fit status, finite/positive variances and meaningful fallback rates. Add shape/asset-order checks and invariants for `CovEstimate`/`ReturnEstimate`, and check that the covariance used in diagnostics matches the actual optimizer quadratic form within declared numerical regularization tolerances.

**Execution is a prototype.** The local scripts load the final row of whichever weights file they find without an approved-run ID, freshness rule or constraint check. Missing prices are skipped rather than triggering a portfolio-level revalidation. Sell requests precede buys, but submissions are not reconciled to fills before buys proceed; open orders and partial fills are not incorporated into planning, and timestamps alone do not provide rerun idempotency. Errors are printed and execution continues, without a mandatory nonzero failure exit. The IBKR path submits `delta_shares` while the common preview displays `traded_shares`, so preview and submission can differ. Test order planning with a fake broker before any production change. Old, unreferenced champion directories also remain on disk; a few contain spectacularly invalid weight sums. Those are archival artifacts, not evidence that the current champion outputs have the same defect, but automatic selection by file modification time must not admit them.

## Recommended sequence

1. **Make the evidence trustworthy:** fix run identity, residual cache keys, strict validation and the regression gate. Freeze a read-only snapshot of inputs, resolved specs and environment. Promote the relevant audit expectations into the main test suite as each fix is implemented.
2. **Repair the economic simulation:** implement drift-aware holdings, dated executions, forced exits, costs and missing/terminal-return policies. Repair EW and eliminate the fabricated first observation.
3. **Enforce historical availability:** fix universe selection, classifications and macro release/vintage alignment; quantify unavailable history rather than silently treating it as clean.
4. **Repair model equations:** align PCA/Phi, forecast time indices and daily/weekly units; repair POET's diagonal and clipping-off behavior. Validate against simulated processes with known truth and analytical covariance identities.
5. **Re-run a small, predeclared comparison:** equal weight, shrinkage/sample minimum variance, current characteristic minimum variance, and repaired macro alpha, with identical execution and costs. Decompose every change in weights and P&L. Existing tuned parameters are not presumed optimal after these corrections.
6. **Then assess edge prospectively:** freeze choices, track genuinely unseen net performance, and reconcile paper execution to the same ledger before increasing model complexity or depending on the execution layer.

The strongest aspect of the project is its separation of risk estimates, alpha estimates and portfolio construction, plus its extensive existing tests and explicit diagnostic artifacts. Those interfaces make these repairs feasible. The missing assurance is that the interfaces preserve information timing, units and self-financing accounting; passing tests of current outputs does not establish those properties.

## Reproducing the audit

From the repository root:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m pytest audit/2026-09-24/test_correctness.py -q --runxfail --tb=short
.venv/bin/python audit/2026-09-24/inspect_saved.py
.venv/bin/python scripts/regression.py compare
```

The second command is **expected to fail 19 assertions on this checkout**. Without `--runxfail`, the cases are strict expected failures; that result records unresolved defects, not a clean bill of health. `inspect_saved.py` is read-only and its numbers can change when local data or saved targets change. A full corrected historical rerun remains work for the remediation phase.

---

# Project response — 2026-09-25

Written against the audited checkout `97a0883`. Every one of the 19
reproductions in `test_correctness.py` was re-run and fires as described;
none is disputed as a statement about the code. What this response adds is
whether each finding touches a path the project actually runs, what was
verified beyond the audit's synthetic cases, and what was done. Fixes landed
as nine commits, `db8c1f5..60138b5`, on `rework/estimation-abstraction`.

The project's position, so the audit can be read against it: the risk model
(the characteristic factor model, the VIX-scaled factor covariance and the
GJR-GARCH specific variance) is the product. Every alpha estimator tested,
including the deployed champion's macro Kalman, has been scored at the source
and found to have no measurable forecast power (`specs/alpha_*.yaml`,
`scripts/alpha_signal.py`). The candidate book is `LO minvar tradable`, which
carries no alpha. That is why a defect in the macro forecast changes nothing
here and a defect in the specific variance changes everything.

## Confirmed, and it had moved the numbers we rely on

**A03, the GARCH fit cache.** Confirmed exactly as described. Two facts the
audit did not have: the cache held only 77 entries, all written on 21 and 23
September, so every risk-model comparison in that period shared one set of
fits; and the earliest entry predates the exposure-timing default flip
(`153b906`, the same day) by about 17 hours, so fits made on
contemporaneous-exposure residuals were live after the default changed.

Verified by re-running the two champion rows with the cache disabled
(`--no-cache --force-backtest`, no data refresh; results kept in
`output/backtest_compare/audit_cold_cache/`):

| Book | Saved Sharpe | Cold-cache Sharpe | Max weight change | QLIKE |
|---|---|---|---|---|
| LO minvar tradable | 0.790 | 0.797 | 1.7 pp | 1.571 → 1.552 |
| GE 1.25 RA3 | 0.798 | 0.800 | 1.1 pp | 1.284 → 1.266 |

Weekly returns differed by up to 41 bp in individual weeks. Calibration was
unchanged and the clean run marginally better. The ranking of the week's
comparisons stands, because every row shared the same fits, but none was
strictly clean and the regression baseline encoded the contaminated ones.

**Done (`db8c1f5`).** The key digests the residual panel actually fitted
(values, dates, names) plus the GARCH order. The cache was cleared. On the
regression spec the four rows fitted on characteristic or FWL residuals
moved (weights by up to 2.0 pp, Sharpe by up to 0.04 on `fwl macro`) and the
four PCA rows stayed at exactly 0 diff, which pins the contamination to the
mechanism the audit described. Baseline re-saved as the first clean-cache
baseline; a warm-cache rerun afterwards was 0 diff.

## Confirmed accounting and tooling defects, fixed

**A01 / A02, targets re-applied weekly, turnover target to target.**
Confirmed. The audit's read-only recomputation on the saved targets was the
right size (GE 1.25 RA3 turnover 30.2% → 34.7% drift-aware; −9 bp/yr).
**Done (`200cf0c`, `8d03ed7`).** The book now drifts between rebalances
(w_i' = w_i(1+r_i)/(1+w·r), in the docstring); the walk-forward passes the
drifted book as the previous weights, so the turnover limit, trading
penalties and holding statistics measure real trades; `pre_trade_weights.parquet`
is saved beside the targets and turnover is target minus pre-trade. A name
with no return that week is sold at its last available price into cash,
delisting returns being unavailable. The audit's two-name case now gives
exactly 10.00%; a rebalance-every-week case reproduces the old numbers to
1e-18. The fabricated first row is gone. Effect on the champions, with the
cache also clean:

| Book | Sharpe | Vol | Turnover | Vol bias | QLIKE |
|---|---|---|---|---|---|
| GE 1.25 RA3 | 0.798 → 0.841 | 22.34 → 21.58 | 30.19 → 30.20 | 0.940 → 0.932 | 1.284 → 1.258 |
| LO minvar tradable | 0.790 → 0.793 | 13.15 → 13.10 | 29.27 → 29.34 | 0.918 → 0.920 | 1.571 → 1.561 |

The long-short books gain because the old accounting rebalanced them to
target every week at no cost; the minvar floor barely moves; the ranking is
unchanged. One consequence is open: `GE unconstrained RA2` now has two
solver fallbacks in March 2020, when its drifted book blew past the position
limits and forcing it back inside alone consumed most of the turnover budget.
Recorded in TODO.md; the likely fix, exempting forced moves from the
turnover budget, is the audit's A07 point about mandatory liquidations.

**A16, regression gate.** Confirmed. **Done (`e2393ce`):** any index or
column difference fails.

**A15, holdout labels.** Confirmed. **Done (`441d684`):** selection masks
and selection halves take the horizon and drop forecast dates whose labels
reach the cut; the holdout mask is unchanged.

**A12, unknown spec keys.** Confirmed. **Done (`f1d522e`):** unknown keys in
any typed section raise, naming the key, the section and the nearest known
field. All 37 live specs and 518 strategies were re-validated; no typo was
hiding. Covariance and returns blocks still pass undeclared keys to the
estimator by design.

## Confirmed, on paths that are abandoned or unused

**A04, A05, A06 and the macro vintage finding: the macro Kalman estimator.**
All confirmed, and the deployed champion runs it in daily mode, so it has all
of them. This does not change the project's conclusion about the alpha; it
strengthens it and supplies a mechanical reason the source-level diagnostics
found nothing. The risk model is unaffected: its only macro input is the VIX
level, a same-day unrevised series, and the conditioning experiment used
daily market series only. **Not fixed:** the estimator is a candidate for
retirement rather than repair; decision pending. The release-lag point stands
for any future macro input.

**A08, POET.** Confirmed for POET, which is not the default and survives
only as a regression row and a sweep spec. The default characteristic model
was checked and is not affected: its residual panel has the residual
principal components removed before D is fitted
(`factor_models.py`, the `residuals = E - f_pca @ L.T` branch), and the
debias step moves variance from F into D rather than counting it twice.
**Not fixed:** fix the diagonal or prune with the other rejected options;
decision pending with macro Kalman.

**A14, the equal-weight column.** Confirmed but immaterial. On the cleaned
665-name universe, names without a return in a week fall from 12% in 2014 to
2% in 2024; the zero fill cost the column about one point of annual return
over the sample (16.2% against 17.4%). No spec benchmarks against it (all
use SPY) and the equal-weight bar in the standing test is the walk-forward
`EW` strategy row, which was correct. **Done (`8d03ed7`):** the column now
averages names with a return that week. The audit's test also expects index
membership to apply; that was not done.

**A07, A18, A19, A11.** All confirmed, all latent: no live spec sets dollar
neutrality, a zero clip or the membership flag off, and FWL survives only as
a regression row whose first-week realization is the intended one.
**Done (`8d03ed7`):** net exposure is 0 for dollar-neutral and 1 otherwise,
dollar-neutral with long-only is refused at load; clip 0 means off at all
four sites; the membership flag is honoured. **Not fixed:** A11, pending the
FWL decision.

## The execution layer

A10, A13 and the "execution is a prototype" paragraph are confirmed and not
disputed. The trading node runs the old champion untouched by design, and
these are inputs to the pending decision on what replaces it. **Not fixed
here.**

## Known limitations and methodology

The audit is right that eligibility uses full-sample statistics, that
today's GICS labels are applied historically, that delisting returns are
absent and missing returns are zero, and that costs enter the objective but
not the returns. All are documented and all bias the absolute level of every
row upward while leaving relative comparisons mostly intact, because every
row shares them. Point-in-time classification and delisting returns need
purchased data. Two suggestions are adopted as written and scheduled:
scoring covariance models on a fixed set of test portfolios, and a trial
ledger so the multiple-comparison bar counts everything tried. The run
manifest (A17) is the right design and is scheduled; the age-based reuse
rule did not affect the week's comparisons, which were run with the
backtest forced. The remaining points (drawdown high-water mark, the
risk-parity label, arithmetic versus compound return, GARCH convergence
flags) are accepted as improvements and listed in TODO.md.

## Security and environment

The hard-coded FRED default is confirmed. **Done (`318bfec`):** the default
is removed and only `FRED_API_KEY` is read, with a clear error before any
request if it is unset; cached macro data still loads offline. The value
remains in git history and must be rotated by its owner. pandas and numpy
are pinned to their installed majors.

## State after this response

- 837 tests pass with warnings as errors; the regression gate passes at 0
  diff against a baseline re-saved three times in this batch (clean cache,
  benchmark column and first row, drifting book), each with a note.
- Seven of the audit's expectations now pass as written (A01, A02, A07, A12,
  A16, A18, A19). A03's test no longer matches the changed `_refit`
  signature, A15's calls the masks without a horizon, A14's expects index
  membership; the project's own tests cover the fixes.
- Open: macro Kalman and POET retirement; the execution layer; the run
  manifest; the forced-move turnover exemption; FRED key rotation.

---

# Response to the verification round — 2026-09-25

Written against `146fe34`. All four follow-up reproductions in
`verification/test_response.py` fire on the checkout the verification
reviewed; all five findings are accepted. Two statements in the first
response were wrong or overstated and are corrected below. Fixes landed as
`2d14da8..fba2b07`; the comparisons that pinned the risk-model defaults were
then re-run on the clean cache and corrected accounting.

## V01. Buying names without current prices

Accepted, and the cause is worse than a missing tradability check. The
vendor stops serving a symbol on delisting or ticker change: BK trades as
BNY since 2026-04-15, and EA, HOLX, CTRA, AVB, EQR, IAC and SATS return
nothing since April. Twenty price columns went stale in 2026, 61 over the
sample, and the same happens at every historical acquisition (EVHC and ESRX
in 2018 are in the verification's own list). Three things then compound:
the membership history from the GitHub source ends 2026-03-17 and the mask
kept using that snapshot with a warning; selection asked only for 50%
coverage of the window; and zero-filled returns make GJR-GARCH collapse.
Reconstructing the last rebalance's risk inputs: the six dead names had
specific variance about 70 times below the universe median, the six
lowest-risk assets in the universe, with zero style exposures. A
minimum-variance book buys them at the cap. This was a data-layer gap, not
a convention.

**Done.**
- `2d14da8`: a name is active only if its last valid weekly return is at
  the rebalance date or at most `max_stale_weeks` (new typed field, default
  1) before it; `last_valid_date` is the single definition, exposed as
  `data["last_price_date"]`; `scripts/price_health.py --stale-days` lists
  stale columns. Only the 2026 rebalances moved; the 12.3% and 8.2% of NAV
  the candidate book held in dead names on 2026-06-12 and 2026-08-07 are
  gone.
- `2a6bdbc`: an explicit `TICKER_RENAMES` map (`BK: BNY`) spliced at load;
  the membership history is extended with the current Wikipedia snapshot on
  every refresh, so it keeps moving after the source ends. BNY's prices wait
  on the next real refresh, which was not run here so that the price panel
  stayed fixed for the comparisons below.

**Remaining.** With the default of one week, two rebalances of the
candidate still buy a name in its last priced week (HOLX 2026-04-17, AVB
2026-09-04). At the rebalance nothing in the data says the name is about to
go; a `max_stale_weeks` of 0 removes both at a cost of about 67 excluded
name-dates over 332 rebalances. The default is kept at 1 and the choice is
recorded in TODO.md. Corporate-action data (deal announcements, delisting
returns) would resolve it properly and is not in the repo.

## V02. Turnover: exits and forced liquidations

Accepted on both counts. **Done (`03a695f`).** Every trade goes to
`trades.parquet` (date, ticker, signed weight, kind ∈ rebalance / exit /
limit / unpriced). Reported turnover is the sum of all trades per rebalance
period, with a separate `Forced Turnover` column. The solve starts from the
pre-trade book after forced exits and limit cuts, and its budget is the
turnover limit plus the forced amount: forced trades are exempt from the
limit but recorded and reported. The docstring states the alternative
(charging them to the limit) and why it was not chosen: the solve becomes
infeasible whenever forced trades exceed the limit, which is exactly what
produced the two March 2020 fallbacks on `GE unconstrained RA2`. Those are
now gone, and its 0.964 Sharpe was an artefact of the stuck book (now
0.807). Solver fallbacks are zero on every champion row.

Two of the verification's tests fail as written for this reason, not
because the defect remains: `test_turnover_limit_includes_membership_exits`
asserts exits are charged to the budget, and
`test_reported_trades_include_the_synthetic_liquidation` measures turnover
as target minus pre-trade rather than from the ledger. The project's own
tests cover the chosen policy: the synthetic liquidation reports 1.0 total
with 0.5 forced; an exit of 0.2 is forced, discretionary trades bind at the
limit, and the total equals the sum of the ledger.

## V03. Dollar neutrality

Accepted; A07 was partial. **Done (`5bdad54`).** The first rebalance starts
from cash with the turnover limit off, and is recorded as a trade of the
full target. The verification's `test_dollar_neutral_with_default_turnover_is_feasible`
passes. This also removed an artefact that affected every book: the first
rebalances had been anchored to equal weight by the turnover limit.

## V04. "VIX only" was wrong

Accepted. The risk model's macro inputs are the VIX level and the ten-year
Treasury yield, through the `rate_beta` style. Both are market-observed,
unrevised series, so the vintage concern does not apply to them; the
publication lag of the Fed's rate release is minutes and immaterial to a
weekly model. The Stage B experiment used the high-yield OAS, which
publishes with a one-day lag; that experiment was negative and no leakage
benefit was claimed. The precise statement is: the macro Kalman defects do
not enter `risk_only` forecasts, and the risk model's two macro inputs
carry no revision risk. Availability timing for any future macro input
remains a requirement, as the original audit said.

## V05. "The ranking stands" was an overclaim

Accepted. Shared inputs are not a robustness test. The defensible statement
was that the two champion rows are locally insensitive to the cache
correction. The test is the re-run, below. The point about the macro Kalman
is also accepted: a broken implementation does not test the intended
hypothesis. It is withdrawn as an implementation, and the Stage A to C
negative results keep their own narrower interpretations. The sentence
about shared limitations biasing every row upward is withdrawn as a general
claim; with short positions the sign is not guaranteed.

## Re-run of the comparisons that pinned the defaults

Seven specs, about 140 rows, re-run on the clean GARCH cache and the
corrected accounting (drift, ledger, cash start, tradability), about an
hour of compute. Each spec's rows were compared with its saved outputs on
the aggregate statistics in `risk_metrics.parquet` and `metrics.parquet`
(vol bias, QLIKE, factor bias, Sharpe, turnover) by rank per base book.

| Spec | Decision it supported | Runs under today's timing | Result |
|---|---|---|---|
| exposure_timing_compare | lagged exposures | yes (it is the test) | Confirmed to the digit: factor bias median 1.23 → 1.03, min 0.56 → 0.80, max 2.15 → 1.72 on every book |
| exponent_refit_1 | all VIX exponents kept | yes | Confirmed; rank correlation 0.99 to 1.00 on every book, levels move ≤ 0.02 |
| fund_risk_compare | six fundamentals not adopted | yes | Confirmed; the one calibration edge the six had on the candidate book flipped against them |
| industry_compare | sub-industries + rate beta; full industry block rejected | no (pins contemporaneous) | Confirmed in shape; full block still rejected as hard |
| simple_model_compare | corr_shrink 0.15 + calm hinge | no | Confirmed on the candidate book (rank 1 before and after); reshuffle among the runners-up on the unconstrained long-short book |
| corr_eig_compare | per-direction correlation shrinkage stays off | no | Confirmed on the two minvar books the call rests on; one secondary alpha row reorders |
| vix_gamma_compare | separate exponent for the residual block | no | Not reversed, but one book's ranking is scrambled (rank correlation 0.07); the file is now evidence only for "uniform exponent is worse than the block split", which still holds |

No decision is reversed. Two caveats are recorded honestly. First, four of
the seven specs deliberately pin the pre-fix contemporaneous timing to keep
their historical rows comparable, so they re-test the old model under the
new cache and accounting rather than today's default; the three that run
under today's default are the cleanest confirmations. Second, several
figures the README cites for these decisions (per-VIX-bucket bias, hedge
attribution, residual co-movement ratios) came from one-off scripts that
are not in the repo, so the comparison is on the aggregate statistics.
Checking those scripts in is on the list.

## Champion numbers after all fixes

| Book | Sharpe | Vol | Turnover | Forced | Vol bias | QLIKE |
|---|---|---|---|---|---|---|
| GE 1.25 RA3 (deployed) | 0.792 | 22.0 | 33.7 | 2.0 | 0.938 | 1.274 |
| LO minvar tradable (floor) | 0.797 | 13.1 | 30.4 | 0.6 | 0.921 | 1.538 |
| GE unconstrained RA2 | 0.807 | 24.9 | 37.5 | 5.0 | 0.997 | 1.171 |
| LS minvar unconstrained | 0.971 | 12.6 | 76.7 | 0.3 | 0.938 | 1.507 |

The deployed champion now sits below the minimum-variance floor on Sharpe.
The long-short books lose most of what the drift accounting had given them
once forced trades are counted; the floor is unchanged. This is consistent
with the project's own conclusion that the risk model is the product and
the alpha adds nothing measurable, and it settles the re-selection question
the original audit raised: none of the alpha books justifies itself against
the floor.

## State

- 858 tests pass with warnings as errors; the regression gate passes at 0
  diff against a baseline re-saved once per step with a note.
- Of the verification's six checks, four pass and two fail on the policy
  difference described under V02.
- Open: `max_stale_weeks` default; BNY prices on the next refresh;
  corporate-action data; the one-off decision scripts to check in; macro
  Kalman and POET retirement; the execution layer; the run manifest; FRED
  key rotation by its owner.
