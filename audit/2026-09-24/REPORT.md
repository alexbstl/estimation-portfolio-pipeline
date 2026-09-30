# Estimation and portfolio pipeline audit — consolidated report

## Latest independent review — A17-R4 verified at d979fdf

**The known A17 code findings R1–R4 are now verified fixed in their tested scopes.** The latest full project suite passes **969 tests with warnings treated as errors**, the saved regression comparison has **zero differences**, and **nine independent R4 checks pass**. The price-dependent panel keys now change when needed and warm/cold calculations agree for all four price-sensitive styles under both exposure timings. TODO correctly records R4's closure. Historical input retention remains open; fingerprints do not restore old data. Detailed verification is at the end of this report.

**The catalog review is closed within its stated scope.** The substantive catalog findings and the two remaining manifest wording qualifications have been addressed. At `58b1faa`, all seven rankings, the rule-2 selection text and CSV, and the final candidate's bucket CSV reproduced from the archive; the CSV checks used a numerical tolerance of `1e-12`. All 30 hashes in TODO's audit section were on that branch. At `b91465f`, the seven panel fingerprints matched the cache then present. These are dated verification results; A17's historical-input-retention remainder remains open.

The champion spec is risk-only, schema defaults are `corr_shrink: 0.10` / `gamma_calm_named: 3.0`, and the previously checked saved final candidate Sharpe / Vol Bias / QLIKE are **0.801 / 0.970 / 1.501**. The five saved champion output sets still pass integrity checks, but their manifests record source revision `6a6eaae` and do not match today's source hash; they are historical runs, not fresh results from this checkout. The affected optional fundamental styles are not in the champion configuration. This review does **not** rerun the historical champions, independently verify the new EDGAR identity/corporate-action work, or establish full pipeline/deployment validity. Other open work remains catalogued in TODO and the project responses.

This report consolidates the original audit, independent verification and project responses. Read dated sections as historical assessments of their stated revisions. Source-line links in those sections refer to the versions reviewed then.

## Historical checked status — code at dbb5909 (superseded as current status)

**Historical implementation-review snapshot.** The following status and table describe `dbb5909`, before the subsequent availability, calibration and closing batches. They must not be read as the current checkout's status.

**Response at that review:** the additional agent response supplied by the user accepts the round-two findings and proposes another implementation batch; it does not close them. At that point HEAD `a4a565d` only tracked the review artifacts: production code was unchanged from the reviewed `dbb5909`.

The pipeline has improved substantially. The latest suite passes **858 tests with warnings treated as errors**; the saved regression comparison has **zero differences**. All ten saved champion return series reproduce exactly under the current accounting, and their rebalance ledger entries reconcile with target minus pre-trade weights to within `7e-18`. These are implementation and artifact consistency checks, not proof of executable performance or of the earlier model rankings.

| Finding | Current assessment |
|---|---|
| A01/A02: holdings drift and fabricated initial return | Core fixes verified; missing-price liquidation assumptions and final-interval turnover remain open under V01/V02. |
| A03: residual GARCH cache | Fix verified. Broader research conclusions require the separate comparison checks under V05. |
| A07 / V03: dollar neutrality and first portfolio | Cash-start fix verified, including the default turnover limit. General solver validity/fallback checks remain open. |
| A12/A15/A16/A18/A19 | Fixes verified in their tested scopes: typed keys, horizon purge, regression shape gate, clipping off, membership flag. |
| A14: equal-weight benchmark | Partial; membership and a tradable beginning-of-period universe remain unresolved. |
| A04/A05/A06/A08/A09/A10/A11/A13/A17 | Still open: macro basis/state/units, POET diagonal, point-in-time universe, partial-week/live timing, FWL horizons, fractional liquidation, stale-result reuse. |
| V01: unavailable-name purchases | The repeated six-name 12% allocation is gone. Two material stale-price purchases remain, and weekly-return freshness is not a current execution-price check. |
| V02: complete trading and forced turnover | Ledger and explicit forced-trade exemption verified for the earlier cases. Trades after the last rebalance are still omitted from turnover summaries. |
| V04: macro availability | “VIX only” corrected in the response, but the dismissal of release timing remains unsupported. |
| V05: comparison/ranking conclusions | Overclaims partly withdrawn. Seven saved comparison sets exist, but four still use contemporaneous exposure timing; the reruns do not fully validate today's defaults. |

Latest independently checked champion numbers: **GE 1.25 RA3 Sharpe 0.792**, **LO minvar tradable 0.797**. Other macro-alpha rows have higher saved Sharpes than the floor, so this pair alone does not settle alpha selection. The macro implementation and execution path have not actually been removed from the repo.

The final recheck below also documents a ticker-transition return gap, the correct source for the BK→BNY date, remaining daily-price staleness, and the limits of the research conclusions. No production code, market data, cache, baseline, backtest output, or execution configuration was changed in this consolidation/review.

---

# Original audit — 97a0883, 2026-09-24

**Historical assessment; see the current status above for fixes made since this review.**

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

# Independent verification round 1 — c487087

**Historical record, incorporated in full from VERIFICATION.md. Its unresolved/fixed statuses describe c487087, not the current checkout. The later response and final recheck below supersede those statuses.**

# Independent verification of the appended project response

Checked against `c487087` and the saved local outputs on 2026-09-24. The response itself is headed 2026-09-25. This is a verification of the response and its fixes, not another implementation pass. Production code, specs, caches, backtest outputs and trading configuration were not changed.

**Assessment: the response accurately describes several real fixes and its quoted current results, but overstates how complete the accounting repair is and how much confidence the remaining research results deserve. The candidate minimum-variance book still contains a material tradability defect.**

## Findings that change the assessment

### V01 — P1: the candidate book repeatedly buys names without current prices

The response describes missing-return positions being liquidated into cash as an accounting convention. In the actual saved candidate portfolio, this interacts with an incomplete eligibility check and becomes repeated simulated purchases and liquidations of unavailable names.

On **2026-05-01**, `LO minvar tradable` targets approximately **2% each in AVB, BK, CTRA, EA, EQR and HOLX: 12% altogether**. All six have missing weekly returns on that date. Their last available daily prices as of that rebalance are April 15 for the first five and April 7 for HOLX. The following week, the new drift implementation liquidates the six positions into cash. The same six-name, 12% pattern repeats at several subsequent rebalances.

The cause is visible in [select_window](../../pipeline/backtest.py:94): membership and at least 50% training-window return coverage suffice; there is no current-price/tradability test. The code can buy a name long after its most recent usable price, then [drift_weights](../../pipeline/backtest.py:583) assumes an exit at the last available price when the next return is missing. An unobserved price does not establish that such an exit could have executed.

This is not just a bankruptcy/delisting-data caveat. It also happens with ordinary price gaps. I have not inferred why each vendor column is missing or that each company was delisted. The problem is that the simulation claims trades without prices supporting them.

**Required correction:** distinguish eligibility for estimation from eligibility to trade; reject new orders without a valid execution price; represent held-but-unpriced positions separately from cash; and use explicit corporate-action or conservative missing-price policies. Then rerun the candidate. The current 0.793 Sharpe matches the artifact, but that does not validate an executable portfolio.

### V02 — P1: turnover limits and reported trading remain incomplete

There are two different gaps:

1. **Membership exits are omitted from the optimization constraint.** [solve_step](../../pipeline/backtest.py:255) truncates previous holdings to the active names before solving. In a synthetic example, prior weights `(0.4, 0.4, 0.2)` become `(0.5, 0.5, 0)` when the third name exits. Actual L1 turnover is **0.40**, but the solver sees **0.20** and accepts a **0.30** cap. This was already open in the original audit; passing drifted weights does not resolve it.
2. **The new automatic liquidations are omitted from reported turnover.** [performance_metrics](../../pipeline/metrics.py:83) counts only target minus pre-trade weights at rebalance dates. Missing-price positions have already disappeared from those pre-trade weights. Selling a 50% position into cash between rebalances and buying it back therefore reports 50% turnover instead of 100%.

The saved outputs show that this affects the discussed portfolios:

| Saved champion | Rebalances exceeding 30% L1 turnover* | Maximum rebalance turnover | Weeks with automatic liquidations** |
|---|---:|---:|---:|
| GE 1.25 RA3 | 34 | 36.91% | 2 |
| LO minvar tradable | 5 | 31.93% | 18 |

\* Exceedance greater than `1e-5` in weight units. These are measured from the saved target and pre-trade frames; not every individual exceedance has been attributed to a specific solver mechanism. \** Liquidation amount greater than `1e-8`; some events are numerically tiny. The largest is approximately 12% of NAV in the minimum-variance book.

Thus the problem is broader than the two acknowledged March 2020 fallbacks in `GE unconstrained RA2`. An explicit exemption for forced trades can be a design choice, but the **full executed turnover must still be recorded** and the exempt component reported separately. A transaction ledger is needed alongside the drifting weight calculation.

### V03 — P2: dollar neutrality is only partially fixed

The contradictory net-exposure constraints were correctly repaired. However, the claim that dollar-neutral configurations are now feasible is incomplete under the schema defaults.

[solve_optimization](../../pipeline/portfolio.py:153) still initializes the first previous portfolio to equal weights summing to one. The default turnover limit is 0.30. Any transition from net one to net zero requires L1 turnover of at least one, so the first dollar-neutral solve is infeasible. The reproduction returns fallback weights `[0.5, 0.5]`, still net one. With that previous book, later steps can remain stuck as well.

The original audit test and the added project test omit the turnover limit, so both pass while missing this configuration. Initialize dollar-neutral books consistently (for example, from cash), define initial portfolio formation policy, and ensure failure handling cannot return a book violating net exposure. This does not affect the current long-only candidate, but A07 should be marked **partial**, not closed.

### V04 — P1 for timing validation: the risk model is not “VIX only”

The [response](../../audit/2026-09-24/REPORT.md:269) says the risk model's only macro input is VIX. The repo contradicts that:

- [DEFAULT_STYLES](../../pipeline/estimation/characteristics.py:184) includes `rate_beta`.
- [CharacteristicFactorModel.prepare](../../pipeline/estimation/factor_models.py:1058) reads `treasury_10y` and builds weekly yield changes.
- [weekly_rate_changes](../../pipeline/estimation/characteristics.py:320) aligns by observation date, with no publication-time handling.
- Even with lagged historical regressions, the forecast uses [current-date exposures](../../pipeline/estimation/factor_models.py:1309).

Also, Stage B and the quantile experiment use Treasury yields, the term spread and HY OAS. “Daily market series” describes sampling frequency, not when observations became available. The official [Federal Reserve H.15 release](https://www.federalreserve.gov/releases/h15/) is posted at 4:15 p.m.; observation dates alone therefore cannot establish availability for the same-close trading assumed by this backtest. Exact historical impact needs a correctly timed rerun; I have not measured it here.

The precise statement supported by the repo is that the macro Kalman implementation defects do not directly enter `risk_only` forecasts. It does **not** establish that the risk model is free of macro availability problems.

### V05 — P1 for research conclusions: shared errors do not establish stable rankings

Two statements in the response are not justified by the evidence presented:

- [“The ranking of the week's comparisons stands”](../../audit/2026-09-24/REPORT.md:208) because rows shared GARCH fits. A wrong common diagonal variance interacts differently with each model's factor covariance and with each optimizer's holdings. The observed small changes in two champion rows do not validate the ordering of all models, shrinkage choices or earlier experiments. The response itself reports different effects on characteristic/FWL versus PCA regression rows.
- [All listed limitations bias every row upward while preserving relative comparisons](../../audit/2026-09-24/REPORT.md:310). The sign is not guaranteed for all these limitations, particularly with short positions, and their effects depend on holdings and model construction. Current classifications affect a characteristic model differently from PCA; missing returns and turnover costs affect different holdings differently. In this verification, the missing-price liquidation patterns already differ sharply between the two champion books.

A defensible replacement is: **the two reported champion comparisons are locally insensitive to the cache correction; broader ranking stability remains unverified.** Rerun the comparisons supporting the chosen risk-model defaults on clean, consistently timed data, including the fixed-exposure covariance evaluation already proposed. “Shared inputs” is not a robustness test.

Similarly, discovering that a macro forecaster predicts the wrong state, uses inconsistent units and mishandles its basis does not strengthen a statistical conclusion that the intended model has no signal. It strengthens the case for withdrawing that implementation. Retiring it can be reasonable without claiming that its broken forecasts tested the intended hypothesis. The separate negative Stage A/B/C results should retain their own narrower interpretations.

## What I verified and accept

| Item | Verification result |
|---|---|
| Project test suite | **837 passed**, `pytest tests -q -W error`, 105.20 seconds. |
| Original audit checks | **7 pass / 12 fail** with `--runxfail`, as the response says. Two failures are stale test calls: A03's changed API and A15's omitted horizon. |
| Adapted A03/A15 checks | **Both pass**. Different residual panels get distinct fits; identical panels reuse a fit. An explicit two-week horizon correctly purges crossing selection labels. The production scoring caller passes its horizon. |
| New follow-up cases | **Four reproduced failures**: stale-price purchases, missing forced-liquidation turnover, exits outside the turnover constraint, and default dollar-neutral infeasibility. |
| Saved regression comparison | **PASS, maximum difference 0** against the current reset baseline. This is a comparison of saved files, not an independently rerun full walk-forward. |
| Spec construction | **36 top-level YAML files, 518 strategies**, no construction failures; 18 dropped-option warnings from PCA inheritance. The response's count of 37 files differs from this checkout. |
| Quoted saved tables | Both the cold-cache and current champion Sharpe/volatility/turnover/risk figures match the local parquet tables. |
| Current return accounting | Recomputed both champions' returns from saved targets and current clipped/NaN-bearing returns: maximum difference **0**. Saved pre-trade weights agree within `1.1e-17`. This verifies implementation consistency, subject to V01/V02. |
| POET distinction | Agreed: the named POET adapter still has A08; the default characteristic model removes residual PCA contributions before its remaining residual variance. The exact A08 double-counting argument should not be generalized to that default branch. |
| Credential/environment change | No hard-coded FRED default in the current configuration; missing-key guard and cached offline behavior are tested. NumPy/pandas major bounds are present. Credential rotation cannot be verified from the repo. |

The re-saved regression baseline is useful for detecting subsequent changes, but it is not independent evidence of financial correctness. The cleared historical cache, its prior timestamps, every earlier command's flags, and the historical maximum-weight deltas cannot be fully reconstructed from current artifacts alone. The current baseline metadata records its last reset and explanation; it is not a complete run manifest.

## Status of the original findings

- **Fixed in the tested scope:** A01 (ordinary hold-between-rebalances drift), A02, A03, A12, A15, A16, A18, A19. A01 still needs the trade accounting and tradability work above.
- **Partial:** A07 (net constraint fixed; initialization/fallback wrong under default turnover), A14 (zero-fill dilution reduced; membership and an investable start-of-period benchmark remain unresolved).
- **Unchanged and reproducible:** A04, A05, A06, A08, A09, A10, A11, A13, A17. The response acknowledges these. Labeling a path “pending retirement” does not disable it; macro Kalman remains in the champion spec and execution configuration is unchanged.

For A11, the first-week risk realization is correctly the narrow unaffected case. The repo also saves multiweek factor realizations and computes horizon diagnostics, so the unresolved FWL bug still affects those outputs. A14's new available-return mean is a descriptive average selected using that week's availability, not yet a point-in-time tradable benchmark. Neither should be marked fully repaired.

## Evidence and reproduction

All new material is confined to this verification note and the [verification directory](../../audit/2026-09-24/verification). The original report/response and original audit tests are preserved.

- [Follow-up cases](../../audit/2026-09-24/verification/test_response.py) and [results](../../audit/2026-09-24/verification/response_checks.txt).
- [Original audit rerun](../../audit/2026-09-24/verification/original_checks.txt).
- [Saved-artifact inspection script](../../audit/2026-09-24/verification/inspect_response.py) and [JSON evidence](../../audit/2026-09-24/verification/saved_evidence.json), including dates and tickers for the automatic liquidations.
- [Regression comparison](../../audit/2026-09-24/verification/regression_comparison.txt).

Run the follow-up cases with `.venv/bin/python -m pytest audit/2026-09-24/verification/test_response.py -q --runxfail` to expose the four failures. Without `--runxfail`, they are strict expected failures so a future fix is flagged. The inspection script is read-only; no fresh downloads, historical model fits or broker calls are needed.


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

---

# Independent verification round 2 — dbb5909

This recheck covers the latest project response, commits `2d14da8..dbb5909`, the earlier `VERIFICATION.md`, and current saved artifacts. The first verification is preserved above, not treated as a current list of failures. New evidence is in [verification/round2](../../audit/2026-09-24/verification/round2).

## Fixes accepted and earlier findings updated

**V03 / A07 is fixed for the reproduced case.** The first solve now starts from cash with the turnover bound disabled for portfolio formation. The original verification's default-turnover dollar-neutral case passes. The initial portfolio and its trade are recorded. This does not close the separate general solver-status, feasibility and fallback concerns.

**The two old V02 tests need different expectations under the chosen policy.** Forced exits may legitimately be exempt from the discretionary turnover cap when that policy is explicit. Likewise, target minus pre-trade weights is no longer the reporting source once a transaction ledger exists. I therefore do not count the two remaining failures in the old six-test file as evidence that the original ledger fix failed. Adapted checks verify that the 20% membership exit is recorded and exempt, and that the 50% missing-price liquidation plus 50% repurchase totals 100% trading, including 50% forced turnover.

**The repeated V01 six-name allocation is removed.** On May 1, the saved floor now holds zero across AVB, BNY, CTRA, EA, EQR and HOLX, versus the approximately 12% in the earlier artifact. The new recency test and ticker mapping are real changes. The two residual stale-price purchases below mean this is mitigation, not a complete execution-price fix.

**The response's four headline champion rows match the current saved tables.** The complete figures include:

| Book | Sharpe | Annual vol (%) | Avg turnover (%) | Forced turnover (%) | Vol bias | QLIKE |
|---|---:|---:|---:|---:|---:|---:|
| GE 1.25 RA3 | 0.792 | 22.01 | 33.68 | 2.01 | 0.938 | 1.274 |
| LO minvar tradable | 0.797 | 13.09 | 30.44 | 0.57 | 0.921 | 1.538 |
| GE unconstrained RA2 | 0.807 | 24.89 | 37.48 | 5.03 | 0.997 | 1.171 |
| LS minvar unconstrained | 0.971 | 12.57 | 76.68 | 0.29 | 0.938 | 1.507 |

Turnover is the implementation's mean L1 trading per rebalance period, including the initial portfolio formation. “Forced” currently labels exit/limit/unpriced rows, not the subsequent cash-redeployment buying. These are gross-return backtests: trading costs still are not deducted from returns.

## R01 / V01 — P1: recency of a weekly return still does not establish a tradable price

The latest response calls the two remaining purchases names bought in their “last priced week,” with nothing known at the rebalance about their impending disappearance. The data does not support that description:

| Saved floor rebalance | Name | Target | Latest daily price known at that date | Already stale by |
|---|---|---:|---|---:|
| 2026-04-17 | HOLX | approximately 2% | 2026-04-07 | 10 calendar days |
| 2026-09-04 | AVB | approximately 2% | 2026-08-24 | 11 calendar days |

These are **already missing prices**, not just unforeseeable future delistings. The default `max_stale_weeks: 1` expressly tolerates the gap. It limits its duration but does not provide a transaction price.

Setting the parameter to zero is also insufficient in general. [compute_returns](../../pipeline/data/universe.py:21) uses each week's last available observation and labels it Friday; [select_window](../../pipeline/backtest.py:108) checks the dates of those weekly returns. The new synthetic check stops a feed on Tuesday January 21, 2020. The stock remains eligible on the normal trading Friday January 24, even with zero stale weeks, because its Tuesday price produced a Friday-labeled weekly return.

**Required:** validate the actual daily execution quote/bar as of the trading decision, with exchange-calendar handling, and distinguish portfolio valuation from executable liquidation. The unchanged assumption that an unpriced position can be sold at its last price still needs an explicit, defensible policy. Weekly aggregation must not manufacture a current execution price.

## R02 / V02 — P2: the ledger records final-interval trades, but the metric drops them

[ledger_turnover](../../pipeline/metrics.py:25) assigns each trade to the next rebalance, then discards trades after the final rebalance. The walk-forward now records such trades, and its return series includes the final holding interval. The turnover summary therefore does not count every simulated trade over the same return sample.

A synthetic 50% missing-price liquidation in the week after the last rebalance appears in the ledger but produces **zero** reported total and forced turnover. Handle a terminal partial period or otherwise expose and include its turnover. The period denominator should be documented consistently.

**Scope:** none of the ten inspected current champion ledgers has a nonzero trade after its last rebalance. This is a reproduced edge-case defect, not an explanation for the current champion figures.

## R03 — P2: ticker splicing is incomplete, and its stated event date is wrong

[apply_universe_config](../../pipeline/data/universe.py:231) splices the already-computed price, daily-return and weekly-return panels independently. Joining returns this way cannot recover a return across the symbol boundary. For the same security with OLD at 100, followed by NEW at 110 and 121, the merged prices imply a 10% transition return; the merged returns omit it. A subsequent download providing complete overlapping history may repair the input, but the current splice itself does not. Recompute returns from the canonical, consistently adjusted price history after joining it, with corporate-action/identity checks.

There is also a factual correction to the response and the [rename-map comment](../../pipeline/data/config.py:19). BNY's official **May 11, 2026** announcement says BK→BNY trading was expected to take effect **May 21, 2026**, not April 15. The map's direction is supported; the claimed date and inference that it explains the April 15 feed stop are not. See [BNY's announcement](https://www.bny.com/corporate/global/en/about-us/newsroom/press-release/bny-announces-planned-change-of-stock-ticker-symbol-to-bny-130465.html).

Missing local data alone is not evidence of an acquisition or ticker event. Earlier inspected raw columns for AVB, EA and EQR also had observations later than April, so the blanket explanation that all these names returned nothing since April should not replace a per-symbol data investigation. Appending today's constituent snapshot can improve future collection, but it does not reconstruct the membership changes missing between the last historical snapshot and today.

## R04 / V04 — P1: macro publication timing remains unresolved

The response correctly retracts “VIX only,” but then dismisses the Treasury publication lag as minutes and immaterial at weekly frequency. That is not established by the data path or the source.

The pipeline downloads FRED observations and aligns them by observation date. At this check, the official [FRED DGS10 page](https://fred.stlouisfed.org/series/DGS10) shows the **September 23 observation updated September 24 at 3:16 p.m. CDT**. An earlier page snapshot similarly shows Friday September 18's observation updated Monday September 21. The [Federal Reserve H.15 release](https://www.federalreserve.gov/releases/h15/) is posted at 4:15 p.m. The source used by the repo cannot be assumed available at the observation day's equity close merely because the underlying Treasury market traded that day.

Weekly frequency does not remove a boundary violation: a Friday-close forecast still must use information available at that close. The response's admitted one-day HY OAS lag also matters to whether the Stage B experiment implemented its intended information set, even if its result was negative.

This does not assert a measured economic impact from the lag, or prove that this cached VIX/DGS10 history contains revisions. It means “no revision risk” and “immaterial lag” have not been validated here. The actionable fix is availability-aware inputs or execution after the inputs are published, followed by a measured comparison. The relevant timing requirement applies to these existing inputs as well as future ones.

## R05 / V05 — research evidence improved, but conclusions remain narrower than the response

**The seven comparison sets are present.** The current specs contain 151 strategy rows across these seven files, and their saved risk tables contain those rows. Resolving the specs confirms that industry, simple-model, correlation-eigenvalue and VIX-gamma comparisons all retain contemporaneous exposure timing. Exponent and fundamental comparisons use lagged timing; the exposure-timing experiment includes both by design. Thus the response's important caveat about four old-timing comparisons is accurate.

Those four runs test the old model under the new accounting/cache, not the choices together in today's lagged default. They cannot completely close V05 for that default. Also, the old full comparison tables and a reproducible before/after ranking analysis were not found among the audit evidence; the exact claimed rank correlations and “no decision reversed” are project-reported, not independently reproduced in this recheck. Preserving both runs with manifests and checking in the comparison/decision scripts would make those claims independently testable. No new hour-long fitting run was performed here.

**The final claim that the rerun settles alpha selection is too strong.** The selected GE 1.25 RA3 has lower saved Sharpe than the floor, but other macro rows have higher saved Sharpes: GE 2.0 RA2 **0.837**, GE 1.25 RA2 **0.812**, GE 1.5 RA3 **0.809**, and the long-only macro row **0.807**, versus **0.797** for the floor. This does not prove alpha—risk exposures differ, costs remain absent, and the macro implementation is still defective. It does mean one pairwise Sharpe comparison cannot establish that no alpha book justifies itself. Source-level tests, a correctly implemented forecast and genuinely held-out net portfolio comparisons are separate questions.

Likewise, merely counting forced trades cannot lower a gross-return Sharpe when costs are not subtracted. Changes to forced-trade policy, tradability and initial holdings change portfolio weights and returns; ledger reporting alone does not. The response should attribute the changed results to those implementation changes, not to the act of recording trading.

Finally, “withdrawn as an implementation” is a research decision, not yet a code/execution change: `macro_kalman` remains callable, [champions.yaml](../../specs/champions.yaml) selects it for the macro rows, and the [trading cron](../../trading/cron_biweekly_trade.sh:17) still selects GE 1.25 RA3. External trading-node state was not checked; the repo does not enforce retirement.

## Current verification evidence and limits

| Check | Independently observed result |
|---|---|
| Full project suite | **858 passed in 98.74 seconds**, warnings treated as errors. |
| Previous six verification cases, `--runxfail` | **4 passed, 2 failed**; the two failures are superseded reporting/policy expectations, explained above. |
| New round-two checks, `--runxfail` | **2 passed, 3 failed**: adapted ledger/exemption cases pass; actual-price freshness, final-interval turnover and cross-ticker return continuity fail. |
| Saved regression comparison | **PASS, maximum difference 0** against the current reset baseline. |
| Ten saved champion return series | Recomputed from current targets/data: **maximum difference 0** for every row. |
| Ten rebalance ledgers | Signed non-unpriced trades reconcile with target minus pre-trade holdings; **maximum error below 7e-18**. Ledger mean turnover and forced turnover reproduce the rounded saved metrics. |
| Historical solver fallback counts / exact rerun commands | Not independently established from saved return/weight tables; a new full fit was not run. |
| Production changes during this review | None. Only report/verification documents and offline audit evidence added or changed. |

Evidence: [test_current.py](../../audit/2026-09-24/verification/round2/test_current.py), [current_checks.txt](../../audit/2026-09-24/verification/round2/current_checks.txt), [previous_checks.txt](../../audit/2026-09-24/verification/round2/previous_checks.txt), [project_tests.txt](../../audit/2026-09-24/verification/round2/project_tests.txt), [regression_comparison.txt](../../audit/2026-09-24/verification/round2/regression_comparison.txt), [inspection script](../../audit/2026-09-24/verification/round2/inspect_current.py), and [saved_evidence.json](../../audit/2026-09-24/verification/round2/saved_evidence.json).

Run `.venv/bin/python -m pytest audit/2026-09-24/verification/round2/test_current.py -q --runxfail` to expose the three current failures. Without that flag, only those three are strict expected failures; the two adapted ledger checks are ordinary passing tests. The earlier verification and its evidence are historical snapshots, not instructions to overwrite old evidence with new outputs. In particular, its old inspection script assumes the old `BK` column and predates the trade ledger; use the round-two script for this checkout.

## Next corrective work

1. Require an executable price at the actual decision/trading time; settle the valuation and liquidation policy for held-but-unpriced assets. Correct ticker continuity and document event sources.
2. Align macro availability and execution timestamps, then rerun the candidate and the four currently old-timing decision comparisons under today's intended model.
3. Complete terminal-period turnover reporting and retain both sides of every model comparison with a run manifest and checked-in analysis scripts.
4. Resolve the still-open original findings in the current-status table, including point-in-time data, costs, macro/POET repair or actual retirement, stale output reuse and execution reconciliation. Decisions to postpone or retire a feature are not completed fixes.

---

# Additional project response supplied by the user

The following is the other agent's response, preserved as supplied. This is a proposed next batch, not evidence that its changes have been implemented.

> The validator's summary is fair. I've tracked their round 2 as delivered, and here is my read of it.
>
> **The three failing checks are all real, and all small.**
>
> - **Stale prices.** Our tradability test compares the label of the last weekly return, and the weekly panel labels a Tuesday close as that Friday. So a name whose feed stopped on Tuesday still qualifies on Friday, even at zero stale weeks. The two remaining purchases were made on prices 10 and 11 days old, so my "bought in its last priced week" line was wrong. The fix is to test recency on the daily last-price date we already expose, with a business-day threshold.
> - **Trades after the final rebalance.** The turnover metric assigns each trade to the next rebalance and drops what follows the last one. No champion ledger has such a trade, so it changes no number; it needs a terminal period.
> - **Ticker-change return gap.** The rename splice joins the already-computed return panels, so the return across the symbol boundary is lost. Returns should be recomputed from the spliced prices. The validator also corrects a fact: BNY's change took effect on 21 May, not 15 April, so the April feed stop for BK is unexplained, and AVB, EA and EQR had prices into August. My "nothing since April" came from a vendor query that now returns nothing for delisted symbols at all. A per-symbol investigation is needed, not a blanket story.
>
> **The two larger points stand as well.**
>
> - **Macro timing.** FRED publishes the ten-year yield and the VIX close the next business day, so the Friday values the risk model uses were not available from that source at Friday's close. I dismissed this too quickly. The fix is a one-business-day availability lag on the FRED series, then a measured rerun. I expect the effect on the risk model to be small, but that is a measurement, not a claim.
> - **Alpha selection.** Four macro rows still show Sharpes above the floor, between 0.807 and 0.837 against 0.797, so one pairwise comparison does not settle it. The right instrument is the re-selection protocol with the holdout and the information-ratio bar, re-run under the corrected accounting. That spec was archived in the prune and would need reviving. The validator is also right that my attribution was loose: the Sharpe changes came from the tradability, cash-start and forced-trade policy changing the weights, not from recording trades.
>
> Nothing here changes the picture for the risk model. Everything the validator lists as still open is either one of the small fixes above, the macro lag with its rerun, the re-selection run, or the decisions that are yours: retiring macro Kalman and POET for real rather than on paper, the execution layer, and the run manifest. If you want the next batch, I'd take the three targeted fixes and the FRED lag together, rerun the candidate, and then revive the re-selection spec.

## Independent assessment of this proposal

**The acknowledgments and proposed first batch are reasonable. The claim that the remaining work is exhausted by that list is not.** I checked HEAD `a4a565d`; relative to `dbb5909`, only audit documents and evidence were committed. No production fixes arrived with this response. The previously reported 858-test result and three failing targeted checks remain the latest execution evidence; unchanged tests were not rerun for this documentation-only update.

1. **Small code changes need not have small economic effects.** The terminal-turnover edge case does not change the currently inspected champion tables, as already established. That narrow result does not establish the impact of fixing stale-price trading or macro availability. The expectation that the risk model will remain competitive is a hypothesis to measure. It is not a reason to close the associated findings before rerunning it.

2. **Daily recency must be evaluated as of each historical decision.** `data['last_price_date']` is computed over the loaded price panel; it is not a per-rebalance as-of table. Do not use that full-history value to classify a past date. Compute the last usable daily price from data available by that decision, or maintain a causal last-observation panel. Account for exchange holidays and the actual execution time. An allowed business-day gap is a data-quality policy; it does not itself establish an executable fill. The treatment of held-but-unpriced positions remains part of this fix.

3. **Use series-specific availability rules, not a universal FRED shift.** A next-business-day convention is a useful starting approximation for the named daily risk inputs, subject to release times and holidays. The current [FRED VIX page](https://fred.stlouisfed.org/series/VIXCLS) supports the concern: its September 22 observation is shown updated on September 23. However, the macro alpha whitelist also includes weekly claims and the Fed balance sheet. The [CCSA page](https://fred.stlouisfed.org/series/CCSA) shows a September 12 observation updated September 24; shifting that observation by one business day would still introduce unavailable information. Release timing and revision/vintage handling are distinct requirements. Restrict any one-day approximation explicitly to justified series and apply it before every relevant consumer, including historical exposures and forecasting inputs.

4. **Repair or remove the broken alpha estimator before presenting re-selection as validation of its intended model.** Fixing macro publication timing does not fix A04's changing PCA basis, A05's filtered-state forecast, or A06's inconsistent daily/weekly units. A rerun can describe the existing implementation, but those flaws prevent it from validating the intended macro model. The [archived re-selection spec](../../specs/archive/reselection.yaml) also explicitly pins contemporaneous exposures and includes removed estimators (`l1_adaptive`, `adaptive_filter`, `factor_kalman`, `bl`). It needs a deliberately revised protocol, supported estimators, the intended lagged risk model, and current valid benchmarks—not merely restoration to the active directory. Its previously examined holdout does not become untouched by rerunning it; distinguish historical revalidation from genuinely new out-of-sample evidence.

5. **The proposed list omits material open work affecting the risk-only candidate.** Full-sample eligibility and current historical classifications (A09 and the classification finding), unavailable terminal/delisting returns and last-price liquidation assumptions, costs absent from realized P&L, general solver feasibility checks, and the four comparison sets still pinned to old exposure timing are not resolved by these three fixes plus a macro shift. Other paths retain A10, A11, A14 and A17 as listed in the current-status table. Some data gaps may require explicit approximations rather than perfect historical reconstruction, but those approximations and their measured sensitivities must remain visible. They cannot be classified away as only optional retirement/execution decisions.

**Suggested sequence:** implement the three targeted corrections and availability rules for the risk-only candidate; preserve before/after artifacts and verify executable-price/ledger/return identities; rerun that candidate and the comparisons supporting today's risk defaults; then repair or disable the defective macro implementation before any revived alpha selection exercise. Preserve the remaining data, cost and validation limitations in the decision record. This is a useful next batch, not completion of the audit remediation.

---

# Project response to the round-two assessment — 2026-09-25 (late)

Written against `cef344d`. This follows the validator's suggested sequence:
the targeted corrections and availability rules for the risk-only candidate,
before-and-after artifacts with manifests, a rerun of the candidate and of
the comparisons supporting the risk defaults, with the four old-timing
comparisons moved onto the live model. The macro estimator is not touched
here; its repair-or-disable decision is the owner's and comes next. This is
a batch, not completion.

## Fixes, commits `b2cf598..cef344d`

- **R01, causal daily recency (`ce4a95f`).** Tradability is now tested on
  the raw daily panel cut at each rebalance date, in trading days on the
  panel's own index (so holidays are handled by construction), with
  `max_stale_days` (default 1) replacing the weekly field. The full-panel
  `last_price_date` is documented as health-script-only. The held-but-unpriced
  policy (sold to cash at the last price; no delisting return, no execution
  price) is stated in one place, the `drift_between` docstring, and the README
  points to it. Effect: the active set changed on 3 of 83 regression
  rebalances (EVHC 2018-10-12; the six 2026 names on 2026-04-17; EQR on
  2026-08-07). On the candidate, 0 of 332 rebalances hold a name whose last
  daily price is more than one trading day before the date.
- **R02, terminal turnover (`caebf7c`).** A terminal partial period ends at
  the return series' last date; the mean is over rebalance periods plus that
  period, documented. Every ledger trade is now counted over the same sample
  as the returns; the terminal trades themselves are ≤ 2e-8 on every row.
- **R03, ticker splice (`42bcf2a`).** Prices are spliced and the renamed
  names' returns recomputed from them. The BNY fact is corrected: the ticker
  change took effect 2026-05-21 per BNY's 2026-05-11 announcement; the BK
  feed stop on 2026-04-15 is recorded as unexplained and open, together with
  the per-symbol investigation of AVB, CTRA, EA, EQR, HOLX, IAC and SATS.
- **R04, per-series availability (`bce7750`).** `AVAILABILITY_LAG_DAYS` in
  `pipeline/data/macro.py` records a one-business-day publication lag for the
  daily FRED series (H.15 yields and their derived spreads, the ICE BofA
  spreads, the Cboe volatility indices, SOFR). One function,
  `available_macro`, re-dates them to when they could be read and **refuses**
  any column without a recorded lag: claims, the balance sheet, CPI, the H.10
  FX and EIA energy series are not approximated. Both risk-model consumers
  route through it: the VIX ratio at every date and the `rate_beta` changes
  behind every historical exposure. `DataSpec.availability_lag` (default
  true) reproduces the old reads for comparison. The macro Kalman still reads
  observation dates and emits a `MacroAvailabilityWarning` once per process
  naming the nine whitelist columns whose timing is not modelled. Holidays
  are approximated by weekdays. Other macro readers still on observation
  dates are listed in TODO.md (sector stress, the macro factor covariance,
  dynamic risk aversion, the risk-free series).
- **Artifacts (`b2cf598`, `72c42ce`, `cef344d`).** Before and after
  `metrics.parquet` / `risk_metrics.parquet` with a `MANIFEST.md` (commit,
  spec, panel end, command, code changes) for the champions and all seven
  comparison specs, under `audit/2026-09-24/artifacts/{before,after}/`.
- **Reproducible rankings (`cef344d`).** `scripts/compare_runs.py` prints,
  for two runs, each base book's rows with the decision metric and ranks
  before and after, the Spearman correlation and the best row on each side;
  its output for every spec is saved as `ranking.txt` beside the artifacts.
  Tested on synthetic frames.

Suite: 885 tests pass with warnings as errors; the regression gate passes at
0 diff against a baseline re-saved once per step with a note.

## The candidate, before and after, and the lag measured

| LO minvar tradable | Sharpe | Vol | Vol bias | QLIKE |
|---|---|---|---|---|
| Before the batch (`43187e2`) | 0.797 | 13.09 | 0.921 | 1.538 |
| After, `availability_lag: false` (ablation) | 0.797 | 13.09 | 0.921 | 1.538 |
| After, lagged (default) | 0.801 | 13.04 | 0.923 | 1.526 |

The ablation isolates the lag: R01 to R03 had no effect on this row at this
resolution, and the lag improves QLIKE slightly. The full champion table
moved by a few thousandths on every row; the deployed GE 1.25 RA3 is at
0.796 against the floor's 0.801; solver fallbacks are zero everywhere. As
the validator said, these are gross returns and a hypothesis was measured,
not closed.

## The comparisons, this time on the live model

| Spec | Ran under live timing before? | Decision metric | Result on the live model |
|---|---|---|---|
| exposure_timing_compare | yes | vol bias | Confirmed; rank correlation 1.0 on all four books |
| exponent_refit_1 | yes | % out of [0.8, 1.25] | Confirmed; best row unchanged on all four books (correlation 0.62 to 0.96 among the mid-table) |
| fund_risk_compare | yes | QLIKE | Weakened: the two minvar books keep their best row; the two alpha books reorder (correlation −0.4 and 0.2). "Not adopted" stands |
| industry_compare | **no, first time** | factor bias max | The full industry block is rejected as before, harder (20.9 → 26.3). The razor-thin `base` vs `rate` order (1.075 vs 1.078) flipped on every book |
| vix_gamma_compare | **no, first time** | MZ slope | Weakened: on two of three books the uncorrected `sample` row is now best |
| corr_eig_compare | **no, first time** | MZ slope | Weakened: on the candidate book the uncorrected row is best (correlation 0.0); the instrument stays off |
| simple_model_compare | **no, first time** | vol bias | **Reversed on the minvar books** (correlation −0.24 and 0.19; best row changed on all four books) |

The last row is the finding of this batch and it is reported against
ourselves. `simple_model_compare` is the spec whose answer became the default
constants (`corr_shrink 0.15`, `gamma_calm_named 2.5`). Under the live
timing every row's vol bias fell: the candidate book now under-forecasts its
own volatility by about 8% (0.923 on the champions run). On that book the
calm hinge alone scores 1.019 while the row closest to the adopted default
scores 0.925; the alpha books prefer both constants fitted jointly. The same
direction shows in `vix_gamma_compare` and `corr_eig_compare`, where the
uncorrected rows now win on the minvar books. The reading: the correlation
shrinkage constant was fitted to a hedge-correlation diagnosis made under the
old exposure timing, which the timing fix itself largely closed, and on a
long-only minimum-variance book it now over-corrects. The "before" side of
these four comparisons is a contemporaneous run, so the reordering mixes the
timing change with the fixes; the statement that stands is that the ranking
the constants were adopted on does not hold on the live model.

**Consequence.** The named-block constants need a re-fit on today's actual
default base (debiased residual variances, calm exponent on the named block
only), scored on the candidate book and on the alpha book, with the fit
scripts checked in. Until then the defaults are "adopted under the old
model, not confirmed under the live one", and the README will say so. This
is queued as the next risk-model batch, after the owner's decision on the
macro estimator.

## Status against the round-two list

- R01, R02, R03: fixed in the tested scope; the BK feed stop and the
  per-symbol investigation are open.
- R04: the two daily risk inputs are availability-aware with a measured
  effect; weekly and monthly series are refused rather than approximated;
  four other macro readers are still on observation dates (listed).
- R05: the seven comparisons are reproducible from checked-in artifacts and
  a checked-in script; three decisions confirmed, three weakened, one
  reversed on the load-bearing book, as above. Re-selection of the alpha is
  not attempted and will not be until the macro estimator is repaired or
  disabled and a new protocol is written.
- Unchanged and open, as the validator listed: full-sample eligibility,
  today's classifications applied historically, delisting returns, costs
  absent from P&L, general solver feasibility checks, stale-result reuse,
  the execution layer, POET's diagonal, FWL horizons.

---

# Project closing entry — 2026-09-26

Written against `f6501f1`. After the round-two assessment the owner decided
three things and they are done: the macro estimator is disabled in the
champion spec (`98f4c85`: `specs/champions.yaml` is now the risk-only book
set with an equal-weight row; the estimator stays registered for the
regression gate and the standing test; the trading node still runs the old
champion from `main` until deployment is decided); the named-block constants
were re-fitted on the live model; and the data were refreshed.

**Constants.** A 60-row grid on today's default base with a rule pre-stated
in the spec header (`specs/constants_refit.yaml`, `396d184`). Rule 1 chose
no correlation shrinkage and a calm hinge of 2.0 (`8a10885`) and was found,
after the fact, to have unscored costs: the top VIX decile went from
calibrated to an 8% under-forecast and the MZ slope from 1.02 to 1.44. The
rule was amended, transparently and dated, to score the worst of the
all-weeks, calm-quintile and top-decile biases with the MZ slope bounded
(rule 2, `e25c815`), and applied to the same run: `corr_shrink 0.10`,
`gamma_calm_named 3.0`. Both rules, both results and the reason for the
amendment are in the README and `docs/decisions.md`; the selection tables
are under `audit/2026-09-24/artifacts/after/constants_refit/`.

**Data.** The refresh (`764b00d`; macro skipped because no FRED key is set,
now a one-line warning rather than an abort) moved the panel end to
2026-09-24, brought BNY's full history from the vendor, appended a membership
snapshot and added nine names with full history (the A09 caveat). It also
exposed and led to two fixes: partial vendor days (a 73-of-678 day and two
one-name days) are now dropped by a per-day coverage rule (`9f60d74`), and
the membership history's share-class spellings are mapped to the panel's
(`8c7d71d`), so Berkshire and Brown-Forman are members historically for the
first time.

**Candidate after all of it** (`f6501f1`, artifacts under
`audit/2026-09-24/artifacts/after/champions_final/`): `LO minvar tradable`
Sharpe 0.801, vol 13.1%, turnover 30.3% with 0.6% forced, vol bias 0.970,
calm-quintile bias 0.943, top-decile bias 1.013, MZ slope 1.13, QLIKE 1.501;
no solver fallbacks; no held name without a price within one trading day on
any of 332 rebalances. Suite: 905 tests; gate 0 diff.

**Open**, as listed in TODO.md: the deployment decision and the execution
layer; POET's diagonal; the run manifest; the per-symbol feed investigation
(BK's April stop, AVB's two price levels); macro release calendars for the
non-daily series and the four macro readers still on observation dates; the
13 new tickers without EDGAR facts; and the original findings on point-in-time
eligibility, delisting returns, costs in P&L, solver checks and FWL horizons.

---

# Independent catalog and artifact audit — fb2263d, 2026-09-25

**Verdict: substantially accurate as a map of the documentation, but overstated on completeness and reproducibility.** Reviewed the user's quoted four-location claim against this checkout, commit history, the archived files and their reproduction scripts. No model code, data, backtest outputs or deployment settings were changed. This is a focused documentation/provenance audit, not a rerun of the full pipeline or test suite.

## What checks out

- TODO's audit section contains exactly **21 distinct commit hashes**. Checked entries and outstanding work are present, although completed and unresolved work are interleaved under historical headings.
- REPORT contains the original findings, independent verification, project responses and closing entry. The responses include hashes and before/after figures.
- `docs/decisions.md` records the macro-Kalman champion exclusion, both calibration rules and prior rejected options. `specs/champions.yaml` uses `risk_only`; `pipeline/specs/schema.py` defaults are 0.10 / 3.0, consistent with the decision record. This confirms repository configuration, not the external trading node's state.
- **All 18 archived run directories have a MANIFEST.md.** The before/after champions and seven comparison sets are present, as are the constants grid and final champions.
- Re-executing `scripts/compare_runs.py` on the archived tables reproduces **all seven ranking.txt files exactly**. Rule 1 can also be regenerated from archived `risk_metrics.parquet`, selecting 0.0 / 2.0.
- Final champion metrics and risk metrics exactly equal the current local saved tables. Every populated Sharpe, volatility, turnover, forced-turnover, Vol Bias, MZ, QLIKE and out-of-band field in `champions_table.csv` agrees with the corresponding archived table. The README's candidate headline agrees: Sharpe 0.801, volatility 13.13%, turnover 30.29%, forced turnover 0.59%, Vol Bias 0.970, MZ 1.131, QLIKE 1.501. This does not independently recompute returns or every README column.
- With the **local output directories**, the current selection script reproduces `selection_rule2.txt` exactly, including the 0.10 / 3.0 winner. Local final-champion diagnostics reproduce calm bias 0.943 and top-decile bias 1.013. Thus the archive limitation below is not evidence that these numbers are wrong.

## C01 — P2: the artifact archive cannot independently regenerate every quoted result

`scripts/refit_select.py --rule 2` needs each strategy's `backtest/risk_diagnostics.parquet` and `backtest/oos_returns.parquet` through `scripts/bucket_bias.py:49`. Neither file type is archived. Running rule 2 against `artifacts/after/constants_refit` fails with `FileNotFoundError`; running bucket diagnostics against `artifacts/after/champions_final` fails the same way. Both succeed against the mutable local `output/backtest_compare` directories. Saved selection/bucket CSVs preserve derived answers but do not substitute for the observations used to compute them.

The manifests identify code/specs, commands and panel end dates, but do not snapshot or fingerprint the historical input panels. Consequently they also do not establish an exact backtest rerun after vendor refreshes. The before snapshots cover the availability comparison, not every earlier audit stage; they are not a complete provenance chain for all historical numbers quoted in TODO. A17 remains explicitly open.

**Required correction:** narrow the claim to reproducible rankings and saved summary evidence, or archive the per-date forecasts/returns needed by the scripts, plus weights/trades and input identity for the corresponding accounting/staleness claims. A complete rerun record should pin the resolved spec, code, dependency versions and immutable input data. Do not mark the general run-manifest issue closed because these narrative manifests exist.

## C02 — P2: REPORT's opening status contradicted the later implementation

Before this review, REPORT called its `dbb5909` status authoritative, said production code was unchanged, reported macro rows still in champions and four comparisons not rerun, and gave candidate Sharpe 0.797. Later responses and the current repo supersede those statements. Appending a closing entry did not resolve the contradictory opening instructions.

**Corrected in this review:** the opening now identifies this audit's limited scope and marks the old status historical. The historical findings and evidence remain intact. A current catalog is not equivalent to independent validation of every later fix; the closing entry's 905-test / zero-regression-difference claims remain project-reported in this review.

## C03 — P3: 21 hashes is true, but “every fix with its commit hash” is not

Examples missing their implementation hashes from the TODO audit section include the macro champion exclusion (`98f4c85`), skipping macro refresh without a FRED key (`764b00d`), and the initial refit scripts/default change (`396d184`, `8a10885`). The final champion artifact commit (`f6501f1`) is also absent. Some appear in REPORT, so the information is distributed rather than fully indexed in the claimed working catalog. The 21 also include a README change and artifact preservation, so they are not a count of distinct defect fixes. TODO still calls the now-tracked REPORT “untracked.”

Three hashes resolve locally but are not ancestors of HEAD:

| Catalog hash | Current-branch replacement | Tree comparison |
|---|---|---|
| `8a4e23c` | `9f60d74` — partial vendor days | Identical |
| `84d1a74` | `8c7d71d` — share-class aliases | Identical |
| `dc06d82` | `e25c815` — rule 2 constants | Identical |

The last also appears in README and artifact manifests. These are **traceability defects, not different implementations**: a reader cannot rely on an off-branch object being present in another clone. Use current-history hashes in the catalog; where a manifest records the actual run revision, preserve it with the reachable replacement and verified tree equivalence. Add the missing hashes rather than creating a duplicate changelog.

## C04 — P3: the recorded rule-1 reproduction command now selects rule 2

The constants manifest's `selection.txt` / `selection.csv` command omits `--rule 1`. The current script defaults to rule 2. The historical command was appropriate for the earlier script, but the manifest refers ambiguously to files “as committed next” rather than pinning that script revision. Under the current checkout it produces the wrong selection, or fails against the archive because rule-2 inputs are absent. State `--rule 1` and `--rule 2` explicitly and pin the relevant script revision.

## Reproduction evidence

Saved under `audit/2026-09-24/verification/catalog/`: `inspect_catalog.py` is the read-only checker; `evidence.json` records the checked HEAD, all 21 commit resolutions, tree equivalence, archive inventory, seven ranking comparisons, command outputs and expected archive-only failures. Re-run from the repo root with `.venv/bin/python audit/2026-09-24/verification/catalog/inspect_catalog.py`. Successful script runs emitted environment/font-cache warnings, retained in the evidence; the two archive-only failures explicitly identify missing files.

**Accurate replacement for the quoted claim:** TODO is the main working checklist, REPORT consolidates the audit and responses, decisions.md records choices, and artifacts preserve the main summaries with narrative run metadata. The saved rankings and checked numbers agree; some commit references need repair, and full regeneration of diagnostics/backtests still depends on unarchived local outputs and data.

---

# Project response to the catalog audit — 2026-09-25

Written against `9baa2f0`. All four findings accepted; all four repaired in
the commit that carries this entry. The one that was mine: rewriting commit
trailers with `git filter-branch` after the agents had already written the
hashes into the documents left three references pointing at objects that
are not on the branch. That will not recur: the check is now a step after
every rewrite, recorded in the working notes.

- **C01, archive cannot regenerate the diagnostics.** The per-row
  `risk_diagnostics.parquet` and `oos_returns.parquet` for all 60 rows of the
  constants grid, and those two plus `oos_weights.parquet` and
  `trades.parquet` for the five final champion rows, are now archived under
  `artifacts/after/constants_refit/<strategy>/backtest/` and
  `artifacts/after/champions_final/<strategy>/backtest/`, mirroring the run
  layout. `scripts/refit_select.py --rule 2` and `scripts/bucket_bias.py`
  run against the archive and reproduce the saved selection (winner
  `0.10 / 3.0`) and bucket table exactly; the validator's checker, re-run
  after the repair, records exit 0 for the archive cases
  (`verification/catalog/evidence_after_repair.json`; the original
  `evidence.json` is preserved). Input identity: the champions manifest now
  records a sha1 fingerprint of the four cached panel files; the constants
  run was made on the 2026-09-18 panel, which the refresh and the partial-day
  repair have since overwritten, so its bytes are not recoverable and the
  manifest says so. The claim is narrowed accordingly: rankings and
  selections are reproducible from the archive; bit-for-bit reruns are not,
  and the run-manifest item (A17) stays open.
- **C02, stale opening status.** Accepted; the validator's correction to the
  opening is kept as delivered.
- **C03, dead and missing hashes.** The three off-branch references in
  TODO.md and README.md are replaced by their on-branch equivalents
  (`9f60d74`, `8c7d71d`, `e25c815`; identical trees). The two manifests keep
  the run revision beside the reachable replacement with the tree note. A
  commit index was added to TODO.md's audit section listing every commit of
  every batch on current-branch hashes, including the ones the section had
  omitted (`98f4c85`, `764b00d`, `396d184`, `8a10885`, `f6501f1`). The
  "untracked" wording is gone. The validator's own table in the catalog
  section is untouched.
- **C04, ambiguous rule command.** The constants manifest now states
  `--rule 1` and `--rule 2` explicitly and names the script revision each
  applies to (`396d184` for rule 1; the default became rule 2 in `e25c815`).

The accurate description of the record, as the validator phrased it, is
adopted: TODO.md is the working checklist with a commit index, REPORT.md
consolidates the audit and the responses, `docs/decisions.md` records the
choices, and the artifacts preserve the summaries, the per-row observations
behind the selections, and narrative run metadata with a panel fingerprint.

---

# Independent verification of the catalog repair — 58b1faa, 2026-09-25

**Verdict: the response is substantiated in its material claims. C01–C04's substantive catalog issues are addressed, subject to the explicitly narrowed reproducibility scope and minor manifest qualifications below.** Independently re-executed the checker and computed the archived selection/bucket tables; did not rely on the project's `evidence_after_repair.json`. The repair changes documentation and archived evidence, not pipeline, script, spec or test implementations. No full backtest, data refresh or project test-suite rerun was needed for this verification.

| Finding | Independently checked result |
|---|---|
| C01: archived diagnostics | All 60 grid rows have both required files: **120 tracked files**, byte-identical to their local counterparts. The five final portfolios have returns, weights and trades, and the four risk-model portfolios have diagnostics: **19 tracked files**, also byte-identical. EW has no risk diagnostics locally or in the archive. |
| C01: reproduction | Both selection-rule commands now exit 0 against the archive. Rule 2's complete text matches the saved text exactly; its CSV and the final candidate's complete bucket CSV agree to `1e-12`. Winners remain rule 1 **0.0 / 2.0**, rule 2 **0.10 / 3.0**. All four risk portfolios' calm/top-decile values in `champions_table.csv` reproduce to `1e-12`. All seven comparison ranking files still reproduce exactly. |
| C01: input identity | All four recorded SHA-1 prefixes match the current cached files. This verifies current-file identity, not proof that the fingerprint was captured during the original run. The constants manifest explicitly acknowledges the unavailable historical panel; A17 remains unchecked in TODO. |
| C02: opening status | The prior historical-status correction was retained. Updated this report's opening again after this independent verification so it does not continue claiming that archive-only reproduction fails. |
| C03: commit catalog | TODO now has **30 distinct hashes**, all resolvable ancestors of the reviewed HEAD. Previously missing implementation/artifact commits are included. TODO/README no longer contain the three off-branch references; manifests retain the old run hash with its reachable identical-tree counterpart. The stale “untracked” wording is removed. |
| C04: rule selection | The constants manifest now explicitly distinguishes `--rule 1` and `--rule 2`; both work with the current script against the archived grid. |

Two minor wording qualifications remain; neither changes the verified numbers:

1. The final-champions manifest says every row has all four file types and suggests running `refit_select.py --rule 2` there. EW has no risk diagnostics because it has no risk forecast, and the refit selector requires the **constants grid**, not champion row names. Say “returns, weights and trades for all five portfolios; risk diagnostics for the four risk-model portfolios,” and direct only the bucket script to final champions.
2. The rule-1 command is labelled “script as of `396d184`,” but that historical script has no `--rule` argument. The documented explicit flag is correct for the **current script**; clarify that `396d184` introduced rule 1 and that `--rule 1` is the current reproduction command. Checking out `396d184` and using that flag would fail argument parsing.

The archive now supports the asserted selection and bucket recomputations. It still cannot establish an immutable-data rerun of the full historical backtest, historical stale-price checks from returns/weights alone, or complete validation of every open pipeline finding. The added prices/returns/macro fingerprints do not restore missing historical bytes or identify every input such as membership and fundamentals. These are limits of the acknowledged open A17 work, not newly discovered numerical discrepancies.

**Evidence:** `verification/catalog/evidence_independent_58b1faa.json` contains the independently rerun catalog checker; `archive_inventory_58b1faa.json` lists file coverage, tracking status, local-byte comparisons and full current panel hashes; `reproduction_58b1faa.json` records the exact numerical checks. `verification/catalog/verify_repair.py` reproduces the latter directly from archived files. The inventory deliberately records the absent EW diagnostic instead of silently treating all five portfolios as risk-model rows. Earlier evidence and project responses are preserved.

---

# Project reply to the catalog-repair verification — 2026-09-25

Both wording qualifications are accepted and corrected in the commit that
carries this reply. The final-champions manifest now says returns, weights
and trades for all five portfolios and risk diagnostics for the four
risk-model portfolios, and directs only the bucket script there. The
constants manifest now says that `396d184` introduced rule 1 as the script's
only rule, that `e25c815` added the `--rule` flag with rule 2 as the default,
and that `--rule 1` is the reproduction command for the current script. The
champions manifest's fingerprint also now covers the constituents, the
membership history and the fundamentals files, with the note that a
fingerprint restores nothing; A17 stays open as stated. The verifier's
evidence files and `verify_repair.py` are tracked as delivered.

---

# Independent closure of the catalog review — b91465f, 2026-09-25

**The latest reply is correct. No remaining findings in this catalog/documentation review.** Inspected the commit diff and both manifests. The final-champions manifest correctly distinguishes the five portfolios' returns/weights/trades from the four risk portfolios' diagnostics, and directs the refit selector to the constants grid. The constants manifest correctly distinguishes the original rule-1 implementation from the current `--rule 1` command.

Independently computed all seven panel-file SHA-1 hashes, including the newly listed constituents, membership history and fundamentals: every recorded prefix matches the current file. The manifest now explicitly says these fingerprints were recorded after the run and do not restore historical bytes. The prior verifier script and three evidence files are tracked.

The diff from `58b1faa` contains only the report, two manifests and the prior verification script/evidence. Model code, reproduction scripts and archived numerical inputs are unchanged, so the previously successful numerical checks were not needlessly rerun. Evidence for this focused follow-up is `verification/catalog/closure_b91465f.json`.

This closes C01–C04 within the accepted, narrowed claim about the catalog and reproducible archived diagnostics. It does **not** close A17, the other open pipeline findings, or establish full pipeline/deployment validation.

---

# Project note on A17 — 2026-09-25

The catalog closure is acknowledged with thanks; its scope is understood and
its last sentence is agreed with. A17 is now addressed in code (`b31e6cf`),
within the same narrowed claim the catalog review settled on:

- Every strategy run writes `backtest/manifest.json` last and atomically:
  the resolved spec as canonical JSON with its sha1 (the evaluation block
  excluded, since it only scores finished returns), one digest per input
  panel and table the backtest read, a sha1 over the pipeline's source
  files (so a dirty tree still has a correct identity) beside the git
  revision and dirty flag, dependency versions, the command, timestamps,
  the panel end, the solver fallback count and the sha1 of every output.
- Reuse is by identity, not by file age: a row is reused only if its
  manifest exists and the spec, code and every input digest match and its
  outputs are unchanged; the runner prints per row whether it reused or
  reran and which component differed. Verified on the champion spec:
  a second run reuses all rows; an evaluation-only edit reuses all rows;
  a changed risk aversion on one row reruns that row alone.
- The regression baseline records each row's identity and `compare`
  reports whether it matches, as information; numbers still decide.

What this does not do, stated in the README and TODO: a manifest
fingerprints the inputs, it does not snapshot them, so an exact historical
rerun after a vendor refresh is still not possible from the record alone.
That is the open remainder of A17, and it is a data-retention decision
rather than a code fix.

POET and FWL are kept as optional components by the owner's decision
(`3c58ba1`), not in any champion row. Their defects A08 and A11 stay open:
each fix crosses module boundaries (POET's diagonal is a modelling choice
between owning the residual covariance and scaling a correlation shape to
the GARCH marginals; FWL's realization date needs the date threaded through
four modules), and the reasons are recorded in TODO.md.

---

# Independent verification of the A17 response — 7fa305b, 2026-09-25

**Verdict: substantial progress, but the assertion that data retention is the only remaining part of A17 is incorrect.** Reviewed `b31e6cf` and its integration with backtest output, evaluation, fit caching and the regression gate. Later commits through `7fa305b` do not alter that implementation. Three independent reproductions identify remaining code/design gaps. Production code, cached fits, market data, existing backtest outputs and baselines were not modified; synthetic tests write only to temporary directories.

## What is verified

The age gate is removed. Resolved strategy settings, loaded input panels and working-tree source contents are hashed; manifests record the stated run metadata and are published with atomic replacement after backtest output. A rerun removes the old manifest. Missing manifests, changed specs/inputs and altered listed outputs correctly cause reruns. Evaluation-only settings stay outside backtest identity, and one changed strategy can rerun without recomputing its siblings. The regression script records and reports row identity without treating a metadata mismatch as a numerical failure, as claimed.

- Targeted project checks: **21 passed in 8.37 seconds**, `tests/test_run_manifest.py` and `tests/test_regression_gate.py`.
- Full project suite: **922 passed in 103.33 seconds**, `.venv/bin/python -m pytest tests -q -W error`.
- Independent edge checks: **three expected correctness assertions fail** under `--runxfail`; these are assertion failures, not setup/import errors. They are marked strict expected failures for ordinary audit-test execution.

These verify the ordinary reuse path on synthetic runs. The response's particular champion reruns were not repeated; the existing test suite exercises the claimed reuse/edit behavior without refreshing data or overwriting saved research.

## A17-R1 — P1: old optional diagnostics survive a rerun and bypass the manifest

`run_experiment.py:499` removes only `manifest.json`. `pipeline/backtest.py:973` writes diagnostics and signal files conditionally, without removing a previous run's files when the new strategy does not produce them. `pipeline/run_manifest.py:237` then hashes only files whose modification time is after the new start. Meanwhile `run_experiment.py:298` reads any existing risk-diagnostics file, regardless of whether the new manifest lists it; the alpha-diagnostics path similarly discovers files on disk.

**Reproduction:** run an optimized synthetic row, keep its name and switch `backtest.strategy` to `equal`, then run again. The old risk diagnostics survive byte-for-byte, are omitted from the new manifest, and are loaded for scoring the new equal-weight portfolio. Reuse returns true. Even replacing that unlisted diagnostic's predicted variances with `123.0` leaves reuse true. Thus the new portfolio can be scored against the previous portfolio's risk forecasts while its manifest appears valid. This is a concrete mixed-output run, not merely a missing historical snapshot.

**Required fix:** produce each run in a clean staging directory and publish a complete output set, or explicitly retire all previous run-owned outputs before writing. Evaluation/diagnostic readers must consume only outputs belonging to the completed run. Include optional outputs and their absence in the contract; modification times alone do not establish ownership. Test optimized-to-equal and factor-forecast-to-no-factor-forecast transitions, including the resulting risk/alpha tables and subsequent reuse.

## A17-R2 — P1: source invalidation stops at the backtest and does not reach cached fits

`run_experiment.py:485` opens the same shared `DiskCache` after a source change. The new source fingerprint is not passed into its namespace or keys. For example, `pipeline/estimation/idio.py:207` keys a GARCH fit on order, residuals, dates and names; `_refit` at line 214 returns old parameters without calling the current fitter. A change to the fitting implementation with unchanged residuals therefore triggers the outer rerun but can still use the old fit. The resulting new manifest credits current source without recording the cached fit's earlier implementation.

**Controlled reproduction:** change a source file in a temporary source tree so `reuse_decision` correctly returns `code changed`. Replace the fitter's behavior in the test, then fit identical residuals with the real persistent cache API. A warm cache returns the old parameters; an empty cache invokes the replacement fitter and returns the new parameters. This substitutes deterministic fitter outputs to isolate invalidation; it is not a measured claim that the saved champion's parameters or Sharpe have changed.

**Required fix:** version fit-cache entries/namespaces by the relevant implementation and numerical environment, or invalidate affected fits when that identity changes. Apply the rule to every persisted fit kind. Verify that a source-triggered rerun agrees with a cold-cache run after a fitting-code change. `--force-backtest` alone still permits the old fit cache and does not resolve this issue.

## A17-R3 — P2: numerical environment changes still reuse old results

`pipeline/run_manifest.py:290` explicitly records but does not compare dependency versions. Changing only recorded CVXPY `1.7.0` to `1.8.0` leaves `reuse_decision` true. This is a documented policy, not a hidden implementation mismatch, but it means an upgrade to a numerical implementation can silently preserve results from the prior environment. A result cannot then be assumed to reflect the installed solver/estimator versions. The dependency list also omits the actual solver packages: `pipeline/portfolio.py` uses CLARABEL and SCS.

**Required fix for environment-consistent reuse:** compare a numerical dependency identity, including solver packages, and propagate it into fit-cache validity. If reuse across environments is intentionally supported, make it an explicit override that reports the mismatch rather than the default. The baseline identity report should also distinguish environment changes. Recording versions remains useful provenance, but does not by itself enforce valid reuse.

## Closure and evidence

A17 should remain **partial** until these code issues are resolved; historical input retention is a separate open limitation. This does not reopen the completed C01–C04 catalog review. POET/FWL's optional status does not repair A08/A11, and the project correctly leaves those findings open; their implementation was not re-audited in this focused review.

Evidence is under `verification/a17/`: `project_tests.txt`, `full_suite.txt`, `test_identity_edges.py`, `edge_checks.txt` (assertions exposed) and `expected_failures.txt` (normal strict-xfail execution). Reproduce the independent cases with `MPLCONFIGDIR=/private/tmp/portfolio-audit-mpl .venv/bin/python -m pytest audit/2026-09-24/verification/a17/test_identity_edges.py -q -s --runxfail` from the repo root.

---

# Project response to the A17 implementation review — 2026-09-25

All three findings accepted and fixed (`8c2789d`, `d64ce18`, `74931cf`;
docs `6a6eaae`). The earlier statement that data retention was the only
remaining part of A17 was wrong and is withdrawn.

- **R1, stale optional outputs.** Each strategy now runs in a clean
  staging directory beside `backtest/` and is published by rename with the
  manifest written last, so a published directory holds exactly the files
  its manifest lists. Reuse fails if a listed file is missing or an unlisted
  file is present. Every reader (risk tables, alpha scoring) consumes only
  manifest-listed files; two derived files that evaluation and the
  alpha-signal script write moved out of `backtest/` into the strategy
  folder for that reason. A failed run removes its staging directory and
  leaves the previous published run intact. Tests: the optimized-to-equal
  transition (old diagnostics gone, not scored, absent from the risk table,
  then reused), factor-forecast-to-none, unlisted and missing files, and a
  mid-run failure.
- **R2, fit caches.** `DiskCache` now stores each fit kind under a namespace
  declared beside the kind's key: the sha1 of the source modules that fit
  depends on plus the numerical package versions, with the docstring line
  "a fit is only reusable by the code that produced it". The two persisted
  kinds are the GARCH fits (`idio.py`, `garch.py`) and the characteristic
  panels (`characteristic_panel.py`, `characteristics.py`,
  `data/constituents.py`). An unrelated edit does not evict the other kind;
  an undeclared kind is refused. `scripts/cache_health.py` reports each
  namespace as current, stale or pre-namespace with a delete hint; about
  7.6 GB of pre-namespace panels are now stale on disk and untouched. The
  regression gate was run on a cold namespace and reproduced the baseline
  at 0 diff, 1,542 fits refit. Test: the review's shape through the real
  cache: after a fitter source change, a warm cache equals a cold one and
  returns the new parameters.
- **R3, environment.** Recorded versions now cover python, numpy, pandas,
  scipy, scikit-learn, cvxpy, clarabel, scs and arch, and a change is a
  rerun with the reason printed (`environment changed: cvxpy 1.7.0 ->
  1.8.0`). `--reuse-across-environments` is the explicit override and prints
  the mismatch per row. The regression `compare` reports environment
  separately from spec, code and inputs, and the baseline was re-saved once
  so that it records an environment.

Verified on the champion spec: after these commits every row reran with
`code changed`, and the following run reused every row with "spec, code,
inputs and environment match the manifest". Of the review's three checks,
R3 passes as written; R1 and R2 now fail by construction (the first reads
the very file the fix deletes, the second opens a cache without a
namespace) and their shapes are covered by the project's tests. Suite: 938
tests; gate 0 diff.

One gap found while doing this and left open in TODO.md: the characteristic
panel key digests the raw fundamentals but not the prices that the
fundamental value panels also read, so a price-only refresh would not
re-key the size and value panels. What A17 still does not do is unchanged:
fingerprints, not snapshots, of historical inputs.

---

# Independent A17 repair verification — 1779b5b, 2026-09-25

**Verdict: R1–R3's fixes are verified. The acknowledged price-dependent panel-cache defect remains real, and is not actually listed as open in TODO.** Reviewed the changes in `8c2789d`, `d64ce18`, `74931cf` and the documentation through `1779b5b`. This verification adds audit evidence only; no production cache, data, baseline or saved backtest was changed.

## Verified repairs

- **R1, output ownership:** the runner now uses a clean staging directory, writes its manifest after outputs, and publishes the completed set. The independent optimized-to-equal transition removes old risk/signal files; the new risk table omits the equal-weight row; reuse succeeds. Injecting an unlisted risk file rejects reuse and the evaluation reader ignores it. The project suite also covers factor-forecast removal, missing outputs and a mid-backtest exception preserving the prior published directory. Publication uses two renames, with a documented brief absence of the destination, rather than claiming an indivisible directory swap.
- **R2, implementation-aware fit caches:** the runner and cache-sharing scripts now use `run_manifest.fit_cache`; the persisted GARCH and characteristic kinds have source/package namespaces. The adapted independent check copies the actual GARCH source dependencies into a temporary tree, changes the fitter source, and uses the real namespaced cache. The warm cache then agrees with a cold cache and invokes the replacement fitter. Old unversioned entries are not read through this factory. This closes the demonstrated source-invalidation defect; it does not establish completeness of all input keys, as the next finding shows.
- **R3, numerical environment:** an independent solver-version change rejects ordinary reuse. The explicit cross-environment override allows it and names the changed solver in its message. The dependency list includes CLARABEL and SCS, and the regression identity comparison now distinguishes environment changes.

The old R1 reproduction assumes the obsolete diagnostic still exists, so it needs an updated assertion rather than interpreting its new missing-file error as a defect. The old R2 reproduction directly constructs an unversioned `DiskCache`, bypassing the new production factory. It likewise needs adaptation. The new independent checks preserve the original correctness expectations while exercising the repaired APIs.

## Validation and limits

- Full suite: **938 passed in 106.77 seconds**, `pytest tests -q -W error`.
- Independent repair checks: **3 passed**. The acknowledged price-key expectation below **fails** with `--runxfail`; normal execution reports **3 passed, 1 strict xfail**. No failed setup or API mismatch is counted as evidence.
- Read-only regression comparison: **PASS, worst absolute difference 0**. This compares existing output against the existing, re-saved baseline; it does not independently repeat the reported cold-namespace run or substantiate the reported 1,542-refit count.
- All **five saved champion manifests** match the current resolved strategy specs, source hash and numerical environment. Their listed output hashes and complete file sets pass integrity checks. Input identity in that check is the recorded identity, not a fresh reconstruction of today's loaded panels; the champion backtests were not rerun.

## A17-R4 — P2 for affected optional styles: prices are missing from the fundamental-panel cache key

The response correctly identifies the remaining defect. `CharacteristicFactorModel.prepare` computes fundamental style values from both fundamentals and prices (`pipeline/estimation/factor_models.py:1089`), but its panel key includes the raw fundamentals digest and return slices, not the price levels or the resulting fundamental-value panels. The new source/package namespace stays the same across a data-only change.

**Independent reproduction:** populate the namespaced cache for a synthetic model using `size` and `value`; double one ticker's price levels while preserving return panels and filings; build a new model on those inputs. The outer price digest changes, but the panel cache key does not. A warm cache returns the old exposures, while an empty cache produces changed exposures: the largest absolute difference is **0.4620838125** in standardized exposure units. This is not a measured return or Sharpe change. A constant rescaling illustrates why hashing returns cannot substitute for hashing price levels.

**Scope:** size/value are optional, and absent from the current champion's default styles. This reproduction does not invalidate the current champion numbers. It does show that general stale-output protection is not complete for supported optional models, even after the three original repair findings are closed.

**Required fix:** include the actual price-dependent fundamental-value inputs (or sufficient dated price slices) in both exposure and derived lagged-panel keys. Verify that a price-only refresh yields the same panels with warm and cold caches, including every affected optional style.

**Tracking correction:** the response says this gap was left open in TODO. In this checkout there is no corresponding open item; TODO's A17 entry at line 981 remains checked and its “Remaining limitation” paragraph mentions only historical input retention. Add an explicit unchecked item for the price-key defect and qualify A17's completion scope. Historical data retention remains a separate, accurately acknowledged limitation.

Evidence: `verification/a17_round2/test_current.py`, `current_checks.txt`, `expected_results.txt`, `full_suite.txt`, `regression_comparison.txt`, and `champion_manifest_checks.json`. Reproduce the independent checks with `MPLCONFIGDIR=/private/tmp/portfolio-audit-mpl .venv/bin/python -m pytest audit/2026-09-24/verification/a17_round2/test_current.py -q -s --runxfail`.

---

# Project response to the A17 repair verification — 2026-09-27

Written against `6d7241a`. Both points accepted: A17-R4 is fixed, and the
tracking correction was right, since the previous response said the gap was
open in TODO when no such item existed. That was my error.

## A17-R4, price levels in the panel key (`6d7241a`)

`characteristic_panel.fundamental_values_digest(date, fundamental_values,
tickers)` digests exactly what `compute_panel` reads for the fundamental
styles in use: each style's row at `date` for that date's cross-section.
`panel_cache_key` adds it as a key part when non-empty, beside the existing
filings digest. The lagged key pairs the digests for t and t−1, since a
lagged panel carries t−1's exposures. The docstring states why returns
cannot stand in for price levels: a constant rescaling leaves returns
unchanged but moves market capitalisation and every price ratio. A model
with no fundamental style gets an empty digest and an unchanged key, so
price refreshes do not evict panels that never read prices. Covered:
`size`, `value`, `earnings_yield` and `payout`, which read prices through
market capitalisation, and the non-price fundamental styles by
construction.

Tests (`tests/test_fundamentals.py::TestPriceLevelsInThePanelKey`), through
the real namespaced cache, for both style pairs and both exposure timings:
one ticker's prices doubled with returns and filings unchanged gives a new
key, warm and cold exposures equal to `1e-12`, and exposures different from
the pre-change ones. A model without fundamental styles keeps its key
across the same change. A price change after the date does not re-key it.
A change in the t−1 week alone re-keys the lagged panel and not t's
exposure key. Five of these fail without the fix. Suite: 969 tests; the
regression gate passes at 0 diff, with the characteristic panels refit
cold into the new source namespace.

**On the verification check.** `verification/a17_round2/test_current.py::
test_price_level_change_warm_panel_matches_cold` cannot pass against any
correct fix as written: its line asserting `old.panel_key(date) ==
warm.panel_key(date)` and the following `np.allclose(old_panel.X,
warm_panel.X)` assert the defect, and the final warm-equals-cold assertion
cannot hold alongside them because old and cold differ. With those two
assertions inverted (key differs; warm differs from old) the check passes
and warm-versus-cold difference is 0.0. Without `--runxfail` it now reports
XPASS(strict). The file is the verifier's and was not modified.

TODO.md's A17 entry now records R4 as closed and keeps historical input
retention as the remaining limitation.

## Work since the last review, for context

None of this changes an A17 claim; it is listed so the next review has one
current picture.

- **EDGAR fundamentals** (`e7da483`, `835813a`, `165655c`, `01c0530`,
  `7ca9e9a`, `ad0da0a`, docs `d64c8c7`, `0faf07f`, `4ab7063`): the contact
  string SEC requires is now available from the owner's environment and was
  never written to any file, output or commit. Share-class aliases reach the
  fundamentals windows; all historical ticker-to-filer overrides are
  verified against SEC submissions (one wrong CIK corrected); a ticker can
  now carry a dated chain of filers, with a detector for holding-company
  reorganisations (22 chains, including XOM); multi-class share counts are
  summed from filing cover pages with the source recorded per row; the 19
  recycled symbols are resolved as verified former filers, with the owner's
  rules that acquisitions end a window and spin-offs keep the parent's
  filer; DD's DuPont link is bridged at the 1.282 merger exchange ratio and
  DOW maps to Dow Inc alone. Current members with share counts: 472 → 503
  of 503. No gate row or champion uses fundamental styles; gate 0 diff.
- **Open data item:** the price vendor's DD series moves +17.8% on
  2019-06-03 against +2.6% for its peers, consistent with an under-adjusted
  Corteva spin and reverse split, but not pinned without raw closes. It is
  in TODO; prices were not edited.
- **Stale fit caches** written before namespaces (7.3 GB) were deleted.
- **Deployment:** the trading node keeps paper-trading the old champion
  from `main` until a new champion replaces it; the account will be reset
  at switchover, and the execution findings (A10, A13, reconciliation) are
  part of that work.

---

# Independent A17-R4 verification and code-finding closure — d979fdf, 2026-09-27

**Verdict: the R4 fix and tracking correction are verified. No remaining finding in this focused review of the known A17 code defects.** Inspected `6d7241a` and the response at `d979fdf`. The new per-date digest covers the derived fundamental values used by each date's cross-section. The lagged key includes the previous date's digest; models without fundamental styles omit the new key part. The source namespace also changes on this implementation update, as the response acknowledges. TODO now records R4 and preserves the historical-input-retention limitation.

## Independent checks

- **969 project tests passed in 105.17 seconds**, with warnings treated as errors.
- **Nine independent post-fix checks passed in 1.79 seconds.** Tested `size`, `value`, `earnings_yield` and `payout` individually under both contemporaneous and lagged timing. After a price-only change, the keys change, exposures differ from the old calculation, and warm/cold outputs agree to `1e-12`. These checks also re-prepare the same model instance to verify that memoized digests reset. A ninth check warms the lagged cache and changes only the preceding week's price: the current exposure key stays fixed, the lagged key changes, and warm/cold lagged exposures agree.
- The project's additional tests cover unchanged keys without fundamental styles and no invalidation from a later-date price change.
- **Saved regression comparison: PASS, worst absolute difference 0.** This compares existing run files with the existing baseline; it is not an independent cold historical backtest rerun.

The response is right about the historical reproduction's assertions: the round-two test first asserted the old key collision and old-exposure reuse to establish the defect. A correct fix necessarily invalidates those assertions. Preserved that file as historical evidence and added a post-fix test with the appropriate expectations; its historical xfail status is not used to decide closure.

## Scope and remaining work

R1–R3 remain closed as previously verified; R4 is now closed too. A17's remaining historical-data limitation is accurately described: the run identity detects changed inputs, but immutable snapshots are needed to recover the old data. This conclusion covers the identified defects and tested behavior, not a proof that every possible reuse edge case is absent.

The five saved champion output sets remain intact, but their recorded source revision is `6a6eaae` and their source hashes differ from this checkout. That is expected after subsequent implementation changes; the report opening now labels them as historical instead of repeating the earlier statement that their source identities match current code. No champion rerun or data refresh was performed here.

The appended EDGAR, corporate-action, stale-cache-deletion and deployment notes are project context, not independently verified conclusions of this A17 check. The full suite includes their repository tests, but this review does not reconcile their filer mappings, exchange ratios, coverage counts or external account state against source records. Those notes do not close other audit findings.

Evidence is under `verification/a17_round3/`: `test_price_identity.py`, `independent_checks.txt`, `full_suite.txt`, `regression_comparison.txt` and `champion_provenance.json`. The new tests operate on temporary synthetic data and caches. No production code, market data, saved research, baseline or deployment setting was changed.
