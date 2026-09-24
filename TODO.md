# TODO — Estimation & Portfolio Pipeline

Organized by the **estimator vs strategy** separation: estimator quality (is the signal predictive?) should be measurable independently of portfolio construction (given a signal, how well do we harvest it?).

---

## PRIORITY: Macro-Informed Covariance & Time Series Analysis

The covariance estimator relies entirely on returns data — macro state is ignored. This is the current focus.

### A. Macro Time Series Investigation (in `Notebooks/Macro_Data.ipynb`)
- [ ] **Stationarity testing**: ADF + KPSS on all 31 FRED series (levels, diffs, log-diffs). Classify I(0) vs I(1) vs trend-stationary. Current `macro_weekly_diffs()` blindly first-differences everything.
- [ ] **Lag structure**: CCF between each macro series and weekly factor returns. Granger causality tests. Identify optimal lag per variable (currently Φ uses contemporaneous only).
- [ ] **Transformation selection**: For each series, best transform (level, diff, log-diff, z-score, percentile rank, regime indicator). E.g., does VIX *level* or VIX *change* predict factor vol better?
- [ ] **Cointegration**: Test rate pairs (10y/2y, 10y/3m) and spread pairs (HY OAS/BBB). Use error correction terms if cointegrated.
- [ ] **Deliverable**: Transformation config table mapping each series → recommended transform + lag.

### B. ETF + Macro Factors in Covariance

**Multicollinearity problem**: Adding ETF factors alongside PCA factors introduces massive redundancy (PCA factor 1 ≈ SPY, higher PCs correlate with sector ETFs). Correlated factors inflate the apparent factor space rank, causing the model to **underestimate risk** — the covariance matrix looks more diversified than it really is. We need to remove this redundancy. FWL is the current approach: regress out ETF factors first, PCA on residuals, so the two blocks are orthogonal by construction. Open question: is FWL sufficient, or do we also need to address multicollinearity *within* the ETF block itself (sector ETFs are correlated with each other and with SPY)? May need to consider the return estimator side too — if Φ maps correlated macro variables to correlated factors, same problem.

- [x] **B1: ETF data**: Download SPY + 11 sector ETFs (XLE, XLF, XLK, XLV, XLI, XLC, XLY, XLP, XLU, XLRE, XLB). Add to DataConfig, store as `etf_prices.parquet`.
- [x] **B2: FWL hybrid estimator** (`hybrid_fwl`): (1) Regress returns on ETF factors, (2) PCA on residuals — orthogonal to ETF block by construction, (3) Stack B = [B_etf | B_pca_resid], F = block_diag. Addresses cross-block multicollinearity but within-ETF redundancy may still need attention (e.g., market-neutralize sector ETFs before using as factors).
- [ ] **B3: Macro-conditioned F_t**: Improve existing `macro_factor_var` with proper transforms from Part A.
- [x] **B4: Per-sector stress on D_diag** (built, shelved — no impact without leading indicators): Sector-specific macro indicators (Energy→OVX, Financials→CCC OAS, etc. — the map is `DEFAULT_SECTOR_MACRO_MAP` in `pipeline/estimation/idio.py`) scale idiosyncratic variance. Uniform scalar tested and confirmed useless — must be per-sector.
- [x] **B5: Spec integration**: `hybrid_fwl`, ETF tickers and `sector_stress` are in the schema; the
  covariance block is now five component sub-specs (`factor_model` / `exposure` / `factor_cov` /
  `idiosyncratic` / `residual`) and legacy flat keys are mapped by the loader.

### C. Improve Return Estimator's Macro Usage (benefits from Part A)

Part A's stationarity/lag/transform findings apply directly here — the return estimator's Φ fitting currently uses the same blind first-differencing and no lags.

- [ ] **Per-series transforms**: Replace uniform `macro_weekly_diffs()` with transform table from Part A. Some series (VIX, spreads) are stationary in levels; others (rates, CPI) need differencing. Using the wrong transform adds noise to Φ.
- [ ] **Lagged Φ fitting**: Include lagged macro terms per CCF/Granger analysis from Part A. Currently Φ uses contemporaneous values only — if macro leads factor returns by 1-4 weeks, we're leaving signal on the table.
- [ ] **Separate Lasso per factor**: Allow different macro variables (and lags) per factor. Energy factor may respond to OVX while rate-sensitive factors respond to term spread.

---

## Estimator Evaluation (measure signal quality directly)

Built 2026-09-21: `pipeline/alpha_diagnostics.py` + `scripts/alpha_signal.py`, the mu-side
counterpart of `risk_metrics.parquet`. The walk-forward loop now writes `mu.parquet`,
`sigma.parquet` and `factor_forecast.parquet` per strategy; the diagnostics score the factor
forecast against the realized factor returns of the next eight weeks, the IC of mu across the
active universe, and the transfer coefficient of the book the optimizer returned, each by horizon,
VIX bucket, calendar half and evaluation window. See the README's *Alpha-signal diagnostics*.

- [x] **Information Coefficient (IC)**: `ic_series` / `ic_summary`, Spearman and Pearson, with a Newey-West (lag 4) t-statistic and per-regime / per-window cuts.
- [x] **Hit rate**: reported for the factor forecast (`Hit`, sign agreement excluding zero forecasts) and for the IC (`Hit %`, share of rebalances with a positive IC).
- [x] **IC decay**: `by_horizon`, h = 1..8 weeks, forecast held fixed against a lengthening realization.
- [x] **Compare return estimators head-to-head**: `specs/alpha_signal_rows.yaml` does it for macro_kalman (two parameterisations), l1_adaptive, factor_kalman and bl on the reselection grid's own rows and split.

**What the first run said (2026-09-21, eight rows, see the run log).** Nobody has a signal. Over
331 biweekly rebalances the pooled factor-forecast correlation is within one bootstrap standard
error of zero for every row (macro_kalman -0.002 +/- 0.030, MKL05 +0.036 +/- 0.028, l1 +0.010 +/-
0.019, factor_kalman -0.030 +/- 0.029), and the asset-level IC is 0.012 or less with a t-statistic
under 1.1 in every case. The only per-factor correlation that clears two standard errors is **PC3**
(+0.229 +/- 0.116 for macro_kalman, +0.263 +/- 0.108 for MKL05) — one factor out of ten, on the
sample its hyperparameters were tuned on. The transfer coefficients are healthy by comparison
(0.35-0.57), so the implementation is *not* the binding constraint: there is very little to
transfer. That is the answer to why the re-selection's selection/holdout rank correlation was zero.

**The structural rework this opened (decision, 2026-09-22: "we need a complete structural alpha
rework").** The faults above are not parameters. The forecast target was ten PCA factors re-derived
every window in a basis the risk model does not use, so the alpha bet on directions the risk model
priced as idiosyncratic; the information route was macro -> Kalman transition -> PCA factors, three
estimated links for one weekly number; the horizon was weekly factor timing; and nothing scored the
signal at its source until this module existed. The answer is a **staged ladder**, each stage scored
at the source — IC and forecast accuracy with standard errors, in *both* halves of the selection
window, holdout pre-registered — before it is allowed a portfolio at all. Nothing default changes at
any stage; the Kalman family stays registered as the comparison.

- [x] **Stage A — expected returns in the risk model's own basis** (built 2026-09-21):
      `mu = X_T @ pi_hat` from shrunk long-run factor premia on the named characteristic factors
      (`pipeline/returns/factor_premia.py`, `factor_history.py`; README *Factor premia in the risk
      model's own basis*). Fixes the basis mismatch by construction and asks the prior question —
      is any expected return detectable in this universe at all. Pre-registered protocol and bar in
      `specs/alpha_stageA.yaml`; primary cell `FPz GE1.25 RA3`. Two supporting pieces landed with
      it: `CovEstimate.factor_names`, so the *default* basis carries the factor model's own names,
      and `alpha_diagnostics.premium_accuracy` + the `Window halves` cut, because the existing
      factor-accuracy table is ~0/0 on a forecast that does not move.
      **Re-read under `exposure_timing: lagged`** (2026-09-21; the ten-row
      `specs/alpha_stageA_lagged.yaml` did this and was deleted when `lagged` became the default —
      `specs/alpha_stageA.yaml` follows the default, so re-running it reproduces the table below
      over all 26 rows).
      Every Stage A number above was a reading of the exposure-timing bug: the premia are averages
      of *realized factor returns*, and under the contemporaneous regression `reversal`'s realized
      return is an identity worth +75%/yr. The primary cell's shrunk `reversal` premium at the last
      rebalance was **+54.4%/yr** against a realized -0.08%/wk at Newey-West t -3.1. Re-run under
      `lagged`, on the selection window:

      | | contemporaneous | lagged |
      | --- | --- | --- |
      | Cross-factor Corr | -0.109 +/- 0.042 | **+0.445 +/- 0.069** |
      | Timing IR (NW t) | -0.80 (-2.34) | **+0.72 (+2.08)** |
      | IC at h = 2 (t, full sample) | -0.011 (-1.91) | **+0.014 (+2.13)** |
      | IC t, selection halves | -2.93 / -1.29 (Timing) | 0.28 / 1.88 (IC) |
      | transfer coefficient | 0.312 | 0.427 |
      | IR vs `LO minvar tradable`, selection | -0.092 | **+0.385** |
      | `reversal` premium, last date | +54.4%/yr | -1.59%/yr |
      | `mu_std / ra_term_scale` | 2.50 | 0.091 |
      | holdout Sharpe / IR-vs-floor | — | 0.585 / -0.073 |

      The sign of the whole thing flips: the model was ranking the factors *backwards*, and the
      backwardness was one column. **The bar is still not cleared** — it wants IC t > 2 in both
      halves of the selection window and gets 0.28 / 1.88, and the holdout is negative against the
      floor — but the binding constraint has changed. `mu` is now a tenth of the risk term instead
      of 2.5x it, so the primary cell is a minimum-variance book with a tilt.

      **The full 26-row grid was then re-run under `lagged`** (2026-09-21, after the exponent refit
      left every default unchanged, so `specs/alpha_stageA.yaml` follows the same model the ten-row
      rerun did). It reproduces the table above exactly and settles the two questions that were left:

      * **`horizon_weeks` is not the fix.** `h13` does what it was expected to do to the scale —
        `mu_std / ra_term_scale` 0.09 -> **0.68** (`FPz`) and **1.57** (`FPl`) — and makes every
        other reading worse: IC t by selection half -0.22 / 0.88 (from 0.28 / 1.88), selection
        Sharpe 0.867 -> 0.581, IR against the tradable-minvar floor 0.385 -> -0.001. Scaling a
        premium up does not create one, so the scale was a symptom and not the constraint.
      * **`FPz` beats `FPl` in all nine cells**, which is what the honest-null argument for zero
        priors predicted (selection IR vs floor 0.385 against 0.100 at the primary gross/RA, 0.454
        against 0.315 at the best cell, `FPz GE1.5 RA5`).

      Two more readings worth keeping. The **portfolio** bar is cleared and the **source** bar is
      not: equal weight's IR against the floor recomputed on this run is **0.155** (not the
      pre-flip 0.364 — the floor moved with the timing fix) and every `FPz` cell but `LO` and `h13`
      is above it. And the decay is steepest at h = 1, where IC t is **3.10** and Timing t **2.08**,
      against 1.65 / 1.04 at the h = 2 holding horizon — so what signal there is lives one week out
      and is spent by two, which is a horizon the biweekly rebalance cannot hold. The holdout, read
      once: primary cell Sharpe 0.585, IR vs floor -0.073.

      **Stage A is therefore closed as a failure to clear its own bar, for the second time and for
      a different reason than the first.** Next is not another cell of this grid: either the h = 1
      decay is chased with a weekly rebalance (a different backtest, and transaction costs decide
      it), or Stage B conditions these premia on a state, which the bar says should not be built
      until something clears — so the honest reading is that the named-factor premium route is
      exhausted at this horizon.
- [x] **Stage B — macro / VIX state as conditioning on those premia** (built and scored
      2026-09-23 on the user's go, although A had not cleared). `conditional_premia.py`, a subclass
      of the Stage A estimator: per named factor `f_{k,s+1} - pi_k = beta_k' z_s + e`, ridge (no
      intercept; `lam` in years of prior evidence, shrinkage `T / (T + 52 lam)`), `z` = log VIX
      ratio + 13-week changes in the 10y-2y spread, HY OAS and the 10-year; `conditioning: regime`
      as the step-function alternative. `lam: .inf` is Stage A bit for bit. Protocol
      `specs/alpha_stageB.yaml`; README *Conditional premia*.
      **No row clears the bar, and conditioning subtracts signal monotonically**: h = 1 IC t 3.10
      (Stage A) -> 2.46 / 1.67 / 0.83 at `lam` 30 / 10 / 3, Timing t 2.08 -> 0.98 / 0.69 / 0.46,
      time-series factor-forecast corr within ~1 SE of zero at every `lam`. At `lam = 10` the style
      tilt is as big as the style premium, with coefficients of order one standard error; the big
      betas sit on the (excluded) market, Energy, Utilities and a few sub-industries. The regime
      variant differs in kind — ranking kept, IC gone by h = 2, worst portfolios at every cell.
      `vix-only` is the one row not worse than A (IC t 2.28 at h = 2 with halves 0.83 / 2.27; 3.15
      at h = 1 with halves 2.14 / 2.35; decay near t = 2 to h = 8) but fails Timing at both horizons
      — the candidate left, not a pass. Portfolio (context): EW bar 0.155; `CPz lam30` 0.44-0.55 at
      the GE cells beats `FPz` 0.385 while losing to it at the source. Holdout once: primary 0.781
      Sharpe / +0.354 IR vs floor. Weekly-rebalance probe: TC up (0.54), IC down, IR vs floor 0.144,
      annual turnover doubled on gross returns — no rescue.
      **Stage B is closed: macro/VIX conditioning on these premia adds no detectable signal.**
      Open, only if wanted: a weekly-rebalanced `FPz` probe (the h = 1 reading is Stage A's, not
      B's). The out-of-sample check of `vix-only` is the standing test below.
- [x] **Stage C — six fundamental premia from the 10-K** (pre-registered and scored 2026-09-24,
      `specs/alpha_fundamentals.yaml`, README *Stage C*). `profitability`, `investment`,
      `accruals`, `earnings_yield`, `payout`, `leverage` as optional styles
      (`characteristics.ANNUAL_STYLES`, fed by `fundamentals.extract_annual_fundamentals`);
      Bonferroni bar 2.64 for n = 6. **Closed as a failure to clear the bar:** every last-date
      premium has the literature's sign and none has |t| above 2 (best: payout 2.00, profitability
      1.59 over 766 weeks); the six-only forecast has IC ≈ 0 at every horizon 1-13 in both
      selection halves; adding them to Stage A's premia lowers IC h = 2 t 1.65 → 1.40 and the
      selection IR vs floor 0.385 → 0.310. Open, only if wanted:
  - [x] **The six on the risk side** (2026-09-24, `specs/fund_risk_compare.yaml`, README *The six
        on the risk side*). **Not adopted.** Four base rows x {default, + all six, + profitability/
        investment/payout, + leverage}. They are real but small factors (1.1-1.6%/yr per sd against
        2.4-5.4 for the defaults, bias 0.88-0.95, VIX exponents shaped like the default tilts) and
        name no residual basket. Minvar QLIKE improves on every set (LO 1.571 → 1.52-1.54), but no
        set brings the alpha rows' H1 stress bucket inside [0.95, 1.05] (neither does the default),
        all six costs the unconstrained book Sharpe 0.905 → 0.838 and turnover +10 points, and
        GE 1.5 RA2's QLIKE worsens. The three-style set C passes everything but the stress
        criterion; it is the one to revisit if a stress fix lands and the question reopens.
  - [x] **Dividend tag — fixed 2026-09-24.** `PaymentsOfDividends` is now the per-filing fallback
        for `PaymentsOfDividendsCommonStock`: 2,644 10-K rows of 257 filers change, `payout`
        constituent-week coverage 68.0% → 72.1%. Stage C's score is the pre-fix one.
- [ ] **Standing test of the VIX tilt** (pre-registered 2026-09-23, user: "lets give it a shot").
      `specs/alpha_vix_tilt.yaml`, row `VIXtilt GE1.25 RA3` = Stage B's `vix-only` bit for bit;
      README *The VIX tilt*. It was the best of nine Stage B signals and its holdout was seen once,
      so the bar is Bonferroni at n = 9, **|t| > 2.77** (`alpha_diagnostics.multiple_comparison_bar`),
      and only rebalances dated >= 2026-09-23 count. Today: selection IC t at h = 1 3.15 (halves
      2.14 / 2.35 — neither clears 2.77; Stage A's pooled 3.10 does too), h = 2 2.28, Timing t 0.39;
      IR vs floor 0.370 against EW's 0.155; holdout (seen once) IC t 0.35, IR vs floor 0.383 against
      EW's 0.562. The tilt mostly times `beta` (+3.2 bp/wk in stress vs `FPz`), then momentum and
      reversal the way it claims; no sign it flatters itself against SPY.
      **Run weekly:** `python scripts/standing_eval.py specs/alpha_vix_tilt.yaml` (appends to
      `output/backtest_compare/alpha_vix_tilt/standing_eval.csv`; reading 1, 2026-09-23: 0 new
      weeks). **Confirmation:** >= 52 new weeks with IC t at h = 1 > 2.77 **and** positive
      cumulative active return vs `LO minvar tradable`; a failure retires it. Expected t at 52
      weeks if the in-sample effect were exactly real is ~1.0, so this is a multi-year test.
      **2026-09-23: `FPz GE1.25 RA3` registered as a second, independent hypothesis alongside it**
      (own bar 1.96, off its own pre-specification, plus a 2.77 conservative reading since it was
      the shared base of the nine Stage B variants) — same spec, same accrual, one row per
      hypothesis per run; see README *Standing test*.
- [ ] **Stage C — stock-level signals on top**, later, and only on top of a stage that cleared.

Follow-ups this opens:

- [ ] **PC3 on its own**: the one factor with a real-looking forecast. Ask what it is (sector
      composition of the eigenvector over time), whether the correlation survives the holdout
      window alone, and whether a mu built from PC3 only beats the ten-factor mu. If the answer is
      yes, the other nine factors are noise being added to a signal.
- [ ] **Why the pooled correlation is *negative* for factor_kalman** (-0.030, and -0.163 on PC10):
      a plain AR(1) filter on factor returns forecasting the wrong sign systematically is weekly
      mean reversion, not noise. Worth a direct test of the sign.
- [ ] **Signal-to-noise decomposition**: what fraction of mu variation is persistent vs noise?
- [ ] **A breadth that is not a guess**: the Grinold-Kahn table reports both `BR = N x 26` and
      `BR = K x 26` because neither is right. The honest number is the effective rank of the
      forecast series — ten PCA factors driven by one filter and a handful of macro columns are not
      ten independent bets. An eigenvalue count on the `f_hat` panel would give it.
- [ ] **Score the loadings separately**: mu is `L f_hat` exactly, so the asset-level IC and the
      factor correlation are the same statement seen through L. What the current files cannot
      separate is *L's* contribution — a good factor forecast can still be destroyed by loadings
      that mis-assign it across names. Saving L per step (N x K per rebalance, ~16 MB per
      strategy) would let the IC of `L f_true` be compared against the IC of `L f_hat`.
- The risk side has the same yardstick on its own half: `risk_metrics.parquet` (`pipeline/risk_diagnostics.py`) scores Sigma_t alone — bias statistic, log variance ratio, Mincer-Zarnowitz slope, per-factor bias.

## Estimator Improvements

### Covariance ($\Sigma_t = B_t F_t B_t^\top + D_t$)

#### Exposure estimation (B_t)

`raw` (the factor model's own loadings) is the default since 2026-09. Config:
`covariance.exposure.method` (`raw`, `ols`, `kalman`; `pca_raw` still accepted as a legacy alias for
`raw`).

- [x] **OLS baseline for B_t**: Sharpe 0.828 vs Kalman 0.855 — small gap, 2.3x faster.
- [x] **PCA raw baseline**: Sharpe 0.840 — middle ground.
- [ ] **Full 2x2 comparison**: {Kalman mu, OLS mu} x {Kalman B_t, raw PCA B_t} to confirm across estimators
- [x] **Consider removing exposure Kalman as default**: done (2026-09), and not on performance
      grounds — `Sigma = B F B' + D` is only a covariance if `B` is the matrix `F` and `D` were
      measured against, and the Kalman exposures were not (`||B - L|| / ||L|| = 0.49`). Tradable
      minvar under-forecast its own risk 2x as a result; mean-variance was within 0.05 Sharpe of
      either. See the Completed entry below.
- [ ] **Reduced-rank regression**: compare against PLS or reduced-rank regression for B_t — directly optimizes for predictive loadings rather than variance-explained.
- [ ] **Blume-style beta shrinkage**: shrink individual asset betas toward cross-sectional mean. Vasicek (1973) / Blume (1975).

#### Factor covariance (F_t)

- [x] **O-GARCH on factors**: `factor_cov: { method: ogarch }` — GJR-GARCH per factor on *daily* factor returns (104 weeks is too few observations), one-step-ahead variance x 5, EWMA correlations off-diagonal. Also `ewma` (exponentially weighted weekly F) as the cheap baseline.
- [x] **DCC-MGARCH on factors**: `factor_cov: { method: dcc }` — `arch` 8.0 has no `arch.multivariate`, so DCC(1,1) with correlation targeting is implemented in `factor_cov.py`; same GARCH variances as `ogarch`, correlations from the standardized residuals.
- [x] **VIX-scaled F**: `factor_cov: { method: vix }` — the sample (or EWMA, via `half_life`) F multiplied by `(VIX_t / median(VIX over the window)) ** gamma`. The only forward-looking input in the covariance; a single scalar, so it scales level and timing together and leaves correlations and the block structure alone. Compared against the trailing estimators in `specs/timing_compare.yaml`.
- [x] **One VIX gamma per block of F becomes the default (2026-09-18)**: `gamma_named: 1.25`,
      `gamma_pca: 0.75` — the fitted values, rounded — replace the uniform `gamma: 1.0`; `gamma`
      stays 1.0 and is now only what a model with no blocks (plain PCA) falls back to. Also a
      **rename**: the residual-block exponents were `gamma_resid` / `gamma_tail_resid`, which read
      as the idiosyncratic residual D; they are exponents on the residual *PCA block of F* and are
      now `gamma_pca` / `gamma_tail_pca` (the loader maps the old keys with a deprecation warning,
      and the diagnostics column is `vix_scale_pca`). D is never scaled by the VIX at all. See the
      Completed entry below for the numbers.
- [ ] **Per-factor VIX gammas with shrinkage**: `gamma_named`/`gamma_pca` split the exponent by block and are now the default at 1.25 / 0.75 (`specs/vix_gamma_compare.yaml`, fitted by `scripts/vix_gamma_fit.py` — on the corrected realized factor returns, pooled `gamma_named` 1.28 (first half) / 1.26 (second) and `gamma_pca` 0.86 / 0.67); the next step is one gamma per factor, shrunk toward its block's pooled estimate, plus sector implied vols (VXN, RVX, VIX3M, GVZ, EVZ on FRED) as regressors so a sector's own option market, not just the S&P's, moves its factor variance.
- [x] **Convex `gamma(r)` on the VIX ratio — built as an option, default off (2026-09-18)**: a
      single constant `gamma` trades off which part of the VIX-ratio range it fits — bucketing the
      deployed champion rows' forecast bias by `r` shows `gamma: 0.5` under-reacting at both ends
      (over-forecasting calm weeks, under-forecasting the top decile) while `gamma: 1.0` (the
      default) is closer throughout but still under-forecasts the top decile, and the raw per-factor
      regression puts the empirical exponent near 2. The response is now optionally *convex*: the
      log multiplier on factor k's variance is
      `phi_k(x) = g_k x + (g_tail_k - g_k) w softplus((x - x0) / w)` with `x = log r`,
      `x0 = log(knot)` and `softplus(z) = log(1 + e^z)`, so the slope rolls from `gamma` below the
      knot to `gamma_tail` above it over `width` in log-ratio units. One-sided on purpose: the calm
      quintiles are already over-forecast (bias 0.78-0.99 at `gamma: 1.0`), so a symmetric
      quadratic, which is large at both ends, would push them further out. Spec: `factor_cov: { gamma_tail, gamma_tail_named, gamma_tail_pca, knot, width }`;
      **`gamma_tail` unset is the default and reproduces the linear estimator bit for bit**
      (`specs/regression_small.yaml` diffs to exactly 0). `scripts/vix_gamma_fit.py --convex` fits
      `(g0, g_tail)` over a grid of knots and widths, picked by QLIKE.
      **Decided 2026-09-18: not adopted, and the default went to the block split instead**
      (`gamma_named: 1.25` / `gamma_pca: 0.75`, above) — a straight line per block is what the
      corrected factor-level fit asks for, and it takes the top-decile bias to ~1.00 on the alpha
      rows without a knot or a second parameter per block. `gamma_tail` stays unset by default and
      the option stays in the estimator. On the regime
      table (three base rows x VIX-ratio quintile) `gamma_tail: 2.0` at knot 1.4, width 0.1 takes
      the top-decile bias from 1.07 -> 0.92 (`GE 1.5 RA2`), 1.09 -> 0.92 (`LO RA2`) and 1.49 -> 1.15
      (`LO minvar`) while leaving Q1-Q3 within 0.005 of the default, which is exactly what the
      one-sided design is for; `gamma_tail: 1.25` is the half-step (1.07 -> 1.03, 1.09 -> 1.04,
      1.49 -> 1.39). What is *not* settled is whether the gain is worth the extra two parameters —
      the factor-level fit does not independently ask for a knee, and now argues against one.
      Re-fitted (2026-09-18) on realized factor returns that are the model's own rather than
      `r_next @ loadings`, the grid picks its own corner — the lowest knot (1.2) and the widest
      width (0.2), both halves agreeing for the first time — with `g0` 1.60 and `g_tail` 0.68, a
      tail slope *below* the body slope: a concave bend, which is the one shape the estimator
      forbids, and in practice a straight line at slope ~1.3. The grid's QLIKE spread is 0.0102,
      and the per-bucket factor bias at the deployed `gamma: 1.0` is 0.88-0.95 in every quintile
      with no top-decile shortfall (0.84 on the fitting half, 1.01 on the check half). So the whole
      case rests on the portfolio-level regime split, which the factor panel does not corroborate.
      `specs/vix_convex_compare.yaml` scores the champion rows at the three settings (its rows now
      pin `gamma_named`/`gamma_pca` to their `gamma` so they stay the uniform-exponent comparison
      they were).
- [ ] **State-space filter on F (Harvey-Ruiz-Shephard 1994)**: log factor variances as a latent multivariate AR(1) observed through `log f_kt^2`, QML via the Kalman filter — the principled version of the `ewma` half-life, with the persistence estimated per factor rather than chosen. Worth doing only if the `timing_compare` gains justify it; see `docs/sources.md`.
- [ ] **Multi-scale estimation (sequential Kalman)**: decompose factor returns into slow + medium components by running the existing robust Kalman twice with different timescales.
- [ ] **Multi-scale estimation (block state-space)**: formal joint estimation via expanded state vector [x_slow, x_med].
- [ ] **Multi-scale covariance (wavelets)**: full spectral decomposition via MODWT/Daubechies.
- [ ] **Daily PCA**: run PCA on daily returns (shorter lookback, more adaptive to regime changes).
- [ ] **Factor count sweep**: n_factors=10 is default; sweep 5-15 and measure impact on covariance accuracy and downstream portfolio.
- [ ] **JSE eigenvector shrinkage**: turned off by default. Test with `shrink_all_pcs=True`.
- [x] **Fix Ledoit-Wolf placement**: LW now applies inside each *full* block of F only — never to a diagonal-only block (diagonal by construction) and never across blocks. No spec sets `ledoit_wolf`, so the change is regression-neutral.
- [x] **Non-linear shrinkage** (Ledoit-Wolf 2020 analytical) — `covariance.factor_cov.eig_shrink:
      nonlinear`, applied inside each *full* block of F with the leading eigenvalue kept exactly,
      on the sub-spectrum at `q = (K-1)/(T-1)`. Mutually exclusive with `ledoit_wolf`. **ON by
      default since 2026-09-20**, as one of the four fields of the "simple model"
      (`specs/eig_shrink_compare.yaml`, `specs/simple_model_compare.yaml`): it does exactly
      what it was aimed at per direction — the bottom-10 eigen-directions of F_char go from a bias
      of 1.36 to 1.16 with the top-10, the market factor (0.99 in stress) and the market-hedge
      cancellation untouched — but the portfolio effect is a fifth of linear shrinkage's
      (`LO minvar tradable` bias 1.136 -> 1.113 against 0.997) at a quarter of its factor-level
      cost (`Factor Bias Min` 0.584 -> 0.532 against 0.227). It improves QLIKE on three of four
      rows and moves neither Sharpe nor turnover. See the README, "Shrinking a full block of F".
- [x] **Correlation shrinkage of a full block** — `covariance.factor_cov.corr_shrink: delta`
      pulls each full block's correlation matrix a constant fraction toward the identity with the
      variances untouched (`(1 - d) S + d diag(diag(S))`, PSD for free, `d = 1` a diagonal block).
      The third shrinkage of a full block and the only one that is not about the eigenvalue
      spectrum: it composes with `eig_shrink`, and is mutually exclusive with `ledoit_wolf`, which
      weakens the same correlations by adding a multiple of the identity. **ON by default at
      `0.15` since 2026-09-20.** What it corrects: the named block's correlations are too strong by
      roughly a constant factor in every VIX bucket and both calendar halves — the market-vs-tilt
      hedge correlation minimum-variance holds is predicted at -0.86 and realized at -0.65.
      `scripts/corr_shrink_fit.py` estimates delta from the pairwise regression of realized on
      predicted off-diagonal correlations; `specs/simple_model_compare.yaml` prices it against and
      alongside the calm exponent below. See the README, "The two constant errors of the named
      block".
- [x] **Per-direction correlation shrinkage** — `covariance.factor_cov.corr_eig_shrink:
      "nonlinear"` (with `corr_eig_exempt_leading: true`) applies the same Ledoit-Wolf (2020)
      nonlinear shrinkage to a full block's **correlation** spectrum instead of its covariance one,
      renormalises `R` to the unit diagonal and puts the block's standard deviations back, so every
      variance survives exactly. The per-direction version of `corr_shrink` above, aimed at the one
      thing the simple model leaves behind on tradable minvar: the market-vs-tilt *cross term*
      (predicted cancellation -0.68 against a realized -0.53), which is a near-arbitrage direction
      and therefore a small eigenvalue of `R` rather than of `F`. **Built and scored 2026-09-21 as
      an INSTRUMENT; default `"none"`, not adopted.** Scored on
      `specs/corr_eig_compare.yaml` (four base rows x five settings: default, the instrument on
      top of `d = 0.15`, the instrument instead of it, the instrument without the leading
      exemption, and `d = 0.25` as the uniform alternative). **What it proved.** It works as the
      theory says — `LO minvar tradable` stress bias 1.317 -> 1.250, top decile 1.158 -> 1.115,
      QLIKE 1.521 -> 1.472, MZ slope 1.272 -> 1.155 (toward 1, where `d = 0.25` overshoots to
      0.948), and the lowest `% Out` of the twenty rows (19.6 -> 17.1). It costs *nothing* at the
      factor level (`Factor Bias Min/Median/Max` identical on all twenty rows, since no member of
      this family moves a variance) and adds *no* week-to-week variation to the forecast
      (`std(log pred_var)` 0.755 -> 0.752, mean weekly change unchanged at 0.260). No ratio in any
      of 332 windows leaves `[0.5, 2]` (extremes 1.885 / 0.659) and the per-direction profile is
      nearly constant across windows (std 0.03-0.09) — so it is not fitting window noise.
      **Why it is off.** The gain is confined to a diagnostic row. On the deployed champion it is
      0.019 of QLIKE against 0.007 of Sharpe and 0.7 points of `% Out` — noise — and the alpha
      rows prefer the plain `d = 0.25` if they are to pay for the stress bucket at all. It also
      cannot replace the constant delta (row `C`, `corr_shrink: 0.0`, is worse than the default on
      every metric on every row), and the leading exemption turns out not to be load-bearing
      (row `D` moves everything by less than its own noise). And the value of it is concentrated
      pre-2020: in the 2020+ half tradable minvar was already at 0.954, so the extra lift moves it
      further from 1. See the README, "Per-direction correlation shrinkage".
- [x] **A steeper VIX response below a calm knot** — `covariance.factor_cov.gamma_calm`
      (`gamma_calm_named` / `gamma_calm_industry` / `gamma_calm_pca`, `knot_calm`, `width_calm`)
      mirrors `gamma_tail`, which resolves over the same three block labels: the
      log multiplier gains `-(g_calm - g) wc softplus((x0c - x) / wc)`, so the slope is `g_calm`
      below the calm knot and `g` above it — a concave bend where the tail's is convex, and the
      shape the calm buckets ask for. **Unset on a block is no calm term at all there, and
      reproduces the linear estimator bit for bit.** What it corrects: with the correlation error above fixed, the market factor's
      forecast bias is 0.52 in the calmest quintile of `r` against 0.99 in the stressed one,
      because the equal-weighted 104-week base F carries stress weeks a calm window's `r ** 1.25`
      does not take out. `scripts/vix_gamma_fit.py` reports the fitted calm-side slope per block.
      **ON by default since 2026-09-20 at `gamma_calm_named: 2.5`, over the NAMED block only** —
      `gamma_calm_industry` and `gamma_calm_pca` stay unset, so the sub-industry block and the
      residual PCA block keep one straight line on both sides of the knot.
      `specs/simple_model_compare.yaml` is what priced it.
- [x] **Decide the "simple model" defaults** (`specs/simple_model_compare.yaml`, scored
      2026-09-20; **adopted 2026-09-20**). What the 36 rows said: the pair `corr_shrink` +
      `gamma_calm` is the first setting that takes the alpha rows' calm bucket from 0.77-0.81 up to
      0.91-0.96 while leaving their stress bucket at 0.98-1.01, halves minvar's stress
      under-forecast (1.48 -> 1.13), improves QLIKE on all four rows, and costs no Sharpe (it gains
      0.07-0.10 on the minvar rows). The defaults now are `corr_shrink: 0.15`,
      `gamma_calm_named: 2.5` **on the named block only**, `eig_shrink: nonlinear` and
      `factor_model.pca_variance: debiased`; `ledoit_wolf` stays off and `half_life` stays unset.
      Both unresolved pieces were settled:
      * **the size of delta: 0.15.** The pairwise fit supports 0.10; minvar's own hedge wants
        0.25-0.30 (the cancellation gap -0.80/-0.52 closes to -0.61/-0.53 at 0.25). At 0.25
        minvar's middle buckets over-forecast (0.77-0.93) and the bottom-10 eigen-direction bias
        inverts to 0.75, the failure mode linear LW was rejected for. 0.15 keeps the middle near 1
        and takes about two thirds of the stress gain.
      * **the granularity of the calm exponent: the sub-industries are excluded.**
        `gamma_calm_industry` (new, default `null` = no calm term) and `gamma_calm_pca` (also
        `null`) leave both of those blocks on one straight line, so only the market + sector +
        style block is steepened below `r = 1`. That is the fix for `Factor Bias Median`
        1.226 -> 1.331, which was the sub-industries being pushed further into under-forecast by a
        correction aimed at the market's over-forecast. `gamma_tail_industry` was added at the
        same time for symmetry (nothing is measured on it).
      Every spec under `specs/` except `champions.yaml`, `champions_vix.yaml` and
      `regression_small.yaml`'s `char macro` row now pins the pre-flip values with a header note.
- [ ] **The calm exponent's granularity, one level up.** Per *block* is now reachable
      (`gamma_calm_named` / `gamma_calm_industry` / `gamma_calm_pca`) and the block that needed
      excluding is excluded. What is still coarse is inside the named block: the market column
      alone wants a calm exponent of about 5.0 where the market + sector + style core wants 1.74
      (`scripts/vix_gamma_fit.py`), so a single 2.5 over 18 columns is a compromise between two
      quite different numbers. A market-only exponent is the obvious next unit; the question is
      whether per-factor exponents are a model or a curve fit, and the regime layer below may
      subsume it. **`gamma_calm_market` now exists** (2026-09-21, built alongside `gamma_market`,
      default `null` = the market takes `gamma_calm_named`) — so the unit is reachable and
      nothing has been measured on it. What *has* been measured, on the body exponent rather
      than the calm one, is the entry below.
- [ ] **The named block's BODY exponent in three: `gamma_market` / `gamma_named` /
      `gamma_industry`** (all three built, scored 2026-09-21, all three **off by default** —
      the decision is open). The named block is the market column, the 17 sector and style
      *tilts* and the 38 sub-industry dummies, and `scripts/vix_gamma_fit.py` gives them three
      different bias-calibrated body elasticities: **1.24 / 0.70 / 3.3**. `gamma_market`
      (2026-09-21) split the first off; `specs/split_gamma_compare.yaml` found the mechanism real
      but could not adopt it, because with no `gamma_industry` the tilts' exponent also covered
      the sub-industries and dragged the one *under*-forecast group down with it
      (`Factor Bias Median` 1.227 -> 1.238 / 1.248). `gamma_industry` (2026-09-21) removes that
      coupling — resolved by block *label*, hinges falling back to it rather than to
      `gamma_named`, `null` bit-identical — and `specs/three_gamma_compare.yaml` (four base rows
      x six settings) prices the triple.
      **What it settled.** The sub-industries were essentially the whole factor-level cost and
      none of the portfolio-level gain: holding them at 1.25 takes `Factor Bias Median` back to
      **1.230** (from 1.238 / 1.248) and `Max` to the default's 2.151, while every portfolio
      number moves by less than noise (tradable minvar Sharpe 0.721 both ways, Q5 bucket 1.294
      against 1.293). So `gamma_industry` is the right companion to `gamma_market` and should be
      set with it whenever it is set. **The fitted 3.0 on that block is rejected**: it is a
      *level* error, not a regime one (industry group bias 1.46 / 1.33 / 1.37 / 1.24 / 1.16
      across the VIX quintiles — under-forecast everywhere and *worst where it is calmest*), so
      an exponent overcorrects the stress end into over-forecast (top decile 1.148 -> 0.649) and
      makes the calm end worse (1.457 -> 1.960); `Factor Bias Median` 1.230 -> 1.262.
      **What it did not settle.** The blocking criterion is unchanged, because the
      sub-industries never entered it: the alpha rows' stress bucket is 1.066 / 1.105 under B
      against the gate's 1.05, and only `E` (`gamma_market: 1.5`) brings it back (1.012 / 1.050)
      at the old price in `% Out` (21.4 -> 23.2) and an MZ slope that overshoots below 1 on
      minvar (1.272 -> 0.882). See the README's "The named exponent in three".
      **And what the split leaves behind is one level further in.** The surviving stress excess on
      tradable minvar sits in the named block's own leading eigen-directions — sorted properly,
      because `F_char` is block-diagonal and "the top 10 of `F_char`" is five named directions plus
      a tail of single sub-industry columns the book has no exposure to (0.004 of 5.87 predicted in
      Q5). **Two of the five carry 73% of the stress excess and 86% of the top decile's**, and both
      are nearly pure *sector* directions: one `sector_Energy` (squared share 0.50), one
      `sector_Materials` + `sector_Information Technology`. The market-heavy directions are
      calibrated under `B` (1.01 and 1.11 in Q5) and no style is anywhere near it. It is mostly a
      **regime** error, not a level one — the Materials/IT direction runs
      0.80 / 0.77 / 0.79 / 1.03 / 1.38 / 1.69 across the VIX buckets, a monotone ramp — and under
      `A` the same excess sat on a *different* direction, so the split moved it rather than leaving
      it: 0.85 over seventeen tilt columns is the same "one number for things that are not one
      thing" complaint one level in. The next unit would be **per sector**, and the question to
      answer before building it is whether `Energy` / `Utilities` / `Real Estate` / `Materials`
      heading four of the five directions is a fact about the market or about a 104-week sample
      covariance of eighteen columns. `three_side_gap.py` table E.
- [ ] **The sub-industry block is under-forecast by a constant, and nothing addresses it.**
      Pooled factor bias 1.315 over the run and 1.46 -> 1.16 from the calmest VIX quintile to the
      most stressed — flat enough to be a *level* error and sloped the wrong way for an exponent
      (which is what `specs/three_gamma_compare.yaml` row D showed by trying one). It is the
      largest single factor-level miscalibration left and it is what holds `Factor Bias Median`
      at ~1.23. What it asks for is a **scale** on that block's variances, or a base F that
      estimates them better — 38 diagonal-only columns from 104 weekly observations, many live
      for only part of the calendar (`factor_cov.apply_live_weeks`) — not another curve in r.
- [ ] **`half_life` is a hand-set constant and has never been fitted.** Wherever it appears —
      `factor_cov.half_life` on `ewma`/`ogarch`/`dcc`/`vix` (26 weeks by convention),
      `factor_model.half_life` for recency-weighted PCA — the number was chosen, not estimated.
      Row `G` of `specs/simple_model_compare.yaml` is the only place an EWMA base was priced at all
      and it was rejected (best Sharpe of the nine, worst QLIKE on three of four rows, market
      factor's stress bias 0.99 -> 0.80: it buys the level by making the timing worse). If a
      decaying base is ever wanted, the half-life has to be fitted first, on the same realized
      factor returns `vix_gamma_fit.py` uses.
- [x] **The regime layer: state-conditional variances on the named block** (built 2026-09-20,
      `factor_cov.regime_method`, **off by default**). The next step after the simple model, and a
      different kind of correction from it: both settings adopted above are *constants*, fitted
      because the errors they answer are constants, and this is the part that is not. Built as
      specified — a hysteresis state machine on the VIX ratio, per-factor stress/calm variance
      ratios `rho_k` from the expanding history of weekly factor returns shrunk toward the block's
      pooled ratio, and a normalization that preserves the window's own variance — with the
      **correlations pooled across states and left to `corr_shrink`**, because the pairwise
      evidence says there is nothing regime-like in them and a per-state 18 x 18 correlation from
      124 stress weeks would be far worse. `pipeline/estimation/regime.py`,
      `specs/regime_compare.yaml` (four base rows x seven settings), README.
      **What it proved.** The shape error it was built for is real and the layer closes it:
      `rho_market` is 5.5 against ~2 on the sectors and ~1.4 on the styles, the James-Stein weight
      keeps 97% of that dispersion, and the predicted tilt/market variance ratio in the stress
      quintile goes 0.40 -> 0.25 against a realized 0.22 (ratio bias 0.50 -> 0.89, top decile
      0.59 -> 1.11). **Why it is off.** The level composes wrong. `rho_k` is measured on the raw
      factor returns, so it already contains the response `r ** 1.25` supplies; with the exponent
      left in place the predicted stress market variance is 2.4x what happens (37.1 against 15.5,
      x 1e4) and minimum-variance's stress under-forecast is overshot into an over-forecast, while
      the alpha rows' stress bucket — the one number the simple model got right, 0.98/1.00 — falls
      to 0.77-0.84. Removing the exponent outright (`regime_replace_exponent`) fixes the stress
      level (market factor bias 0.947 / 1.041) and loses the calm hinge with it (Q1 0.564);
      `gamma_named: 0` with the calm hinge kept drops the whole level instead. **Corrected
      2026-09-21** — `rho_k` is now measured net of the exponent; see the entry below for what
      that changed and what it revealed.
- [x] **The regime layer's `rho_k` is measured net of the exponent** (2026-09-21,
      `pipeline/estimation/regime.py::net_of_exponent`; the layer is still **off by default**).
      One change, not a new model: `state_variance_ratios` is fed the factor returns divided by
      the VIX multiplier the exponent applied to that week (`f_tk / exp(phi_k(x_t) / 2)`, the same
      per-block curve — body exponent and both hinges — at each past week's own ratio) rather than
      the raw ones, so the layer measures only the state response the exponent has not already
      taken. It is the behaviour, not an option; `regime_replace_exponent: true` is unchanged,
      because with the exponent zeroed on those blocks `phi_k` is identically zero and nothing is
      netted. `regime_method: "none"` is bit-identical (`scripts/regression.py compare`: PASS,
      0 diff).
      **What it fixed.** The composition error is gone: predicted stress market variance
      37.1 -> 22.1 against a realized 15.5 (x 1e4), market factor bias in the stress quintile
      0.646 -> 0.838, minvar's stress bucket 1.225 -> 1.114 (top decile 1.101 -> 0.996) with no
      overshoot, and `Factor Bias` min / median / max back to the default's exact
      0.566 / 1.226 / 2.014 on every netted variant.
      **What it revealed, and why the layer is still off.** Crediting the exponent with its own
      response removes almost all of the per-factor *dispersion* the raw ratios showed: the named
      block's pooled ratio goes 1.91 -> 1.00 (floored), and 15 of its 18 columns floor at
      `rho_k = 1` because `r ** 1.25` with the calm hinge already supplies more than their whole
      raw ratio. What survives is the market (5.48 -> 1.53) and two sectors, so the layer is a
      market correction rather than an 18-factor model. It buys, at best (`vix_soft`), pooled vol
      bias 1.011 -> 1.001 and QLIKE 1.487 -> 1.455 on tradable minvar for 0.006 of Sharpe, half a
      point of turnover, an MZ slope of 1.256 -> 0.774, and an alpha stress bucket of 0.946 against
      the simple model's 0.982; only `threshold: 1.6` keeps both alpha rows inside 0.95-1.05 and it
      improves almost nothing. `specs/regime_compare.yaml`, `vix_regime_regime.py`,
      `regime_side_gap.py`, `regime_state_summary.py`, README.
- [ ] **Is the VIX exponent the state layer?** The netted ratios say the two are very nearly one
      response: once `r ** 1.25` (with the calm hinge) is credited, 15 of 18 named columns have no
      state response left to measure. Two readings are worth testing and neither is another
      threshold. (a) **Fit the exponent and the state together** rather than one after the other —
      `gamma_named` was fitted on raw factor returns, so it too may be carrying some of the state;
      the joint fit is a two-piece response in `r` whose breakpoint is the state, and
      `scripts/vix_gamma_fit.py` already has the machinery. (b) **Put the state somewhere nothing
      has been credited yet**: on the *correlations* (the 2026-09-20 evidence says the correlation
      error is a level error in every bucket, so this is a real test rather than a re-fit) or on
      `D`, where the VIX never acts at all. The MZ slope is the number to watch: every variant of
      the variance layer, raw or netted, cuts it roughly in half, which says the week-to-week
      variation it adds is not variation the realized variance rewards.

#### Idiosyncratic variance (D_t)

- [x] **Specific-risk shrinkage (USE4)**: `covariance.idiosyncratic.shrink: group` shrinks each
      name's specific volatility toward its sector x volatility-tercile mean with weight
      `v = 1/(1 + q |sigma - sigma_bar|/Delta)`. Built as an **option**; the default stays
      `shrink: none`. See the README's "Specific-risk shrinkage", `specs/dshrink_compare.yaml` and
      `scripts/stock_bias_deciles.py`.
- [ ] **Decide the D-shrinkage default**: whether `shrink: group` (and at which `q`, with or without
      `calibration: {method: vra, mode: blocks}` behind it) should become the default, or stay an
      option. Owner's call; see the Completed entry for what the comparison measured.
- [x] **Decide `factor_model.pca_variance`** (built 2026-09-20; **`debiased` by default since
      2026-09-20**, as one of the four fields of the "simple model"). Block D of
      `scripts/residual_structure.py` says the residual side of Sigma is calibrated in *total* and
      split wrong: the week after each window realises `u^2/D` of 1.22 (minvar) / 1.84 (alpha),
      `(Lg)^2/F_pca` of 0.42 on both, and `e^2/(D + F_pca)` of 1.06 / 1.25. `F_pca` is the top-k
      eigenvalues of `E'E/T` from the window `L` was chosen on, and per direction the next week
      realises 0.58 / 0.43 / 0.37 / 0.37 / 0.36 of them; there is no spectral gap for k to sit in.
      `pca_variance: debiased` replaces them with the spiked-covariance (BBP + Paul) estimate of
      what a *sample* eigenvector is worth out of sample — in the direction's own noise level, not
      a flat `sigma^2`, since the residual panel is heteroskedastic by two orders of magnitude —
      and hands the difference back to D per name so each name's total residual variance is
      unchanged. `n_factors: 0` is the same reallocation taken all the way. Comparison:
      `specs/d_split_compare.yaml`; re-measure block D with
      `scripts/residual_structure.py --pca-variance debiased` / `--n-factors 0`.
      **What it measured**: `debiased` puts both halves within a few percent of the 0.455 chi^2_1
      median on both books (minvar `u^2/D` median 0.545 -> 0.482 and `(Lg)^2/F_pca` 0.135 ->
      0.490; alpha 0.629 -> 0.518 and 0.150 -> 0.410), takes D's `bias^2` from 1.22 -> 1.08
      (minvar) and 1.84 -> 1.43 (alpha), and is the best of the five settings on `QLIKE` for both
      minvar rows (1.607 -> 1.549 tradable, 1.953 -> 1.898 unconstrained). `k0` over-corrects
      (minvar median 0.379, alpha worse on everything) and `scale_shrink` does nothing at all.
      The one thing against it: on the `bias^2` reading it overshoots the PCA block (0.42 -> 1.6),
      because directions 3-5 sit at or below the BBP phase transition and the single-spike
      asymptotics collapse a sub-threshold direction to `sigma^2` where out of sample it still
      carries ~2.5x that. Owner's call; the refinement, if it is wanted, is a
      Donoho-Gavish-Johnstone loss-optimal shrinker or a floor on the sub-threshold branch.
- [ ] **D's level is short across the whole cross-section, worst where minvar looks.** Per name,
      `u^2/D` has a median of 0.596 against the 0.455 a calibrated forecast gives, and by
      within-window decile of predicted D the bias runs 2.81 (lowest decile) to 1.37 (highest) —
      the winner's curse the D-shrinkage entry above is for, measured directly rather than
      inferred. Not the daily -> weekly scale: `scale_shrink` 0.0 / 1.0 are priced in
      `specs/d_split_compare.yaml`, and the names whose *own* measured ratio came out low are the
      under-forecast ones, which argues for shrinking harder toward the median rather than for a
      different level.
- [ ] **The alpha book's extra D shortfall is mostly concentration, not name selection** — noted
      for champion re-selection, not fixed in the risk model. Names `GE 1.25 RA3` holds and
      `LO minvar tradable` does not carry a 2.17 `bias^2` against 1.89 for minvar-only names, and
      its shorts 2.14: real but small. The portfolio-level gap (1.84 vs 1.22) is larger because
      the alpha book holds 82 names against minvar's 282 and the statistic is a mean of one-week
      squared ratios, which its tail dominates.
- [ ] **Residual correlation**: shrinkage cannot touch it — a diagonal D cannot represent it at all.
      `residual: poet` is the existing answer; the per-stock decile tables say how much of the
      minvar gap is left after D is fixed. **Named columns now reach most of it** — see the next
      entry.
- [x] **The sub-industry block and `rate_beta` are the defaults.** Decided and flipped
      2026-09-19 ("it is also important for risk so im inclined to include both").
      `FactorModelSpec.industries` is now `true` and `styles` defaults to all five, so the default
      risk model is K_char = 1 + 12 sectors + 5 styles + 38 sub-industries = **56** (+ 5 residual
      PCs). `factor_cov.industry_cov` stays `diagonal`. Every historical comparison under `specs/`
      pins the old column set explicitly (`industries: false`, the four styles);
      `champions.yaml`, `champions_vix.yaml` and `regression_small.yaml`'s `char macro` row follow
      the default, and `champions.yaml` now reproduces `industry_compare.yaml`'s `ind+rate` rows.
      The block adds 38 GICS sub-industry dummies nested inside the sectors (a sum-to-zero
      restriction per sector) in their own diagonal-only block of F, and `rate_beta` is a 52-week
      beta on the weekly change in the 10-year yield. What the decision rests on:
      * `scripts/residual_clusters.py --stage1-only`: sub-industries with median within-group
        z > 2 fall **33/38 -> 5/38** (z > 3: 30 -> 3), flagged baskets **41/95 -> 10/95**, and the
        ratio `w' Cov(e) w / w' diag(Cov(e)) w` on the *deployed* weights falls from **1.204 to
        1.062 to 1.009** (tradable minvar) and **1.893 to 1.796 to 1.692** (the alpha book) across
        default / industries / industries + rate_beta. 1.0 is a diagonal residual.
      * `scripts/residual_structure.py --industries`: mean |residual corr| 0.0973 -> 0.0953 ->
        0.0949 against a 0.0786 noise floor, and `resid_full / pred_diag` 1.40 -> 1.28 -> 1.22
        (minvar) and 2.61 -> 2.45 -> 2.35 (alpha). `garch_D/pred_diag` moves 0.914 -> 0.978, i.e.
        D stops being asked to carry structure it cannot represent.
      * The **portfolio** numbers barely move (`specs/industry_compare.yaml`, re-run 2026-09-19
        after the dead-week variance fix below, so the `ind` columns are not the old ones). Sharpe,
        as default / **rate alone** / industries / industries + rate_beta:

        | Row | default | rate | ind | ind+rate |
        | --- | --- | --- | --- | --- |
        | `GE 1.25 RA3` (deployed) | 0.755 | **0.779** | 0.749 | 0.769 |
        | `GE 1.25 RA2` | 0.770 | **0.784** | 0.766 | 0.781 |
        | `GE 1.5 RA3` | 0.794 | 0.796 | 0.787 | **0.800** |
        | `LO minvar tradable` | 0.719 | 0.691 | **0.724** | 0.697 |
        | `LS minvar unconstrained` | 0.828 | 0.827 | 0.849 | **0.850** |

        `industry_cov: full` (the whole 56 x 56 from 104 weeks) is no better than `diagonal`
        anywhere (`GE 1.25 RA3` 0.750, `LO minvar tradable` 0.708) and keeps the factor-bias
        artefact its own block would have removed.
      * **`rate_beta` alone carries the mean-variance gain, and the industry block subtracts from
        it there** (measured 2026-09-19, the `... rate` rows). One column against 38: on the two
        `GE 1.25` rows `rate` beats every other variant including `ind+rate`, and on `GE 1.5 RA3`
        it is a wash. The sign flips on the *minvar* rows, where the signal is gone and only the
        risk model is left: `rate` alone costs tradable minvar 0.028 Sharpe and the industry block
        is what helps (`LS minvar unconstrained` 0.828 -> 0.849). Residual structure splits the
        same way — `rate` alone gets most of the way to `ind` on the residual
        (`scripts/residual_structure.py --styles beta,momentum,reversal,volatility,rate_beta`:
        mean |residual corr| 0.0973 -> 0.0963 -> 0.0953 -> 0.0949; minvar `resid_full/pred_diag`
        1.401 -> 1.292 -> 1.276 -> 1.217; alpha 2.613 -> 2.492 -> 2.451 -> 2.354) — but it leaves
        `garch_D/pred_diag` at 0.911 where the block moves it to 0.978, i.e. one column tightens
        the residual without relieving D of structure it cannot represent. VIX-regime calibration
        is indistinguishable across all four (`vix_regime_rate.py`: top-decile bias 0.991 / 0.982 /
        0.988 / 0.979 on `GE 1.5 RA2`, 1.338 / 1.336 / 1.342 / 1.337 on `LO minvar`), so neither
        option changes *where* the forecast is calibrated.
      So: a clearly better-specified residual, a flat-to-slightly-better book, and **almost no
      steady-state cost** — with the panel cache warm, 48.9s -> 52.1s on the mean-variance rows and
      42.0s -> 45.3s on tradable minvar (~7%), against a one-off ~30s per configuration to build
      the wider per-date panels. `rate_beta` costs one column and no classification at all.
      **Re-measured after the flip** (2026-09-19, `specs/champions.yaml` re-run and
      `scripts/residual_structure.py` with no flags, so the weights are now the `ind+rate`
      book's rather than the old one's): K_char 56, K 61, minvar `resid_full/pred_diag_e`
      median **1.002**, `garch_D/pred_diag` **0.967**, `Factor Bias Max` **2.014**, and
      `GE 1.25 RA3` Sharpe **0.769** — the `ind+rate` row of `industry_compare.yaml`, line for
      line.

      **Why both rather than the better-scoring one.** On Sharpe alone `rate` alone is the best
      mean-variance row and `ind` alone the best minvar row, and `ind+rate` is the best row only on
      `GE 1.5 RA3` — the portfolio numbers do not pick a winner (±0.02 Sharpe on the MV rows,
      −0.03 on tradable minvar for `rate_beta`). The decision was made on the *risk model*: both
      columns are structure the residual demonstrably contains, a better-specified `Sigma` is worth
      having whatever the book does with it, and the two repair different halves — `rate_beta`
      tightens the residual, the block relieves D of structure a diagonal cannot represent
      (`garch_D/pred_diag` 0.911 with `rate` alone, 0.978 with both). The remaining caveat is
      survivorship, which now has its own entry below.
- [ ] **Point-in-time GICS classification** (opened 2026-09-19 with the sub-industry default).
      `constituents` carries *today's* sector and sub-industry for every ticker, so a name that has
      been reclassified is filed under its current box for its whole history and a name that has
      left the index is filed under `Unknown` with no sub-industry at all. Point-in-time
      *membership* is already right (`hist_constituents` decides who is in each date's
      cross-section); only the classification is current. This was acceptable with 12 sector boxes
      and is sharper with 38 sub-industry ones, which are smaller and more reclassifiable — so the
      block's measured gains should be read as a better-calibrated `Sigma` rather than as a
      statement about history. `rate_beta` carries none of this: it reads no classification.
      The fix is a dated ticker -> (sector, sub-industry) map, which is a vendor product this
      project does not have.

      **Partially addressed 2026-09-20 by the SIC fallback.** The half of the problem that is
      cheap to fix is the `Unknown` bucket — not "a name is filed under the wrong box" but "a name
      has no box at all". On the clean universe **175 of 672 names** are in it (the TODO said 154
      before the universe last grew), and they carry a mean **12.2%** of each weekly
      cross-section from 2012 on — 20% at the start of the sample, 1% at the end, which is the
      shape survivorship always has. `factor_model.sector_fallback: sic` gives each of them the
      sector its SEC filer SIC code maps to
      (`characteristics.apply_sector_fallback`, `fundamentals.SIC_SECTOR_RANGES`), leaving it
      without a sub-industry. Unlike today's GICS label, a SIC code is fixed at registration and
      so cannot encode anything that happened after the date it is used at — it is genuinely
      point-in-time, just coarse. What it does **not** fix: a name still *in* the index that has
      been reclassified since, which is the other half and still needs the dated map.
      Off by default; priced in `specs/fundamentals_compare.yaml`, where it **splits the rows**:
      it is the best of the six settings on both mean-variance rows (`GE 1.25 RA3` Sharpe
      0.759 -> 0.783, `GE 1.5 RA2` 0.815 -> 0.819) and the worst on both minimum-variance ones
      (`LS minvar unconstrained` 0.953 -> 0.703 with `% Out [0.8,1.25]` 26.4 -> 39.4,
      `LO minvar tradable` 0.738 -> 0.703). Which is the expected shape for a coarse
      classification: the alpha book gains from the `Unknown` dummy no longer absorbing a fifth of
      the cross-section, and an unconstrained minvar book — which optimises directly against the
      sector structure — loses from a name being confidently put in the wrong sector. **The minvar
      damage is the open question**: whether it is a handful of specific mis-mappings (the SIC
      table is 60-odd auditable ranges) or the honest cost of any coarse sector for a delisted
      name. Until that is answered the default stays `none`.
- [x] **Sub-industry factors that switch on and off have a mis-scaled variance.** Fixed
      2026-09-19. A sub-industry below `industry_min_members` at a date had an all-zero column and
      a factor return of exactly 0 there, and the window's sample variance was taken over that
      padded series — roughly `T_live / T` of the real variance, and meaningless for a column dead
      at the window end. `Factor Bias Max` in `risk_metrics.parquet` was 15.3
      (`ind_Building_Products`) against 1.12 with the block off. Three parts, all in the README's
      "Dead weeks, and the variance around them":
      * `FactorFit.factor_live`, a boolean (T, K) mask of which weeks each column existed in,
        derived from the per-date panels' own `characteristic_panel.live_columns` (so the on-disk
        panel cache keeps its version). `None` for a model whose columns are fixed, and
        `FactorFit.live_block(sl)` returns `None` for a block with no dead week — which is what
        makes the whole thing a bit-for-bit no-op off the industry path.
      * `factor_cov.apply_live_weeks` re-estimates each **diagonal-only** block's variances over
        each column's live weeks (`live_variances`), on the EWMA path with the window's weights
        restricted to those weeks and renormalized. `sample`, `ewma` and `vix` all do it;
        `ogarch`/`dcc` read variances off daily GARCH fits and got the same repair on the daily
        calendar a day later (`apply_live_days`, the next entry).
        A **full** block is left alone on purpose (pairwise-complete covariances need not be PSD),
        which is why `industry_cov: full` still shows `Factor Bias Max` 21.6 — one more argument
        for the `diagonal` default.
      * The live count turned out to be sharply **bimodal** (~30% of (window, column) pairs dead in
        all 104 weeks, most of the rest live in all 104), and the few in between were the real
        damage: a column live in *one* week gets a variance of ~1e-8 against a block median of
        ~1e-4. Below `factor_cov.MIN_LIVE_WEEKS` (26) a column now takes the **median of the
        block's estimable variances**.
      Plus `backtest.risk_diagnostics_row` writing NaN for both `pred_var_factor_k` and
      `realized_var_factor_k` on a factor dead at the window end (`CovEstimate.factor_live`), so
      the per-factor bias is not a ratio of two artefacts. Result: `Factor Bias Max` 15.3 -> **2.02**
      (median 1.20, min 0.59) on the sub-industry rows, portfolio bias unmoved (0.913 -> 0.917 on
      `GE 1.25 RA3`), regression gate 0 diff. Tests in `tests/test_characteristics.py`
      (`TestLiveMask`, `TestLiveVariances`, `TestDeadFactorDiagnostics`).
- [x] **The same artefact on `ogarch`/`dcc`, which the weekly repair did not reach.** Fixed
      2026-09-20. Every `ogarch`/`dcc` row of `specs/corr_dynamic.yaml` carried `Factor Bias Max`
      **327** against 2.01 for `sample`/`vix`. Root cause: the dead columns' *daily* factor returns
      are exact structural zeros — `compute_panel` writes `f_daily[:, kept]` and a column below
      `industry_min_members` is not in `kept` — so a column dead through a window was 502 exact
      zeros, its GJR-GARCH forecast came back at the `_ensure_psd` floor of 1e-8, and the
      diagnostics scored a real squared factor return (1.6e-3) against it on the few weeks the
      column came back alive. A column live in *part* of the window was diluted the same way
      the weekly one was: measured, 0.44x the live-days fit on a half-live column.
      * `FactorFit.live_days(daily_index)` — the weekly mask on the daily calendar, under the same
        day -> week map `daily_factor_returns` uses (first weekly date at or after the day, clipped).
        `None` for a model with no mask *and* for one with no dead week, which is what keeps every
        PCA-family model bit-identical.
      * `fit_factor_garch(..., live)` fits column k on `daily_factors[live[:, k]]`. Below
        `factor_cov.MIN_LIVE_DAYS` (130 = `MIN_LIVE_WEEKS` x 5) no fit is attempted and the column
        is marked `skipped` rather than `failed`, so it does not trip the "GARCH fit failed"
        warning.
      * `factor_cov.apply_live_days` pools each **diagonal-only** block's unusable columns —
        too short, failed, or dead at the window end (`live_now`) — to the block median, exactly as
        `live_variances` does weekly. Full blocks left alone, same argument as before.
      * **DCC was worse off than `ogarch` and silently so**: an all-zero column gives `np.corrcoef`
        a NaN row of `Qbar`, every log-likelihood evaluates to `-inf`, L-BFGS-B stops after 3
        function evaluations *reporting success*, and `(a, b)` is the literal `(0.02, 0.95)` seed.
        The recursion now runs **inside each full block** on the usable columns only — the
        diagonal-only blocks' correlations are discarded by `_apply_blocks` anyway, so they only
        distorted `(a, b)`. Measured on a 2020 window: `(0.020, 0.950)`, nfev 3, loglike `-inf`
        before; `(0.023, 0.886)`, nfev 39, loglike -1910 after.
      * Cache: `FACTOR_GARCH_VERSION` (2) and a digest of the live mask are now in
        `OGarchFactorCov._cache_key`, so `output/cache/factor_garch` entries written before this
        are recomputed.
      Result (`specs/corr_garch_fixed.yaml`, the `ogarch`/`dcc` rows of `corr_dynamic` rerun):
      `Factor Bias Max` **327.2 -> 3.21** on every GARCH row, median 1.478 -> 1.447 (the 3.21 is
      `ind_Communications_Equipment` on **n = 3** steps, now the pooled block median rather than
      1e-8; `Log Var Ratio` 11.37 -> 2.11). Portfolio calibration barely moves — the sub-industry
      variances carry almost no weight in `w'BFB'w` — `LO minvar dcc` Vol Bias 1.819 -> 1.798,
      QLIKE 3.523 -> 3.395; `LO minvar ogarch` unchanged at 2.154. Sharpe: `LO minvar dcc`
      0.777 -> 0.757, `GE 1.25 RA3 dcc` 0.759 -> 0.766, `GE 1.5 RA2 dcc` 0.798 -> 0.805, `ogarch`
      rows unchanged to 0.001. `dcc` rows cost 2.5x the runtime now that the optimiser actually
      runs (61s -> 155s). Regression gate 0 diff (no regression row uses `ogarch`/`dcc`). Tests:
      `TestLiveDays`, `TestLiveDayGarchVariances`, `TestLiveDayDccCorrelations` in
      `tests/test_characteristics.py`, plus the unmasked-path and per-block-DCC tests in
      `tests/test_estimation.py::TestFactorGarchCov`.
- [ ] **Tradable `LO minvar`'s tail under-forecast is a D / cross-term problem, not an F exponent**:
      at the new `factor_cov` default (`gamma_named: 1.25`, `gamma_pca: 0.75`) the top-VIX-decile
      forecast bias lands at ~1.00 on the alpha rows but stays at 1.34 on `LO minvar`. That row is
      the one whose predicted variance is *not* dominated by `B F B'` — minvar spends its freedom
      getting the factor exposure small, so D and the cross terms are most of what is left, and no
      exponent on F can reach them. Next: bucket `LO minvar`'s residual variance by the VIX ratio
      the way `scripts/vix_gamma_fit.py` buckets the factor variances, and see whether D wants a
      VIX response of its own (which the estimator deliberately does not have today).

### Factor count / selection (K=10 is likely too many)

- [x] **Marchenko-Pastur test**: compare sample eigenvalues against MP upper bound. Only retain eigenvalues exceeding lambda+. → *`covariance: { frame: { enabled: true, rank: mp } }` — the finished factor block is presented as `Q Lambda Q' + D` and every frame direction below `mean(D) (1 + sqrt(N/T))^2 * mp_scale` is folded into D, so K is chosen per window and `trace(Sigma)` is preserved. Off by default; see the README's "k-frame presentation" and `specs/frame_compare.yaml`.*
- [ ] **Tracy-Widom test**: more refined per-eigenvalue significance test.
- [ ] **Eigenvalue stability across windows**: measure loadings correlation between adjacent rolling windows.
- [ ] **Per-factor IC**: compute IC for each factor individually. Drop factors with IC indistinguishable from zero.
- [x] **Adaptive K**: let K vary per window based on MP or Tracy-Widom. → *`frame.rank: mp` does it on the frame rather than on the named factors, so nothing downstream has to know which factor was dropped: B is Q, `K_primary` is the active count, and the CVXPY problem cache simply keys a new (N, k). Still incompatible with the exposure Kalman for the reason noted — the filter's state dimension is fixed — so pair it with `exposure: raw`.*
- [x] **Run MP diagnostic first**: log MP-implied K per window across full backtest to see variability. → *`meta["frame"]` carries `n_active`, `mp_edge` and the dropped eigenvalues per window, and the count is visible per step as the number of non-NaN `pred_dir_j` columns in `risk_diagnostics.parquet`.*

### Return estimation (mu)

- [ ] **Robust Kalman tuning**: sweep `df`, `q_scale`, `a_diag` on IC metric rather than portfolio Sharpe
- [ ] **Kalman burn-in sensitivity**: 26 vs 52 vs 78 weeks
- [ ] **Ensemble mu**: weighted average of multiple return estimators (e.g., 0.5*robust_kalman + 0.5*dual_kalman)
- [ ] **Cross-sectional normalization**: z-score mu across assets before feeding to optimizer
- [ ] **Macro-conditioned mu**: condition return estimates on macro regime (VIX level, yield curve slope, credit spreads) → *See Part C above.*
- [ ] **Adaptive filter tuning**: sweep alpha (0.95-0.99) and cov_correction_scale; current best is alpha=0.98, cov_correction_scale=3.0
- [x] **L1 adaptive (macro state predictor)**: true L1-style controller using FRED macro data as observable plant state, diagonal AR(1) reference model, Lasso-regularized Phi mapping. Champion: Sharpe 0.937, DD -38.36% (plain Lasso 0.01, alpha=0.95, RA=18).

### Controller abstraction (return + covariance feedback)

- [x] **Named correction fields**: the meta-dict channel is gone. `ReturnEstimate` now carries
  `F_correction`, `D_correction`, `Sigma_correction` and `ra_multiplier` as declared fields, `meta`
  is diagnostics only, and `pipeline/backtest.py::apply_cov_corrections` applies them in the loop.
  Both controllers share `pipeline/returns/adaptive_channels.py::AdaptiveChannels`. The *other*
  direction is decoupled too since the alpha-basis rework — see the Completed entry.

The remaining coupling is conceptual, not structural: a return estimator still has to know covariance
semantics to emit an F/D correction at all.

- [ ] **Controller ABC**: new abstraction that wraps both covariance and return estimation, returning a unified `ControlOutput(mu, B, F, D_diag)`. The backtest loop would call `controller.step()` instead of separate estimator calls. This cleanly supports any feedback between return and covariance estimation in one object rather than as corrections passed between two.
- [ ] **Migrate adaptive_filter**: reimplement as a Controller once the abstraction exists, replacing the correction-field path in backtest.py.
- [ ] **Model-predictive control (MPC)**: multi-step lookahead controller that jointly optimizes current weights and anticipated future rebalances. Natural fit for the Controller interface.

#### Calibration of the finished Sigma

- [x] **Volatility regime adjustment**: `covariance: { calibration: { method: vra } }` — see the
      Completed entry.
- [ ] **Model switching**: pick the covariance model per step (or blend two) on the rolling
      calibration rather than rescaling one model's output. VRA corrects the *level*; a model whose
      Mincer-Zarnowitz slope is 0.3-0.5 is wrong about the *timing*, and no scalar fixes that.

### New covariance estimators

- [x] **Shrunk sample covariance**: implemented in Tutorial notebook as demo.
- [x] **Structural factor model**: named/economic factors loaded externally. → *`covariance: { method: characteristic }` — market + GICS sector dummies + beta/momentum/reversal/volatility styles, factor returns by constrained weighted cross-sectional regression. See the README's "characteristic (small Barra) model" and `pipeline/estimation/characteristics.py`; compared against the default in `specs/characteristic_compare.yaml`.*
- [x] **Hybrid factor model**: structural factors + PCA on residuals. → *Two of them: `hybrid_fwl` (ETF block) and `characteristic` (known characteristic block), both `Sigma = X F_x X' + L F_pca L' + D` with the blocks orthogonal by construction.*

#### Exposure timing (the cross-sectional regression's look-ahead)

- [x] **`factor_model.exposure_timing`** (built 2026-09-21, **default `lagged` the same day**).
      The weekly cross-sectional regression fitted `r_t = X_t f_t + e_t`,
      exposures computed *at* t. `reversal` at t is the cumulative return of weeks t-3..t, so the
      response was inside its own regressor, and `volatility` / `beta` / `rate_beta` each carried
      week t as one of their 26 or 52 observations. Standard practice (Barra USE4, Fama-MacBeth) is
      `r_t` on `X_{t-1}`.

      **What it cost, measured** (663 weekly dates; `specs/exposure_timing_compare.yaml`,
      `scripts/residual_structure.py --exposure-timing`): `reversal`'s factor return was
      **+75.0%/yr at t = 56.3** and is **-1.7%/yr at t = -1.95** lagged; its factor variance was
      2.3x too big and its correlation with the market moved by -0.37; the weekly residual panel
      `E` — what the residual PCA and every residual diagnostic run on, and through the summed
      daily path what `D` is calibrated to — was **1.47x too small**; the cross-sectional R^2 was
      0.60 against an honest 0.44.

      **What lagging buys on the risk model** (four champion rows, full walk-forward):
      `Factor Bias` min/median/max **0.56 / 1.23 / 2.15 -> 0.81 / 1.03 / 1.72**; `LO minvar
      tradable`'s predicted vs realized vol **11.39 vs 12.80 -> 12.60 vs 12.45**; and the tail
      under-forecast the VIX exponents were introduced to chase — top-VIX-decile bias **1.16 ->
      1.00** on that row — closes. It was the contaminated residual, not "a D / cross-term
      problem" as `specs/champions_vix.yaml` guessed. Portfolio side: `LO minvar tradable` Sharpe
      0.733 -> 0.790, the mean-variance rows +0.00 to +0.01 Sharpe and +0.02 IR.

      **What it costs**: every VIX bucket moves down together, so the calm and middle ones go from
      slightly-under to over-forecast (`Q4` 0.78 -> 0.74), `% Out [0.8, 1.25]` on the long-only row
      19.6% -> 24.3%, and its QLIKE 1.52 -> 1.57. That is what a level correction looks like when
      the level was wrong in one direction; the residue is a *shape* question for the VIX
      exponents, which were fitted against the contaminated factor returns.

      **The refit** (2026-09-21, after the flip). Every fitted constant was re-measured under
      `lagged` on a fresh champions run, with the criterion each was originally set by, and
      **all of them are kept** — see the README's *post-timing-fix refit*. Five are kept and
      flagged because the new estimate does not hold across the two calendar halves
      (`gamma_named` `g*` 0.95 pooled but 1.09/0.77; `gamma_pca` -0.44 and 0.15/-1.59;
      `gamma_calm_named` 0.745 and 1.31/0.39; `corr_shrink` `delta_hat` **changes sign** to -0.106
      and the three portfolio readings the 0.15 compromise was struck between now point at 0.15,
      0.10 and 0.00; `n_factors` never had a criterion). Two are kept on evidence that got
      *stronger*: `pca_variance: debiased` (block D `Lg^2/F_pca` 0.72/0.80 against `sample`'s
      0.29/0.34) and `industries: true` (34 of 38 sub-industries significant with the block off,
      against 30 of 38 measured on the contaminated residual). `scale_shrink: 0.5` needed no
      change because its shrink target is the window's own panel median, which re-measured itself:
      the empirical daily->weekly ratio moved 2.42 -> 3.61 and `D`'s level rose ~1.49x on its own.

      **What the refit changed is the diagnosis, in one case its sign.** Tradable minvar's stress
      gap goes **+2.89 -> -1.84** (Q5) and **+4.27 -> -4.24** (top decile): the book the whole
      2026-09-20 apparatus was built to stop under-forecasting is now over-forecast. The
      hedge-cancellation error `corr_shrink` was adopted for closes on the timing fix alone
      (predicted/realized -0.681/-0.533 -> **-0.593/-0.607**), because the *realized* tilt leg was
      understated; the leg-size finding reverses with it. The eigen-rank gradient is unchanged
      (bottom-10/top-10 0.861/1.022 -> 0.851/0.980).

      **Done, same day** (`specs/exponent_refit_1.yaml` + `specs/exponent_refit_2.yaml`, 60 rows
      over four base rows, every table split at 2020-01-01; README *post-timing-fix exponent
      refit*). The item asked for the exponents to be scored as a *family* rather than one field at
      a time, because the calm hinge is a steepening **relative to the body** and the two cannot be
      read separately. **Every default in the family is kept**, and the reason is no longer the
      half-disagreement but a mechanism.

      Stage 1, body x calm: every lower `gamma_named` improves `Vol Bias` and `% Out` monotonically
      and buys all of it by under-forecasting the tail. On `GE 1.25 RA3` the stress quintile / top
      decile go **1.046 / 0.990** at the default, 1.130 / 1.102 at the fitted 0.95 and
      1.195 / 1.192 at 0.75, while `% Out` goes 24.3 -> 8.6 -> 2.5 and Sharpe moves 0.798 -> 0.793
      -> 0.793. The default is the only setting with both alpha rows' readings inside [0.95, 1.05]
      and has the best stress-bucket QLIKE of the seven on all four rows. Weakening the calm hinge
      (off, or 1.5) takes the calm bucket 0.879 -> 0.702 / 0.763 and is worse everywhere else too.

      **Why one number cannot come down: the fit reads three.** Split into the groups the estimator
      can address, the body `g*` is market **1.221**, tilts **0.921**, sub-industries **0.969**,
      residual PCA **-0.443**; `vix_gamma_fit` pools the named block *excluding* the market column,
      so the 0.95 is an average over groups that want different things. The market leg is the
      largest gross piece of a minimum-variance book and is already under-forecast in stress at
      1.25 (its own bias **1.188**, 1.396 H1 / 1.019 H2), and 0.95 takes it to 1.287. The residual
      error after the timing fix is not the slope — it is that there is **one** slope.

      Stage 2, the layers at the default: `gamma_market: 1.55`, `gamma_industry: 0.97`,
      `regime_method: vix_soft` and a convex named tail (`gamma_tail_named: 1.55`) **all stay off**,
      and all fail the same way — each improves the first half's tail and overshoots the second's
      (champion top decile 1.054 -> 0.980 in H1 and 0.894 -> 0.801 in H2 under `gamma_market`,
      1.040 -> 0.787 under `vix_soft`), because the halves want opposite corrections. `% Out` rises
      on all four rows under `gamma_market`. `gamma_industry: 0.97` is a clean null (`Vol Bias` and
      `% Out` unchanged, stress bucket 1.046 -> 1.047). Note that `gamma_tail: 1.25` — the scalar as
      it is usually written — is the estimator *bit for bit* on the named block at this body
      exponent and only bends the residual PCA one.

      **`corr_shrink` is the one field whose criterion came apart**, and it is kept at 0.15 and
      flagged: four readings now point at four values — the pairwise regression at `delta <= 0`
      (`delta_hat` -0.106 pooled, re-confirmed on the fixed model), the portfolio level at 0.0
      (minvar `Vol Bias` 0.918 -> 1.001, QLIKE 1.571 -> 1.498), the eigen-rank gradient at 0.10
      (0.15 now reads **0.822 / 0.836** by half against the 0.85 guard, where it read 0.851 before
      the flip), and the hedge cancellation — the error it exists to correct — at 0.15, whose
      |pred - real| is smallest on **both** halves (0.013 / 0.025 against 0.013 / 0.055 at 0.10).
      One thing did settle: **the leg-size question is closed**, predicted tilt/market leg ratio
      0.334 against a realized 0.335, the two legs' biases 0.872 and 0.873.

      **Next**, and it is not a knob: both residual errors are *shape* errors of a diagonal
      rescaling — three groups with one elasticity, and two halves wanting opposite tail
      corrections. A model that can hold the market column, the tilts and the sub-industries at
      different elasticities *and* be flat in the tail across the halves is the unit; the regime
      layer was built for the first half of that and its own both-halves failure above says it does
      not yet deliver the second.

      **The flip** (2026-09-21). `FactorModelSpec.exposure_timing` defaults to `lagged` and
      `CharacteristicFactorModel` with it. `lagged_styles` is **removed** — not deprecated: it
      landed consistently ~20% of the way back toward the contemporaneous fit, because its weights
      and its cross-section still saw week t, so it was a residue of the bug rather than a third
      convention, and keeping it would have left a partly-contaminated fit reachable from a spec
      field. `specs/exposure_timing_compare.yaml` keeps the two-way comparison with both sides
      pinned; 29 historical comparison specs pin `contemporaneous` with a header note;
      `champions.yaml`, `champions_vix.yaml`, `regression_small.yaml`'s `char macro` row and
      `alpha_stageA.yaml` follow the new default, and `specs/alpha_stageA_lagged.yaml` is deleted
      because re-running `alpha_stageA.yaml` now *is* that rerun, over all 26 rows rather than 10.

#### Characteristic model, v2

The v1 factors are the ones price history alone can produce. The rest need data the pipeline does
not keep yet.

- [~] **Fundamental styles from EDGAR**: the data slice and the first two styles landed
      2026-09-20; earnings yield, leverage and growth have not.

      **Done.** `pipeline/data/fundamentals.py` pulls SEC EDGAR's three keyless endpoints into
      `output/data/fundamentals.parquet` (long: `ticker`, `filed`, `shares`, `book_equity`, `sic`)
      for the *superset* of current and historical constituents, keyed by **filing** date rather
      than period end, cached gzipped under `output/cache/edgar/`, hardened like `macro.py`
      (retries, status checks, health report, cache fallback), and behind `data.fundamentals`
      (default true) and the `SEC_USER_AGENT` contact string SEC requires. On top of it:
      `size` = log market cap and `value` = book-to-market, both `OPTIONAL_STYLES` /
      `FUNDAMENTAL_STYLES` in `characteristics.py`, winsorized, standardized and orthogonalized
      like every other style, with a name that has no filing on or before the date taking the
      cross-sectional median exposure (0). Priced in `specs/fundamentals_compare.yaml`.

      **Not done.** Earnings yield, leverage and growth. All three are the same join on different
      concepts (`us-gaap:NetIncomeLoss`, `Liabilities`, a year-on-year revenue change), so the
      work is one `_concept_series` call each plus the style definition — the reason they are not
      here is that each needs its own measurement, not that it needs new machinery.

      **What the comparison said** (`specs/fundamentals_compare.yaml`, 2026-09-20, four champion
      rows at six settings): neither style earns default-on. Sharpe moves by at most +/-0.02 and
      not in one direction (`value` is the best setting on `LO minvar tradable`, 0.738 -> 0.761,
      and a small negative on `LS minvar unconstrained`, 0.953 -> 0.944; `size` is +0.005 on
      `GE 1.5 RA2` and -0.012 on `LS minvar unconstrained`). The risk model does not move either:
      `Factor Bias Max` 2.014 -> 2.006 / 2.073 / 2.034, `QLIKE` on the tradable minvar book
      1.487 -> 1.454 at best. And the residual diagnostics — the measurement that *made* the
      sub-industry block a default — say the structure is not there: `residual_structure.py` puts
      the residual's mean |corr| at 0.0947 with and without (noise floor 0.0786), the minvar
      book's `resid_full/pred_diag_e` at 0.955 -> 0.934, and `residual_clusters.py --stage1-only`
      flags 12 of 100 baskets before and 11 of 110 after, with none of the ten new `size_q*` /
      `value_q*` baskets flagged. Reading: with 38 sub-industry dummies already in X, a size or
      value tilt is largely spanned. Both stay off; the next thing that would change the answer is
      the *other* three fundamental styles, or running this comparison with `industries: false`.

      **Two known defects in what *is* here**, both documented in
      `fundamentals.split_adjust_shares` and the README: the price panel is dividend-adjusted and
      the share counts are not, so historical market caps are too small by each name's cumulative
      dividend factor (a slow error that decays to nothing at the end of the sample and leaves
      `size` with a mild dividend-yield tilt in the early years); and the split history is
      *re-derived* from jumps in the filed share counts rather than looked up, because the data
      layer keeps no split table. Both are fixed by the same one-line change to `prices.py` — keep
      an unadjusted close, or the adjustment factor — which is the next thing to do here.

      **And one that was found and fixed.** EDGAR cover pages carry placeholder share counts —
      Fox Corporation's *only* `EntityCommonStockSharesOutstanding` fact is the number `1`, and
      Coca-Cola, Berkshire, Merck and fifty others each have a row of 0, 100, 1000 or 12345, 76
      rows out of 38,000. Left in, they gave those names a market capitalisation of about twenty
      dollars, a book-to-market of 5e8, and a `value` column carrying 99.8% of its squared length
      in one stock — which took `Factor Bias Max` from 2.01 to **10.36**. `MIN_PLAUSIBLE_SHARES`
      (100,000, two orders of magnitude below NVR's ~3 million, the smallest genuine S&P 500 share
      count) drops them and the blow-up disappears. Worth remembering as the general shape of the
      risk: `winsorize_and_standardize` is one pass at +/-3 standard deviations and says so, and a
      ratio whose denominator can be wrong by six orders of magnitude defeats it. A robust
      (median/MAD) winsorization for the fundamental styles is the obvious hardening and has not
      been done.
- [ ] **Liquidity and dividend yield**: both need fields the download drops today — daily *volume*
      for turnover/Amihud liquidity, and dividends for the yield. Adding them is a data-layer change
      (`pipeline/data/prices.py`) before it is an estimation one.
- [x] **Marchenko-Pastur test for k**: the residual PCA count is currently a spec constant. The
      residual panel after the characteristic block is exactly what an MP eigenvalue test is for —
      keep only the residual eigenvalues above lambda+. (Same test as under "Factor count /
      selection" above, but on a cleaner residual panel.) → *Done one level up, on the whole model
      rather than on the residual block: `frame.rank: mp` tests every direction of
      `X F_char X' + L F_pca L'` at once, so a redundant sector column is as droppable as a noise
      PC. The spec's `k` is still what gets fitted; the frame decides what survives.*
- [x] **Nonlinear eigenvalue shrinkage of the residual PCA block**: done as
      `factor_model.pca_variance: debiased`, which is the *spiked*-model version of the same idea —
      each sample eigenvalue replaced by what its sample *direction* carries out of sample, with
      the difference handed back to D. Donoho-Gavish-Johnstone was checked and turns out to be the
      same estimator for Frobenius loss on Sigma, so it adds nothing and, like BBP, collapses a
      sub-threshold direction to `sigma^2`; the refinement that was actually needed is the measured
      floor on the retained excess (`factor_models.SUBTHRESHOLD_EXCESS_FLOOR`, 2026-09-20), which
      takes block D's `(Lg)^2/F_pca` bias^2 from 1.35 / 1.44 to 0.89 / 1.05 on the minvar and alpha
      books. **On by default since 2026-09-20** as one of the four fields of the "simple model" —
      see the README, "Where the residual variance goes".
- [ ] **The eigenvectors, not the eigenvalues**: with both eigenvalue corrections in place, ~70% of
      `LO minvar tradable`'s stress gap is still the realized covariance *between* the directions F
      declares uncorrelated (3.36 of a 5.0 gap, x1e4, in the top VIX quintile, essentially the same
      under default / `lw` / `eig_shrink`). No eigenvalue shrinkage can reach that. The open
      candidates are the k-frame's James-Stein correction of the leading direction
      (`frame.shrink: jse_pc1`) and a genuinely time-varying F (DCC on the K factor returns).

---

## Strategy / Portfolio Construction

### Risk aversion & constraints

- [ ] **RA fine sweep**: RA=15 was best of {3, 10, 15}; sweep 10-25 in steps of 2.5
- [ ] **Dynamic RA on 2yr daily**: try gamma sweep on the 2yr daily champion
- [ ] **Max position sweep**: 0.03 is current; try 0.02-0.05
- [ ] **Turnover limit interaction**: how does turnover_limit interact with tc_penalty?
- [ ] **Factor exposure limit**: 0.20 is default — is this binding?

### Transaction costs & tax

- [ ] **tc_penalty sweep**: calibrate against realistic brokerage costs
- [ ] **Tax multiplier calibration**: actual short-term vs long-term capital gains ratio
- [ ] **Holding threshold**: does the penalty structure reduce ST turnover enough to matter?

### Rebalance frequency

- [ ] **Monthly rebalance** (rebalance_freq=4)
- [ ] **Adaptive rebalance**: only trade when signal change exceeds a threshold

### Benchmark & evaluation

- [x] **Benchmark-relative metrics against more than one benchmark**: `evaluation.extra_benchmarks`
  (a list, resolved like `evaluation.benchmark`) adds a suffixed copy of the relative columns per
  extra benchmark — `Info Ratio vs LO minvar tradable` beside the SPY-relative `Info Ratio`, printed
  as its own table. `champions.yaml`, `champions_vix.yaml` and `champion_sweep.yaml` score against
  `LO minvar tradable`, `vix_convex_compare.yaml` against `LO minvar default`: the same risk model
  under the same constraints with no return signal, so the IR says whether the alpha earns its
  active risk over the covariance's own floor. `rank_by` still uses the primary benchmark.
- [x] **Selection / holdout split in the evaluation**: `evaluation.holdout_start` (a date) makes
  `evaluate` score three windows — selection (before it), holdout (from it on) and full — writing
  `metrics_selection.parquet` / `metrics_holdout.parquet` and the `relative_`/`risk_` equivalents
  beside the full-sample ones. `rank_by` ranks on the **selection** window; every other table
  follows that order, and `run_experiment.py` prints a `SELECTION vs HOLDOUT` block (Sharpe, IR vs
  the primary benchmark, IR vs the floor, Vol Bias, max drawdown, turnover, each in both windows).
  `holdout_start: null` is a single full-sample evaluation and is unchanged from before the field
  existed. Nothing in the pipeline tunes, filters or ranks on the holdout window — that is the point
  of the field, and it only holds if the holdout is read once, after the choice is made. See the
  README's [*Selection and holdout windows*].
- [x] **Champion re-selection on the settled covariance** — RUN 2026-09-21 on the re-baselined
  universe (665 names, OOS 2014-01-10 -> 2026-09-18, 57 rows in 16.2 min, no solver fallbacks).
  Results in `output/backtest_compare/reselection/`. **The deployed `GE 1.25 RA3` does not clear the
  bar**: its selection-window IR against the `LO minvar tradable` floor is 0.278 against equal
  weight's 0.364 (rank 23/56). Only nine strategy rows beat EW there, and six of the nine are the
  same variation — `lasso_alpha: 0.05` on macro_kalman (`MKL05`), which sweeps the top six. After
  the four criteria in order (floor > EW; IR vs SPY > 0 in both windows; turnover <= the deployed
  row's with the position limits respected and no fallbacks; Vol Bias in [0.85, 1.15] in both
  windows) three rows survive: `MKL05 GE1.5 RA5` (0.471), `MKL05 GE1.25 RA2` (0.466),
  `MKL05 LO RA3` (0.370). **Proposed champion `MKL05 GE1.5 RA5`, runner-up `MKL05 GE1.25 RA2`** —
  owner's call, `specs/champions.yaml` deliberately untouched.
  - **The honest caveat, and it is a large one.** Spearman rank correlation between the
    selection-window and holdout IR against the floor, across all 58 scored rows, is **-0.034**
    (p = 0.80) — indistinguishable from zero. The statistic the whole selection is decided on has
    no measurable out-of-sample rank information, so the gap between the three survivors is not
    meaningful and neither is `MKL05`'s sweep of the top six. The IR against SPY does persist
    (rho = +0.47, p < 0.001), which is mostly market exposure re-appearing rather than alpha.
  - `MKL05 LO RA3` is the one row that is top-quartile in *both* windows (9/56 selection, 12/56
    holdout), has the widest positive IR vs SPY in both (0.320 / 0.236), the lowest turnover of the
    three, and is long-only. If consistency across windows is preferred to the selection-window
    margin — and with rho at zero there is a case for it — that is the row to deploy.
  - The floor itself flipped: 9/56 rows beat EW on it in the selection window against 36/56 in the
    holdout, because tradable minvar underperformed badly in the 2023-2026 up-market (holdout
    Sharpe 0.868 against EW's 1.107). Holdout IR-vs-floor is largely "did you carry more market
    exposure than minvar", which nearly the whole field did.
  - `bl` at RA 3 collapses onto (approximately) the equal-weight book — `lambda_ra` equal to the
    backtest's risk aversion makes the unconstrained optimum exactly `w_eq` — so its three RA3 rows
    are the same book in all three constraint families (0.993 correlation with EW Benchmark,
    turnover 0.5%/wk). Worth knowing before reading a `bl` row as an alpha result.
  - The holdout window has now been read, once. Re-running this sweep with a different grid because
    the holdout disliked the winner spends the only untouched sample this project has.
- [ ] **(superseded, kept for the design rationale) champion re-selection sweep design.** The deployed "GE 1.25 RA3" was selected under a
  risk model with three defects since fixed (idiosyncratic-variance scale, Kalman-B vs PCA-L
  exposure mismatch, the D / residual-PCA split) and on the full sample with no holdout, so its
  margin over the field mixes signal with selection luck. The spec gives six alpha configurations
  the same 3 x 3 grid — macro_kalman at the champion's parameters plus two variations of
  `phi_window`/`phi_decay` and `lasso_alpha`, `l1_adaptive` at its best recorded configuration, and
  `factor_kalman` / `bl` as controls — crossing risk aversion {2, 3, 5} with three constraint
  families (long-only, gross 1.25, gross 1.5), tradable from the start (max position 2%, turnover
  limit 0.30, `rebalance_freq: 2`), against the `LO minvar tradable` floor and on the 2023-04-01
  holdout split. **The bar is equal weight**: on the re-baselined universe EW earns IR 0.364 against
  that floor in the selection window, so a champion that cannot beat 0.364 there is not earning its
  machinery. `specs/champions.yaml` is not to be changed without the owner's call — the deployment
  trades it.
- [x] **`adaptive_filter` cannot run on a dynamic universe — fixed 2026-09-21.** The controller kept
  last step's mu as a bare `(N,)` array and subtracted this step's realized returns from it, so the
  first rebalance at which S&P membership changed raised `operands could not be broadcast together
  with shapes (329,) (330,)`. State is now keyed by name and aligned at the top of each step: the
  per-asset memory is a `pd.Series` indexed by ticker (`_prev_mu`), and a name with no forecast from
  last step contributes no error term rather than a fabricated mu of zero. The same convention was
  applied one level down to the shared controller state, which had the same latent failure by a
  different route: `AdaptiveChannels.start` now takes the basis's factor names
  (`AlphaBasis.primary_factor_names()`) and reindexes `sigma_hat` / `correction` / `error_cov` onto
  them, because `K_primary` is not constant for a factor model whose columns follow the
  cross-section — the characteristic model's `K_char` is `len(panels[-1].f.index)`, so a
  sub-industry dropping below `industry_min_members` changes it. Both alignments are exact no-ops on
  a fixed cross-section: `specs/regression_small.yaml` is PASS at 0 diff, `l1_adaptive` included.
  Nine `adaptive_filter` rows added to `specs/reselection.yaml` and scored through
  `specs/reselection_af.yaml` (a subset spec: `run_experiment.py` runs a whole spec); the
  `LO minvar tradable` floor reproduces the full run's bit for bit, so the two tables compare
  directly. **It does not change the re-selection**: all nine rows have a *negative* information
  ratio against the floor on the selection window (-0.21 to -0.33) where equal weight earns 0.364
  and the deployed row 0.278, and Sharpe 0.35-0.42 against the floor's own 0.718. The diagnosis is
  in the risk table — `Vol Bias` 0.79-0.81 against the floor's 1.055, i.e. it over-forecasts risk
  badly and holds a book that is too defensive to earn anything. That is the `cov_correction_scale:
  3.0` channel, inherited from `specs/adaptive_filter_experiment.yaml` where it was tuned at RA 18,
  `max_position` 0.03 and the pre-2026-09-20 risk model; on this grid it triple-counts estimation
  risk on top of a risk aversion that is already doing the work. Its *holdout* numbers are strong
  (IR vs floor 0.90-1.06 against EW's 0.743 and the deployed row's 0.881) — noted and not acted on,
  because re-opening the choice on the holdout is the one thing the split exists to prevent. If the
  controller is worth another look, the honest next step is a `cov_correction_scale` variation added
  to the grid as a configuration in its own right (as `MKw52` / `MKL05` are for macro_kalman) and
  re-ranked on the selection window.
- [ ] **Freeze mu experiment**: save mu predictions, then sweep RA/constraints with frozen signal
- [ ] **Capacity analysis**: at what AUM does market impact eat the alpha?
- [ ] **Sector/industry attribution**: which GICS sectors drive returns?
- [ ] **Regime analysis**: separate performance in high-VIX vs low-VIX

---

## Live Trading Ops (deploys to external trading node, not dev machine)

- [ ] **NEXT — Friday pre-trade weight recompute**: add a Friday 11:30am PT cron job that re-runs the backtest immediately before the 12:30pm PT biweekly trade. Currently the trade uses weights from Thursday 1:30pm PT's daily_update (data through Wednesday close ≈ 2 days stale); the new job uses data through Thursday close (1 day stale) and picks up one extra daily macro bar — meaningful since `macro_kalman` runs at `frequency: daily`. Does *not* fix the fundamental W-FRI incompleteness (any pre-close trade has an unfinished weekly bar); accepted to keep the late-Friday execution slot.
  - Add separate cron entry rather than moving the 1:30pm PT Friday job — keeps the EOD-weights series continuous for monitoring/attribution, isolates failures.
  - Consider a `--skip-data-redownload` style flag so the pre-trade run reuses cached data and isn't blocked on FRED/Alpaca/yfinance fetch retries inside the 60-min window before the trade.
  - Crontab lives on the trading node (not in repo) — must `crontab -e` on the node after pulling code.

---

## Data Layer — known issues found during the 2026-09 rework (behaviour preserved, not yet fixed)

- [x] `get_clean_universe(max_missing=...)` now filters: it drops tickers whose missing-daily-price fraction *within their own first-to-last valid price span* exceeds the threshold (span-relative so late listings and delistings aren't penalised; a full-history measure would have dropped 111 names instead of 5). Universe 677 → 672 at `max_missing=0.20` (dropped LTR, QCI, HPC, NTH, PBG); `specs/regression_small.yaml` re-baselined, worst Sharpe move 0.011.
- [x] **Reused ticker symbols, the fundamentals side — fixed 2026-09-20.** `ticker_to_cik` read SEC's *current* registries, so a recycled symbol returned today's holder's shares, book equity, name and SIC code for a window that belonged to someone else (STI → Solidion rather than SunTrust, SE → Sea Ltd rather than Spectra Energy, PX → Ridgepost rather than Praxair; 16 of the ~145 names the SIC fallback resolved). Identity is now resolved per `(ticker, index-membership window)` and the frame carries `cik` / `name_at_time` / `valid_from` / `valid_to`; a filer whose EDGAR filing history is disjoint from the window is *unresolved* rather than guessed. **41 of 716** superset tickers with a cached filer fail the window test: 8 resolved by a confirmed `TICKER_CIK_OVERRIDES` entry (3 former holders — EQ/IAC/NCRA; 5 successor reincorporations — ASH/ADT/NE/IGT/DNB) and **33 unresolved**, of which 13 have a CIK named in the table awaiting one submissions fetch each (`SEC_USER_AGENT` needed): STI 750556, PX 884905, SE 1373835, TE 350563, LU 1006240, WB 36995, ACT 1578845, KG 1047699, ADCT 61478, BEAM 1042565, DV 730464, SLE 23666, MI 62741. The 20 with no known former CIK: ALTR, APC, CBH, DYN, HMA, LB, LIFE, MMI, MON, MOT, NU, NYX, PD, PLL, POM, S, SII, STR, XL, XOM. See the README's data section.
- [ ] **Reused ticker symbols, the price side — measured 2026-09-20, not fixed.** The mechanism is *not* the one recorded here before ("both price histories in one column, splice shows up as an enormous weekly return"). Measured on the recycled set: of the 31 recycled tickers whose membership window reaches into the price panel, **28 hold no prices at all inside their own membership window** — yfinance serves the symbol's *current* holder and nothing else, so the column is one clean company's history, mislabelled. The other 3 (KG, SII, XOM) are also single-company columns, continuous with a maximum internal gap of 2 business days. There is no splice in this set, and the large weekly returns in it (MI +626%, EQ +334%, STI +286%) are inside the new company's own micro-cap history, not at a handover. Consequences, quantified: **26 of the 41 pass `get_clean_universe`** (`max_missing=0.20`, `min_weeks=156`) and enter the estimation cross-section carrying returns from years in which the name was never an index member — while being absent from the years it was. In the `LS minvar unconstrained sic` run all 26 draw **zero weight** (the constituent mask excludes them exactly when they have prices), so the cost today is in the factor-return regression's cross-section and the sector dummy counts, not in the portfolio.
- [x] **Interleaved price columns — measured 2026-09-20, fixed 2026-09-21 with a level test.** The splice the item above described does exist, on a *different* set: 32 tickers carry a weekly |return| over 100%, and some of them alternate between two companies' price levels *within the same days*. `pipeline/data/prices.py` now carries `flag_price_discontinuities(prices, window=21, ratio=5.0)`: every close against the median of the surrounding 21 trading days **excluding the day itself**, flagged past 5x, and each flag classified as a **spike** the level reverts across (a bad print) or a **shift** it changes across (a splice or an unadjusted corporate action) — a ticker with both is **mixed**, which is the interleaved-listing signature. `get_clean_universe` gained `max_discontinuities` (0) and `discontinuity_action` (`drop_ticker` | `mask_days`), typed on `DataConfig`; `scripts/price_health.py` prints the report. **20 of 1005 tickers flag**, 9 of them in the 672-name clean universe (TIE, BOL, CFC, AAZ, BMC, PTV, NCC, GME, BKNG); the default `drop_ticker` takes it to **663**, `mask_days` to **665** (it repairs NCC's 48 isolated prints and GME's two squeeze days). Two corrections to what was recorded here before, both from the level test rather than the 90/10 percentile ratio: **PTV's spread is mostly a genuine reverse-split-adjusted decay** from $1.1M to $0.04 over 2011-2017 — only three closes in Feb 2016 are the wrong listing ($0.04 against a $2.00 level), followed by a real shift to $0.025 — and **STI does not flag at all**: its 499 -> 5 path over 2022-2026 is one company's (Solidion's), so STI is purely the *identity* defect of the item above, not a price defect. **The regression baseline moves** with the clean universe: re-baseline deliberately.
- [x] **Unadjusted corporate actions in the cached price panel — found 2026-09-21 by the level test, fixed the same day.** `update_data` appended only the new bars for a ticker it already had. yfinance's `auto_adjust=True` retro-divides every action across the whole series it serves, so after a split (or an ex-dividend) the cached history stayed on the old scale and the file carried a step at the action date — **BKNG's 2026-03-30 25:1** sat in `output/data/prices.parquet` as 4062.14 on 03-27 against 164.70 on 03-30, a -96% weekly return on a name that was an index member that week, and the only current member the 5x test flagged. **The fix is an overlap, not a split calendar**: the incremental fetch now starts `PRICE_OVERLAP_DAYS` (30 trading days) *before* the last cached date and `prices.price_adjustment_report` reads the vendor's adjustment straight off `new / cached` across it — ratio 1 (append as before), a constant `c != 1` (rescale the cached column by `c`, exact for a split and a dividend alike), not constant (the action fell inside the overlap and an earlier run already appended across it, so re-download that column in full and warn). The bundle carries a `price_adjustments` report; a run that rescales or re-downloads **moves the regression baseline** and has to be followed by a deliberate re-save. Measured on the first real run (2026-09-21, updating the 2026-04-15 panel): 655 of 1005 columns needed something — 5 plain rescales (PSX, EQT, EBAY, WMT, COST, all 0.988-0.997) and 650 full re-downloads, 478 factors in (0.9, 1) (the accumulated dividend drift that also made historical market caps wrong), and the real actions in the tail (BKNG 25:1, KLAC 10:1, CVNA 5:1, CRWD 4:1, APH/MNST 2:1, FDX, DD 2.975, reverse splits POM 18x and NCRA 30x). BKNG now runs 161.69 -> 163.89 across 03-30, `scripts/price_health.py --members-only` flags no current member, and the clean universe is 665 (was 663; +BKNG +EMC +GENZ +KVUE, -MI -NFX, where MI is a recycled listing whose splice is in the newly appended bars). The detection limit of the *level* test is unchanged and still worth knowing for panels that predate the fix: a shift of factor r reads as `(r + 1) / 2`, so the 5x test catches 9:1 and up — a 4:1 or 2:1 unadjusted split sits in an old panel unflagged. `scripts/price_health.py --members-only --ratio 1.8` is the wider net (it also picks up PCG's 2019 bankruptcy and GL's 2024 -47% day, both real).
- [x] **Fit caches were not keyed on the data they were fitted to — found and fixed 2026-09-21, the same day the re-download above landed.** A cache key named the *rows and columns* of a window — the dates, the universe, the settings — and never its numbers, so after the 650-column price re-download every cached characteristic panel, idiosyncratic GARCH fit and factor-GARCH fit for the same window was stale and still reachable, and would have been served with no error and no warning. They were cleared by hand that once. Now every key ends in a `cache.array_digest` of the exact slice the fit consumes: the weekly history, the week's daily block and the SPY weeks for a panel (`characteristic_panel.panel_data_digest`), the `(T_d, N)` daily slice for a GARCH refit, the `(T_d, K)` daily factor returns for a factor-GARCH one. One sha1 per fit, a couple of ms against fits measured in seconds — `specs/regression_small.yaml` cold runs 74.5s -> 74.6s across the change, PASS at 0 diff — and it re-keys only the entries whose data actually moved, which is why neither `PANEL_VERSION` nor `FACTOR_GARCH_VERSION` was bumped for it. `scripts/cache_health.py` reports counts, sizes and (for the panels, whose keys it can rebuild) reachable vs orphaned, with `--prune` to reclaim the space; the first run after the change found 766 orphans / 194 MB. The GARCH kinds are counted but not checked: their keys need the window's active sub-universe and fitted factor returns, i.e. a walk-forward.
- [ ] `merge_price_sources` takes the date index from the yfinance frame, so Alpaca rows on dates yfinance lacks are dropped.
- [ ] Alpaca bar dates are derived from the UTC timestamp, not exchange-local; works for 05:00Z daily bars but fragile.
- [ ] yfinance batch download concatenates batches without sorting/deduping index or columns.
- [ ] Silent failures: riazarbi snapshot parsing skips bad files; a failed historical-constituent download shrinks the universe to current members with only a warning; FRED download does no HTTP status check (a 401/429 yields an all-NaN column).

---

## Infrastructure & Data

- [ ] **Suppress DPP warnings**: restructure cvxpy problem to be DPP-compliant or suppress cleanly
- [x] **Parallel backtests**: `run_experiment.py --jobs N` runs strategies in loky processes;
  GARCH fits are shared through the on-disk cache in `output/cache/garch/` (`--no-cache` disables).
- [ ] **Live constituent data**: hanshof repo last updated 7+ months ago; need a more reliable source
- [ ] **International extension**: apply pipeline to non-US universes (STOXX 600, Nikkei 225)

---

## Completed

- [x] **Realized factor returns come from the factor model itself (2026-09-18)**: the risk
      diagnostics used to score `diag(F)` against `(r_next @ loadings[:, k])^2`, a projection that
      inverts a factor model only for orthonormal loadings. Under the characteristic model — the
      default — the market column is all ones, so the "realized factor return" was the *sum* of ~500
      weekly stock returns against the variance of one cross-sectional regression coefficient: the
      median predicted/realized ratio ran from 1e-5 to 5e-3 across the named block. Each model now
      answers for itself (`FactorFit.realize_factor_returns`): PCA still projects, the FWL model
      reads its ETF block off that week's observed ETF returns, `pca_kalman` regresses on its
      filtered loadings, and the characteristic model re-runs its own constrained weighted
      cross-sectional regression on the week with the window-end exposures held fixed. The named
      block's median predicted/realized is then 1.8-7.6 against the 2.2 a calibrated factor's
      chi^2_1 median implies. `Factor Bias` in `risk_metrics.parquet` and everything
      `scripts/vix_gamma_fit.py` reads are the numbers that changed; weights and returns did not.
      The `vix` factor covariance also now records `vix_ratio` and its per-block log scales in
      `risk_diagnostics.parquet`.
- [x] **`factor_cov: {method: vix, gamma: 1.0}` becomes the default factor covariance (2026-09-18)**:
      `FactorCovSpec.method` defaults to `"vix"` (was `"sample"`), `gamma` stays `1.0`. Why `vix` at
      all: of the nine variants `specs/timing_compare.yaml` scored, it was the only one that raised
      the forecast's correlation with realized variance and the only one that held its ranking across
      the COVID split. Why `gamma: 1.0` rather than `timing_compare`'s original pick of `0.5`: the
      owner's regime analysis bucketed the forecast bias by the VIX ratio on the deployed champion
      rows and found `0.5` under-reacting at both ends — over-forecasting calm weeks (bias 0.6-0.9)
      and under-forecasting the top decile (bias 1.28-1.87) — while `1.0` sits closer to a bias of 1
      throughout; neither is exact everywhere, and a convex `gamma(r)` is the recorded open next step
      above rather than a bigger constant. `method: "sample"` restores the plain sample covariance.
      **Specs**: `specs/regression_small.yaml` pins its seven legacy rows to `factor_cov: {method:
      sample}` and gives `"char macro"` the new default (`{method: vix, gamma: 1.0}`) explicitly, same
      pattern as the frame default; `specs/champions.yaml` takes the new default with no changes.
      Thirteen historical-comparison specs whose baseline rows mean sample F are pinned to `sample`
      explicitly so their numbers do not move: `characteristic_compare.yaml`,
      `characteristic_compare_fixed_alpha.yaml`, `champions_characteristic.yaml`,
      `exposure_compare.yaml`, `dynamic_model_compare.yaml`, `minvar_cov_compare.yaml`,
      `vra_compare.yaml`, `frame_compare.yaml`, `jse_ra_sweep.yaml`, `jse_no_mp.yaml`,
      `jse_model_compare.yaml`, `dshrink_compare.yaml`; `timing_compare.yaml` and
      `vix_gamma_compare.yaml` already pinned `factor_cov` on every row and needed no change.
      `specs/champions_vix.yaml` (which pinned `{method: vix, gamma: 1.0}` explicitly before it was
      the default, to decide this) is now byte-identical to `specs/champions.yaml`'s bare default —
      confirmed by rerunning both: `metrics.parquet`, `risk_metrics.parquet` and every strategy's
      `oos_weights.parquet` diff to exactly 0 across all ten shared strategies.
      **Regression** (`specs/regression_small.yaml`): the seven pinned rows are exactly 0 diff;
      `"char macro"` moves — Sharpe 0.837 -> 0.840, Vol Bias 1.057 -> 0.939, QLIKE 1.513 -> 1.428, MZ
      Slope 0.375 -> 0.232 (worse — the small 80-step regression sample is not the deployed
      constraint set; see the champions numbers below for the row that matters).
      **Champions** (`specs/champions.yaml`, `GE 1.25 RA3` the live deployment): Sharpe 0.769 -> 0.765,
      Vol Bias 1.004 -> 0.925, QLIKE 1.632 -> 1.520, MZ Slope 0.398 -> 0.340 (also down on this row),
      Roll Bias Last 0.948 -> 0.917. Every `GE */LO` row moves by less than 0.02 Sharpe, mixed sign.
      The `% Out [0.8,1.25]` calibration-band figure rose on most rows despite Vol Bias moving toward
      1 on average (e.g. `GE 1.25 RA3` 6.3% -> 21.9%, the minvar rows into the 50-77% range) — VIX
      scaling widens the week-to-week swing in predicted vol, so a forecast that is right on average
      is wrong in more individual weeks; worth watching if `calibration: vra` is layered on top later.
      Solver fallbacks: not measured separately for this run (none reported by either runner).
- [x] **One gamma per block of F becomes the default: `gamma_named: 1.25`, `gamma_pca: 0.75`
      (2026-09-18)**, replacing the uniform `gamma: 1.0` of the entry above, decided on the same day.
      `gamma` stays 1.0 and now applies only to a factor model that reports no blocks (plain PCA);
      `null` on either block exponent falls back to it. **Rename**: `gamma_resid` /
      `gamma_tail_resid` are now `gamma_pca` / `gamma_tail_pca`, and the diagnostics column
      `vix_scale_resid` is `vix_scale_pca` — "resid" read as the idiosyncratic D, and these are
      exponents on the residual *PCA block of F*. D is never scaled by the VIX. The loader maps the
      old keys with a deprecation warning, so old YAMLs still run.
      **Why these numbers**: the corrected factor-level fit — `scripts/vix_gamma_fit.py` on realized
      factor returns from the model's own cross-sectional solve — gives a named-block elasticity of
      1.28 / 1.26 on the pre/post-2020 halves and a residual-PCA one of 0.86 / 0.67, and shows no
      convex knee (see the convex entry above, now closed). On the portfolios the top-VIX-decile
      forecast bias goes 1.07 -> 0.99 (`GE 1.5 RA2`) and 1.09 -> 1.00 (`LO RA2`) with the calm
      quintiles unchanged, checked for within-bucket cancellation (the within-tail slope is flat and
      the result survives dropping COVID). The residual PCA exponent is immaterial on every metric
      (0.75 and 1.0 are indistinguishable); it is set to the fitted value. The convex option stays
      off.
      **Champions** (`specs/champions.yaml`, `GE 1.25 RA3` the live deployment): Sharpe 0.765 ->
      0.755 (noise), QLIKE 1.520 -> 1.492, Vol Bias 0.925 -> 0.913, Ann. Vol 21.78 -> 21.24, Max
      Drawdown -45.60 -> -44.76, MZ Slope 0.340 -> 0.310, Info Ratio vs SPY 0.149. Every other row
      moves by less than 0.01 Sharpe; `LO minvar tradable` is 0.721 -> 0.719 with QLIKE 1.681 ->
      1.637. **Regression** (`specs/regression_small.yaml`): the seven pinned `sample` rows are
      exactly 0 diff; `"char macro"` — which now follows the bare default — moves Sharpe 0.840 ->
      0.837, QLIKE 1.428 -> 1.471, Vol Bias 0.939 -> 0.936, MZ Slope 0.232 -> 0.192, and its
      `risk_diagnostics` swaps `vix_scale` for `vix_scale_named` / `vix_scale_pca`.
      **Specs**: `champions.yaml` takes the new default with no `factor_cov` block;
      `champions_vix.yaml` pins it explicitly (the standing check that the default is what it says);
      `regression_small.yaml`'s `"char macro"` pins only `method: vix` so the gate follows the
      default. The three historical comparisons that scored the uniform exponent —
      `timing_compare.yaml`, `vix_gamma_compare.yaml`'s `g0.5` row and every `vix_convex_compare.yaml`
      row — now pin `gamma_named`/`gamma_pca` to their `gamma` so they stay the comparisons they were.
      **Not fixed by this**: tradable `LO minvar`'s top-decile bias stays at 1.34 — a D / cross-term
      problem, kept open under "Idiosyncratic variance" above.
- [x] **Specific-risk shrinkage of D, as an option (2026-09)**: `covariance.idiosyncratic.shrink:
      group` shrinks each name's specific volatility toward its GICS-sector x volatility-tercile
      mean with weight `v = 1/(1 + q |sigma - sigma_bar|/Delta)` (Barra USE4), recorded per step as
      `dshrink_v_mean` / `dshrink_dlogd_mean` / `dshrink_trace_ratio` / `dshrink_n_groups` in
      `risk_diagnostics.parquet`. **The default stays `shrink: none`** and the default path is
      byte-identical (`regression_small`: every frame 0, no new columns). New evaluation instrument:
      `scripts/stock_bias_deciles.py` rebuilds the covariance along a strategy's walk-forward and
      reports the per-stock bias of `diag(Sigma)`, `D` and `(B F B')_ii` by within-step decile of
      predicted D. `specs/dshrink_compare.yaml` (4 base rows x {none, q 0.05, q 0.1, q 0.2, q 0.1 +
      blocks-VRA}, 320 steps, no solver fallbacks) says:
      *the shrinkage is gentle at every q tested* — at q 0.1 the mean weight left on a stock's own
      estimate is 0.93, the mean |log D'/D| is 0.024 and the trace ratio 0.973 (q 0.2: 0.87 / 0.042
      / 0.958), because the within-group spread `Delta_g` is wide and `|sigma - sigma_bar|/Delta_g`
      is order 1;
      *the D decile tilt barely flattens* — `LO minvar`, 8-week realised, all active names: decile 1
      bias 1.769 -> 1.739 and decile 10 1.295 -> 1.317 at q 0.1, a spread of 0.475 -> 0.422, 11% of
      the tilt (10% on the held names);
      *the level dominates the tilt* — D under-forecasts realised residual variance by ~1.58x in
      volatility at **every** decile, which the shrinkage makes slightly worse (pred D vol 14.54% ->
      14.45% annualised) and only the calibration can fix: `calibration: {method: vra, mode: blocks}`
      measures `lambda_D = 1.42`, `lambda_F = 0.99`, and with it the `Specific` share of the frame
      direction gap goes from bias 1.71 to 1.17 — at the cost of the portfolio-level bias (`LO
      minvar` Vol Bias 1.168 -> 1.278, % of steps outside [0.8, 1.25] 20.4 -> 59.9), because
      doubling D in variance changes the portfolio too;
      *performance moves by less than the noise* — Sharpe: `GE 1.5` 0.843 -> 0.830 (q 0.1), `LO`
      0.772 -> 0.771, `LO minvar` 0.813 -> 0.810, `LS minvar` 0.710 -> 0.720; turnover unchanged to
      0.1pp everywhere; Vol Bias unchanged to 0.01. The one consistent improvement is QLIKE, the
      noise-robust loss: `GE 1.5` 1.592 -> 1.570, `LO` 1.597 -> 1.575, `LO minvar` 1.840 -> 1.779
      (1.734 at q 0.2), `LS minvar` 1.772 -> 1.735. A side effect worth knowing: the trace drop
      lowers `mean(D)` and so the Marchenko-Pastur edge, which keeps more frame directions (Factor
      Bias Min 0.611 -> 0.732).
      **Recommendation: leave the default at `none`** — the gain is a small QLIKE improvement, the
      per-stock bias it was meant to flatten is second-order next to D's level error, and the level
      error belongs to the calibration step. If a default is wanted anyway, `q: 0.1` is the one to
      take: best or near-best QLIKE on all four base rows, no Sharpe or turnover cost outside noise.

- [x] **k-frame presentation (MP rank + jse_pc1 shrink) becomes the default (2026-09)**:
      `FrameSpec.enabled` defaults to `true`, `rank` to `"mp"`, `shrink` to `"jse_pc1"` — every
      covariance estimator now presents `B F B'` in its own orthonormal eigenframe, drops the
      sub-Marchenko-Pastur directions into D, and applies James-Stein shrinkage to the leading frame
      vector, unless a spec pins `frame: {enabled: false}`. Every historical comparison spec under
      `specs/` that predates this default (`frame_compare.yaml`, `jse_ra_sweep.yaml`,
      `characteristic_compare*.yaml`, `champions_characteristic.yaml`, `exposure_compare.yaml`,
      `dynamic_model_compare.yaml`, `minvar_cov_compare.yaml`, `vra_compare.yaml`) pins it off
      explicitly so it keeps reproducing what it produced; `specs/regression_small.yaml` pins its
      seven legacy rows off and gives `"char macro"` the new default explicitly, and
      `specs/champions.yaml` takes the new default with no changes (byte-for-byte the plain named
      model's `factor_exp_limit`/basis decisions carry over unchanged). `regression_small`: seven rows
      exactly 0 diff, `"char macro"` moves — Sharpe 0.814 -> 0.837, Vol Bias 1.063 -> 1.057, Factor
      Bias Max 494.2 -> 1.246 (a single named factor's variance estimate, folded into D by the MP
      rank rule). `specs/champions.yaml`: the live champion (`GE 1.25 RA3`) is essentially unchanged
      (Sharpe 0.769 -> 0.768, Vol Bias 1.004 -> 1.007); every constrained `GE *`/long-only row moves
      by less than 0.03 Sharpe, all up; the tradable minvar rows improve materially (`LO minvar
      unconstrained` Sharpe 0.71 -> 0.90, % of steps outside `[0.8, 1.25]` 68.4% -> 19.3%; `LS minvar
      GE 1.25` similarly, 73.6% -> 24.5%). The one regression: `LS minvar unconstrained` (no turnover
      limit, no position caps) — Sharpe 0.83 -> 0.46, Ann. Vol 12.9% -> 16.0%, Avg Turnover 90% ->
      151%, because with nothing to dampen it the per-window varying active rank amplifies rebalancing
      swings when nothing bounds them. Solver fallbacks: none on either run.
- [x] **Characteristic panels computed per date and cached (2026-09)**: X_t, f_t, e_t and the week's
      daily regressions depend on the date, not the training window, so
      `pipeline/estimation/characteristic_panel.py` computes each weekly date once and
      `CharacteristicFactorModel.fit` stacks the cached pieces into a window — a 104-week window
      rebalanced fortnightly used to rebuild every week of history about fifty times a run. One
      `DiskCache` entry per date under `output/cache/characteristic/` (a tuple key's first part now
      names a cache subdirectory, so the GARCH fits are untouched), plus an in-memory dict pruned to
      the window so `--no-cache` still computes each date once. The deliberate behaviour change: the
      factor returns are estimated on the **full valid cross-section** at each date (~500 names:
      every point-in-time index member with a return that week) rather than on the window's active
      sub-universe (~460), which is what makes a date window-independent, and the sector dummy block is the fixed
      11 GICS sectors + Unknown at every date (K_char = 17 always; an empty sector's column is
      dropped from that date's regression and its factor return is 0). The membership test is what
      keeps the wider cross-section honest: the return panel keeps every ticker ever downloaded, and
      a reused symbol (TIE's 2016 prices alternate between $2 and $11,700) would otherwise enter the
      standardization of every style column. `regression_small`: the seven PCA rows byte-identical,
      `char macro` Sharpe 0.809 -> 0.814, Vol Bias 1.066 -> 1.063. `specs/champions.yaml`
      (`GE 1.25 RA3`, the live champion): Sharpe 0.771 -> 0.769, Vol Bias 1.008 -> 1.004; every row
      moves by less than 0.015 Sharpe except `LS minvar unconstrained` (0.900 -> 0.831). Mean
      per-strategy runtime at `--jobs 4` 60.2s -> 45.8s warm (55.9s on a cold cache).
- [x] **Characteristic model becomes the default risk model (2026-09)**: `CovarianceSpec.method`
      defaults to `characteristic` (`factor_model.n_factors` defaults to 5 residual PCA factors —
      that field is now K for `pca`-family models and k for `characteristic`, so every existing spec
      under `specs/` that wants 10 PCA factors sets `n_factors: 10` explicitly). `returns.basis` stays
      at `null` in general, but `specs/champions.yaml` pins it to `{ method: pca, n_factors: 10 }`
      rather than let the alpha model silently ride along with the risk-model default (see *Why the
      risk default and the alpha basis differ* in the README). `ConstraintsSpec.factor_exp_limit`
      defaults to `null` — meaningless for a model with a market intercept column
      (`||B'w||_inf >= sum(w) = 1`) — and stays available for PCA models. On `specs/champions.yaml`
      (`GE 1.25 RA3`, the live champion): Sharpe 0.819 -> 0.771, Vol Bias 0.935 -> 1.008 (closer to
      1.0), % of steps outside `[0.8, 1.25]` 14.1% -> 5.6% — a small return give-up for materially
      better calibration, consistent across the `GE *` family. `LS minvar unconstrained` (pure
      covariance, no return signal) improved outright: Sharpe 0.747 -> 0.900, Vol Bias 3.479 -> 1.751.
      Solver fallbacks: 0 on both runs. `specs/regression_small.yaml` gained a `"char macro"` row
      (the default path) alongside the seven existing ones, all still bit-for-bit unchanged.
- [x] **Alpha basis decoupled from the risk model (2026-09)**: `returns.basis` gives the return
      estimator a factor model of its own (`AlphaBasis`, `pipeline/returns/basis.py`), handed to
      `estimate` as `basis=` instead of being read off the `CovEstimate`. Swapping the covariance no
      longer silently swaps the alpha model; `null` (the default) keeps the risk model's factors and
      is numerically identical to the old behaviour. A controller whose basis differs from the risk
      model emits `Sigma_correction` (a rank-K asset-space term) instead of `F_correction`, and the
      loop stacks it into `(B, F)`. `solve_optimization` now warns and counts solver fallbacks
      (`n_solver_fallbacks`, printed per strategy) instead of failing silently. The comparison this
      unblocked is `specs/characteristic_compare_fixed_alpha.yaml`: with the alpha model held at
      10-PCA `macro_kalman`, the characteristic Sigma is roughly Sharpe-neutral on the mean-variance
      rows (0.75-0.84 vs 0.78-0.82) but clearly better calibrated (Vol Bias 0.99-1.01 vs 0.92-0.94,
      7-8% of steps outside the band vs 17-22%), and the halved volatility and drawdown the coupled
      comparison showed were an alpha effect, not a risk-model one.
- [x] **Risk-forecast calibration (2026-09)**: the risk table now carries `Roll Bias
      Last/Min/Max` and `% Out [0.8,1.25]` — the bias statistic over the trailing 52 rebalance rows,
      written per step to `backtest/risk_diagnostics_rolling.parquet` by the evaluation step and
      printed as a per-strategy Calibration line — and `covariance.calibration` adds Barra's
      volatility regime adjustment (`method: vra`, `mode: total | blocks`) as a scored covariance
      option. Compared in `specs/vra_compare.yaml`. Measurement only by default:
      `calibration.method` is `none` and the baseline is unchanged.
- [x] **Sigma comes from one estimate (2026-09)**: `exposure.method` defaults to `raw` and
      `covariance.method` to `pca` (with `data_factor_model` now an alias of `pca`, so the champion
      spec switched with it). The old composition is still runnable as `pca_kalman`. Two consistent
      dynamic alternatives were built and compared in `specs/dynamic_model_compare.yaml`:
      `factor_model.half_life` (recency-weighted PCA — the eigenvectors come from the exponentially
      weighted covariance of the window, the factor returns stay the full-window projection) and
      the `pca_kalman` *factor model* / `pca_kalman_consistent` preset, which filters the loadings
      and then re-estimates the factor returns cross-sectionally on them so `B_T`, `F` and `D` all
      describe the same model.
- [x] **Empirical daily->weekly variance scale (2026-09)**: the GARCH components forecast a daily
      variance and report a weekly one. A fixed x5 assumes serially uncorrelated daily returns; the
      scale is now measured on each window instead (`var(weekly) / var(daily)`, clipped to [1, 10]) —
      per factor for `ogarch`/`dcc`, per stock shrunk toward the cross-sectional median for `garch`.
      D was 1.16-1.32x the weekly residual variance on 2025 windows and is now 0.88-0.97x. Set
      `weekly_scale: 5.0` in either sub-spec to pin the old multiplier. `GarchIdioVar` also fits
      names that join the universe between refits at the step they appear (median 3, max 28 per
      step on the regression grid) instead of leaving them on the fallback.
- [x] **GARCH idiosyncratic variance fixed (2026-09)**: `garch` fitted on *total* daily returns
      (so D double-counted factor variance) and aggregated by taking the *mean* daily conditional
      variance within a week (a daily-scale number sitting next to a weekly `F`) — together, D was
      ~0.43x the weekly residual variance. Worse, only the refit step built a panel, so with
      `refit_freq: 13` / `rebalance_freq: 2` twelve of every thirteen steps fell through to a
      constant `D = 1e-4` for every name. It now fits on daily residuals, forecasts one step ahead
      and scales by 5, re-runs the recursion at fixed parameters every step, and falls back to the
      weekly residual variance (not 1e-4) when an asset has no fit. The fitting and recursion code
      is shared with the factor GARCH in `pipeline/estimation/garch.py`.
- [x] **Estimation rework (2026-09)**: covariance is `pipeline/estimation/` — a `FactorModel`,
      `ExposureEstimator`, `FactorCovEstimator`, `IdioVarEstimator` and optional `ResidualStructure`,
      each with its own registry, chained by `FactorCovarianceEstimator`. `pca_kalman` / `poet` /
      `hybrid_fwl` / `factor_model` are presets over those components.
- [x] **Deleted the legacy in-sample layer**: `run_pipeline`, `factors.py`, `filtering.py`,
      `run_portfolio`, LQR smoothing, `PipelineConfig`, `pipeline/datasource/`, the `mu_source`
      dispatch in the backtest loop, and the manual `rebalance.py` holdings rebalancer (archived).
      `performance_metrics` moved to `pipeline/metrics.py`; `portfolio.py` is the optimizer only.
- [x] **Readable walk-forward loop**: the per-step body is ~40 lines in the order of the
      `pipeline/backtest.py` module docstring, each concern a module-level helper.
- [x] **FactorStateEstimator base**: `factor_kalman` / `robust_kalman` / `dual_kalman` /
      `robust_dual_kalman` are now an `__init__` plus a three-line `_filter_factor_state` hook.
- [x] **Data-layer split**: `pipeline/data.py` became `pipeline/data/` (config, constituents,
      prices, macro, etf, universe, store). yfinance is the default price source; the IBKR download
      path is gone. `update_data` / `--update-data` refreshes constituents and backfills newly-added
      tickers, bypassing the 7-day staleness gate.
- [x] **Regression gate**: `specs/regression_small.yaml` + `scripts/regression.py save|compare`
      diff seven strategies against a frozen baseline.
- [x] Pipeline refactor: pluggable covariance + return estimators with decorator registry
- [x] Spec-driven experiments (YAML/JSON) with deep merge of defaults + strategy overrides
- [x] `run_experiment.py` entry point replacing legacy run scripts
- [x] Decoupled CovEstimate (no mu fields) + ReturnEstimate interface
- [x] All 7 return estimators as pluggable classes (factor_kalman, robust_kalman, dual_kalman, robust_dual_kalman, luenberger, bl, risk_only)
- [x] DataSpec / CovarianceSpec / ReturnSpec / BacktestSpec / ExperimentSpec dataclasses
- [x] Parameter filtering in `build_return_estimator()` (inspect-based)
- [x] Pluggable B_t estimation (kalman/ols/pca_raw)
- [x] Robust Kalman (Student-t) return estimator
- [x] Dual Kalman and Robust Dual Kalman
- [x] Daily mu estimation with weekly PCA
- [x] Dynamic risk aversion (VIX-conditioned)
- [x] Tax-aware sell penalty
- [x] Transaction cost penalty in optimizer
- [x] Historical S&P 500 constituents (hanshof + riazarbi repos)
- [x] Extended history backtest (1999-present)
- [x] Short-term holding metrics (ST Turnover %, ST Weight %)
- [x] Student-t and FHS VaR/ES risk metrics
- [x] True 1/N EW benchmark (bypass optimizer)
- [x] Fix fortnightly return calculation (forward-fill weights)
