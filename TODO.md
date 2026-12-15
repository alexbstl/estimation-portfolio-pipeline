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
- [x] **Compare return estimators head-to-head**: `specs/archive/alpha_signal_rows.yaml` does it for macro_kalman (two parameterisations), l1_adaptive, factor_kalman and bl on the reselection grid's own rows and split.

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

- [x] **VIX-scaled F**: `factor_cov: { method: vix }` — the sample (or EWMA, via `half_life`) F multiplied by `(VIX_t / median(VIX over the window)) ** gamma`. The only forward-looking input in the covariance; a single scalar, so it scales level and timing together and leaves correlations and the block structure alone. Compared against the trailing estimators in `specs/archive/timing_compare.yaml`.
- [x] **One VIX gamma per block of F becomes the default (2026-09-18)**: `gamma_named: 1.25`,
      `gamma_pca: 0.75` — the fitted values, rounded — replace the uniform `gamma: 1.0`; `gamma`
      stays 1.0 and is now only what a model with no blocks (plain PCA) falls back to. Also a
      **rename**: the residual-block exponent was `gamma_resid`, which read as the idiosyncratic
      residual D; it is the exponent on the residual *PCA block of F* and is now `gamma_pca` (the
      loader maps the old key with a deprecation warning,
      and the diagnostics column is `vix_scale_pca`). D is never scaled by the VIX at all. See the
      Completed entry below for the numbers.
- [ ] **Per-factor VIX gammas with shrinkage**: `gamma_named`/`gamma_pca` split the exponent by block and are now the default at 1.25 / 0.75 (`specs/vix_gamma_compare.yaml`, fitted by `scripts/vix_gamma_fit.py` — on the corrected realized factor returns, pooled `gamma_named` 1.28 (first half) / 1.26 (second) and `gamma_pca` 0.86 / 0.67); the next step is one gamma per factor, shrunk toward its block's pooled estimate, plus sector implied vols (VXN, RVX, VIX3M, GVZ, EVZ on FRED) as regressors so a sector's own option market, not just the S&P's, moves its factor variance.
- [ ] **State-space filter on F (Harvey-Ruiz-Shephard 1994)**: log factor variances as a latent multivariate AR(1) observed through `log f_kt^2`, QML via the Kalman filter — the principled version of an EWMA half-life, with the persistence estimated per factor rather than chosen. The trailing time-varying estimators (`ewma`, `ogarch`, `dcc`) all lost to `vix` in `specs/archive/timing_compare.yaml` and were removed, so this is worth doing only as a complement to the VIX, not a replacement; see `docs/sources.md`.
- [ ] **Multi-scale estimation (sequential Kalman)**: decompose factor returns into slow + medium components by running the existing robust Kalman twice with different timescales.
- [ ] **Multi-scale estimation (block state-space)**: formal joint estimation via expanded state vector [x_slow, x_med].
- [ ] **Multi-scale covariance (wavelets)**: full spectral decomposition via MODWT/Daubechies.
- [ ] **Daily PCA**: run PCA on daily returns (shorter lookback, more adaptive to regime changes).
- [ ] **Factor count sweep**: n_factors=10 is default; sweep 5-15 and measure impact on covariance accuracy and downstream portfolio.
- [ ] **JSE eigenvector shrinkage**: turned off by default. Test with `shrink_all_pcs=True`.
- [x] **Non-linear shrinkage** (Ledoit-Wolf 2020 analytical) — `covariance.factor_cov.eig_shrink:
      nonlinear`, applied inside each *full* block of F with the leading eigenvalue kept exactly,
      on the sub-spectrum at `q = (K-1)/(T-1)`. **ON by
      default since 2026-09-20**, as one of the four fields of the "simple model"
      (`specs/archive/eig_shrink_compare.yaml`, `specs/simple_model_compare.yaml`): it does exactly
      what it was aimed at per direction — the bottom-10 eigen-directions of F_char go from a bias
      of 1.36 to 1.16 with the top-10, the market factor (0.99 in stress) and the market-hedge
      cancellation untouched — but the portfolio effect is a fifth of linear shrinkage's
      (`LO minvar tradable` bias 1.136 -> 1.113 against 0.997) at a quarter of its factor-level
      cost (`Factor Bias Min` 0.584 -> 0.532 against 0.227; linear shrinkage was removed, see
      `docs/decisions.md`). It improves QLIKE on three of four
      rows and moves neither Sharpe nor turnover. See the README, "Shrinking a full block of F".
- [x] **Correlation shrinkage of a full block** — `covariance.factor_cov.corr_shrink: delta`
      pulls each full block's correlation matrix a constant fraction toward the identity with the
      variances untouched (`(1 - d) S + d diag(diag(S))`, PSD for free, `d = 1` a diagonal block).
      The third shrinkage of a full block and the only one that is not about the eigenvalue
      spectrum: it composes with `eig_shrink`. **ON by default at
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
      (`gamma_calm_named` / `gamma_calm_pca`, `knot_calm`, `width_calm`): the
      log multiplier gains `-(g_calm - g) wc softplus((x0c - x) / wc)`, so the slope is `g_calm`
      below the calm knot and `g` above it — a concave bend, the shape the calm buckets ask for. **Unset on a block is no calm term at all there, and
      reproduces the linear estimator bit for bit.** What it corrects: with the correlation error above fixed, the market factor's
      forecast bias is 0.52 in the calmest quintile of `r` against 0.99 in the stressed one,
      because the equal-weighted 104-week base F carries stress weeks a calm window's `r ** 1.25`
      does not take out. `scripts/vix_gamma_fit.py` reports the fitted calm-side slope per block.
      **ON by default since 2026-09-20 at `gamma_calm_named: 2.5`, over the NAMED block only** —
      the sub-industries never take it and `gamma_calm_pca` stays unset, so the sub-industry block
      and the residual PCA block keep one straight line on both sides of the knot.
      `specs/simple_model_compare.yaml` is what priced it.
- [x] **Decide the "simple model" defaults** (`specs/simple_model_compare.yaml`, scored
      2026-09-20; **adopted 2026-09-20**). What the 36 rows said: the pair `corr_shrink` +
      `gamma_calm` is the first setting that takes the alpha rows' calm bucket from 0.77-0.81 up to
      0.91-0.96 while leaving their stress bucket at 0.98-1.01, halves minvar's stress
      under-forecast (1.48 -> 1.13), improves QLIKE on all four rows, and costs no Sharpe (it gains
      0.07-0.10 on the minvar rows). The defaults now are `corr_shrink: 0.15`,
      `gamma_calm_named: 2.5` **on the named block only**, `eig_shrink: nonlinear` and
      `factor_model.pca_variance: debiased`; `half_life` stays unset.
      Both unresolved pieces were settled:
      * **the size of delta: 0.15.** The pairwise fit supports 0.10; minvar's own hedge wants
        0.25-0.30 (the cancellation gap -0.80/-0.52 closes to -0.61/-0.53 at 0.25). At 0.25
        minvar's middle buckets over-forecast (0.77-0.93) and the bottom-10 eigen-direction bias
        inverts to 0.75, the failure mode linear LW was rejected for. 0.15 keeps the middle near 1
        and takes about two thirds of the stress gain.
      * **the granularity of the calm exponent: the sub-industries are excluded.**
        They never take `gamma_calm_named`, and `gamma_calm_pca` (`null`) leaves the residual
        PCA block alone, so both of those blocks stay on one straight line and only the market +
        sector + style block is steepened below `r = 1`. That is the fix for `Factor Bias Median`
        1.226 -> 1.331, which was the sub-industries being pushed further into under-forecast by a
        correction aimed at the market's over-forecast.
      Every spec under `specs/` except `champions.yaml`, `champions_vix.yaml` and
      `regression_small.yaml`'s `char macro` row now pins the pre-flip values with a header note.
- [ ] **The calm exponent's granularity, one level up.** Per *block* is reachable
      (`gamma_calm_named` / `gamma_calm_pca`, the sub-industries excluded). What is still coarse is
      inside the named block: the market column alone wants a calm exponent of about 5.0 where the
      market + sector + style core wants 1.74 (`scripts/vix_gamma_fit.py`), so a single 2.5 over 18
      columns is a compromise between two quite different numbers. The market-column split of the
      *body* exponent was scored and removed (`docs/decisions.md`), so a market-only calm exponent
      would have to earn its place on its own; the question is whether per-factor exponents are a
      model or a curve fit.
- [ ] **The named block's stress excess is per sector, not per group.** After the market / tilt /
      industry exponent splits were scored and removed (`docs/decisions.md`), what is left of
      tradable minvar's stress excess sits in the named block's own leading eigen-directions: two
      of five carry 73% of the stress excess and 86% of the top decile's, and both are nearly pure
      *sector* directions (one `sector_Energy`, one `sector_Materials` + `sector_Information
      Technology`), running as a monotone ramp across the VIX buckets (0.80 -> 1.69). The question
      to answer before building anything per sector is whether Energy / Utilities / Real Estate /
      Materials heading four of the five directions is a fact about the market or about a 104-week
      sample covariance of eighteen columns. `three_side_gap.py` table E.
- [ ] **The sub-industry block is under-forecast by a constant, and nothing addresses it.**
      Pooled factor bias 1.315 over the run and 1.46 -> 1.16 from the calmest VIX quintile to the
      most stressed — flat enough to be a *level* error and sloped the wrong way for an exponent
      (which is what `specs/archive/three_gamma_compare.yaml` row D showed by trying one). It is the
      largest single factor-level miscalibration left and it is what holds `Factor Bias Median`
      at ~1.23. What it asks for is a **scale** on that block's variances, or a base F that
      estimates them better — 38 diagonal-only columns from 104 weekly observations, many live
      for only part of the calendar (`factor_cov.apply_live_weeks`) — not another curve in r.
- [ ] **`half_life` is a hand-set constant and has never been fitted.** Wherever it appears —
      `factor_cov.half_life` on `vix`,
      `factor_model.half_life` for recency-weighted PCA — the number was chosen, not estimated.
      Row `G` of `specs/simple_model_compare.yaml` is the only place an EWMA base was priced at all
      and it was rejected (best Sharpe of the nine, worst QLIKE on three of four rows, market
      factor's stress bias 0.99 -> 0.80: it buys the level by making the timing worse). If a
      decaying base is ever wanted, the half-life has to be fitted first, on the same realized
      factor returns `vix_gamma_fit.py` uses.
#### Idiosyncratic variance (D_t)

- [x] **Specific-risk shrinkage (USE4)**: `covariance.idiosyncratic.shrink: group` shrinks each
      name's specific volatility toward its sector x volatility-tercile mean with weight
      `v = 1/(1 + q |sigma - sigma_bar|/Delta)`. Built as an **option**; the default stays
      `shrink: none`. See the README's "Specific-risk shrinkage", `specs/archive/dshrink_compare.yaml` and
      `scripts/stock_bias_deciles.py`.
- [ ] **Decide the D-shrinkage default**: whether `shrink: group` (and at which `q`) should become
      the default, or stay an option. Owner's call; see the Completed entry for what the comparison measured.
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

      A SIC-code fallback for the `Unknown` bucket (175 of 672 names, 12.2% of each weekly
      cross-section from 2012 on) was built, scored and removed (`docs/decisions.md`): it split
      the rows — best on the mean-variance rows, worst on minimum-variance — and the identity fix
      showed the minvar damage was SIC's coarseness, not mis-mapped names.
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
        restricted to those weeks and renormalized. Every factor covariance estimator does it.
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
- [ ] **Tradable `LO minvar`'s tail under-forecast is a D / cross-term problem, not an F exponent**:
      at the new `factor_cov` default (`gamma_named: 1.25`, `gamma_pca: 0.75`) the top-VIX-decile
      forecast bias lands at ~1.00 on the alpha rows but stays at 1.34 on `LO minvar`. That row is
      the one whose predicted variance is *not* dominated by `B F B'` — minvar spends its freedom
      getting the factor exposure small, so D and the cross terms are most of what is left, and no
      exponent on F can reach them. Next: bucket `LO minvar`'s residual variance by the VIX ratio
      the way `scripts/vix_gamma_fit.py` buckets the factor variances, and see whether D wants a
      VIX response of its own (which the estimator deliberately does not have today).

### Factor count / selection (K=10 is likely too many)

- [ ] **Tracy-Widom test**: more refined per-eigenvalue significance test.
- [ ] **Eigenvalue stability across windows**: measure loadings correlation between adjacent rolling windows.
- [ ] **Per-factor IC**: compute IC for each factor individually. Drop factors with IC indistinguishable from zero.

### Return estimation (mu)

- [ ] **Robust update tuning in `macro_kalman`**: sweep `df`, `q_scale` on the IC metric rather than portfolio Sharpe
- [ ] **Kalman burn-in sensitivity**: 26 vs 52 vs 78 weeks
- [ ] **Ensemble mu**: weighted average of multiple return estimators (e.g., `macro_kalman` + `factor_premia`)
- [ ] **Cross-sectional normalization**: z-score mu across assets before feeding to optimizer
- [ ] **Macro-conditioned mu**: condition return estimates on macro regime (VIX level, yield curve slope, credit spreads) → *See Part C above.*

### Controller abstraction (return + covariance feedback)

- [x] **Named correction fields**: the meta-dict channel is gone. `ReturnEstimate` now carries
  `F_correction`, `D_correction`, `Sigma_correction` and `ra_multiplier` as declared fields, `meta`
  is diagnostics only, and `pipeline/backtest.py::apply_cov_corrections` applies them in the loop.
  The two adaptive controllers that emitted them were removed on 2026-09-25 (`docs/decisions.md`);
  the fields stay as an extension point. The *other* direction is decoupled too since the
  alpha-basis rework — see the Completed entry.

The remaining coupling is conceptual, not structural: a return estimator still has to know covariance
semantics to emit an F/D correction at all.

- [ ] **Controller ABC**: new abstraction that wraps both covariance and return estimation, returning a unified `ControlOutput(mu, B, F, D_diag)`. The backtest loop would call `controller.step()` instead of separate estimator calls. This cleanly supports any feedback between return and covariance estimation in one object rather than as corrections passed between two.
- [ ] **Model-predictive control (MPC)**: multi-step lookahead controller that jointly optimizes current weights and anticipated future rebalances. Natural fit for the Controller interface.

#### Calibration of the finished Sigma

- [ ] **Model switching**: pick the covariance model per step (or blend two) on the rolling
      calibration rather than rescaling one model's output. A trailing rescale (the `vra`
      calibration, scored and removed — `docs/decisions.md`) corrects the *level*; a model whose
      Mincer-Zarnowitz slope is 0.3-0.5 is wrong about the *timing*, and no scalar fixes that.

### New covariance estimators

- [x] **Shrunk sample covariance**: built into `sample` / `vix` as `eig_shrink: nonlinear` +
      `corr_shrink` (both default); Ledoit-Wolf linear was scored and removed (`docs/decisions.md`).
      The Tutorial notebook's extending section registers a correlation-free `diag_sample` F as its
      worked example of a custom `factor_cov` component.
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

      **Done, same day** (`specs/exponent_refit_1.yaml` + `specs/archive/exponent_refit_2.yaml`, 60 rows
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

      Stage 2 also scored four instruments at the default — `gamma_market`, `gamma_industry`,
      `regime_method: vix_soft` and a convex named tail — and all failed the same way (each
      improves the first half's tail and overshoots the second's); all four have since been
      removed, see `docs/decisions.md`.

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
      cross-sectional median exposure (0). Priced in `specs/archive/fundamentals_compare.yaml`.

      **Not done.** Earnings yield, leverage and growth. All three are the same join on different
      concepts (`us-gaap:NetIncomeLoss`, `Liabilities`, a year-on-year revenue change), so the
      work is one `_concept_series` call each plus the style definition — the reason they are not
      here is that each needs its own measurement, not that it needs new machinery.

      **What the comparison said** (`specs/archive/fundamentals_compare.yaml`, 2026-09-20, four champion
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
      keep only the residual eigenvalues above lambda+. → *Done one level up as the k-frame's
      `rank: mp` rule, which was scored and removed (`docs/decisions.md`); the residual PCA
      count is a spec constant again.*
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
      under default / `lw` / `eig_shrink`). No eigenvalue shrinkage can reach that. Two candidates
      were tried and removed — the k-frame's James-Stein correction of the leading direction and
      DCC correlations on the factor returns (`docs/decisions.md`) — so this is open again.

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
- [x] **Reused ticker symbols, the fundamentals side — fixed 2026-09-20.** `ticker_to_cik` read SEC's *current* registries, so a recycled symbol returned today's holder's shares, book equity, name and SIC code for a window that belonged to someone else (STI → Solidion rather than SunTrust, SE → Sea Ltd rather than Spectra Energy, PX → Ridgepost rather than Praxair; 16 of the ~145 names the SIC fallback resolved). Identity is now resolved per `(ticker, index-membership window)` and the frame carries `cik` / `name_at_time` / `valid_from` / `valid_to`; a filer whose EDGAR filing history is disjoint from the window is *unresolved* rather than guessed. **41 of 716** superset tickers with a cached filer fail the window test: 8 resolved by a confirmed `TICKER_CIK_OVERRIDES` entry (3 former holders — EQ/IAC/NCRA; 5 successor reincorporations — ASH/ADT/NE/IGT/DNB) and **33 unresolved**, of which 13 have a CIK named in the table awaiting one submissions fetch each (`SEC_USER_AGENT` needed): STI 750556, PX 884905, SE 1373835, TE 350563, LU 1006240, WB 36995, ACT 1578845, KG 1047699, ADCT 61478, BEAM 1042565, DV 730464, SLE 23666, MI 62741. The 20 with no known former CIK: ALTR, APC, CBH, DYN, HMA, LB, LIFE, MMI, MON, MOT, NU, NYX, PD, PLL, POM, S, SII, STR, XL, XOM. See the README's data section. (2026-09-26: all 13 checked against EDGAR and confirmed; BEAM's CIK was a 1997 partnership and is now Fortune Brands/Beam Inc 789073, DV's name corrected to "DeVry Inc". The 2026-09-26 refresh reports 19 recycled tickers unresolved, the list above without XOM.) (Later on 2026-09-26: all 19 confirmed and added, and XOM resolved as a chain; see the item on thin EDGAR history below.)
- [x] **Reused ticker symbols, the price side — measured 2026-09-20, fixed 2026-09-30.** The mechanism is *not* the one recorded here before ("both price histories in one column, splice shows up as an enormous weekly return"). Measured on the recycled set: of the 31 recycled tickers whose membership window reaches into the price panel, **28 hold no prices at all inside their own membership window** — yfinance serves the symbol's *current* holder and nothing else, so the column is one clean company's history, mislabelled. The other 3 (KG, SII, XOM) are also single-company columns, continuous with a maximum internal gap of 2 business days. There is no splice in this set, and the large weekly returns in it (MI +626%, EQ +334%, STI +286%) are inside the new company's own micro-cap history, not at a handover. Consequences, quantified: **26 of the 41 pass `get_clean_universe`** (`max_missing=0.20`, `min_weeks=156`) and enter the estimation cross-section carrying returns from years in which the name was never an index member — while being absent from the years it was. In the `LS minvar unconstrained sic` run all 26 draw **zero weight** (the constituent mask excludes them exactly when they have prices), so the cost today is in the factor-return regression's cross-section and the sector dummy counts, not in the portfolio. **Fix (2026-09-30):** `universe.recycled_price_columns` / `mask_recycled_columns`, applied on load: a `"former"` override's column is blanked (prices and returns) when it holds no price inside the former holder's membership window or keeps trading more than a year past that holder's last EDGAR filing (`fundamentals.former_holders`, cached submissions). All 27 such columns qualify (25 with no in-window price; KG and SII trade to 2026 while King and Smith International stopped filing in 2011): **188.7 column-years**, 26 names out of the 718-name superset (MI was already out). Gate: every number unchanged (max diff 5e-9) — point-in-time eligibility already kept them out of every cross-section; only the weights frames lost the columns. README "Recycled symbols, price side".
- [x] **Interleaved price columns — measured 2026-09-20, fixed 2026-09-21 with a level test.** The splice the item above described does exist, on a *different* set: 32 tickers carry a weekly |return| over 100%, and some of them alternate between two companies' price levels *within the same days*. `pipeline/data/prices.py` now carries `flag_price_discontinuities(prices, window=21, ratio=5.0)`: every close against the median of the surrounding 21 trading days **excluding the day itself**, flagged past 5x, and each flag classified as a **spike** the level reverts across (a bad print) or a **shift** it changes across (a splice or an unadjusted corporate action) — a ticker with both is **mixed**, which is the interleaved-listing signature. `get_clean_universe` gained `max_discontinuities` (0) and `discontinuity_action` (`drop_ticker` | `mask_days`), typed on `DataConfig`; `scripts/price_health.py` prints the report. **20 of 1005 tickers flag**, 9 of them in the 672-name clean universe (TIE, BOL, CFC, AAZ, BMC, PTV, NCC, GME, BKNG); the default `drop_ticker` takes it to **663**, `mask_days` to **665** (it repairs NCC's 48 isolated prints and GME's two squeeze days). Two corrections to what was recorded here before, both from the level test rather than the 90/10 percentile ratio: **PTV's spread is mostly a genuine reverse-split-adjusted decay** from $1.1M to $0.04 over 2011-2017 — only three closes in Feb 2016 are the wrong listing ($0.04 against a $2.00 level), followed by a real shift to $0.025 — and **STI does not flag at all**: its 499 -> 5 path over 2022-2026 is one company's (Solidion's), so STI is purely the *identity* defect of the item above, not a price defect. **The regression baseline moves** with the clean universe: re-baseline deliberately.
- [x] **Unadjusted corporate actions in the cached price panel — found 2026-09-21 by the level test, fixed the same day.** `update_data` appended only the new bars for a ticker it already had. yfinance's `auto_adjust=True` retro-divides every action across the whole series it serves, so after a split (or an ex-dividend) the cached history stayed on the old scale and the file carried a step at the action date — **BKNG's 2026-03-30 25:1** sat in `output/data/prices.parquet` as 4062.14 on 03-27 against 164.70 on 03-30, a -96% weekly return on a name that was an index member that week, and the only current member the 5x test flagged. **The fix is an overlap, not a split calendar**: the incremental fetch now starts `PRICE_OVERLAP_DAYS` (30 trading days) *before* the last cached date and `prices.price_adjustment_report` reads the vendor's adjustment straight off `new / cached` across it — ratio 1 (append as before), a constant `c != 1` (rescale the cached column by `c`, exact for a split and a dividend alike), not constant (the action fell inside the overlap and an earlier run already appended across it, so re-download that column in full and warn). The bundle carries a `price_adjustments` report; a run that rescales or re-downloads **moves the regression baseline** and has to be followed by a deliberate re-save. Measured on the first real run (2026-09-21, updating the 2026-04-15 panel): 655 of 1005 columns needed something — 5 plain rescales (PSX, EQT, EBAY, WMT, COST, all 0.988-0.997) and 650 full re-downloads, 478 factors in (0.9, 1) (the accumulated dividend drift that also made historical market caps wrong), and the real actions in the tail (BKNG 25:1, KLAC 10:1, CVNA 5:1, CRWD 4:1, APH/MNST 2:1, FDX, DD 2.975, reverse splits POM 18x and NCRA 30x). BKNG now runs 161.69 -> 163.89 across 03-30, `scripts/price_health.py --members-only` flags no current member, and the clean universe is 665 (was 663; +BKNG +EMC +GENZ +KVUE, -MI -NFX, where MI is a recycled listing whose splice is in the newly appended bars). The detection limit of the *level* test is unchanged and still worth knowing for panels that predate the fix: a shift of factor r reads as `(r + 1) / 2`, so the 5x test catches 9:1 and up — a 4:1 or 2:1 unadjusted split sits in an old panel unflagged. `scripts/price_health.py --members-only --ratio 1.8` is the wider net (it also picks up PCG's 2019 bankruptcy and GL's 2024 -47% day, both real).
- [x] **Fit caches were not keyed on the data they were fitted to — found and fixed 2026-09-21, the same day the re-download above landed.** A cache key named the *rows and columns* of a window — the dates, the universe, the settings — and never its numbers, so after the 650-column price re-download every cached characteristic panel, idiosyncratic GARCH fit and factor-GARCH fit for the same window was stale and still reachable, and would have been served with no error and no warning. They were cleared by hand that once. Now every key ends in a `cache.array_digest` of the exact slice the fit consumes: the weekly history, the week's daily block and the SPY weeks for a panel (`characteristic_panel.panel_data_digest`), the `(T_d, N)` daily slice for a GARCH refit, the `(T_d, K)` daily factor returns for a factor-GARCH one. One sha1 per fit, a couple of ms against fits measured in seconds — `specs/regression_small.yaml` cold runs 74.5s -> 74.6s across the change, PASS at 0 diff — and it re-keys only the entries whose data actually moved, which is why neither `PANEL_VERSION` nor `FACTOR_GARCH_VERSION` was bumped for it. `scripts/cache_health.py` reports counts, sizes and (for the panels, whose keys it can rebuild) reachable vs orphaned, with `--prune` to reclaim the space; the first run after the change found 766 orphans / 194 MB. The GARCH kinds are counted but not checked: their keys need the window's active sub-universe and fitted factor returns, i.e. a walk-forward.
- [ ] `merge_price_sources` takes the date index from the yfinance frame, so Alpaca rows on dates yfinance lacks are dropped.
- [ ] Alpaca bar dates are derived from the UTC timestamp, not exchange-local; works for 05:00Z daily bars but fragile.
- [ ] yfinance batch download concatenates batches without sorting/deduping index or columns.
- [ ] Silent failures: riazarbi snapshot parsing skips bad files; a failed historical-constituent download shrinks the universe to current members with only a warning; FRED download does no HTTP status check (a 401/429 yields an all-NaN column).

---

## Audit 2026-09-24

The audit (`audit/2026-09-24/REPORT.md`) found defects in accounting, caching,
validation and diagnostics. Fixed in this batch, one commit each, with a test that reproduces the
defect and the regression gate run after every step:

- [x] **A03 GARCH cache key** — keyed on the raw returns, so different factor models on one window
      shared GARCH fits. Now keyed on the residual panel actually fitted; `output/cache/garch`
      cleared and the baseline re-saved from a clean cache. 791321e
- [x] **A12 spec strictness** — unknown keys in a spec section raise, naming the nearest field.
      Every live spec loads; no typo found. 0b1bbe1
- [x] **A16 regression gate** — an index or column change is now a FAIL. e09cc28
- [x] **A15 holdout purge** — selection-window alpha labels that reach the holdout are purged at
      the horizon scored. 9ec3246
- [x] **A07 / A18 / A19 / A14 / A02** — dollar-neutral feasible (and refused with long-only);
      `max_return: 0` means no clip in the characteristic panel; `use_historical_constituents:
      false` honoured; `EW_Bench` averages names with a return; no fabricated first-week 0%.
      94235e1
- [x] **A01 holdings ledger** — the book drifts between rebalances, the solve sees the drifted
      book as `w_prev`, turnover is target minus `pre_trade_weights.parquet`. cde027a (README
      229b5f4)
- [x] **Champions re-run** on the clean cache with all of the above: `GE 1.25 RA3` Sharpe 0.798 ->
      0.841, vol 22.34 -> 21.58, turnover 30.19 -> 30.20, Vol Bias 0.940 -> 0.932, QLIKE 1.284 ->
      1.258; `LO minvar tradable` 0.790 -> 0.793, 13.15 -> 13.10, 29.27 -> 29.34, 0.918 -> 0.920,
      1.571 -> 1.561. Table in the README.
- [x] **FRED key and pins** — the hard-coded default key is removed (it is in git history and must
      be rotated by its owner); `FRED_API_KEY` only. pandas and numpy pinned to their majors.
      34df33b

Deliberately left:

- [x] **Macro Kalman (A04 basis transport, A05 filtered-not-predicted state, A06 daily units)** —
      owner's decision 2026-09-24: disabled in `specs/champions.yaml` (defaults `risk_only`, the six
      alpha rows removed, an `EW` row added); still registered, not repaired, covered by
      `regression_small.yaml` and the standing test's context row. `docs/decisions.md` has the line.
- [x] **Commit index for this section** (current-branch hashes; three earlier references pointed at
      pre-rewrite objects and were repaired 2026-09-25 after the validator's catalog audit, C03):
      audit batch 791321e 0b1bbe1 e09cc28 9ec3246 94235e1 cde027a 34df33b 229b5f4 6dd1bfe;
      verification batch aef8f3d 60c94ab 5532f1d 4844548 d1f7252; availability batch 944f138
      010f0c0 5402cb4 f6fc229 858d51e d2b4cf0 1129bea 87b0070; champion spec 0274dca (macro
      rows removed); constants re-fit 5b65c94 (spec, scripts, artifacts) 0a33771 (rule-1
      defaults) e3e8d5d (rule-2 defaults); data refresh c5af3ff (macro skipped without a FRED
      key); closing batch b16046f 7be84ad 23bbe92 (final champions artifacts); catalog repairs 5ca8b9b 64d508f; run identity 81e79f5; POET/FWL kept as optional c7ea8c2; A17 R1-R3 93bab50 3192308 3804a4d 410c439.
- [ ] **Deployment decision.** The trading node still runs `GE 1.25 RA3` (`macro_kalman`) from
      `main`; the candidate is `LO minvar tradable`. Pending the owner, with the execution layer.
- [x] **POET (A08 double-counted diagonal) — closed 2026-09-30 as measured, not worth fixing.** Owner's decision: leave it out; the windows are too short to estimate a residual correlation matrix. measured 2026-09-30 (`scripts/residual_structure.py`, 83 windows, current defaults): all specific risk is about 3% of the long-only minimum-variance book's variance (4% long-short); its off-diagonal part is about half again in-sample (realised/diagonal 1.52) but the book's residual is over-forecast out of sample (0.82); mean |residual correlation| 0.091 against a noise level of 0.079. With T = 104 weeks and N about 440, a thresholded p^2 matrix is mostly noise, and even a perfect one could move the book's forecast vol by about 1%. The defect stays in the optional code path, documented in the class docstring; POET is in no champion row. Earlier notes follow.
      Owner's decision 2026-09-25: kept as an optional
      component (`POETResidual`), not retired, in no champion row. **Not fixed: the fix is not
      contained in `pipeline/estimation/residual.py`.** `absorb` returns `(B, F, factor_returns,
      loadings)` and the full `D` is kept by its caller, `FactorCovarianceEstimator.estimate`
      (`pipeline/estimation/composite.py`), which passes its own `D_diag` to `CovEstimate`; no PSD
      choice of the extra factors can take their diagonal back out, so using the remaining diagonal
      means changing `absorb`'s return contract *and* the composite. It is also a model decision,
      not a mechanical fix: that `D` is GARCH in the `poet macro` row and has already had the
      specific-risk shrinkage and sector stress applied, and `absorb_into_factors`' remaining
      diagonal is a *sample* residual variance, so substituting it would discard all three. The
      audit's own framing stands: decide whether POET owns the residual covariance (use
      `d_resid`) or supplies a correlation shape scaled to the GARCH marginals (subtract
      `diag(L Lambda L')` from GARCH `D`, floored), then change `absorb` and the composite together.
- [x] **FWL (A11 multi-week realization) — fixed 2026-09-30.** `forward_week_returns` is a dated
      frame and each week's date travels as `week=` through `AlphaBasis`, `CovEstimate` and
      `FactorFit.realize_factor_returns` to the model's `realized_factor_fn`; FWL reads its ETF
      block on that date (None: the first week after the window), the other models ignore it.
      Test in the audit's shape (week 2's 7% recorded as week 2's). Gate 0 diff on every gated
      frame; `fwl macro`'s `factor_forecast.parquet` weeks 2-8 now match the ETF panel on their
      own dates (83/83 steps at w1 and w2, 82/82 at w8).
- [ ] **Execution layer (A13 fractional liquidation, order reconciliation, `trading/`)** — pending
      the deployment decision.
- [x] **Run manifest (A17 stale output reuse)** — done 2026-09-25 (81e79f5). Each strategy writes
      `backtest/manifest.json` last and atomically: resolved spec (sha1), input digests (returns,
      macro, prices, universe, membership, fundamentals, ETF/benchmark returns), code sha1 over
      `pipeline/` and `run_experiment.py`, dependency versions, run record and output hashes. The
      age rule (`MAX_BACKTEST_AGE_DAYS`) is gone: a row is reused only when spec, code and inputs
      match, and the runner prints why each row was reused or rerun; `evaluation:` changes reuse.
      `scripts/regression.py` records and reports identities (information, not a failure).
      README "Run identity". The independent verification found three gaps, closed 2026-09-25:
      **R1** a run owns a complete output set (staged in `backtest.tmp-<pid>`, published whole,
      readers use only manifest-listed files, an unlisted file forces a rerun); **R2** fit caches
      are namespaced by the sources and package versions each kind is fitted by (`FitIdentity`,
      `cache_health.py` reports stale namespaces); **R3** the numerical environment (solvers
      included) is part of reuse, with `--reuse-across-environments` as the explicit override.
      A second verification found **R4**, closed 2026-09-27: the characteristic panel key did not
      cover price levels, which the fundamental styles read (market cap, so `size`, `value`,
      `earnings_yield`, `payout`), so a price-only change (identical returns and filings) served
      stale exposures from a warm cache. Both the exposure and the lagged-panel keys now carry a
      digest of the per-date fundamental style values (`fundamental_values_digest`; t and t-1 for
      a lagged panel); a model without fundamental styles keeps its keys.
      **Remaining limitation:** historical input retention — a manifest fingerprints the inputs, it
      does not snapshot them — it detects that a panel changed but cannot restore the old one, so an
      exact rerun after a vendor refresh is still impossible without an immutable data store.
- [x] **New, found by the fix: a drifted levered book can make the turnover limit infeasible.**
      `GE unconstrained RA2` (gross ~4.4x, no `gross_exposure`) falls back on 2020-03-13 and
      2020-03-27: after the COVID weeks the drifted book is ~5x gross and needs 0.15-0.19 of L1
      just to get back inside +/-2%, before any exit or rebalancing, against a 0.30 limit. The
      fallback now keeps the drifted book. That row's Sharpe 0.789 -> 0.964 is not a result to
      read until this is handled (e.g. exempt forced moves from the turnover budget).
- [x] **Verification batch (`audit/2026-09-24/VERIFICATION.md`)**, one commit each, tests and the
      regression gate between steps, baseline re-saved with a note each time:
      V01 tradability at selection, `backtest.max_stale_weeks` (default 1), stale columns in
      `scripts/price_health.py` aef8f3d; `TICKER_RENAMES` (BK -> BNY), membership history extended
      from the Wikipedia list at each refresh, `last_price_date` in the data dict 60c94ab;
      V02 trade ledger `trades.parquet` (rebalance / exit / limit / unpriced), forced trades outside
      the turnover budget, `Forced Turnover` reported 5532f1d; V03 first rebalance from cash, no
      turnover limit on it 4844548. Champions re-run (table in the README): `GE 1.25 RA3` 0.841 ->
      0.792, `LO minvar tradable` 0.793 -> 0.797, no solver fallbacks anywhere (the item above is
      closed by 5532f1d).
- [x] **Stale-price tolerance.** Superseded by R01 below: the test is now daily, as of each
      rebalance, `backtest.max_stale_days: 1`; the floor holds no stale name on any rebalance.
- [x] **BNY prices.** Refreshed 2026-09-24: the vendor serves `BNY` from 2010-01-04, so the spliced
      column is BNY's own history (BK/BNY level ratio a constant 0.991 on the overlap, the dividend
      adjustment drift); weekly returns continuous across 2026-04-15 and 2026-05-21.
- [x] **Update without a FRED key** skips the macro step with one warning and keeps the cache
      (`store._refresh_macro`); prices, membership and fundamentals still refresh.
- [ ] **Data defects seen in the 2026-09-24 refresh.** (1) 2026-09-22 came back with 73 of ~678
      prices and (2) a lone BRIXX print dated 2026-09-25 extended the panel a day past the last
      trading day: **fixed** by a per-day coverage rule (`data.min_day_coverage`, default 0.5 of the
      median count over the 20 trading days before; `prices.thin_price_days`), applied on collect,
      update and load. The cache was repaired on its first load (2026-03-28, a Saturday BRIXX-only
      row, went too); the panel now ends 2026-09-24, and the next update re-requests 09-22.
      `scripts/price_health.py` prints the last ten days' coverage. (3) Share-class spelling: the
      membership history lists `BRKB` / `BFB`, the prices and the current list `BRK-B` / `BF-B`:
      **fixed** by `config.TICKER_ALIASES`, applied with `TICKER_RENAMES` to both membership
      tables on load. 390 history rows respelled (188 BRKB, 202 BFB, no duplicate snapshot rows);
      BRK-B is now a member in 189 snapshots from 2010-02-26 (was 1), BF-B in 224 from 2006-10-31
      (was 22). A scan of every membership ticker against the price columns with `-`/`.` removed
      found no other variant. The EDGAR windows now use the same mapping: `store._refresh_fundamentals`
      passes its tickers and both membership tables through `rename_tickers` (2026-09-26), so
      BRK-B's window runs from 2010-02-26 and BK's filings are keyed BNY, the panel's symbol. BRK-B
      (68 filings) and BF-B (66) had already resolved as today's holders, so their coverage did
      not change; BNY went from 0 filings to 69.
      (4) `AVB`, looked at 2026-09-24, **left alone**: the cached column is not one scale either.
      It runs 160-171 through 2026-04-15, stops for three months, and resumes at 68.93 on
      2026-07-17 through its last price, 68.14 on 2026-08-24 (a 0.40 step across the gap). No
      return spans the step (the gap swallows it), and the refresh's 2.79x on the one overlapping
      day (`insufficient_overlap`, reported and never acted on, as designed) is the vendor serving
      the dead symbol on yet another scale. AVB's last membership snapshot is 2026-03-17 and it is
      not in the current list: the column is dead. (5) `SEC_USER_AGENT` unset, so the new members got no EDGAR facts: **fixed**
      2026-09-26 by a refresh of the slice with the contact string. BE, CASY, FERG, FLEX, MRVL, P,
      RDDT and VEEV now have 9-69 filings each; the spin-offs FDXF and HONA have their one filing
      so far; COHR, ECHO, LITE, VMRK and VRT were already covered. Casey's needed a resolver fix
      (a ticker still in the index resolves to today's holder of the symbol, whatever its filing
      dates). All 503 current members have filings (492 before); the superset 707 of 1015
      tickers (687 before), 42,708 filings. The remaining thin or stale current members are the
      open item below.
- [x] **Current members with thin EDGAR history, holding-company reorganisations and the 19
      recycled symbols — fixed 2026-09-26** (`pipeline/data/fundamentals.py`, README
      "Fundamentals"). Three changes, one refresh. (1) **Identity chains**: a ticker can resolve
      to a dated chain of filers (`TICKER_CIK_CHAINS`, 23 verified chains: XOM, PSKY, APA, AVGO,
      BLK, CEG, CI, DD, DELL, DIS, DOW, ETN, FOX, FOXA, GOOG, GOOGL, HLT, ICE, IR, MDT, Q, SNDK,
      TT), each link's facts kept inside its dates, each row keeping its own `cik`; an
      `"exchange"` link (one share became one share) shares a split basis, a `"handover"` does
      not, and no link is ever read as a split. `find_reorganisations` proposes chains for
      current members at every refresh (it found XOM and AVGO's 2018 redomicile, both promoted;
      it has nothing left to settle). XOM now has 70 filings (was 1), PSKY 71 (6). (2)
      **Multi-class share counts**: the per-class cover-page counts summed from each filing's
      XBRL instance (`shares_source` = `dei_class_sum`), weighted-average basic as the fallback,
      Berkshire's A at 1,500 B; all 31 current members that had no count now have one. (3)
      **The 19 recycled symbols** plus PARA got confirmed `TICKER_CIK_OVERRIDES` entries (case
      and event date beside each); none needed a chain. Refresh (1015 tickers): 723 with facts
      (707), 43,920 filings (42,708), current members with shares 503/503 (472), member-date
      share coverage averaged over the snapshots 0.676 -> 0.724.
- [x] **DD and DOW, the Dow-DuPont merger — settled 2026-09-26** (`pipeline/data/fundamentals.py`,
      README "Fundamentals"). Owner's decisions, both read off the price panel. (1) **DD is a
      `"ratio"` link**: the `DD` column is one adjusted series from 2010 with no step at the
      2017-09-01 merger, so its prices are in new-company shares; each DuPont share became 1.282
      DowDuPont shares (merger agreement; the cached counts agree: DowDuPont's 2,339.4M issued at
      2017-09-30 less Dow's last 1,223.4M is 1.286 per DuPont share on DuPont's last 867.8M). A new
      `via` value `"ratio"` with `Link.ratio` multiplies the old filer's share counts by the ratio
      and otherwise works as `"exchange"` (a later split restates both links); book equity,
      earnings and every other company total are untouched. DuPont's 2017-07-25 count goes from
      867.8M (its own basis) to 123.6M = 867.8M x 1.282 / 9, the /9 being DowDuPont's 1-for-3 in
      2019 and DuPont's 1-for-3 in 2026; the DowDuPont rows are unchanged (260.0M at 2017-11-06).
      (2) **DOW is Dow Inc alone** (CIK 1751788, from 2019-04-01): the price column starts
      2019-03-20 and Dow Chemical has no price in the panel, so its filings could never produce an
      exposure; the Dow Chemical link is gone (DOW 62 -> 29 filings). Refreshed offline from the
      EDGAR cache (1015 tickers): every other ticker's rows identical; regression gate 0 diff.
- [x] **DD's 2019-06-03 close looks mis-adjusted by the vendor — confirmed and corrected 2026-09-30** (`prices.PRICE_CORRECTIONS`, applied on load; README "Dated price corrections"). Raw closes (yfinance `auto_adjust=False`, its later splits 2.39 on 2025-11-03 and 1:3 on 2026-06-24 undone): DWDP 30.52 on 05-31, DD 76.10 and CTVA 24.81 on 06-03. Right factor 3 x 76.10 / (76.10 + 24.81) = **2.2624**; the vendor recorded a 0.4725 "split", i.e. **2.1164**, so every DD close before 2019-06-03 is multiplied by **1.0690** (not ~1.15: the peer-based estimate below read part of a real day as error). DD's 06-03 return +17.8% -> **+10.2%** (the holder's (DD + CTVA) / (3 x DWDP) - 1), the week +14.0% -> +6.7%. Distribution ratio (one CTVA per three DWDP, then 1-for-3) as announced in DowDuPont's May 2019 8-K; no filing text is cached, so it is not re-read here. Gate: Sharpe moves at most 0.001. Original note: The `DD`
      column jumps +17.8% on 2019-06-03 (70.51 -> 83.07), the first day after DowDuPont's 1-for-3
      reverse split and Corteva distribution (one CTVA per post-split share, completed 2019-06-01).
      The chemical peers in the panel rose +2.6% that day (median of 21; range +0.8% to +4.6%),
      XLB +3.2%, SPY -0.3%, so ~+14% of the move (1.178 / 1.026 = 1.148) has no market behind it:
      the vendor's factor on the closes before 2019-06-03 looks about 13-15% too small. The right
      factor is 3 x DD / (DD + CTVA) at the ex-date, about 2.2 if the June-2019 closes are
      DD ~$70 and CTVA ~$26 (recalled, not in the cache); the panel implies about 1.9. It is not
      clean: DD then lagged XLB by ~9% over 06-04..06-07, so a week-level estimate is only ~1.05.
      The Dow Inc spin (2019-04-01, DD +2.1% vs XLB +1.5%) is adjusted correctly. Nothing flags
      it: `price_health.py` reads a shift r as (r + 1) / 2 = 1.09, far under its 5x default (at
      `--ratio 1.15 --window 41` DD shows 12 scattered flags 2011-2025, `mixed`, one of them
      2019-05-15), and
      `price_adjustment_report` compares the cache with a fresh pull of the *same* vendor series,
      so a vendor-side error is in both. **Fix it would need**: the unadjusted closes (DWDP
      2019-05-31, DD and CTVA 2019-06-03) to pin the factor, then every `DD` close before
      2019-06-03 multiplied by the missing ~1.15 at the data layer (a dated per-ticker correction
      applied on load, not an edit of `prices.parquet`), or a vendor that adjusts it right.
- [ ] **EDGAR identity, what remains after 2026-09-26.**
      * **Mergers through a new holding company are `"exchange"`** where each share of the
        ticker's company became one new share (AVGO 2016, BLK, CI, DIS, ETN, ICE, MDT, PSKY):
        the count jump at the link is kept, but a *later* split restates the earlier filer's
        counts. That matters for AVGO (10:1 in 2024) and ICE (5:1 in 2016), whose price
        columns are split-adjusted across the whole history. Owner to confirm this reading of
        "basis adjustment only for one-for-one reorganisations".
      * [x] **TT and IR — fixed 2026-09-30** (`config.SYMBOL_MOVES`, applied in
        `universe.rename_tickers`; README "Symbols that moved"). On 2020-03-02 Ingersoll-Rand
        plc (CIK 1466258) spun its industrial arm into Gardner Denver (1699150), which became
        Ingersoll Rand Inc and took IR; Ingersoll-Rand plc became Trane Technologies and moved
        to TT (EDGAR: 1466258 renamed 2020-02-24, 8-K 2020-03-02; 1699150 renamed 2020-02-26,
        S-8 2020-03-02). The vendor follows the security (cached `TT` from 2010-01-04 is
        Ingersoll-Rand; `IR` starts 2017-05-12, Gardner Denver's IPO), the membership history
        the symbol. **TT 2010-11..2014-10 was Ingersoll-Rand too**, not another company: on
        2014-11-28 the source switched from today's symbols to the symbols of the day in one
        snapshot (TT -> IR, ANTM -> WLP, ZBH -> ZMH, TFC -> BBT, ...), and IR is absent from
        exactly the snapshots that list TT. Fix: the history's `IR` rows dated before 2020-03-02 become `TT`,
        a snapshot listing TT twice keeps one row (7 rows, 2007-11..2008-05, where Trane Inc
        was also TT). Membership: IR 164 snapshots (2006-10..2009-06, 2014-11..2020-01,
        2020-03..) -> **74** (2020-03-31..); TT 130 (2007-11..2008-05, 2010-11..2014-10,
        2020-02..) -> **213** (2006-10..2009-06, 2010-11..). Gardner Denver's column is no
        longer a member before 2020-03-31. Chains to match: TT = Ingersoll-Rand Co Ltd
        (1160497) -> Ingersoll-Rand plc / Trane Technologies (1466258, `exchange`, open); IR =
        Ingersoll Rand Inc (1699150) alone from 2020-03-02 (a `first` link, so Gardner Denver's
        last 10-K carries into its window). Trane Inc (836102) is no link: its window lies inside
        Ingersoll-Rand's, no price, no XBRL facts. Refresh from the EDGAR cache (no request):
        IR 70 -> **38** filings (27 Ingersoll Rand Inc + 11 Gardner Denver, masked before
        2020-03-02), TT 26 -> **69** (43 Ingersoll-Rand plc + 26 Trane Technologies); every
        other ticker's rows identical, 43,887 -> 43,898 filings. Books (`specs/champions.yaml`):
        the candidate never held IR or TT before; now holds TT on 29 of 332 rebalances,
        2017-04..2019-12, at most 0.52% (mean 0.16%); EW holds TT on 332 rebalances (195).
        Candidate net Sharpe 0.781 -> 0.781, gross 0.811 -> 0.812. Regression gate moved at most
        +0.008 Sharpe (`fwl macro`), baseline re-saved. Still open: the history has no row for
        Ingersoll-Rand in 2009-07..2010-10 under either symbol (16 snapshots, before the
        backtest starts).
      * **No usable numbers despite a confirmed identity**: CBH, DYN, PD (pre-XBRL), HMA (XBRL
        from 2010, window 2006-2007), and the old links of HLT and TT (Ingersoll-Rand Bermuda).
      * **The five `"successor"` overrides** (ASH, ADT, NE, IGT, DNB) use a CIK whose facts start
        years after the window; each could become a chain to its predecessor's CIK.
      * **Class sums, soft spots**: an undimensioned total can itself be one class (News Corp's
        2009-10 filings under FOX/FOXA, before either entered the index); one TKO filing's
        weighted average counts only Class A; 159 of 3,342 cover pages read had no per-class
        count (no instance, or pre-dei). There is no inline-`.htm` fallback; EDGAR's extracted
        instance covered every inline filing read.
      * **PSKY on the price side**: `PARA` is not in `TICKER_RENAMES`, so PARA and PSKY stay two
        price columns (PARA now resolves to Paramount Global for 2022-02..2025-07).
      * Unchanged from before: Q (2025), FDXF and HONA (2026) are genuinely new filers; C's
        company facts ended at the 2026-02-20 10-K on 2026-09-26, recheck on a later refresh.
- [ ] **The 2026 stale names** (HOLX, SATS, CTRA, EA, EQR, AVB) are still without vendor prices after
      the refresh and are no longer in the current constituent list; BK came back as BNY.
- [x] **Availability batch (validator round 2, `REPORT.md` "Independent verification round 2")**,
      one commit each, tests and the regression gate between steps, baseline re-saved with a note:
      before-artifacts of champions and the seven comparison specs preserved under
      `audit/2026-09-24/artifacts/before/` 944f138;
      R01 tradability on the raw daily panel as of each rebalance (`has_current_price`,
      `backtest.max_stale_days`, default 1 trading day, replaces `max_stale_weeks`), the
      held-but-unpriced policy written once in `drift_between` 010f0c0;
      R02 terminal turnover period 5402cb4;
      R03 splice prices only and recompute the renamed names' returns, BNY date corrected f6fc229;
      R04 FRED publication lags (`AVAILABILITY_LAG_DAYS`, `available_macro`,
      `data.availability_lag`) for the VIX scaling and `rate_beta` 858d51e.
      Champions re-run (table in the README, artifacts under `artifacts/after/champions/`):
      `GE 1.25 RA3` 0.792 -> 0.796, `LO minvar tradable` 0.797 -> 0.801; no solver fallbacks; the
      floor holds no stale name. Lag ablation on the floor: without the lag 0.797 / Vol Bias 0.921 /
      QLIKE 1.538, with it 0.801 / 0.923 / 1.526.
- [ ] **BK feed stop.** The cached `BK` column ends 2026-04-15; the BNY ticker change took effect
      2026-05-21, so it does not explain the stop. Investigate per symbol, with AVB, CTRA, EA, EQR
      and HOLX (their feeds stop in April and later; not a blanket "delisted" story).
- [x] **Macro release calendars — done 2026-09-30.** `RELEASE_RULES` (`pipeline/data/macro.py`):
      next business day for the daily series; EIA Wednesday through Tuesday; H.10 Monday through
      Friday; H.4.1 Thursday for Wednesday; initial claims the Thursday after the week-ending
      Saturday, continued claims a week later; CPI 23 business days after month end (never early
      since 2010); federal-holiday roll; `RELEASE_OUTAGES` for the 2025-shutdown claims backlog.
      Checked against ALFRED vintages (claims 65 dates each, H.4.1 42: never early; EIA, H.10 and
      the daily series spot-checked on September 2026 only, ALFRED then refused requests). Every
      reader routed through `available_macro` (VIX covariance, `rate_beta`, SectorStress, `macro`
      factor covariance, `macro_kalman` and `conditional_premia` via the walk-forward, dynamic
      risk aversion, the risk-free rate); `MacroAvailabilityWarning` removed. Gate: `char macro`
      Sharpe 0.794 -> 0.756, `pk macro` 0.821 -> 0.831, `poet macro` 0.815 -> 0.827, `fwl macro`
      0.773 -> 0.755, `char premia` 0.706 -> 0.737, `LO minvar tradable` 0.739 -> 0.741; factor
      rank IC (alpha_metrics) 0.0151 -> 0.0147 on the three PCA macro rows, fwl -0.0095 ->
      -0.0149, char premia 0.0086 -> 0.0091.
- [ ] **Macro revisions / vintages — not modelled.** The panel is FRED's current vintage; claims
      and CPI are read on their first-release day but with today's revised value. Needs ALFRED
      vintage downloads (`realtime_start`/`realtime_end`, or `output_type=4` for first releases).
- [x] **Named-block constants re-fitted on the live model (2026-09-24).** `specs/constants_refit.yaml`
      (5 `corr_shrink` x 4 `gamma_calm_named` x 3 risk-only books), rule stated in its header,
      applied by `scripts/refit_select.py`; per-VIX-bucket bias by `scripts/bucket_bias.py`.
      Rule 1 chose `corr_shrink: 0.0`, `gamma_calm_named: 2.0` (candidate Vol Bias 0.923 -> 0.984).
      Rule 2 (amended the same day, after rule 1's result, because rule 1 did not score the stress
      end or the conditional slope; both in the spec header) chose **0.10 / 3.0**, the defaults
      now: candidate bias all / calm / top decile 0.977 / 0.941 / 1.016, MZ slope 1.13, QLIKE 1.527.
      Applied to the same run, which predates the 2026-09-24 panel repairs. Artifacts under
      `audit/2026-09-24/artifacts/after/constants_refit/` (`selection_rule2.txt`).
- [x] **Stress-end calibration after the re-fit.** With `corr_shrink` off the candidate's top VIX
      decile went 0.99 -> 1.08 and its MZ slope 1.02 -> 1.44; closed by rule 2 (0.10 / 3.0: top
      decile 1.016, MZ slope 1.13). Left over, and not addressed by any constant on the grid: the
      middle of the VIX range, Q3 0.81 / Q4 1.09 on the candidate.
- [x] **Closing batch (2026-09-24)**, one commit each, tests and the regression gate between
      steps, baseline re-saved with a note each time: partial vendor days dropped
      (`data.min_day_coverage`) b16046f; share-class aliases (`TICKER_ALIASES`) 7be84ad; constants
      re-fit rule 2, defaults 0.10 / 3.0, e3e8d5d. Champions re-run on all of it (README table,
      artifacts under `artifacts/after/champions_final/`): `LO minvar tradable` Sharpe 0.801, Vol
      Bias 0.970, calm 0.943, top decile 1.013, MZ 1.13, QLIKE 1.501; no fallbacks; no dead name held.
- [x] **Four old-timing comparisons re-run** (87b0070): `simple_model_compare`, `vix_gamma_compare`,
      `industry_compare` and `corr_eig_compare` ran under the live timing; rankings and artifacts
      under `audit/2026-09-24/artifacts/after/`. `simple_model_compare` reversed on the minvar
      books, which is what led to the constants re-fit (rules 1 and 2).
- [x] **Economics and eligibility batch (2026-09-30)**, one commit per step, gate after each,
      baseline re-saved with a note where numbers moved:
  - [x] **Costs in the P&L** — `backtest.costs` (5 bp per side, a large-cap assumption; 30 bp/yr
        borrow) debited from every ledger trade and the drifted short side (`pipeline/costs.py`);
        `<label>_NET` beside the gross column, `costs.parquet`; the evaluation is net, with
        `Gross Sharpe`, `Cost %/yr`, `Break-even bps`. Gate: gross 0 diff.
  - [x] **A09 point-in-time universe** — history (156 w) and missingness (0.20) per rebalance date
        (`universe.eligible_at`, `backtest.eligibility`); the loaded universe is a superset (674 ->
        718) with only the discontinuity filter over the full sample. `min_price` is off by
        default: adjusted prices put NVDA at ~$0.40 in 2014. About one name a year becomes
        eligible (NFX), 1-33 recent listings wait for 3 years of history; active set -3.7 names
        on average. Candidate (gate) net Sharpe 0.737 -> 0.730.
  - [x] **A14 EW benchmark** — 1/N over the active names at the strategy's rebalances, held with
        drift. Gate: only `EW_Bench` moved (0.842 -> 0.716).
  - [x] **Finding 10, solver validity** — every book checked against every constraint (1e-6);
        fallbacks are the drifted book trimmed, scaled toward cash, or cash, each checked;
        `solver_log.parquet` per rebalance. Gate 0 diff; no solve anywhere failed a check.
  - [x] **A10 partial-week bar** — unfinished last week dropped from every weekly panel (NYSE
        calendar, `trading_calendar.py`), flagged as `data["incomplete_week"]`. The week of
        2026-09-25 dropped (candidate's four days were -1.41%).
  - [x] **Champions rerun, net**: `LO minvar tradable` net 0.777 (gross 0.808), vol 13.13,
        turnover 30.45, forced 0.60, 0.40%/yr cost, break-even 108.5 bp, Vol Bias 0.968, QLIKE
        1.470. `LS minvar unconstrained` falls from first gross (0.893) to 0.799 net (1.20%/yr,
        break-even 44 bp). README *Champions, net of costs*.
- [x] **Delisting returns — measured limitation, not fixed** (no delisting data). Policy
      `backtest.terminal_return: 0.0` (sale at the last price); Shumway (1997) -30% applied to
      every stop is the upper bound: candidate Sharpe 0.777 -> 0.771, max DD -27.40 unchanged
      (only four held stops: HOLX, EQR, AVB, ESRX, 3.3% of book); EW 0.722 -> 0.721. The larger
      survivorship gap stays: 279 membership-history names have no vendor prices at all.
- [x] **Historical classifications — measured limitation, not fixed** (historical GICS needs
      purchased data). `scripts/classification_coverage.py`: 19.8% of active names unclassified
      in 2014, 3.6% in 2026, 12.0% overall. Excluding them (`exclude_unclassified: true`):
      candidate Sharpe 0.777 -> 0.811, vol 13.13 -> 13.15, Vol Bias 0.968 -> 0.969, QLIKE 1.470
      -> 1.432. Kept as a sensitivity; excluding names that later left is its own survivorship bias.
- [x] **Unpriced index members: renamed companies and iShares codes recovered (2026-09-30).**
      Index members with no price within two weeks of the snapshot were a mean of 147 per
      snapshot in 2012, 135 in 2014, 95 in 2017, 58 in 2020, 22 in 2023 (of ~500; 279 of 1,018
      price columns empty). Each unpriced (symbol, window) from 2010 was classified against the
      iShares holdings files the history is built from (riazarbi/sp500-scraper; every row carries
      name, ISIN and price), the EDGAR identity cache, and the price panel. 66 relabels added to
      `config.SYMBOL_MOVES`, each with its CIK, verified by the member's own monthly returns
      against the target column over the old symbol's rows (correlation; `n<3` = too few rows):
      renamed companies MMC->MRSH 0.990, ABC->COR 0.995, PKI->RVTY 0.995, ANTM->ELV 1.000,
      WLP->ELV (n<3), BLL->BALL 1.000, DISCA->WBD 1.000, COG->CTRA 1.000, MYL->VTRS 1.000,
      UTX->RTX 0.999, SYMC->GEN 0.967, NLOK->GEN 1.000, PEAK->DOC 0.988, HCP->DOC 0.974,
      TMK->GL 1.000, HRS->LHX 0.999, PX->LIN 0.998, DPS->KDP 0.998, LB->BBWI 0.999,
      LTD->BBWI 0.973, LUK->JEF 0.999, FB->META 1.000, HCN->WELL 0.994, PCLN->BKNG 1.000,
      COH->TPR 0.999, BHI->BKR 1.000, BHGE->BKR 1.000, MHFI->SPGI 0.997, RE->EG 0.993,
      FLT->CPAY 0.992, WLTW->WTW 1.000, CTL->LUMN 0.993, KORS->CPRI 1.000, CBG->CBRE 1.000,
      JEC->J 1.000, DLPH->APTV 1.000, FI->FISV 0.995, CDAY->DAY 0.979, UA->UAA 1.000 (class A,
      before 2016-04-08), MOT->MSI 1.000, GCI->TGNA 0.999, ZMH->ZBH 1.000, PCS->TMUS 1.000,
      NU->ES (n<3), KFT->MDLZ 0.992, CBS->PSKY 1.000, VIAC->PSKY 1.000, PARA->PSKY 0.967,
      DWDP->DD 0.999, ARNC->HWM 1.000, Q->IQV (n<3, before 2017-11-30); iShares codes before
      2014-03-31 GEC->GE 0.999, ALD->HON 0.999, MWZ->MET 0.999, MX4A->CME 0.994, SLBA->SLB 1.000,
      UUM->UNM 1.000, VISA->V 1.000, LTR->L 1.000, NTH->NOC 0.971, QCI->QCOM 0.999,
      INCO->INTC 0.998 (before 2014-05-30), and the five codes that are another US company's
      symbol, so the member was *priced as that company*: LOM->LMT 0.994, MTZ->MTB 0.997,
      SWG->SCHW 1.000, MPN->MPC 1.000, KTF->MDLZ 0.999 (each old column correlates 0.00..0.40
      with the target). The relabels create no duplicate snapshot rows. Unpriced members per
      snapshot after: 2010 129, 2012 114, 2014 107, 2017 63, 2020 41, 2023 15, 2026 2 (before:
      165, 147, 135, 95, 58, 22, 2). Of the 16,497 unpriced member-snapshots from 2010, 4,105 were
      recovered (62 symbols); 11,524 are gone (194 symbols), 410 need a download (6), 173 are a
      collision (3), 238 are not companies (12), 47 unresolved (2): items below. Fundamentals:
      `LIN`'s chain starts with Praxair (884905 -> Linde plc 1707925, 2018-10-31, exchange), so
      Praxair's filings follow its rows (LIN 34 -> 71 filings); a history symbol relabelled on
      every row gets no filings of its own (`store._refresh_fundamentals`). Refreshed from the
      EDGAR cache, 43,898 -> 42,975 rows: 17 such symbols leave the frame. For ABC, FLT, LB, MMC,
      MOT, NLOK, NU, PARA, PEAK, PKI, RE the same filings are already under the new symbol; ARNC,
      GCI, HCP and MTZ were keyed to today's holder of the old symbol (another company); CDAY's
      Ceridian filings are lost for now, since DAY is in neither SEC ticker file (open: a
      `TICKER_CIK_OVERRIDES` successor row for DAY, CIK 1725057). Every other ticker identical.
      Regression gate (`regression_small`), Sharpe old -> new: pk macro 0.833 -> 0.853,
      poet macro 0.830 -> 0.849, char macro 0.761 -> 0.849, fwl macro 0.762 -> 0.744,
      char premia 0.741 -> 0.719, LO minvar tradable 0.742 -> 0.731, stress minvar 0.561 ->
      0.553, pk ols minvar 0.562 -> 0.558, EW 0.721 -> 0.714, RP 0.727 -> 0.722; baseline
      re-saved. Champions (`specs/champions.yaml`), candidate `LO minvar tradable`: net Sharpe
      0.781 -> 0.757, gross 0.812 -> 0.787, vol 13.13 -> 13.17, max DD -27.41 -> -27.63, Vol
      Bias 0.967 -> 0.967, QLIKE 1.492 -> 1.452, turnover 30.46 unchanged; active names per
      rebalance 2014 348 -> 375, 2015 363 -> 394, 2016 384 -> 414, 2017 399 -> 429, 2018 417 ->
      443, 2019 429 -> 451, 2020 444 -> 461, 2021 453 -> 467, 2022 467 -> 477, 2023 480 -> 487,
      2024 485 -> 489, 2025 491 -> 494, 2026 495 -> 496. It holds the newly priced members at
      5.4% of the book on average (max 18.5%, 273 of 332 rebalances). Others: LS minvar
      unconstrained 0.790 -> 0.763, LS minvar GE 1.25 0.766 -> 0.738, LO minvar unconstrained
      0.739 -> 0.699, EW 0.722 -> 0.716.
- [x] **Rerun after the 2026-12-14 data fixes** (renamed companies fetched, wrong-company
      columns, ISIN-mapped iShares codes; same price panel through 2026-09-24). Champions
      (`specs/champions.yaml`), candidate `LO minvar tradable`: net Sharpe 0.757 -> 0.762, gross
      0.787 -> 0.792, vol 13.17 unchanged, max DD -27.63 -> -27.66, turnover 30.46 -> 30.31, Vol
      Bias 0.967 -> 0.964, QLIKE 1.452 -> 1.450; active names per rebalance 2014 375 -> 380,
      2015 394 -> 395, 2017 429 -> 431, 2018 443 -> 446, 2019 451 -> 455, 2020 461 -> 465, 2021
      467 -> 470, 2022 477 -> 479, 2023 on unchanged. Others: LS minvar unconstrained 0.763 ->
      0.764, LS minvar GE 1.25 0.738 -> 0.748, LO minvar unconstrained 0.699 -> 0.700, EW 0.716
      -> 0.710. Regression gate (`regression_small`) fails as expected (inputs changed), Sharpe
      old -> new: pk macro 0.853 -> 0.840, poet macro 0.849 -> 0.836, char macro 0.849 -> 0.812,
      fwl macro 0.744 -> 0.733, char premia 0.719 -> 0.774, LO minvar tradable 0.731 -> 0.723,
      pk ols minvar 0.558 -> 0.544, stress minvar 0.553 -> 0.536, EW 0.714 -> 0.709, RP 0.722
      -> 0.716; baseline re-saved. (The cache was 75 days old, so a plain `run_experiment.py`
      run takes the staleness gate into an incremental update to today; the rerun restored the
      2026-09-24 panel and refreshed the files' dates so the gate skipped.)
- [ ] **Survivorship: the gone members need purchased prices.** After the relabels, 194
      symbols (11,524 member-snapshots from 2010) are index members the free vendor does not
      serve: acquired, merged, taken private or failed. Per snapshot: 2010 124, 2011 120,
      2012 109, 2013 103, 2014 101, 2015 92, 2016 74, 2017 58, 2018 53, 2019 45, 2020 35,
      2021 29, 2022 21, 2023 13, 2024 10, 2025 4. The largest: IPG (Omnicom, 2025-11), K
      (Mars, 2025-12), JNPR (HPE, 2025-07), HES (Chevron, 2025-07), MRO (ConocoPhillips,
      2024-11), PXD (Exxon, 2024-05), CTXS (taken private, 2022-09), PBCT (M&T, 2022-04), CERN
      (Oracle, 2022-06), XLNX (AMD, 2022-02). Needs a delisted-securities price source (CRSP,
      Norgate, Sharadar/Nasdaq Data Link, EOD Historical Data).
- [x] **Unpriced, recoverable with a download (2026-12-14).** Renamed and still listed, but
      today's symbol was not a column of the panel. The six columns were fetched into the cached
      panel the way an update backfills a new constituent (`store._add_new_tickers`; every
      existing price and return unchanged), then seven `SYMBOL_MOVES` rows relabel the members:
      GPS -> GAP (CIK 39911), ADS -> BFH (1101215), FBHS -> FBIN (1519751), WYND and WYN -> TNL
      (1361658), DV -> CVSA (730464: Adtalem, the TODO's ATGE, renamed itself Covista on
      2026-01-28; `ATGE` returns nothing) and HFC -> DINO (HollyFrontier 48039 into HF Sinclair
      1915657 on 2022-03-14, one share each: 8-K12B that day, 25-NSE 03-15). Monthly returns of
      each member's own iShares price against the new column correlate 1.000 (GPS, ADS, FBHS,
      WYND, DV, HFC) and 0.999 (WYN). 446 member-snapshots from 2010 gain a price (410 + HFC's
      36); unpriced members per snapshot (mean) 2010 130.8 -> 127.8, 2012 114.2 -> 111.4, 2014
      107.2 -> 104.2, 2016 80.2 -> 76.7, 2018 57.7 -> 53.8, 2020 40.5 -> 37.1, 2022 24.0 ->
      23.0; total 12,409 -> 11,963. `DINO`'s identity chain starts with HollyFrontier
      (`TICKER_CIK_CHAINS`). Fundamentals refreshed from the EDGAR cache (the new filers
      fetched), 42,975 -> 43,176 rows: GAP 70, BFH 67, FBIN 60, TNL 67, CVSA 64 (DeVry's, which
      DV held before), DINO 67; GPS, FBHS and DV leave; every other ticker identical. ODP
      (Office Depot, 11 snapshots from 2010) is not recoverable: the filer (CIK 800240, ODP Corp
      since 2020-07) has no listed ticker and the vendor serves nothing, so it joins the
      survivorship list.
- [x] **Columns that hold a different company (wrong prices, not missing ones) — fixed
      2026-12-14.** Comparing every priced member's monthly returns with its own iShares price
      (by ISIN) found members priced from another security's column: 584 member-snapshots from
      2010, per snapshot 2010 9.5, 2011 7.0, 2012 5.2, 2013 5.0, 2014 5.3, 2015 7.0, 2016 5.7,
      2017 2.3, 2018 1.8, 2019 0.9 (BBBY 84, COL 69, HAR 48, WPI 36, GR 30, EP 28, FO 21, GENZ
      15, JCI 80, DD 86, CB 20, BBT 55, QLG 12). After: none.
      * **Collisions, relabelled** (`SYMBOL_MOVES`): TYC -> JCI before 2016-09-30 (the `JCI`
        column is Tyco's security, CIK 833444: 0.999 with Tyco's own price on either side of the
        2012-09 ADT/Pentair spin-offs, 0.55 with Johnson Controls Inc's), ACE -> CB before
        2016-01-29 (0.998 with ACE, 0.71 with Chubb Corp), DOW -> DD before 2017-09-01 (0.999
        with Dow Chemical, 0.82 with DuPont). Each time the relabel wins: the company the history
        wrote (Johnson Controls Inc 53669, Chubb Corp 20171, E. I. du Pont 30554) is gone and
        served by no column, so it was priced with the other company's returns and is lost
        either way; the relabel at least prices the company the column holds. Its rows are
        dropped by an entry with no column (`SymbolMove(..., None, ...)`): JCI and DD before the
        merger, CB before 2010-07-30 (the source wrote ACE as CB for 2010-07..2014-10, so those
        CB rows are ACE already, and Chubb Corp's are folded into them). Moves now match the
        symbol as the history wrote it (`universe.rename_tickers`), so their order does not
        matter; the existing moves give the identical table. DD's identity chain now starts with
        Dow Chemical (29915, exchange) instead of DuPont at 1.282 (`ratio`, now unused). The
        2019-06-03 DD correction is not the missing factor: it is about the Corteva distribution
        after the column became DowDuPont, measured on raw closes, and stays.
      * **BBT -> TFC** before 2019-12-31: BB&T (CIK 92230) renamed Truist; 0.998 with the `TFC`
        column, 0.64 with `BBT` (Beacon Financial, ex-Berkshire Hills). **QLG** dropped: an
        iShares code for QLogic (QLGC, CIK 918386; the `QLG` column is some other security, its
        price ratio to QLogic's wanders 1.20..1.39 in 2010) and the vendor does not serve QLGC.
      * **Recycled, blanked**: BBBY (Bed Bath & Beyond 886158; the column is Beyond Inc), COL
        (Rockwell Collins 1137411), HAR (Harman 800459), WPI (Watson 884629), GR (Goodrich
        42542), EP (El Paso 1066107; the column is Empire Petroleum), FO (Fortune Brands 789073),
        GENZ (Genzyme 732485): correlation -0.23..0.38; verified `"former"` entries in
        `TICKER_CIK_OVERRIDES`, so `universe.recycled_price_columns` blanks them on load (35 of
        35 such columns now). El Paso's and Watson's CIKs file debt reports as subsidiaries to
        2026 and 2020, so the rule now reads the holder's last 10-K/10-Q
        (`former_holders.last_report`), not its last filing; the 27 earlier columns are flagged
        either way.
      Unpriced member-snapshots 11,963 -> 12,121 (+331 blanked, -173 folded). Fundamentals
      refreshed from the cache (new filers fetched), 43,176 -> 43,189 rows: DD 69 -> 70 (Dow's
      filings to 2017-08), EP 60 -> 12 (Empire Petroleum's -> El Paso's), BBT 62 -> 0 (Berkshire
      Hills'; relabelled on every row), COL 38, FO 19, GENZ 9, GR 12, HAR 29, WPI 15 gained;
      every other ticker identical.
- [x] **The membership history drops some members outright — fixed 2026-12-14**
      (`constituents.ishares_membership`). The parser skipped symbols carrying `*` and
      letter-plus-digit codes, how the iShares files wrote about 18 large members until
      2014-02/04. Each file also carries the row's ISIN, so a coded equity row is now mapped to
      the US symbol the same files write for that ISIN, from the file nearest in time: AAPL*,
      WFC*, AIG*, PRU*, FCX*, ADM*, MOS*, TWX*, FB* (-> FB, then META on load), AG4 -> AGN, DC7
      -> DFS, RTN1 -> RTN, USX1 -> X, AEC1 -> AXP, RN7 -> RF, PA9 -> TRV, 8686 -> AFL, 4XS ->
      ESRX, THC1 -> THC, 0R01 -> C (2006-10..2011-04), 6COP -> COV, 3EC -> ETN (2012-12), VX1 ->
      VRTX, GGQ7 -> GOOG (2014-04), BF/B -> BFB/BF-B (2014-11..2015-03). The history was rebuilt
      from the same 229 files the cache came from (the appended 2026-09-24 snapshot kept):
      113,737 -> 115,195 rows, none lost, no snapshot listing a ticker twice; added per snapshot
      2010 16.0, 2011 15.8, 2012 17.8, 2013 18.7, 2014 4.2 (the 12-snapshot mean; the TODO's
      17.5/16.8/18.8/19.6 counted UNS1 and MIL- too, and its 2014 8.5 was per snapshot with a
      drop). Loaded, from 2010: 872 member-snapshots more, 606 priced (Apple, Wells Fargo,
      ...), 266 not (AGN, COV, DFS, RTN, TWX, X: the vendor serves none of them, checked);
      members per snapshot 2010 478.8 -> 494.8, 2013 477.5 -> 496.2, 2014 494.6 -> 498.8;
      priced 2010 346.3 -> 357.3, 2013 371.8 -> 385.2. Fundamentals unchanged.
- [ ] **Membership history, what the ISIN mapping leaves.** (1) Codes whose ISIN the files
      never write under a US symbol stay out: JDS Uniphase as `UNS1` (2006-10..2013-11, 47
      snapshots from 2010; renamed Viavi, so a `VIAV` column would likely hold it — needs an
      explicit row, a fetch and a check) and Millipore as `MIL-` (to 2010-06, gone); before
      2010 EDS-, AT-, APCC-, AHEB GR. (2) Codes that pass as plain symbols and no
      `SYMBOL_MOVES` row covers: `T3W1` (Time Warner Cable, 2009-03..2014-02, 60 snapshots;
      gone), `A60` (2013-10..2014-02), `GAS-2`, `NSM-2`. (3) Under Armour 2016-04..2016-11: the
      files list class A as `UA` and class C as `UAC/C`; both are `UA` after parsing (class C's
      ISIN carries UA from 2016-12), so one row covers both and it is priced from the `UA`
      column, class C. The `SYMBOL_MOVES` UA row (before 2016-04-08 -> UAA) is right only up to
      the class C issue: by ISIN the history's UA is class A (UAA's price exactly) until
      2016-11; a fix needs the parser to keep class C apart (`UA-C`). (4) **A plain re-download
      would change the source.** hanshof/sp500_constituents answers again (ends 2025-08-23), and
      `download_historical_constituents` takes it as the base when it does, which would replace
      these iShares snapshots, and every check made on them, with hanshof's weekly lists. The
      rebuild above parsed the cached files directly. riazarbi also has new files (2026-03-31
      .. 2026-12-10); from 2026-09-30 it writes class shares with a space (`BRK B`, `BF B`),
      which the ISIN mapping now handles.
- [ ] Still open from the report: macro vintage/revision handling, execution timing (the backtest does not simulate trading off an
      unfinished bar), an unadjusted price panel for a point-in-time price floor.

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
      all: of the nine variants `specs/archive/timing_compare.yaml` scored, it was the only one that raised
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
      `null` on either block exponent falls back to it. **Rename**: `gamma_resid` is now
      `gamma_pca`, and the diagnostics column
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
      predicted D. `specs/archive/dshrink_compare.yaml` (4 base rows x {none, q 0.05, q 0.1, q 0.2, q 0.1 +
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
      14.45% annualised) and only a level calibration could fix: the (since removed) `vra` blocks mode
      measures `lambda_D = 1.42`, `lambda_F = 0.99`, and with it the `Specific` share of the frame
      direction gap goes from bias 1.71 to 1.17 — at the cost of the portfolio-level bias (`LO
      minvar` Vol Bias 1.168 -> 1.278, % of steps outside [0.8, 1.25] 20.4 -> 59.9), because
      doubling D in variance changes the portfolio too;
      *performance moves by less than the noise* — Sharpe: `GE 1.5` 0.843 -> 0.830 (q 0.1), `LO`
      0.772 -> 0.771, `LO minvar` 0.813 -> 0.810, `LS minvar` 0.710 -> 0.720; turnover unchanged to
      0.1pp everywhere; Vol Bias unchanged to 0.01. The one consistent improvement is QLIKE, the
      noise-robust loss: `GE 1.5` 1.592 -> 1.570, `LO` 1.597 -> 1.575, `LO minvar` 1.840 -> 1.779
      (1.734 at q 0.2), `LS minvar` 1.772 -> 1.735. A side effect worth knowing: the trace drop
      lowers `mean(D)` and so the Marchenko-Pastur edge, which kept more directions under the
      (since removed) k-frame (Factor Bias Min 0.611 -> 0.732).
      **Recommendation: leave the default at `none`** — the gain is a small QLIKE improvement, the
      per-stock bias it was meant to flatten is second-order next to D's level error, and the level
      error belongs to the calibration step. If a default is wanted anyway, `q: 0.1` is the one to
      take: best or near-best QLIKE on all four base rows, no Sharpe or turnover cost outside noise.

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
      printed as a per-strategy Calibration line. The same commit added Barra's volatility regime
      adjustment as `covariance.calibration: {method: vra}`, scored in
      `specs/archive/vra_compare.yaml` and since removed (`docs/decisions.md`).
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
      per stock, shrunk toward the cross-sectional median, for `garch`.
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
- [x] All 7 return estimators as pluggable classes (factor_kalman, robust_kalman, dual_kalman, robust_dual_kalman, luenberger, bl, risk_only; all but risk_only since removed)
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
