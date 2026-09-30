# Trial ledger: every alpha family tested

A multiple-comparison bar has to count what was actually tried, not only the rows
that survived (audit 2026-09-24, "The selection history is already part of model
development"). This file is that count for the **alpha** side: one row per family
of return signals scored in this project, with the date it was first scored, how
many variants were scored, and what came of it. Append a row *before* a new family
is run (pre-registration), and fill in the result after.

Dates are when the family was first scored (from the git history), not when it was
conceived. "Variants" counts the distinct signals scored, not the portfolio cells
built on each one. Every row was scored on the same sample, so none of them is an
untouched test of any other.

| # | family | first scored | variants | bar | result | where |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Kalman / observer / Black-Litterman family: `factor_kalman`, `robust_kalman`, `dual_kalman`, `robust_dual_kalman`, `luenberger`, `bl` | 2026-03-16 | 6 estimators, many parameter sweeps (not counted at the time) | none pre-registered | no forecast power (pooled factor-forecast corr within 1 SE of 0; asset IC t < 1.1); removed 2026-09-24 | `docs/decisions.md` |
| 2 | Adaptive controllers: `adaptive_filter`, `l1_adaptive` | 2026-03-25 | 2 estimators, nine re-selection rows plus RA sweeps | none pre-registered | negative selection IR vs the floor; `l1_adaptive` factor corr +0.010 +/- 0.019; removed 2026-09-24 | `docs/decisions.md` |
| 3 | Macro Kalman (`macro_kalman`, the deployed alpha) | 2026-03-26 | one estimator, ~10 sweep specs (Lasso, elastic net, window, decay, RA) | none pre-registered | no forecast power (asset IC t < 1.1, selection/holdout rank corr -0.03) and three implementation defects; disabled in the champion spec 2026-09-24 | README *Macro Kalman*; `docs/decisions.md` |
| 4 | Stage A: shrunk long-run factor premia (`factor_premia`) | 2026-09-21 | 1 primary cell (26-row grid: priors x horizon x constraints) | IC t > 2 in both selection halves at h = 2, and Timing t > 2 | not cleared (halves 0.28 / 1.88) | README *Factor premia*; `specs/alpha_stageA.yaml` |
| 5 | Stage B: premia conditioned on a macro/VIX state (`conditional_premia`) | 2026-09-23 | 9 signals | Stage A's | not cleared by any; conditioning subtracts signal | README *Conditional premia*; `specs/alpha_stageB.yaml` |
| 6 | VIX tilt (`VIXtilt`) and plain premia (`FPz`) as standing hypotheses | 2026-09-23 | 2 hypotheses | Bonferroni n = 9 (2.77) for `VIXtilt`, 1.96 for `FPz` | not cleared on history; accruing on new weeks | README *The VIX tilt*; `specs/alpha_vix_tilt.yaml` |
| 7 | Quantile regime detector (lower-tail quantile regression on a macro state) | 2026-09-23 | 4 state sets x 3 horizons x 3 quantiles | none (a diagnostic, not a portfolio signal) | the lower tail is not the forecastable part; no lead on the VIX ratio | `scripts/quantile_regime.py` |
| 8 | Stage C: six annual fundamental premia (`factor_premia` on eleven styles) | 2026-09-24 | 6 signals (3 estimator rows) | Bonferroni n = 6 (2.64), both halves at h = 2 and Timing t | not cleared; no fundamental premium detectable | README *Stage C*; `specs/alpha_fundamentals.yaml` |
| 9 | Stage D: residual momentum (`residual_momentum`) | 2026-09-30 | 1 | Bonferroni n = 3 (2.39) at h = 4, + both halves t >= 1 | not cleared: h = 4 t -1.11, halves -1.53 / -0.09; holdout t 1.02 | `docs/stage_d_preregistration.md`; `docs/stage_d_results.md`; `specs/alpha_stageD.yaml` |
| 10 | Stage D: industry momentum (`industry_momentum`) | 2026-09-30 | 1 | as row 9 | not cleared: h = 4 t 1.31, halves -0.09 / 1.85; holdout t -0.25 | as row 9 |
| 11 | Stage D: earnings drift, SUE (`earnings_drift`) | 2026-09-30 | 1 | as row 9 | not cleared: h = 4 t 0.58, halves -0.14 / 1.07; holdout t 0.50 | as row 9 |

Running total of distinct signals scored with a pre-registered bar (rows 4, 5, 8-11):
1 + 9 + 6 + 3 = **19** (row 6 re-registers one Stage A and one Stage B signal, so
it adds none), on one sample (S&P 500, 2012 onward) whose holdout
(2023-04 on) has now been read once by each of Stages A, B, C, the VIX tilt and
Stage D.
