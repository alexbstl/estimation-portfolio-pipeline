# Stage D: three stock-specific signals, pre-registered (2026-09-30)

Written and committed before any of the three signals below had been computed,
before any code that computes them existed, and before any IC, return or
portfolio of them had been looked at. The spec that scores them is
`specs/alpha_stageD.yaml`; its header restates this file.

## Why this exists

Stages A to C asked whether the risk model's own columns (A), those columns
conditioned on a macro/VIX state (B), or six accounting characteristics priced as
factors (C) carry a detectable expected return in this universe. None cleared its
bar. Every one of them was a *factor* signal: `mu = X pi`, a premium per column.
Stage D asks the question one level down, of three signals with a long published
record that are about the *stock*, not about a column of the risk model:

| # | estimator | signal | source |
| --- | --- | --- | --- |
| 1 | `residual_momentum` | the stock's own residual return over the past year | Blitz, Huij & Martens (2011) |
| 2 | `industry_momentum` | its GICS sub-industry's return over the past six months | Moskowitz & Grinblatt (1999) |
| 3 | `earnings_drift` | standardized unexpected earnings, for 60 trading days after the filing | Bernard & Thomas (1989); Foster, Olsen & Shevlin (1984) |

The expected sign of every one is **positive**: a high value predicts a high
return over the following weeks.

## Conventions shared by all three

* **Point in time.** At a rebalance date `t` every input is dated `<= t`.
  Week `t` is the week ending on the rebalance date; its return is known at the
  rebalance (the backtest's training window already ends on it).
* **The universe** is the backtest's active sub-universe at `t` (index member,
  enough data, tradable), exactly as for every other estimator.
* **From raw signal to `mu`**, identically for the three:
  1. `z` = the raw signal over the active names, clipped at **median +/- 3
     robust SD** (robust SD = 1.4826 x the median absolute deviation), then
     rescaled to mean 0 / SD 1; a name with no value gets 0, the
     cross-sectional mean. *(Amended 2026-09-30, before any signal was scored;
     see "Amendment 1" at the end. The original text named
     `characteristics.winsorize_and_standardize`, which clips at the raw mean
     +/- 3 SD.)*
  2. `mu_i = IC_prior * sigma_i * z_i` (Grinold's "alpha = IC x volatility x
     score"), with `IC_prior = 0.02` and `sigma_i = sqrt(D_ii)`, the risk
     model's weekly specific volatility at `t`. So `mu` is a one-week residual
     alpha in the same weekly units as every other estimator's.
  3. `mu` is residualised by a plain cross-sectional OLS against the risk
     model's exposures `B` at `t` (`characteristics.orthogonalize`), so that
     `B' mu = 0`: the signal carries no factor bet the risk model prices.
     **Exception, signal 2**: industry momentum is residualised against every
     block of `B` *except* the sub-industry block (market, sectors, styles,
     residual PCs). The sub-industry is itself a risk factor, so signal 2 is by
     design a **factor-timing signal on the industry block**: its `mu` lives in
     exactly the columns the other two are cleaned of. That is stated here
     rather than discovered later.
* **No factor forecast.** None of the three forecasts in factor space, so
  `ReturnEstimate.factor_forecast` is None and the factor tables are empty. The
  asset-level IC is the measurement.

## The three signals

**1. Residual momentum** (Blitz, Huij & Martens 2011). The residual is the
characteristic model's own, under the live `lagged` exposure timing:

    e_{i,s} = r_{i,s} - X_{i,s-1}' f_s

over the characteristic block (market, sectors, styles, sub-industries), i.e.
the residual of the weekly cross-sectional regression *before* the residual-PCA
stage. It is read off the window's `CovEstimate` (the exposure path and the
factor returns), not re-estimated. Then

    RM_i = sum_{s = t-52 .. t-4} e_{i,s}  /  sd_{s = t-52 .. t-4}(e_{i,s})

49 weeks, skipping the four most recent weeks `t-3 .. t` (the last month). A
week counts only if the name was in that week's regression (a non-zero
market exposure in the path); a name needs at least 40 of the 49 weeks, or it
has no value. The residual PCs are not taken out of `e` here; they are taken
out of `mu` by step 3 above, which residualises against all of `B`.

**2. Industry momentum** (Moskowitz & Grinblatt 1999). For each GICS
sub-industry (the `industry` column of `constituents`, today's classification,
the same survivorship caveat as the risk model's sub-industry block):

    IM_g = sum_{i in g} cap_i R_i / sum_{i in g} cap_i
    R_i  = prod_{s = t-26 .. t-1} (1 + r_{i,s}) - 1

over the active names at `t` in that sub-industry: a **cap-weighted**
buy-and-hold return, with each name's weight its market capitalisation at week
`t-27`, the start of the span (price x shares from the latest filing, the
number the `size` style uses). A name with no market cap takes the median cap of
its sub-industry's names that have one; a sub-industry where no name has one is
**equal-weighted**. 26 weeks, skipping the current week `t`. A sub-industry
with fewer than 5 active names (the risk model's `industry_min_members`) gives
its names no value. Every stock gets its sub-industry's `IM_g`.

**3. Earnings drift** (Bernard & Thomas 1989; Foster, Olsen & Shevlin 1984).
Standardized unexpected earnings, from the cached EDGAR company facts (no new
download), through the same identity chains as `fundamentals.parquet`:

    SUE_q = (EPS_q - EPS_{q-4}) / sd(EPS_{k} - EPS_{k-4},  k = q-8 .. q-1)

* `EPS_q` is diluted EPS for fiscal quarter `q`
  (`us-gaap:EarningsPerShareDiluted`, a three-month fact from a 10-Q or 10-K),
  as first reported. **Fallback**: where a quarter has no diluted EPS,
  `NetIncomeLoss / WeightedAverageNumberOfDilutedSharesOutstanding` for the same
  three months. The fourth fiscal quarter is rarely tagged on its own, so where
  it is absent it is the fiscal year's value (10-K) minus the nine-month
  year-to-date value (the Q3 10-Q).
* Splits: first-reported EPS before and after a split are on different
  bases, so each quarter is put on one basis by the split history read off
  the diluted share counts (`fundamentals._split_ratio` on consecutive quarters,
  the same rule `split_adjust_shares` uses). SUE is a ratio of EPS differences,
  so the common factor cancels and only splits *between* the quarters being
  compared enter it: no later information reaches a SUE.
* Seasonal differences need the same quarter one year earlier (period end
  330..400 days before). The standard deviation needs **at least 6 of the prior
  8** seasonal differences (sample SD) and is not formed across a change of
  filer in an identity chain: each filer's history stands alone.
* **Dated by the filing date** of quarter `q`'s own filing. EDGAR's `filed`
  has no time of day, so a filing is usable from the first trading day after
  it. The signal is **live for 60 trading days** from then (the trading days
  of the daily return panel), then zero: at `t` a name's value is the SUE of its
  latest filing with `1 <= trading days in (filed, t] <= 60`, else none.

## What is measured, and the bar

* **Primary horizon h = 4 weeks.** h = 1, 2 and 8 are reported as secondary
  and do not enter the verdict.
* **The IC** is `alpha_diagnostics`' asset-level IC: per rebalance, the
  Spearman correlation between the `mu` the optimizer was handed and the
  compounded return of the following `h` weeks; mean over rebalances, Newey-West
  t at 4 lags.
* **Windows.** Selection: rebalances before `holdout_start = 2023-04-01`, purged
  at the horizon (`window_masks`: a date is kept only if `d + h` weeks is before
  the cut). Halves: `window_halves`, the purged selection split at its midpoint
  by count. Holdout: 2023-04-01 on.
* **The bar.** A family of three, so Bonferroni `multiple_comparison_bar(3)` =
  **2.39**. A signal **passes at the source** only if both:
  - (a) its IC at h = 4 on the selection window has NW **t >= +2.39**; and
  - (b) its IC at h = 4 is **positive with t >= 1 in both selection halves**.

  The sign is fixed by the literature, so a negative IC past the bar is reported
  as a finding and is not a pass.
* **The holdout** is read **once**, after the verdict on the selection window
  is written down, and reported. It is not used to choose anything.
* **Also reported** (context, not the bar): the transfer coefficient on the
  selection window, the IC by horizon, and the portfolio numbers of the rows
  below.

## The rows

Scored at `LO minvar tradable` constraints — `meanvar`, long only, max
position 2%, no gross cap, turnover limit 0.30, biweekly, default risk model —
with the signal's `mu`:

| row | `returns.method` | RA |
| --- | --- | --- |
| `RM LO RA3` | `residual_momentum` | 3 |
| `IM LO RA3` | `industry_momentum` | 3 |
| `ED LO RA3` | `earnings_drift` | 3 |
| `LO minvar tradable` | `risk_only`, `minvar` (the floor) | — |
| `EW` | `strategy: equal` | — |

`evaluation.holdout_start: "2023-04-01"`, `extra_benchmarks: ["LO minvar tradable"]`.

## The portfolio step: only for a signal that passes

For each signal that passes at the source, and for no other: the same `mu` at
the same constraints with **RA in {2, 3, 5}** (the RA 3 cell is the row
already above; RA 2 and RA 5 are added in a second, dated section of the spec,
leaving the first untouched). Scored by **IR against `LO minvar tradable` on the
selection window**, with turnover and forced turnover; then the holdout, once.
All three RA cells are reported; none is promoted. **No other variants** — no
other horizon, IC prior, lookback, weighting or constraint set is run for any
of the three signals, whatever the results.

## Trial ledger

The three are appended to `docs/trial_ledger.md`, which the project did not
have: it is created in the commit after this one, listing every alpha family
tested so far, so that a later bar can count them.

## Amendment 1 (2026-09-30): the winsorisation is median/MAD, not mean/SD

Made after building the quarterly SUE panel (`pipeline/data/earnings.py`) and
looking at its distribution, and **before any of the three signals had been
computed at a rebalance date or compared with any return**. Nothing about the
signals' relation to returns was known when it was made.

The panel carries EDGAR tagging errors that no rule upstream catches: Hartford's
2014Q4 diluted EPS is tagged as 860,000 dollars (SUE 1.1 million), Halliburton's
2021Q3 as 260,000, ConocoPhillips' derived 2018Q4 as 5,318; 11 of 35,664 SUEs
exceed 100 in absolute value. `winsorize_and_standardize` clips at the *raw*
mean +/- 3 SD, and its own docstring says a single enormous value inflates the SD
it is measured against and barely moves: with one SUE of 1e6 live in a
500-name cross-section, every other name's z collapses to the same number, and
for the 60 trading days that value is live the signal is a constant. That is a
failure of the guard, not a property of the signal, and it would have decided
the result on the handful of dates such a value is live.

So step 1 clips at the **median +/- 3 robust SD** (1.4826 x MAD, the normal-
consistent scale) instead, which one bad value cannot move, and then
standardizes to mean 0 / SD 1 as before. It applies to all three signals
identically, so the family is still three signals treated alike; nothing else in
this file changes. A cross-section whose MAD is zero (more than half the names
at one value) falls back to the SD for the scale.
