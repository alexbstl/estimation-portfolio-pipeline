# Stage D: results

Pre-registration: [`stage_d_preregistration.md`](stage_d_preregistration.md).
Spec: `specs/alpha_stageD.yaml`. Source table: `scripts/source_table.py
output/backtest_compare/alpha_stageD` (selection only; the holdout columns only
with `--read-holdout`).

## 1. The selection-window verdict (written before the holdout was read)

Asset-level IC (Spearman, `mu` against the compounded return of the next `h`
weeks), Newey-West t at 4 lags; selection window = rebalances before
2023-04-01 purged at `h`; halves split at the midpoint by count. TC = mean
transfer coefficient on the selection window. Rows at `LO minvar tradable`
constraints, RA 3, biweekly; 237-241 rebalances.

| signal | h | IC | t | IC H1 (t) | IC H2 (t) | TC |
| --- | --- | --- | --- | --- | --- | --- |
| residual momentum | 1 | -0.0021 | -0.49 | -0.0013 (-0.20) | -0.0029 (-0.52) | 0.44 |
| | 2 | -0.0036 | -0.87 | -0.0047 (-0.76) | -0.0026 (-0.46) | 0.44 |
| | **4** | **-0.0056** | **-1.11** | **-0.0106 (-1.53)** | **-0.0006 (-0.09)** | 0.44 |
| | 8 | -0.0054 | -0.96 | -0.0074 (-1.01) | -0.0035 (-0.41) | 0.44 |
| industry momentum | 1 | +0.0027 | 0.62 | +0.0053 (0.87) | +0.0000 (0.00) | 0.52 |
| | 2 | +0.0059 | 1.32 | +0.0010 (0.16) | +0.0107 (1.68) | 0.52 |
| | **4** | **+0.0073** | **1.31** | **-0.0006 (-0.09)** | **+0.0152 (1.85)** | 0.52 |
| | 8 | +0.0121 | 1.78 | +0.0036 (0.39) | +0.0206 (2.15) | 0.52 |
| earnings drift | 1 | +0.0037 | 1.07 | +0.0040 (0.75) | +0.0034 (0.76) | 0.54 |
| | 2 | +0.0025 | 0.74 | +0.0027 (0.53) | +0.0024 (0.49) | 0.54 |
| | **4** | **+0.0025** | **0.58** | **-0.0009 (-0.14)** | **+0.0059 (1.07)** | 0.54 |
| | 8 | +0.0045 | 0.80 | -0.0015 (-0.16) | +0.0104 (1.56) | 0.54 |

**The bar** (h = 4): (a) selection t >= +2.39 and (b) positive with t >= 1 in
both halves.

| signal | (a) t >= 2.39 | (b) both halves positive, t >= 1 | verdict |
| --- | --- | --- | --- |
| residual momentum | -1.11: no | -1.53 / -0.09: no | **fail** |
| industry momentum | 1.31: no | -0.09 / 1.85: no | **fail** |
| earnings drift | 0.58: no | -0.14 / 1.07: no | **fail** |

**No signal passes at the source.** By the pre-registration the portfolio step
is therefore not run for any of them, and no variant is added.

Checks that the signals were live, not degenerate (no returns involved): all
three give a distinct `mu` to every one of the ~437 active names at every
rebalance; the SUE is live for 83-95% of active names on most dates.

One procedural note. `run_experiment.py` prints a `SELECTION vs HOLDOUT`
portfolio block at the end of every run, and its last lines (Sharpe, IR and
drawdown in both windows for the three rows) were on screen before this
verdict was written. No source-level holdout number had been computed or seen,
and the verdict above is a function of the selection-window IC alone.

## 2. The holdout, read once (after the verdict above was committed)

`scripts/source_table.py ... --read-holdout`; 2023-04-01 on, 87-91 rebalances.

| signal | IC t, h = 1 / 2 / **4** / 8 |
| --- | --- |
| residual momentum | 1.30 / 0.97 / **1.02** / 0.67 |
| industry momentum | 0.13 / 0.04 / **-0.25** / -0.50 |
| earnings drift | 1.43 / 0.01 / **0.50** / 0.60 |

Nothing in the holdout clears 2.39 either, and none of it is used to choose
anything. Residual momentum turns positive where it was negative in-sample;
industry momentum, the strongest in-sample (h = 8 t 1.78, second half 2.15),
turns negative. Signs that flip between samples are what noise looks like.

## 3. Portfolio context (not a result: the source bar failed first)

The portfolio step was not run (no signal passed). The Section 1 rows at RA 3,
for the record:

| row | IR vs `LO minvar tradable`, selection / holdout | Sharpe, selection / holdout | avg / forced turnover per rebalance (%), selection |
| --- | --- | --- | --- |
| residual momentum | -0.514 / 0.230 | 0.600 / 0.962 | 32.2 / 1.00 |
| industry momentum | -0.054 / 0.550 | 0.710 / 1.203 | 32.3 / 1.13 |
| earnings drift | 0.011 / 0.281 | 0.714 / 0.931 | 32.5 / 1.31 |
| `LO minvar tradable` (floor) | — | 0.783 / 0.921 | 30.5 / 0.62 |
| `EW` | 0.124 / 0.521 | 0.650 / 1.040 | 4.1 / 0.09 |

On the selection window no signal row beats EW against the floor, and all three
are below the floor's own Sharpe. `scripts/alpha_signal.py` (holding horizon
h = 2, full sample) agrees: IC t -0.37 / 1.23 / 0.59, TC 0.44 / 0.52 / 0.54.

## Verdict

**Stage D is closed as a failure to clear its bar.** Residual momentum, industry
momentum and post-earnings drift — three of the best-documented stock-level
anomalies — carry no detectable forecast of the next four weeks' return in the
S&P 500 over 2014-2023 once hedged against this risk model, and the holdout
does not disagree. Nothing further is run on any of them.
