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
