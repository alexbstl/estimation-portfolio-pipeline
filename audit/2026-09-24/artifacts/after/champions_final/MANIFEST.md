# After: `champions_final`

The closing run of the 2026-09-24 audit batch: `specs/champions.yaml` (the risk-only book set) on
the repaired panel and the rule-2 constants.

| Field | Value |
|---|---|
| Commit | `e25c815` (the run was made under `dc06d82`, rewritten to `e25c815` when the commit trailer was corrected; identical tree) (the code that produced these files) |
| Spec | `specs/champions.yaml` |
| Data panel end | 2026-09-24 (last index of `output/data/prices.parquet` after the partial-day repair: 2026-03-28, 2026-09-22 and 2026-09-25 dropped; no download) |
| Membership | `BRKB` / `BFB` mapped to `BRK-B` / `BF-B` (`config.TICKER_ALIASES`) |
| Defaults in force | `factor_cov.corr_shrink: 0.10`, `gamma_calm_named: 3.0` (constants re-fit rule 2), `eig_shrink: nonlinear`, `data.min_day_coverage: 0.5`, `backtest.max_stale_days: 1`, `data.availability_lag: true` |
| Command | `caffeinate -t 3600 .venv/bin/python run_experiment.py specs/champions.yaml --force-backtest --jobs 4` |
| Solver fallbacks | none |
| Dead-name check | the candidate holds no name without a daily price within `max_stale_days` of the rebalance: 0 of 332 rebalances |

## Files

- `metrics.parquet`, `risk_metrics.parquet`: copied from `output/backtest_compare/champions/`.
- `bucket_bias_candidate.csv`: per-VIX-bucket bias sqrt(mean(r^2/s2)) and QLIKE of `LO minvar tradable`
  (`scripts/bucket_bias.py` convention, first held week, buckets cut on the candidate's VIX ratio).
- `champions_table.csv`: the README table (Sharpe, vol, turnover, forced, Vol Bias, calm-quintile and
  top-decile bias, MZ slope, QLIKE, % Out) for every row.

## Per-row observations (added 2026-09-25, catalog audit C01)

`<strategy>/backtest/` holds risk_diagnostics.parquet, oos_returns.parquet, oos_weights.parquet, trades.parquet for every row, so `scripts/refit_select.py --rule 2` and `scripts/bucket_bias.py` regenerate from this directory (point them at this directory, which mirrors the run layout). Input identity (sha1 prefix of the cached parquet files at the time of the run): `prices` 0600d5b5ab15, `returns_daily` d1e5b2417679, `returns_weekly` da89d13c20ca, `macro` 9a5a8e379f52. A17 stays open: this is a fingerprint, not an immutable snapshot.
