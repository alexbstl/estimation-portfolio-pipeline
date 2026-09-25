# After: `industry_compare`

Re-run for audit R05, on the code as of commit `34207bd` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/industry_compare/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/industry_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/industry_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/industry_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 21:12 local |
| Timing change since the before run | YES — first time under live lagged timing. This spec's `exposure_timing: contemporaneous` pin was removed in 34207bd; the before run was scored under the pre-2026-09-21 contemporaneous convention. The spec's other pins (`industries: false` base, the four-style set, `pca_variance: sample`, pre-flip `factor_cov` defaults) are unchanged. |

Decision metric: `Factor Bias Max` from `risk_metrics.parquet` — the number the README cites for
this spec's one crisp rejection (`industry_cov: full`, 21.6 against 2.0 for the diagonal block).
The broader adoption decision (sub-industries + `rate_beta` on 2026-09-19) rested on a residual
co-movement ratio not present in these tables. See `ranking.txt`.
