# After: `exponent_refit_1`

Re-run for audit R05, on the code as of commit `34207bd` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/exponent_refit_1/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/exponent_refit_1.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/exponent_refit_1/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/exponent_refit_1.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 20:35 local |
| Timing change since the before run | None. This spec has no `exposure_timing` pin at all — row `A` IS the schema default, which was already `lagged` (since 2026-09-21) when the before run was taken. Both runs are under lagged timing. |

Decision metric (per the spec's pre-registered criteria): `% Out [0.8,1.25]` from
`risk_metrics.parquet` (lowest is best), one of several named criteria (the others — calm/stress
VIX-bucket bias by calendar half, `MZ Slope`, `Factor Bias Median` — are not columns of the
aggregate risk table and are not reproduced here). See `ranking.txt`.
