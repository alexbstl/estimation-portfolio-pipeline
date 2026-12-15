# After: `fund_risk_compare`

Re-run for audit R05, on the code as of commit `1129bea` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/fund_risk_compare/`.

| Field | Value |
|---|---|
| Commit | `1129bea` |
| Spec | `specs/fund_risk_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/fund_risk_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/fund_risk_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 20:43 local |
| Timing change since the before run | None. This spec has no `exposure_timing` pin at all — row `A` IS the schema default, which was already `lagged` (since 2026-09-21) when the before run was taken. Both runs are under lagged timing. |

Decision metric (per the spec's header — "THE BAR FOR DEFAULT-ON... the minvar rows' QLIKE
better"): `QLIKE` from `risk_metrics.parquet`. See `ranking.txt`.
