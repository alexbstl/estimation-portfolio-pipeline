# After: `corr_eig_compare`

Re-run for audit R05, on the code as of commit `34207bd` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/corr_eig_compare/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/corr_eig_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/corr_eig_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/corr_eig_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 21:18 local |
| Timing change since the before run | YES — first time under live lagged timing. This spec's `exposure_timing: contemporaneous` pin was removed in 34207bd; the before run was scored under the pre-2026-09-21 contemporaneous convention. The spec has no other pins against the current defaults. |

Decision metric: `MZ Slope` from `risk_metrics.parquet` — the header names `MZ Slope` and `% Out` as
the two metrics that expose unrewarded week-to-week variation, the overfitting concern this
instrument (`corr_eig_shrink`, off by default) is scored on. See `ranking.txt`.
