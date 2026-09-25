# After: `simple_model_compare`

Re-run for audit R05, on the code as of commit `34207bd` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/simple_model_compare/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/simple_model_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/simple_model_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/simple_model_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 20:53 local |
| Timing change since the before run | YES — first time under live lagged timing. This spec's `exposure_timing: contemporaneous` pin was removed in 34207bd; the before run (preserved under `audit/2026-09-24/artifacts/before/simple_model_compare/`) was scored under the pre-2026-09-21 contemporaneous convention. The spec's other pins (`pca_variance: sample`, the pre-flip `factor_cov` defaults) are unchanged, so this comparison isolates the effect of the timing fix plus R01-R04 on top of the "simple model" corrections. |

Decision metric: `Vol Bias` from `risk_metrics.parquet` (the headline calibration ratio these
risk-model comparison tables lead with in the README). See `ranking.txt`.
