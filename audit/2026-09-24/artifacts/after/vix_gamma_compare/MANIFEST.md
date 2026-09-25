# After: `vix_gamma_compare`

Re-run for audit R05, on the code as of commit `34207bd` — after causal tradability (R01), terminal
turnover (R02), ticker splice (R03) and FRED publication lags (R04). Compare against
`audit/2026-09-24/artifacts/before/vix_gamma_compare/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/vix_gamma_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/vix_gamma_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/vix_gamma_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 21:01 local |
| Timing change since the before run | YES — first time under live lagged timing. This spec's `exposure_timing: contemporaneous` pin was removed in 34207bd; the before run was scored under the pre-2026-09-21 contemporaneous convention. The spec's other pins (pre-flip `factor_cov` defaults) are unchanged. |

Decision metric (per the spec's header — "What to read: `MZ Slope` is the target"): `MZ Slope`
from `risk_metrics.parquet`. See `ranking.txt`.
