# After: `exposure_timing_compare`

Re-run for audit R05 (independent reproducibility of model-ranking claims), on the code as of
commit `34207bd` — after causal tradability (R01), terminal turnover (R02), ticker splice (R03) and
FRED publication lags (R04), and after the four now-unpinned specs were switched to live exposure
timing. Compare against `audit/2026-09-24/artifacts/before/exposure_timing_compare/`.

| Field | Value |
|---|---|
| Commit | `34207bd` |
| Spec | `specs/exposure_timing_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/exposure_timing_compare/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`, cached, no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/exposure_timing_compare.yaml --force-backtest --jobs 4` |
| Output written | 2026-09-24 20:26 local |
| Timing change since the before run | None. This spec pins `exposure_timing` explicitly on both rows of every pair (`contemporaneous` and `lagged`) and was never affected by the 34207bd unpin — it already exercised the live lagged timing in the before run, as one half of a two-way comparison. |

Decision metric (per the spec's header): `Vol Bias` from `risk_metrics.parquet`, read on the four
base rows before the portfolio table. See `ranking.txt` for the before/after comparison.
