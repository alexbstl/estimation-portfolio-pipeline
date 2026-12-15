# Before: `corr_eig_compare`

The saved outputs of `specs/corr_eig_compare.yaml` before the availability batch (daily
recency R01, terminal turnover R02, ticker splice R03, macro availability lags
R04), kept so the after-run can be compared against them.

| Field | Value |
|---|---|
| Commit | `1318ca2` (pipeline code identical to `4844548`; later commits touch only `audit/`, `README.md`, `TODO.md`) |
| Spec | `specs/corr_eig_compare.yaml` |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/corr_eig_compare/` |
| Output written | 2026-09-24 18:53 local |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`) |
| Command | `caffeinate -t 3600 .venv/bin/python run_experiment.py specs/corr_eig_compare.yaml --force-backtest --jobs 4` |
