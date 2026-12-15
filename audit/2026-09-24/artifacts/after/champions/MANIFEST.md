# After: `champions`

The saved outputs of `specs/champions.yaml` after the availability batch, to
compare against `../../before/champions/`.

| Field | Value |
|---|---|
| Commit | `858d51e` (the code that produced these files) |
| Spec | `specs/champions.yaml` (unchanged since the before-run) |
| Files | `metrics.parquet`, `risk_metrics.parquet`, copied from `output/backtest_compare/champions/` |
| Data panel end | 2026-09-18 (last index of `output/data/prices.parquet`; same cache as the before-run, no download) |
| Command | `caffeinate -t 3600 .venv/bin/python run_experiment.py specs/champions.yaml --force-backtest --jobs 4` |
| Solver fallbacks | none |

## Code changes since the before-run (`1318ca2`)

- `010f0c0` R01: tradability read on the raw daily panel as of each rebalance
  (`has_current_price`, `backtest.max_stale_days`, default 1 trading day),
  replacing the weekly `max_stale_weeks` test.
- `5402cb4` R02: `ledger_turnover` adds a terminal, partial period from the
  last rebalance to the end of the returns; the mean includes it.
- `f6fc229` R03: ticker splice on prices only, renamed names' returns
  recomputed (0 diff here: BNY has no cached prices yet).
- `858d51e` R04: FRED `vix` and `treasury_10y` read one business day late
  (`available_macro`, `data.availability_lag`, default true).
