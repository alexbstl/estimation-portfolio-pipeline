# After: `constants_refit`

The named-block constants `factor_cov.corr_shrink` and `gamma_calm_named`,
re-fitted on the live (lagged-exposure) model. The question, the base and
the selection rule are in the header of `specs/constants_refit.yaml`, written
before the run.

| Field | Value |
|---|---|
| Commit | `98f4c85`, with `specs/constants_refit.yaml`, `scripts/refit_select.py` and `scripts/bucket_bias.py` as committed next (not yet committed when run; no pipeline code differs) |
| Spec | `specs/constants_refit.yaml`: 5 `corr_shrink` x 4 `gamma_calm_named` x 3 risk-only books = 60 rows |
| Data panel end | 2026-09-18 (the cache the champions runs used; no download) |
| Command | `caffeinate -t 7200 .venv/bin/python run_experiment.py specs/constants_refit.yaml --force-backtest --jobs 4` |
| Solver fallbacks | none |
| Consistency check | the `cs0.15 calm2.5` rows reproduce `specs/champions.yaml`'s risk-only rows exactly (e.g. `LO minvar tradable` Vol Bias 0.923, QLIKE 1.526, % Out 24.3) |

## Files

- `metrics.parquet`, `risk_metrics.parquet`: copied from `output/backtest_compare/constants_refit/`.
- `selection.txt` / `selection.csv`: `python scripts/refit_select.py output/backtest_compare/constants_refit`,
  the rule applied to the candidate book (`fails` names the constraints a setting breaks: a QLIKE,
  b `% Out`, c an LS book's Vol Bias).
- `bucket_bias_candidate.csv`: `python scripts/bucket_bias.py output/backtest_compare/constants_refit
  "LO minvar tradable cs0.15 calm2.5" "LO minvar tradable cs0.00 calm2.0" "LO minvar tradable cs0.00 calmoff"`,
  per-VIX-bucket bias sqrt(mean(r^2/s2)) and QLIKE for the old default, the winner and no correction.

## Result

Winner: `corr_shrink 0.0`, `gamma_calm_named 2.0` (Vol Bias 0.984 against the default's 0.923;
QLIKE 1.541 against 1.526, inside the 0.02 allowance; % Out 22.9 against 24.3). The only other
admissible setting within 0.01 of it, `cs0.05 calm2.5` (0.976), carries two corrections.
`cs0.05 calm3.0` (1.000) and `cs0.00 calm2.5` (1.007) are closer to 1 but fail (b), `% Out`.

What the rule does not score and the bucket table shows: the winner raises the calm bucket
(Q1 0.848 -> 0.875) and moves the stress end from calibrated to under-forecast (Q5 0.985 -> 1.063,
top decile 0.988 -> 1.080). The MZ slope rises 1.02 -> 1.44 on the candidate, and on
`LS minvar unconstrained` turnover rises 76.0 -> 94.3.
