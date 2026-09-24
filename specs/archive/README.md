# Archived specs

The experiment specs in this directory reference options that have since been
**removed** from the pipeline — estimators, spec fields or whole components that
were built, scored and rejected. They are kept for the record: each one is the
comparison a decision was made on, and its header comments say what it
measured. Their saved results, where they still exist, are under
`output/backtest_compare/<name>/`.

**They are not runnable.** Loading one either fails outright (a removed
estimator name such as `ogarch` or `robust_kalman`) or warns that a removed
field was dropped (`gamma_tail`, `regime_method`, `frame:` ...), and a run that
drops a field is not the run the spec describes.

What each removed option was, the number that rejected it and the commit where
it was scored are listed in [`docs/decisions.md`](../../docs/decisions.md).
