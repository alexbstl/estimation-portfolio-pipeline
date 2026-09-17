#!/usr/bin/env python
"""Per-stock predicted-vs-realized variance, by decile of predicted D.

The portfolio-level risk diagnostics (``pipeline/risk_diagnostics.py``) score
``w' Sigma w`` for one portfolio. They cannot say *which stocks* the model was
wrong about, and that is the question a change to D has to answer: a
cross-sectional shrinkage of D is supposed to flatten the bias across the
cross-section, not move one portfolio's number.

So this rebuilds the ``CovEstimate`` at every ``--every``-th rebalance date of a
strategy and, for every active name, compares three predictions against what the
following weeks realised:

    diag(Sigma)_i = (B F B')_ii + D_i     against  r_i^2
    D_i                                    against  e_i^2
    (B F B')_ii                            against  (r_i - e_i)^2

``e`` is the part of the realised weekly return orthogonal to the factor span:
with ``Q`` an orthonormal basis of ``col(B)`` (``B`` itself for a model in its
k-frame, which is orthonormal already), ``e = r - Q Q' r``. That is the split
the *prediction* makes — the factor block lives in ``col(B)`` and D is
everything else — so it is the split the realisation has to be scored on. It is
the least-squares residual rather than the factor model's own (the
characteristic model fits its factor returns by a weighted constrained
cross-sectional regression), which is an approximation for a model whose
loadings are not orthonormal, and exact for every frame model.

The score is ``sqrt(mean(realized / predicted))`` — a root-mean-square ratio,
since the realised quantity is already a squared return — pooled over steps and
over the names in a bucket. 1.0 is unbiased, above 1 under-forecast.

Buckets are **within-step deciles of predicted D**, so decile 1 is the tenth of
the cross-section the model called safest *at that date* and the table reads
across the cross-section rather than across time. Two groups of names are
reported: every active name, and the ones the strategy actually held (from its
saved ``oos_weights.parquet``) — the second is where an optimizer's selection
of the lowest-D names shows up.

Usage::

    python scripts/stock_bias_deciles.py specs/dshrink_compare.yaml "LO minvar none"
    python scripts/stock_bias_deciles.py specs/dshrink_compare.yaml "LO minvar none" \\
        --every 4 --horizon 8

Writes ``stock_bias_deciles.parquet`` next to the strategy's ``backtest/``
folder and prints the two tables. The covariance is rebuilt through the same
on-disk fit cache the backtest used, so a strategy whose GARCH fits are already
cached costs a few minutes rather than an hour.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.backtest import select_window                      # noqa: E402
from pipeline.cache import DiskCache                             # noqa: E402
from pipeline.data import load_data                              # noqa: E402
from pipeline.estimation import build_covariance_estimator       # noqa: E402
from pipeline.specs import load_spec, resolve_strategy           # noqa: E402
from run_experiment import (                                     # noqa: E402
    CACHE_SUBDIR, OUTPUT_DIR, _compare_dir, _data_config, _label_to_dirname,
)

ANNUALISE = np.sqrt(52) * 100     # weekly volatility -> annualised percent

# The three predicted/realised pairs, in the order the table prints them.
COMPONENTS = (("D", "pred_D", "res"), ("Sigma", "pred_tot", "tot"),
              ("factor", "pred_fac", "fac"))

N_DECILES = 10


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def bias(realized: np.ndarray, predicted: np.ndarray) -> float:
    """``sqrt(mean(realized / predicted))`` over the usable entries.

    The convention of ``risk_diagnostics.factor_risk_metrics``: the realised
    quantity is a squared return, so the sign has already been squared away and
    the bias statistic is a root-mean-square ratio rather than a standard
    deviation. 1.0 is unbiased, above 1 under-forecast.
    """
    realized = np.asarray(realized, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    usable = np.isfinite(realized) & np.isfinite(predicted) & (predicted > 0)
    if not usable.any():
        return np.nan
    return float(np.sqrt((realized[usable] / predicted[usable]).mean()))


def add_deciles(records: pd.DataFrame, n: int = N_DECILES) -> pd.DataFrame:
    """``records`` plus a ``decile`` column: the rank of ``pred_D`` within its step.

    1 is the lowest predicted D of that date's cross-section. Ranked with
    ``method="first"`` so that ties (a fixture, or a fallback variance shared by
    several names) still split into equal-sized buckets.
    """
    out = records.copy()
    out["decile"] = out.groupby("step")["pred_D"].transform(
        lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1).astype(int)
    return out


def decile_table(records: pd.DataFrame, horizon: int = 8) -> pd.DataFrame:
    """Bias by decile of predicted D, one row per decile plus a pooled row 0.

    ``records`` is the per-(step, stock) frame ``rebuild_records`` produces, with
    a ``decile`` column (``add_deciles``). Every bias is
    ``sqrt(mean(realized / predicted))`` over the rows of the bucket, at both
    horizons: ``1w`` scores the single week after the rebalance, ``<horizon>w``
    the mean squared return over the ``horizon`` weeks the prediction's
    volatility regime plausibly covers — noisier per week but far less noisy in
    aggregate, and the one to read when comparing two models.

    Row 0 pools every decile, so the table carries its own overall number and a
    caller does not have to recompute it to say what the shrinkage did on
    average.
    """
    rows = []
    for decile in list(range(1, N_DECILES + 1)) + [0]:
        bucket = records if decile == 0 else records[records["decile"] == decile]
        if bucket.empty:
            continue
        row = {
            "decile": decile,
            "n": int(len(bucket)),
            "pred D vol %": float(np.sqrt(bucket["pred_D"]).mean()) * ANNUALISE,
            f"real D vol % ({horizon}w)":
                float(np.sqrt(bucket["rvH_res"]).mean()) * ANNUALISE,
            "pred Sigma vol %": float(np.sqrt(bucket["pred_tot"]).mean()) * ANNUALISE,
            f"real Sigma vol % ({horizon}w)":
                float(np.sqrt(bucket["rvH_tot"]).mean()) * ANNUALISE,
            "weight %": 100 * float(bucket["w"].abs().sum()
                                    / max(records["w"].abs().sum(), 1e-12)),
        }
        for label, pred_col, real in COMPONENTS:
            row[f"{label} bias 1w"] = bias(bucket[f"rv1_{real}"], bucket[pred_col])
            row[f"{label} bias {horizon}w"] = bias(bucket[f"rvH_{real}"], bucket[pred_col])
        rows.append(row)
    return pd.DataFrame(rows).set_index("decile")


def tables(records: pd.DataFrame, horizon: int = 8) -> pd.DataFrame:
    """The decile table for all active names and for the held ones, stacked.

    One frame with a ``group`` level so it saves as a single parquet; the
    printer splits it again.
    """
    groups = {"all active names": records,
              "held by the strategy": records[records["held"]]}
    stacked = {name: decile_table(frame, horizon)
               for name, frame in groups.items() if not frame.empty}
    return pd.concat(stacked, names=["group", "decile"])


# ---------------------------------------------------------------------------
# Rebuilding the estimates
# ---------------------------------------------------------------------------

def factor_basis(B: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """An orthonormal basis of ``col(B)``, from the SVD.

    Not a QR: the characteristic model's ``B`` is rank-deficient by construction
    (its sector dummies sum to its market column), and the singular values say
    where the rank actually stops. For a frame model ``B`` is already
    orthonormal and this returns it back, up to a rotation that ``Q Q'`` does
    not see.
    """
    U, s, _ = np.linalg.svd(np.asarray(B, dtype=float), full_matrices=False)
    return U[:, s > s[0] * tol] if len(s) and s[0] > 0 else U[:, :0]


def step_records(est, window, weights: pd.Series, forward: pd.DataFrame,
                 step: int, date) -> pd.DataFrame:
    """One rebalance date's per-stock predictions and realisations."""
    B, F, D = np.asarray(est.B, dtype=float), np.asarray(est.F), np.asarray(est.D_diag)
    pred_fac = np.einsum("ij,ij->i", B @ F, B)          # diag(B F B')

    R = forward.values                                   # (h, n) realised weeks
    Q = factor_basis(B)
    fitted = (R @ Q) @ Q.T                               # the factor part of each week
    resid = R - fitted                                   # what D is supposed to cover

    w = weights.reindex(window.active_tickers).fillna(0.0).values
    return pd.DataFrame({
        "step": step, "date": date, "ticker": list(window.active_tickers),
        "w": w, "held": np.abs(w) > 1e-8,
        "pred_D": D, "pred_fac": pred_fac, "pred_tot": pred_fac + D,
        "rv1_tot": R[0] ** 2, "rv1_res": resid[0] ** 2, "rv1_fac": fitted[0] ** 2,
        "rvH_tot": (R ** 2).mean(0), "rvH_res": (resid ** 2).mean(0),
        "rvH_fac": (fitted ** 2).mean(0),
        "weeks": len(R),
    })


def rebuild_records(spec_path, strategy: str, every: int = 4, horizon: int = 8,
                    output_dir: Path = OUTPUT_DIR, verbose: bool = True) -> pd.DataFrame:
    """Rebuild the covariance along the strategy's walk-forward and record it.

    ``fit_window`` is called at *every* rebalance date even though only every
    ``every``-th is recorded: the estimators carry state from step to step (the
    GARCH refit schedule, a calibration's pending records), so skipping a step
    would change the estimate at the next one. Only the recording is subsampled.
    """
    spec = load_spec(spec_path)
    cov_spec, _, bt = resolve_strategy(spec, strategy)
    output_dir = Path(output_dir)

    data = load_data(output_dir, _data_config(spec.data))
    universe = data["universe"]
    weekly_raw = data["weekly_ret"][universe]
    clip = spec.data.max_weekly_return
    weekly = weekly_raw.fillna(0).clip(-clip, clip)
    daily = data["daily_ret"][universe].fillna(0).clip(-clip, clip)
    data = {**data, "max_weekly_return": clip}

    strategy_dir = _compare_dir(spec, output_dir) / _label_to_dirname(strategy)
    weights = pd.read_parquet(strategy_dir / "backtest" / "oos_weights.parquet")

    estimator = build_covariance_estimator(cov_spec)
    estimator.prepare_walk_forward(data, cache=DiskCache(output_dir / CACHE_SUBDIR))

    dates = weekly.index
    rebalances = dates[bt.window_weeks + bt.warmup_weeks::bt.rebalance_freq]
    start = time.perf_counter()
    records = []
    for step, date in enumerate(rebalances):
        window = select_window(date, bt, universe, weekly_raw, weekly, daily,
                               data.get("hist_constituents"))
        est = estimator.fit_window(window.train_weekly, window.train_daily, date, step)
        if step % every:
            continue
        location = dates.get_loc(date)
        forward = weekly.iloc[location + 1: location + 1 + horizon][window.active_tickers]
        if forward.empty or date not in weights.index:
            continue
        records.append(step_records(est, window, weights.loc[date], forward, step, date))
        if verbose and len(records) % 20 == 0:
            print(f"  {len(records)} steps recorded ({date.date()}), "
                  f"{time.perf_counter() - start:.0f}s", flush=True)

    if not records:
        raise RuntimeError(f"No rebalance steps recorded for {strategy!r} — "
                           f"is {strategy_dir}/backtest/oos_weights.parquet the right run?")
    if verbose:
        print(f"  {len(records)} of {len(rebalances)} steps recorded in "
              f"{time.perf_counter() - start:.0f}s")
    return add_deciles(pd.concat(records, ignore_index=True))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_tables(table: pd.DataFrame, strategy: str, horizon: int) -> None:
    formatted = table.round({c: 3 for c in table.columns})
    print(f"\n{'=' * 100}")
    print(f"PER-STOCK BIAS BY DECILE OF PREDICTED D — {strategy}")
    print(f"(bias = sqrt(mean(realized / predicted)); 1.0 unbiased, >1 under-forecast; "
          f"decile 0 = all)")
    print("=" * 100)
    for group, rows in formatted.groupby(level="group", sort=False):
        print(f"\n-- {group}")
        print(rows.droplevel("group").to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spec", help="experiment spec the strategy belongs to")
    parser.add_argument("strategy", help="strategy name, as the spec spells it")
    parser.add_argument("--every", type=int, default=4,
                        help="record every Nth rebalance date (default: 4)")
    parser.add_argument("--horizon", type=int, default=8,
                        help="weeks in the long realised horizon (default: 8)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    records = rebuild_records(args.spec, args.strategy, args.every, args.horizon,
                              args.output_dir)
    table = tables(records, args.horizon)
    print_tables(table, args.strategy, args.horizon)

    spec = load_spec(args.spec)
    strategy_dir = (_compare_dir(spec, Path(args.output_dir))
                    / _label_to_dirname(args.strategy))
    path = strategy_dir / "stock_bias_deciles.parquet"
    table.to_parquet(path)
    print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
