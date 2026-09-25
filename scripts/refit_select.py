#!/usr/bin/env python
"""Apply specs/constants_refit.yaml's selection rules to a finished run.

Two rules are recorded in the spec's header; both stay, and ``--rule`` picks
one. Rows are named "<book> cs<corr_shrink> calm<off|gamma>".

**Rule 1** (stated before the run; applied 2026-09-24, chose cs 0.0 / calm
2.0). On the candidate book, the Vol Bias closest to 1, subject to

  (a) QLIKE no worse than the pre-refit default's by more than 0.02;
  (b) `% Out [0.8,1.25]` no worse than the pre-refit default's;
  (c) on each LS book, |Vol Bias - 1| no larger than the default's by more
      than 0.03.

**Rule 2** (amended after rule 1's result, because rule 1 did not score the
stress end or the conditional slope). On the candidate book, the smallest
*worst-of* |bias - 1| over three groups of weeks — all weeks, the calm VIX
quintile (Q1) and the top VIX decile — subject to

  (a) MZ slope within [0.85, 1.15];
  (b) QLIKE no worse than the pre-refit default's by more than 0.02;
  (c) on each LS book, the all-weeks bias no further from 1 than the
      default's by more than 0.03.

"bias" in rule 2 is the per-bucket convention of ``scripts/bucket_bias.py``,
sqrt(mean(r^2 / s2)) on the first held week, for all three groups and the LS
books alike, so the three numbers compared are one measure. The buckets are
cut once, on the candidate's pre-refit-default row (the VIX ratio does not
depend on the setting).

Both rules share the tie-break: among admissible settings within 0.01 of the
best score, fewer corrections win (count of corr_shrink > 0 and hinge on);
then corr_shrink 0 before nonzero (then smaller), then the hinge off before
on (then smaller).

Usage:
    python scripts/refit_select.py output/backtest_compare/constants_refit            # rule 2
    python scripts/refit_select.py output/backtest_compare/constants_refit --rule 1
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline import alpha_diagnostics as ad  # noqa: E402
from scripts.bucket_bias import bucket_table, load_pairs  # noqa: E402

ROW = re.compile(r"^(?P<book>.+) cs(?P<cs>[\d.]+) calm(?P<calm>off|[\d.]+)$")
CANDIDATE = "LO minvar tradable"
LS_BOOKS = ("LS minvar GE 1.25", "LS minvar unconstrained")
DEFAULT = (0.15, 2.5)                  # the pre-refit default both rules compare against
QLIKE_TOL, LS_TOL, TIE_TOL = 0.02, 0.03, 0.01
MZ_BAND = (0.85, 1.15)                 # rule 2 (a)
GROUPS = {"All": "bias_all", "Q1 (calm)": "bias_q1", "Top decile": "bias_top"}


def settings_frame(risk: pd.DataFrame) -> pd.DataFrame:
    """risk_metrics rows -> one row per (book, corr_shrink, gamma_calm)."""
    rows = []
    for name, rec in risk.iterrows():
        m = ROW.match(str(name))
        if not m:
            continue
        calm = np.nan if m["calm"] == "off" else float(m["calm"])
        rows.append({"name": str(name), "book": m["book"], "cs": float(m["cs"]),
                     "calm": calm, "vol_bias": rec["Vol Bias"], "qlike": rec["QLIKE"],
                     "pct_out": rec["% Out [0.8,1.25]"],
                     "mz": rec.get("MZ Slope", np.nan)})
    return pd.DataFrame(rows)


def _key(cs, calm):
    return (round(cs, 4), -1.0 if np.isnan(calm) else round(calm, 4))


def _lookup(frame):
    return {(r.book, _key(r.cs, r.calm)): r for r in frame.itertuples()}


def _prefer_fewer_corrections(ok: pd.DataFrame, score: str):
    """The winning row: within ``TIE_TOL`` of the best ``score``, fewest corrections."""
    near = ok[ok[score] <= ok[score].min() + TIE_TOL].copy()
    near["n_corr"] = (near.cs > 0).astype(int) + near.calm.notna().astype(int)
    near["calm_order"] = near.calm.fillna(-1.0)
    return near.sort_values(["n_corr", "cs", "calm_order", score]).iloc[0]


def _mark(table, win):
    table["winner"] = [False] * len(table) if win is None else \
        [_key(cs, calm) == _key(win.cs, win.calm) for cs, calm in zip(table.cs, table.calm)]
    table["default"] = [_key(cs, calm) == _key(*DEFAULT)
                        for cs, calm in zip(table.cs, table.calm)]
    return table


def select(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """Rule 1: the candidate's table with the rule's flags, and the winning (cs, calm)."""
    by = _lookup(frame)
    d_key = _key(*DEFAULT)
    base = by[(CANDIDATE, d_key)]
    ls_base = {b: abs(by[(b, d_key)].vol_bias - 1) for b in LS_BOOKS}

    table = frame[frame.book == CANDIDATE].copy()
    table["dist"] = (table.vol_bias - 1).abs()
    table["d_qlike"] = table.qlike - base.qlike
    for b in LS_BOOKS:
        table[f"vb {b}"] = [by[(b, _key(cs, calm))].vol_bias
                            for cs, calm in zip(table.cs, table.calm)]
    fails = []
    for r in table.itertuples():
        f = []
        if r.qlike > base.qlike + QLIKE_TOL:
            f.append("a")
        if r.pct_out > base.pct_out:
            f.append("b")
        for b in LS_BOOKS:
            if abs(by[(b, _key(r.cs, r.calm))].vol_bias - 1) > ls_base[b] + LS_TOL:
                f.append("c")
                break
        fails.append("".join(f))
    table["fails"] = fails

    win = _prefer_fewer_corrections(table[table.fails == ""], "dist")
    table = _mark(table, win)
    table = table.drop(columns=["book", "name", "mz"]).sort_values("dist").reset_index(drop=True)
    return table, (win.cs, win.calm)


# ---------------------------------------------------------------------------
# Rule 2
# ---------------------------------------------------------------------------

def add_bucket_biases(frame: pd.DataFrame, run_dir: Path, rebalance_freq: int = 2
                      ) -> pd.DataFrame:
    """``frame`` with ``bias_all`` / ``bias_q1`` / ``bias_top`` for every row.

    Read off each row's saved ``risk_diagnostics.parquet`` and returns by
    ``scripts/bucket_bias.py``; the buckets are cut on the candidate's
    pre-refit-default row and used for every row.
    """
    pairs = {name: load_pairs(run_dir, name, rebalance_freq) for name in frame["name"]}
    base_name = frame.loc[(frame.book == CANDIDATE)
                          & (frame.cs.round(4) == DEFAULT[0])
                          & (frame.calm.round(4) == DEFAULT[1]), "name"].iloc[0]
    masks = ad.vix_bucket_masks(pairs[base_name]["vix_ratio"])
    masks = {g: masks[g] for g in GROUPS if g != "All"}
    out = frame.copy()
    for col in GROUPS.values():
        out[col] = np.nan
    for i, name in zip(out.index, out["name"]):
        biases = bucket_table(pairs[name], masks)["bias"]
        for group, col in GROUPS.items():
            out.loc[i, col] = biases[group]
    out["worst"] = (out[list(GROUPS.values())] - 1).abs().max(axis=1)
    return out


def select_rule2(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple | None]:
    """Rule 2 on a frame from ``add_bucket_biases``: the candidate's table and winner.

    The winner is ``None`` when no setting is admissible.
    """
    by = _lookup(frame)
    d_key = _key(*DEFAULT)
    base = by[(CANDIDATE, d_key)]
    ls_base = {b: abs(by[(b, d_key)].bias_all - 1) for b in LS_BOOKS}

    table = frame[frame.book == CANDIDATE].copy()
    for b in LS_BOOKS:
        table[f"all {b}"] = [by[(b, _key(cs, calm))].bias_all
                             for cs, calm in zip(table.cs, table.calm)]
    fails = []
    for r in table.itertuples():
        f = []
        if not MZ_BAND[0] <= r.mz <= MZ_BAND[1]:
            f.append("a")
        if r.qlike > base.qlike + QLIKE_TOL:
            f.append("b")
        if any(abs(by[(b, _key(r.cs, r.calm))].bias_all - 1) > ls_base[b] + LS_TOL
               for b in LS_BOOKS):
            f.append("c")
        fails.append("".join(f))
    table["fails"] = fails

    ok = table[table.fails == ""]
    win = _prefer_fewer_corrections(ok, "worst") if len(ok) else None
    table = _mark(table, win)
    table = table.sort_values("worst").reset_index(drop=True)
    return table, (None if win is None else (win.cs, win.calm))


def _calm_label(calm):
    return "off" if np.isnan(calm) else f"{calm:.1f}"


def _print_rule2(frame: pd.DataFrame, table: pd.DataFrame, winner) -> None:
    fmt = "{:.3f}".format
    print("Rule 2 — every row of the run (bias = sqrt(mean(r^2/s2)), first held week;")
    print("worst = max |bias - 1| over All, Q1 (calm), Top decile)\n")
    rows = frame.assign(calm=frame.calm.map(_calm_label)).sort_values(["book", "cs", "calm"])
    cols = ["book", "cs", "calm", "bias_all", "bias_q1", "bias_top", "worst",
            "mz", "qlike", "pct_out", "vol_bias"]
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        print(rows[cols].to_string(index=False, float_format=fmt))

    print(f"\nRule 2 on the candidate ({CANDIDATE}), best worst-of first. fails: "
          f"a MZ slope outside [{MZ_BAND[0]}, {MZ_BAND[1]}], b QLIKE > default + "
          f"{QLIKE_TOL}, c an LS book's all-weeks bias further from 1 than the "
          f"default's + {LS_TOL}\n")
    shown = table.assign(calm=table.calm.map(_calm_label))
    shown["pass"] = np.where(shown.fails == "", "pass", "fail " + shown.fails)
    shown["mark"] = np.where(shown.winner, "WINNER", np.where(shown.default, "pre-refit default", ""))
    cols = ["cs", "calm", "bias_all", "bias_q1", "bias_top", "worst", "mz", "qlike",
            "pct_out"] + [f"all {b}" for b in LS_BOOKS] + ["pass", "mark"]
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        print(shown[cols].to_string(index=False, float_format=fmt))
    if winner is None:
        print("\nNo admissible setting: rule 2 changes nothing.")
    else:
        cs, calm = winner
        tag = "  (the pre-refit default)" if _key(cs, calm) == _key(*DEFAULT) else ""
        print(f"\nWinner: corr_shrink {cs}, gamma_calm_named {_calm_label(calm)}{tag}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--rule", type=int, choices=(1, 2), default=2)
    parser.add_argument("--rebalance-freq", type=int, default=2)
    parser.add_argument("--save", type=Path, default=None, help="write the table as CSV")
    args = parser.parse_args(argv)
    frame = settings_frame(pd.read_parquet(args.run_dir / "risk_metrics.parquet"))

    if args.rule == 1:
        table, (cs, calm) = select(frame)
        with pd.option_context("display.width", 220, "display.max_rows", 100):
            print(table.to_string(float_format="{:.3f}".format))
        print(f"\nWinner: corr_shrink {cs}, gamma_calm_named {_calm_label(calm)}"
              f"{'  (the pre-refit default)' if _key(cs, calm) == _key(*DEFAULT) else ''}")
    else:
        frame = add_bucket_biases(frame, args.run_dir, args.rebalance_freq)
        table, winner = select_rule2(frame)
        _print_rule2(frame, table, winner)
    if args.save:
        table.to_csv(args.save, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
