#!/usr/bin/env python
"""Apply specs/constants_refit.yaml's pre-stated selection rule to a finished run.

The rule (written in the spec's header before the run): on the candidate
book choose the setting whose Vol Bias is closest to 1, subject to

  (a) QLIKE no worse than the current default's by more than 0.02;
  (b) `% Out [0.8,1.25]` no worse than the current default's;
  (c) on each LS book, |Vol Bias - 1| no larger than the default's by more
      than 0.03.

Among admissible settings within 0.01 of the best |Vol Bias - 1|, the one
with fewer corrections wins (count of corr_shrink > 0 and hinge on); ties go
to corr_shrink 0 before nonzero (then smaller), then the calm hinge off before
on (then smaller).

Rows are named "<book> cs<corr_shrink> calm<off|gamma>"; the table this
prints (and `--save`s) is one line per setting with the candidate's three
scores, the two LS books' Vol Bias, which constraint each setting fails,
and the winner marked.

Usage:
    python scripts/refit_select.py output/backtest_compare/constants_refit
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROW = re.compile(r"^(?P<book>.+) cs(?P<cs>[\d.]+) calm(?P<calm>off|[\d.]+)$")
CANDIDATE = "LO minvar tradable"
LS_BOOKS = ("LS minvar GE 1.25", "LS minvar unconstrained")
DEFAULT = (0.15, 2.5)
QLIKE_TOL, LS_TOL, TIE_TOL = 0.02, 0.03, 0.01


def settings_frame(risk: pd.DataFrame) -> pd.DataFrame:
    """risk_metrics rows -> one row per (book, corr_shrink, gamma_calm)."""
    rows = []
    for name, rec in risk.iterrows():
        m = ROW.match(str(name))
        if not m:
            continue
        calm = np.nan if m["calm"] == "off" else float(m["calm"])
        rows.append({"book": m["book"], "cs": float(m["cs"]), "calm": calm,
                     "vol_bias": rec["Vol Bias"], "qlike": rec["QLIKE"],
                     "pct_out": rec["% Out [0.8,1.25]"]})
    return pd.DataFrame(rows)


def _key(cs, calm):
    return (round(cs, 4), -1.0 if np.isnan(calm) else round(calm, 4))


def select(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """The candidate's table with the rule's flags, and the winning (cs, calm)."""
    by = {(b, _key(r.cs, r.calm)): r for b, g in frame.groupby("book") for r in g.itertuples()}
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

    ok = table[table.fails == ""]
    best = ok.dist.min()
    near = ok[ok.dist <= best + TIE_TOL].copy()
    near["n_corr"] = (near.cs > 0).astype(int) + near.calm.notna().astype(int)
    near["calm_order"] = near.calm.fillna(-1.0)
    win = near.sort_values(["n_corr", "cs", "calm_order", "dist"]).iloc[0]
    table["winner"] = [(_key(cs, calm) == _key(win.cs, win.calm)) for cs, calm in zip(table.cs, table.calm)]
    table["default"] = [(_key(cs, calm) == d_key) for cs, calm in zip(table.cs, table.calm)]
    table = table.drop(columns="book").sort_values("dist").reset_index(drop=True)
    return table, (win.cs, win.calm)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--save", type=Path, default=None, help="write the table as CSV")
    args = parser.parse_args(argv)
    frame = settings_frame(pd.read_parquet(args.run_dir / "risk_metrics.parquet"))
    table, (cs, calm) = select(frame)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(table.to_string(float_format="{:.3f}".format))
    print(f"\nWinner: corr_shrink {cs}, gamma_calm_named {'off' if np.isnan(calm) else calm}"
          f"{'  (the current default)' if _key(cs, calm) == _key(*DEFAULT) else ''}")
    if args.save:
        table.to_csv(args.save, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
