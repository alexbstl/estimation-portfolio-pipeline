#!/usr/bin/env python
"""Numerical regression gate for the walk-forward pipeline.

The pipeline has no analytic ground truth, so the guard against an accidental
behaviour change during a refactor is a *frozen* set of backtest outputs. The
workflow is:

    # once, on code whose behaviour you trust
    python scripts/regression.py save

    # after any refactor
    python run_experiment.py specs/regression_small.yaml --force-backtest --jobs 4
    python scripts/regression.py compare        # -> RESULT: PASS / FAIL

``save`` copies the per-strategy ``backtest/{oos_weights,oos_returns,
mu_diagnostics,risk_diagnostics,costs}.parquet`` plus the top-level
``metrics.parquet`` and ``risk_metrics.parquet`` into the baseline directory
(overwriting) and records the git commit, the date and the spec path in
``baseline.json``, with each row's run identity from its
``backtest/manifest.json`` (spec sha1, code sha1, input digests).

``compare`` aligns each pair of frames on index and columns and reports the
maximum absolute difference and how many entries exceed ``--tol``. A strategy
present on one side only is a failure, as is any difference above ``--tol``,
and so is any difference in a frame's index or columns: a dropped weights row
or a lost column is a changed output, not a detail. A
frame the baseline does not have yet is reported as *added* — that is what a
baseline saved before a new output file looks like, and the next ``save`` makes
it required. The reporting tables (``metrics.parquet``,
``risk_metrics.parquet``) are the reporting layer rather than a pipeline output,
so there a new column or a re-ordered set of rows is reported as information and
only a moved value on a shared row/column fails.

``compare`` also says whether each row's run identity matches the baseline's,
with the numerical environment (package versions) reported apart from the
spec, code and inputs. A mismatch is not a failure by itself — the numbers
decide; the identity explains them (a changed spec or code with zero diff is a
neutral refactor, changed inputs with a diff is a data refresh, a changed
environment with a diff is a library upgrade, not a code regression).

The baseline lives under ``output/``, which is gitignored — it is a local
artefact, not a committed fixture, and is re-created by running the suite on a
known-good commit.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SRC = REPO_ROOT / "output" / "backtest_compare" / "regression_small"
DEFAULT_BASELINE = REPO_ROOT / "output" / "regression_baseline" / "regression_small"
DEFAULT_SPEC = "specs/regression_small.yaml"

# The per-strategy frames that are compared. holding_stats and
# pre_trade_weights are derived from oos_weights (and the returns), so they add
# nothing a weights diff would not already catch, and
# risk_diagnostics_rolling is derived from risk_diagnostics plus oos_returns —
# both of which are frozen here — so it is not frozen either.
STRATEGY_FILES = ("oos_weights.parquet", "oos_returns.parquet",
                  "mu_diagnostics.parquet", "risk_diagnostics.parquet",
                  "costs.parquet")

# The top-level reporting tables, compared by shared rows and columns only.
METRICS_FILE = "metrics.parquet"
RISK_METRICS_FILE = "risk_metrics.parquet"
METRICS_FILES = (METRICS_FILE, RISK_METRICS_FILE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def git_commit() -> str:
    """Current HEAD short hash, or "unknown" outside a git checkout."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def strategy_dirs(root: Path) -> list[str]:
    """Names of the per-strategy subdirectories that hold a backtest/ folder."""
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "backtest").is_dir())


def compare_frames(a: pd.DataFrame, b: pd.DataFrame, tol: float):
    """Align on index/columns and return (max_abs_diff, n_over_tol, note).

    A NaN on one side and a number on the other counts as an infinite
    difference, so a silently dropped value cannot pass. ``note`` is empty
    exactly when the two frames have the same index and the same columns in
    the same order; ``compare`` fails on a non-empty one, because the values
    are compared only on the rows and columns both sides share.
    """
    notes = []
    if not a.index.equals(b.index):
        notes.append(f"index differs ({len(a.index)} vs {len(b.index)})")
    if list(a.columns) != list(b.columns):
        notes.append(f"columns differ ({len(a.columns)} vs {len(b.columns)})")
    idx = a.index.intersection(b.index)
    cols = a.columns.intersection(b.columns)
    aa = a.loc[idx, cols].astype(float)
    bb = b.loc[idx, cols].astype(float)
    d = (aa - bb).abs().values
    d = np.where(np.isnan(d), np.where(aa.isna().values == bb.isna().values, 0.0, np.inf), d)
    if d.size == 0:
        return 0.0, 0, "; ".join(notes)
    return float(np.nanmax(d)), int((d > tol).sum()), "; ".join(notes)


def _normalize(df: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Make one frame comparable across runs."""
    if fname == "oos_returns.parquet":
        # The strategy columns are named after the label (gross ``_OOS`` and
        # net ``_NET``); compare them by suffix so a renamed strategy still
        # diffs against its baseline directory.
        df = df.copy()
        df.columns = [c if c in ("EW_Bench", "RP_Bench")
                      else "STRAT_NET" if str(c).endswith("_NET") else "STRAT"
                      for c in df.columns]
    elif fname in ("mu_diagnostics.parquet", "risk_diagnostics.parquet"):
        df = df.select_dtypes(include=[np.number])
    return df


def compare_metrics(baseline_path: Path, run_path: Path, tol: float,
                    name: str = METRICS_FILE) -> float:
    """Diff a reporting table and return its max abs difference.

    A metrics table is the reporting layer, not a numerical output of the
    pipeline: a new column (``Excess Sharpe``) or a different row order (rows
    sorted by ``rank_by``) is a deliberate change, so rows and columns present
    on one side only are listed as information. Only a value that moved on a
    row/column the two runs share counts as a difference, and the comparison is
    aligned by label, never by position.
    """
    a = pd.read_parquet(baseline_path)
    b = pd.read_parquet(run_path)

    idx = a.index.intersection(b.index)
    cols = a.columns.intersection(b.columns)
    m, n, _ = compare_frames(a.loc[idx, cols], b.loc[idx, cols], tol)
    print(f"{name}: max|diff|={m:.3e}  n>{tol:g}={n}  "
          f"on {len(idx)} rows x {len(cols)} shared columns")

    for label, missing in (("columns added", [c for c in b.columns if c not in a.columns]),
                           ("columns removed", [c for c in a.columns if c not in b.columns]),
                           ("rows added", [i for i in b.index if i not in a.index]),
                           ("rows removed", [i for i in a.index if i not in b.index])):
        if missing:
            print(f"  info: {label}: {list(missing)}")
    if list(a.index) != list(b.index) and len(idx) == len(a.index) == len(b.index):
        print("  info: same rows, different order (metrics are sorted by rank_by)")

    diff = (a.loc[idx, cols].astype(float) - b.loc[idx, cols].astype(float)).abs()
    if (diff > tol).any().any():
        print("  non-matching metric cells:")
        print(diff[diff > tol].stack().to_string())
    return m


def row_identities(root: Path) -> dict:
    """``{row: {spec_sha1, code_sha1, inputs, environment}}`` from each row's manifest.

    A row without a manifest (a run from before manifests) maps to None.
    """
    identities = {}
    for name in strategy_dirs(root):
        path = root / name / "backtest" / "manifest.json"
        if not path.exists():
            identities[name] = None
            continue
        manifest = json.loads(path.read_text())
        identities[name] = {"spec_sha1": manifest.get("spec_sha1"),
                            "code_sha1": manifest.get("code", {}).get("sha1"),
                            "inputs": manifest.get("inputs"),
                            "environment": manifest.get("dependencies")}
    return identities


def identity_differences(old: dict | None, new: dict | None) -> str:
    """'' when two row identities match, else which components differ."""
    if old is None or new is None:
        return "no manifest on " + ("both sides" if old is None and new is None
                                    else "the baseline" if old is None else "the run")
    parts = [label for label, key in (("spec", "spec_sha1"), ("code", "code_sha1"))
             if old.get(key) != new.get(key)]
    old_inputs, new_inputs = old.get("inputs") or {}, new.get("inputs") or {}
    moved = [k for k in sorted(set(old_inputs) | set(new_inputs))
             if old_inputs.get(k) != new_inputs.get(k)]
    if moved:
        parts.append("inputs (" + ", ".join(moved) + ")")
    return ", ".join(parts)


def environment_differences(old: dict | None, new: dict | None) -> str:
    """'' when both rows ran on the same package versions, else which differ."""
    if old is None or new is None:
        return ""
    if old.get("environment") is None:
        return "not recorded in the baseline"
    before, after = old["environment"], new.get("environment") or {}
    return ", ".join(f"{package} {before.get(package)} -> {after.get(package)}"
                     for package in sorted(set(before) | set(after))
                     if before.get(package) != after.get(package))


def print_identity_check(baseline_ids: dict | None, run_ids: dict) -> None:
    """One line per row: does its run identity match the baseline's? Information only."""
    print("Run identity vs baseline (information only; the numbers decide):")
    if baseline_ids is None:
        print("  baseline predates run manifests — nothing to compare")
        return
    for name in sorted(set(baseline_ids) | set(run_ids)):
        if name not in baseline_ids or name not in run_ids:
            continue
        differs = identity_differences(baseline_ids[name], run_ids[name])
        environment = environment_differences(baseline_ids[name], run_ids[name])
        print(f"  {name}: {'matches' if not differs else 'differs: ' + differs}"
              f"{'; environment: ' + environment if environment else ''}")
    print()


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------

def save(src: Path, dst: Path, spec: str, commit: str = None, note: str = None) -> int:
    if not src.is_dir():
        print(f"ERROR: source directory not found: {src}")
        return 1
    names = strategy_dirs(src)
    if not names:
        print(f"ERROR: no strategy directories under {src}")
        return 1

    dst.mkdir(parents=True, exist_ok=True)
    n_files = 0
    for name in names:
        out_dir = dst / name / "backtest"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in STRATEGY_FILES:
            source = src / name / "backtest" / fname
            if not source.exists():
                print(f"  {name}/{fname}: missing in source — skipped")
                continue
            shutil.copy2(source, out_dir / fname)
            n_files += 1
        print(f"  {name}: {len(list(out_dir.glob('*.parquet')))} frames")

    for fname in METRICS_FILES:
        metrics_src = src / fname
        if metrics_src.exists():
            shutil.copy2(metrics_src, dst / fname)
            n_files += 1
        else:
            print(f"  WARNING: {fname} missing in source")

    meta = {
        "commit": commit or git_commit(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "spec": spec,
        "source": str(src),
        "strategies": names,
        "identity": row_identities(src),
    }
    if note:
        meta["note"] = note
    (dst / "baseline.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\nSaved {n_files} parquet files for {len(names)} strategies to {dst}")
    print(f"baseline.json: commit={meta['commit']} spec={meta['spec']}")
    return 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def compare(src: Path, baseline: Path, tol: float) -> int:
    if not baseline.is_dir():
        print(f"ERROR: baseline not found: {baseline}\n"
              f"Seed it with: python scripts/regression.py save")
        return 1
    if not src.is_dir():
        print(f"ERROR: run output not found: {src}\n"
              f"Run: python run_experiment.py {DEFAULT_SPEC} --force-backtest")
        return 1

    meta_path = baseline / "baseline.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"Baseline: commit {meta.get('commit')}  saved {meta.get('date')}  "
              f"spec {meta.get('spec')}")
        if meta.get("note"):
            print(f"          note: {meta['note']}")
    print(f"Comparing {src}\n      vs {baseline}\n      tol {tol:g}\n")
    print_identity_check(meta.get("identity"), row_identities(src))

    base_names = strategy_dirs(baseline)
    new_names = strategy_dirs(src)
    missing_in_new = [n for n in base_names if n not in new_names]
    missing_in_base = [n for n in new_names if n not in base_names]

    rows = []
    worst = 0.0
    failed = bool(missing_in_new or missing_in_base)

    for name in base_names:
        if name in missing_in_new:
            rows.append((name, "(all)", "MISSING", "", "not in run output"))
            continue
        for fname in STRATEGY_FILES:
            bp = baseline / name / "backtest" / fname
            np_ = src / name / "backtest" / fname
            if not bp.exists():
                # A frame the baseline predates: information, not a failure —
                # the next ``save`` freezes it and then it is required.
                rows.append((name, fname.replace(".parquet", ""),
                             "NEW" if np_.exists() else "ABSENT", "",
                             "not in baseline"))
                continue
            if not np_.exists():
                rows.append((name, fname.replace(".parquet", ""), "MISSING", "",
                             "absent from run output"))
                failed = True
                continue
            a = _normalize(pd.read_parquet(bp), fname)
            b = _normalize(pd.read_parquet(np_), fname)
            m, n, note = compare_frames(a, b, tol)
            worst = max(worst, m)
            if note:
                failed = True
                note = "SHAPE: " + note
            rows.append((name, fname.replace(".parquet", ""), f"{m:.3e}", str(n), note))

    for name in missing_in_base:
        rows.append((name, "(all)", "NEW", "", "not in baseline"))

    width = max(len(r[0]) for r in rows) if rows else 8
    tol_label = f"n>{tol:g}"
    print(f"{'strategy':<{width}}  {'file':<16} {'max|diff|':>11}  {tol_label:>9}  note")
    print("-" * (width + 52))
    for r in rows:
        print(f"{r[0]:<{width}}  {r[1]:<16} {r[2]:>11}  {r[3]:>9}  {r[4]}")

    print()
    for fname in METRICS_FILES:
        bm, nm = baseline / fname, src / fname
        if bm.exists() and nm.exists():
            worst = max(worst, compare_metrics(bm, nm, tol, name=fname))
        elif not bm.exists():
            print(f"{fname}: {'added' if nm.exists() else 'absent'} — not in baseline")
        else:
            print(f"{fname}: MISSING from the run output")
            failed = True

    print(f"\nWORST max|diff| across all frames: {worst:.3e}")
    ok = (not failed) and worst <= tol
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Save or compare a frozen backtest baseline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_save = sub.add_parser("save", help="freeze the current run as the baseline")
    p_save.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help=f"run output to freeze (default: {DEFAULT_SRC})")
    p_save.add_argument("--dst", type=Path, default=DEFAULT_BASELINE,
                        help=f"baseline directory (default: {DEFAULT_BASELINE})")
    p_save.add_argument("--spec", default=DEFAULT_SPEC,
                        help="spec path recorded in baseline.json")
    p_save.add_argument("--commit", default=None,
                        help="commit to record instead of current HEAD (use when "
                             "freezing output produced by a different commit)")
    p_save.add_argument("--note", default=None,
                        help="free-text note recorded in baseline.json")

    p_cmp = sub.add_parser("compare", help="diff the current run against the baseline")
    p_cmp.add_argument("--src", type=Path, default=DEFAULT_SRC,
                       help=f"run output to check (default: {DEFAULT_SRC})")
    p_cmp.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                       help=f"baseline directory (default: {DEFAULT_BASELINE})")
    p_cmp.add_argument("--tol", type=float, default=1e-6,
                       help="absolute tolerance (default: 1e-6)")

    args = parser.parse_args()
    if args.command == "save":
        return save(args.src, args.dst, args.spec, args.commit, args.note)
    return compare(args.src, args.baseline, args.tol)


if __name__ == "__main__":
    sys.exit(main())
