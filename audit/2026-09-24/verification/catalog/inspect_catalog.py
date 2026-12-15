"""Read-only provenance/reproduction audit. Run from the repository root."""
import json
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
ART = ROOT / "audit/2026-09-24/artifacts"


def run(*args):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    return {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}


def main():
    todo = (ROOT / "TODO.md").read_text().split("## Audit 2026-09-24", 1)[1]
    hashes = sorted(set(re.findall(r"\b[0-9a-f]{7,40}\b", todo)))
    result = {"head": run("git", "rev-parse", "HEAD")["stdout"].strip(),
              "todo_distinct_hashes": len(hashes), "hashes": {}}
    for h in hashes:
        result["hashes"][h] = {
            "commit": run("git", "show", "-s", "--format=%H %s", h)["stdout"].strip(),
            "ancestor_of_head": run("git", "merge-base", "--is-ancestor", h, "HEAD")["exit_code"] == 0,
        }
    result["replacement_trees"] = {}
    for old, new in [("8a4e23c", "b16046f"), ("84d1a74", "7be84ad"), ("dc06d82", "e3e8d5d")]:
        result["replacement_trees"][old] = {"replacement": new,
            "identical_tree": run("git", "diff", "--quiet", old, new)["exit_code"] == 0}
    metrics = {"simple_model_compare": "Vol Bias", "exposure_timing_compare": "Vol Bias",
               "industry_compare": "Factor Bias Max", "vix_gamma_compare": "MZ Slope",
               "corr_eig_compare": "MZ Slope", "exponent_refit_1": "% Out [0.8,1.25]",
               "fund_risk_compare": "QLIKE"}
    result["rankings"] = {}
    for name, metric in metrics.items():
        r = run(sys.executable, "scripts/compare_runs.py", str(ART / "before" / name),
                str(ART / "after" / name), "--metric", metric)
        saved = (ART / "after" / name / "ranking.txt").read_text()
        r["matches_saved_text"] = r["stdout"].strip() == saved.strip()
        result["rankings"][name] = r
    result["archive_manifest_inventory"] = {
        str(p.relative_to(ART)): (p / "MANIFEST.md").exists()
        for p in sorted(ART.glob("*/*")) if p.is_dir()}
    result["archived_diagnostic_files"] = [str(p.relative_to(ART))
        for p in ART.rglob("*.parquet") if p.name in ("risk_diagnostics.parquet", "oos_returns.parquet", "trades.parquet")]
    result["selection_checks"] = {}
    for label, folder, rule in [("archive_rule1", ART / "after/constants_refit", "1"),
                                ("archive_rule2", ART / "after/constants_refit", "2"),
                                ("local_rule2", ROOT / "output/backtest_compare/constants_refit", "2")]:
        result["selection_checks"][label] = run(sys.executable, "scripts/refit_select.py", str(folder), "--rule", rule)
    for label, folder in [("archive", ART / "after/champions_final"),
                          ("local", ROOT / "output/backtest_compare/champions")]:
        result[f"champion_buckets_{label}"] = run(sys.executable, "scripts/bucket_bias.py", str(folder), "LO minvar tradable")
    result["rule2_local_matches_saved_text"] = result["selection_checks"]["local_rule2"]["stdout"].strip() == (ART / "after/constants_refit/selection_rule2.txt").read_text().strip()
    result["champion_summary_checks"] = champion_summary_checks()
    print(json.dumps(result, indent=2))


def champion_summary_checks():
    folder = ART / "after/champions_final"
    table = pd.read_csv(folder / "champions_table.csv", index_col=0)
    mapping = {"metrics": {"Sharpe": "Sharpe", "Vol": "Ann. Vol", "Turnover": "Avg Turnover", "Forced": "Forced Turnover"},
               "risk_metrics": {"Vol Bias": "Vol Bias", "MZ": "MZ Slope", "QLIKE": "QLIKE", "%Out": "% Out [0.8,1.25]"}}
    checks = {}
    for name, columns in mapping.items():
        archived = pd.read_parquet(folder / f"{name}.parquet")
        current = pd.read_parquet(ROOT / f"output/backtest_compare/champions/{name}.parquet")
        checks[f"{name}_equals_local"] = archived.equals(current)
        mismatches = []
        for row in table.index.intersection(archived.index):
            for col, original in columns.items():
                if pd.notna(table.loc[row, col]) and abs(table.loc[row, col] - archived.loc[row, original]) > 1e-10:
                    mismatches.append([row, col])
        checks[f"{name}_table_mismatches"] = mismatches
    return checks


if __name__ == "__main__":
    main()
