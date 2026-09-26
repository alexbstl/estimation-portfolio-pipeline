"""Recompute selection and bucket CSVs from the committed archive only."""
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts import refit_select as rs
from scripts.bucket_bias import bucket_table, load_pairs
from pipeline import alpha_diagnostics as ad

art = ROOT / "audit/2026-09-24/artifacts/after"
grid = art / "constants_refit"
frame = rs.settings_frame(pd.read_parquet(grid / "risk_metrics.parquet"))
frame = rs.add_bucket_biases(frame, grid)
selected, winner = rs.select_rule2(frame)
saved = pd.read_csv(grid / "selection_rule2.csv")
selected = selected.replace({"": float("nan")})
pd.testing.assert_frame_equal(selected, saved, check_dtype=False, rtol=1e-12, atol=1e-12)

final = art / "champions_final"
pairs = load_pairs(final, "LO minvar tradable", 2)
table = bucket_table(pairs, ad.vix_bucket_masks(pairs.vix_ratio))
pd.testing.assert_frame_equal(table, pd.read_csv(final / "bucket_bias_candidate.csv", index_col=0),
                              check_dtype=False, rtol=1e-12, atol=1e-12)
champions = pd.read_csv(final / "champions_table.csv", index_col=0)
checked = []
for name, row in champions.dropna(subset=["Q1 bias"]).iterrows():
    pairs = load_pairs(final, name, 2)
    buckets = bucket_table(pairs, ad.vix_bucket_masks(pairs.vix_ratio))
    assert abs(buckets.loc["Q1 (calm)", "bias"] - row["Q1 bias"]) < 1e-12
    assert abs(buckets.loc["Top decile", "bias"] - row["Top10 bias"]) < 1e-12
    checked.append(name)
print(json.dumps({"rule2_winner": list(winner), "selection_csv_matches": True,
                  "candidate_bucket_csv_matches": True, "champion_bucket_rows_checked": checked}, indent=2))
