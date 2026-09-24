"""The regression gate (``scripts/regression.py``) must fail on a changed shape."""
import pandas as pd

from scripts.regression import compare, compare_frames

DATES = pd.date_range("2020-01-03", periods=3, freq="W-FRI")


def _write_run(root, weights):
    (root / "strategy" / "backtest").mkdir(parents=True)
    weights.to_parquet(root / "strategy" / "backtest" / "oos_weights.parquet")


def test_identical_runs_pass(tmp_path):
    frame = pd.DataFrame({"A": [.5, .5, .5], "B": [.5, .5, .5]}, index=DATES)
    _write_run(tmp_path / "baseline", frame)
    _write_run(tmp_path / "run", frame)
    assert compare(tmp_path / "run", tmp_path / "baseline", 1e-6) == 0


def test_a_deleted_weights_row_fails(tmp_path):
    """Values agree on every shared row, but a rebalance went missing."""
    frame = pd.DataFrame({"A": [.5, .5, .5], "B": [.5, .5, .5]}, index=DATES)
    _write_run(tmp_path / "baseline", frame)
    _write_run(tmp_path / "run", frame.drop(DATES[1]))
    assert compare(tmp_path / "run", tmp_path / "baseline", 1e-6) != 0


def test_a_deleted_column_fails(tmp_path):
    frame = pd.DataFrame({"A": [.5, .5, .5], "B": [.5, .5, .5]}, index=DATES)
    _write_run(tmp_path / "baseline", frame)
    _write_run(tmp_path / "run", frame[["A"]])
    assert compare(tmp_path / "run", tmp_path / "baseline", 1e-6) != 0


def test_compare_frames_notes_only_shape_changes():
    frame = pd.DataFrame({"A": [1.0, 2.0]}, index=DATES[:2])
    assert compare_frames(frame, frame.copy(), 1e-6)[2] == ""
    assert "index differs" in compare_frames(frame, frame.iloc[:1], 1e-6)[2]
