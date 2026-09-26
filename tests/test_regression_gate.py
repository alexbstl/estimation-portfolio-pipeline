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


def _write_manifest(root, spec_sha1):
    import json
    (root / "strategy" / "backtest" / "manifest.json").write_text(json.dumps(
        {"spec_sha1": spec_sha1, "code": {"sha1": "c"}, "inputs": {"weekly_ret": "w"}}))


def test_identity_mismatch_is_reported_but_does_not_fail(tmp_path, capsys):
    """Same numbers under a different spec identity: PASS, with the difference named."""
    from scripts.regression import save
    frame = pd.DataFrame({"A": [.5, .5, .5], "B": [.5, .5, .5]}, index=DATES)
    _write_run(tmp_path / "saved", frame)
    _write_manifest(tmp_path / "saved", "old")
    assert save(tmp_path / "saved", tmp_path / "baseline", "spec.yaml", commit="x") == 0
    _write_run(tmp_path / "run", frame)
    _write_manifest(tmp_path / "run", "new")
    capsys.readouterr()
    assert compare(tmp_path / "run", tmp_path / "baseline", 1e-6) == 0
    assert "strategy: differs: spec" in capsys.readouterr().out


def test_environment_change_is_reported_apart_from_spec_and_code(tmp_path, capsys):
    import json
    from scripts.regression import save
    frame = pd.DataFrame({"A": [.5, .5, .5], "B": [.5, .5, .5]}, index=DATES)
    for side, cvxpy in (("saved", "1.7.0"), ("run", "1.8.0")):
        _write_run(tmp_path / side, frame)
        (tmp_path / side / "strategy" / "backtest" / "manifest.json").write_text(json.dumps(
            {"spec_sha1": "s", "code": {"sha1": "c"}, "inputs": {"weekly_ret": "w"},
             "dependencies": {"cvxpy": cvxpy}}))
        if side == "saved":
            assert save(tmp_path / side, tmp_path / "baseline", "spec.yaml", commit="x") == 0
    capsys.readouterr()
    assert compare(tmp_path / "run", tmp_path / "baseline", 1e-6) == 0
    assert "strategy: matches; environment: cvxpy 1.7.0 -> 1.8.0" in capsys.readouterr().out
