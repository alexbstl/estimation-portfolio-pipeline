"""Independent A17 expectations; run with --runxfail to expose the assertions.

All writes are under pytest's temporary directory. No production data or
backtest output is modified. The fitter replacement models an implementation
change without editing repository source.
"""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_run_manifest import experiment, _run, _bt_dir
from pipeline import run_manifest as rm
from pipeline.cache import DiskCache
from pipeline.estimation.idio import GarchIdioVar
import run_experiment as runner


@pytest.mark.xfail(strict=True, reason="A17-R1: previous strategy diagnostics survive a fresh run")
def test_changed_strategy_does_not_score_previous_diagnostics(experiment):
    spec, output = experiment
    _run(spec, output)
    bt = _bt_dir(output, "A")
    old_diag = (bt / "risk_diagnostics.parquet").read_bytes()
    spec.write_text(spec.read_text().replace("strategy: meanvar", "strategy: equal"))
    _run(spec, output)
    manifest = rm.read_manifest(bt)
    _, _, _, _, loaded_risk = runner._backtest_frames(bt.parent.parent, ["A"])
    print({"old_diagnostic_survives": (bt / "risk_diagnostics.parquet").read_bytes() == old_diag,
           "diagnostic_in_new_manifest": "risk_diagnostics.parquet" in manifest["outputs"],
           "evaluation_loads_old_diagnostic": "A" in loaded_risk,
           "reuse_before_tamper": rm.reuse_decision(bt, manifest)})
    pd.read_parquet(bt / "risk_diagnostics.parquet").assign(pred_var_port=123.0).to_parquet(bt / "risk_diagnostics.parquet")
    print({"reuse_after_unlisted_diagnostic_tamper": rm.reuse_decision(bt, manifest)})
    assert "A" not in loaded_risk, "Equal-weight row is evaluated with the former optimized row's risk diagnostics"


def minimal_manifest(tmp_path, *, code=None):
    bt = tmp_path / "backtest"
    bt.mkdir()
    pd.DataFrame({"A_OOS": [.01, .02]}).to_parquet(bt / "oos_returns.parquet")
    identity = {"manifest_version": 1, "spec": {}, "spec_sha1": "same-spec",
                "code": code or {"sha1": "same-source", "files": {}}, "inputs": {},
                "dependencies": {"cvxpy": "1.7.0", "arch": "7.0.0"}}
    rm.write_manifest(bt, identity, started=datetime.now() - timedelta(seconds=2),
                      finished=datetime.now(), command="audit fixture", panel_end=None,
                      n_solver_fallbacks=0)
    return bt, identity


@pytest.mark.xfail(strict=True, reason="A17-R2: code change does not invalidate fit cache")
def test_changed_fitter_is_used_after_code_identity_changes(tmp_path):
    source = tmp_path / "source"
    (source / "pipeline").mkdir(parents=True)
    impl = source / "pipeline" / "fit.py"
    impl.write_text("VERSION = 1\n")
    old_code = rm.code_identity(source)
    bt, identity = minimal_manifest(tmp_path, code=old_code)
    residuals = pd.DataFrame({"A": [.01, -.02, .03, -.01]},
                             index=pd.date_range("2020-01-01", periods=4))
    cache = DiskCache(tmp_path / "cache")
    old = GarchIdioVar()
    old.prepare({}, cache=cache)
    with patch("pipeline.estimation.idio.fit_garch_parallel", return_value=(None, {"A": "old parameters"})):
        old._refit(residuals, ["A"])
    impl.write_text("VERSION = 2\n")
    current = deepcopy(identity)
    current["code"] = rm.code_identity(source)
    assert not rm.reuse_decision(bt, current)[0], "Control: outer result must be rerun"
    warm = GarchIdioVar()
    warm.prepare({}, cache=cache)
    cold = GarchIdioVar()
    cold.prepare({}, cache=DiskCache(tmp_path / "cold-cache"))
    with patch("pipeline.estimation.idio.fit_garch_parallel", return_value=(None, {"A": "new parameters"})) as fitter:
        warm._refit(residuals, ["A"])
        cold._refit(residuals, ["A"])
        print({"outer_reuse": rm.reuse_decision(bt, current), "fitter_calls": fitter.call_count,
               "warm": warm._params, "cold": cold._params})
    assert warm._params == cold._params, "Rerunning under new source still uses the old cached fit"


@pytest.mark.xfail(strict=True, reason="A17-R3: dependency changes are not compared")
def test_changed_numerical_dependency_invalidates_output(tmp_path):
    bt, identity = minimal_manifest(tmp_path)
    changed = deepcopy(identity)
    changed["dependencies"]["cvxpy"] = "1.8.0"
    decision = rm.reuse_decision(bt, changed)
    print({"dependency_before": identity["dependencies"],
           "dependency_after": changed["dependencies"], "reuse": decision})
    assert not decision[0], "Dependency upgrade reuses output from the older numerical implementation"
