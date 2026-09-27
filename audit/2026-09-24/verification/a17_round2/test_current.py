"""Independent checks of the A17 repairs and the acknowledged price-key gap.

Temporary synthetic outputs only; no production data/cache writes.
"""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_run_manifest import experiment, _run, _bt_dir
from test_fundamentals import _returns_panel, _prices_panel, _fundamentals, _constituents, TICKERS
from pipeline import run_manifest as rm
from pipeline.cache import DiskCache
from pipeline.estimation.idio import GarchIdioVar
from pipeline.estimation.factor_models import CharacteristicFactorModel
from pipeline.alpha_diagnostics import load_signals
import run_experiment as runner


def test_strategy_transition_and_unlisted_output(experiment):
    spec, output = experiment
    _run(spec, output)
    bt = _bt_dir(output, "A")
    assert (bt / "risk_diagnostics.parquet").exists()
    spec.write_text(spec.read_text().replace("strategy: meanvar", "strategy: equal"))
    _run(spec, output)
    manifest = rm.read_manifest(bt)
    assert not (bt / "risk_diagnostics.parquet").exists()
    assert "A" not in runner._backtest_frames(bt.parent.parent, ["A"])[4]
    assert "A" not in pd.read_parquet(bt.parent.parent / "risk_metrics.parquet").index
    assert load_signals(bt)["mu"] is None
    assert rm.reuse_decision(bt, manifest)[0]
    pd.DataFrame({"pred_var_port": [123.0]}).to_parquet(bt / "risk_diagnostics.parquet")
    assert not rm.reuse_decision(bt, manifest)[0]
    assert "A" not in runner._backtest_frames(bt.parent.parent, ["A"])[4]


def test_real_fit_namespace_blocks_previous_fitter(tmp_path):
    source = tmp_path / "source"
    for name in GarchIdioVar.FIT.sources:
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((ROOT / name).read_bytes())
    def cache(directory):
        ns = rm.fit_cache_namespaces(source, fits=(GarchIdioVar.FIT,))
        return DiskCache(directory, namespaces=ns)
    residuals = pd.DataFrame({"A": [.01, -.02, .03, -.01]},
                             index=pd.date_range("2020-01-01", periods=4))
    def refit(handle, answer):
        model = GarchIdioVar()
        model.prepare({}, cache=handle)
        with patch("pipeline.estimation.idio.fit_garch_parallel", return_value=(None, {"A": answer})):
            model._refit(residuals, ["A"])
        return model._params
    before = cache(tmp_path / "warm")
    assert refit(before, "old") == {"A": "old"}
    assert refit(before, "not called") == {"A": "old"}
    p = source / "pipeline/estimation/garch.py"
    p.write_text(p.read_text() + "\n# controlled implementation revision\n")
    after = cache(tmp_path / "warm")
    assert after.namespaces != before.namespaces
    assert refit(after, "new") == refit(cache(tmp_path / "cold"), "new") == {"A": "new"}


def test_dependency_change_requires_explicit_override(tmp_path):
    pd.DataFrame({"A_OOS": [.01]}).to_parquet(tmp_path / "oos_returns.parquet")
    identity = {"manifest_version": rm.MANIFEST_VERSION, "spec": {}, "spec_sha1": "same",
                "code": {"sha1": "same", "files": {}}, "inputs": {},
                "dependencies": rm.dependency_versions()}
    rm.write_manifest(tmp_path, identity, started=datetime.now() - timedelta(seconds=1),
                      finished=datetime.now(), command="audit", panel_end=None, n_solver_fallbacks=0)
    changed = deepcopy(identity)
    changed["dependencies"]["clarabel"] = "different-version"
    assert not rm.reuse_decision(tmp_path, changed)[0]
    reuse, reason = rm.reuse_decision(tmp_path, changed, across_environments=True)
    assert reuse and "clarabel" in reason and "on request" in reason


@pytest.mark.xfail(strict=True, reason="Acknowledged: characteristic panel key omits prices used by size/value")
def test_price_level_change_warm_panel_matches_cold(tmp_path):
    weekly = _returns_panel()
    data = {"weekly_ret": weekly, "daily_ret": weekly, "prices": _prices_panel(weekly.index),
            "benchmark_weekly_ret": weekly[["T00"]].rename(columns={"T00": "SPY"}),
            "constituents": _constituents(TICKERS), "fundamentals": _fundamentals(TICKERS),
            "universe": TICKERS}
    date = weekly.index[-1]
    def prepared(data, cache):
        model = CharacteristicFactorModel(n_factors=0, styles=["size", "value"], industries=False)
        model.prepare(data, cache=cache)
        return model
    shared = rm.fit_cache(tmp_path / "warm")
    old = prepared(data, shared)
    old_panel = old._exposure_panel(date)
    changed = {**data, "prices": data["prices"].copy()}
    changed["prices"]["T00"] *= 2.0
    warm = prepared(changed, shared)
    cold = prepared(changed, rm.fit_cache(tmp_path / "cold"))
    assert rm.input_digests(data)["prices"] != rm.input_digests(changed)["prices"]
    assert old.panel_key(date) == warm.panel_key(date)
    warm_panel, cold_panel = warm._exposure_panel(date), cold._exposure_panel(date)
    assert np.allclose(old_panel.X, warm_panel.X)
    print({"same_cache_key": True,
           "max_exposure_difference_warm_vs_cold": float(np.max(np.abs(warm_panel.X - cold_panel.X)))})
    np.testing.assert_allclose(warm_panel.X, cold_panel.X, rtol=1e-12, atol=1e-12)
