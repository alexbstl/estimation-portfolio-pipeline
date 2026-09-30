"""Run identity and the reuse rule (``pipeline/run_manifest.py``, audit A17).

A saved backtest is reused only when its manifest matches the current spec,
code and inputs. These tests pin what goes into the identity, what does not
(the evaluation block), and the runner's reuse/rerun decisions on a tiny
synthetic experiment written under ``tmp_path``.
"""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import run_experiment as runner
from pipeline import run_manifest
from pipeline.data.universe import compute_returns
from pipeline.specs import resolve_strategy
from pipeline.specs.loader import load_spec_from_dict

N_TICKERS = 20
N_WEEKS = 180

SPEC_YAML = """
experiment:
  name: manifest_test
  output_subdir: manifest_test

  data:
    source: sp500
    start_date: "2018-01-01"
    use_historical_constituents: false

  defaults:
    covariance:
      method: pca_kalman
      factor_model: {{ n_factors: 2 }}
      idiosyncratic: {{ method: sample }}
    returns:
      method: risk_only
    backtest:
      strategy: meanvar
      window_weeks: 52
      rebalance_freq: 8
      risk_aversion: 3.0
      warmup_weeks: 0
      constraints: {{ long_only: true, max_position: 0.2 }}
      # A 180-week panel: shorter than the default three-year history rule.
      eligibility: {{ min_history_weeks: null }}

  evaluation:
    benchmark: equal
    risk_free: ""
    holdout_start: {holdout}

  strategies:
    A: {{}}
    B:
      backtest: {{ risk_aversion: {ra_b} }}
"""


def _write_spec(path, ra_b=5.0, holdout="null"):
    path.write_text(SPEC_YAML.format(ra_b=ra_b, holdout=holdout))
    return path


@pytest.fixture
def experiment(tmp_path):
    """A synthetic ``output/data`` directory and a two-strategy spec that reads it."""
    output_dir = tmp_path / "output"
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True)
    rng = np.random.RandomState(3)
    tickers = [f"T{i:02d}" for i in range(N_TICKERS)]
    daily_idx = pd.date_range("2018-01-01", periods=N_WEEKS * 5, freq="B")
    beta = rng.randn(N_TICKERS, 2)
    daily_ret = (rng.randn(len(daily_idx), 2) * 0.008 @ beta.T
                 + rng.randn(len(daily_idx), N_TICKERS) * 0.004)
    prices = pd.DataFrame(100 * np.cumprod(1 + daily_ret, axis=0),
                          index=daily_idx, columns=tickers)
    daily, weekly = compute_returns(prices)
    prices.to_parquet(data_dir / "prices.parquet")
    daily.to_parquet(data_dir / "returns_daily.parquet")
    weekly.to_parquet(data_dir / "returns_weekly.parquet")
    pd.DataFrame({"vix": 15 + np.abs(np.cumsum(rng.randn(len(daily_idx)) * 0.05))},
                 index=daily_idx).to_parquet(data_dir / "macro.parquet")
    pd.DataFrame({"ticker": tickers, "sector": ["Information Technology"] * N_TICKERS}
                 ).to_parquet(data_dir / "constituents.parquet")
    return _write_spec(tmp_path / "manifest_test.yaml"), output_dir


def _bt_dir(output_dir, name):
    return output_dir / "backtest_compare" / "manifest_test" / name / "backtest"


def _run(spec_path, output_dir, **kwargs):
    return runner.run_experiment(spec_path, output_dir=output_dir, use_cache=False, **kwargs)


def _ran(spec_path, output_dir, **kwargs) -> list:
    """Run the experiment and return the names ``run_strategies`` was asked to run."""
    asked = []
    real = runner.run_strategies

    def spy(spec_path, names, *args, **kw):
        asked.extend(names)
        return real(spec_path, names, *args, **kw)

    with patch.object(runner, "run_strategies", side_effect=spy):
        _run(spec_path, output_dir, **kwargs)
    return asked


# ---------------------------------------------------------------------------
# What the identity covers
# ---------------------------------------------------------------------------

def _identity(spec, name, data, **kw):
    cov, ret, bt = resolve_strategy(spec, name)
    return run_manifest.run_identity(cov, ret, bt, spec.data, data, **kw)


def _panel_data():
    idx = pd.date_range("2020-01-03", periods=10, freq="W-FRI")
    weekly = pd.DataFrame(np.arange(20.0).reshape(10, 2) / 100, index=idx, columns=["A", "B"])
    return {"weekly_ret": weekly, "universe": ["A", "B"],
            "constituents": pd.DataFrame({"ticker": ["A", "B"], "sector": ["X", "Y"]})}


BASE = {"name": "t", "defaults": {"backtest": {"risk_aversion": 3.0}},
        "strategies": {"A": {}}}


def test_identity_changes_with_risk_aversion():
    data = _panel_data()
    code = {"sha1": "fixed", "files": {}}
    one = _identity(load_spec_from_dict(BASE), "A", data, code=code)
    other = load_spec_from_dict({**BASE, "strategies": {"A": {"backtest": {"risk_aversion": 99.0}}}})
    two = _identity(other, "A", data, code=code)
    assert one["spec_sha1"] != two["spec_sha1"]
    assert one["inputs"] == two["inputs"]


def test_identity_changes_with_a_panel_value():
    spec = load_spec_from_dict(BASE)
    data = _panel_data()
    moved = {**data, "weekly_ret": data["weekly_ret"].copy()}
    moved["weekly_ret"].iloc[3, 1] += 1e-9
    one, two = run_manifest.input_digests(data), run_manifest.input_digests(moved)
    assert one["weekly_ret"] != two["weekly_ret"]
    assert {k: v for k, v in one.items() if k != "weekly_ret"} == \
           {k: v for k, v in two.items() if k != "weekly_ret"}
    assert one["daily_ret"] is None      # absent inputs are recorded, not skipped
    code = {"sha1": "fixed", "files": {}}
    assert _identity(spec, "A", data, code=code)["spec_sha1"] == \
           _identity(spec, "A", moved, code=code)["spec_sha1"]


def test_identity_changes_with_a_membership_table():
    data = _panel_data()
    moved = {**data, "constituents": data["constituents"].assign(sector=["X", "X"])}
    assert (run_manifest.input_digests(data)["constituents"]
            != run_manifest.input_digests(moved)["constituents"])


def test_identity_changes_with_a_pipeline_source_file(tmp_path):
    """Contents, not the git revision: an uncommitted edit is a new identity."""
    (tmp_path / "pipeline").mkdir()
    source = tmp_path / "pipeline" / "model.py"
    source.write_text("X = 1\n")
    (tmp_path / "run_experiment.py").write_text("")
    before = run_manifest.code_identity(tmp_path)
    source.write_text("X = 2\n")
    after = run_manifest.code_identity(tmp_path)
    assert before["sha1"] != after["sha1"]
    assert set(before["files"]) == {"pipeline/model.py", "run_experiment.py"}


def test_repo_code_identity_covers_the_runner_and_pipeline():
    files = run_manifest.code_identity()["files"]
    assert "run_experiment.py" in files
    assert "pipeline/run_manifest.py" in files
    assert all(f.startswith("pipeline/") or f == "run_experiment.py" for f in files)


def test_evaluation_block_is_not_part_of_the_identity():
    data = _panel_data()
    code = {"sha1": "fixed", "files": {}}
    scored = load_spec_from_dict({**BASE, "evaluation": {"holdout_start": "2020-01-01",
                                                         "rank_by": "Sharpe"}})
    assert _identity(load_spec_from_dict(BASE), "A", data, code=code)["spec_sha1"] == \
           _identity(scored, "A", data, code=code)["spec_sha1"]


def test_identity_leaves_out_credentials_and_parallelism():
    spec = load_spec_from_dict({**BASE, "data": {"fred_api_key": "not-a-real-key"}})
    cov, ret, bt = resolve_strategy(spec, "A")
    identity = run_manifest.run_identity(cov, ret, bt, spec.data, _panel_data(),
                                         code={"sha1": "fixed", "files": {}})
    assert "not-a-real-key" not in run_manifest.spec_json(identity["spec"])
    faster = replace(cov, idiosyncratic=replace(cov.idiosyncratic, n_jobs=4))
    assert run_manifest.run_identity(faster, ret, bt, spec.data, _panel_data(),
                                     code={"sha1": "fixed", "files": {}}
                                     )["spec_sha1"] == identity["spec_sha1"]


# ---------------------------------------------------------------------------
# The reuse rule, on a real (tiny) run
# ---------------------------------------------------------------------------

def test_unchanged_spec_reuses_and_changed_risk_aversion_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    assert _ran(spec_path, output_dir) == ["A", "B"]         # nothing saved yet
    manifest = run_manifest.read_manifest(_bt_dir(output_dir, "A"))
    assert manifest["panel_end"] and "oos_returns.parquet" in manifest["outputs"]
    returns_before = pd.read_parquet(output_dir / "backtest_compare" / "manifest_test"
                                     / "all_oos_returns.parquet")

    capsys.readouterr()
    assert _ran(spec_path, output_dir) == []                 # unchanged: both reused
    printed = capsys.readouterr().out
    assert printed.count("reused  spec, code, inputs and environment match") == 2
    returns_after = pd.read_parquet(output_dir / "backtest_compare" / "manifest_test"
                                    / "all_oos_returns.parquet")
    pd.testing.assert_frame_equal(returns_before, returns_after, check_freq=False)

    _write_spec(spec_path, ra_b=9.0)
    assert _ran(spec_path, output_dir) == ["B"]              # only the changed row
    assert "backtest.risk_aversion 5.0 -> 9.0" in capsys.readouterr().out


def test_evaluation_only_change_reuses(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    _write_spec(spec_path, holdout='"2019-06-01"')
    assert _ran(spec_path, output_dir) == []


def test_missing_manifest_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    run_manifest.manifest_path(_bt_dir(output_dir, "A")).unlink()
    capsys.readouterr()
    assert _ran(spec_path, output_dir) == ["A"]
    assert "rerun   no manifest" in capsys.readouterr().out


def test_force_backtest_reruns_everything(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    assert _ran(spec_path, output_dir, force_backtest=True) == ["A", "B"]


def test_modified_output_reruns(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    weights = _bt_dir(output_dir, "B") / "oos_weights.parquet"
    pd.read_parquet(weights).mul(2).to_parquet(weights)
    assert _ran(spec_path, output_dir) == ["B"]


def test_changed_input_panel_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    macro_path = output_dir / "data" / "macro.parquet"
    pd.read_parquet(macro_path).mul(1.01).to_parquet(macro_path)
    capsys.readouterr()
    assert _ran(spec_path, output_dir) == ["A", "B"]
    assert "inputs changed: macro" in capsys.readouterr().out


def test_result_cache_invalidated_by_changed_risk_aversion(tmp_path):
    """The audit's A17 reproduction: fresh outputs from another configuration."""
    spec = load_spec_from_dict({"name": "audit",
                                "defaults": {"backtest": {"risk_aversion": 99.}},
                                "strategies": {"A": {}}})
    out = tmp_path / "backtest_compare" / "audit"
    bt = out / "A" / "backtest"
    bt.mkdir(parents=True)
    frame = pd.DataFrame({"A": [.01, .02]},
                         index=pd.date_range("2020-01-03", periods=2, freq="W-FRI"))
    frame.to_parquet(bt / "oos_returns.parquet")
    frame.to_parquet(out / "all_oos_returns.parquet")
    with patch.object(runner, "load_spec", return_value=spec), \
         patch.object(runner, "ensure_data",
                      return_value={"universe": ["X"], "weekly_ret": frame}), \
         patch.object(runner, "_evaluate_and_save", return_value={}), \
         patch.object(runner, "_print_metrics"), \
         patch.object(runner, "run_strategies",
                      side_effect=RuntimeError("fresh backtest requested")):
        with pytest.raises(RuntimeError, match="fresh backtest requested"):
            runner.run_experiment(tmp_path / "changed.yaml", output_dir=tmp_path)


# ---------------------------------------------------------------------------
# Written last, and only on completion
# ---------------------------------------------------------------------------

def test_manifest_is_written_after_every_output(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    manifest_path = run_manifest.manifest_path(bt)
    manifest = run_manifest.read_manifest(bt)
    for name, sha1 in manifest["outputs"].items():
        assert (bt / name).stat().st_mtime <= manifest_path.stat().st_mtime
        assert run_manifest.file_sha1(bt / name) == sha1
    assert not list(bt.glob("*.tmp"))


def test_failed_run_leaves_the_previous_run_untouched(experiment):
    """A run that dies after writing some outputs must not look complete, and
    must not disturb the finished run it was replacing: it wrote into its own
    staging directory, which is removed, and ``backtest/`` is never touched."""
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    before = {path.name: path.read_bytes() for path in bt.iterdir()}

    def dies_mid_run(bt_spec, data, strategy_dir, *args, **kwargs):
        (strategy_dir / "backtest").mkdir()
        pd.DataFrame({"x": [1.0]}).to_parquet(strategy_dir / "backtest" / "oos_weights.parquet")
        raise RuntimeError("solver crashed")

    with patch.object(runner, "run_walk_forward", side_effect=dies_mid_run):
        with pytest.raises(RuntimeError, match="solver crashed"):
            runner.run_strategy(spec_path, "A", output_dir,
                                {"cache_dir": None, "garch_jobs": 1, "verbose": False})
    assert {path.name: path.read_bytes() for path in bt.iterdir()} == before
    assert not list(bt.parent.glob("backtest.*"))            # no staging left behind


# ---------------------------------------------------------------------------
# A run owns a complete output set (audit A17-R1)
# ---------------------------------------------------------------------------

def _outputs(bt):
    return sorted(p.name for p in bt.iterdir() if p.name != "manifest.json")


def test_published_directory_holds_exactly_the_listed_outputs(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    assert _outputs(bt) == sorted(run_manifest.read_manifest(bt)["outputs"])
    assert sorted(p.name for p in bt.parent.iterdir()) == ["backtest",
                                                           "risk_diagnostics_rolling.parquet"]


def test_optimized_to_equal_drops_the_old_risk_diagnostics(experiment, capsys):
    """The validator's reproduction: keep the row's name, switch it to equal weight.

    The optimized run's risk diagnostics must be gone, not scored against the
    equal-weight portfolio, and the second run must be reusable as itself.
    """
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    compare_dir = bt.parent.parent
    assert (bt / "risk_diagnostics.parquet").exists()
    assert "A" in pd.read_parquet(compare_dir / "risk_metrics.parquet").index

    spec_path.write_text(spec_path.read_text().replace("strategy: meanvar", "strategy: equal"))
    assert _ran(spec_path, output_dir) == ["A", "B"]
    manifest = run_manifest.read_manifest(bt)
    assert not (bt / "risk_diagnostics.parquet").exists()
    assert "risk_diagnostics.parquet" not in manifest["outputs"]
    assert _outputs(bt) == sorted(manifest["outputs"])
    assert "A" not in runner._backtest_frames(compare_dir, ["A"])[4]
    assert "A" not in pd.read_parquet(compare_dir / "risk_metrics.parquet").index
    assert not (bt.parent / "risk_diagnostics_rolling.parquet").exists()

    capsys.readouterr()
    assert _ran(spec_path, output_dir) == []
    assert capsys.readouterr().out.count("reused  spec, code, inputs and environment match") == 2


def test_factor_forecast_to_no_factor_forecast(experiment):
    """A row that stops forecasting in factor space loses its forecast file,
    and the alpha scoring stops seeing the old signal files."""
    spec_path, output_dir = experiment
    spec_path.write_text(spec_path.read_text().replace(
        "method: risk_only",
        "method: macro_kalman"))
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    assert (bt / "factor_forecast.parquet").exists()
    assert (bt / "mu.parquet").exists()

    spec_path.write_text(spec_path.read_text().replace("strategy: meanvar", "strategy: equal"))
    _ran(spec_path, output_dir)
    for name in ("factor_forecast.parquet", "mu.parquet", "sigma.parquet"):
        assert not (bt / name).exists()
    assert _outputs(bt) == sorted(run_manifest.read_manifest(bt)["outputs"])
    alpha = output_dir / "backtest_compare" / "manifest_test" / runner.ALPHA_METRICS_FILE
    assert not alpha.exists() or "A" not in pd.read_parquet(alpha).index
    assert _ran(spec_path, output_dir) == []


def test_unlisted_file_in_backtest_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    pd.DataFrame({"pred_var_port": [123.0]}).to_parquet(bt / "risk_diagnostics_old.parquet")
    capsys.readouterr()
    assert _ran(spec_path, output_dir) == ["A"]
    assert "files the manifest does not list: risk_diagnostics_old.parquet" in \
        capsys.readouterr().out
    assert not (bt / "risk_diagnostics_old.parquet").exists()


def test_missing_listed_output_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    (_bt_dir(output_dir, "B") / "trades.parquet").unlink()
    capsys.readouterr()
    assert _ran(spec_path, output_dir) == ["B"]
    assert "output trades.parquet is missing" in capsys.readouterr().out


def test_readers_ignore_files_the_manifest_does_not_list(experiment):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    bt = _bt_dir(output_dir, "A")
    listed = run_manifest.manifest_outputs(bt)
    assert set(listed) == set(run_manifest.read_manifest(bt)["outputs"])
    manifest = run_manifest.read_manifest(bt)
    del manifest["outputs"]["risk_diagnostics.parquet"]
    run_manifest.manifest_path(bt).write_text(__import__("json").dumps(manifest))
    assert "A" not in runner._backtest_frames(bt.parent.parent, ["A"])[4]


# ---------------------------------------------------------------------------
# The numerical environment is part of the identity (audit A17-R3)
# ---------------------------------------------------------------------------

def _record_versions(bt, **versions):
    """Rewrite the manifest as if the run had used other package versions."""
    import json
    manifest = run_manifest.read_manifest(bt)
    manifest["dependencies"].update(versions)
    run_manifest.manifest_path(bt).write_text(json.dumps(manifest))


def test_recorded_versions_include_the_solvers():
    versions = run_manifest.dependency_versions()
    for package in ("python", "numpy", "pandas", "scipy", "scikit-learn", "cvxpy",
                    "clarabel", "scs", "arch"):
        assert package in versions


def test_changed_package_version_reruns(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    _record_versions(_bt_dir(output_dir, "A"), cvxpy="1.7.0")
    capsys.readouterr()
    assert _ran(spec_path, output_dir) == ["A"]
    current = run_manifest.package_version("cvxpy")
    assert f"rerun   environment changed: cvxpy 1.7.0 -> {current}" in capsys.readouterr().out


def test_reuse_across_environments_reuses_and_says_so(experiment, capsys):
    spec_path, output_dir = experiment
    _ran(spec_path, output_dir)
    _record_versions(_bt_dir(output_dir, "A"), cvxpy="1.7.0")
    capsys.readouterr()
    assert _ran(spec_path, output_dir, reuse_across_environments=True) == []
    current = run_manifest.package_version("cvxpy")
    assert (f"reused  environment differs, reused on request: cvxpy 1.7.0 -> {current}"
            in capsys.readouterr().out)
