"""Small correctness fixes from the 2026-09-24 audit, one class per defect.

Each test reproduces the audit's failing case on synthetic data, so a
regression brings the defect straight back into view.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.backtest import backtest_returns, equal_weight_benchmark
from pipeline.data import DataConfig, compute_returns, load_data
from pipeline.estimation.characteristic_panel import clip_returns, compute_panel
from pipeline.portfolio import make_parametric_problem, solve_optimization
from pipeline.specs.loader import load_spec_from_dict


class TestDollarNeutral:
    """A07: sum(w) = 0 used to be added on top of sum(w) = 1 — never feasible."""

    def test_a_dollar_neutral_problem_solves_to_net_zero(self):
        prob, params = make_parametric_problem(2, 1, {"long_only": False,
                                                      "dollar_neutral": True})
        w = solve_optimization(prob, params, np.array([.1, -.1]), np.ones((2, 1)),
                               np.eye(1), np.ones(2), None, 2, 1, max_position=1.)
        assert prob.status == "optimal"
        assert w.sum() == pytest.approx(0.0, abs=1e-7)
        assert w[0] > 0 > w[1]

    def test_a_long_only_problem_is_still_fully_invested(self):
        prob, params = make_parametric_problem(2, 1, {"long_only": True})
        w = solve_optimization(prob, params, np.array([.1, -.1]), np.ones((2, 1)),
                               np.eye(1), np.ones(2), None, 2, 1, max_position=1.)
        assert w.sum() == pytest.approx(1.0, abs=1e-7)

    def test_dollar_neutral_with_long_only_is_refused_at_load(self):
        with pytest.raises(ValueError, match="dollar_neutral"):
            load_spec_from_dict({"defaults": {"backtest": {"constraints": {
                "long_only": True, "dollar_neutral": True}}}})


class TestClipOff:
    """A18: ``max_return: 0`` means off, as it does in ``run_walk_forward``."""

    def test_clip_returns(self):
        r = np.array([-3.0, 0.2, 5.0])
        np.testing.assert_array_equal(clip_returns(r, 0.0), r)
        np.testing.assert_array_equal(clip_returns(r, 1.0), [-1.0, 0.2, 1.0])

    def test_zero_clip_leaves_the_regression_whole(self):
        dates = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
        names = [f"T{i}" for i in range(20)]
        r = pd.DataFrame(np.random.default_rng(6).normal(.01, .02, (60, 20)),
                         index=dates, columns=names)
        constituents = pd.DataFrame({"ticker": names,
                                     "sector": ["Information Technology"] * 20})
        panel = compute_panel(dates[-1], r, r, r.mean(axis=1), constituents,
                              styles=[], industries=False, max_return=0.)
        reconstructed = panel.X.to_numpy() @ panel.f.to_numpy() + panel.e.to_numpy()
        np.testing.assert_allclose(reconstructed, r.iloc[-1].to_numpy())
        assert np.abs(panel.f.to_numpy()).max() > 0


class TestHistoricalConstituentsFlag:
    """A19: the cached membership file was loaded even with the flag off."""

    @pytest.fixture
    def store(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        dates = pd.bdate_range("2020-01-01", periods=30)
        prices = pd.DataFrame(10., index=dates, columns=["A", "B"])
        daily, weekly = compute_returns(prices)
        for frame, name in [(prices, "prices"), (daily, "returns_daily"),
                            (weekly, "returns_weekly"),
                            (pd.DataFrame({"vix": np.ones(30)}, index=dates), "macro"),
                            (pd.DataFrame({"ticker": ["A", "B"]}), "constituents"),
                            (pd.DataFrame({"date": [dates[0]], "ticker": ["A"]}),
                             "sp500_historical_constituents")]:
            frame.to_parquet(d / f"{name}.parquet")
        return tmp_path

    def test_flag_off_loads_no_membership(self, store):
        data = load_data(store, DataConfig(use_historical_constituents=False, min_weeks=1))
        assert data["hist_constituents"] is None

    def test_flag_on_loads_the_cached_file(self, store):
        data = load_data(store, DataConfig(use_historical_constituents=True, min_weeks=1))
        assert list(data["hist_constituents"]["ticker"]) == ["A"]


class TestEqualWeightBenchmark:
    """A14: the benchmark averaged zero-filled names that had no return."""

    def test_names_without_a_return_are_left_out(self):
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        raw = pd.DataFrame({"A": [.1, .1, .1], "B": [np.nan, .3, np.nan]}, index=dates)
        ew = equal_weight_benchmark(raw.fillna(0), raw, dates[1:])
        np.testing.assert_allclose(ew, [.2, .1])


class TestFirstReturn:
    """A02: the first rebalance week summed an all-NaN row to a 0% return."""

    def test_no_return_before_anything_was_held(self):
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        w = pd.DataFrame([[1.]], index=dates[:1], columns=["A"])
        r = pd.DataFrame([[.1], [.2], [.3]], index=dates, columns=["A"])
        out = backtest_returns(w, r)
        assert list(out.index) == list(dates[1:])
        np.testing.assert_allclose(out, [.2, .3])
