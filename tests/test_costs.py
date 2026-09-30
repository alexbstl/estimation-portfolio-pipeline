"""The cost account: trading and borrow costs debited from the realised returns."""
import numpy as np
import pandas as pd
import pytest

from pipeline.backtest import book_path, drift_between, rebalance_trades
from pipeline.costs import break_even_bps, cost_frame, debit_week, traded_per_week
from pipeline.evaluation import cost_columns
from pipeline.specs.schema import ConstraintsSpec, CostsSpec

WEEKS = pd.date_range("2020-01-03", periods=5, freq="W-FRI")


def _ledger(rows):
    return pd.DataFrame(rows, columns=["date", "ticker", "weight", "kind"]).set_index("date")


class TestDebitWeek:
    def test_a_trade_is_paid_in_the_first_week_after_it(self):
        # Returns start the week after the first rebalance (WEEKS[0]).
        weeks = WEEKS[1:]
        assert list(debit_week([WEEKS[0], WEEKS[2]], weeks)) == [0, 2]

    def test_a_trade_after_the_last_week_is_paid_in_the_last_week(self):
        weeks = WEEKS[1:]
        assert list(debit_week([WEEKS[-1], WEEKS[-1] + pd.Timedelta(days=7)], weeks)) == [3, 3]


class TestCostFrame:
    def test_every_ledger_trade_pays_forced_ones_included(self):
        """1.0 bought from cash, then 0.1 exit + 0.05 limit + 0.15 rebalance:
        10 bp per side is 10 bp and 3 bp, in the week after each."""
        ledger = _ledger([
            (WEEKS[0], "A", .5, "rebalance"), (WEEKS[0], "B", .5, "rebalance"),
            (WEEKS[2], "B", -.1, "exit"), (WEEKS[2], "A", -.05, "limit"),
            (WEEKS[2], "C", .15, "rebalance"),
        ])
        gross = pd.Series(0.01, index=WEEKS[1:])
        frame = cost_frame(gross, pd.Series(0.0, index=gross.index), ledger,
                           CostsSpec(bps_per_side=10.0, borrow_bps_per_year=0.0))
        np.testing.assert_allclose(frame["traded"], [1.0, 0.0, 0.3, 0.0])
        np.testing.assert_allclose(frame["trading_cost"], [1e-3, 0.0, 3e-4, 0.0])
        np.testing.assert_allclose(frame["net"], gross - frame["trading_cost"])

    def test_borrow_is_charged_weekly_on_the_short_side_held(self):
        gross = pd.Series(0.0, index=WEEKS[1:])
        short = pd.Series([0.25, 0.25, 0.0, 0.5], index=gross.index)
        frame = cost_frame(gross, short, _ledger([]),
                           CostsSpec(bps_per_side=0.0, borrow_bps_per_year=52.0))
        # 52 bp a year is 1 bp a week on the short gross exposure.
        np.testing.assert_allclose(frame["borrow_cost"], short * 1e-4)
        np.testing.assert_allclose(frame["net"], -short * 1e-4)

    def test_zero_costs_reproduce_the_gross_series(self):
        gross = pd.Series([.01, -.02, .03], index=WEEKS[1:4])
        ledger = _ledger([(WEEKS[0], "A", 1.0, "rebalance")])
        frame = cost_frame(gross, pd.Series(.3, index=gross.index), ledger,
                           CostsSpec(bps_per_side=0.0, borrow_bps_per_year=0.0))
        pd.testing.assert_series_equal(frame["net"], gross, check_names=False,
                                       check_freq=False)

    def test_the_ledger_of_a_simulated_book_is_paid_in_full(self):
        """drift_between + rebalance_trades, the backtest's own ledger: the
        total debited equals the total |trade| times the rate."""
        returns = pd.DataFrame([[0., 0.], [.1, np.nan], [0., 0.], [-.05, .02]],
                               index=WEEKS[:4], columns=["A", "B"])
        ledger = rebalance_trades(WEEKS[0], returns.columns, np.zeros(2),
                                  np.array([.5, .5]), np.array([True, True]),
                                  ConstraintsSpec(max_position=1.))
        pre = drift_between(np.array([.5, .5]), returns, WEEKS[0], WEEKS[2], ledger)
        ledger += rebalance_trades(WEEKS[2], returns.columns, pre, np.array([.5, .5]),
                                   np.array([True, True]), ConstraintsSpec(max_position=1.))
        trades = _ledger(ledger)
        targets = pd.DataFrame([[.5, .5], [.5, .5]], index=WEEKS[[0, 2]],
                               columns=returns.columns)
        path = book_path(targets, returns)
        frame = cost_frame(path.returns, path.short_exposure, trades,
                           CostsSpec(bps_per_side=5.0))
        assert frame["traded"].sum() == pytest.approx(trades["weight"].abs().sum())
        assert frame["trading_cost"].sum() == pytest.approx(
            trades["weight"].abs().sum() * 5e-4)
        assert (frame["borrow_cost"] == 0).all()      # long only


class TestShortExposure:
    def test_the_short_side_held_is_the_drifted_one(self):
        returns = pd.DataFrame([[0., 0.], [.1, .1], [0., 0.]], index=WEEKS[:3],
                               columns=["A", "B"])
        targets = pd.DataFrame([[1.2, -.2]], index=WEEKS[:1], columns=returns.columns)
        path = book_path(targets, returns)
        # Week 1 holds the target; week 2 the drifted book: B -0.22 / 1.1.
        np.testing.assert_allclose(path.short_exposure, [.2, .22 / 1.1])


class TestBreakEven:
    def test_break_even_is_where_the_excess_return_is_zero(self):
        """10 bp a week of gross excess, 0.2 traded a week: 50 bp per side."""
        weeks = WEEKS[1:]
        frame = pd.DataFrame({"gross": .0012, "traded": .2, "borrow_cost": 0.0,
                              "trading_cost": 0.0, "short_exposure": 0.0, "net": .0012},
                             index=weeks)
        rf = pd.Series(.0002, index=weeks)
        b = break_even_bps(frame, rf)
        assert b == pytest.approx(50.0)
        # Charging exactly b bp per side leaves nothing over the risk-free rate.
        net = frame["gross"] - frame["traded"] * b * 1e-4
        assert (net - rf).mean() == pytest.approx(0.0, abs=1e-15)

    def test_no_trading_has_no_break_even(self):
        frame = pd.DataFrame({"gross": [.01], "traded": [0.0], "borrow_cost": [0.0]})
        assert np.isnan(break_even_bps(frame))

    def test_the_evaluation_columns(self):
        weeks = WEEKS[1:]
        gross = pd.Series([.01, -.005, .02, .0], index=weeks)
        frame = cost_frame(gross, pd.Series(0.0, index=weeks),
                           _ledger([(WEEKS[0], "A", 1.0, "rebalance")]), CostsSpec())
        cols = cost_columns(frame, None)
        assert cols["Gross Sharpe"] == pytest.approx(
            round(gross.mean() * 52 / (gross.std() * np.sqrt(52)), 3))
        assert cols["Cost %/yr"] == pytest.approx(round(5e-4 / 4 * 52 * 100, 2))
        assert np.isnan(cost_columns(None, None)["Break-even bps"])


class TestNetIsPrimary:
    def test_the_runner_scores_the_net_column(self):
        from run_experiment import _strategy_result
        oos = pd.DataFrame({"X_OOS": [.01, .02], "X_NET": [.009, .019],
                            "EW_Bench": [.0, .0]}, index=WEEKS[1:3])
        result = _strategy_result("X", oos, 0.0, 0)
        assert list(result["returns"]) == [.009, .019]
        # A run saved before costs existed is scored on its gross column.
        legacy = _strategy_result("X", oos.drop(columns="X_NET"), 0.0, 0)
        assert list(legacy["returns"]) == [.01, .02]

    def test_the_absolute_table_is_net_with_the_gross_beside_it(self):
        from pipeline.evaluation import evaluate
        from pipeline.specs.schema import EvaluationSpec
        rng = np.random.default_rng(3)
        weeks = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
        gross = pd.Series(rng.normal(.002, .02, 60), index=weeks)
        frame = cost_frame(gross, pd.Series(0.0, index=weeks),
                           _ledger([(d, "A", .3, "rebalance") for d in weeks[::2]]),
                           CostsSpec(bps_per_side=20.0))
        returns = pd.DataFrame({"X": frame["net"], "EW Benchmark": gross})
        absolute, _, _ = evaluate(returns, EvaluationSpec(benchmark="equal", risk_free=""),
                                  {}, costs_by_strategy={"X": frame})
        net_sharpe = frame["net"].mean() * 52 / (frame["net"].std() * np.sqrt(52))
        assert absolute.loc["X", "Sharpe"] == pytest.approx(round(net_sharpe, 3))
        assert absolute.loc["X", "Gross Sharpe"] > absolute.loc["X", "Sharpe"]
        assert np.isnan(absolute.loc["EW Benchmark", "Gross Sharpe"])
