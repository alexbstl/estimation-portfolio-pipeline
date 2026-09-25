"""Independent follow-up to the project response; synthetic inputs only.

Run with --runxfail to expose the four remaining correctness failures.
The two ordinary tests adapt the original audit to the corrected APIs.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.alpha_diagnostics import window_masks
from pipeline.backtest import (ProblemCache, Window, drift_between,
                               scatter_to_universe, solve_step, run_walk_forward)
from pipeline.estimation.idio import GarchIdioVar
from pipeline.portfolio import make_parametric_problem, solve_optimization
from pipeline.specs import BacktestSpec
from pipeline.specs.schema import ConstraintsSpec


def test_a03_with_current_refit_signature():
    dates = pd.bdate_range('2020-01-01', periods=120)
    raw = pd.DataFrame(np.random.default_rng(2).normal(0, .02, (120, 2)),
                       index=dates, columns=['A', 'B'])
    cache, calls = {}, []
    def fit(names, residuals, **kwargs):
        calls.append(residuals.copy())
        return pd.DataFrame(), {n: np.array([0., residuals[n].var(), .1, .1, .8])
                                for n in names}
    with patch('pipeline.estimation.idio.fit_garch_parallel', side_effect=fit):
        for multiplier in [.1, .9, .1]:
            estimator = GarchIdioVar(n_jobs=1)
            estimator.prepare({}, cache)
            estimator._refit(raw * multiplier, list(raw.columns))
    assert len(calls) == 2


def test_a15_with_explicit_scoring_horizon():
    dates = pd.date_range('2020-01-03', periods=4, freq='W-FRI')
    masks = window_masks(dates[:2], dates[2], horizon=2)
    assert not masks['selection'].any()


@pytest.mark.xfail(strict=True, reason='Dollar-neutral still starts at net one under default turnover cap')
def test_dollar_neutral_with_default_turnover_is_feasible():
    constraints = ConstraintsSpec(long_only=False, dollar_neutral=True,
                                   max_position=1.).to_dict()
    prob, params = make_parametric_problem(2, 1, constraints)
    weights = solve_optimization(prob, params, np.array([.1, -.1]), np.ones((2, 1)),
                                 np.eye(1), np.ones(2), None, 2, 1, max_position=1.)
    assert prob.status in ('optimal', 'optimal_inaccurate'), (prob.status, weights)
    assert weights.sum() == pytest.approx(0., abs=1e-7)


@pytest.mark.xfail(strict=True, reason='Exiting names are removed before the solver measures turnover')
def test_turnover_limit_includes_membership_exits():
    dates = pd.date_range('2020-01-03', periods=2, freq='W-FRI')
    train = pd.DataFrame(0., index=dates, columns=['A', 'B'])
    window = Window(dates, np.array([True, True, False]), train.columns, train, train)
    bt = BacktestSpec(constraints=ConstraintsSpec(max_position=1., turnover_limit=.3))
    previous = pd.Series([.4, .4, .2], index=['A', 'B', 'C'])
    est = SimpleNamespace(B=np.ones((2, 1)), F=np.eye(1), D_diag=np.ones(2))
    active = solve_step(ProblemCache(bt, bt.constraints.to_dict(), False), bt,
                        est, np.zeros(2), window, previous,
                        pd.Series(0, index=previous.index), 2., False, True)
    full = scatter_to_universe(active, window.active_mask, 3)
    total_traded = np.abs(full - previous.to_numpy()).sum()
    assert total_traded <= .3 + 1e-6, (full, total_traded)


@pytest.mark.xfail(strict=True, reason='Missing-price liquidation is absent from target-minus-pretrade turnover')
def test_reported_trades_include_the_synthetic_liquidation():
    dates = pd.date_range('2020-01-03', periods=3, freq='W-FRI')
    returns = pd.DataFrame([[0., 0.], [0., np.nan], [0., 0.]],
                           index=dates, columns=['A', 'B'])
    initial = np.array([.5, .5])
    pre = drift_between(initial, returns, dates[0], dates[-1])
    # The implementation liquidates B's 0.5 to cash in week 1, then the
    # next target buys B's 0.5 back. No price changes: exactly 1.0 total L1.
    reported_turnover = np.abs(initial - pre).sum()
    assert reported_turnover == pytest.approx(1.0), (pre, reported_turnover)


@pytest.mark.xfail(strict=True, reason='Historical coverage admits a name whose recent prices are absent')
def test_dont_buy_a_name_without_a_current_price(tmp_path):
    dates = pd.date_range('2020-01-03', periods=6, freq='W-FRI')
    raw = pd.DataFrame({'A': np.zeros(6), 'B': [0., 0., 0., np.nan, np.nan, np.nan]},
                       index=dates)
    prices = pd.DataFrame({'A': np.full(6, 10.), 'B': [10., 10., 10., np.nan, np.nan, np.nan]},
                          index=dates)
    data = {'weekly_ret': raw, 'daily_ret': raw, 'prices': prices,
            'universe': raw.columns, 'hist_constituents': None}
    cov = SimpleNamespace(n_factors=0, prepare_walk_forward=lambda *a, **k: None)
    bt = BacktestSpec(strategy='equal', window_weeks=4, rebalance_freq=2)
    with patch('pipeline.backtest.performance_metrics', new=lambda r: pd.Series({'stub': 0.})):
        out = run_walk_forward(bt, data, tmp_path, cov, object(), verbose=False)
    assert out['oos_weights'].loc[dates[4], 'B'] == pytest.approx(0.)
