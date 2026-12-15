"""Round-two checks against 87ffce9. Synthetic, offline, no production writes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.backtest import (drift_between, rebalance_trades, select_window,
                               turnover_budget)
from pipeline.data import compute_returns
from pipeline.data.universe import splice_renamed_columns
from pipeline.metrics import ledger_turnover
from pipeline.specs import BacktestSpec, ConstraintsSpec


def test_liquidation_is_counted_by_the_new_ledger():
    dates = pd.date_range('2020-01-03', periods=3, freq='W-FRI')
    returns = pd.DataFrame([[0., 0.], [0., np.nan], [0., 0.]],
                           index=dates, columns=['A', 'B'])
    target, ledger = np.array([.5, .5]), []
    pre = drift_between(target, returns, dates[0], dates[-1], ledger)
    ledger += rebalance_trades(dates[-1], returns.columns, pre, target,
                               np.array([True, True]), ConstraintsSpec(max_position=1.))
    total, forced = ledger_turnover(pd.DataFrame(ledger).set_index('date'), dates[[0, 2]])
    assert total.sum() == pytest.approx(1.)
    assert forced.sum() == pytest.approx(.5)


def test_membership_exit_is_recorded_and_exempt_under_new_policy():
    constraints = ConstraintsSpec(max_position=1., turnover_limit=.3)
    pre, target = np.array([.4, .4, .2]), np.array([.5, .5, 0.])
    ledger = pd.DataFrame(rebalance_trades(pd.Timestamp('2020-01-03'), ['A', 'B', 'C'],
                                          pre, target, np.array([True, True, False]),
                                          constraints))
    assert ledger['weight'].abs().sum() == pytest.approx(.4)
    assert ledger.loc[ledger['kind'] == 'exit', 'weight'].abs().sum() == pytest.approx(.2)
    assert turnover_budget(constraints, pre[:2]) == pytest.approx(.5)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Weekly last-observation returns do not establish an executable rebalance price')
def test_zero_stale_weeks_does_not_admit_a_stopped_daily_feed():
    dates = pd.bdate_range('2020-01-06', '2020-01-24')
    prices = pd.DataFrame({'A': 100. + np.arange(len(dates)),
                           'B': 100. + np.arange(len(dates))}, index=dates)
    prices.loc['2020-01-22':, 'B'] = np.nan   # Last price Tuesday Jan 21; rebalance Friday Jan 24.
    daily, weekly = compute_returns(prices)
    bt = BacktestSpec(window_weeks=1, max_stale_weeks=0)
    window = select_window(dates[-1], bt, prices.columns, weekly, weekly.fillna(0),
                            daily.fillna(0), None)
    assert not window.active_mask[1], (weekly, window.active_mask)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Trades after the last rebalance are recorded but omitted from turnover')
def test_ledger_turnover_includes_the_final_holding_interval():
    dates = pd.date_range('2020-01-03', periods=4, freq='W-FRI')
    returns = pd.DataFrame([[0., 0.], [0., 0.], [0., 0.], [0., np.nan]],
                           index=dates, columns=['A', 'B'])
    ledger = []
    drift_between(np.array([.5, .5]), returns, dates[2], dates[3], ledger)
    trades = pd.DataFrame(ledger).set_index('date')
    total, forced = ledger_turnover(trades, dates[[0, 2]])
    assert total.sum() == pytest.approx(trades['weight'].abs().sum())


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Splicing already-computed returns loses the return across the ticker change')
def test_spliced_returns_match_the_spliced_price_history():
    dates = pd.date_range('2020-01-03', periods=3, freq='W-FRI')
    prices = pd.DataFrame({'OLD': [100., np.nan, np.nan],
                           'NEW': [np.nan, 110., 121.]}, index=dates)
    daily, _ = compute_returns(prices)
    mapping = {'OLD': 'NEW'}
    spliced_prices = splice_renamed_columns(prices, mapping)
    spliced_returns = splice_renamed_columns(daily, mapping)
    expected, _ = compute_returns(spliced_prices)
    assert spliced_returns.reindex(expected.index).loc[dates[1], 'NEW'] == pytest.approx(.1)
