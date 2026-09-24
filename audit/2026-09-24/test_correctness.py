"""Independent correctness expectations from the 2026-09-24 audit.

These are deliberately failing expectations, not fixes. Run with:
    .venv/bin/python -m pytest audit/2026-09-24/test_correctness.py -q --runxfail
Default execution marks confirmed defects xfail; strict=True flags changed behavior.
All inputs are synthetic; no downloads, broker calls, or existing output writes.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.backtest import backtest_returns, factor_forecast_row, run_walk_forward
from pipeline.data.universe import compute_returns, get_clean_universe
from pipeline.estimation.factor_models import FactorFit, FWLFactorModel
from pipeline.estimation.idio import GarchIdioVar
from pipeline.estimation.poet import poet_threshold
from pipeline.estimation.residual import POETResidual
from pipeline.portfolio import make_parametric_problem, solve_optimization
from pipeline.returns.basis import AlphaBasis
from pipeline.returns.macro_kalman import MacroKalmanEstimator
from pipeline.specs import BacktestSpec
from pipeline.specs.loader import load_spec_from_dict


def defect(reason):
    return pytest.mark.xfail(strict=True, reason=reason, raises=(AssertionError, pytest.fail.Exception))


@defect('A01: forward-filled target weights implicitly rebalance every week')
def test_hold_shares_between_rebalances():
    dates = pd.date_range('2020-01-03', periods=3, freq='W-FRI')
    w = pd.DataFrame([[.5, .5]], index=dates[:1], columns=['A', 'B'])
    r = pd.DataFrame([[0, 0], [.1, 0], [0, .1]], index=dates, columns=w.columns)
    got = float((1 + backtest_returns(w, r)).prod() - 1)
    # Buy $0.50 of each, hold two weeks: $0.55 + $0.55 = $1.10.
    assert got == pytest.approx(.10), f'actual={got}; self-financing buy-and-hold=.10'


@defect('A02: first shifted all-NaN weight row sums to a fabricated zero return')
def test_no_return_before_first_holding_period():
    dates = pd.date_range('2020-01-03', periods=2, freq='W-FRI')
    w = pd.DataFrame([[1.]], index=dates[:1], columns=['A'])
    r = pd.DataFrame([[.1], [.2]], index=dates, columns=['A'])
    assert dates[0] not in backtest_returns(w, r).index


@defect('A03: the residual GARCH cache hashes asset returns instead of residuals')
def test_garch_cache_distinguishes_different_residual_models():
    dates = pd.bdate_range('2020-01-01', periods=120)
    raw = pd.DataFrame(np.random.default_rng(2).normal(0, .02, (120, 2)),
                       index=dates, columns=['A', 'B'])
    cache = {}
    first, second = GarchIdioVar(n_jobs=1), GarchIdioVar(n_jobs=1)
    first.prepare({}, cache); second.prepare({}, cache)
    calls = []
    def fit(names, residuals, **kwargs):
        calls.append(residuals.copy())
        return pd.DataFrame(), {n: np.array([0., residuals[n].var(), .1, .1, .8]) for n in names}
    with patch('pipeline.estimation.idio.fit_garch_parallel', side_effect=fit):
        first._refit(raw * .1, list(raw.columns), raw)
        second._refit(raw * .9, list(raw.columns), raw)
    assert len(calls) == 2, f'expected two distinct fits; actual calls={len(calls)}'


def basis_fixture(sign=1.):
    dates = pd.date_range('2020-01-03', periods=30, freq='W-FRI')
    basis = AlphaBasis(factor_returns=np.full((30, 1), .01 * sign),
                       loadings=np.array([[sign]]), factor_var=np.array([.02]),
                       K_primary=1, universe=['A'], name='pca', factor_names=['PC1'])
    return dates, basis, pd.DataFrame(.01, index=dates, columns=['A'])


@defect('A04: cached Phi is not transported into the newly fitted PCA basis')
def test_macro_forecast_invariant_to_pca_sign_convention():
    dates, basis, train = basis_fixture()
    est = MacroKalmanEstimator(frequency='weekly', robust=False, burn_in=0,
                               refit_freq=4, a_diag=0., q_scale=0.)
    est._fitted = True; est._Phi = np.array([[.01]])
    est._macro_cols = ['vix']; est._macro_mu = np.zeros(1); est._macro_sigma = np.ones(1)
    macro = pd.DataFrame({'vix': np.ones(30)}, index=dates)
    other = deepcopy(est)
    mu1 = est.estimate(None, train, date=dates[-1], step=1, macro=macro, basis=basis).mu
    _, flipped, _ = basis_fixture(-1.)
    mu2 = other.estimate(None, train, date=dates[-1], step=1, macro=macro, basis=flipped).mu
    np.testing.assert_allclose(mu1, mu2, err_msg='equivalent current bases need identical asset forecasts')


@defect('A05: estimate returns filtered current state rather than next-period prediction')
def test_zero_persistence_zero_macro_implies_zero_next_week_forecast():
    dates, basis, train = basis_fixture()
    est = MacroKalmanEstimator(frequency='weekly', robust=False, a_diag=0., q_scale=.02)
    result = est.estimate(None, train, date=dates[-1], basis=basis)
    # Under x[t+1] = 0*x[t] + 0 + eta, conditional expectation is exactly zero.
    np.testing.assert_allclose(result.factor_forecast, [0.], atol=1e-12)


@defect('A06: daily observation noise is given weekly factor variance')
def test_daily_filter_receives_daily_observation_variance():
    dates, basis, train = basis_fixture()
    daily = pd.DataFrame(.002, index=pd.bdate_range(dates[0], dates[-1]), columns=['A'])
    est = MacroKalmanEstimator(frequency='daily', robust=False)
    captured = {}
    def core(fr, a, Q, R, mi):
        captured['R'] = R.copy()
        return np.zeros_like(fr)
    with patch('pipeline.returns.macro_kalman._macro_kalman_core', side_effect=core):
        est.estimate(None, train, train_daily=daily, date=dates[-1], basis=basis)
    np.testing.assert_allclose(captured['R'], np.diag(basis.factor_var / 5.))


@defect('A07: dollar-neutral adds sum(w)=0 on top of sum(w)=1')
def test_dollar_neutral_problem_is_feasible():
    constraints = {'long_only': False, 'dollar_neutral': True}
    prob, params = make_parametric_problem(2, 1, constraints)
    got = solve_optimization(prob, params, np.array([.1, -.1]), np.ones((2, 1)),
                             np.eye(1), np.ones(2), None, 2, 1, max_position=1.)
    assert got.sum() == pytest.approx(0., abs=1e-7), f'status={prob.status}, weights={got}'


@defect('A08: POET discards remaining diagonal and double-counts absorbed variance')
def test_poet_preserves_residual_diagonal():
    rng = np.random.default_rng(5)
    residuals = rng.normal(0, .01, (100, 3))
    dates = pd.date_range('2020-01-03', periods=100, freq='W-FRI')
    B, F = np.zeros((3, 1)), np.eye(1)
    fit = FactorFit(pd.DataFrame(np.zeros((100, 1)), index=dates, columns=['PC1']),
                    B, residuals, 1, ['PC1'], ['A', 'B', 'C'])
    model = POETResidual(n_factors=3)
    B_aug, F_aug, _, _ = model.absorb(fit, B, F)
    D = residuals.var(axis=0, ddof=1)
    actual = B_aug @ F_aug @ B_aug.T + np.diag(D)
    expected = poet_threshold(residuals)
    np.testing.assert_allclose(np.diag(actual), np.diag(expected), rtol=1e-5)


@defect('A09: later prices change inclusion of a stock throughout earlier history')
def test_future_only_price_changes_do_not_change_past_universe():
    dates = pd.bdate_range('2020-01-01', periods=100)
    p1 = pd.DataFrame(10., index=dates, columns=['A'])
    p2 = p1.copy(); p2.iloc[30:] = .5
    _, w1 = compute_returns(p1); _, w2 = compute_returns(p2)
    u1 = get_clean_universe(p1, w1, 1, 1., min_price=1., max_discontinuities=None)
    u2 = get_clean_universe(p2, w2, 1, 1., min_price=1., max_discontinuities=None)
    assert list(u1) == list(u2), f'same first 30 days; full histories select {list(u1)} vs {list(u2)}'


@defect('A10: partial current week gets a future Friday timestamp')
def test_weekly_returns_do_not_include_unfinished_bar():
    dates = pd.bdate_range('2020-01-06', '2020-01-16')  # Thursday
    p = pd.DataFrame(np.arange(len(dates)) + 100., index=dates, columns=['A'])
    _, weekly = compute_returns(p)
    assert weekly.index.max() <= dates[-1], f'latest daily={dates[-1]}, weekly={weekly.index.max()}'


@defect('A11: FWL realization always fetches the first future ETF row for every horizon')
def test_fwl_second_week_uses_second_week_etf_return():
    dates = pd.date_range('2020-01-03', periods=42, freq='W-FRI')
    rng = np.random.default_rng(3)
    etf = pd.DataFrame(rng.normal(0, .01, (42, 1)), index=dates, columns=['ETF'])
    etf.iloc[-2:, 0] = [.01, .07]
    assets = pd.DataFrame(rng.normal(0, .01, (40, 4)), index=dates[:40], columns=list('ABCD'))
    model = FWLFactorModel(n_factors=1)
    model.prepare({'etf_weekly_ret': etf})
    basis = AlphaBasis.from_fit(model.fit(assets), name='fwl')
    row = factor_forecast_row(dates[39], 0, basis, np.zeros(2),
                              [np.full(4, .01), np.full(4, .07)])
    assert row['f_real_w2_ETF'] == pytest.approx(.07), row


@defect('A12: unknown backtest keys are silently dropped')
def test_misspelled_risk_aversion_is_rejected():
    with pytest.raises((ValueError, TypeError)):
        load_spec_from_dict({'defaults': {'backtest': {'risk_aversoin': 20.}}})


@defect('A13: exiting fractional long holdings gets rounded like an opening short')
def test_fractional_long_can_be_fully_liquidated():
    from trading.common import compute_orders
    orders = compute_orders(pd.Series(dtype=float), 1000., {'A': .5}, {'A': 100.}, min_order_value=0.)
    assert len(orders) == 1 and orders[0]['traded_shares'] == -.5, orders


@defect('A14: EW benchmark averages the full superset rather than active members')
def test_equal_strategy_matches_equal_benchmark(tmp_path):
    dates = pd.date_range('2020-01-03', periods=12, freq='W-FRI')
    raw = pd.DataFrame({'A': np.full(12, .1), 'B': np.zeros(12)}, index=dates)
    hist = pd.DataFrame({'date': [dates[0]], 'ticker': ['A']})
    data = {'weekly_ret': raw, 'daily_ret': raw, 'universe': raw.columns,
            'hist_constituents': hist}
    cov = SimpleNamespace(n_factors=0, prepare_walk_forward=lambda *a, **k: None)
    bt = BacktestSpec(strategy='equal', window_weeks=2, rebalance_freq=2)
    with patch('pipeline.backtest.performance_metrics', new=lambda returns: pd.Series({'stub': 0.})):
        out = run_walk_forward(bt, data, tmp_path, cov, object(), verbose=False)
    r = out['oos_returns'].iloc[1:]
    np.testing.assert_allclose(r['equal_OOS'], r['EW_Bench'])


@defect('A15: selection-group labels include realized returns after holdout starts')
def test_selection_alpha_does_not_use_holdout_returns():
    from pipeline.alpha_diagnostics import forward_returns, window_masks
    dates = pd.date_range('2020-01-03', periods=4, freq='W-FRI')
    realized = pd.DataFrame({'A': [0., 0., .5, .5]}, index=dates)
    rebalance = dates[:2]
    selection = window_masks(rebalance, dates[2])['selection']
    forward = forward_returns(realized, rebalance, horizon=2)
    # No selection label may include a return on/after dates[2].
    crossing = rebalance + pd.Timedelta(weeks=2) >= dates[2]
    assert not selection[crossing].any(), forward


@defect('A16: regression compare reports PASS even when a saved weight row is deleted')
def test_regression_gate_fails_on_removed_dates(tmp_path):
    from scripts.regression import compare
    base, new = tmp_path / 'baseline', tmp_path / 'run'
    for root in [base, new]:
        (root / 'strategy' / 'backtest').mkdir(parents=True)
    frame = pd.DataFrame({'A': [.5, .5]}, index=pd.date_range('2020-01-03', periods=2, freq='W-FRI'))
    frame.to_parquet(base / 'strategy' / 'backtest' / 'oos_weights.parquet')
    frame.iloc[:1].to_parquet(new / 'strategy' / 'backtest' / 'oos_weights.parquet')
    assert compare(new, base, 1e-6) != 0


@defect('A17: fresh output reuse ignores changed strategy parameters')
def test_result_cache_invalidated_by_changed_risk_aversion(tmp_path):
    import run_experiment as runner
    spec = load_spec_from_dict({'name': 'audit', 'defaults': {'backtest': {'risk_aversion': 99.}},
                               'strategies': {'A': {}}})
    out = tmp_path / 'backtest_compare' / 'audit'
    bt = out / 'A' / 'backtest'; bt.mkdir(parents=True)
    # Simulate outputs from an earlier, different configuration.
    frame = pd.DataFrame({'A': [.01, .02]}, index=pd.date_range('2020-01-03', periods=2, freq='W-FRI'))
    frame.to_parquet(bt / 'oos_returns.parquet')
    frame.to_parquet(out / 'all_oos_returns.parquet')
    with patch.object(runner, 'load_spec', return_value=spec), \
         patch.object(runner, 'ensure_data', return_value={'universe': ['X'], 'weekly_ret': frame}), \
         patch.object(runner, '_evaluate_and_save', return_value={}), \
         patch.object(runner, '_print_metrics'), \
         patch.object(runner, 'run_strategies', side_effect=RuntimeError('fresh backtest requested')):
        with pytest.raises(RuntimeError, match='fresh backtest requested'):
            runner.run_experiment(tmp_path / 'changed.yaml', output_dir=tmp_path)


@defect('A18: disabling clipping zeros all characteristic regressions')
def test_zero_clip_setting_means_disabled_for_characteristic_model():
    from pipeline.estimation.characteristic_panel import compute_panel
    dates = pd.date_range('2020-01-03', periods=60, freq='W-FRI')
    names = [f'T{i}' for i in range(20)]
    r = pd.DataFrame(np.random.default_rng(6).normal(.01, .02, (60, 20)), index=dates, columns=names)
    constituents = pd.DataFrame({'ticker': names, 'sector': ['Information Technology'] * 20})
    panel = compute_panel(dates[-1], r, r, r.mean(axis=1), constituents,
                          styles=[], industries=False, max_return=0.)
    reconstructed = panel.X.to_numpy() @ panel.f.to_numpy() + panel.e.to_numpy()
    np.testing.assert_allclose(reconstructed, r.iloc[-1].to_numpy())


@defect('A19: cached historical membership is loaded even when config disables it')
def test_load_data_honors_disabled_historical_constituents(tmp_path):
    from pipeline.data import load_data, DataConfig
    d = tmp_path / 'data'; d.mkdir()
    dates = pd.bdate_range('2020-01-01', periods=30)
    p = pd.DataFrame(10., index=dates, columns=['A', 'B'])
    daily, weekly = compute_returns(p)
    for frame, name in [(p, 'prices'), (daily, 'returns_daily'), (weekly, 'returns_weekly'),
                        (pd.DataFrame({'vix': np.ones(30)}, index=dates), 'macro'),
                        (pd.DataFrame({'ticker': ['A', 'B']}), 'constituents'),
                        (pd.DataFrame({'date': [dates[0]], 'ticker': ['A']}), 'sp500_historical_constituents')]:
        frame.to_parquet(d / f'{name}.parquet')
    data = load_data(tmp_path, DataConfig(use_historical_constituents=False, min_weeks=1))
    assert data['hist_constituents'] is None
