"""Read saved artifacts and validate specs; no writes or model fitting."""
from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.data import DataConfig, load_data
from pipeline.specs import load_spec, resolve_strategy
from pipeline.estimation import build_covariance_estimator
from pipeline.estimation.factor_models import build_factor_model
from pipeline.backtest import backtest_returns, drift_weights
from run_experiment import _build_ret_estimator, _label_to_dirname

report = {'specs': {}, 'saved_tables': {}, 'champion_accounting': {}}
count, warnings_seen = 0, []
paths = sorted((ROOT / 'specs').glob('*.yaml'))
for path in paths:
    spec = load_spec(path)
    for name in spec.strategies:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            cov, ret, bt = resolve_strategy(spec, name)
            build_covariance_estimator(cov)
            _build_ret_estimator(ret)
            if ret.basis is not None:
                build_factor_model(ret.basis.method, ret.basis)
            warnings_seen.extend(str(w.message) for w in ws)
        count += 1
report['specs'] = {'files': len(paths), 'strategies_built': count,
                    'warnings': len(warnings_seen), 'warning_types': sorted(set(warnings_seen))}
for run in ['champions', 'audit_cold_cache']:
    root = ROOT / 'output/backtest_compare' / run
    report['saved_tables'][run] = {}
    for filename, cols in [('metrics.parquet', ['Sharpe', 'Ann. Vol', 'Avg Turnover']),
                           ('risk_metrics.parquet', ['Vol Bias', 'QLIKE'])]:
        table = pd.read_parquet(root / filename)
        report['saved_tables'][run][filename] = table.loc[
            ['GE 1.25 RA3', 'LO minvar tradable'], cols].to_dict('index')

data = load_data(ROOT / 'output', DataConfig())
for name in ['GE 1.25 RA3', 'LO minvar tradable']:
    root = ROOT / 'output/backtest_compare/champions' / _label_to_dirname(name) / 'backtest'
    target = pd.read_parquet(root / 'oos_weights.parquet')
    pre = pd.read_parquet(root / 'pre_trade_weights.parquet')
    saved_returns = pd.read_parquet(root / 'oos_returns.parquet')
    raw = data['weekly_ret'].reindex(columns=target.columns).clip(-1, 1)
    recomputed = backtest_returns(target, raw)
    gap_trades, gap_events, previous, drift_error = [], [], None, 0.
    for date, row in raw.loc[target.index[0]:].iterrows():
        if previous is not None:
            missing = ~np.isfinite(row.to_numpy())
            amount = float(np.abs(previous[missing]).sum())
            gap_trades.append(amount)
            if amount > 1e-8:
                affected = pd.Series(previous, index=target.columns).where(missing).dropna()
                affected = affected[affected.abs() > 1e-8]
                gap_events.append({'date': str(date.date()), 'traded': amount,
                                   'weights': affected.to_dict()})
            previous = drift_weights(previous, row.to_numpy())
        if date in target.index:
            if previous is not None:
                drift_error = max(drift_error, float(np.abs(previous - pre.loc[date]).max()))
            previous = target.loc[date].to_numpy()
    trades = (target - pre).abs().sum(axis=1, min_count=1).dropna()
    report['champion_accounting'][name] = {
        'return_max_abs_difference': float((recomputed - saved_returns[name + '_OOS']).abs().max()),
        'pretrade_max_abs_difference': drift_error,
        'mean_turnover': float(trades.mean()),
        'max_turnover': float(trades.max()),
        'rebalances_above_30pct_turnover_by_more_than_1e_5': int((trades > .30001).sum()),
        'weeks_with_missing_price_liquidation_over_1e_8': int((np.array(gap_trades) > 1e-8).sum()),
        'sum_omitted_liquidations_as_fraction_of_weekly_NAV': float(sum(gap_trades)),
        'max_omitted_liquidation_as_fraction_of_weekly_NAV': float(max(gap_trades)),
        'liquidation_events': gap_events,
    }
    if name == 'LO minvar tradable':
        sample_names = ['AVB', 'BK', 'CTRA', 'EA', 'EQR', 'HOLX']
        prices = data['prices'][sample_names]
        report['champion_accounting'][name]['may_1_example'] = {
            'targets': target.loc['2026-05-01', sample_names].to_dict(),
            'weekly_returns_all_missing': bool(raw.loc['2026-05-01', sample_names].isna().all()),
            'last_price_dates_at_rebalance': {
                n: str(prices.loc[:'2026-05-01', n].last_valid_index()) for n in sample_names},
        }
print(json.dumps(report, indent=2))
