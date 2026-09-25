"""Read-only current artifacts, ledger checks and residual stale-price exposure."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.backtest import backtest_returns, drift_between
from pipeline.data import DataConfig, load_data
from pipeline.metrics import ledger_turnover
from pipeline.specs import load_spec, resolve_strategy
from run_experiment import _label_to_dirname

data = load_data(ROOT / 'output', DataConfig())
spec = load_spec(ROOT / 'specs/champions.yaml')
root = ROOT / 'output/backtest_compare/champions'
metrics = pd.read_parquet(root / 'metrics.parquet')
risk = pd.read_parquet(root / 'risk_metrics.parquet')
report = {'champions': {}, 'comparison_specs': {}}
for name in spec.strategies:
    directory = root / _label_to_dirname(name) / 'backtest'
    targets = pd.read_parquet(directory / 'oos_weights.parquet')
    pre = pd.read_parquet(directory / 'pre_trade_weights.parquet')
    ledger = pd.read_parquet(directory / 'trades.parquet')
    returns = pd.read_parquet(directory / 'oos_returns.parquet')[name + '_OOS']
    raw = data['weekly_ret'].reindex(columns=targets.columns).clip(-1, 1)
    computed = backtest_returns(targets, raw)
    total, forced = ledger_turnover(ledger, targets.index)
    by_name = ledger[ledger['kind'] != 'unpriced'].groupby(['date', 'ticker'])['weight'].sum()
    by_name = by_name.unstack('ticker').reindex(index=targets.index, columns=targets.columns).fillna(0.)
    identity_error = np.abs(by_name.to_numpy() - (targets - pre).to_numpy()).max()
    tail = ledger.loc[ledger.index > targets.index[-1], 'weight'].abs().sum()
    details = {'metrics': metrics.loc[name, ['Sharpe', 'Ann. Vol', 'Avg Turnover', 'Forced Turnover']].to_dict(),
               'risk': risk.loc[name, ['Vol Bias', 'QLIKE']].to_dict(),
               'returns_max_abs_difference': float((computed - returns).abs().max()),
               'rebalance_ledger_identity_max_error': float(identity_error),
               'ledger_mean_turnover_percent': float(total.mean() * 100),
               'ledger_mean_forced_percent': float(forced.mean() * 100),
               'tail_trades_omitted_from_turnover': float(tail)}
    if name == 'LO minvar tradable':
        gaps = []
        for date in targets.index:
            last = data['prices'].loc[:date].apply(lambda s: s.last_valid_index())
            held = targets.loc[date]
            for ticker in held.index[held.abs() > 1e-6]:
                latest = last.get(ticker)
                if latest is not None and (date - latest).days > 4:
                    gaps.append({'date': str(date.date()), 'ticker': ticker,
                                 'target': float(held[ticker]), 'last_price': str(latest.date())})
        details['targets_with_last_price_more_than_4_calendar_days_old'] = gaps
        details['may_1_six_name_weight'] = float(targets.loc['2026-05-01', ['AVB', 'BNY', 'CTRA', 'EA', 'EQR', 'HOLX']].sum())
    report['champions'][name] = details
for name in ['exposure_timing_compare', 'exponent_refit_1', 'fund_risk_compare',
             'industry_compare', 'simple_model_compare', 'corr_eig_compare', 'vix_gamma_compare']:
    comparison = load_spec(ROOT / 'specs' / (name + '.yaml'))
    resolved = {label: resolve_strategy(comparison, label)[0].factor_model.exposure_timing
                for label in comparison.strategies}
    path = ROOT / 'output/backtest_compare' / comparison.output_subdir
    report['comparison_specs'][name] = {
        'strategy_count': len(resolved), 'exposure_timing': resolved,
        'metrics_rows': len(pd.read_parquet(path / 'metrics.parquet')),
        'risk_rows': len(pd.read_parquet(path / 'risk_metrics.parquet'))}
print(json.dumps(report, indent=2))
