"""Read-only inspection of saved data and current champion targets."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.data import load_data, DataConfig, get_constituent_mask
from pipeline.specs import load_spec, resolve_strategy
from pipeline.backtest import select_window, backtest_returns
from run_experiment import _label_to_dirname

data = load_data(ROOT / 'output', DataConfig())
universe = data['universe']; raw = data['weekly_ret'][universe]
r = raw.fillna(0).clip(-1, 1)
spec = load_spec(ROOT / 'specs/champions.yaml')
report = {'pandas': pd.__version__, 'clean_universe': len(universe),
          'latest_prices': str(data['prices'].index.max()),
          'latest_macro_frame': str(data['macro'].index.max()), 'classification': {}, 'strategies': {}}
for year in [2014, 2020, 2025, 2026]:
    date = raw.index[raw.index.year == year][0]
    _, _, bt = resolve_strategy(spec, 'GE 1.25 RA3')
    win = select_window(date, bt, universe, raw, r, data['daily_ret'][universe].fillna(0), data['hist_constituents'])
    report['classification'][str(date.date())] = {
        'active': win.n_active,
        'unknown': len(set(win.active_tickers) - set(data['constituents']['ticker']))}
for name in ['GE 1.25 RA3', 'LO minvar tradable']:
    path = ROOT / 'output/backtest_compare/champions' / _label_to_dirname(name) / 'backtest'
    targets = pd.read_parquet(path / 'oos_weights.parquet')
    returns = r.reindex(columns=targets.columns).loc[targets.index[0]:]
    drifted, before, net_turnover = {}, None, []
    for date, ret in returns.iterrows():
        if before is not None:
            pr = float(before @ ret.to_numpy())
            drifted[date] = pr
            before = before * (1 + ret.to_numpy()) / (1 + pr)
        if date in targets.index:
            target = targets.loc[date].to_numpy()
            if before is not None:
                net_turnover.append(float(np.abs(target-before).sum()))
            before = target.copy()
    bh = pd.Series(drifted)
    current = backtest_returns(targets, returns).reindex(bh.index)
    report['strategies'][name] = {
        'same_targets_only_not_a_fixed_backtest': True,
        'weeks': len(bh), 'latest_target': str(targets.index[-1]),
        'net_weight_min': float(targets.sum(axis=1).min()),
        'net_weight_max': float(targets.sum(axis=1).max()),
        'weekly_return_difference_max_bps': float((bh-current).abs().max()*10000),
        'annual_arithmetic_return_difference_bps': float((bh-current).mean()*52*10000),
        'target_diff_turnover_mean': float(targets.diff().abs().sum(axis=1).iloc[1:].mean()),
        'drift_aware_turnover_mean': float(np.mean(net_turnover))}
print(json.dumps(report, indent=2))
