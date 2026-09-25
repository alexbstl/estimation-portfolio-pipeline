"""
Performance metrics for backtest return series.

``performance_metrics`` reports annualised return/vol/Sharpe, drawdown, four
families of tail risk measures (historical, Cornish-Fisher, Student-t, filtered
historical simulation), turnover and concentration statistics.
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import norm
from arch import arch_model


def _cornish_fisher_z(alpha, skew, excess_kurt):
    """Cornish-Fisher expansion: adjust normal quantile for skew & kurtosis."""
    z = norm.ppf(alpha)
    z_cf = (z
            + (z**2 - 1) * skew / 6
            + (z**3 - 3 * z) * excess_kurt / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36)
    return z_cf


def ledger_turnover(trades, rebalance_dates, end=None):
    """Total and forced turnover per rebalance period, from the trade ledger.

    ``trades`` is ``trades.parquet``: one row per name traded, indexed by
    date, with the signed ``weight`` and its ``kind``. A trade belongs to the
    period ending at the first rebalance on or after it, so a position sold
    for want of a price between two rebalances is counted with the buy-back
    that follows it. Forced is every kind but ``rebalance``: exits, limit cuts
    and unpriced liquidations. The first rebalance, which buys the whole book
    from cash, counts like any other.

    The last book is held past the last rebalance to the end of the return
    series and can be forced to trade there, so the periods end with a
    terminal, partial one, labelled ``end`` (the return series' last date;
    without it, the last trade's date), whenever that is after the last
    rebalance. Every ledger trade is then counted over the same sample as the
    returns (audit R02). The per-period mean is taken over all of them: the
    rebalance periods plus the terminal one.
    """
    last = rebalance_dates[-1]
    if end is not None:
        last = max(last, pd.Timestamp(end))
    if len(trades):
        last = max(last, trades.index.max())
    periods = pd.DatetimeIndex(rebalance_dates)
    if last > periods[-1]:
        periods = periods.append(pd.DatetimeIndex([last]))
    period = np.searchsorted(periods, trades.index, side="left")
    size = pd.Series(trades["weight"].abs().to_numpy(), index=periods[period])
    is_forced = (trades["kind"] != "rebalance").to_numpy()
    total = size.groupby(level=0).sum().reindex(periods, fill_value=0.0)
    forced = size[is_forced].groupby(level=0).sum().reindex(periods, fill_value=0.0)
    return total, forced


def performance_metrics(returns, freq=52, var_level=0.05, garch_p=1, garch_o=0, garch_q=1,
                        weights=None, holding_stats=None, pre_trade_weights=None,
                        trades=None):
    """Annualised return/vol/Sharpe, drawdown, tail risk, turnover and concentration.

    Turnover is two-sided, the sum of ``|trade|`` per rebalance period
    (plus the terminal one, see ``ledger_turnover``). With
    ``trades`` (the ledger, ``trades.parquet``) it is every trade the
    simulation made (``ledger_turnover``), and ``Forced Turnover`` is the part
    no solve chose: exits, cuts to position bounds, and positions sold for
    want of a price. Runs saved before the ledger fall back to target minus
    ``pre_trade_weights`` (the drifted book before each rebalance), and before
    that to target minus previous target; neither sees the forced trades
    between rebalances, so ``Forced Turnover`` is NaN for them, and they do
    not count the first rebalance, which the ledger does: it buys the whole
    book from cash.
    """
    ann_ret = returns.mean() * freq
    ann_vol = returns.std() * np.sqrt(freq)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum_ret = (1 + returns).cumprod()
    drawdown = cum_ret / cum_ret.cummax() - 1
    max_dd = drawdown.min()

    # Historical VaR and ES (non-parametric)
    hist_var = returns.quantile(var_level)
    hist_es = returns[returns <= hist_var].mean()

    # Cornish-Fisher VaR and ES (adjusts for skew/kurtosis)
    mu = returns.mean()
    sigma = returns.std()
    skew = returns.skew()
    excess_kurt = returns.kurtosis()  # pandas .kurtosis() is excess kurtosis

    z_cf = _cornish_fisher_z(var_level, skew, excess_kurt)
    cf_var = mu + z_cf * sigma

    # CF ES: average CF-VaR across the lower tail
    tail_levels = np.linspace(0.001, var_level, 50)
    cf_es = np.mean([mu + _cornish_fisher_z(a, skew, excess_kurt) * sigma
                     for a in tail_levels])

    # Parametric Student-t VaR and ES (MLE fit)
    df_t, loc_t, scale_t = sp_stats.t.fit(returns.values)
    t_var = sp_stats.t.ppf(var_level, df_t, loc=loc_t, scale=scale_t)
    z_t = sp_stats.t.ppf(var_level, df_t)
    t_es = loc_t + scale_t * (-sp_stats.t.pdf(z_t, df_t) / var_level) * (df_t + z_t**2) / (df_t - 1)

    # Filtered Historical Simulation VaR and ES
    # Fit GARCH(1,1) on portfolio returns, extract standardized residuals,
    # rescale by current vol to get conditional tail estimates
    am = arch_model(returns * 100, vol="Garch", p=garch_p, o=garch_o, q=garch_q, mean="Zero", rescale=False)
    res = am.fit(disp="off")
    cond_vol = res.conditional_volatility
    std_resid = (returns.values * 100) / cond_vol.values
    sigma_now = cond_vol.iloc[-1]
    simulated = sigma_now * std_resid / 100  # back to decimal returns
    fhs_var = np.percentile(simulated, var_level * 100)
    fhs_es = simulated[simulated <= fhs_var].mean()

    # Turnover (if weights provided)
    avg_turnover = np.nan
    med_turnover = np.nan
    avg_forced = np.nan
    if weights is not None:
        if trades is not None:
            turnover, forced = ledger_turnover(trades, weights.index,
                                               end=returns.index[-1] if len(returns) else None)
            if len(forced) > 0:
                avg_forced = forced.mean()
        elif pre_trade_weights is not None:
            trades = weights - pre_trade_weights.reindex(index=weights.index,
                                                         columns=weights.columns)
            turnover = trades.abs().sum(axis=1, min_count=1).dropna()
        else:
            turnover = weights.diff().abs().sum(axis=1).iloc[1:]
        if len(turnover) > 0:
            avg_turnover = turnover.mean()
            med_turnover = turnover.median()

    # Short-term holding stats
    avg_st_turnover = np.nan
    avg_st_weight = np.nan
    if holding_stats is not None and len(holding_stats) > 0:
        avg_st_turnover = holding_stats["ST Turnover Frac"].mean()
        avg_st_weight = holding_stats["ST Weight Frac"].mean()

    # Concentration metrics (if weights provided)
    avg_hhi = np.nan
    avg_gini = np.nan
    avg_eff_n = np.nan
    if weights is not None:
        def _hhi(row):
            w = row.values
            w = w[np.abs(w) > 1e-10]
            return np.sum(w ** 2) if len(w) > 0 else 0.0

        def _gini(row):
            w = np.abs(row.values)
            w = w[w > 1e-10]
            if len(w) == 0:
                return 0.0
            w = np.sort(w)
            n = len(w)
            idx = np.arange(1, n + 1)
            return (2 * np.sum(idx * w) / (n * np.sum(w))) - (n + 1) / n

        hhis = weights.apply(_hhi, axis=1)
        ginis = weights.apply(_gini, axis=1)
        avg_hhi = hhis.mean()
        avg_gini = ginis.mean()
        avg_eff_n = (1.0 / hhis).mean() if (hhis > 0).all() else np.nan

    pct = int(var_level * 100)
    result = {
        "Ann. Return": round(ann_ret * 100, 2),
        "Ann. Vol": round(ann_vol * 100, 2),
        "Sharpe": round(sharpe, 3),
        "Max Drawdown": round(max_dd * 100, 2),
        f"Hist VaR ({pct}%)": round(hist_var * 100, 2),
        f"Hist ES ({pct}%)": round(hist_es * 100, 2),
        f"CF VaR ({pct}%)": round(cf_var * 100, 2),
        f"CF ES ({pct}%)": round(cf_es * 100, 2),
        f"t VaR ({pct}%)": round(t_var * 100, 2),
        f"t ES ({pct}%)": round(t_es * 100, 2),
        f"FHS VaR ({pct}%)": round(fhs_var * 100, 2),
        f"FHS ES ({pct}%)": round(fhs_es * 100, 2),
        "Avg Turnover": round(avg_turnover * 100, 2),
        "Med Turnover": round(med_turnover * 100, 2),
        "Forced Turnover": round(avg_forced * 100, 2),
        "ST Turnover %": round(avg_st_turnover * 100, 1),
        "ST Weight %": round(avg_st_weight * 100, 1),
        "Avg HHI": round(avg_hhi, 4),
        "Avg Gini": round(avg_gini, 3),
        "Eff N": round(avg_eff_n, 1),
    }
    return pd.Series(result)
