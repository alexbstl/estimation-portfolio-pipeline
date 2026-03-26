"""
Walk-forward backtest: proper OOS evaluation with re-estimation at each rebalance.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import PipelineConfig
from .covariance import build_estimator
from .data import get_constituent_mask
from .portfolio import (factor_model_cov, get_equilibrium_weights, get_benchmark_weights,
                        black_litterman_prior, make_parametric_problem,
                        solve_optimization, run_lqr, performance_metrics)


def run_walk_forward(cfg: PipelineConfig, data: dict, output_dir: Path,
                     suppress_dpp_warning: bool = False, garch_cache: dict = None,
                     ret_estimator=None, label: str = None):
    """
    Run walk-forward OOS backtest.

    Returns dict with keys: oos_weights, oos_weights_smoothed, oos_returns, metrics
    """
    bt_dir = output_dir / "backtest"
    bt_dir.mkdir(parents=True, exist_ok=True)
    verbose = cfg.verbose
    bc = cfg.backtest
    pc = cfg.portfolio
    kc = cfg.filtering.exposure
    constraints_dict = pc.constraints.to_dict()

    # Load and prepare data
    universe = data["universe"]
    daily_ret = data["daily_ret"][universe].fillna(0)
    weekly_ret = data["weekly_ret"][universe].fillna(0)
    weekly_ret = weekly_ret.dropna(thresh=int(0.95 * len(universe)))

    # Clip extreme returns (penny stock artifacts, data errors)
    max_ret = cfg.data.max_weekly_return
    if max_ret > 0:
        weekly_ret = weekly_ret.clip(-max_ret, max_ret)
        daily_ret = daily_ret.clip(-max_ret, max_ret)
    prices = data["prices"]
    hist_constituents = data.get("hist_constituents")

    N = len(universe)
    K = cfg.factors.n_factors

    # Determine rebalance dates
    min_start_idx = bc.window_weeks + kc.burn_in
    all_dates = weekly_ret.index
    rebalance_dates = all_dates[min_start_idx::bc.rebalance_freq]

    if verbose:
        print(f"Walk-forward backtest:")
        print(f"  Strategy:       {bc.strategy}  (mu_source={pc.mu_source})")
        print(f"  Window:         {bc.window_type}, {bc.window_weeks}w")
        print(f"  Rebalance freq: every {bc.rebalance_freq} week(s)")
        print(f"  Rebalance dates: {len(rebalance_dates)} "
              f"({rebalance_dates[0].date()} -> {rebalance_dates[-1].date()})")
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled:
            print(f"  Macro factor variance F_t: {mfv.n_factors or K}/{K} PCs"
                  + (f", ridge={mfv.ridge_alpha}" if mfv.ridge_alpha > 0 else ""))

    # Build parametric problem
    opt_ra = pc.risk_aversion if pc.risk_aversion is not None else pc.lambda_ra
    tax_aware = pc.tax_multiplier > 1.0 and pc.tc_penalty > 0
    prob, params = make_parametric_problem(N, K, constraints_dict, opt_ra, pc.tc_penalty,
                                           tax_aware=tax_aware)
    if tax_aware and verbose:
        print(f"  Tax-aware sell penalty: multiplier={pc.tax_multiplier}, "
              f"threshold={pc.holding_threshold_weeks}w")

    # Macro data (passed to return estimators that need it)
    macro = data.get("macro")

    # Dynamic risk aversion from VIX
    dra = pc.dynamic_ra
    vix_weekly = None
    if dra.enabled:
        if macro is not None and "vix" in macro.columns:
            vix_weekly = macro["vix"].resample("W-FRI").last().ffill()
            if verbose:
                print(f"  Dynamic RA: gamma={dra.gamma}, floor={dra.floor}, "
                      f"cap={dra.cap}, base_ra={opt_ra}")

    # Build covariance estimator
    estimator = build_estimator(cfg)
    estimator.prepare_walk_forward(data, cfg, garch_cache=garch_cache)

    # Storage
    oos_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)
    rp_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)  # risk parity benchmark
    w_prev = None
    sigma_accum = []
    holding_age = np.zeros(N, dtype=int)  # weeks each position has been continuously held
    # Per-step holding stats for tax analysis
    st_turnover_frac = []   # fraction of turnover from positions held < threshold
    st_weight_frac = []     # fraction of |portfolio weight| in positions held < threshold

    # Walk-forward loop
    for step, date in enumerate(tqdm(rebalance_dates, desc="Walk-forward",
                                     disable=not verbose)):
        date_loc = all_dates.get_loc(date)

        # Training window
        if bc.window_type == "rolling":
            win_start = max(0, date_loc - bc.window_weeks + 1)
        else:
            win_start = 0
        win_end = date_loc + 1

        # Constituent mask (point-in-time membership)
        mask = get_constituent_mask(date, universe, hist_constituents)

        # Equal-weight benchmark: skip covariance estimation and optimizer
        if bc.strategy == "equal":
            w_opt = np.zeros(N)
            active = mask if mask is not None else np.ones(N, dtype=bool)
            n_active = active.sum()
            if n_active > 0:
                w_opt[active] = 1.0 / n_active
        else:
            train_dates = all_dates[win_start:win_end]
            train_weekly = weekly_ret.loc[train_dates]

            # Daily returns for GARCH
            daily_mask = daily_ret.index <= date
            if bc.window_type == "rolling":
                daily_start = daily_ret.index[daily_ret.index <= train_dates[0]]
                if len(daily_start) > 0:
                    daily_mask = (daily_ret.index >= daily_start[-1]) & (daily_ret.index <= date)
            train_daily = daily_ret.loc[daily_mask]

            # Estimate covariance components
            est = estimator.fit_window(train_weekly, train_daily, date, step)

            # Expected returns
            Sigma_t = factor_model_cov(est.B, est.F, est.D_diag)
            if bc.smooth_oos and pc.lqr_lambda > 0:
                sigma_accum.append(Sigma_t)
            prices_to_date = prices[universe].loc[:date]

            if ret_estimator is not None:
                # New path: pluggable return estimator
                ret_est = ret_estimator.estimate(est, train_weekly, train_daily, date, step, macro=macro)
                mu = ret_est.mu

                # Covariance corrections from adaptive controllers (e.g., L1).
                # If the return estimator emits F_correction / D_correction in
                # meta, apply them as additive estimation-risk adjustments.
                # This inflates the covariance when prediction errors are large,
                # making the optimizer more conservative under model uncertainty.
                # See pipeline/returns/adaptive_filter.py for details.
                if ret_est.meta.get("F_correction") is not None:
                    est.F = est.F + ret_est.meta["F_correction"]
                if ret_est.meta.get("D_correction") is not None:
                    est.D_diag = est.D_diag + ret_est.meta["D_correction"]
                # Recompute Sigma_t with corrected covariance components
                if ret_est.meta.get("F_correction") is not None or ret_est.meta.get("D_correction") is not None:
                    Sigma_t = factor_model_cov(est.B, est.F, est.D_diag)
            elif pc.mu_source == "risk_only":
                mu = np.zeros(N)
            elif pc.mu_source == "factor_kalman" and getattr(est, 'mu_factor', None) is not None:
                mu = est.B @ est.mu_factor
            elif pc.mu_source == "robust_kalman" and getattr(est, 'mu_factor_robust', None) is not None:
                mu = est.B @ est.mu_factor_robust
            elif pc.mu_source == "luenberger" and getattr(est, 'mu_asset', None) is not None:
                mu = est.mu_asset
            elif pc.mu_source == "dual_kalman" and getattr(est, 'mu_asset_dk', None) is not None:
                mu = est.mu_asset_dk
            elif pc.mu_source == "robust_dual_kalman" and getattr(est, 'mu_asset_robust_dk', None) is not None:
                mu = est.mu_asset_robust_dk
            else:
                if bc.strategy == "tracking":
                    w_eq = get_benchmark_weights(pc.benchmark, universe, prices, date)
                else:
                    w_eq = get_equilibrium_weights(bc.strategy, universe, prices_to_date, Sigma_t)
                mu = pc.lambda_ra * Sigma_t @ w_eq

            # Compute tax-aware sell penalty vector
            sell_penalty_vec = None
            if tax_aware:
                age_frac = np.clip(holding_age / pc.holding_threshold_weeks, 0.0, 1.0)
                sell_penalty_vec = pc.tc_penalty * (1.0 + (pc.tax_multiplier - 1.0) * (1.0 - age_frac))

            # Dynamic risk aversion
            ra_t = None
            if dra.enabled and vix_weekly is not None:
                vix_train = vix_weekly.loc[train_dates[0]:date]
                if len(vix_train) > 0:
                    vix_t = vix_train.iloc[-1]
                    vix_med = vix_train.median()
                    if vix_med > 0 and not np.isnan(vix_t):
                        multiplier = (vix_t / vix_med) ** dra.gamma
                        multiplier = max(dra.floor, min(multiplier, dra.cap))
                        ra_t = opt_ra * multiplier

            # Adaptive RA from return estimator (e.g., L1 controller).
            # Composes multiplicatively with VIX-based dynamic RA above:
            # if both are active, ra_t = base_ra * vix_mult * l1_mult.
            if ret_estimator is not None and ret_est.meta.get("ra_multiplier") is not None:
                ra_base = ra_t if ra_t is not None else opt_ra
                ra_t = ra_base * ret_est.meta["ra_multiplier"]

            w_opt = solve_optimization(prob, params, mu, est.B, est.F, est.D_diag, w_prev, N, K,
                                       max_position=pc.constraints.max_position,
                                       constituent_mask=mask,
                                       suppress_dpp_warning=suppress_dpp_warning,
                                       sell_penalty_vec=sell_penalty_vec,
                                       ra_t=ra_t)
        oos_weights.loc[date] = w_opt

        # Risk parity benchmark: w_i ∝ 1/σ_i where σ_i = sqrt(Σ_ii)
        # Equal risk contribution using marginal risk (diagonal of Sigma).
        # Long-only, fully invested. Uses the same covariance estimate as
        # the strategy so the benchmark reflects the same information set.
        if bc.strategy != "equal":
            sigma_i = np.sqrt(np.maximum(np.diag(Sigma_t), 1e-12))
            w_rp = 1.0 / sigma_i
            if mask is not None:
                w_rp[~mask] = 0.0
            w_rp /= w_rp.sum()
            rp_weights.loc[date] = w_rp

        # Update holding ages (always, for tracking stats)
        if w_prev is not None:
            still_held = (np.abs(w_prev) > 1e-10) & (np.abs(w_opt) > 1e-10)
            exited = np.abs(w_opt) <= 1e-10
            holding_age[still_held] += bc.rebalance_freq
            holding_age[exited] = 0
            holding_age[~still_held & ~exited] = 0  # newly entered

            # Short-term turnover and weight fractions
            threshold = pc.holding_threshold_weeks
            dw = np.abs(w_opt - w_prev)
            total_turnover = dw.sum()
            is_young = holding_age < threshold
            if total_turnover > 1e-12:
                st_turnover_frac.append(dw[is_young].sum() / total_turnover)
            else:
                st_turnover_frac.append(0.0)
            total_weight = np.abs(w_opt).sum()
            if total_weight > 1e-12:
                st_weight_frac.append(np.abs(w_opt[is_young]).sum() / total_weight)
            else:
                st_weight_frac.append(0.0)

        w_prev = w_opt

    oos_weights.to_parquet(bt_dir / "oos_weights.parquet")

    # Save holding stats (skip first rebalance — no w_prev)
    holding_stats = pd.DataFrame({
        "ST Turnover Frac": st_turnover_frac,
        "ST Weight Frac": st_weight_frac,
    }, index=rebalance_dates[1:])
    holding_stats.to_parquet(bt_dir / "holding_stats.parquet")

    # OOS returns — forward-fill weights to every week (handles rebalance_freq > 1)
    def _backtest_returns(weights_df, returns_df):
        # Reindex weights to all weekly dates and forward-fill between rebalances
        first_rebal = weights_df.index[0]
        all_weekly = returns_df.loc[first_rebal:].index
        w = weights_df.reindex(all_weekly).ffill()
        r = returns_df.loc[all_weekly]
        return (w.shift(1) * r).sum(axis=1).dropna()

    strategy_col = f"{label}_OOS" if label else f"{pc.mu_source}_{bc.strategy.title()}_OOS"
    ret_raw = _backtest_returns(oos_weights, weekly_ret)
    ew_bench = weekly_ret.loc[ret_raw.index].mean(axis=1)

    results_dict = {strategy_col: ret_raw, "EW_Bench": ew_bench}

    # Risk parity benchmark returns (inverse-volatility weighted)
    if rp_weights.notna().any().any():
        rp_ret = _backtest_returns(rp_weights.dropna(how="all"), weekly_ret)
        results_dict["RP_Bench"] = rp_ret

    # LQR smoothing (optional post-processing — smooths the raw weight sequence)
    oos_weights_smoothed = None
    if bc.smooth_oos:
        Sigma_avg = np.mean(sigma_accum, axis=0) if sigma_accum else None
        if verbose:
            print("Applying LQR smoothing to OOS weights...")
            if pc.lqr_lambda > 0 and Sigma_avg is not None:
                print(f"  LQR risk aversion: λ={pc.lqr_lambda}, "
                      f"Σ_avg trace={np.trace(Sigma_avg):.6f}")
        smoothed_weights_arr, _ = run_lqr(
            oos_weights.values.astype(float), N,
            q_track=pc.q_track, r_trade=pc.r_trade,
            lqr_lambda=pc.lqr_lambda, Sigma=Sigma_avg,
        )
        oos_weights_smoothed = pd.DataFrame(smoothed_weights_arr, index=rebalance_dates, columns=universe)
        oos_weights_smoothed.to_parquet(bt_dir / "oos_weights_smoothed.parquet")
        results_dict["Smoothed_OOS"] = _backtest_returns(oos_weights_smoothed, weekly_ret)

    results = pd.DataFrame(results_dict).dropna()
    results.to_parquet(bt_dir / "oos_returns.parquet")

    metrics = results.apply(performance_metrics)
    if verbose:
        print("\n" + "=" * 60)
        print("OOS PERFORMANCE METRICS (Walk-Forward)")
        print("=" * 60)
        print(metrics.T.to_string())

    # Plots
    if cfg.save_plots:
        _plot_backtest(results, oos_weights, oos_weights_smoothed, strategy_col, bt_dir)

    return {
        "oos_weights":          oos_weights,
        "oos_weights_smoothed": oos_weights_smoothed,
        "oos_returns":          results,
        "metrics":              metrics,
        "holding_stats":        holding_stats,
    }


def _plot_backtest(results, oos_weights, oos_weights_smoothed, strategy_col, bt_dir):
    bc_window = results.index  # used only for title context
    # Cumulative returns
    fig, ax = plt.subplots(figsize=(14, 6))
    cum = (1 + results).cumprod()
    for col in cum.columns:
        is_bench = col in ("EW_Bench", "RP_Bench")
        lw = 2.5 if is_bench else 1.5
        ls = "--" if is_bench else "-"
        ax.plot(cum.index, cum[col], label=col, linewidth=lw, linestyle=ls)
    ax.set_title("OOS Cumulative Returns")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(bt_dir / "oos_cumulative_returns.png", dpi=150)
    plt.close()

    # Drawdowns
    fig, ax = plt.subplots(figsize=(14, 4))
    for col in cum.columns:
        dd = (cum[col] / cum[col].cummax() - 1) * 100
        ax.plot(dd.index, dd.values, label=col, linewidth=0.8, alpha=0.8)
    ax.set_title("OOS Drawdowns")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(bt_dir / "oos_drawdowns.png", dpi=150)
    plt.close()

    # Rolling Sharpe
    fig, ax = plt.subplots(figsize=(14, 4))
    for col in results.columns:
        rolling_sharpe = (
            results[col].rolling(52).mean() / results[col].rolling(52).std()
        ) * np.sqrt(52)
        ax.plot(rolling_sharpe.index, rolling_sharpe.values, label=col, linewidth=0.8)
    ax.set_title("Rolling 52-Week Sharpe Ratio")
    ax.set_ylabel("Sharpe Ratio")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(bt_dir / "oos_rolling_sharpe.png", dpi=150)
    plt.close()

    # Turnover
    fig, ax = plt.subplots(figsize=(14, 4))
    turnover_pairs = [(strategy_col, oos_weights)]
    if oos_weights_smoothed is not None:
        turnover_pairs.append(("Smoothed_OOS", oos_weights_smoothed))
    for label, w_df in turnover_pairs:
        turnover = w_df.diff().abs().sum(axis=1)
        ax.plot(turnover.index, turnover.values, label=label, linewidth=0.8, alpha=0.8)
    ax.set_title("Weekly Turnover (OOS)")
    ax.set_ylabel("Turnover (L1 norm)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(bt_dir / "oos_turnover.png", dpi=150)
    plt.close()
