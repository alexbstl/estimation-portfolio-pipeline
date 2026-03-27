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


def _update_holding_stats(w_prev_series, w_opt_full, universe,
                          holding_age, bc, pc, st_turnover_frac, st_weight_frac):
    """Update holding ages and short-term turnover/weight stats."""
    w_prev_arr = w_prev_series.values
    still_held = (np.abs(w_prev_arr) > 1e-10) & (np.abs(w_opt_full) > 1e-10)
    exited = np.abs(w_opt_full) <= 1e-10
    holding_age[still_held] += bc.rebalance_freq
    holding_age[exited] = 0
    holding_age[~still_held & ~exited] = 0  # newly entered

    threshold = pc.holding_threshold_weeks
    dw = np.abs(w_opt_full - w_prev_arr)
    total_turnover = dw.sum()
    is_young = holding_age.values < threshold
    if total_turnover > 1e-12:
        st_turnover_frac.append(dw[is_young].sum() / total_turnover)
    else:
        st_turnover_frac.append(0.0)
    total_weight = np.abs(w_opt_full).sum()
    if total_weight > 1e-12:
        st_weight_frac.append(np.abs(w_opt_full[is_young]).sum() / total_weight)
    else:
        st_weight_frac.append(0.0)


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

    # Load and prepare data — keep full universe as superset for storage
    universe = data["universe"]
    # Keep raw (with NaN) for coverage checks, filled for calculations
    weekly_ret_raw = data["weekly_ret"][universe]
    daily_ret_full = data["daily_ret"][universe].fillna(0)
    weekly_ret_full = weekly_ret_raw.fillna(0)

    # Clip extreme returns (penny stock artifacts, data errors)
    max_ret = cfg.data.max_weekly_return
    if max_ret > 0:
        weekly_ret_full = weekly_ret_full.clip(-max_ret, max_ret)
        daily_ret_full = daily_ret_full.clip(-max_ret, max_ret)
    prices = data["prices"]
    hist_constituents = data.get("hist_constituents")

    N_full = len(universe)
    K = cfg.factors.n_factors
    # Minimum data coverage in a training window for a ticker to be active
    min_data_coverage = 0.5

    # Determine rebalance dates
    min_start_idx = bc.window_weeks + kc.burn_in
    all_dates = weekly_ret_full.index
    rebalance_dates = all_dates[min_start_idx::bc.rebalance_freq]

    if verbose:
        print(f"Walk-forward backtest:")
        print(f"  Strategy:       {bc.strategy}  (mu_source={pc.mu_source})")
        print(f"  Window:         {bc.window_type}, {bc.window_weeks}w")
        print(f"  Rebalance freq: every {bc.rebalance_freq} week(s)")
        print(f"  Universe:        {N_full} tickers (superset, dynamic per step)")
        print(f"  Rebalance dates: {len(rebalance_dates)} "
              f"({rebalance_dates[0].date()} -> {rebalance_dates[-1].date()})")
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled:
            print(f"  Macro factor variance F_t: {mfv.n_factors or K}/{K} PCs"
                  + (f", ridge={mfv.ridge_alpha}" if mfv.ridge_alpha > 0 else ""))

    # CVXPY problem cache — rebuilt when (N_active, K_actual) changes
    # K_actual may differ from cfg.factors.n_factors when the covariance estimator
    # adds extra factors (e.g., POET absorbs residual structure into K+M factors).
    opt_ra = pc.risk_aversion if pc.risk_aversion is not None else pc.lambda_ra
    tax_aware = pc.tax_multiplier > 1.0 and pc.tc_penalty > 0
    _problem_cache = {}  # keyed by (N_active, K_actual)

    def _get_problem(n_active, k_actual):
        key = (n_active, k_actual)
        if key not in _problem_cache:
            _problem_cache[key] = make_parametric_problem(
                n_active, k_actual, constraints_dict, opt_ra, pc.tc_penalty,
                tax_aware=tax_aware, l2_reg=pc.l2_reg)
        return _problem_cache[key]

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

    # Storage — w_prev and holding_age indexed by ticker for dynamic universe
    oos_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)
    rp_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)  # risk parity benchmark
    mu_diagnostics = []  # per-step mu summary for debugging
    w_prev_series = None  # pd.Series indexed by ticker, or None
    sigma_accum = []
    holding_age = pd.Series(0, index=universe, dtype=int)
    # Per-step holding stats for tax analysis
    st_turnover_frac = []   # fraction of turnover from positions held < threshold
    st_weight_frac = []     # fraction of |portfolio weight| in positions held < threshold
    n_active_history = []   # track universe size over time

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

        # Constituent mask (point-in-time membership) over full universe
        mask_full = get_constituent_mask(date, universe, hist_constituents)

        # Training window
        train_dates = all_dates[win_start:win_end]

        # Active sub-universe: constituent member AND sufficient data in window
        # Check coverage on raw (pre-fillna) data
        data_coverage = weekly_ret_raw.loc[train_dates].notna().mean()
        data_ok = data_coverage >= min_data_coverage
        active_mask = mask_full & data_ok.values
        active_tickers = universe[active_mask]
        N_active = len(active_tickers)
        n_active_history.append(N_active)

        if N_active < K + 1:
            # Not enough active tickers for factor model — equal weight the actives
            w_opt_full = np.zeros(N_full)
            if N_active > 0:
                idx = np.where(active_mask)[0]
                w_opt_full[idx] = 1.0 / N_active
            oos_weights.loc[date] = w_opt_full
            rp_weights.loc[date] = w_opt_full
            if w_prev_series is not None:
                _update_holding_stats(w_prev_series, w_opt_full, universe,
                                      holding_age, bc, pc, st_turnover_frac, st_weight_frac)
            w_prev_series = pd.Series(w_opt_full, index=universe)
            continue

        # Slice data to active tickers
        train_weekly_full = weekly_ret_full.loc[train_dates]
        train_weekly = train_weekly_full[active_tickers]

        # Daily returns: pass full universe for GARCH cache sharing,
        # but estimator will use train_weekly.columns for PCA/loadings
        daily_mask = daily_ret_full.index <= date
        if bc.window_type == "rolling":
            daily_start = daily_ret_full.index[daily_ret_full.index <= train_dates[0]]
            if len(daily_start) > 0:
                daily_mask = (daily_ret_full.index >= daily_start[-1]) & (daily_ret_full.index <= date)
        train_daily = daily_ret_full.loc[daily_mask][active_tickers]

        # Equal-weight benchmark: skip covariance estimation and optimizer
        if bc.strategy == "equal":
            w_opt_full = np.zeros(N_full)
            idx = np.where(active_mask)[0]
            w_opt_full[idx] = 1.0 / N_active
        else:
            # Estimate covariance components on active sub-universe
            est = estimator.fit_window(train_weekly, train_daily, date, step)

            # Expected returns
            Sigma_t = factor_model_cov(est.B, est.F, est.D_diag)
            if bc.smooth_oos and pc.lqr_lambda > 0:
                sigma_accum.append((Sigma_t, active_tickers))
            prices_to_date = prices[active_tickers].loc[:date]

            if ret_estimator is not None:
                ret_est = ret_estimator.estimate(est, train_weekly, train_daily, date, step, macro=macro)
                mu = ret_est.mu

                # Covariance corrections from adaptive controllers
                if ret_est.meta.get("F_correction") is not None:
                    est.F = est.F + ret_est.meta["F_correction"]
                if ret_est.meta.get("D_correction") is not None:
                    est.D_diag = est.D_diag + ret_est.meta["D_correction"]
                if ret_est.meta.get("F_correction") is not None or ret_est.meta.get("D_correction") is not None:
                    Sigma_t = factor_model_cov(est.B, est.F, est.D_diag)
            elif pc.mu_source == "risk_only":
                mu = np.zeros(N_active)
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
                    w_eq = get_benchmark_weights(pc.benchmark, active_tickers, prices, date)
                else:
                    w_eq = get_equilibrium_weights(bc.strategy, active_tickers, prices_to_date, Sigma_t)
                mu = pc.lambda_ra * Sigma_t @ w_eq

            # Map w_prev to active sub-universe
            if w_prev_series is not None:
                w_prev_active = w_prev_series.reindex(active_tickers, fill_value=0.0).values
            else:
                w_prev_active = None

            # Compute tax-aware sell penalty vector (active subset)
            sell_penalty_vec = None
            if tax_aware:
                age_active = holding_age.reindex(active_tickers, fill_value=0).values
                age_frac = np.clip(age_active / pc.holding_threshold_weeks, 0.0, 1.0)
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

            # Adaptive RA from return estimator
            if ret_estimator is not None and ret_est.meta.get("ra_multiplier") is not None:
                ra_base = ra_t if ra_t is not None else opt_ra
                ra_t = ra_base * ret_est.meta["ra_multiplier"]

            # Mu diagnostics
            mu_abs = np.abs(mu)
            mu_nz = mu[mu_abs > 1e-12]
            diag_sigma = np.sqrt(np.diag(Sigma_t))
            diag_entry = {
                "date": date, "step": step,
                "n_active": N_active,
                "mu_mean": float(np.mean(mu)), "mu_std": float(np.std(mu)),
                "mu_min": float(np.min(mu)), "mu_max": float(np.max(mu)),
                "mu_abs_median": float(np.median(mu_abs)),
                "mu_nz_count": int(len(mu_nz)),
                "sigma_mean": float(np.mean(diag_sigma)),
                "ra_term_scale": float(opt_ra * np.mean(diag_sigma)**2),
            }
            if ret_estimator is not None and ret_est.meta:
                for mk in ("a_used", "phi_norm", "phi_nonzero"):
                    if mk in ret_est.meta:
                        diag_entry[mk] = ret_est.meta[mk]
            mu_diagnostics.append(diag_entry)

            # Solve on active sub-universe (rebuild CVXPY problem if N or K changed)
            K_actual = est.F.shape[0]
            prob, params = _get_problem(N_active, K_actual)
            w_opt_active = solve_optimization(
                prob, params, mu, est.B, est.F, est.D_diag,
                w_prev_active, N_active, K_actual,
                max_position=pc.constraints.max_position,
                min_position=pc.constraints.min_position,
                constituent_mask=None,  # already filtered to active members
                suppress_dpp_warning=suppress_dpp_warning,
                sell_penalty_vec=sell_penalty_vec,
                ra_t=ra_t)

            # Scatter back to full universe
            w_opt_full = np.zeros(N_full)
            active_idx = np.where(active_mask)[0]
            w_opt_full[active_idx] = w_opt_active

            # Risk parity benchmark on active sub-universe
            sigma_i = np.sqrt(np.maximum(np.diag(Sigma_t), 1e-12))
            w_rp_active = 1.0 / sigma_i
            w_rp_active /= w_rp_active.sum()
            w_rp_full = np.zeros(N_full)
            w_rp_full[active_idx] = w_rp_active
            rp_weights.loc[date] = w_rp_full

        oos_weights.loc[date] = w_opt_full

        # Update holding ages
        w_opt_series = pd.Series(w_opt_full, index=universe)
        if w_prev_series is not None:
            _update_holding_stats(w_prev_series, w_opt_full, universe,
                                  holding_age, bc, pc, st_turnover_frac, st_weight_frac)

        w_prev_series = w_opt_series

    oos_weights.to_parquet(bt_dir / "oos_weights.parquet")

    # Save mu diagnostics
    if mu_diagnostics:
        mu_diag_df = pd.DataFrame(mu_diagnostics).set_index("date")
        mu_diag_df.to_parquet(bt_dir / "mu_diagnostics.parquet")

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

    if verbose and n_active_history:
        print(f"  Active universe: {min(n_active_history)}-{max(n_active_history)} tickers "
              f"(mean {np.mean(n_active_history):.0f})")

    strategy_col = f"{label}_OOS" if label else f"{pc.mu_source}_{bc.strategy.title()}_OOS"
    ret_raw = _backtest_returns(oos_weights, weekly_ret_full)
    ew_bench = weekly_ret_full.loc[ret_raw.index].mean(axis=1)

    results_dict = {strategy_col: ret_raw, "EW_Bench": ew_bench}

    # Risk parity benchmark returns (inverse-volatility weighted)
    if rp_weights.notna().any().any():
        rp_ret = _backtest_returns(rp_weights.dropna(how="all"), weekly_ret_full)
        results_dict["RP_Bench"] = rp_ret

    # LQR smoothing — disabled for dynamic universe (requires fixed N)
    oos_weights_smoothed = None
    if bc.smooth_oos:
        if verbose:
            print("  LQR smoothing skipped (dynamic universe)")
        # LQR requires fixed-dimensional state; with dynamic universe the
        # Sigma_t matrices have different sizes across steps.
        oos_weights_smoothed = None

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
