"""
Portfolio construction: Black-Litterman, cvxpy optimization, LQR rebalancing.
"""
import contextlib
import sys
import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
import cvxpy as cp
from scipy.linalg import solve_discrete_are, cholesky, solve
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from .config import PipelineConfig
from .covariance import build_estimator, CovEstimate


# --- Core functions ---

def factor_model_cov(B, F, D_diag):
    """Σ = BFBᵀ + D, with PD enforcement."""
    N = B.shape[0]
    Sigma = B @ F @ B.T + np.diag(D_diag)
    Sigma = (Sigma + Sigma.T) / 2
    min_eig = np.linalg.eigvalsh(Sigma).min()
    if min_eig < 1e-8:
        Sigma += (1e-8 - min_eig) * np.eye(N)
    return Sigma


def get_equilibrium_weights(strategy, tickers, prices, Sigma):
    N = len(tickers)
    if strategy == "mktcap":
        latest = prices[tickers].iloc[-1].fillna(0)
        w = latest / latest.sum()
        return w.values
    elif strategy == "equal":
        return np.ones(N) / N
    elif strategy in ("minvar", "meanvar"):
        # Both use minimum-variance weights as the BL equilibrium reference.
        # "minvar"  → pair with mu_source="risk_only" for pure variance minimization.
        # "meanvar" → pair with any return-estimating mu_source; RA>0 drives the tradeoff.
        ones = np.ones(N)
        Sigma_reg = Sigma + 1e-8 * np.eye(N)
        x = solve(Sigma_reg, ones, assume_a='pos', check_finite=False)
        return x / x.sum()
    elif strategy == "tracking":
        # Benchmark weights are passed via the benchmark parameter
        raise ValueError("tracking strategy: use get_benchmark_weights() instead")
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def get_benchmark_weights(benchmark, tickers, prices, date=None):
    """Compute benchmark weights for tracking strategy."""
    N = len(tickers)
    if benchmark == "equal":
        return np.ones(N) / N
    elif benchmark == "mktcap":
        p = prices[tickers]
        if date is not None:
            p = p.loc[:date]
        latest = p.iloc[-1].fillna(0)
        total = latest.sum()
        return (latest / total).values if total > 0 else np.ones(N) / N
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def black_litterman_prior(Sigma, w_eq, lambda_ra=3.0, tau=0.05):
    """Pure BL prior (no views). Returns (mu_bl, Sigma_bl)."""
    pi = lambda_ra * Sigma @ w_eq
    M_inv = np.linalg.pinv(tau * Sigma)
    mu_bl = np.linalg.pinv(M_inv) @ M_inv @ pi
    Sigma_bl = np.linalg.pinv(M_inv)
    return mu_bl, Sigma_bl



def make_parametric_problem(N, K, constraints_dict, lambda_ra=3.0, tc_penalty=0.0,
                            tax_aware=False, l2_reg=0.0):
    """Build a parametric cvxpy problem. Returns (problem, params dict).

    l2_reg: L2 penalty on weights (shrinks toward equal weight 1/N).
            Adds -l2_reg * ||w - 1/N||^2 to objective.
    """
    w = cp.Variable(N)
    mu_p = cp.Parameter(N)
    FB_p = cp.Parameter((K, N))
    d_p = cp.Parameter(N)
    w_prev_p = cp.Parameter(N)
    B_p = cp.Parameter((N, K))
    ub_p = cp.Parameter(N)           # per-asset upper bound (for constituent masking)
    ra_p = cp.Parameter(nonneg=True)  # risk aversion (updated per step for dynamic RA)
    ra_p.value = lambda_ra            # default value

    obj_expr = mu_p @ w - (ra_p / 2) * (
        cp.sum_squares(FB_p @ w) +
        cp.sum_squares(cp.multiply(d_p, w))
    )
    if l2_reg > 0:
        obj_expr -= l2_reg * cp.sum_squares(w - 1.0 / N)
    if tc_penalty > 0:
        if tax_aware:
            # Asymmetric: age-dependent sell penalty, flat buy penalty
            sell_pen_p = cp.Parameter(N, nonneg=True)
            delta = w - w_prev_p
            obj_expr -= sell_pen_p @ cp.neg(delta) + tc_penalty * cp.sum(cp.pos(delta))
        else:
            obj_expr -= tc_penalty * cp.norm1(w - w_prev_p)
    objective = cp.Maximize(obj_expr)

    cons = [cp.sum(w) == 1]

    if constraints_dict.get("long_only"):
        cons.append(w >= 0)

    if constraints_dict.get("dollar_neutral"):
        cons.append(cp.sum(w) == 0)

    # Per-asset upper bound (replaces scalar max_position)
    cons.append(w <= ub_p)
    if not constraints_dict.get("long_only"):
        lb_p = cp.Parameter(N)
        cons.append(w >= lb_p)
    else:
        lb_p = None

    if constraints_dict.get("factor_exp_limit"):
        cons.append(cp.norm(B_p.T @ w, "inf") <= constraints_dict["factor_exp_limit"])

    if constraints_dict.get("gross_exposure"):
        cons.append(cp.norm1(w) <= constraints_dict["gross_exposure"])

    if constraints_dict.get("turnover_limit"):
        cons.append(cp.norm1(w - w_prev_p) <= constraints_dict["turnover_limit"])

    prob = cp.Problem(objective, cons)
    params = dict(mu=mu_p, FB=FB_p, d=d_p, w_prev=w_prev_p, B=B_p, w=w, ub=ub_p, ra=ra_p)
    if lb_p is not None:
        params["lb"] = lb_p
    if tax_aware and tc_penalty > 0:
        params["sell_pen"] = sell_pen_p
    return prob, params


def solve_optimization(prob, params, mu, B_t, F, D_diag, w_prev, N, K,
                       max_position=0.05, min_position=None, constituent_mask=None,
                       suppress_dpp_warning=False, sell_penalty_vec=None,
                       ra_t=None):
    """Update parameters and solve. Returns weight vector."""
    # Per-asset upper bound: max_position for members, 0 for non-members
    ub = np.full(N, max_position if max_position is not None else 1.0)
    if constituent_mask is not None:
        ub[~constituent_mask] = 0.0

    # First step: use mask-consistent equal weight as starting point
    # (1/N over all assets violates ub=0 constraint for non-members,
    # making the turnover constraint infeasible)
    if w_prev is not None:
        fallback = w_prev.copy()
        # Force-liquidate positions in stocks no longer in the constituent mask.
        # Without this, the turnover constraint can become infeasible when the
        # required liquidation exceeds the turnover budget.
        if constituent_mask is not None:
            removed_weight = fallback[~constituent_mask].sum()
            if abs(removed_weight) > 1e-10:
                fallback[~constituent_mask] = 0.0
                # Redistribute removed weight pro-rata to current member holdings
                member_weight = fallback[constituent_mask].sum()
                if abs(member_weight) > 1e-10:
                    fallback[constituent_mask] *= (member_weight + removed_weight) / member_weight
                else:
                    n_members = constituent_mask.sum()
                    fallback[constituent_mask] = (1.0 / n_members) if n_members > 0 else 0.0
    elif constituent_mask is not None:
        n_members = constituent_mask.sum()
        fallback = np.where(constituent_mask, 1.0 / n_members, 0.0)
    else:
        fallback = np.ones(N) / N

    F_chol = cholesky(F + 1e-8 * np.eye(K), check_finite=False)
    params["mu"].value = mu
    params["FB"].value = F_chol @ B_t.T
    params["d"].value = np.sqrt(np.maximum(D_diag, 1e-8))
    params["w_prev"].value = fallback
    params["B"].value = B_t
    params["ub"].value = ub

    # Per-asset lower bound (for short-selling)
    if "lb" in params:
        lb_val = min_position if min_position is not None else -(max_position if max_position is not None else 1.0)
        lb = np.full(N, lb_val)
        if constituent_mask is not None:
            lb[~constituent_mask] = 0.0
        params["lb"].value = lb

    # Dynamic risk aversion (per-step)
    if ra_t is not None:
        params["ra"].value = ra_t

    # Tax-aware sell penalty (per-asset)
    if "sell_pen" in params:
        if sell_penalty_vec is not None:
            params["sell_pen"].value = sell_penalty_vec
        else:
            params["sell_pen"].value = np.zeros(N)

    def _solve_with_fallbacks(suppress_warn):
        ctx = warnings.catch_warnings() if suppress_warn else contextlib.nullcontext()
        with ctx:
            if suppress_warn:
                warnings.filterwarnings("ignore", message=".*not DPP.*")
                warnings.filterwarnings("ignore", message=".*too many parameters for efficient DPP.*")
            # 1) CLARABEL with warm_start
            try:
                prob.solve(solver=cp.CLARABEL, warm_start=True, ignore_dpp=True)
                if params["w"].value is not None:
                    return params["w"].value, "clarabel_ws"
            except Exception:
                pass
            # 2) CLARABEL without warm_start
            try:
                prob.solve(solver=cp.CLARABEL, warm_start=False, ignore_dpp=True)
                if params["w"].value is not None:
                    return params["w"].value, "clarabel"
            except Exception:
                pass
            # 3) SCS fallback
            try:
                prob.solve(solver=cp.SCS, warm_start=False, max_iters=10_000)
                if params["w"].value is not None:
                    return params["w"].value, "scs"
            except Exception:
                pass
            return None, "failed"

    result, _solver_used = _solve_with_fallbacks(suppress_dpp_warning)
    return result if result is not None else fallback


def run_lqr(target_weights, N, q_track=1.0, r_trade=10.0,
            lqr_lambda=0.0, Sigma=None):
    """Run LQR dynamic rebalancing on target weight series.

    When lqr_lambda > 0 and Sigma is provided, the LQR cost includes a
    portfolio-variance penalty:  x' (q_track·I + lqr_lambda·Σ) x + u' R u.
    This causes the controller to actively tilt away from high-variance
    positions rather than blindly tracking the static optimizer.
    """
    T_lqr = target_weights.shape[0]
    A_lqr = np.eye(N)
    B_lqr = np.eye(N)
    Q_lqr = q_track * np.eye(N)
    if lqr_lambda > 0 and Sigma is not None:
        Q_lqr = Q_lqr + lqr_lambda * Sigma
    R_lqr = r_trade * np.eye(N)

    P_dare = solve_discrete_are(A_lqr, B_lqr, Q_lqr, R_lqr)
    K_lqr = np.linalg.solve(R_lqr + B_lqr.T @ P_dare @ B_lqr,
                             B_lqr.T @ P_dare @ A_lqr)

    weights_lqr = np.zeros((T_lqr, N))
    x_t = np.ones(N) / N

    for t in range(T_lqr):
        x_star = target_weights[t]
        e_t = x_t - x_star
        u_t = -K_lqr @ e_t
        x_t = x_t + u_t
        x_t = np.clip(x_t, 0, None)
        x_t /= x_t.sum()
        weights_lqr[t] = x_t

    return weights_lqr, K_lqr


def _cornish_fisher_z(alpha, skew, excess_kurt):
    """Cornish-Fisher expansion: adjust normal quantile for skew & kurtosis."""
    from scipy.stats import norm
    z = norm.ppf(alpha)
    z_cf = (z
            + (z**2 - 1) * skew / 6
            + (z**3 - 3 * z) * excess_kurt / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36)
    return z_cf


def performance_metrics(returns, freq=52, var_level=0.05, garch_p=1, garch_o=0, garch_q=1,
                        weights=None, holding_stats=None):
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
    from scipy import stats as sp_stats
    from arch import arch_model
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
    if weights is not None:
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
        "ST Turnover %": round(avg_st_turnover * 100, 1),
        "ST Weight %": round(avg_st_weight * 100, 1),
        "Avg HHI": round(avg_hhi, 4),
        "Avg Gini": round(avg_gini, 3),
        "Eff N": round(avg_eff_n, 1),
    }
    return pd.Series(result)


def backtest_returns(weights_df, returns_df):
    """Compute portfolio returns from weight and return matrices."""
    w = weights_df.reindex(returns_df.index).ffill().fillna(0)
    r = returns_df.reindex(w.index).fillna(0)
    return (w * r).sum(axis=1)


# --- Full portfolio pipeline ---

def run_portfolio(cfg: PipelineConfig, data: dict, factors: dict,
                  filtered: dict, output_dir: Path,
                  suppress_dpp_warning: bool = False,
                  ret_estimator=None):
    """
    Run full portfolio construction: BL priors, optimization, LQR, backtest.

    Returns dict with keys: weights (dict of DataFrames), weights_lqr,
                            results, metrics
    """
    port_dir = output_dir / "portfolio"
    port_dir.mkdir(parents=True, exist_ok=True)
    verbose = cfg.verbose
    pc = cfg.portfolio

    universe = filtered["common_tickers"]
    N = len(universe)
    K = cfg.factors.n_factors
    burn_in = cfg.filtering.exposure.burn_in

    weekly_ret = data["weekly_ret"][universe].fillna(0)
    weekly_ret = weekly_ret.dropna(thresh=int(0.95 * len(universe)))

    # Clip extreme returns (penny stock artifacts, data errors)
    max_ret = cfg.data.max_weekly_return
    if max_ret > 0:
        weekly_ret = weekly_ret.clip(-max_ret, max_ret)

    prices = data["prices"]

    # Build covariance estimator
    estimator = build_estimator(cfg)
    estimator.fit(cfg, data, factors, filtered)

    # Date alignment
    all_dates = weekly_ret.index
    n_filtered = filtered["filtered_exposures"].shape[0]
    date_to_idx = {d: i for i, d in enumerate(all_dates) if i < n_filtered}
    dates = all_dates[burn_in:]
    today = pd.Timestamp(datetime.date.today())
    dates = dates[dates <= today]

    if verbose:
        print(f"Portfolio construction: {N} assets, {K} factors, {len(dates)} weeks")
        mfv = cfg.filtering.macro_factor_var
        if mfv.enabled:
            print(f"  Macro factor variance F_t enabled: {mfv.n_factors or K}/{K} PCs"
                  + (f", ridge={mfv.ridge_alpha}" if mfv.ridge_alpha > 0 else ""))

    # Build parametric problems (one per prior)
    constraints_dict = pc.constraints.to_dict()
    priors = pc.strategies
    opt_ra = pc.risk_aversion if pc.risk_aversion is not None else pc.lambda_ra
    if verbose and pc.risk_aversion is not None:
        print(f"  risk_aversion: {opt_ra} (decoupled from lambda_ra={pc.lambda_ra})")
    if verbose and pc.tc_penalty > 0:
        print(f"  tc_penalty: {pc.tc_penalty}")
    tax_aware = pc.tax_multiplier > 1.0 and pc.tc_penalty > 0
    if tax_aware and verbose:
        print(f"  Tax-aware sell penalty: multiplier={pc.tax_multiplier}, "
              f"threshold={pc.holding_threshold_weeks}w")
    if verbose and "tracking" in priors:
        print(f"  tracking benchmark: {pc.benchmark}")
    problems = {p: make_parametric_problem(N, K, constraints_dict, opt_ra, pc.tc_penalty,
                                            tax_aware=tax_aware) for p in priors}

    # Precompute static equilibrium weights
    w_mc_base = get_equilibrium_weights("mktcap", universe, prices, np.eye(N)) if "mktcap" in priors else None
    w_eq_base = get_equilibrium_weights("equal", universe, prices, np.eye(N)) if "equal" in priors else None

    # Storage
    weights = {p: pd.DataFrame(index=dates, columns=universe, dtype=float) for p in priors}
    w_prevs = {p: None for p in priors}
    holding_ages = {p: np.zeros(N, dtype=int) for p in priors}
    sigma_accum = []

    # Optimization loop
    for date in tqdm(dates, desc="Static optimization", disable=not verbose):
        if date_to_idx.get(date) is None:
            continue

        est = estimator.estimate(date)
        Sigma_t = factor_model_cov(est.B, est.F, est.D_diag)

        if pc.lqr_lambda > 0:
            sigma_accum.append(Sigma_t)

        w_mv_base = get_equilibrium_weights("minvar", universe, prices, Sigma_t) if "minvar" in priors else None
        w_track_base = get_benchmark_weights(pc.benchmark, universe, prices, date) if "tracking" in priors else None
        eq_weights = {"mktcap": w_mc_base, "equal": w_eq_base, "minvar": w_mv_base, "tracking": w_track_base}
        eq_weights = {k: v for k, v in eq_weights.items() if k in priors}

        for prior in priors:
            if ret_estimator is not None:
                ret_est = ret_estimator.estimate(est, weekly_ret.loc[:date], None, date, 0)
                mu = ret_est.mu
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
                mu, _ = black_litterman_prior(Sigma_t, eq_weights[prior],
                                              lambda_ra=pc.lambda_ra, tau=pc.tau)
            # Compute tax-aware sell penalty vector
            sell_penalty_vec = None
            if tax_aware:
                age_frac = np.clip(holding_ages[prior] / pc.holding_threshold_weeks, 0.0, 1.0)
                sell_penalty_vec = pc.tc_penalty * (1.0 + (pc.tax_multiplier - 1.0) * (1.0 - age_frac))

            prob, params = problems[prior]
            w_opt = solve_optimization(prob, params, mu, est.B, est.F, est.D_diag,
                                       w_prevs[prior], N, K,
                                       max_position=pc.constraints.max_position,
                                       suppress_dpp_warning=suppress_dpp_warning,
                                       sell_penalty_vec=sell_penalty_vec)
            weights[prior].loc[date] = w_opt

            # Update holding ages
            if tax_aware and w_prevs[prior] is not None:
                still_held = (np.abs(w_prevs[prior]) > 1e-10) & (np.abs(w_opt) > 1e-10)
                exited = np.abs(w_opt) <= 1e-10
                holding_ages[prior][still_held] += 1  # run_portfolio uses weekly steps
                holding_ages[prior][exited] = 0
                holding_ages[prior][~still_held & ~exited] = 0

            w_prevs[prior] = w_opt

    # Save weights
    for prior in priors:
        weights[prior].to_parquet(port_dir / f"weights_{prior}.parquet")

    # LQR on first strategy's weights
    lqr_target = priors[0]
    if verbose:
        print(f"Running LQR dynamic rebalancing (target: {lqr_target})...")
    Sigma_avg = np.mean(sigma_accum, axis=0) if sigma_accum else None
    if pc.lqr_lambda > 0 and Sigma_avg is not None and verbose:
        print(f"  LQR risk aversion: λ={pc.lqr_lambda}, "
              f"Σ_avg trace={np.trace(Sigma_avg):.6f}")

    lqr_weights, K_lqr = run_lqr(
        weights[lqr_target].values.astype(float), N,
        q_track=pc.q_track, r_trade=pc.r_trade,
        lqr_lambda=pc.lqr_lambda, Sigma=Sigma_avg,
    )
    weights_lqr_df = pd.DataFrame(lqr_weights, index=dates, columns=universe)
    weights_lqr_df.to_parquet(port_dir / "weights_lqr.parquet")
    if verbose:
        print(f"  Mean diagonal LQR gain: {np.diag(K_lqr).mean():.4f}")

    # Backtest returns
    ret_series = {}
    for prior in priors:
        ret_series[f"BL_{prior.title()}"] = backtest_returns(weights[prior], weekly_ret)
    ret_series["LQR"] = backtest_returns(weights_lqr_df, weekly_ret)
    ret_series["EW_Bench"] = weekly_ret.loc[dates].mean(axis=1)

    results = pd.DataFrame(ret_series).dropna()
    results.to_parquet(port_dir / "backtest_returns.parquet")

    metrics = results.apply(performance_metrics)
    if verbose:
        print("\n" + "=" * 50)
        print("PERFORMANCE METRICS")
        print("=" * 50)
        print(metrics.T.to_string())

    # Plots
    if cfg.save_plots:
        exposures = filtered["filtered_exposures"]
        _plot_portfolio(results, weights, weights_lqr_df, exposures, date_to_idx,
                        dates, universe, N, K, pc, priors, port_dir)

    return {
        "weights": weights,
        "weights_lqr": weights_lqr_df,
        "results": results,
        "metrics": metrics,
    }


def _plot_portfolio(results, weights, weights_lqr_df, exposures, date_to_idx,
                    dates, universe, N, K, pc, priors, port_dir):
    # Cumulative returns
    fig, ax = plt.subplots(figsize=(14, 6))
    cum = (1 + results).cumprod()
    for col in cum.columns:
        lw = 2.5 if col == "EW_Bench" else 1.5
        ls = "--" if col == "EW_Bench" else "-"
        ax.plot(cum.index, cum[col], label=col, linewidth=lw, linestyle=ls)
    ax.set_title("Cumulative Returns")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(port_dir / "cumulative_returns.png", dpi=150)
    plt.close()

    # Turnover
    fig, ax = plt.subplots(figsize=(14, 4))
    first_prior = priors[0]
    for label, w_df in [(f"BL_{first_prior.title()}", weights[first_prior]), ("LQR", weights_lqr_df)]:
        turnover = w_df.diff().abs().sum(axis=1)
        ax.plot(turnover.index, turnover.values, label=label, linewidth=0.8, alpha=0.8)
    ax.set_title("Weekly Turnover \u2014 Static vs LQR")
    ax.set_ylabel("Turnover (L1 norm)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(port_dir / "turnover.png", dpi=150)
    plt.close()

    # Factor exposures over time
    fig, ax = plt.subplots(figsize=(14, 5))
    port_factor_exp = pd.DataFrame(index=dates, columns=[f"PC{k+1}" for k in range(K)],
                                   dtype=float)
    for date in dates:
        t = date_to_idx.get(date)
        if t is None:
            continue
        B_t = exposures[t]
        w_t = weights[first_prior].loc[date].values
        port_factor_exp.loc[date] = B_t.T @ w_t

    for col in port_factor_exp.columns[:5]:
        ax.plot(port_factor_exp.index, port_factor_exp[col],
                label=col, linewidth=0.8, alpha=0.8)
    ax.set_title(f"Portfolio Factor Exposures Over Time (BL {first_prior.title()})")
    ax.set_ylabel("Factor Exposure")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(port_dir / "portfolio_factor_exposure.png", dpi=150)
    plt.close()