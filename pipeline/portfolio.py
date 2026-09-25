"""
Portfolio construction: factor-model covariance assembly and the parametric
cvxpy mean-variance problem used by the walk-forward backtest.
"""
import contextlib
import warnings

import numpy as np
import cvxpy as cp
from scipy.linalg import cholesky


class SolverStats:
    """How often a step fell back because every solver failed.

    A silent fallback is the dangerous failure mode: the step keeps last week's
    weights, the backtest runs to completion, and nothing in the output says the
    optimizer never solved anything. So each one warns — once per distinct
    reason, since the message carries the dimensions and the constraint set and
    Python's warning registry deduplicates by message — and is counted here.
    The count travels out of ``run_walk_forward`` as ``n_solver_fallbacks`` and
    is printed by the runner, so a strategy with any is visible.
    """

    def __init__(self):
        self.n_fallbacks = 0

    def record_fallback(self, N: int, K: int, constraints: dict) -> None:
        self.n_fallbacks += 1
        active = {k: v for k, v in (constraints or {}).items() if v not in (None, False)}
        warnings.warn(
            f"Every solver failed on an N={N}, K={K} problem — falling back to the "
            f"previous weights. Active constraints: {active}. An infeasible "
            f"constraint set does this at every step; check factor_exp_limit "
            f"against the factor model's exposures, and gross_exposure and "
            f"turnover_limit against sum(w) = 1.",
            UserWarning, stacklevel=3,
        )


def position_bounds(max_position, min_position, long_only):
    """The per-name weight bounds the solve imposes, ``(lower, upper)``.

    ``max_position`` None means 1.0; the lower bound is 0 for a long-only book
    and otherwise ``min_position``, or ``-max_position`` when that is None.
    """
    upper = max_position if max_position is not None else 1.0
    if long_only:
        return 0.0, upper
    return (min_position if min_position is not None else -upper), upper


def factor_model_cov(B, F, D_diag):
    """Σ = BFBᵀ + D, with PD enforcement."""
    N = B.shape[0]
    Sigma = B @ F @ B.T + np.diag(D_diag)
    Sigma = (Sigma + Sigma.T) / 2
    min_eig = np.linalg.eigvalsh(Sigma).min()
    if min_eig < 1e-8:
        Sigma += (1e-8 - min_eig) * np.eye(N)
    return Sigma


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

    # Net exposure: fully invested, or zero for a dollar-neutral book. Never
    # both — sum(w) = 1 and sum(w) = 0 together are infeasible at every step.
    net = 0.0 if constraints_dict.get("dollar_neutral") else 1.0
    cons = [cp.sum(w) == net]

    if constraints_dict.get("long_only"):
        cons.append(w >= 0)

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

    # The L1 trade allowed from w_prev: the configured limit, widened per solve
    # by what the forced trades leave to redeploy (``backtest.turnover_budget``).
    budget_p = None
    if constraints_dict.get("turnover_limit"):
        budget_p = cp.Parameter(nonneg=True)
        budget_p.value = constraints_dict["turnover_limit"]
        cons.append(cp.norm1(w - w_prev_p) <= budget_p)

    prob = cp.Problem(objective, cons)
    params = dict(mu=mu_p, FB=FB_p, d=d_p, w_prev=w_prev_p, B=B_p, w=w, ub=ub_p, ra=ra_p)
    if budget_p is not None:
        params["turnover_budget"] = budget_p
        params["turnover_limit"] = constraints_dict["turnover_limit"]
    if lb_p is not None:
        params["lb"] = lb_p
    if tax_aware and tc_penalty > 0:
        params["sell_pen"] = sell_pen_p
    return prob, params


def solve_optimization(prob, params, mu, B_t, F, D_diag, w_prev, N, K,
                       max_position=0.05, min_position=None, constituent_mask=None,
                       suppress_dpp_warning=False, sell_penalty_vec=None,
                       ra_t=None, constraints_dict=None, stats=None,
                       turnover_budget=None):
    """Update parameters and solve. Returns weight vector.

    ``turnover_budget`` is the L1 trade allowed from ``w_prev`` at this solve;
    None means the configured ``turnover_limit``. With ``w_prev`` None nothing
    is held yet: the solve starts from cash with no turnover limit.

    When every solver fails the previous weights (cash, on a first solve) are returned, and that is
    reported rather than swallowed: ``stats`` (a ``SolverStats``) counts it and
    warns, naming the dimensions and ``constraints_dict``.
    """
    lower, upper = position_bounds(max_position, min_position, long_only="lb" not in params)
    # Per-asset upper bound: max_position for members, 0 for non-members
    ub = np.full(N, upper)
    if constituent_mask is not None:
        ub[~constituent_mask] = 0.0

    # Nothing held yet (``w_prev`` None): the book starts from cash, and the
    # turnover limit is off for this solve. Starting from 1/N instead anchored
    # every book's first rebalances to equal weight, and made a dollar-neutral
    # first solve infeasible, since net one to net zero is at least 1.0 of
    # turnover (audit V03).
    starts_from_cash = w_prev is None
    if starts_from_cash:
        fallback = np.zeros(N)
    else:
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

    F_chol = cholesky(F + 1e-8 * np.eye(K), check_finite=False)
    params["mu"].value = mu
    params["FB"].value = F_chol @ B_t.T
    params["d"].value = np.sqrt(np.maximum(D_diag, 1e-8))
    params["w_prev"].value = fallback
    params["B"].value = B_t
    params["ub"].value = ub

    # Per-asset lower bound (for short-selling)
    if "lb" in params:
        lb = np.full(N, lower)
        if constituent_mask is not None:
            lb[~constituent_mask] = 0.0
        params["lb"].value = lb

    if "turnover_budget" in params:
        if starts_from_cash:
            # No feasible book is further from cash than N times the widest
            # bound, so this budget switches the limit off.
            turnover_budget = N * max(abs(lower), upper)
        elif turnover_budget is None:
            turnover_budget = params["turnover_limit"]
        params["turnover_budget"].value = turnover_budget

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
    if result is None:
        if stats is not None:
            stats.record_fallback(N, K, constraints_dict)
        return fallback
    return result
