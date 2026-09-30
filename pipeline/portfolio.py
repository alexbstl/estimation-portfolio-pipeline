"""
Portfolio construction: factor-model covariance assembly and the parametric
cvxpy mean-variance problem used by the walk-forward backtest.
"""
import contextlib
import warnings

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.linalg import cholesky


# How far a returned book may miss a constraint and still be accepted: an
# interior-point solver's feasibility tolerance is ~1e-8 per constraint, and an
# L1 norm over several hundred names adds those up. A miss above this is a
# solver that did not solve, whatever status it reported.
SOLUTION_TOL = 1e-6

# The columns of ``solver_log.parquet``, one row per rebalance date.
SOLVER_LOG_COLUMNS = ("date", "status", "solver", "reason", "constraint", "fallback")


class SolverStats:
    """What happened at every solve, and how often a step fell back.

    One row per rebalance date (``SOLVER_LOG_COLUMNS``), written by the
    backtest as ``solver_log.parquet``: ``status`` is ``optimal`` (a solver's
    book passed every constraint check), ``fallback`` (none did), or one of the
    rebalances that never solve (``equal_weight``, ``too_few_names``);
    ``solver`` names the solver whose book was taken; ``reason`` says what each
    failed attempt did; ``constraint`` names the violated constraints; and
    ``fallback`` names the book used instead (``drifted_book``,
    ``drifted_book_scaled`` or ``cash``, see ``fallback_book``).

    A silent fallback is the dangerous failure mode — the backtest runs to
    completion and nothing says the optimizer never solved — so each one also
    warns, once per distinct reason (the message carries the dimensions and the
    constraint set, and Python's warning registry deduplicates by message), and
    is counted in ``n_fallbacks``, which the runner prints.
    """

    def __init__(self):
        self.n_fallbacks = 0
        self.rows = []

    def record(self, date, status: str, solver: str = "", reason: str = "",
               constraint: str = "", fallback: str = "") -> None:
        self.rows.append(dict(zip(SOLVER_LOG_COLUMNS,
                                  (date, status, solver, reason, constraint, fallback))))

    def record_fallback(self, N: int, K: int, constraints: dict, *, date=None,
                        reason: str = "", constraint: str = "", fallback: str = "") -> None:
        self.n_fallbacks += 1
        self.record(date, "fallback", "", reason, constraint, fallback)
        active = {k: v for k, v in (constraints or {}).items() if v not in (None, False)}
        warnings.warn(
            f"Every solver failed on an N={N}, K={K} problem — falling back to "
            f"the {fallback or 'previous'} book. Active constraints: {active}. "
            f"An infeasible constraint set does this at every step; check "
            f"factor_exp_limit against the factor model's exposures, and "
            f"gross_exposure and turnover_limit against sum(w) = 1.",
            UserWarning, stacklevel=3,
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=list(SOLVER_LOG_COLUMNS))


class ConstraintSet:
    """Every constraint a book must satisfy at one solve, checked on the numbers.

    A solver's vector is not a feasibility certificate: a status of
    ``optimal_inaccurate``, or a solver that stopped early, can return a book
    that misses a constraint (audit finding 10). So each returned book is
    checked here against the same constraints the problem states —

    * ``net``      ``sum(w) = net`` (1, or 0 for a dollar-neutral book);
    * ``bounds``   ``lower <= w <= upper`` per name;
    * ``turnover`` ``||w - w_prev||_1 <= budget``, the budget already
      including the forced trades' exemption (``backtest.turnover_budget``);
    * ``gross``    ``||w||_1 <= gross``;
    * ``factor``   ``||B'w||_inf <= factor_limit``;

    — each within ``SOLUTION_TOL``, and a book that misses any is a failure.

    A fallback book is held to the same checks with two relaxations
    (``allow_cash``): its net exposure may fall between zero and the target
    (the part not held is cash, which a forced sale leaves behind), and the
    turnover budget is not checked, because a fallback trades only what it
    must to become valid (nothing, for the drifted book itself).
    """

    def __init__(self, net, lower, upper, w_prev=None, budget=None, gross=None,
                 factor_limit=None, B=None):
        self.net, self.lower, self.upper = net, lower, upper
        self.w_prev, self.budget = w_prev, budget
        self.gross, self.factor_limit, self.B = gross, factor_limit, B

    def violations(self, w, tol=SOLUTION_TOL, allow_cash=False) -> dict:
        """``{constraint: amount it is missed by}`` for every constraint ``w`` misses."""
        w = np.asarray(w, dtype=float)
        missed = {}
        if not np.all(np.isfinite(w)):
            return {"finite": np.inf}
        total = w.sum()
        if allow_cash:
            low, high = min(0.0, self.net), max(0.0, self.net)
            miss = max(low - total, total - high, 0.0)
        else:
            miss = abs(total - self.net)
        if miss > tol:
            missed["net"] = miss
        miss = max(np.max(self.lower - w), np.max(w - self.upper), 0.0)
        if miss > tol:
            missed["bounds"] = miss
        if not allow_cash and self.budget is not None and self.w_prev is not None:
            miss = np.abs(w - self.w_prev).sum() - self.budget
            if miss > tol:
                missed["turnover"] = miss
        if self.gross:
            miss = np.abs(w).sum() - self.gross
            if miss > tol:
                missed["gross"] = miss
        if self.factor_limit and self.B is not None:
            miss = np.max(np.abs(self.B.T @ w)) - self.factor_limit
            if miss > tol:
                missed["factor"] = miss
        return missed


def fallback_book(w_prev, cons: ConstraintSet):
    """The book held when no solver produced a valid one: ``(w, label)``.

    In order, the first that passes ``cons`` (with cash allowed):

    * ``drifted_book`` — the book already held, trimmed into its position
      bounds (``w_prev`` as the backtest hands it in is already the drifted
      book after its forced trades, ``backtest.forced_book``);
    * ``drifted_book_scaled`` — the same book scaled toward cash, just enough
      to bring its gross exposure and factor exposures inside their limits
      (scaling keeps every bound, since each bound brackets zero);
    * ``cash`` — nothing, which every constraint but the net exposure accepts.

    With nothing held yet (``w_prev`` None) it is cash. A fallback is never an
    invalid book exported as a target.
    """
    if w_prev is None:
        return np.zeros(len(cons.upper)), "cash"
    w = np.clip(np.asarray(w_prev, dtype=float), cons.lower, cons.upper)
    if not cons.violations(w, allow_cash=True):
        return w, "drifted_book"
    scale = 1.0
    if cons.gross and np.abs(w).sum() > cons.gross:
        scale = min(scale, cons.gross / np.abs(w).sum())
    if cons.factor_limit and cons.B is not None:
        exposure = np.max(np.abs(cons.B.T @ w))
        if exposure > cons.factor_limit:
            scale = min(scale, cons.factor_limit / exposure)
    if scale < 1.0 and not cons.violations(w * scale, allow_cash=True):
        return w * scale, "drifted_book_scaled"
    return np.zeros_like(w), "cash"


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
    # The constants of the constraints above, which ``solve_optimization``
    # checks every returned book against (``ConstraintSet``): the problem
    # states them once, and the check reads them from here.
    params["net"] = net
    params["gross_exposure"] = constraints_dict.get("gross_exposure")
    params["factor_exp_limit"] = constraints_dict.get("factor_exp_limit")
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
                       turnover_budget=None, date=None):
    """Update parameters and solve. Returns weight vector.

    ``turnover_budget`` is the L1 trade allowed from ``w_prev`` at this solve;
    None means the configured ``turnover_limit``. With ``w_prev`` None nothing
    is held yet: the solve starts from cash with no turnover limit.

    Each solver's book is accepted only if it passes every constraint check
    (``ConstraintSet``); a book that misses one is a failure and the next
    solver is tried. When none passes, the book returned is ``fallback_book``'s
    (the drifted book, trimmed or scaled into its constraints, or cash), and
    that is reported rather than swallowed: ``stats`` (a ``SolverStats``)
    logs it under ``date``, counts it and warns. A successful solve is logged
    too, so ``solver_log.parquet`` has a row for every rebalance.
    """
    constraints_dict = constraints_dict or {}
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
        held = np.zeros(N)
    else:
        held = w_prev.copy()
        # Force-liquidate positions in stocks no longer in the constituent mask.
        # Without this, the turnover constraint can become infeasible when the
        # required liquidation exceeds the turnover budget.
        if constituent_mask is not None:
            removed_weight = held[~constituent_mask].sum()
            if abs(removed_weight) > 1e-10:
                held[~constituent_mask] = 0.0
                # Redistribute removed weight pro-rata to current member holdings
                member_weight = held[constituent_mask].sum()
                if abs(member_weight) > 1e-10:
                    held[constituent_mask] *= (member_weight + removed_weight) / member_weight
                else:
                    n_members = constituent_mask.sum()
                    held[constituent_mask] = (1.0 / n_members) if n_members > 0 else 0.0

    F_chol = cholesky(F + 1e-8 * np.eye(K), check_finite=False)
    params["mu"].value = mu
    params["FB"].value = F_chol @ B_t.T
    params["d"].value = np.sqrt(np.maximum(D_diag, 1e-8))
    params["w_prev"].value = held
    params["B"].value = B_t
    params["ub"].value = ub

    # Per-asset lower bound (for short-selling)
    lb = np.full(N, lower if "lb" in params else 0.0)
    if "lb" in params:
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

    cons = ConstraintSet(
        net=params["net"], lower=lb, upper=ub, w_prev=held,
        budget=turnover_budget if "turnover_budget" in params else None,
        gross=params["gross_exposure"], factor_limit=params["factor_exp_limit"], B=B_t)

    attempts, missed_by_any = [], set()
    ctx = warnings.catch_warnings() if suppress_dpp_warning else contextlib.nullcontext()
    with ctx:
        if suppress_dpp_warning:
            warnings.filterwarnings("ignore", message=".*not DPP.*")
            warnings.filterwarnings("ignore", message=".*too many parameters for efficient DPP.*")
        for name, kwargs in SOLVER_ATTEMPTS:
            try:
                prob.solve(**kwargs)
            except Exception as exc:              # a solver error is a failed attempt
                attempts.append(f"{name}: {type(exc).__name__}")
                continue
            w = params["w"].value
            if w is None or prob.status not in ACCEPTED_STATUSES:
                attempts.append(f"{name}: status {prob.status}")
                continue
            missed = cons.violations(w)
            if missed:
                missed_by_any.update(missed)
                attempts.append(f"{name}: misses " + ", ".join(
                    f"{c} by {v:.2e}" for c, v in missed.items()))
                continue
            if stats is not None:
                stats.record(date, "optimal", name, "; ".join(attempts))
            return w

    w, label = fallback_book(None if starts_from_cash else held, cons)
    if stats is not None:
        stats.record_fallback(N, K, constraints_dict, date=date, reason="; ".join(attempts),
                              constraint=", ".join(sorted(missed_by_any)), fallback=label)
    return w


# The solvers tried in order: CLARABEL warm-started, CLARABEL cold, then SCS.
SOLVER_ATTEMPTS = (
    ("clarabel_ws", dict(solver=cp.CLARABEL, warm_start=True, ignore_dpp=True)),
    ("clarabel", dict(solver=cp.CLARABEL, warm_start=False, ignore_dpp=True)),
    ("scs", dict(solver=cp.SCS, warm_start=False, max_iters=10_000)),
)
# A status other than these is a failed attempt whatever vector came back.
ACCEPTED_STATUSES = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
