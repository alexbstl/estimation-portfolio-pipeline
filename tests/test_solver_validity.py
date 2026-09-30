"""Every returned book is checked against every constraint (audit finding 10)."""
import numpy as np
import pandas as pd
import pytest
import cvxpy as cp

from pipeline.portfolio import (SOLUTION_TOL, ConstraintSet, SolverStats, fallback_book,
                                make_parametric_problem, solve_optimization)

N = 4


def _cons(**overrides):
    base = dict(net=1.0, lower=np.zeros(N), upper=np.full(N, .4),
                w_prev=np.full(N, .25), budget=.3, gross=None, factor_limit=None,
                B=np.ones((N, 1)))
    base.update(overrides)
    return ConstraintSet(**base)


class TestViolations:
    def test_a_valid_book_misses_nothing(self):
        assert _cons().violations(np.array([.3, .3, .2, .2])) == {}

    def test_within_tolerance_is_accepted(self):
        w = np.array([.4 + SOLUTION_TOL / 2, .2, .2, .2 - SOLUTION_TOL / 2])
        assert _cons().violations(w) == {}

    @pytest.mark.parametrize("w, cons_kw, name", [
        (np.array([.3, .3, .2, .1]), {}, "net"),                       # sums to 0.9
        (np.array([.5, .3, .1, .1]), {}, "bounds"),                    # above the cap
        (np.array([.4, .4, .1, .1]), {}, "turnover"),                  # 0.6 > 0.3
        (np.array([.4, .4, .4, -.2]), dict(lower=np.full(N, -.4), budget=None,
                                           gross=1.2), "gross"),       # 1.4 > 1.2
        (np.array([.25] * 4), dict(factor_limit=.5), "factor"),        # |B'w| = 1
    ])
    def test_each_constraint(self, w, cons_kw, name):
        missed = _cons(**cons_kw).violations(w)
        assert name in missed and missed[name] > SOLUTION_TOL

    def test_a_non_finite_book_is_invalid(self):
        assert "finite" in _cons().violations(np.array([np.nan, .5, .25, .25]))

    def test_a_fallback_may_hold_cash_and_skip_the_budget(self):
        cons = _cons()
        w = np.array([.4, .4, 0., 0.])          # 0.8 net, 1.0 of turnover
        assert set(cons.violations(w)) == {"net", "turnover"}
        assert cons.violations(w, allow_cash=True) == {}
        # ... but not more than fully invested, nor a short a long-only book cannot hold.
        assert "net" in cons.violations(np.array([.4, .4, .4, 0.]), allow_cash=True)


class TestFallbackBook:
    def test_nothing_held_is_cash(self):
        w, label = fallback_book(None, _cons())
        assert label == "cash" and (w == 0).all()

    def test_the_drifted_book_trimmed_into_bounds(self):
        w, label = fallback_book(np.array([.45, .3, .15, .1]), _cons())
        assert label == "drifted_book"
        np.testing.assert_allclose(w, [.4, .3, .15, .1])     # 0.05 cut to cash

    def test_scaled_toward_cash_to_meet_gross(self):
        cons = _cons(lower=np.full(N, -.4), gross=1.2)
        w, label = fallback_book(np.array([.4, .4, .4, -.3]), cons)
        assert label == "drifted_book_scaled"
        assert np.abs(w).sum() == pytest.approx(1.2)
        assert cons.violations(w, allow_cash=True) == {}

    def test_cash_when_nothing_else_is_valid(self):
        # A dollar-neutral book left net long by its drift: scaling cannot fix net.
        cons = _cons(net=0.0, lower=np.full(N, -.4))
        w, label = fallback_book(np.array([.4, .3, -.1, -.1]), cons)
        assert label == "cash" and (w == 0).all()


class _BadSolver:
    """A problem whose every solver returns ``book`` with an optimal status."""

    def __init__(self, prob, params, book, status=cp.OPTIMAL):
        self.params, self.book, self.status = params, book, status
        self._prob = prob

    def solve(self, **kwargs):
        self.params["w"].value = self.book


class TestSolveRejectsInvalidBooks:
    def _problem(self, constraints):
        return make_parametric_problem(N, 1, constraints)

    @pytest.mark.parametrize("constraints, book, name", [
        ({"long_only": True, "turnover_limit": .3}, np.array([.3, .3, .2, .1]), "net"),
        ({"long_only": True, "turnover_limit": .3}, np.array([.5, .3, .1, .1]), "bounds"),
        ({"long_only": True, "turnover_limit": .3}, np.array([.4, .4, .1, .1]), "turnover"),
        ({"long_only": False, "gross_exposure": 1.2, "turnover_limit": None},
         np.array([.4, .4, .4, -.2]), "gross"),
        ({"long_only": True, "factor_exp_limit": .5, "turnover_limit": None},
         np.array([.25] * 4), "factor"),
    ])
    @pytest.mark.filterwarnings("ignore:Every solver failed")
    def test_a_book_missing_a_constraint_is_a_failure(self, constraints, book, name):
        prob, params = self._problem(constraints)
        stats = SolverStats()
        held = np.array([.25] * 4)
        w = solve_optimization(_BadSolver(prob, params, book), params, np.zeros(N),
                               np.ones((N, 1)), np.eye(1), np.ones(N), held, N, 1,
                               max_position=.4, constraints_dict=constraints, stats=stats,
                               date=pd.Timestamp("2020-01-03"))
        log = stats.to_frame()
        assert stats.n_fallbacks == 1
        assert list(log["status"]) == ["fallback"]
        assert name in log["constraint"].iloc[0]
        assert log["fallback"].iloc[0] in ("drifted_book", "drifted_book_scaled", "cash")
        assert "misses" in log["reason"].iloc[0]
        # What is exported is valid (cash allowed), never the solver's book.
        assert not np.allclose(w, book)

    def test_a_non_optimal_status_is_a_failure(self):
        constraints = {"long_only": True, "turnover_limit": .3}
        prob, params = self._problem(constraints)
        stats = SolverStats()
        with pytest.warns(UserWarning, match="Every solver failed"):
            solve_optimization(_BadSolver(prob, params, np.full(N, .25), status="infeasible"),
                               params, np.zeros(N), np.ones((N, 1)), np.eye(1), np.ones(N),
                               np.full(N, .25), N, 1, max_position=.4,
                               constraints_dict=constraints, stats=stats)
        assert "status infeasible" in stats.to_frame()["reason"].iloc[0]

    def test_a_valid_solve_is_logged_as_optimal(self):
        constraints = {"long_only": True, "turnover_limit": .3}
        prob, params = self._problem(constraints)
        stats = SolverStats()
        w = solve_optimization(prob, params, np.array([.01, 0, 0, 0]), np.ones((N, 1)),
                               np.eye(1), np.ones(N), np.full(N, .25), N, 1,
                               max_position=.4, constraints_dict=constraints, stats=stats,
                               date=pd.Timestamp("2020-01-03"))
        log = stats.to_frame()
        assert list(log["status"]) == ["optimal"] and log["solver"].iloc[0] == "clarabel_ws"
        assert stats.n_fallbacks == 0
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
