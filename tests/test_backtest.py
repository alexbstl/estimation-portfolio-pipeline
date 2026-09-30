"""End-to-end tests for the walk-forward loop on synthetic data.

No network, no cached parquet: the data dict is built here and every strategy
runs in a couple of seconds with a sample-variance idiosyncratic model.
"""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tests.conftest import SHORT_PANEL, price_panel

from pipeline.backtest import (ProblemCache, Window, backtest_returns, book_path, drift_between,
                               drift_weights, forced_book, rebalance_trades,
                               has_current_price, run_walk_forward, scatter_to_universe,
                               select_window,
                               solve_step, turnover_budget)
from pipeline.data import compute_returns
from pipeline.metrics import ledger_turnover, performance_metrics
from pipeline.portfolio import make_parametric_problem, solve_optimization
from pipeline.estimation import build_covariance_estimator
from pipeline.estimation.factor_models import build_factor_model
from pipeline.returns import (RankKCorrection, ReturnEstimate, ReturnEstimator,
                              basis_for, build_return_estimator,
                              register_return_estimator)
from pipeline.specs.schema import (
    BacktestSpec, ConstraintsSpec, CovarianceSpec, DynamicRASpec, EligibilitySpec,
    FactorCovSpec,
    FactorModelSpec, IdiosyncraticSpec,
)

N_TICKERS = 40
N_WEEKS = 200
MAX_POSITION = 0.10


@pytest.fixture(scope="module")
def data():
    """A three-factor synthetic market: weekly + matching daily returns, macro."""
    rng = np.random.RandomState(0)
    tickers = [f"T{i:02d}" for i in range(N_TICKERS)]
    weekly_idx = pd.date_range("2016-01-01", periods=N_WEEKS, freq="W-FRI")
    daily_idx = pd.date_range("2016-01-01", periods=N_WEEKS * 5, freq="B")

    beta = rng.randn(N_TICKERS, 3) * 0.8
    weekly = pd.DataFrame(rng.randn(N_WEEKS, 3) * 0.02 @ beta.T
                          + rng.randn(N_WEEKS, N_TICKERS) * 0.01,
                          index=weekly_idx, columns=tickers)
    daily = pd.DataFrame(rng.randn(len(daily_idx), 3) * 0.009 @ beta.T
                         + rng.randn(len(daily_idx), N_TICKERS) * 0.005,
                         index=daily_idx, columns=tickers)
    macro = pd.DataFrame(
        {"vix": 15 + 5 * np.abs(np.cumsum(rng.randn(len(daily_idx)) * 0.05)),
         "treasury_10y": 2 + np.cumsum(rng.randn(len(daily_idx)) * 0.01)},
        index=daily_idx)

    return {"universe": pd.Index(tickers), "weekly_ret": weekly, "daily_ret": daily,
            "prices": price_panel(daily), "macro": macro, "hist_constituents": None}


@pytest.fixture
def cov_estimator():
    """Sample idiosyncratic variance — GARCH would dominate the test runtime.

    Explicit ``method="pca"``: the ``data`` fixture below carries no
    ``benchmark_weekly_ret``, which the ``characteristic`` default requires.
    """
    return build_covariance_estimator(
        CovarianceSpec(method="pca", idiosyncratic=IdiosyncraticSpec(method="sample")))


def _backtest_spec(**overrides):
    spec = BacktestSpec(window_weeks=52, rebalance_freq=4, risk_aversion=5.0,
                        constraints=ConstraintsSpec(max_position=MAX_POSITION),
                        eligibility=SHORT_PANEL)
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec


@register_return_estimator("toy_corrections")
class _ToyCorrections(ReturnEstimator):
    """Emits every correction channel, so the loop's handling of them is tested.

    No built-in estimator emits a correction since the adaptive controllers were
    removed; the channels are an extension point (see ``ReturnEstimate``). In
    the risk model's own basis the covariance correction is a factor-space
    ``F_correction``; in a separate alpha basis it can only be stated in asset
    space, as a ``RankKCorrection`` the loop stacks into ``(B, F)``.
    """

    def estimate(self, cov_est, train_weekly, train_daily, date, step, **kwargs):
        basis = basis_for(cov_est, kwargs)
        L = np.asarray(basis.loadings, dtype=float)[:, :basis.K_primary]
        f_hat = np.full(basis.K_primary, 1e-3)
        correction = {"F_correction": 1e-4 * np.eye(np.asarray(cov_est.F).shape[0])} \
            if basis.is_risk_model else \
            {"Sigma_correction": RankKCorrection(L=L, C=1e-4 * np.eye(L.shape[1]))}
        return ReturnEstimate(mu=L @ f_hat, factor_forecast=f_hat,
                              D_correction=np.full(L.shape[0], 1e-6),
                              ra_multiplier=1.2, **correction)


def _run(bt, data, cov_estimator, tmp_path, method, params=None, label="test"):
    return run_walk_forward(bt, data, tmp_path, cov_estimator,
                            build_return_estimator(method, params or {}),
                            warmup_weeks=0, suppress_dpp_warning=True,
                            label=label, verbose=False)


class TestWalkForward:
    def test_end_to_end(self, data, cov_estimator, tmp_path):
        bt = _backtest_spec()
        result = _run(bt, data, cov_estimator, tmp_path, "risk_only", label="RO")

        n_steps = len(range(bt.window_weeks, N_WEEKS, bt.rebalance_freq))
        weights = result["oos_weights"]
        assert weights.shape == (n_steps, N_TICKERS)
        assert list(weights.columns) == list(data["universe"])
        assert result["holding_stats"].shape == (n_steps - 1, 2)

        returns = result["oos_returns"]
        assert list(returns.columns) == ["RO_OOS", "RO_NET", "EW_Bench", "RP_Bench"]
        assert len(returns) > 0
        assert result["metrics"].shape[1] == 4
        # Net is gross less the costs the account debited, week by week.
        costs = pd.read_parquet(tmp_path / "backtest" / "costs.parquet")
        np.testing.assert_allclose(returns["RO_NET"], returns["RO_OOS"]
                                   - costs["trading_cost"] - costs["borrow_cost"])
        assert (returns["RO_NET"] <= returns["RO_OOS"]).all()
        assert result["oos_weights_smoothed"] is None

    def test_weights_sum_to_one_and_respect_bounds(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "risk_only")
        weights = result["oos_weights"]

        assert not weights.isna().any().any()
        assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
        assert weights.values.max() <= MAX_POSITION + 1e-6
        assert weights.values.min() >= -1e-6   # long_only by default

    def test_parquet_files_written(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "risk_only")
        bt_dir = tmp_path / "backtest"

        expected = {"oos_weights.parquet", "oos_returns.parquet",
                    "mu_diagnostics.parquet", "risk_diagnostics.parquet",
                    "holding_stats.parquet"}
        assert expected <= {p.name for p in bt_dir.iterdir()}

        saved = pd.read_parquet(bt_dir / "oos_weights.parquet")
        # parquet does not carry the index frequency back
        pd.testing.assert_frame_equal(saved, result["oos_weights"], check_freq=False)

        mu_diag = pd.read_parquet(bt_dir / "mu_diagnostics.parquet")
        assert mu_diag.index.name == "date"
        assert len(mu_diag) == len(result["oos_weights"])
        assert {"mu_mean", "mu_std", "n_active", "sigma_mean"} <= set(mu_diag.columns)

    def test_risk_diagnostics_written(self, data, cov_estimator, tmp_path):
        """One row per non-degenerate step, with the predicted and realized pieces."""
        bt = _backtest_spec()
        result = _run(bt, data, cov_estimator, tmp_path, "risk_only")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        assert risk.index.name == "date"
        assert len(risk) == len(result["oos_weights"])   # no degenerate steps here
        k = cov_estimator.n_factors
        # ``factor_cov`` defaults to ``vix``, which records where the VIX stood
        # and what it did to F at every step (see TestVixDiagnostics below).
        # Since 2026-09-20 the default also carries `corr_shrink` (0.10 since
        # the 2026-09-24 re-fit) and `eig_shrink: nonlinear`, which report the
        # delta and the per-direction ratios `lam_tilde / lam` of the one
        # full block this (block-less PCA) model has — the whole of F, so k of
        # them, `eig_ratio_1` being the leading direction and 1.0 by
        # construction.
        expected = ({"step", "n_active", "pred_var_port", "pred_var_ew",
                     "vix_ratio", "vix_scale", "corr_shrink",
                     "eig_shrink_min_ratio", "eig_shrink_max_ratio"}
                    | {f"eig_ratio_{i}" for i in range(1, k + 1)}
                    | {f"pred_var_factor_{i}" for i in range(1, k + 1)}
                    | {f"realized_var_factor_{i}" for i in range(1, k + 1)})
        assert set(risk.columns) == expected
        assert (risk["corr_shrink"] == 0.10).all()
        assert (risk["eig_ratio_1"] == 1.0).all()

        assert (risk["pred_var_port"] > 0).all()
        assert (risk["pred_var_ew"] > 0).all()
        assert (risk["n_active"] == N_TICKERS).all()
        assert list(risk["step"]) == list(range(len(risk)))

        # Every rebalance date in this fixture is followed by a week, so every
        # realized factor variance is there.
        realized = risk[[c for c in risk.columns if c.startswith("realized_var_")]]
        assert realized.notna().all().all()
        assert (realized >= 0).all().all()

    def test_realized_factor_variance_is_nan_without_a_following_week(
            self, data, cov_estimator, tmp_path):
        """A 51-week window puts the last rebalance on the last weekly date."""
        _run(_backtest_spec(window_weeks=51), data, cov_estimator, tmp_path, "risk_only")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        realized = risk[[c for c in risk.columns if c.startswith("realized_var_")]]
        assert risk.index[-1] == data["weekly_ret"].index[-1]
        assert realized.iloc[-1].isna().all()
        assert realized.iloc[:-1].notna().all().all()

    def test_equal_weight_strategy(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(strategy="equal"), data, cov_estimator,
                      tmp_path, "risk_only")
        weights = result["oos_weights"]
        assert np.allclose(weights.values, 1.0 / N_TICKERS)
        # the equal benchmark never produces risk-parity weights
        assert "RP_Bench" not in result["oos_returns"].columns

    def test_correction_channels_run_through_the_loop(self, data, cov_estimator, tmp_path):
        """F/D inflation and the RA multiplier, composed with the dynamic RA."""
        bt = _backtest_spec(dynamic_ra=DynamicRASpec(enabled=True))
        result = _run(bt, data, cov_estimator, tmp_path, "toy_corrections", label="TC")

        weights = result["oos_weights"]
        assert weights.shape == (len(range(52, N_WEEKS, 4)), N_TICKERS)
        assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
        assert weights.values.max() <= MAX_POSITION + 1e-6
        assert len(result["oos_returns"]) > 0


# ---------------------------------------------------------------------------
# A separately configured alpha basis
# ---------------------------------------------------------------------------

class TestAlphaBasis:
    """``returns.basis`` gives the alpha model a factor space of its own."""

    def test_pca_basis_on_a_characteristic_risk_model(self, tmp_path):
        """The comparison this exists for: the same 3-PCA alpha, a char Sigma.

        An estimator's covariance channel then cannot reach ``F`` (wrong
        space), so it travels as ``Sigma_correction`` and the loop stacks it.
        """
        from tests.test_characteristics import _make_data

        data = _make_data(n_tickers=36, t_history=180)
        data["universe"] = pd.Index(data["weekly_ret"].columns)
        data["prices"] = price_panel(data["daily_ret"])
        data["hist_constituents"] = None
        data["macro"] = pd.DataFrame(
            {"vix": 15.0, "treasury_10y": 2.0}, index=data["daily_ret"].index)

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample")))
        alpha = build_factor_model("pca", FactorModelSpec(method="pca", n_factors=3))

        bt = _backtest_spec(
            # The characteristic model's market column is 1 for every stock, so
            # ||B'w||_inf >= sum(w) = 1 and any finite limit is infeasible.
            constraints=ConstraintsSpec(max_position=MAX_POSITION,
                                        factor_exp_limit=None))
        result = run_walk_forward(
            bt, data, tmp_path, cov,
            build_return_estimator("toy_corrections"),
            alpha_factor_model=alpha, alpha_basis_name="pca",
            warmup_weeks=0, suppress_dpp_warning=True, label="TC", verbose=False)

        weights = result["oos_weights"]
        assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
        assert result["n_solver_fallbacks"] == 0

        # The basis is recorded, and it is the alpha model's, not the risk one's.
        mu_diag = pd.read_parquet(tmp_path / "backtest" / "mu_diagnostics.parquet")
        assert set(mu_diag["alpha_basis"]) == {"pca"}
        assert set(mu_diag["alpha_basis_k"]) == {3}

        # The stacked correction does not leak into the risk diagnostics: those
        # still report the characteristic model's own K_primary factors — market,
        # the twelve fixed sector columns, the default styles, the sub-industry
        # dummies this fixture's constituents support, and 3 residual PCs —
        # which is the nominal count the model advertises.
        from pipeline.estimation.characteristics import (
            DEFAULT_INDUSTRY_MIN_MEMBERS, DEFAULT_STYLES, industry_column_names)
        n_ind = len(industry_column_names(data["constituents"],
                                          DEFAULT_INDUSTRY_MIN_MEMBERS))
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")
        n_factor_cols = len([c for c in risk.columns if c.startswith("pred_var_factor_")])
        assert n_factor_cols == cov.factor_model.n_factors \
            == 1 + 12 + len(DEFAULT_STYLES) + n_ind + 3

    def test_factor_premia_on_the_characteristic_risk_model(self, tmp_path):
        """Stage A end to end: mu = X_T @ pi in the risk model's own columns.

        No ``returns.basis``: the point of ``factor_premia`` is that the
        default basis *is* the risk model's, so the forecast lives in the
        columns the covariance prices. What the run has to show is that the
        named factors reached the estimator — the forecast file is keyed by
        ``f_hat_momentum``, not ``f_hat_f3`` — and that the residual PCs
        carried no premium.
        """
        from tests.test_characteristics import _make_data

        data = _make_data(n_tickers=36, t_history=180)
        data["universe"] = pd.Index(data["weekly_ret"].columns)
        data["prices"] = price_panel(data["daily_ret"])
        data["hist_constituents"] = None
        data["macro"] = pd.DataFrame(
            {"vix": 15.0, "treasury_10y": 2.0}, index=data["daily_ret"].index)

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample")))

        bt = _backtest_spec(
            # As above: the market column of ones makes any finite limit infeasible.
            constraints=ConstraintsSpec(max_position=MAX_POSITION,
                                        factor_exp_limit=None))
        result = run_walk_forward(
            bt, data, tmp_path, cov,
            build_return_estimator("factor_premia",
                                   {"min_history_weeks": 10, "frequency": "weekly"}),
            warmup_weeks=0, suppress_dpp_warning=True, label="FP", verbose=False)

        weights = result["oos_weights"]
        assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
        assert result["n_solver_fallbacks"] == 0

        forecast = pd.read_parquet(tmp_path / "backtest" / "factor_forecast.parquet")
        assert "f_hat_momentum" in forecast.columns
        assert "f_hat_sector_Financials" in forecast.columns
        assert forecast["f_hat_momentum"].notna().all()
        assert (forecast["f_hat_market"] == 0.0).all()       # excluded by default
        resid = [c for c in forecast.columns if c.startswith("f_hat_ResidPC")]
        assert len(resid) == 3
        assert (forecast[resid] == 0.0).all().all()

        # The premium moves the book: a non-degenerate mu at every step.
        mu_diag = pd.read_parquet(tmp_path / "backtest" / "mu_diagnostics.parquet")
        assert (mu_diag["mu_std"] > 0).all()

    def test_conditional_premia_makes_the_forecast_move(self, tmp_path):
        """Stage B end to end: the same columns, but ``f_hat`` varies with the state.

        The one thing that distinguishes this from Stage A at the file level is
        that ``factor_forecast.parquet`` is no longer a column of near-constants
        — which is also what puts the ordinary time-series factor-accuracy
        table back in play. The macro frame here varies (the Stage A test's is
        flat), because a constant state is a zero state and would tilt nothing.
        """
        from tests.test_characteristics import _make_data

        data = _make_data(n_tickers=36, t_history=180)
        data["universe"] = pd.Index(data["weekly_ret"].columns)
        data["prices"] = price_panel(data["daily_ret"])
        data["hist_constituents"] = None
        days = data["daily_ret"].index
        t = np.arange(len(days))
        data["macro"] = pd.DataFrame({
            "vix": 18.0 * (1.0 + 0.35 * np.sin(2 * np.pi * t / 252.0)),
            "treasury_10y": 2.0 + 0.5 * np.sin(2 * np.pi * t / 400.0),
            "term_spread_10y2y": 0.5 + 0.3 * np.cos(2 * np.pi * t / 300.0),
            "hy_oas": 4.0 + 0.8 * np.sin(2 * np.pi * t / 500.0),
        }, index=days)

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample")))

        bt = _backtest_spec(
            constraints=ConstraintsSpec(max_position=MAX_POSITION,
                                        factor_exp_limit=None))
        result = run_walk_forward(
            bt, data, tmp_path, cov,
            build_return_estimator("conditional_premia",
                                   {"min_history_weeks": 10, "min_pairs": 20,
                                    "refit_freq": 4, "lam": 1.0,
                                    "frequency": "weekly"}),
            warmup_weeks=0, suppress_dpp_warning=True, label="CP", verbose=False)

        assert np.allclose(result["oos_weights"].sum(axis=1).values, 1.0, atol=1e-6)
        assert result["n_solver_fallbacks"] == 0

        forecast = pd.read_parquet(tmp_path / "backtest" / "factor_forecast.parquet")
        assert (forecast["f_hat_market"] == 0.0).all()        # still excluded
        resid = [c for c in forecast.columns if c.startswith("f_hat_ResidPC")]
        assert (forecast[resid] == 0.0).all().all()           # still no premium
        assert forecast["f_hat_momentum"].std() > 0           # ...but it moves

    def test_default_basis_is_recorded_as_nothing(self, data, cov_estimator, tmp_path):
        """With no alpha basis the mu diagnostics keep exactly their old columns."""
        _run(_backtest_spec(), data, cov_estimator, tmp_path, "risk_only")
        mu_diag = pd.read_parquet(tmp_path / "backtest" / "mu_diagnostics.parquet")
        assert "alpha_basis" not in mu_diag.columns


# ---------------------------------------------------------------------------
# The infeasibility guard
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def market_data():
    """A one-factor market panel: every beta positive, so PC1 is all one sign."""
    rng = np.random.RandomState(7)
    tickers = [f"M{i:02d}" for i in range(N_TICKERS)]
    weekly_idx = pd.date_range("2016-01-01", periods=N_WEEKS, freq="W-FRI")
    daily_idx = pd.date_range("2016-01-01", periods=N_WEEKS * 5, freq="B")
    beta = 0.8 + 0.4 * np.abs(rng.randn(N_TICKERS))

    weekly = pd.DataFrame(np.outer(rng.randn(N_WEEKS) * 0.02, beta)
                          + rng.randn(N_WEEKS, N_TICKERS) * 0.003,
                          index=weekly_idx, columns=tickers)
    daily = pd.DataFrame(np.outer(rng.randn(len(daily_idx)) * 0.009, beta)
                         + rng.randn(len(daily_idx), N_TICKERS) * 0.0015,
                         index=daily_idx, columns=tickers)
    return {"universe": pd.Index(tickers), "weekly_ret": weekly, "daily_ret": daily,
            "prices": price_panel(daily), "macro": None, "hist_constituents": None}


class TestHoldingsLedger:
    """Between rebalances the book holds shares; its weights drift (audit A01)."""

    def test_buy_and_hold_earns_the_buy_and_hold_return(self):
        """50/50; A rises 10% in week one, B in week two: $0.55 + $0.55 = $1.10."""
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        w = pd.DataFrame([[.5, .5]], index=dates[:1], columns=["A", "B"])
        r = pd.DataFrame([[0, 0], [.1, 0], [0, .1]], index=dates, columns=["A", "B"])
        got = float((1 + backtest_returns(w, r)).prod() - 1)
        assert got == pytest.approx(.10, abs=1e-15)   # not the 10.25% of a weekly re-trade

    def test_a_target_every_week_reproduces_the_forward_filled_returns(self):
        rng = np.random.default_rng(1)
        dates = pd.date_range("2020-01-03", periods=30, freq="W-FRI")
        r = pd.DataFrame(rng.normal(0, .03, (30, 5)), index=dates, columns=list("ABCDE"))
        w = pd.DataFrame(rng.dirichlet(np.ones(5), 25), index=dates[3:28], columns=r.columns)
        old = (w.reindex(r.loc[dates[3]:].index).ffill().shift(1) * r.loc[dates[3]:]) \
            .sum(axis=1, min_count=1).dropna()
        new = backtest_returns(w, r)
        # Identical up to the last target (to summation-order rounding, ~1e-18);
        # past it the new book drifts.
        assert list(new.index) == list(old.index)
        np.testing.assert_allclose(new.loc[:dates[28]], old.loc[:dates[28]],
                                   rtol=0, atol=1e-15)

    def test_drift_formula(self):
        w = np.array([.6, .5, -.1])       # net 1, gross 1.2
        r = np.array([.1, -.2, .3])
        R = w @ r
        np.testing.assert_allclose(drift_weights(w, r), w * (1 + r) / (1 + R))
        assert drift_weights(w, r).sum() == pytest.approx(1.0)

    def test_a_name_without_a_return_is_liquidated_to_cash(self):
        w = np.array([.5, .5])
        drifted = drift_weights(w, np.array([.1, np.nan]))
        # A earned 10%, B left at its last price: NAV 1.05, B's 0.5 is now cash.
        np.testing.assert_allclose(drifted, [.55 / 1.05, 0.0])
        assert 1 - drifted.sum() == pytest.approx(.5 / 1.05)

    def test_the_solve_sees_the_drifted_book(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(strategy="minvar"), data, cov_estimator,
                      tmp_path, "risk_only")
        targets, pre = result["oos_weights"], result["pre_trade_weights"]
        saved = pd.read_parquet(tmp_path / "backtest" / "pre_trade_weights.parquet")
        pd.testing.assert_frame_equal(saved, pre, check_freq=False)

        assert (pre.iloc[0] == 0).all()                    # the book starts from cash
        weekly = data["weekly_ret"]
        for k in range(1, len(targets)):
            expected = drift_between(targets.iloc[k - 1].to_numpy(dtype=float), weekly,
                                     targets.index[k - 1], targets.index[k])
            np.testing.assert_allclose(pre.iloc[k].to_numpy(dtype=float), expected)

        # The turnover limit binds on the trades actually made — after the
        # first rebalance, which buys the whole book from cash.
        assert result["n_solver_fallbacks"] == 0
        trades = (targets - pre).abs().sum(axis=1)
        assert trades.iloc[0] == pytest.approx(1.0)
        assert trades.iloc[1:].max() <= ConstraintsSpec().turnover_limit + 1e-4
        # And the reported turnover is the same trades.
        metrics = performance_metrics(result["oos_returns"].iloc[:, 0], weights=targets,
                                      pre_trade_weights=pre)
        assert metrics["Avg Turnover"] == pytest.approx(round(trades.mean() * 100, 2))


class TestTradeLedger:
    """Every trade is recorded; forced ones are exempt from the limit (audit V02)."""

    def test_reported_trades_include_the_unpriced_liquidation(self):
        """B's 0.5 is sold to cash in week one and bought back at the next
        rebalance. No price moves: exactly 1.0 of trading, half of it forced."""
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        returns = pd.DataFrame([[0., 0.], [0., np.nan], [0., 0.]],
                               index=dates, columns=["A", "B"])
        target = np.array([.5, .5])
        ledger = []
        pre = drift_between(target, returns, dates[0], dates[-1], ledger)
        ledger += rebalance_trades(dates[-1], returns.columns, pre, target,
                                   np.array([True, True]), ConstraintsSpec(max_position=1.))
        trades = pd.DataFrame(ledger).set_index("date")
        assert list(trades["kind"]) == ["unpriced", "rebalance"]

        total, forced = ledger_turnover(trades, pd.DatetimeIndex([dates[0], dates[-1]]))
        assert total.iloc[-1] == pytest.approx(1.0)
        assert forced.iloc[-1] == pytest.approx(0.5)

    def test_trades_after_the_last_rebalance_are_counted(self):
        """B loses its price in the week after the last rebalance (audit R02).

        The liquidation is in the ledger and in the return series, so it is in
        a terminal period of the turnover too, and that period is in the mean.
        """
        dates = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
        returns = pd.DataFrame([[0., 0.], [0., 0.], [0., 0.], [0., np.nan]],
                               index=dates, columns=["A", "B"])
        ledger = []
        drift_between(np.array([.5, .5]), returns, dates[2], dates[3], ledger)
        trades = pd.DataFrame(ledger).set_index("date")

        total, forced = ledger_turnover(trades, dates[[0, 2]], end=dates[3])
        assert list(total.index) == [dates[0], dates[2], dates[3]]
        assert total.sum() == pytest.approx(trades["weight"].abs().sum())
        assert forced.loc[dates[3]] == pytest.approx(.5)
        # Without ``end`` the terminal period ends at the last trade.
        assert ledger_turnover(trades, dates[[0, 2]])[0].sum() == pytest.approx(.5)

    def test_no_terminal_period_when_the_sample_ends_on_a_rebalance(self):
        dates = pd.date_range("2020-01-03", periods=2, freq="W-FRI")
        trades = pd.DataFrame({"ticker": ["A"], "weight": [1.], "kind": ["rebalance"]},
                              index=pd.DatetimeIndex([dates[0]], name="date"))
        total, _ = ledger_turnover(trades, dates, end=dates[-1])
        assert list(total.index) == list(dates)

    def test_the_turnover_limit_exempts_membership_exits(self):
        """(0.4, 0.4, 0.2) with C leaving: C's 0.2 is sold (forced), and the
        discretionary trades may use the limit plus the 0.2 to redeploy."""
        dates = pd.date_range("2020-01-03", periods=2, freq="W-FRI")
        train = pd.DataFrame(0., index=dates, columns=["A", "B"])
        active = np.array([True, True, False])
        window = Window(dates, active, train.columns, train, train)
        bt = BacktestSpec(constraints=ConstraintsSpec(max_position=1., turnover_limit=.3))
        previous = pd.Series([.4, .4, .2], index=["A", "B", "C"])
        est = SimpleNamespace(B=np.ones((2, 1)), F=np.eye(1), D_diag=np.ones(2))
        # mu wants all of A, so the budget binds.
        w_active = solve_step(ProblemCache(bt, bt.constraints.to_dict(), False), bt,
                              est, np.array([2., 0.]), window, previous,
                              pd.Series(0, index=previous.index), 2., False, True)
        target = scatter_to_universe(w_active, active, 3)
        trades = pd.DataFrame(rebalance_trades(dates[-1], previous.index,
                                               previous.to_numpy(), target, active,
                                               bt.constraints))
        by_kind = trades.groupby("kind")["weight"].apply(lambda w: w.abs().sum())
        assert by_kind["exit"] == pytest.approx(.2)
        assert by_kind["rebalance"] == pytest.approx(.3 + .2, abs=1e-6)   # binds
        total = np.abs(target - previous.to_numpy()).sum()
        assert total == pytest.approx(by_kind.sum())

    def test_a_drifted_position_is_cut_to_its_bound_outside_the_budget(self):
        constraints = ConstraintsSpec(max_position=.6, turnover_limit=.3)
        pre = np.array([.7, .3])
        forced = forced_book(pre, constraints)
        np.testing.assert_allclose(forced, [.6, .3])
        assert turnover_budget(constraints, forced) == pytest.approx(.3 + .1)

        trades = pd.DataFrame(rebalance_trades(pd.Timestamp("2020-01-03"), ["A", "B"], pre,
                                               np.array([.6, .4]), np.array([True, True]),
                                               constraints))
        assert trades[["ticker", "kind"]].values.tolist() == [["A", "limit"],
                                                              ["B", "rebalance"]]
        np.testing.assert_allclose(trades["weight"], [-.1, .1])

    def test_the_walk_forward_writes_a_ledger_that_adds_up(self, data, cov_estimator,
                                                          tmp_path):
        """A name dies mid-sample: it is sold at the gap, never bought again,
        and the ledger's trades are the target-minus-pre-trade ones plus that sale."""
        dead = data["universe"][5]
        weekly, daily = data["weekly_ret"].copy(), data["daily_ret"].copy()
        weekly.loc[weekly.index[121]:, dead] = np.nan
        daily.loc[weekly.index[121]:, dead] = np.nan
        dying = {**data, "weekly_ret": weekly, "daily_ret": daily,
                 "prices": price_panel(daily)}

        result = _run(_backtest_spec(strategy="minvar"), dying, cov_estimator, tmp_path,
                      "risk_only")
        trades = pd.read_parquet(tmp_path / "backtest" / "trades.parquet")
        targets, pre = result["oos_weights"], result["pre_trade_weights"]

        assert (targets.loc[weekly.index[121]:, dead] == 0).all()
        unpriced = trades[trades["kind"] == "unpriced"]
        assert list(unpriced["ticker"]) == [dead]
        assert unpriced.index[0] == weekly.index[121]

        end = result["oos_returns"].index[-1]
        total, forced = ledger_turnover(trades, targets.index, end=end)
        assert total.index[-1] == end > targets.index[-1]      # the terminal period
        at_rebalance = (targets - pre).abs().sum(axis=1).reindex(total.index, fill_value=0.)
        np.testing.assert_allclose(total - forced, at_rebalance, atol=1e-12)
        metrics = performance_metrics(result["oos_returns"].iloc[:, 0], weights=targets,
                                      trades=trades)
        assert metrics["Avg Turnover"] == pytest.approx(round(total.mean() * 100, 2))
        assert metrics["Forced Turnover"] == pytest.approx(round(forced.mean() * 100, 2))
        assert forced.sum() == pytest.approx(-unpriced["weight"].sum())
        assert result["n_solver_fallbacks"] == 0


class TestTradability:
    """A name is bought only with a current price (audit V01)."""

    def _panel(self):
        dates = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
        raw = pd.DataFrame({"A": np.zeros(6), "B": [0., 0., 0., np.nan, np.nan, np.nan]},
                           index=dates)
        return dates, raw

    def test_dont_buy_a_name_without_a_current_price(self, tmp_path):
        """B has a history but its feed stopped two weeks before the rebalance."""
        dates, raw = self._panel()
        data = {"weekly_ret": raw, "daily_ret": raw, "universe": raw.columns,
                "prices": price_panel(raw), "hist_constituents": None}
        cov = SimpleNamespace(n_factors=0, prepare_walk_forward=lambda *a, **k: None)
        bt = BacktestSpec(strategy="equal", window_weeks=4, rebalance_freq=2,
                          eligibility=SHORT_PANEL,
                          constraints=ConstraintsSpec(max_position=1.0))
        with patch("pipeline.backtest.performance_metrics",
                   new=lambda r: pd.Series({"stub": 0.})):
            out = run_walk_forward(bt, data, tmp_path, cov, object(), verbose=False)
        assert out["oos_weights"].loc[dates[4], "B"] == 0.0
        assert out["oos_weights"].loc[dates[4], "A"] == 1.0

    @staticmethod
    def _stopped_on_tuesday():
        """A daily feed for B that stops Tuesday 2020-01-21; the rebalance is Friday the 24th."""
        dates = pd.bdate_range("2020-01-06", "2020-01-24")
        prices = pd.DataFrame({"A": 100. + np.arange(len(dates)),
                               "B": 100. + np.arange(len(dates))}, index=dates)
        prices.loc["2020-01-22":, "B"] = np.nan
        return dates, prices

    @pytest.mark.parametrize("max_stale_days", [0, 1])
    def test_a_friday_labelled_weekly_return_is_not_a_current_price(self, max_stale_days):
        """The weekly panel labels B's Tuesday close as Friday's; the daily test does not (R01)."""
        dates, prices = self._stopped_on_tuesday()
        daily, weekly = compute_returns(prices)
        assert weekly["B"].notna().iloc[-1]            # the trap the weekly test fell into
        bt = BacktestSpec(window_weeks=1, max_stale_days=max_stale_days,
                          eligibility=SHORT_PANEL)
        window = select_window(dates[-1], bt, prices.columns, weekly, weekly.fillna(0),
                               daily.fillna(0), None, daily_raw=daily, prices=prices)
        assert list(window.active_mask) == [True, False]

    @pytest.mark.parametrize("max_stale_days, b_fresh", [(2, False), (3, True)])
    def test_max_stale_days_counts_trading_days(self, max_stale_days, b_fresh):
        """B's last price is three trading days before Friday the 24th."""
        dates, prices = self._stopped_on_tuesday()
        daily, _ = compute_returns(prices)
        assert list(has_current_price(daily, dates[-1], max_stale_days)) == [True, b_fresh]

    def test_a_holiday_is_not_a_missing_day(self):
        """The panel's own calendar skips a market holiday: no row, so no gap."""
        dates, prices = self._stopped_on_tuesday()
        prices = prices.drop(pd.Timestamp("2020-01-20"))  # MLK day: nothing traded
        prices.loc["2020-01-17":, "B"] = np.nan           # B's last price Thursday the 16th
        daily, _ = compute_returns(prices)
        # Tuesday the 21st: the calendar's previous day is Friday the 17th.
        assert list(has_current_price(daily, pd.Timestamp("2020-01-21"), 2)) == [True, True]
        assert list(has_current_price(daily, pd.Timestamp("2020-01-21"), 1)) == [True, False]

    def test_only_what_was_known_at_the_date_is_read(self):
        """A price after the rebalance date does not make a stale name fresh."""
        dates, prices = self._stopped_on_tuesday()
        prices.loc["2020-01-24", "B"] = 111.0
        daily, _ = compute_returns(prices)
        assert list(has_current_price(daily, pd.Timestamp("2020-01-23"), 1)) == [True, False]


class TestPointInTimeEligibility:
    """Eligibility is judged on data up to the rebalance date (audit A09)."""

    @staticmethod
    def _panel(gap_after):
        """A and B priced daily for 60 weeks; B's feed turns gappy after ``gap_after``."""
        days = pd.bdate_range("2020-01-06", periods=300)
        prices = pd.DataFrame({"A": 100. + np.arange(300.), "B": 50. + np.arange(300.)},
                              index=days)
        prices.loc[prices.index[gap_after:][::2], "B"] = np.nan
        daily, weekly = compute_returns(prices)
        return prices, daily, weekly

    def test_later_gaps_do_not_remove_a_name_from_earlier_dates(self):
        prices, daily, weekly = self._panel(gap_after=200)
        bt = BacktestSpec(window_weeks=8, eligibility=EligibilitySpec(
            min_history_weeks=8, max_missing=0.2))
        before = weekly.index[weekly.index < prices.index[200]][-1]

        def active(date):
            window = select_window(date, bt, prices.columns, weekly, weekly.fillna(0),
                                   daily.fillna(0), None, daily_raw=daily, prices=prices)
            return list(window.active_tickers)

        assert active(before) == ["A", "B"]
        # By the end B is ~1/3 missing within its span, and at that date it is out.
        assert active(weekly.index[-1]) == ["A"]

    def test_history_counts_only_the_weeks_before_the_date(self):
        prices, daily, weekly = self._panel(gap_after=300)
        bt = BacktestSpec(window_weeks=4, eligibility=EligibilitySpec(min_history_weeks=20))
        early, late = weekly.index[10], weekly.index[30]
        for date, expected in ((early, []), (late, ["A", "B"])):
            window = select_window(date, bt, prices.columns, weekly, weekly.fillna(0),
                                   daily.fillna(0), None, daily_raw=daily, prices=prices)
            assert list(window.active_tickers) == expected


class TestCashStart:
    """The first rebalance buys from cash, outside the turnover limit (audit V03)."""

    def test_dollar_neutral_with_default_turnover_is_feasible(self):
        constraints = ConstraintsSpec(long_only=False, dollar_neutral=True,
                                      max_position=1.).to_dict()
        prob, params = make_parametric_problem(2, 1, constraints)
        weights = solve_optimization(prob, params, np.array([.1, -.1]), np.ones((2, 1)),
                                     np.eye(1), np.ones(2), None, 2, 1, max_position=1.)
        assert prob.status in ("optimal", "optimal_inaccurate"), (prob.status, weights)
        assert weights.sum() == pytest.approx(0., abs=1e-7)
        assert weights[0] > 0 > weights[1]

    def test_the_first_book_is_not_anchored_to_equal_weight(self, data, cov_estimator,
                                                           tmp_path):
        """With a 0.3 limit from 1/N the first minvar book could move at most
        0.3 away from equal weight; from cash it is the solve's own choice, and
        the ledger records the whole of it as one rebalance."""
        bt = _backtest_spec(strategy="minvar")
        result = _run(bt, data, cov_estimator, tmp_path, "risk_only")
        first = result["oos_weights"].iloc[0]
        assert np.abs(first - 1.0 / N_TICKERS).sum() > ConstraintsSpec().turnover_limit

        trades = result["trades"]
        opening = trades.loc[[result["oos_weights"].index[0]]]
        assert set(opening["kind"]) == {"rebalance"}
        assert opening["weight"].abs().sum() == pytest.approx(1.0)


class TestSolverFallbacks:
    """Every solver failing is reported and counted, not swallowed."""

    def _infeasible_spec(self):
        # PC1 of a market panel has entries of one sign around 1/sqrt(N) ~ 0.16,
        # so with sum(w) = 1 and w >= 0 the exposure |PC1'w| cannot fall below
        # roughly that. A limit of 0.01 is therefore infeasible at every step.
        return _backtest_spec(constraints=ConstraintsSpec(
            long_only=True, max_position=1.0, factor_exp_limit=0.01,
            turnover_limit=None))

    # The book never leaves cash, so the metrics score an all-zero return
    # series, which the GARCH and Student-t fits complain about.
    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.filterwarnings("ignore:The optimizer returned code")
    def test_infeasible_problem_warns_and_is_counted(self, market_data, tmp_path):
        # market_data carries no macro/vix data; pin factor_cov explicitly since
        # the schema default (vix) requires it.
        cov = build_covariance_estimator(CovarianceSpec(
            method="pca", factor_model=FactorModelSpec(n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            factor_cov=FactorCovSpec(method="sample")))
        with pytest.warns(UserWarning, match="Every solver failed"):
            result = run_walk_forward(
                self._infeasible_spec(), market_data, tmp_path, cov,
                build_return_estimator("risk_only"),
                warmup_weeks=0, suppress_dpp_warning=True, verbose=False)

        n_steps = len(result["oos_weights"])
        assert result["n_solver_fallbacks"] == n_steps
        # The fallback is the book already held; the first solve starts from
        # cash, so a problem that never solves never leaves it.
        assert (result["oos_weights"] == 0).all().all()
        log = pd.read_parquet(tmp_path / "backtest" / "solver_log.parquet")
        assert list(log.index) == list(result["oos_weights"].index)
        assert (log["status"] == "fallback").all()
        # Cash first (nothing held), then the book held — which is still cash.
        assert list(log["fallback"].unique()) == ["cash", "drifted_book"]
        assert log["reason"].str.contains("clarabel_ws").all()

    def test_feasible_problem_reports_no_fallbacks(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "risk_only")
        assert result["n_solver_fallbacks"] == 0
        log = pd.read_parquet(tmp_path / "backtest" / "solver_log.parquet")
        assert len(log) == len(result["oos_weights"])
        assert (log["status"] == "optimal").all()

    def test_equal_weight_respects_the_position_cap(self):
        from pipeline.backtest import equal_weights
        w = equal_weights(np.array([True, True, False, True]), 4, max_position=.2)
        np.testing.assert_allclose(w, [.2, .2, 0., .2])          # 0.4 left in cash
        np.testing.assert_allclose(equal_weights(np.array([True] * 4), 4), .25)


# ---------------------------------------------------------------------------
# What the VIX-scaled factor covariance records per step
# ---------------------------------------------------------------------------

class TestVixDiagnostics:
    """``factor_cov: vix`` writes ``vix_*`` into every risk diagnostics row."""

    @staticmethod
    def _cov(gamma):
        return build_covariance_estimator(CovarianceSpec(
            method="pca", factor_model=FactorModelSpec(method="pca", n_factors=6),
            factor_cov=FactorCovSpec(method="vix", gamma=gamma),
            idiosyncratic=IdiosyncraticSpec(method="sample")))

    def test_the_ratio_and_the_log_scale_are_written(self, data, tmp_path):
        _run(_backtest_spec(), data, self._cov(0.5), tmp_path, "risk_only", label="Vix")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        assert {"vix_ratio", "vix_scale"} <= set(risk.columns)
        assert (risk["vix_ratio"] > 0).all()
        assert risk["vix_ratio"].std() > 0          # it moves with the window
        # A plain PCA fit has one block, so there is one exponent and one scale.
        assert np.allclose(risk["vix_scale"], 0.5 * np.log(risk["vix_ratio"]))
        assert not any(c.startswith("vix_scale_") for c in risk.columns)

    def test_no_vix_columns_for_another_factor_covariance(self, data, cov_estimator,
                                                          tmp_path):
        cov = build_covariance_estimator(CovarianceSpec(
            method="pca", factor_cov=FactorCovSpec(method="sample"),
            idiosyncratic=IdiosyncraticSpec(method="sample")))
        _run(_backtest_spec(), data, cov, tmp_path, "risk_only", label="Sample")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")
        assert not any(c.startswith("vix_") for c in risk.columns)


class TestTerminalReturns:
    """A stop earns ``terminal_return``; a gap earns nothing (audit, delisting returns)."""

    DATES = pd.date_range("2020-01-03", periods=6, freq="W-FRI")

    def _returns(self):
        # B stops after week 2 for good; C has a one-week gap in week 3.
        return pd.DataFrame({"A": [0., 0., 0., 0., 0., 0.],
                             "B": [0., 0., 0., np.nan, np.nan, np.nan],
                             "C": [0., 0., 0., np.nan, 0., 0.]}, index=self.DATES)

    def test_only_the_first_week_after_the_last_return_is_a_stop(self):
        from pipeline.backtest import exit_returns
        exits = exit_returns(self._returns(), -0.3)
        assert exits.loc[self.DATES[3], "B"] == -0.3
        assert exits["B"].sum() == -0.3                # once
        assert (exits["C"] == 0).all()                 # a gap is not a stop
        assert (exits["A"] == 0).all()                 # priced to the end: no stop

    def test_zero_is_the_sale_at_the_last_price(self):
        from pipeline.backtest import exit_returns
        assert (exit_returns(self._returns(), 0.0) == 0).all().all()

    def test_the_book_loses_the_terminal_return_on_the_stopped_weight(self):
        from pipeline.backtest import exit_returns
        returns = self._returns()
        w = pd.DataFrame([[.5, .5, 0.]], index=self.DATES[:1], columns=returns.columns)
        exits = exit_returns(returns, -0.3)
        path = book_path(w, returns, exits)
        # Week 3: B's 0.5 earns -30% and is sold; nothing else moves.
        assert path.returns.loc[self.DATES[3]] == pytest.approx(-.15)
        assert (1 + path.returns).prod() == pytest.approx(.85)
        assert backtest_returns(w, returns).loc[self.DATES[3]] == 0.0   # default

        ledger = []
        drift_between(w.iloc[0].to_numpy(), returns, self.DATES[0], self.DATES[-1],
                      ledger, exits)
        sale = pd.DataFrame(ledger)
        assert list(sale["ticker"]) == ["B"]
        # What is sold is the position after its loss, as a fraction of the new NAV.
        assert sale["weight"].iloc[0] == pytest.approx(-.35 / .85)


class TestExcludeUnclassified:
    """The sensitivity switch: names with no sector in today's table are not held."""

    def _setup(self):
        days = pd.bdate_range("2020-01-06", periods=60)
        prices = pd.DataFrame({t: 100. + np.arange(60.) for t in "ABC"}, index=days)
        daily, weekly = compute_returns(prices)
        constituents = pd.DataFrame({"ticker": ["A", "B"],
                                     "sector": ["Energy", None]})
        return prices, daily, weekly, constituents

    def test_has_classification(self):
        from pipeline.estimation.characteristics import has_classification
        _, _, _, constituents = self._setup()
        assert list(has_classification(constituents, ["A", "B", "C"])) == [True, False, False]

    @pytest.mark.parametrize("exclude, expected", [(False, ["A", "B", "C"]), (True, ["A"])])
    def test_the_switch(self, exclude, expected):
        prices, daily, weekly, constituents = self._setup()
        bt = BacktestSpec(window_weeks=4, eligibility=EligibilitySpec(
            min_history_weeks=None, exclude_unclassified=exclude))
        window = select_window(weekly.index[-1], bt, prices.columns, weekly, weekly.fillna(0),
                               daily.fillna(0), None, daily_raw=daily, prices=prices,
                               constituents=constituents)
        assert list(window.active_tickers) == expected

    def test_the_switch_needs_the_table(self):
        prices, daily, weekly, _ = self._setup()
        bt = BacktestSpec(window_weeks=4, eligibility=EligibilitySpec(
            min_history_weeks=None, exclude_unclassified=True))
        with pytest.raises(ValueError, match="constituents"):
            select_window(weekly.index[-1], bt, prices.columns, weekly, weekly.fillna(0),
                          daily.fillna(0), None, daily_raw=daily, prices=prices)


class TestEqualWeightBenchmark:
    """A14: EW_Bench is 1/N over the active names, traded to and held with drift."""

    def test_it_is_the_equal_strategy_on_the_same_active_set(self, data, cov_estimator,
                                                          tmp_path):
        """A non-member with returns is not in it, and it drifts between rebalances:
        it is exactly the gross return of the ``equal`` strategy on the same dates."""
        tickers = data["universe"]
        weeks = data["weekly_ret"].index
        # T00 is never a member; everyone else always is.
        hist = pd.DataFrame([(d, t) for d in weeks[::13] for t in tickers[1:]],
                            columns=["date", "ticker"])
        members_only = {**data, "hist_constituents": hist}
        # A big weekly return on the non-member: an average over "has a return"
        # would pick it up.
        weekly = data["weekly_ret"].copy()
        weekly[tickers[0]] = 0.5
        members_only["weekly_ret"] = weekly

        opt = _run(_backtest_spec(strategy="minvar"), members_only, cov_estimator,
                   tmp_path / "opt", "risk_only", label="MV")
        ew = _run(_backtest_spec(strategy="equal"), members_only, cov_estimator,
                  tmp_path / "ew", "risk_only", label="EQ")
        bench = opt["oos_returns"]["EW_Bench"]
        np.testing.assert_allclose(bench, ew["oos_returns"]["EQ_OOS"].loc[bench.index],
                                   rtol=0, atol=1e-15)
        assert (ew["oos_weights"][tickers[0]] == 0).all()
        # And not the old weekly average of every name with a return.
        average = weekly.loc[bench.index].mean(axis=1)
        assert not np.allclose(bench, average)


class _MacroSpy(ReturnEstimator):
    """Records the macro frame each step hands the return estimator."""

    def __init__(self):
        self.seen = []

    def estimate(self, cov_est, train_weekly, train_daily, date, step, **kwargs):
        self.seen.append((date, kwargs["macro"]))
        return ReturnEstimate(mu=np.zeros(len(cov_est.universe)))


class TestMacroAsPublished:
    """The return estimators read the macro panel by release day (finding 6)."""

    @pytest.mark.parametrize("lag", [True, False])
    def test_the_estimator_sees_only_what_was_published(self, data, cov_estimator,
                                                        tmp_path, lag):
        spy = _MacroSpy()
        run_walk_forward(_backtest_spec(), data, tmp_path, cov_estimator, spy,
                         warmup_weeks=0, suppress_dpp_warning=True,
                         availability_lag=lag, verbose=False)
        date, macro = spy.seen[0]
        friday_vix = data["macro"].loc[date, "vix"]
        thursday_vix = data["macro"]["vix"].loc[:date].iloc[-2]
        read = macro["vix"].loc[:date].dropna().iloc[-1]
        # Friday's VIX is FRED's on Monday: the Friday reader has Thursday's.
        assert read == (thursday_vix if lag else friday_vix)
