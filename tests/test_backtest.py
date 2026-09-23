"""End-to-end tests for the walk-forward loop on synthetic data.

No network, no cached parquet: the data dict is built here and every strategy
runs in a couple of seconds with a sample-variance idiosyncratic model.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.backtest import run_walk_forward
from pipeline.estimation import build_covariance_estimator
from pipeline.estimation.factor_models import build_factor_model
from pipeline.returns import build_return_estimator
from pipeline.risk_diagnostics import direction_bias, has_directions
from pipeline.specs.schema import (
    BacktestSpec, ConstraintsSpec, CovarianceSpec, DynamicRASpec, FactorCovSpec,
    FactorModelSpec, FrameSpec, IdiosyncraticSpec,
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
            "macro": macro, "hist_constituents": None}


@pytest.fixture
def cov_estimator():
    """Sample idiosyncratic variance — GARCH would dominate the test runtime.

    Explicit ``method="pca"``: the ``data`` fixture below carries no
    ``benchmark_weekly_ret``, which the ``characteristic`` default requires.
    ``frame`` is pinned off: most tests using this fixture exercise the plain
    named model, and ``FrameSpec.enabled`` now defaults to true.
    """
    return build_covariance_estimator(
        CovarianceSpec(method="pca", idiosyncratic=IdiosyncraticSpec(method="sample"),
                       frame=FrameSpec(enabled=False)))


def _backtest_spec(**overrides):
    spec = BacktestSpec(window_weeks=52, rebalance_freq=4, risk_aversion=5.0,
                        constraints=ConstraintsSpec(max_position=MAX_POSITION))
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec


def _run(bt, data, cov_estimator, tmp_path, method, params=None, label="test"):
    return run_walk_forward(bt, data, tmp_path, cov_estimator,
                            build_return_estimator(method, params or {}),
                            warmup_weeks=0, suppress_dpp_warning=True,
                            label=label, verbose=False)


class TestWalkForward:
    def test_bl_end_to_end(self, data, cov_estimator, tmp_path):
        bt = _backtest_spec()
        result = _run(bt, data, cov_estimator, tmp_path, "bl", {"lambda_ra": 3.0},
                      label="BL")

        n_steps = len(range(bt.window_weeks, N_WEEKS, bt.rebalance_freq))
        weights = result["oos_weights"]
        assert weights.shape == (n_steps, N_TICKERS)
        assert list(weights.columns) == list(data["universe"])
        assert result["holding_stats"].shape == (n_steps - 1, 2)

        returns = result["oos_returns"]
        assert list(returns.columns) == ["BL_OOS", "EW_Bench", "RP_Bench"]
        assert len(returns) > 0
        assert result["metrics"].shape[1] == 3
        assert result["oos_weights_smoothed"] is None

    def test_weights_sum_to_one_and_respect_bounds(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "bl")
        weights = result["oos_weights"]

        assert not weights.isna().any().any()
        assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
        assert weights.values.max() <= MAX_POSITION + 1e-6
        assert weights.values.min() >= -1e-6   # long_only by default

    def test_parquet_files_written(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "bl")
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
        result = _run(bt, data, cov_estimator, tmp_path, "bl")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        assert risk.index.name == "date"
        assert len(risk) == len(result["oos_weights"])   # no degenerate steps here
        k = cov_estimator.n_factors
        # ``factor_cov`` defaults to ``vix``, which records where the VIX stood
        # and what it did to F at every step (see TestVixDiagnostics below).
        # Since 2026-09-20 the default also carries `corr_shrink` and
        # `eig_shrink: nonlinear`, which report the delta and the per-direction
        # ratios `lam_tilde / lam` of the one full block this (block-less PCA)
        # model has — the whole of F, so k of them, `eig_ratio_1` being the
        # leading direction and 1.0 by construction.
        expected = ({"step", "n_active", "pred_var_port", "pred_var_ew",
                     "vix_ratio", "vix_scale", "corr_shrink",
                     "eig_shrink_min_ratio", "eig_shrink_max_ratio"}
                    | {f"eig_ratio_{i}" for i in range(1, k + 1)}
                    | {f"pred_var_factor_{i}" for i in range(1, k + 1)}
                    | {f"realized_var_factor_{i}" for i in range(1, k + 1)})
        assert set(risk.columns) == expected
        assert (risk["corr_shrink"] == 0.15).all()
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
        _run(_backtest_spec(window_weeks=51), data, cov_estimator, tmp_path, "bl")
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

    def test_adaptive_filter_with_corrections(self, data, cov_estimator, tmp_path):
        """The correction channels run through the loop: F/D inflation and RA."""
        bt = _backtest_spec(dynamic_ra=DynamicRASpec(enabled=True))
        result = _run(bt, data, cov_estimator, tmp_path, "adaptive_filter", {
            "inner_method": "robust_kalman",
            "inner_params": {"frequency": "weekly"},
            "burn_in": 2,
            "rebalance_freq": bt.rebalance_freq,
            "cov_correction": True,
            "adaptive_ra": True,
        }, label="AF")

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

        The controller's covariance channel then cannot reach ``F`` (wrong
        space), so it travels as ``Sigma_correction`` and the loop stacks it.
        """
        from tests.test_characteristics import _make_data

        data = _make_data(n_tickers=36, t_history=180)
        data["universe"] = pd.Index(data["weekly_ret"].columns)
        data["hist_constituents"] = None
        data["macro"] = pd.DataFrame(
            {"vix": 15.0, "treasury_10y": 2.0}, index=data["daily_ret"].index)

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))
        alpha = build_factor_model("pca", FactorModelSpec(method="pca", n_factors=3))

        bt = _backtest_spec(
            # The characteristic model's market column is 1 for every stock, so
            # ||B'w||_inf >= sum(w) = 1 and any finite limit is infeasible.
            constraints=ConstraintsSpec(max_position=MAX_POSITION,
                                        factor_exp_limit=None))
        result = run_walk_forward(
            bt, data, tmp_path, cov,
            build_return_estimator("adaptive_filter", {
                "inner_method": "robust_kalman", "burn_in": 2,
                "cov_correction": True, "adaptive_ra": True}),
            alpha_factor_model=alpha, alpha_basis_name="pca",
            warmup_weeks=0, suppress_dpp_warning=True, label="AF", verbose=False)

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
        data["hist_constituents"] = None
        data["macro"] = pd.DataFrame(
            {"vix": 15.0, "treasury_10y": 2.0}, index=data["daily_ret"].index)

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))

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
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))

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
        _run(_backtest_spec(), data, cov_estimator, tmp_path, "bl")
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
            "macro": None, "hist_constituents": None}


class TestSolverFallbacks:
    """Every solver failing is reported and counted, not swallowed."""

    def _infeasible_spec(self):
        # PC1 of a market panel has entries of one sign around 1/sqrt(N) ~ 0.16,
        # so with sum(w) = 1 and w >= 0 the exposure |PC1'w| cannot fall below
        # roughly that. A limit of 0.01 is therefore infeasible at every step.
        return _backtest_spec(constraints=ConstraintsSpec(
            long_only=True, max_position=1.0, factor_exp_limit=0.01,
            turnover_limit=None))

    def test_infeasible_problem_warns_and_is_counted(self, market_data, tmp_path):
        # market_data carries no macro/vix data; pin factor_cov explicitly since
        # the schema default (vix) requires it.
        cov = build_covariance_estimator(CovarianceSpec(
            method="pca", factor_model=FactorModelSpec(n_factors=3),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            factor_cov=FactorCovSpec(method="sample"),
            frame=FrameSpec(enabled=False)))
        with pytest.warns(UserWarning, match="Every solver failed"):
            result = run_walk_forward(
                self._infeasible_spec(), market_data, tmp_path, cov,
                build_return_estimator("risk_only"),
                warmup_weeks=0, suppress_dpp_warning=True, verbose=False)

        n_steps = len(result["oos_weights"])
        assert result["n_solver_fallbacks"] == n_steps
        # The fallback is the previous step's weights, so they still sum to one.
        assert np.allclose(result["oos_weights"].sum(axis=1).values, 1.0, atol=1e-6)

    def test_feasible_problem_reports_no_fallbacks(self, data, cov_estimator, tmp_path):
        result = _run(_backtest_spec(), data, cov_estimator, tmp_path, "bl")
        assert result["n_solver_fallbacks"] == 0


class TestFramePresentation:
    """``covariance.frame`` on: the per-direction columns reach the parquet."""

    @staticmethod
    def _frame_estimator(**frame_kw):
        return build_covariance_estimator(CovarianceSpec(
            method="pca",
            factor_model=FactorModelSpec(method="pca", n_factors=6),
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=True, **frame_kw)))

    def test_the_direction_columns_are_written(self, data, tmp_path):
        bt = _backtest_spec()
        estimator = self._frame_estimator(rank="mp")
        result = _run(bt, data, estimator, tmp_path, "risk_only", label="Frame")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        assert len(risk) == len(result["oos_weights"])
        assert {"pred_spec", "real_spec", "real_cross"} <= set(risk.columns)
        numbers = sorted(int(c.rsplit("_", 1)[1]) for c in risk.columns
                         if c.startswith("pred_dir_"))
        assert numbers == list(range(1, len(numbers) + 1))
        assert 1 <= len(numbers) <= 6            # never more than the named K
        for j in numbers:
            assert f"real_dir_{j}" in risk.columns

        # The predicted pieces add up to the portfolio variance the optimizer saw.
        pred = risk[[f"pred_dir_{j}" for j in numbers]].sum(axis=1) + risk["pred_spec"]
        assert pred.values == pytest.approx(risk["pred_var_port"].values, rel=1e-8)

    def test_the_active_rank_never_exceeds_the_named_factor_count(self, data, tmp_path):
        """``rank: mp`` varies K per window; ``n_active`` tracks the columns present."""
        estimator = self._frame_estimator(rank="mp")
        _run(_backtest_spec(), data, estimator, tmp_path, "risk_only", label="Frame")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        active = risk[[c for c in risk.columns
                       if c.startswith("pred_dir_")]].notna().sum(axis=1)
        assert (active >= 1).all()
        assert (active <= 6).all()

    def test_direction_bias_reads_the_written_frame(self, data, tmp_path):
        estimator = self._frame_estimator(rank="none", shrink="jse_pc1")
        result = _run(_backtest_spec(), data, estimator, tmp_path, "risk_only",
                      label="Frame")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")

        assert has_directions(risk)
        table = direction_bias(risk)
        assert list(table.index)[-2:] == ["Specific", "Cross"]
        assert table["Gap Share"].sum() == pytest.approx(1.0)
        assert result["oos_returns"].notna().any().any()

    def test_no_direction_columns_when_the_frame_is_off(self, data, cov_estimator, tmp_path):
        """``cov_estimator`` pins ``frame: {enabled: false}`` explicitly."""
        _run(_backtest_spec(), data, cov_estimator, tmp_path, "risk_only", label="Plain")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")
        assert not any(c.startswith(("pred_dir_", "real_dir_")) for c in risk.columns)
        assert "pred_spec" not in risk.columns

    def test_the_frame_is_off_by_default_for_a_bare_spec(self, data, tmp_path):
        """No ``frame:`` override at all — the schema default is off, so no direction columns."""
        cov = build_covariance_estimator(CovarianceSpec(
            method="pca", factor_model=FactorModelSpec(method="pca", n_factors=6),
            idiosyncratic=IdiosyncraticSpec(method="sample")))
        _run(_backtest_spec(), data, cov, tmp_path, "risk_only", label="BareDefault")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")
        assert not any(c.startswith("pred_dir_") for c in risk.columns)
        assert "pred_spec" not in risk.columns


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
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))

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
            idiosyncratic=IdiosyncraticSpec(method="sample"),
            frame=FrameSpec(enabled=False)))
        _run(_backtest_spec(), data, cov, tmp_path, "risk_only", label="Sample")
        risk = pd.read_parquet(tmp_path / "backtest" / "risk_diagnostics.parquet")
        assert not any(c.startswith("vix_") for c in risk.columns)
