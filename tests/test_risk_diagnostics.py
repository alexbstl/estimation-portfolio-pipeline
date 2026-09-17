"""Tests for the risk-forecast diagnostics.

Every case has an answer known by construction: realized returns are drawn from
``N(0, sigma^2)`` and the *predicted* variance is deliberately right, four times
too small, or four times too large, so the bias statistic must come out near 1,
2 and 0.5 respectively.
"""
import numpy as np
import pandas as pd
import pytest

from scripts.stock_bias_deciles import add_deciles, bias, decile_table, tables

from pipeline.risk_diagnostics import (
    add_rolling_calibration,
    bias_statistic,
    direction_bias,
    direction_summary,
    factor_bias_summary,
    factor_risk_metrics,
    first_held_week,
    has_directions,
    log_variance_ratio,
    mincer_zarnowitz,
    portfolio_risk_metrics,
    qlike,
    rolling_bias,
    rolling_calibration_summary,
)

N = 2000
SIGMA = 0.02
DATES = pd.date_range("2000-01-07", periods=N, freq="W-FRI")


@pytest.fixture
def realized():
    """N(0, SIGMA^2) weekly returns."""
    rng = np.random.RandomState(7)
    return pd.Series(rng.randn(N) * SIGMA, index=DATES)


def _pred(scale):
    """A constant predicted variance of ``scale * SIGMA^2``."""
    return pd.Series(scale * SIGMA ** 2, index=DATES)


class TestBiasStatistic:
    def test_correct_variance_is_unbiased(self, realized):
        assert bias_statistic(realized, _pred(1.0)) == pytest.approx(1.0, abs=0.1)

    def test_variance_four_times_too_small_doubles_the_bias(self, realized):
        assert bias_statistic(realized, _pred(0.25)) == pytest.approx(2.0, abs=0.2)

    def test_variance_four_times_too_large_halves_the_bias(self, realized):
        assert bias_statistic(realized, _pred(4.0)) == pytest.approx(0.5, abs=0.05)

    def test_too_few_points_is_nan(self):
        one = pd.Series([0.01], index=DATES[:1])
        assert np.isnan(bias_statistic(one, pd.Series([1e-4], index=DATES[:1])))

    def test_only_the_shared_dates_count(self, realized):
        half = bias_statistic(realized.iloc[:1000], _pred(1.0))
        assert half == pytest.approx(bias_statistic(realized.iloc[:1000],
                                                    _pred(1.0).iloc[:1000]))


class TestLogVarianceRatio:
    def test_correct_variance_is_near_the_chi_square_offset(self, realized):
        # E[log(z^2)] for a standard normal z is -1.27, not 0 — the log ratio is
        # a relative measure, so what matters is how it moves with the scale.
        assert log_variance_ratio(realized, _pred(1.0)) == pytest.approx(-1.27, abs=0.1)

    def test_over_forecasting_by_four_subtracts_log_four(self, realized):
        base = log_variance_ratio(realized, _pred(1.0))
        assert log_variance_ratio(realized, _pred(4.0)) == pytest.approx(
            base - np.log(4), abs=1e-9)

    def test_a_zero_return_does_not_produce_minus_infinity(self):
        realized = pd.Series([0.0, 0.01, -0.01], index=DATES[:3])
        assert np.isfinite(log_variance_ratio(realized, _pred(1.0).iloc[:3]))


class TestMincerZarnowitz:
    def test_perfect_forecast_has_unit_slope_and_zero_intercept(self):
        rng = np.random.RandomState(3)
        pred_var = pd.Series(rng.uniform(1e-4, 1e-3, N), index=DATES)
        realized = pd.Series(np.sqrt(pred_var.values) * rng.randn(N), index=DATES)
        slope, intercept = mincer_zarnowitz(realized, pred_var)
        assert slope == pytest.approx(1.0, abs=0.25)
        assert intercept == pytest.approx(0.0, abs=1e-4)

    def test_a_scaled_forecast_scales_the_slope(self):
        rng = np.random.RandomState(4)
        pred_var = pd.Series(rng.uniform(1e-4, 1e-3, N), index=DATES)
        realized = pd.Series(np.sqrt(pred_var.values) * rng.randn(N), index=DATES)
        slope, _ = mincer_zarnowitz(realized, pred_var)
        doubled, _ = mincer_zarnowitz(realized, pred_var * 2)
        assert doubled == pytest.approx(slope / 2, rel=1e-6)

    def test_a_constant_prediction_has_no_slope(self, realized):
        slope, intercept = mincer_zarnowitz(realized, _pred(1.0))
        assert np.isnan(slope) and np.isnan(intercept)


class TestRollingBias:
    def test_shape_and_nan_head(self, realized):
        rolling = rolling_bias(realized, _pred(1.0), window=52)
        assert len(rolling) == N
        assert rolling.iloc[:51].isna().all()
        assert rolling.iloc[51:].notna().all()
        assert rolling.iloc[51:].mean() == pytest.approx(1.0, abs=0.1)


class TestFactorRiskMetrics:
    @pytest.fixture
    def risk_diag(self):
        """Two factors: the first unbiased, the second over-forecast by 4x."""
        rng = np.random.RandomState(1)
        n = 500
        idx = DATES[:n]
        realized_1 = (rng.randn(n) * SIGMA) ** 2
        realized_2 = (rng.randn(n) * SIGMA) ** 2
        return pd.DataFrame({
            "pred_var_port": SIGMA ** 2,
            "pred_var_factor_1": SIGMA ** 2,
            "realized_var_factor_1": realized_1,
            "pred_var_factor_2": 4 * SIGMA ** 2,
            "realized_var_factor_2": realized_2,
        }, index=idx)

    def test_one_row_per_factor(self, risk_diag):
        table = factor_risk_metrics(risk_diag)
        assert list(table.index) == ["Factor 1", "Factor 2"]
        assert list(table.columns) == ["Bias", "Log Var Ratio", "n"]
        assert (table["n"] == 500).all()

    def test_bias_is_one_for_the_unbiased_factor(self, risk_diag):
        table = factor_risk_metrics(risk_diag)
        assert table.loc["Factor 1", "Bias"] == pytest.approx(1.0, abs=0.15)

    def test_bias_is_a_half_for_the_factor_over_forecast_by_four(self, risk_diag):
        table = factor_risk_metrics(risk_diag)
        assert table.loc["Factor 2", "Bias"] == pytest.approx(0.5, abs=0.08)
        assert table.loc["Factor 2", "Log Var Ratio"] == pytest.approx(
            table.loc["Factor 1", "Log Var Ratio"] - np.log(4), abs=0.3)

    def test_summary_spans_the_two_factors(self, risk_diag):
        table = factor_risk_metrics(risk_diag)
        summary = factor_bias_summary(table)
        assert summary["Factor Bias Min"] == table["Bias"].min()
        assert summary["Factor Bias Max"] == table["Bias"].max()
        assert summary["Factor Bias Median"] == pytest.approx(table["Bias"].mean(),
                                                              abs=5e-4)

    def test_a_factor_with_no_realized_column_is_skipped(self, risk_diag):
        table = factor_risk_metrics(risk_diag.drop(columns="realized_var_factor_2"))
        assert list(table.index) == ["Factor 1"]

    def test_no_factor_columns_at_all(self):
        table = factor_risk_metrics(pd.DataFrame({"pred_var_port": [1e-4]},
                                                 index=DATES[:1]))
        assert table.empty
        assert factor_bias_summary(table).isna().all()


class TestPortfolioRiskMetrics:
    @pytest.fixture
    def weekly(self):
        # 201 weeks so that weekly.index[::4] ends on the very last week, which
        # therefore has no week after it to be scored against.
        rng = np.random.RandomState(9)
        return pd.Series(rng.randn(201) * SIGMA, index=DATES[:201])

    def _risk_diag(self, weekly, rebalance_freq, scale=1.0):
        dates = weekly.index[::rebalance_freq]
        return pd.DataFrame({"pred_var_port": scale * SIGMA ** 2,
                             "pred_var_ew": scale * SIGMA ** 2}, index=dates)

    def test_first_held_week_is_the_week_after_the_rebalance(self, weekly):
        risk_diag = self._risk_diag(weekly, 4)
        held = first_held_week(weekly, risk_diag, 4)
        # The prediction at weekly.index[0] is scored on weekly.index[1].
        assert held.iloc[0] == weekly.iloc[1]
        assert held.iloc[1] == weekly.iloc[5]
        assert np.isnan(held.iloc[-1])            # nothing follows the last date

    def test_unbiased_prediction_scores_near_one(self, weekly):
        row = portfolio_risk_metrics(weekly, self._risk_diag(weekly, 4), 4)
        assert row["Vol Bias"] == pytest.approx(1.0, abs=0.25)
        assert row["n"] == len(weekly.index[::4]) - 1

    def test_over_forecast_by_four_halves_the_bias(self, weekly):
        plain = portfolio_risk_metrics(weekly, self._risk_diag(weekly, 4), 4)
        wide = portfolio_risk_metrics(weekly, self._risk_diag(weekly, 4, scale=4.0), 4)
        assert wide["Vol Bias"] == pytest.approx(plain["Vol Bias"] / 2, abs=1e-3)
        assert wide["Log Var Ratio"] == pytest.approx(
            plain["Log Var Ratio"] - np.log(4), abs=1e-3)
        assert wide["Pred Vol"] == pytest.approx(2 * plain["Pred Vol"], abs=0.01)
        assert wide["Realized Vol"] == plain["Realized Vol"]

    def test_predicted_and_realized_vol_are_annualised_percentages(self, weekly):
        row = portfolio_risk_metrics(weekly, self._risk_diag(weekly, 4), 4)
        assert row["Pred Vol"] == round(SIGMA * np.sqrt(52) * 100, 2)
        assert row["Realized Vol"] == pytest.approx(row["Pred Vol"], rel=0.25)


class TestRollingCalibration:
    """The rolling columns that ``evaluate`` adds to a strategy's per-step frame."""

    N_STEPS = 80
    REBALANCE_FREQ = 2

    @pytest.fixture
    def weekly(self):
        """Weekly returns long enough for N_STEPS rebalances two weeks apart."""
        rng = np.random.RandomState(11)
        n = self.N_STEPS * self.REBALANCE_FREQ + 1
        return pd.Series(rng.randn(n) * SIGMA, index=DATES[:n])

    @pytest.fixture
    def risk_diag(self, weekly):
        """Two factors, both predicted correctly, on every other week."""
        rng = np.random.RandomState(12)
        dates = weekly.index[::self.REBALANCE_FREQ]
        return pd.DataFrame({
            "pred_var_port": SIGMA ** 2,
            "pred_var_factor_1": SIGMA ** 2,
            "realized_var_factor_1": (rng.randn(len(dates)) * SIGMA) ** 2,
            "pred_var_factor_2": SIGMA ** 2,
            "realized_var_factor_2": (rng.randn(len(dates)) * SIGMA) ** 2,
        }, index=dates)

    def _rolling(self, weekly, risk_diag, window=52):
        return add_rolling_calibration(risk_diag, weekly, self.REBALANCE_FREQ, window)

    def test_the_original_columns_are_kept_and_two_are_added(self, weekly, risk_diag):
        rolling = self._rolling(weekly, risk_diag)
        assert list(rolling.columns) == list(risk_diag.columns) + [
            "rolling_bias_52", "rolling_factor_bias_52"]
        assert len(rolling) == len(risk_diag)
        assert rolling[risk_diag.columns].equals(risk_diag)

    def test_the_head_is_nan_until_the_window_is_full(self, weekly, risk_diag):
        rolling = self._rolling(weekly, risk_diag, window=52)
        assert rolling["rolling_bias_52"].iloc[:51].isna().all()
        assert rolling["rolling_bias_52"].iloc[51:-1].notna().all()
        # The last rebalance has no following week, so it is never scored.
        assert np.isnan(rolling["rolling_bias_52"].iloc[-1])

    def test_an_unbiased_model_rolls_around_one(self, weekly, risk_diag):
        rolling = self._rolling(weekly, risk_diag)
        assert rolling["rolling_bias_52"].mean() == pytest.approx(1.0, abs=0.2)
        assert rolling["rolling_factor_bias_52"].mean() == pytest.approx(1.0, abs=0.2)

    def test_an_over_forecast_halves_the_rolling_bias(self, weekly, risk_diag):
        plain = self._rolling(weekly, risk_diag)["rolling_bias_52"]
        wide = self._rolling(weekly, risk_diag.assign(
            pred_var_port=4 * SIGMA ** 2))["rolling_bias_52"]
        assert (wide / plain).dropna().values == pytest.approx(0.5, abs=1e-9)

    def test_the_factor_bias_pools_the_factors(self, weekly, risk_diag):
        """Over-forecasting factor 2 by four pulls the pooled bias down."""
        rolling = self._rolling(weekly, risk_diag)
        wide = self._rolling(weekly, risk_diag.assign(
            pred_var_factor_2=4 * SIGMA ** 2))
        assert (wide["rolling_factor_bias_52"].dropna()
                < rolling["rolling_factor_bias_52"].dropna()).all()

    def test_no_factor_columns_gives_an_all_nan_column(self, weekly, risk_diag):
        rolling = self._rolling(weekly, risk_diag[["pred_var_port"]])
        assert rolling["rolling_factor_bias_52"].isna().all()

    def test_the_summary_is_the_four_risk_table_columns(self, weekly, risk_diag):
        rolling = self._rolling(weekly, risk_diag)
        summary = rolling_calibration_summary(rolling)
        assert list(summary.index) == ["Roll Bias Last", "Roll Bias Min",
                                       "Roll Bias Max", "% Out [0.8,1.25]"]
        series = rolling["rolling_bias_52"].dropna()
        assert summary["Roll Bias Last"] == round(series.iloc[-1], 3)
        assert summary["Roll Bias Min"] == round(series.min(), 3)
        assert summary["Roll Bias Max"] == round(series.max(), 3)

    def test_the_out_of_band_share_counts_the_scored_steps(self, weekly, risk_diag):
        """Predicting 16x too little puts every rolling step above 1.25."""
        rolling = self._rolling(weekly, risk_diag.assign(
            pred_var_port=SIGMA ** 2 / 16))
        assert rolling_calibration_summary(rolling)["% Out [0.8,1.25]"] == 100.0

    def test_a_frame_with_no_scored_step_summarises_to_nan(self, weekly, risk_diag):
        summary = rolling_calibration_summary(self._rolling(weekly, risk_diag.iloc[:3]))
        assert summary.isna().all()


class TestQlike:
    """``mean(x - log x - 1)`` with ``x = realized^2 / pred``: zero only at x = 1."""

    def test_a_forecast_equal_to_the_realized_square_scores_zero(self):
        rng = np.random.RandomState(4)
        realized = pd.Series(rng.randn(50) * SIGMA, index=DATES[:50])
        assert qlike(realized, realized ** 2) == pytest.approx(0.0, abs=1e-12)

    def test_any_other_forecast_scores_above_zero(self, realized):
        for scale in (0.25, 0.9, 1.0, 1.1, 4.0):
            assert qlike(realized, _pred(scale)) > 0

    def test_under_forecasting_is_penalised_harder_than_over_forecasting(self, realized):
        """x - log x - 1 is steep above 1 and gentle below it."""
        assert qlike(realized, _pred(0.25)) > qlike(realized, _pred(4.0))

    def test_it_is_a_column_of_the_portfolio_metrics(self):
        rng = np.random.RandomState(5)
        weekly = pd.Series(rng.randn(101) * SIGMA, index=DATES[:101])
        risk_diag = pd.DataFrame({"pred_var_port": SIGMA ** 2},
                                 index=weekly.index[::4])
        row = portfolio_risk_metrics(weekly, risk_diag, 4)
        assert "QLIKE" in row.index
        assert row["QLIKE"] > 0

    def test_no_shared_dates_is_nan(self):
        empty = pd.Series(dtype=float)
        assert np.isnan(qlike(empty, empty))


class TestDirectionBias:
    """A frame with one deliberately under-forecast direction."""

    N_STEPS = 200
    K = 3

    @pytest.fixture
    def risk_diag(self):
        """Three directions; direction 2's realized variance is 4x its forecast.

        Each step's contribution is built directly in the units the backtest
        writes: ``pred_dir_j`` a variance, ``real_dir_j`` a squared return drawn
        with that variance (times four for direction 2).
        """
        rng = np.random.RandomState(21)
        dates = DATES[:self.N_STEPS]
        pred = np.array([4e-4, 1e-4, 2.5e-5])
        realized_scale = np.array([1.0, 4.0, 1.0])
        columns = {}
        for j in range(self.K):
            columns[f"pred_dir_{j + 1}"] = pred[j]
            columns[f"real_dir_{j + 1}"] = (
                rng.randn(self.N_STEPS) * np.sqrt(pred[j] * realized_scale[j])) ** 2
        columns["pred_spec"] = 1e-4
        columns["real_spec"] = (rng.randn(self.N_STEPS) * np.sqrt(1e-4)) ** 2
        columns["real_cross"] = rng.randn(self.N_STEPS) * 1e-5
        return pd.DataFrame(columns, index=dates)

    def test_it_identifies_the_under_forecast_direction(self, risk_diag):
        table = direction_bias(risk_diag)
        assert list(table.index) == ["Direction 1", "Direction 2", "Direction 3",
                                     "Specific", "Cross"]
        assert table.loc["Direction 2", "Bias"] == pytest.approx(2.0, abs=0.2)
        for label in ("Direction 1", "Direction 3", "Specific"):
            assert table.loc[label, "Bias"] == pytest.approx(1.0, abs=0.2)
        # The whole gap is direction 2's, so it takes essentially all the share.
        assert table["Gap Share"].sum() == pytest.approx(1.0)
        assert table.loc["Direction 2", "Gap Share"] > 0.8
        assert table["Gap Share"].idxmax() == "Direction 2"

    def test_the_cross_term_has_no_prediction_and_no_bias(self, risk_diag):
        table = direction_bias(risk_diag)
        assert table.loc["Cross", "Pred"] == 0.0
        assert np.isnan(table.loc["Cross", "Bias"])
        assert table.loc["Cross", "Gap"] == pytest.approx(
            risk_diag["real_cross"].mean())

    def test_a_direction_absent_on_some_steps_is_averaged_over_the_rest(self, risk_diag):
        """Under ``rank: mp`` the active rank varies, so columns carry NaNs."""
        partial = risk_diag.copy()
        partial.loc[partial.index[:50], ["pred_dir_3", "real_dir_3"]] = np.nan
        table = direction_bias(partial)
        assert table.loc["Direction 3", "n"] == self.N_STEPS - 50
        assert table.loc["Direction 1", "n"] == self.N_STEPS

    def test_no_direction_columns_gives_an_empty_frame(self):
        assert direction_bias(pd.DataFrame({"pred_var_port": [1e-4]},
                                           index=DATES[:1])).empty
        assert not has_directions(pd.DataFrame({"pred_var_port": [1e-4]},
                                               index=DATES[:1]))

    def test_the_summary_line_names_the_worst_direction_first(self, risk_diag):
        line = direction_summary(direction_bias(risk_diag))
        assert line.startswith("Direction 2")
        assert "Specific" in line and "Cross" in line

    def test_an_empty_table_summarises_to_an_empty_string(self):
        assert direction_summary(pd.DataFrame()) == ""


# ---------------------------------------------------------------------------
# The per-stock decile instrument (scripts/stock_bias_deciles.py)
# ---------------------------------------------------------------------------

class TestStockBiasDeciles:
    """The decile table, on a panel whose answer is known by construction.

    Every name's predicted D is right except in the lowest decile, where it is
    four times too small — so the realised residual variance is four times the
    prediction and the bias, a *volatility* ratio, must come out at 2.
    """
    N_STEPS = 40
    N_STOCKS = 50

    @pytest.fixture
    def records(self):
        rng = np.random.default_rng(17)
        n = self.N_STEPS * self.N_STOCKS
        step = np.repeat(np.arange(self.N_STEPS), self.N_STOCKS)
        # A spread of predicted D wide enough that the deciles are unambiguous.
        pred_D = np.tile(np.linspace(1e-4, 5e-4, self.N_STOCKS), self.N_STEPS)
        pred_fac = np.full(n, 2e-4)

        truth = pred_D.copy()
        lowest = np.tile(np.arange(self.N_STOCKS) < self.N_STOCKS // 10, self.N_STEPS)
        truth[lowest] *= 4.0            # the model under-forecasts these by 2x in vol

        frame = pd.DataFrame({
            "step": step, "date": pd.Timestamp("2020-01-03"),
            "ticker": np.tile([f"T{i}" for i in range(self.N_STOCKS)], self.N_STEPS),
            "w": np.where(lowest, 0.02, 0.0), "held": lowest,
            "pred_D": pred_D, "pred_fac": pred_fac, "pred_tot": pred_D + pred_fac,
            "rv1_res": truth, "rvH_res": truth,
            "rv1_fac": pred_fac, "rvH_fac": pred_fac,
            "rv1_tot": truth + pred_fac, "rvH_tot": truth + pred_fac,
            "weeks": 8,
        })
        return add_deciles(frame)

    def test_deciles_are_within_step_and_equal_sized(self, records):
        assert set(records["decile"]) == set(range(1, 11))
        assert (records.groupby(["step", "decile"]).size() == 5).all()

    def test_the_under_forecast_decile_is_detected(self, records):
        table = decile_table(records)
        assert table.loc[1, "D bias 8w"] == pytest.approx(2.0)
        assert table.loc[1, "D bias 1w"] == pytest.approx(2.0)
        # Every other decile is exactly calibrated.
        assert table.loc[2:10, "D bias 8w"].values == pytest.approx(1.0)

    def test_the_factor_block_is_unaffected_and_sigma_is_diluted(self, records):
        table = decile_table(records)
        assert table.loc[1, "factor bias 8w"] == pytest.approx(1.0)
        # diag(Sigma) mixes the bad D with a correct factor part, so its bias
        # sits between 1 and the D bias of 2.
        assert 1.0 < table.loc[1, "Sigma bias 8w"] < 2.0

    def test_the_pooled_row_averages_every_decile(self, records):
        table = decile_table(records)
        pooled = table.loc[0]
        assert pooled["n"] == len(records)
        assert pooled["weight %"] == pytest.approx(100.0)
        assert 1.0 < pooled["D bias 8w"] < 2.0

    def test_the_held_group_is_the_one_the_optimizer_picked(self, records):
        both = tables(records)
        held = both.loc["held by the strategy"]
        # The synthetic strategy holds exactly the mis-forecast decile.
        assert held.loc[0, "D bias 8w"] == pytest.approx(2.0)
        assert both.loc["all active names"].loc[0, "D bias 8w"] < 2.0

    def test_bias_ignores_a_nonpositive_prediction(self):
        assert bias([4.0, 1.0], [1.0, 0.0]) == pytest.approx(2.0)
        assert np.isnan(bias([1.0], [0.0]))
