"""Tests for the alpha-signal diagnostics.

Every case has an answer known by construction rather than a golden number:

* a synthetic panel where ``mu`` is a true signal plus noise, so the
  information coefficient must come out at the correlation the noise level
  implies, and must fall to zero when the signal is replaced by noise;
* a factor that is a known AR(1), forecast by its own one-step-ahead
  conditional mean, so the factor-forecast correlation must be positive,
  significant and near the theoretical value, and must vanish for a forecast
  that is independent of the factor;
* an unconstrained mean-variance book, where ``w ∝ mu / sigma^2`` and the
  transfer coefficient is therefore exactly 1 — and the same book with the
  signal shuffled, where it is not;
* the files the walk-forward loop writes, read back and scored end to end.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.alpha_diagnostics import (
    alpha_metrics_table,
    block_bootstrap_se,
    by_group,
    by_horizon,
    calendar_masks,
    correlation,
    factor_accuracy,
    factor_names,
    forecast_and_realized,
    forward_returns,
    grinold_kahn,
    group_masks,
    headline,
    ic_series,
    ic_summary,
    load_signals,
    mincer_zarnowitz,
    multiple_comparison_bar,
    newey_west_se,
    premium_accuracy,
    raw_weight_correlation,
    rows_per_block,
    sign_hit_rate,
    tc_series,
    vix_bucket_masks,
    vix_ratio,
    window_halves,
    window_masks,
)
from pipeline.backtest import ALPHA_HORIZON_WEEKS, run_walk_forward
from tests.conftest import SHORT_PANEL, price_panel
from pipeline.estimation import build_covariance_estimator
from pipeline.returns import build_return_estimator
from pipeline.specs.schema import (
    BacktestSpec, ConstraintsSpec, CovarianceSpec, IdiosyncraticSpec,
)

N_NAMES = 60
N_STEPS = 260
DATES = pd.date_range("2015-01-02", periods=N_STEPS, freq="W-FRI")
TICKERS = [f"T{i:02d}" for i in range(N_NAMES)]


# ---------------------------------------------------------------------------
# A synthetic panel: mu = signal + noise, returns = signal + noise
# ---------------------------------------------------------------------------

def signal_panel(signal_weight: float, seed: int = 0):
    """``(mu, realized)`` where mu sees the truth with weight ``signal_weight``.

    Each week a true cross-sectional signal ``s`` is drawn, the realized return
    is ``s`` plus idiosyncratic noise, and mu is ``s`` plus its own independent
    noise scaled so that ``signal_weight = 1`` is a perfect forecast of ``s``
    and ``signal_weight = 0`` is pure noise. The IC is then a known function of
    the two noise levels, and — more useful for a test — is monotone in
    ``signal_weight`` and zero at zero.
    """
    rng = np.random.RandomState(seed)
    truth = rng.randn(N_STEPS, N_NAMES)
    realized = 0.02 * (truth + rng.randn(N_STEPS, N_NAMES))
    mu = signal_weight * truth + (1 - signal_weight) * rng.randn(N_STEPS, N_NAMES)
    return (pd.DataFrame(mu, index=DATES, columns=TICKERS),
            pd.DataFrame(realized, index=DATES, columns=TICKERS))


class TestInformationCoefficient:
    def test_perfect_signal_scores_the_noise_ceiling(self):
        """mu = the truth: the IC is the correlation the return noise allows.

        The realized return is ``truth + noise`` with equal variances, so the
        best any forecast of ``truth`` can do is ``corr = 1/sqrt(2) ≈ 0.71`` in
        Pearson terms. Spearman on normal data is slightly below it.
        """
        mu, realized = signal_panel(1.0)
        ic = ic_series(mu, realized, method="pearson")
        assert ic.mean() == pytest.approx(1 / np.sqrt(2), abs=0.03)
        assert ic_summary(ic)["t-stat"] > 10

    def test_pure_noise_scores_zero(self):
        mu, realized = signal_panel(0.0)
        summary = ic_summary(ic_series(mu, realized))
        assert summary["IC"] == pytest.approx(0.0, abs=0.02)
        assert abs(summary["t-stat"]) < 2
        assert summary["Hit %"] == pytest.approx(50, abs=12)

    def test_ic_is_monotone_in_the_signal_weight(self):
        ics = [ic_summary(ic_series(*signal_panel(w)))["IC"]
               for w in (0.0, 0.25, 0.5, 1.0)]
        assert ics == sorted(ics)

    def test_icir_and_t_stat_agree_in_sign(self):
        summary = ic_summary(ic_series(*signal_panel(0.5)))
        assert summary["ICIR"] > 0 and summary["t-stat"] > 2
        assert summary["n"] == N_STEPS

    def test_inactive_names_are_dropped_not_zeroed(self):
        """A NaN in mu is a name that was not held, not a forecast of zero."""
        mu, realized = signal_panel(1.0)
        masked = mu.copy()
        masked.iloc[:, :30] = np.nan
        assert ic_series(masked, realized).notna().all()
        # The 30 live names still carry the signal, so the IC survives.
        assert ic_series(masked, realized).mean() > 0.4


class TestNeweyWest:
    def test_matches_the_plain_se_at_zero_lags(self):
        rng = np.random.RandomState(1)
        x = rng.randn(500)
        assert newey_west_se(x, lags=0) == pytest.approx(x.std() / np.sqrt(500), rel=1e-6)

    def test_is_larger_under_positive_autocorrelation(self):
        """An AR(1) with rho > 0 has a larger long-run variance than its sample one."""
        rng = np.random.RandomState(2)
        x = np.zeros(2000)
        for t in range(1, 2000):
            x[t] = 0.7 * x[t - 1] + rng.randn()
        assert newey_west_se(x, lags=4) > newey_west_se(x, lags=0) * 1.5


# ---------------------------------------------------------------------------
# Factor-forecast accuracy on a known AR(1)
# ---------------------------------------------------------------------------

def ar1_forecast_frame(rho: float, n_factors: int = 3, seed: int = 3,
                       shuffle: bool = False) -> pd.DataFrame:
    """A ``factor_forecast.parquet`` for factors that really are AR(1).

    Factor k follows ``f_t = rho f_{t-1} + e_t``; the forecast stored at date t
    is the true conditional mean ``rho * f_t``, and the realized weeks after it
    are the factor's own path. So the h=1 correlation between forecast and
    realization is exactly ``corr(rho f_t, f_{t+1}) = rho`` in population, and
    a test can check against ``rho`` rather than a recorded number.

    With ``shuffle`` the forecast column is permuted, which destroys the
    relationship while leaving every marginal distribution alone — the null the
    bootstrap standard error has to be able to see.
    """
    rng = np.random.RandomState(seed)
    path = np.zeros((N_STEPS + ALPHA_HORIZON_WEEKS + 1, n_factors))
    for t in range(1, len(path)):
        path[t] = rho * path[t - 1] + rng.randn(n_factors) * 0.02

    names = [f"PC{k+1}" for k in range(n_factors)]
    columns = {}
    forecast = rho * path[:N_STEPS]
    if shuffle:
        forecast = forecast[rng.permutation(N_STEPS)]
    for k, name in enumerate(names):
        columns[f"f_hat_{name}"] = forecast[:, k]
        for h in range(1, ALPHA_HORIZON_WEEKS + 1):
            columns[f"f_real_w{h}_{name}"] = path[h:N_STEPS + h, k]
    frame = pd.DataFrame(columns, index=DATES)
    frame.index.name = "date"
    return frame


class TestFactorAccuracy:
    def test_recovers_the_ar1_coefficient(self):
        frame = ar1_forecast_frame(rho=0.5)
        table = factor_accuracy(frame, horizon=1, n_boot=200)

        assert list(table.index) == ["PC1", "PC2", "PC3", "Pooled"]
        for factor in ("PC1", "PC2", "PC3", "Pooled"):
            assert table.loc[factor, "Corr"] == pytest.approx(0.5, abs=0.12)
        for factor in ("PC1", "PC2", "PC3"):
            # The forecast is the conditional mean, so realized-on-forecast has
            # slope 1: it is neither too timid nor too bold.
            assert table.loc[factor, "MZ Slope"] == pytest.approx(1.0, abs=0.3)
        # Standardising before pooling leaves the pooled slope with nothing to
        # say, and it is reported as NaN rather than as a copy of Corr.
        assert np.isnan(table.loc["Pooled", "MZ Slope"])
        assert (table["Hit"] > 0.6).all()
        # Three factors on every one of the rows, pooled into one sample.
        assert list(table["n"]) == [N_STEPS] * 3 + [3 * N_STEPS]

    def test_bootstrap_se_separates_signal_from_noise(self):
        """The AR(1) correlation is many SEs from zero; the shuffled one is not."""
        real = factor_accuracy(ar1_forecast_frame(0.5), horizon=1, n_boot=300)
        null = factor_accuracy(ar1_forecast_frame(0.5, shuffle=True),
                               horizon=1, n_boot=300)
        assert real.loc["Pooled", "Corr"] / real.loc["Pooled", "Corr SE"] > 4
        assert abs(null.loc["Pooled", "Corr"]) < 3 * null.loc["Pooled", "Corr SE"]

    def test_horizon_sums_the_stored_weeks(self):
        frame = ar1_forecast_frame(rho=0.5)
        _, realized_1 = forecast_and_realized(frame, horizon=1)
        _, realized_3 = forecast_and_realized(frame, horizon=3)
        expected = sum(frame[f"f_real_w{h}_PC1"] for h in (1, 2, 3))
        pd.testing.assert_series_equal(realized_3["PC1"], expected, check_names=False)
        assert not realized_1["PC1"].equals(realized_3["PC1"])

    def test_a_persistent_factor_decays_more_slowly(self):
        """A more persistent factor keeps its forecast correlation for longer.

        At rho = 0.9 the cumulative return over eight weeks still carries the
        forecast; at rho = 0.2 it is swamped by the seven weeks that were not
        forecast at all.
        """
        def pooled(rho, horizon):
            return factor_accuracy(ar1_forecast_frame(rho), horizon=horizon,
                                   n_boot=0).loc["Pooled", "Corr"]

        assert pooled(0.9, 8) > pooled(0.2, 8)

    def test_factor_names_come_off_the_columns(self):
        assert factor_names(ar1_forecast_frame(0.5)) == ["PC1", "PC2", "PC3"]

    def test_rows_subset_restricts_the_sample(self):
        frame = ar1_forecast_frame(rho=0.5)
        half = frame.index[:100]
        assert factor_accuracy(frame, n_boot=0, rows=half).loc["PC1", "n"] == 100


# ---------------------------------------------------------------------------
# Premium accuracy: the same forecast read as a level rather than as timing
# ---------------------------------------------------------------------------

PREMIA = [0.004, 0.002, -0.003, 0.001]


def premium_forecast_frame(premia=PREMIA, forecast=None, sd: float = 0.02,
                           seed: int = 11) -> pd.DataFrame:
    """A ``factor_forecast.parquet`` for factors that are a constant premium plus noise.

    Factor k really does earn ``premia[k]`` a week, and the stored forecast is a
    *constant* — which is what a shrunk long-run premium looks like in this
    file. So ``Realized`` must come back at ``premia`` up to the standard error
    of a mean, and the cross-factor correlation between the forecast levels and
    the realized levels must be near 1 when ``forecast`` is the truth.

    ``forecast`` overrides what is stored (the truth by default), which is how
    a wrong ranking and an excluded factor are set up below.
    """
    rng = np.random.RandomState(seed)
    K = len(premia)
    names = [f"style{k}" for k in range(K)]
    path = (np.asarray(premia, dtype=float)[None, :]
            + rng.randn(N_STEPS + ALPHA_HORIZON_WEEKS + 1, K) * sd)
    stored = np.asarray(premia if forecast is None else forecast, dtype=float)

    columns = {}
    for k, name in enumerate(names):
        columns[f"f_hat_{name}"] = np.full(N_STEPS, stored[k])
        for h in range(1, ALPHA_HORIZON_WEEKS + 1):
            columns[f"f_real_w{h}_{name}"] = path[h:N_STEPS + h, k]
    frame = pd.DataFrame(columns, index=DATES)
    frame.index.name = "date"
    return frame


class TestPremiumAccuracy:
    def test_recovers_the_planted_premia(self):
        table = premium_accuracy(premium_forecast_frame(), horizon=1, n_boot=200)

        assert list(table.index) == ["style0", "style1", "style2", "style3", "Pooled"]
        for k, name in enumerate(["style0", "style1", "style2", "style3"]):
            assert table.loc[name, "Forecast"] == pytest.approx(PREMIA[k])
            # Up to four standard errors of a mean of 260 weekly draws.
            assert table.loc[name, "Realized"] == pytest.approx(
                PREMIA[k], abs=4 * 0.02 / np.sqrt(N_STEPS))
            assert table.loc[name, "Sign"] == 1.0
            assert table.loc[name, "n"] == N_STEPS
        # The biggest premium is the one that clears a t of 2 on its own.
        assert table.loc["style0", "NW t"] > 2
        assert table.loc["style2", "NW t"] < -2

        assert table.loc["Pooled", "Cross-factor Corr"] > 0.9
        assert table.loc["Pooled", "Corr SE"] > 0
        assert table.loc["Pooled", "Timing IR"] > 1.0
        assert table.loc["Pooled", "Timing t"] > 2

    def test_a_reversed_ranking_is_seen_as_one(self):
        table = premium_accuracy(
            premium_forecast_frame(forecast=[-p for p in PREMIA]),
            horizon=1, n_boot=0)
        assert table.loc["Pooled", "Cross-factor Corr"] < -0.9
        assert table.loc["Pooled", "Timing IR"] < 0
        assert (table.loc[["style0", "style1", "style2", "style3"], "Sign"] == 0).all()

    def test_an_excluded_factor_is_not_scored_and_not_pooled(self):
        """A forecast of exactly zero is an exclusion, not a prediction."""
        truth = premium_accuracy(premium_forecast_frame(), horizon=1, n_boot=0)
        excluded = premium_accuracy(
            premium_forecast_frame(forecast=[0.004, 0.002, -0.003, 0.0]),
            horizon=1, n_boot=0)

        assert excluded.loc["style3", "Forecast"] == 0.0
        assert np.isnan(excluded.loc["style3", "Sign"])
        assert excluded.loc["style3", "Realized"] == truth.loc["style3", "Realized"]
        # Its (correct) exclusion neither helps nor hurts the pooled ranking.
        assert excluded.loc["Pooled", "Cross-factor Corr"] != \
            truth.loc["Pooled", "Cross-factor Corr"]

    def test_realized_is_a_weekly_rate_whatever_the_horizon(self):
        one = premium_accuracy(premium_forecast_frame(), horizon=1, n_boot=0)
        four = premium_accuracy(premium_forecast_frame(), horizon=4, n_boot=0)
        for name in ("style0", "style2"):
            assert four.loc[name, "Realized"] == pytest.approx(
                one.loc[name, "Realized"], abs=1e-3)
            assert four.loc[name, "Forecast"] == one.loc[name, "Forecast"]

    @pytest.mark.filterwarnings("ignore:Polyfit may be poorly conditioned")
    def test_the_timing_table_says_nothing_about_a_constant_forecast(self):
        """Why this table exists: ``factor_accuracy`` is 0/0 on a premium."""
        table = factor_accuracy(premium_forecast_frame(), horizon=1, n_boot=0)
        # A constant forecast has no variance to correlate with anything: the
        # answer is NaN, or floating-point dust where it is not.
        corr = table.loc[["style0", "style1", "style2", "style3"], "Corr"]
        assert (corr.isna() | (corr.abs() < 1e-12)).all()

    def test_rows_subset_restricts_the_sample(self):
        frame = premium_forecast_frame()
        half = frame.index[:100]
        assert premium_accuracy(frame, n_boot=0, rows=half).loc["style0", "n"] == 100

    def test_an_empty_sample_is_an_empty_table(self):
        frame = premium_forecast_frame()
        assert premium_accuracy(frame, n_boot=0, rows=frame.index[:0]).empty


# ---------------------------------------------------------------------------
# Transfer coefficient
# ---------------------------------------------------------------------------

class TestTransferCoefficient:
    @pytest.fixture
    def book(self):
        """mu, sigma and the unconstrained mean-variance weights ``mu / sigma^2``."""
        rng = np.random.RandomState(4)
        mu = pd.DataFrame(rng.randn(40, N_NAMES) * 0.01, index=DATES[:40],
                          columns=TICKERS)
        sigma = pd.DataFrame(0.01 + rng.rand(40, N_NAMES) * 0.04,
                             index=DATES[:40], columns=TICKERS)
        weights = mu / sigma ** 2
        weights = weights.div(weights.abs().sum(axis=1), axis=0)
        return mu, sigma, weights

    def test_unconstrained_book_transfers_everything(self, book):
        """``w ∝ mu / sigma^2`` is the definition's own optimum: TC is exactly 1."""
        tc = tc_series(*book)
        assert len(tc) == 40
        assert tc.min() == pytest.approx(1.0, abs=1e-9)

    def test_scaling_the_book_changes_nothing(self, book):
        """TC is a correlation, so a leveraged copy of the same book scores the same."""
        mu, sigma, weights = book
        pd.testing.assert_series_equal(tc_series(mu, sigma, weights),
                                       tc_series(mu, sigma, weights * 3.7))

    def test_shifting_the_book_is_not_free(self, book):
        """``w sigma`` is not shift-invariant in ``w``, because sigma varies.

        Which is why the docstring says these are total weights and means it:
        scoring against some other benchmark is a different measurement, not
        the same one in different clothes.
        """
        mu, sigma, weights = book
        assert tc_series(mu, sigma, weights + 0.05).mean() < 0.9

    def test_a_shuffled_book_transfers_nothing(self, book):
        mu, sigma, weights = book
        rng = np.random.RandomState(5)
        shuffled = weights.apply(lambda row: row.sample(frac=1, random_state=
                                                        rng.randint(1 << 30)).values,
                                 axis=1, result_type="broadcast")
        assert abs(tc_series(mu, sigma, shuffled).mean()) < 0.25

    def test_equal_weight_scores_far_below_one(self, book):
        """A book that ignores mu does not score zero — it scores ``corr(mu/sigma, sigma)``.

        Not structurally zero, and worth knowing before a small positive TC is
        read as "some signal got through". What it is reliably far from is 1.
        """
        mu, sigma, weights = book
        flat = pd.DataFrame(1.0 / N_NAMES, index=weights.index, columns=weights.columns)
        assert abs(tc_series(mu, sigma, flat).mean()) < 0.3

    def test_raw_correlation_is_the_unscaled_cousin(self, book):
        """Without the risk scaling the same book scores below 1: sigma varies."""
        mu, sigma, weights = book
        assert raw_weight_correlation(mu, weights).mean() < 0.99


# ---------------------------------------------------------------------------
# The fundamental law
# ---------------------------------------------------------------------------

class TestGrinoldKahn:
    def test_two_breadth_rows_and_the_identity(self):
        table = grinold_kahn(ic=0.02, tc=0.4, n_names=500, n_factors=10,
                             rebalance_freq=2, realized_ir=0.5)
        assert list(table.index) == ["Breadth = active names",
                                     "Breadth = alpha factors"]
        names, factors = table.loc["Breadth = active names"], table.loc["Breadth = alpha factors"]
        assert names["BR"] == 500 * 26
        assert factors["BR"] == 10 * 26
        assert names["Predicted IR"] == pytest.approx(0.02 * np.sqrt(500 * 26) * 0.4)
        # Counting names rather than factors inflates sqrt(BR) by sqrt(N / K).
        assert (names["sqrt(BR)"] / factors["sqrt(BR)"]
                == pytest.approx(np.sqrt(50), rel=1e-9))
        assert names["Realized IR"] == 0.5

    def test_zero_tc_predicts_nothing(self):
        table = grinold_kahn(0.02, 0.0, 500, 10, 2, 0.5)
        assert (table["Predicted IR"] == 0).all()
        assert table["Realized / Predicted"].isna().all()


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------

class TestGrouping:
    def test_vix_ratio_is_one_at_the_median(self):
        weekly = pd.date_range("2015-01-02", periods=200, freq="W-FRI")
        vix = pd.Series(20.0, index=pd.date_range("2015-01-01", periods=1400, freq="D"))
        ratio = vix_ratio(weekly[104:], weekly, vix)
        assert ratio.dropna().round(9).eq(1.0).all()

    def test_buckets_are_quintiles_plus_an_overlapping_decile(self):
        ratio = pd.Series(np.linspace(0.5, 2.0, 100), index=DATES[:100])
        masks = vix_bucket_masks(ratio)
        assert list(masks) == ["Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)",
                               "Top decile"]
        for name in ("Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)"):
            assert masks[name].sum() == pytest.approx(20, abs=1)
        assert masks["Top decile"].sum() == pytest.approx(10, abs=1)
        # The decile is a subset of the top quintile, not a sixth slice.
        assert (masks["Top decile"] & masks["Q5 (stress)"]).sum() == masks["Top decile"].sum()

    def test_quintiles_partition_the_sample(self):
        ratio = pd.Series(np.linspace(0.5, 2.0, 100), index=DATES[:100])
        masks = vix_bucket_masks(ratio)
        quintiles = sum(masks[name].astype(int) for name in
                        ("Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)"))
        assert quintiles.eq(1).all()

    def test_calendar_and_window_cuts(self):
        masks = calendar_masks(DATES)
        assert (masks["pre-2020"] | masks["2020+"]).all()
        assert not (masks["pre-2020"] & masks["2020+"]).any()

        assert window_masks(DATES, None) == {}
        windows = window_masks(DATES, "2018-01-01")
        assert not (windows["selection"] & windows["holdout"]).any()
        # At h = 1 only the last selection date is purged: its one-week label
        # is the first holdout week.
        assert windows["selection"].sum() + windows["holdout"].sum() == len(DATES) - 1

    def test_selection_labels_never_reach_the_holdout(self):
        """Purge a selection date whose h-week label ends inside the holdout."""
        dates = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
        realized = pd.DataFrame({"A": [0., 0., 0., .5, .5, .5]}, index=dates)
        cut = dates[3]
        for horizon in (1, 2, 3):
            windows = window_masks(dates, cut, horizon)
            labels = forward_returns(realized, dates, horizon)
            kept = labels[windows["selection"].to_numpy()]
            # Every selection label is complete, and none contains a holdout week.
            assert kept.notna().all().all()
            assert (kept["A"] == 0.0).all(), (horizon, kept)
            assert windows["selection"].sum() == 3 - horizon
            # The holdout window is the plain date cut whatever the horizon.
            assert list(windows["holdout"]) == [False] * 3 + [True] * 3

    def test_selection_halves_carry_the_same_purge(self):
        halves = window_halves(DATES, "2018-01-01", horizon=4)
        selection = window_masks(DATES, "2018-01-01", horizon=4)["selection"]
        assert (halves["selection H1"] | halves["selection H2"]).equals(selection)
        last_kept = selection.index[selection.to_numpy()][-1]
        assert last_kept + pd.Timedelta(weeks=4) < pd.Timestamp("2018-01-01")

    def test_group_masks_omits_what_it_cannot_build(self):
        groups = group_masks(DATES, macro=None, weekly_index=None, holdout_start=None)
        assert list(groups) == ["Calendar"]

    def test_window_halves_split_the_selection_window_in_two(self):
        halves = window_halves(DATES, "2018-01-01")
        selection = window_masks(DATES, "2018-01-01")["selection"]

        assert set(halves) == {"selection H1", "selection H2"}
        # Disjoint, and together exactly the selection window — the holdout is
        # in neither, which is the whole point of not reusing the calendar cut.
        assert not (halves["selection H1"] & halves["selection H2"]).any()
        assert (halves["selection H1"] | halves["selection H2"]).equals(selection)
        # Split by count, so the two t-statistics rest on the same many rows.
        assert abs(int(halves["selection H1"].sum())
                   - int(halves["selection H2"].sum())) <= 1

    def test_window_halves_are_present_exactly_when_a_holdout_is(self):
        assert window_halves(DATES, None) == {}
        assert window_halves(DATES[:4], "2018-01-01") == {}   # too few to split

        with_holdout = group_masks(DATES, holdout_start="2018-01-01")
        assert "Window halves" in with_holdout
        assert "Window halves" not in group_masks(DATES, holdout_start=None)


class TestBlockBootstrap:
    def test_block_length_follows_the_index_spacing(self):
        weekly = pd.date_range("2015-01-02", periods=50, freq="W-FRI")
        assert rows_per_block(weekly, block_weeks=8) == 8
        assert rows_per_block(weekly[::2], block_weeks=8) == 4

    def test_se_shrinks_with_the_sample(self):
        rng = np.random.RandomState(6)
        big = rng.randn(2000)

        def mean_of(rows):
            return pd.Series({"mean": float(big[rows].mean())})

        wide = block_bootstrap_se(mean_of, 100, 4, n_boot=200)["mean"]
        narrow = block_bootstrap_se(mean_of, 2000, 4, n_boot=200)["mean"]
        assert narrow < wide


class TestSmallStatistics:
    def test_sign_hit_rate_ignores_zero_forecasts(self):
        forecast = np.array([1.0, -1.0, 0.0, 0.0, 1.0])
        realized = np.array([1.0, 1.0, 1.0, -1.0, 1.0])
        # Two of the three non-zero forecasts are right.
        assert sign_hit_rate(forecast, realized) == pytest.approx(2 / 3)

    def test_mincer_zarnowitz_recovers_a_planted_line(self):
        rng = np.random.RandomState(8)
        forecast = rng.randn(500)
        realized = 0.3 + 2.0 * forecast + rng.randn(500) * 0.01
        slope, intercept, r2 = mincer_zarnowitz(forecast, realized)
        assert slope == pytest.approx(2.0, abs=0.01)
        assert intercept == pytest.approx(0.3, abs=0.01)
        assert r2 > 0.99

    def test_correlation_is_nan_on_a_constant(self):
        assert np.isnan(correlation(np.ones(20), np.arange(20.0)))


# ---------------------------------------------------------------------------
# End to end: the files the backtest writes, read back and scored
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def backtest_output(tmp_path_factory):
    """A real (tiny) walk-forward run with a factor-forecasting estimator."""
    rng = np.random.RandomState(0)
    n_weeks, n_tickers = 200, 40
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    weekly_idx = pd.date_range("2016-01-01", periods=n_weeks, freq="W-FRI")
    daily_idx = pd.date_range("2016-01-01", periods=n_weeks * 5, freq="B")

    beta = rng.randn(n_tickers, 3) * 0.8
    weekly = pd.DataFrame(rng.randn(n_weeks, 3) * 0.02 @ beta.T
                          + rng.randn(n_weeks, n_tickers) * 0.01,
                          index=weekly_idx, columns=tickers)
    daily = pd.DataFrame(rng.randn(len(daily_idx), 3) * 0.009 @ beta.T
                         + rng.randn(len(daily_idx), n_tickers) * 0.005,
                         index=daily_idx, columns=tickers)
    macro = pd.DataFrame(
        {"vix": 15 + 5 * np.abs(np.cumsum(rng.randn(len(daily_idx)) * 0.05))},
        index=daily_idx)
    data = {"universe": pd.Index(tickers), "weekly_ret": weekly, "daily_ret": daily,
            "prices": price_panel(daily), "macro": macro, "hist_constituents": None}

    cov = build_covariance_estimator(
        CovarianceSpec(method="pca", idiosyncratic=IdiosyncraticSpec(method="sample")))
    bt = BacktestSpec(window_weeks=52, rebalance_freq=4, risk_aversion=5.0,
                      constraints=ConstraintsSpec(max_position=0.10),
                      eligibility=SHORT_PANEL)
    out = tmp_path_factory.mktemp("alpha")
    run_walk_forward(bt, data, out, cov,
                     build_return_estimator("macro_kalman", {
                         "burn_in": 10, "frequency": "weekly", "macro_cols": ["vix"]}),
                     warmup_weeks=0, suppress_dpp_warning=True,
                     label="MK", verbose=False)
    return out / "backtest", data


class TestEndToEnd:
    def test_the_three_files_are_written_and_read_back(self, backtest_output):
        bt_dir, data = backtest_output
        signals = load_signals(bt_dir)
        assert set(signals) == {"mu", "sigma", "weights", "factor_forecast"}
        assert all(frame is not None for frame in signals.values())

        mu, sigma = signals["mu"], signals["sigma"]
        assert mu.shape == sigma.shape == signals["weights"].shape
        assert list(mu.columns) == list(data["universe"])
        assert (sigma.stack() > 0).all()

    def test_factor_forecast_carries_every_horizon(self, backtest_output):
        bt_dir, _ = backtest_output
        frame = load_signals(bt_dir)["factor_forecast"]
        names = factor_names(frame)
        assert len(names) == 5      # the PCA model's default K
        for h in range(1, ALPHA_HORIZON_WEEKS + 1):
            assert all(f"f_real_w{h}_{name}" in frame.columns for name in names)
        # The last rows have no eight-week future and say so.
        assert frame[f"f_real_w{ALPHA_HORIZON_WEEKS}_{names[0]}"].tail(1).isna().all()
        assert frame[f"f_hat_{names[0]}"].notna().all()

    def test_mu_is_nan_where_a_name_was_not_active(self, backtest_output):
        """All 40 names are always active here, so nothing should be missing."""
        bt_dir, _ = backtest_output
        assert load_signals(bt_dir)["mu"].notna().all().all()

    def test_the_tables_come_out_shaped_right(self, backtest_output):
        bt_dir, data = backtest_output
        signals = load_signals(bt_dir)
        weekly = data["weekly_ret"]

        summary = headline(signals, weekly, rebalance_freq=4)
        assert summary["Horizon"] == 4
        assert summary["K"] == 5
        assert 0 < summary["Breadth"] <= 40
        assert -1 <= summary["TC"] <= 1

        horizons = by_horizon(signals, weekly)
        assert list(horizons.index) == list(range(1, ALPHA_HORIZON_WEEKS + 1))
        assert {"Factor Corr", "IC", "t-stat"} <= set(horizons.columns)

        groups = group_masks(signals["mu"].index, macro=data["macro"],
                             weekly_index=weekly.index, holdout_start="2018-01-01",
                             horizon=4)
        table = by_group(signals, weekly, groups, horizon=4)
        assert set(table["Dimension"]) == {"VIX", "Calendar", "Window",
                                           "Window halves"}
        assert {"selection", "holdout"} <= set(table.index)

    def test_forward_returns_compound_and_run_out(self, backtest_output):
        bt_dir, data = backtest_output
        dates = load_signals(bt_dir)["mu"].index
        weekly = data["weekly_ret"]

        one = forward_returns(weekly, dates, 1)
        two = forward_returns(weekly, dates, 2)
        first = dates[0]
        after = weekly.loc[weekly.index > first]
        assert one.loc[first].iloc[0] == pytest.approx(after.iloc[0, 0])
        assert two.loc[first].iloc[0] == pytest.approx(
            (1 + after.iloc[0, 0]) * (1 + after.iloc[1, 0]) - 1)
        # A date with no full horizon left in the sample gets a row of NaN
        # rather than a short window.
        last = forward_returns(weekly, [weekly.index[-1]], 2)
        assert last.isna().all().all()

    def test_alpha_metrics_table_skips_what_it_cannot_score(self, backtest_output, tmp_path):
        bt_dir, data = backtest_output
        table = alpha_metrics_table({"FK": bt_dir, "missing": tmp_path},
                                    data["weekly_ret"], {"FK": 4})
        assert list(table.index) == ["FK"]
        assert list(table.columns) == ["IC", "ICIR", "t-stat", "TC", "Factor Corr"]


# ---------------------------------------------------------------------------
# The multiple-comparison bar, and the standing test that uses it
# ---------------------------------------------------------------------------

class TestMultipleComparisonBar:
    def test_one_signal_is_the_ordinary_two_sided_bar(self):
        assert multiple_comparison_bar(1) == pytest.approx(1.959964, abs=1e-6)

    def test_nine_signals_is_bonferroni_at_0_05_over_9(self):
        # 0.05 / 9 two-sided -> 0.00278 in each tail -> t 2.773.
        assert multiple_comparison_bar(9) == pytest.approx(2.7729, abs=1e-4)

    def test_the_bar_rises_with_the_number_of_signals(self):
        bars = [multiple_comparison_bar(n) for n in (1, 2, 5, 9, 20)]
        assert bars == sorted(bars)

    def test_zero_signals_is_refused(self):
        with pytest.raises(ValueError):
            multiple_comparison_bar(0)


class TestStandingEval:
    """``scripts/standing_eval.score_new`` counts only what is dated after ``since``."""

    def _experiment(self, tmp_path):
        from scripts.standing_eval import rx
        label, floor = "HYP", "FLOOR"
        weeks = pd.date_range("2026-06-05", periods=20, freq="W-FRI")
        rebalances = weeks[::2]
        rng = np.random.default_rng(0)
        returns = pd.DataFrame(rng.normal(0.0, 0.02, (len(weeks), N_NAMES)),
                               index=weeks, columns=TICKERS)
        bt_dir = tmp_path / rx._label_to_dirname(label) / "backtest"
        bt_dir.mkdir(parents=True)
        pd.DataFrame(rng.normal(0.0, 1.0, (len(rebalances), N_NAMES)),
                     index=rebalances, columns=TICKERS).to_parquet(bt_dir / "mu.parquet")
        pd.DataFrame({label: 0.01, floor: 0.0}, index=weeks).to_parquet(
            tmp_path / "all_oos_returns.parquet")
        spy = pd.Series(0.005, index=weeks)
        block = {"hypothesis": label, "floor": floor}
        return block, returns, spy, rebalances, weeks

    def test_only_rebalances_on_or_after_since_are_scored(self, tmp_path):
        from scripts.standing_eval import score_new
        block, returns, spy, rebalances, weeks = self._experiment(tmp_path)
        since = rebalances[6]
        row = score_new(tmp_path, block, since, returns, spy)
        assert row["n_new_rebalances"] == 4
        # Weeks held on a new rebalance's weights: strictly after the first.
        held = int((weeks > since).sum())
        assert row["n_new_weeks"] == held
        assert row["active_vs_floor"] == pytest.approx(1.01 ** held - 1.0)
        assert row["active_vs_spy"] == pytest.approx(1.01 ** held - 1.005 ** held)

    def test_nothing_new_scores_nothing(self, tmp_path):
        from scripts.standing_eval import score_new
        block, returns, spy, _, weeks = self._experiment(tmp_path)
        row = score_new(tmp_path, block, weeks[-1] + pd.Timedelta(days=5),
                        returns, spy)
        assert row["n_new_rebalances"] == 0 and row["n_new_weeks"] == 0
        assert np.isnan(row["IC1"]) and np.isnan(row["active_vs_floor"])


class TestStandingTestHypotheses:
    """A ``standing_test`` block may register one hypothesis (scalar
    ``hypothesis``) or several (list ``hypotheses``); the readers must parse
    both shapes, and per-hypothesis ``frozen`` / ``n_signals`` must resolve
    correctly by name."""

    def test_hypotheses_list_is_read_when_present(self):
        from scripts.standing_eval import hypotheses_from_block
        block = {"hypotheses": ["A", "B"]}
        assert hypotheses_from_block(block) == ["A", "B"]

    def test_scalar_hypothesis_is_still_read(self):
        from scripts.standing_eval import hypotheses_from_block
        block = {"hypothesis": "A"}
        assert hypotheses_from_block(block) == ["A"]

    def test_frozen_is_keyed_by_hypothesis_in_the_list_shape(self):
        from scripts.standing_eval import frozen_for
        block = {"hypotheses": ["A", "B"],
                "frozen": {"A": {"selection": {"IC1": "x"}}, "B": {}}}
        assert frozen_for(block, "A") == {"selection": {"IC1": "x"}}
        assert frozen_for(block, "B") == {}

    def test_frozen_is_the_flat_window_dict_in_the_scalar_shape(self):
        from scripts.standing_eval import frozen_for
        block = {"hypothesis": "A", "frozen": {"selection": {"IC1": "x"}}}
        assert frozen_for(block, "A") == {"selection": {"IC1": "x"}}

    def test_n_signals_is_looked_up_per_hypothesis_in_the_mapping_shape(self):
        from scripts.standing_eval import n_signals_for
        block = {"hypotheses": ["A", "B"], "n_signals": {"A": 9, "B": 1}}
        assert n_signals_for(block, "A") == 9
        assert n_signals_for(block, "B") == 1

    def test_n_signals_scalar_applies_to_the_one_hypothesis(self):
        from scripts.standing_eval import n_signals_for
        block = {"hypothesis": "A", "n_signals": 9}
        assert n_signals_for(block, "A") == 9

    def test_n_signals_conservative_is_optional_and_per_hypothesis(self):
        from scripts.standing_eval import n_signals_conservative_for
        block = {"hypotheses": ["A", "B"], "n_signals": {"A": 9, "B": 1},
                "n_signals_conservative": {"B": 9}}
        assert n_signals_conservative_for(block, "A") is None
        assert n_signals_conservative_for(block, "B") == 9


class TestAppendLogMultiHypothesis:
    """One ``main()`` run over several hypotheses appends one row each, with
    its own bar, and a legacy CSV missing the newer columns is reindexed
    rather than left with a ragged column order."""

    def test_one_row_per_hypothesis_each_with_its_own_bar(self, tmp_path):
        from scripts.standing_eval import LOG_COLUMNS, append_log
        path = tmp_path / "standing_eval.csv"
        row_a = dict.fromkeys(LOG_COLUMNS)
        row_a.update(hypothesis="A", bar=2.77)
        append_log(path, row_a)
        row_b = dict.fromkeys(LOG_COLUMNS)
        row_b.update(hypothesis="B", bar=1.96)
        log = append_log(path, row_b)
        assert list(log["hypothesis"]) == ["A", "B"]
        assert list(log["bar"]) == [2.77, 1.96]

    def test_a_legacy_csv_without_the_new_columns_is_reindexed(self, tmp_path):
        from scripts.standing_eval import LOG_COLUMNS, append_log
        path = tmp_path / "standing_eval.csv"
        pd.DataFrame([{"date": "2026-09-23", "data_end": "2026-09-18",
                       "since": "2026-09-23", "n_new_rebalances": 0,
                       "n_new_weeks": 0, "IC1": np.nan, "t1": np.nan,
                       "IC2": np.nan, "t2": np.nan, "TimingIR": np.nan,
                       "active_vs_floor": np.nan,
                       "active_vs_spy": np.nan}]).to_csv(path, index=False)
        row = dict.fromkeys(LOG_COLUMNS)
        row.update(hypothesis="A", bar=1.96)
        log = append_log(path, row)
        assert list(log.columns) == LOG_COLUMNS
        assert pd.isna(log.loc[0, "hypothesis"])
        assert log.loc[1, "hypothesis"] == "A" and log.loc[1, "bar"] == 1.96
