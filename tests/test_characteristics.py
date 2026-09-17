"""Tests for the characteristic ("small Barra") exposures and factor model.

The exposure side (``pipeline/estimation/characteristics.py``) is checked
directly: shape, column names, the cross-sectional properties the styles are
built to have, and the short-history rule. The model side
(``CharacteristicFactorModel``) is checked on the algebra it promises: the
sector identification constraint, the weighted orthogonality of the residuals,
and the block structure it hands to the factor covariance.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.estimation.characteristics import (
    ALL_STYLES,
    UNKNOWN_SECTOR,
    exposure_panel,
    raw_styles,
    sector_dummies,
    winsorize_and_standardize,
)
from pipeline.estimation.factor_cov import SampleFactorCov
from pipeline.estimation.factor_models import CharacteristicFactorModel

N_TICKERS = 36
T_HISTORY = 200          # weeks of history in the panel
T_WINDOW = 60            # weeks in the training window
SECTORS = ["Energy", "Financials", "Health Care", "Industrials",
           "Information Technology", "Utilities"]


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

SHORT_WEEKS = 40         # history of a "short history" stock: >= 26, < 52


def _make_data(n_tickers=N_TICKERS, t_history=T_HISTORY, seed=3, n_short=0):
    """Weekly panel with sectors and a SPY benchmark.

    The first ``n_short`` stocks only have returns for the last ``SHORT_WEEKS``
    weeks, so at the start of the training window they have no history at all
    and at its end they have enough for volatility and reversal but not for
    beta and momentum.
    """
    rng = np.random.RandomState(seed)
    tickers = [f"TICK{i:03d}" for i in range(n_tickers)]
    weekly_idx = pd.date_range("2018-01-05", periods=t_history, freq="W-FRI")
    daily_idx = pd.date_range("2018-01-05", periods=t_history * 5, freq="B")

    spy = rng.randn(t_history) * 0.02
    betas = 0.6 + rng.rand(n_tickers)
    weekly = pd.DataFrame(np.outer(spy, betas) + rng.randn(t_history, n_tickers) * 0.02,
                          index=weekly_idx, columns=tickers)
    for ticker in tickers[:n_short]:
        weekly.loc[weekly_idx[:-SHORT_WEEKS], ticker] = np.nan

    daily = pd.DataFrame(rng.randn(len(daily_idx), n_tickers) * 0.01,
                         index=daily_idx, columns=tickers)
    return {
        "weekly_ret": weekly,
        "daily_ret": daily,
        "benchmark_weekly_ret": pd.DataFrame({"SPY": spy, "QQQ": spy * 1.1},
                                             index=weekly_idx),
        "benchmark_daily_ret": pd.DataFrame(rng.randn(len(daily_idx), 2) * 0.01,
                                            index=daily_idx, columns=["SPY", "QQQ"]),
        "constituents": pd.DataFrame({
            "ticker": tickers,
            "sector": [SECTORS[i % len(SECTORS)] for i in range(n_tickers)],
        }),
    }


@pytest.fixture(scope="module")
def data():
    return _make_data()


def _panel(data, styles=None, t_window=T_WINDOW):
    """``exposure_panel`` over the last ``t_window`` weeks of a data dict."""
    weekly = data["weekly_ret"]
    dates = weekly.index[-t_window:]
    universe = list(weekly.columns)
    return exposure_panel(
        weekly, data["benchmark_weekly_ret"]["SPY"], data["constituents"],
        universe, dates, styles=ALL_STYLES if styles is None else styles,
    )


# ---------------------------------------------------------------------------
# Sector dummies
# ---------------------------------------------------------------------------

class TestSectorDummies:
    def test_one_column_per_sector_present(self, data):
        universe = list(data["weekly_ret"].columns)
        names, D = sector_dummies(data["constituents"], universe)
        assert names == sorted(SECTORS)
        assert D.shape == (len(universe), len(SECTORS))
        # Exactly one sector per stock, and no empty column.
        assert np.all(D.sum(axis=1) == 1)
        assert np.all(D.sum(axis=0) > 0)

    def test_absent_sector_gets_no_column(self, data):
        """A sector with nobody in the window's universe would be an all-zero column."""
        universe = [t for t, s in zip(data["constituents"]["ticker"],
                                      data["constituents"]["sector"]) if s != "Utilities"]
        names, D = sector_dummies(data["constituents"], universe)
        assert "Utilities" not in names
        assert np.all(D.sum(axis=0) > 0)

    def test_missing_sector_becomes_unknown(self, data):
        universe = list(data["weekly_ret"].columns) + ["NOT_IN_INDEX"]
        names, D = sector_dummies(data["constituents"], universe)
        assert UNKNOWN_SECTOR in names
        assert D[-1, names.index(UNKNOWN_SECTOR)] == 1.0


# ---------------------------------------------------------------------------
# The exposure matrix
# ---------------------------------------------------------------------------

class TestExposurePanel:
    def test_shape_and_column_names(self, data):
        X, names, counts, vol = _panel(data)
        K_char = 1 + len(SECTORS) + len(ALL_STYLES)
        assert X.shape == (T_WINDOW, N_TICKERS, K_char)
        assert names == (["market"] + [f"sector_{s}" for s in sorted(SECTORS)]
                         + ALL_STYLES)
        assert counts.shape == (len(SECTORS),)
        assert counts.sum() == N_TICKERS
        assert vol.shape == (T_WINDOW, N_TICKERS)
        assert np.all(vol > 0)

    def test_market_and_sector_columns(self, data):
        X, names, _, _ = _panel(data)
        assert np.all(X[:, :, 0] == 1.0)
        n_sec = len(SECTORS)
        # The sector dummies are constant over the window and sum to the market.
        assert np.allclose(X[:, :, 1:1 + n_sec].sum(axis=2), 1.0)
        assert np.allclose(X[0, :, 1:1 + n_sec], X[-1, :, 1:1 + n_sec])

    def test_styles_are_standardized(self, data):
        X, names, _, _ = _panel(data)
        styles = X[:, :, 1 + len(SECTORS):]
        assert np.allclose(styles.mean(axis=1), 0.0, atol=1e-10)
        assert np.allclose(styles.std(axis=1), 1.0, atol=1e-10)

    def test_styles_orthogonal_to_sectors(self, data):
        X, names, _, _ = _panel(data)
        n_sec = len(SECTORS)
        sectors = X[:, :, 1:1 + n_sec]
        styles = X[:, :, 1 + n_sec:]
        for t in range(X.shape[0]):
            assert np.abs(sectors[t].T @ styles[t]).max() < 1e-8

    def test_styles_orthogonal_to_preceding_styles(self, data):
        X, _, _, _ = _panel(data)
        styles = X[:, :, 1 + len(SECTORS):]
        for t in range(X.shape[0]):
            gram = styles[t].T @ styles[t]
            np.fill_diagonal(gram, 0.0)
            assert np.abs(gram).max() < 1e-8

    def test_dropping_a_style_drops_its_column(self, data):
        X, names, _, _ = _panel(data, styles=["beta", "volatility"])
        assert names[-2:] == ["beta", "volatility"]
        assert X.shape[2] == 1 + len(SECTORS) + 2


# ---------------------------------------------------------------------------
# Short history
# ---------------------------------------------------------------------------

class TestShortHistory:
    def test_raw_styles_are_missing_and_standardize_to_zero(self):
        """Under 26 weeks: every style missing. 26 but under 52: beta/momentum only."""
        data = _make_data(n_short=3, seed=9)
        weekly = data["weekly_ret"]
        dates = weekly.index[-T_WINDOW:]
        raw = raw_styles(weekly, data["benchmark_weekly_ret"]["SPY"], dates,
                         ALL_STYLES)

        short = list(weekly.columns)[:3]        # no history at all at dates[0]
        for style in ALL_STYLES:
            assert raw[style].loc[dates[0], short].isna().all()
            # A standardized column puts a missing stock at the cross-sectional mean.
            x = winsorize_and_standardize(raw[style].loc[dates[0]].values)
            assert np.allclose(x[:3], 0.0)

        # 40 weeks in: volatility and reversal exist, beta and momentum do not.
        later = dates[-1]
        assert raw["volatility"].loc[later, short].notna().all()
        assert raw["reversal"].loc[later, short].notna().all()
        assert raw["beta"].loc[later, short].isna().all()
        assert raw["momentum"].loc[later, short].isna().all()

    def test_panel_is_finite_with_short_history(self):
        data = _make_data(n_short=3, seed=9)
        X, _, _, vol = _panel(data)
        assert np.all(np.isfinite(X))
        assert np.all(vol > 0)


class TestWinsorize:
    def test_outlier_is_clipped(self):
        x = np.concatenate([np.random.RandomState(0).randn(200), [6.0, -6.0]])
        out = winsorize_and_standardize(x)
        assert abs(out.mean()) < 1e-12
        assert abs(out.std() - 1.0) < 1e-12
        plain = (x - x.mean()) / x.std()
        assert plain.max() > 5.0        # a plain z-score leaves the outlier out there
        assert out.max() < 3.5          # winsorizing pulls it in

    def test_constant_column_is_zero(self):
        assert np.allclose(winsorize_and_standardize(np.ones(10)), 0.0)


# ---------------------------------------------------------------------------
# The factor model
# ---------------------------------------------------------------------------

def _fit(data, **kw):
    model = CharacteristicFactorModel(**kw)
    model.prepare(data)
    train_weekly = data["weekly_ret"].iloc[-T_WINDOW:]
    return model, model.fit(train_weekly), train_weekly


class TestCharacteristicFactorModel:
    def test_nominal_factor_count(self, data):
        model, fit, _ = _fit(data, n_factors=4)
        assert model.n_factors == 1 + len(SECTORS) + len(ALL_STYLES) + 4
        assert fit.K == model.n_factors
        assert fit.K_primary == fit.K

    def test_identification_constraint(self, data):
        """``sum_s n_s f_s = 0`` over the sector factor returns, every week."""
        _, fit, _ = _fit(data, n_factors=3)
        _, _, counts, _ = _panel(data)
        sector_cols = [n for n in fit.names if n.startswith("sector_")]
        f_sectors = fit.factor_returns[sector_cols].values      # (T, S)
        weighted_sum = f_sectors @ counts
        assert np.abs(weighted_sum).max() < 1e-8 * np.abs(f_sectors).max()

    def test_residuals_orthogonal_to_exposures_under_the_wls_weights(self, data):
        """``X_t' W_t e_t = 0`` with ``W_t = diag(1 / sigma_i)``."""
        _, fit, train_weekly = _fit(data, n_factors=0)
        X, _, _, vol = _panel(data)
        E = np.asarray(fit.residuals)
        scale = np.abs(train_weekly.values).max()
        for t in range(X.shape[0]):
            score = X[t].T @ (E[t] / vol[t])
            assert np.abs(score).max() < 1e-6 * scale / vol[t].min()

    def test_blocks_and_loadings(self, data):
        K_char = 1 + len(SECTORS) + len(ALL_STYLES)
        _, fit, _ = _fit(data, n_factors=5)
        assert fit.blocks == [(slice(0, K_char), False),
                              (slice(K_char, K_char + 5), True)]
        assert np.asarray(fit.loadings).shape == (N_TICKERS, K_char + 5)
        assert fit.exposure_path.shape == (T_WINDOW, N_TICKERS, K_char + 5)
        # The last week's exposures are the reported loadings.
        assert np.allclose(fit.exposure_path[-1], fit.loadings)

    def test_sample_factor_cov_zeroes_the_off_block(self, data):
        K_char = 1 + len(SECTORS) + len(ALL_STYLES)
        _, fit, _ = _fit(data, n_factors=5)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        assert np.abs(F[:K_char, K_char:]).max() == 0.0
        # ...and keeps the residual PCA block diagonal.
        pca_block = F[K_char:, K_char:].copy()
        np.fill_diagonal(pca_block, 0.0)
        assert np.abs(pca_block).max() == 0.0

    def test_no_residual_pca(self, data):
        K_char = 1 + len(SECTORS) + len(ALL_STYLES)
        _, fit, _ = _fit(data, n_factors=0)
        assert fit.K == K_char
        assert fit.blocks == [(slice(0, K_char), False)]
        assert np.asarray(fit.loadings).shape == (N_TICKERS, K_char)

    def test_residual_pca_explains_more(self, data):
        _, fit0, _ = _fit(data, n_factors=0)
        _, fit5, _ = _fit(data, n_factors=5)
        assert fit0.meta["r2_char"] == pytest.approx(fit5.meta["r2_char"])
        assert fit5.meta["r2_total"] > fit5.meta["r2_char"]
        assert fit0.meta["r2_total"] == pytest.approx(fit0.meta["r2_char"])

    def test_daily_factor_returns_shape(self, data):
        K_char = 1 + len(SECTORS) + len(ALL_STYLES)
        _, fit, train_weekly = _fit(data, n_factors=3)
        train_daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        daily = fit.daily_factor_returns(train_daily)
        assert daily.shape == (len(train_daily), K_char + 3)
        assert np.all(np.isfinite(daily))

    def test_daily_regression_is_not_the_loadings_projection(self, data):
        """The daily block is a regression on X, not ``daily @ loadings``."""
        _, fit, train_weekly = _fit(data, n_factors=0)
        train_daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        daily = fit.daily_factor_returns(train_daily)
        naive = train_daily[fit.universe].values @ np.asarray(fit.loadings)
        assert not np.allclose(daily, naive)

    def test_prepare_requires_spy(self, data):
        broken = dict(data)
        broken["benchmark_weekly_ret"] = data["benchmark_weekly_ret"][["QQQ"]]
        with pytest.raises(ValueError, match="SPY"):
            CharacteristicFactorModel().prepare(broken)

    def test_prepare_requires_sectors(self, data):
        broken = dict(data)
        broken["constituents"] = data["constituents"][["ticker"]]
        with pytest.raises(ValueError, match="sector"):
            CharacteristicFactorModel().prepare(broken)
