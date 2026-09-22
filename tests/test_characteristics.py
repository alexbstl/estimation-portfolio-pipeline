"""Tests for the characteristic ("small Barra") exposures and factor model.

The exposure side (``pipeline/estimation/characteristics.py``) is checked
directly: shape, column names, the cross-sectional properties the styles are
built to have, and the short-history rule. The model side
(``CharacteristicFactorModel``) is checked on the algebra it promises: the
sector identification constraint, the weighted orthogonality of the residuals,
and the block structure it hands to the factor covariance. ``TestDatePanel``
covers the per-date layer underneath it (``characteristic_panel.py``): that a
date is computed once, cached, shared between overlapping windows, and stacked
back into a window unchanged.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from pipeline.estimation.characteristics import (
    DEFAULT_INDUSTRY_MIN_MEMBERS,
    DEFAULT_STYLES,
    GICS_SECTORS,
    MACRO_STYLES,
    OPTIONAL_STYLES,
    SECTOR_COLUMNS,
    STYLE_ORDER,
    UNKNOWN_SECTOR,
    exposure_panel,
    industry_column_set,
    industry_dummies,
    raw_styles,
    resolve_styles,
    sector_dummies,
    weekly_rate_changes,
    winsorize_and_standardize,
)
from pipeline.estimation import characteristic_panel, factor_cov, factor_models
from pipeline.estimation.base import build_covariance_estimator
from pipeline.estimation.factor_cov import (
    EwmaFactorCov, SampleFactorCov, VixScaledFactorCov, build_factor_cov,
)
from pipeline.estimation.factor_models import CharacteristicFactorModel
from pipeline.specs.schema import CovarianceSpec, FactorCovSpec, FactorModelSpec

N_TICKERS = 36
T_HISTORY = 200          # weeks of history in the panel
T_WINDOW = 60            # weeks in the training window
# Six of the eleven GICS sectors: the fixture deliberately leaves five of the
# fixed columns empty, which is the case the per-date regression has to drop.
SECTORS = ["Energy", "Financials", "Health Care", "Industrials",
           "Information Technology", "Utilities"]
N_SECTOR_COLS = len(SECTOR_COLUMNS)          # always 12: 11 GICS + Unknown

# The four styles that need nothing but returns and SPY. They *were*
# ``DEFAULT_STYLES`` until 2026-09-19, when ``rate_beta`` and the sub-industry
# block became defaults. Most of the tests below pin this set and
# ``industries=False`` (see ``_fit``): they are about the algebra the base
# model and the wider one share, and ``TestRateBeta`` / the industry classes
# cover what each addition brings. ``TestTheDefaults`` is what checks that the
# defaults are the wider set.
BASE_STYLES = ["beta", "momentum", "reversal", "volatility"]
K_CHAR = 1 + N_SECTOR_COLS + len(BASE_STYLES)     # market + sectors + styles = 17

# Sub-industries for the optional industry block, six names per sector in the
# order the fixture lays them out. Every case the block has to handle is here:
#
#   Energy / Financials / Industrials / IT   two sub-industries of three, which
#                                            between them cover the sector --
#                                            the restriction is needed there
#   Health Care                              one sub-industry of four and one of
#                                            two, so "Devices" never reaches
#                                            MIN_MEMBERS and its names are
#                                            pooled, leaving one live column
#                                            that does *not* cover its sector
#   Utilities                                a single sub-industry covering the
#                                            whole sector -- the column is the
#                                            sector column repeated, and is
#                                            dropped
SECTOR_INDUSTRIES = {
    "Energy": ["Oil Majors"] * 3 + ["Oil Services"] * 3,
    "Financials": ["Regional Banks"] * 3 + ["Insurance"] * 3,
    "Health Care": ["Pharmaceuticals"] * 4 + ["Devices"] * 2,
    "Industrials": ["Aerospace"] * 3 + ["Machinery"] * 3,
    "Information Technology": ["Software"] * 3 + ["Semiconductors"] * 3,
    "Utilities": ["Electric Utilities"] * 6,
}
MIN_MEMBERS = 3                              # the fixture's industry threshold
# The columns MIN_MEMBERS leaves: everything but "Devices", which has two names.
N_INDUSTRY_COLS = 10


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

SHORT_WEEKS = 40         # history of a "short history" stock: >= 26, < 52


def _fixture_industry(i: int) -> str:
    """The sub-industry of the i-th fixture ticker.

    Sectors are assigned round-robin, so a sector's names are ``i`` congruent
    mod ``len(SECTORS)`` and ``i // len(SECTORS)`` is the position inside it.
    The pattern repeats if the fixture is ever widened past 36 names.
    """
    sector = SECTORS[i % len(SECTORS)]
    within = SECTOR_INDUSTRIES[sector]
    return within[(i // len(SECTORS)) % len(within)]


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
            "industry": [_fixture_industry(i) for i in range(n_tickers)],
        }),
        # A 10-year yield for the optional ``rate_beta`` style: a random walk
        # on the daily calendar, which is what the real macro panel is.
        "macro": pd.DataFrame(
            {"treasury_10y": 2.0 + np.cumsum(rng.randn(len(daily_idx)) * 0.02),
             "vix": 15.0 + rng.rand(len(daily_idx)) * 5},
            index=daily_idx),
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
        universe, dates, styles=BASE_STYLES if styles is None else styles,
    )


# ---------------------------------------------------------------------------
# Sector dummies
# ---------------------------------------------------------------------------

class TestSectorDummies:
    def test_the_column_set_is_fixed(self, data):
        """Always the eleven GICS sectors plus Unknown, whatever the universe holds."""
        universe = list(data["weekly_ret"].columns)
        names, D = sector_dummies(data["constituents"], universe)
        assert names == SECTOR_COLUMNS == GICS_SECTORS + [UNKNOWN_SECTOR]
        assert D.shape == (len(universe), N_SECTOR_COLS)
        assert np.all(D.sum(axis=1) == 1)          # exactly one sector per stock
        # The fixture only uses six of them; the rest are legitimately empty.
        assert (D.sum(axis=0) > 0).sum() == len(SECTORS)

    def test_absent_sector_keeps_an_empty_column(self, data):
        """A sector with nobody in it is all-zero, not dropped: K_char is constant."""
        universe = [t for t, s in zip(data["constituents"]["ticker"],
                                      data["constituents"]["sector"]) if s != "Utilities"]
        names, D = sector_dummies(data["constituents"], universe)
        assert names == SECTOR_COLUMNS
        assert D[:, names.index("Utilities")].sum() == 0.0

    def test_missing_sector_becomes_unknown(self, data):
        universe = list(data["weekly_ret"].columns) + ["NOT_IN_INDEX"]
        names, D = sector_dummies(data["constituents"], universe)
        assert D[-1, names.index(UNKNOWN_SECTOR)] == 1.0

    def test_a_non_gics_sector_raises(self, data):
        broken = data["constituents"].copy()
        broken.loc[0, "sector"] = "Widgets"
        with pytest.raises(ValueError, match="Widgets"):
            sector_dummies(broken, list(data["weekly_ret"].columns))


# ---------------------------------------------------------------------------
# The exposure matrix
# ---------------------------------------------------------------------------

class TestExposurePanel:
    def test_shape_and_column_names(self, data):
        X, layout, vol = _panel(data)
        assert X.shape == (T_WINDOW, N_TICKERS, K_CHAR)
        assert list(layout.names) == (["market"]
                                      + [f"sector_{s}" for s in SECTOR_COLUMNS]
                                      + BASE_STYLES)
        assert layout.n_industries == 0
        assert X[0][:, layout.sectors].sum() == N_TICKERS
        assert vol.shape == (T_WINDOW, N_TICKERS)
        assert np.all(vol > 0)

    def test_market_and_sector_columns(self, data):
        X, _layout, _ = _panel(data)
        assert np.all(X[:, :, 0] == 1.0)
        n_sec = N_SECTOR_COLS
        # The sector dummies are constant over the window and sum to the market.
        assert np.allclose(X[:, :, 1:1 + n_sec].sum(axis=2), 1.0)
        assert np.allclose(X[0, :, 1:1 + n_sec], X[-1, :, 1:1 + n_sec])

    def test_styles_are_standardized(self, data):
        X, _layout, _ = _panel(data)
        styles = X[:, :, 1 + N_SECTOR_COLS:]
        assert np.allclose(styles.mean(axis=1), 0.0, atol=1e-10)
        assert np.allclose(styles.std(axis=1), 1.0, atol=1e-10)

    def test_styles_orthogonal_to_sectors(self, data):
        X, _layout, _ = _panel(data)
        n_sec = N_SECTOR_COLS
        sectors = X[:, :, 1:1 + n_sec]
        styles = X[:, :, 1 + n_sec:]
        for t in range(X.shape[0]):
            assert np.abs(sectors[t].T @ styles[t]).max() < 1e-8

    def test_styles_orthogonal_to_preceding_styles(self, data):
        X, _layout, _ = _panel(data)
        styles = X[:, :, 1 + N_SECTOR_COLS:]
        for t in range(X.shape[0]):
            gram = styles[t].T @ styles[t]
            np.fill_diagonal(gram, 0.0)
            assert np.abs(gram).max() < 1e-8

    def test_dropping_a_style_drops_its_column(self, data):
        X, layout, _ = _panel(data, styles=["beta", "volatility"])
        assert list(layout.names[-2:]) == ["beta", "volatility"]
        assert X.shape[2] == 1 + N_SECTOR_COLS + 2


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
                         BASE_STYLES)

        short = list(weekly.columns)[:3]        # no history at all at dates[0]
        for style in BASE_STYLES:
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
        X, _layout, vol = _panel(data)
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
    """Fit the *base* model — four styles, no sub-industry block — by default.

    Both of those are on in ``CharacteristicFactorModel``'s own defaults since
    2026-09-19, and they are pinned off here so that the tests about the shared
    algebra (the sector restriction, the WLS orthogonality, the two-block F)
    keep asking one question each. ``_fit_industries`` and the ``rate_beta``
    tests turn them back on; ``TestTheDefaults`` checks the defaults
    themselves.

    ``exposure_timing`` is pinned to ``contemporaneous`` for the same reason,
    though it is the *default* that changed (2026-09-21, to ``lagged``). The
    algebra below is identical under both timings — one solve, one design
    matrix — but every test that names a design matrix names it as "this
    date's", through ``_panel(data)``, and under ``lagged`` the regression at
    t runs on t-1's. Pinning keeps those tests statements about the
    regression rather than about which week it read. ``TestExposureTiming``
    is where the pairing itself is tested, on both timings.
    """
    kw.setdefault("styles", BASE_STYLES)
    kw.setdefault("industries", False)
    kw.setdefault("exposure_timing", "contemporaneous")
    model = CharacteristicFactorModel(**kw)
    model.prepare(data)
    train_weekly = data["weekly_ret"].iloc[-T_WINDOW:]
    return model, model.fit(train_weekly), train_weekly


class TestCharacteristicFactorModel:
    def test_nominal_factor_count(self, data):
        model, fit, _ = _fit(data, n_factors=4)
        assert model.n_factors == K_CHAR + 4
        assert fit.K == model.n_factors
        assert fit.K_primary == fit.K

    def test_identification_constraint(self, data):
        """``sum_s n_s f_s = 0`` over the sector factor returns, every week."""
        _, fit, _ = _fit(data, n_factors=3)
        _, layout, _ = _panel(data)
        counts = _panel(data)[0][0][:, layout.sectors].sum(axis=0)
        sector_cols = [n for n in fit.names if n.startswith("sector_")]
        f_sectors = fit.factor_returns[sector_cols].values      # (T, S)
        weighted_sum = f_sectors @ counts
        assert np.abs(weighted_sum).max() < 1e-8 * np.abs(f_sectors).max()

    def test_residuals_orthogonal_to_exposures_under_the_wls_weights(self, data):
        """``X_t' W_t e_t = 0`` with ``W_t = diag(1 / sigma_i)``."""
        _, fit, train_weekly = _fit(data, n_factors=0)
        X, _layout, vol = _panel(data)
        E = np.asarray(fit.residuals)
        scale = np.abs(train_weekly.values).max()
        for t in range(X.shape[0]):
            score = X[t].T @ (E[t] / vol[t])
            assert np.abs(score).max() < 1e-6 * scale / vol[t].min()

    def test_blocks_and_loadings(self, data):
        K_char = K_CHAR
        _, fit, _ = _fit(data, n_factors=5)
        assert fit.blocks == [(slice(0, K_char), False),
                              (slice(K_char, K_char + 5), True)]
        assert np.asarray(fit.loadings).shape == (N_TICKERS, K_char + 5)
        assert fit.exposure_path.shape == (T_WINDOW, N_TICKERS, K_char + 5)
        # The last week's exposures are the reported loadings.
        assert np.allclose(fit.exposure_path[-1], fit.loadings)

    def test_sample_factor_cov_zeroes_the_off_block(self, data):
        K_char = K_CHAR
        _, fit, _ = _fit(data, n_factors=5)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        assert np.abs(F[:K_char, K_char:]).max() == 0.0
        # ...and keeps the residual PCA block diagonal.
        pca_block = F[K_char:, K_char:].copy()
        np.fill_diagonal(pca_block, 0.0)
        assert np.abs(pca_block).max() == 0.0

    def test_no_residual_pca(self, data):
        K_char = K_CHAR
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
        K_char = K_CHAR
        _, fit, train_weekly = _fit(data, n_factors=3)
        train_daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        daily = fit.daily_factor_returns(train_daily)
        assert daily.shape == (len(train_daily), K_char + 3)
        assert np.all(np.isfinite(daily))

    def test_realized_factor_returns_are_the_models_own_regression(self, data):
        """Fed the window-end week's returns, it reproduces that week's f exactly.

        ``realize_factor_returns`` is the same constrained weighted regression
        on the same cross-section with the same exposures, so the week the
        window ends on is the fixed point that pins it down — both blocks of it,
        the residual PCA included.
        """
        _, fit, train_weekly = _fit(data, n_factors=5)
        week = train_weekly.iloc[-1]
        assert np.allclose(fit.realize_factor_returns(week),
                           fit.factor_returns.iloc[-1].values)

    def test_realized_factor_returns_with_no_residual_pca(self, data):
        _, fit, train_weekly = _fit(data, n_factors=0)
        realized = fit.realize_factor_returns(train_weekly.iloc[-1])
        assert realized.shape == (K_CHAR,)
        assert np.allclose(realized, fit.factor_returns.iloc[-1].values)

    def test_realized_factor_returns_are_not_the_loadings_projection(self, data):
        """``r @ loadings`` would make the market factor a sum of every return."""
        _, fit, train_weekly = _fit(data, n_factors=0)
        week = train_weekly.iloc[-1]
        naive = week[fit.universe].values @ np.asarray(fit.loadings)
        realized = fit.realize_factor_returns(week)
        assert naive[0] == pytest.approx(week.sum())
        assert abs(naive[0]) > 10 * abs(realized[0])

    def test_a_name_with_no_return_leaves_the_cross_section(self, data):
        """Not a zero return: the regression runs on whoever has one."""
        _, fit, train_weekly = _fit(data, n_factors=0)
        week = train_weekly.iloc[-1].copy()
        week.iloc[0] = np.nan

        realized = fit.realize_factor_returns(week)
        assert np.all(np.isfinite(realized))
        assert not np.allclose(realized, fit.realize_factor_returns(week.fillna(0.0)))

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

    def test_jse_noise_comes_from_the_full_residual_spectrum(self, data, monkeypatch):
        """``shrink_eigenvectors`` sees every eigenvalue, not the k kept ones.

        The James-Stein noise variance of the leading eigenvector is built from
        the gaps to *every* other eigenvalue, so passing only the top k would
        understate it. Capture the eigenvalue argument and check its length is
        the residual covariance's whole nonzero spectrum.
        """
        captured = {}
        real = factor_models.shrink_eigenvectors

        def spy(components, eigenvalues, T, **kw):
            captured["n_components"] = len(components)
            captured["eigenvalues"] = np.asarray(eigenvalues)
            return real(components, eigenvalues, T, **kw)

        monkeypatch.setattr(factor_models, "shrink_eigenvectors", spy)
        k = 5
        _, fit, _ = _fit(data, n_factors=k, jse_pc1=True)

        E = np.asarray(_fit(data, n_factors=0)[1].residuals)
        n_nonzero = int(np.linalg.matrix_rank(E - E.mean(axis=0)))
        assert n_nonzero > k
        assert len(captured["eigenvalues"]) == n_nonzero
        assert captured["n_components"] == k          # still only k are kept
        assert np.asarray(fit.loadings).shape == (N_TICKERS, K_CHAR + k)

    def test_jse_records_its_coefficient_and_the_mean_it_shrinks_toward(self, data):
        """``jse_c`` / ``pc1_mean_abs`` appear in meta only when JSE is on."""
        _, off, _ = _fit(data, n_factors=5)
        assert "jse_c" not in off.meta and "pc1_mean_abs" not in off.meta

        _, on, _ = _fit(data, n_factors=5, jse_pc1=True)
        assert 0.0 <= on.meta["jse_c"] <= 1.0
        assert on.meta["pc1_mean_abs"] >= 0.0
        # The recorded mean is the leading *residual* eigenvector's own mean,
        # which JSE preserves exactly (``m + c (q - m)`` has mean ``m``).
        L = np.asarray(on.loadings)[:, K_CHAR]
        assert on.meta["pc1_mean_abs"] == pytest.approx(abs(L.mean()))

    def test_jse_off_leaves_the_loadings_untouched(self, data):
        """The full decomposition is a strictly wider spectrum, not a new basis."""
        _, a, _ = _fit(data, n_factors=5)
        _, b, _ = _fit(data, n_factors=5, jse_pc1=True)
        # Only the leading residual eigenvector moves; the other four do not.
        A, B = np.asarray(a.loadings), np.asarray(b.loadings)
        assert np.array_equal(A[:, :K_CHAR], B[:, :K_CHAR])
        assert np.array_equal(A[:, K_CHAR + 1:], B[:, K_CHAR + 1:])


# ---------------------------------------------------------------------------
# Per-date panels: computed once, cached, and stacked into a window
# ---------------------------------------------------------------------------

def _counting_compute(monkeypatch):
    """Replace ``compute_panel`` with a counting wrapper -> the list of dates it ran on."""
    calls = []
    real = characteristic_panel.compute_panel

    def counted(date, *args, **kwargs):
        calls.append(date)
        return real(date, *args, **kwargs)

    monkeypatch.setattr(factor_models, "compute_panel", counted)
    return calls


class TestDatePanel:
    def test_shapes_and_fixed_width(self, data):
        weekly = data["weekly_ret"]
        date = weekly.index[-1]
        panel = characteristic_panel.compute_panel(
            date, weekly, data["daily_ret"], data["benchmark_weekly_ret"]["SPY"],
            data["constituents"], styles=BASE_STYLES)

        assert panel.tickers == list(weekly.columns)
        assert panel.X.shape == (N_TICKERS, K_CHAR)
        assert panel.f.shape == (K_CHAR,)
        assert panel.e.shape == (N_TICKERS,)
        assert panel.f_daily.shape[1] == K_CHAR
        assert panel.e_daily.shape == (len(panel.f_daily), N_TICKERS)
        assert list(panel.X.columns) == list(panel.f.index) == list(panel.f_daily.columns)
        assert 0.0 <= panel.r2 <= 1.0

    def test_empty_sectors_keep_a_column_with_a_zero_factor_return(self, data):
        """The fixture uses six of the twelve sector columns; the others must be 0."""
        weekly = data["weekly_ret"]
        panel = characteristic_panel.compute_panel(
            weekly.index[-1], weekly, data["daily_ret"],
            data["benchmark_weekly_ret"]["SPY"], data["constituents"],
            styles=BASE_STYLES)

        empty = [f"sector_{s}" for s in SECTOR_COLUMNS if s not in SECTORS]
        assert len(empty) == N_SECTOR_COLS - len(SECTORS)
        assert (panel.X[empty].to_numpy() == 0.0).all()
        assert (panel.f[empty].to_numpy() == 0.0).all()
        assert (panel.f_daily[empty].to_numpy() == 0.0).all()
        # ...and the populated ones are not all zero, so this is not vacuous.
        assert np.abs(panel.f[[f"sector_{s}" for s in SECTORS]]).max() > 0

    def test_only_names_with_a_return_that_week_are_in_the_cross_section(self, data):
        weekly = data["weekly_ret"].copy()
        date = weekly.index[-1]
        gone = list(weekly.columns[:2])
        weekly.loc[date, gone] = np.nan

        panel = characteristic_panel.compute_panel(
            date, weekly, data["daily_ret"], data["benchmark_weekly_ret"]["SPY"],
            data["constituents"], styles=BASE_STYLES)
        assert set(panel.tickers) == set(weekly.columns) - set(gone)
        assert panel.X.shape == (N_TICKERS - 2, K_CHAR)

    def test_deterministic(self, data):
        weekly = data["weekly_ret"]
        args = (weekly, data["daily_ret"], data["benchmark_weekly_ret"]["SPY"],
                data["constituents"])
        a = characteristic_panel.compute_panel(weekly.index[-1], *args,
                                               styles=BASE_STYLES)
        b = characteristic_panel.compute_panel(weekly.index[-1], *args,
                                               styles=BASE_STYLES)
        pd.testing.assert_series_equal(a.f, b.f)
        pd.testing.assert_frame_equal(a.X, b.X)
        pd.testing.assert_frame_equal(a.e_daily, b.e_daily)

    def test_a_date_is_computed_once_per_model(self, data, monkeypatch):
        """T_WINDOW + 1 exposure panels: the default timing reads one date back.

        Under ``exposure_timing: lagged`` the window's *first* regression runs
        on the exposures of the date before the window, so a T_WINDOW-week fit
        needs T_WINDOW + 1 contemporaneous panels. The point of the test is
        the second half: asking for the same window again computes nothing.
        """
        calls = _counting_compute(monkeypatch)
        model = CharacteristicFactorModel(n_factors=2)
        model.prepare(data)                      # no cache: the in-memory fallback

        train = data["weekly_ret"].iloc[-T_WINDOW:]
        model.fit(train)
        assert len(calls) == T_WINDOW + 1
        model.fit(train)                         # the same window again
        assert len(calls) == T_WINDOW + 1

    def test_overlapping_windows_share_their_dates(self, data, monkeypatch):
        calls = _counting_compute(monkeypatch)
        model = CharacteristicFactorModel(n_factors=2)
        model.prepare(data)

        weekly = data["weekly_ret"]
        model.fit(weekly.iloc[-T_WINDOW - 4:-4])
        model.fit(weekly.iloc[-T_WINDOW - 2:-2])
        model.fit(weekly.iloc[-T_WINDOW:])
        # Three 60-week windows, each shifted two weeks: 64 distinct dates,
        # plus the one before the earliest of them that the default lagged
        # timing reads (see ``_window_panels``).
        assert len(calls) == T_WINDOW + 5
        assert len(set(calls)) == len(calls)

    def test_the_disk_cache_is_shared_across_models(self, data, tmp_path, monkeypatch):
        from pipeline.cache import DiskCache

        calls = _counting_compute(monkeypatch)
        train = data["weekly_ret"].iloc[-T_WINDOW:]

        first = CharacteristicFactorModel(n_factors=2)
        first.prepare(data, DiskCache(tmp_path))
        fit_a = first.fit(train)
        # T_WINDOW + 1 exposure panels (the default lagged timing reads the
        # date before the window) and T_WINDOW lagged pairings on top, each
        # under its own key.
        assert len(calls) == T_WINDOW + 1
        assert len(DiskCache(tmp_path)) == 2 * T_WINDOW + 1
        assert (tmp_path / "characteristic").is_dir()

        # A fresh model and a fresh handle, as a second worker process opens it.
        second = CharacteristicFactorModel(n_factors=2)
        second.prepare(data, DiskCache(tmp_path))
        fit_b = second.fit(train)
        assert len(calls) == T_WINDOW + 1             # nothing recomputed
        pd.testing.assert_frame_equal(fit_a.factor_returns, fit_b.factor_returns)

    def test_assembled_factor_returns_are_the_per_date_rows(self, data):
        model, fit, train_weekly = _fit(data, n_factors=3)
        K_char = K_CHAR
        for date in train_weekly.index[[0, 7, -1]]:
            panel = model._panel(date)
            assert np.allclose(fit.factor_returns.loc[date].values[:K_char],
                               panel.f.values)

    def test_residuals_and_exposures_are_the_per_date_rows_sliced(self, data):
        """The window takes the rows of the active names out of the date's panel."""
        weekly = data["weekly_ret"]
        active = list(weekly.columns[::2])            # half the names
        model = CharacteristicFactorModel(n_factors=0)
        model.prepare(data)
        train = weekly.iloc[-T_WINDOW:][active]
        fit = model.fit(train)

        for t, date in enumerate(train.index):
            panel = model._panel(date)
            assert np.allclose(np.asarray(fit.residuals)[t], panel.e[active].values)
            assert np.allclose(fit.exposure_path[t], panel.X.loc[active].values)

    def test_a_name_absent_from_a_date_is_zero_filled_and_counted(self, data):
        """One missing return costs the name *two* weeks under the default timing.

        It is out of week t's cross-section for want of a return, and out of
        week t+1's for want of an exposure row at t — which is exactly what
        ``lagged`` means. Both weeks are zero-filled and both are counted.
        """
        weekly = data["weekly_ret"].copy()
        absent_date, absent_name = weekly.index[-3], weekly.columns[0]
        weekly.loc[absent_date, absent_name] = np.nan
        patched = {**data, "weekly_ret": weekly}

        model = CharacteristicFactorModel(n_factors=0)
        model.prepare(patched)
        train = weekly.iloc[-T_WINDOW:].fillna(0.0)
        fit = model.fit(train)

        t = list(train.index).index(absent_date)
        assert fit.meta["n_absent"] == 2
        for row in (t, t + 1):
            assert np.asarray(fit.residuals)[row, 0] == 0.0
            assert np.all(fit.exposure_path[row, 0] == 0.0)

    def test_daily_factor_returns_come_from_the_weeks_panels(self, data):
        model, fit, train_weekly = _fit(data, n_factors=0)
        train_daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        daily = fit.daily_factor_returns(train_daily)
        assert daily.shape == (len(train_daily), K_CHAR)

        last_week = model._panel(train_weekly.index[-1])
        for day in last_week.f_daily.index:
            if day in train_daily.index:
                row = list(train_daily.index).index(day)
                assert np.allclose(daily[row], last_week.f_daily.loc[day].values)

    def test_cache_key_depends_on_the_date_the_names_and_the_config(self, data):
        key = characteristic_panel.panel_cache_key(
            data["weekly_ret"].index[-1], ["A", "B"], BASE_STYLES, 0.5, 1.0, "sec")
        assert key[0] == "characteristic"          # the cache subdirectory
        same = characteristic_panel.panel_cache_key(
            data["weekly_ret"].index[-1], ["A", "B"], list(BASE_STYLES), 0.5, 1.0, "sec")
        assert key == same
        for changed in (
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-2], ["A", "B"], BASE_STYLES, 0.5, 1.0, "sec"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "C"], BASE_STYLES, 0.5, 1.0, "sec"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "B"], ["beta"], 0.5, 1.0, "sec"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "B"], BASE_STYLES, 0.25, 1.0, "sec"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "B"], BASE_STYLES, 0.5, 0.5, "sec"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "B"], BASE_STYLES, 0.5, 1.0, "other"),
            characteristic_panel.panel_cache_key(
                data["weekly_ret"].index[-1], ["A", "B"], BASE_STYLES, 0.5, 1.0, "sec",
                returns="a-different-return-panel"),
        ):
            assert changed != key

    def test_the_key_moves_when_the_returns_it_reads_move(self, data):
        """The same date under the same settings, one return changed.

        This is the price-refresh case: a re-downloaded column leaves the date,
        the cross-section and the spec exactly as they were, so before the
        return digest existed the stale panel stayed reachable and was served.
        """
        model = CharacteristicFactorModel(styles=BASE_STYLES, industries=False)
        model.prepare(data)
        date = data["weekly_ret"].index[-1]
        key = model.panel_key(date)
        assert key == model.panel_key(date)

        # One day of the week ``date`` closes — the daily block behind f_daily.
        week_day = characteristic_panel._week_days(
            data["daily_ret"].index, data["weekly_ret"].index, date)[-1]

        for field, row in (("weekly_ret", date),                     # the response week
                           ("weekly_ret", data["weekly_ret"].index[-30]),  # a history week
                           ("daily_ret", week_day)):
            refreshed = data[field].copy()
            refreshed.loc[row, refreshed.columns[0]] += 1e-6
            moved = CharacteristicFactorModel(styles=BASE_STYLES, industries=False)
            moved.prepare({**data, field: refreshed})
            assert moved.panel_key(date) != key, (field, row)

    def test_the_key_moves_when_the_benchmark_does(self, data):
        """SPY is a return series the panel reads too — the beta style's."""
        model = CharacteristicFactorModel(styles=BASE_STYLES, industries=False)
        model.prepare(data)
        date = data["weekly_ret"].index[-1]

        benchmark = data["benchmark_weekly_ret"].copy()
        benchmark.iloc[-1, benchmark.columns.get_loc("SPY")] += 1e-6
        moved = CharacteristicFactorModel(styles=BASE_STYLES, industries=False)
        moved.prepare({**data, "benchmark_weekly_ret": benchmark})
        assert moved.panel_key(date) != model.panel_key(date)

    def test_returns_are_clipped_like_the_backtest_clips_them(self, data):
        """A penny-stock print in the response would otherwise set the week's factors."""
        weekly = data["weekly_ret"].copy()
        date = weekly.index[-1]
        weekly.loc[date, weekly.columns[0]] = 5000.0

        args = (weekly, data["daily_ret"], data["benchmark_weekly_ret"]["SPY"],
                data["constituents"])
        clipped = characteristic_panel.compute_panel(date, *args,          # max_return 1.0
                                                     styles=BASE_STYLES)
        unclipped = characteristic_panel.compute_panel(date, *args, max_return=1e9,
                                                       styles=BASE_STYLES)

        # Same exposures either way — the clip is on the response only.
        pd.testing.assert_frame_equal(clipped.X, unclipped.X)
        assert np.abs(clipped.f["market"]) < 0.1
        assert np.abs(unclipped.f["market"]) > 10.0


# ---------------------------------------------------------------------------
# Exposure timing: which week's exposures the regression reads
# ---------------------------------------------------------------------------

def _timed(data, timing, cache=None, **kw):
    """A prepared model at one ``exposure_timing``, on the base column set.

    ``timing=None`` names nothing and takes the model's own default, which is
    how the default is checked against an explicit spelling of itself.
    """
    kw.setdefault("styles", BASE_STYLES)
    kw.setdefault("industries", False)
    if timing is not None:
        kw["exposure_timing"] = timing
    model = CharacteristicFactorModel(**kw)
    model.prepare(data, cache)
    return model


class TestExposureTiming:
    """``factor_model.exposure_timing`` — see ``characteristic_panel``.

    The contemporaneous regression ``r_t = X_t f_t + e_t`` has the response
    inside its own regressors: ``reversal`` at t is the cumulative return of
    weeks t-3..t, and three of the other styles carry week t as one of their
    observations. ``lagged`` — the default since 2026-09-21 — regresses on the
    previous week's exposures instead, and the tests below are about *which
    matrix the regression got*, not about the regression, which is the same
    code either way (``regress_week``).
    """

    def test_the_default_is_lagged(self, data):
        """Naming the default cannot move a number, which is what makes it safe.

        Built here rather than through ``_fit``, which pins the timing off for
        the algebra tests — see its docstring.
        """
        assert CharacteristicFactorModel().exposure_timing == "lagged"
        train = data["weekly_ret"].iloc[-T_WINDOW:]
        implicit = _timed(data, None, n_factors=2).fit(train)
        explicit = _timed(data, "lagged", n_factors=2).fit(train)
        pd.testing.assert_frame_equal(implicit.factor_returns,
                                      explicit.factor_returns)
        assert np.array_equal(implicit.loadings, explicit.loadings)
        assert np.array_equal(np.asarray(implicit.residuals),
                              np.asarray(explicit.residuals))

    def test_an_unknown_timing_is_refused(self):
        with pytest.raises(ValueError, match="exposure_timing"):
            CharacteristicFactorModel(exposure_timing="yesterday")

    def test_lagged_styles_is_gone(self):
        """Removed with the default flip: it was a residue of the bug.

        It lagged only the five style columns and kept this week's dummies,
        weights and cross-section, which left it about 20% of the way back
        toward ``contemporaneous`` on every calibration number. A spec that
        still names it should fail loudly rather than fall back to something.
        """
        with pytest.raises(ValueError, match="exposure_timing"):
            CharacteristicFactorModel(exposure_timing="lagged_styles")

    def test_lagged_regresses_on_the_previous_dates_exposures(self, data):
        """``X`` at t is the t-1 matrix, and the exposures really do differ."""
        weekly = data["weekly_ret"]
        date, previous = weekly.index[-1], weekly.index[-2]
        model = _timed(data, "lagged")

        used = model._panel(date).X
        at_t = model._exposure_panel(date).X
        at_t_minus_1 = model._exposure_panel(previous).X

        pd.testing.assert_frame_equal(used, at_t_minus_1.loc[used.index])
        # Not a distinction without a difference: the styles move every week.
        assert np.abs(at_t.loc[used.index].to_numpy()
                      - used.to_numpy()).max() > 1e-6

    def test_lagged_factor_returns_are_the_previous_panel_applied_to_this_week(self, data):
        """Checked against ``cross_section_factor_returns``, the other caller.

        That function is the risk diagnostics' route — one date's panel scored
        on a later week's returns — and a lagged fit is the same statement
        made one week earlier, so the two must agree number for number when
        the cross-sections coincide (they do here: every fixture name has a
        return at every date).
        """
        weekly = data["weekly_ret"]
        date, previous = weekly.index[-1], weekly.index[-2]
        model = _timed(data, "lagged")

        lagged = model._panel(date)
        expected = characteristic_panel.cross_section_factor_returns(
            model._exposure_panel(previous), weekly.loc[date])
        assert np.allclose(lagged.f.to_numpy(), expected)
        # ...and that is not the contemporaneous answer.
        assert not np.allclose(lagged.f.to_numpy(),
                               model._exposure_panel(date).f.to_numpy())

    def test_lagged_residuals_are_against_the_lagged_exposures(self, data):
        """``r_t = X_{t-1} f_t + e_t`` holds exactly, weekly and daily."""
        weekly = data["weekly_ret"]
        date = weekly.index[-1]
        panel = _timed(data, "lagged")._panel(date)

        X = panel.X.to_numpy()
        y = weekly.loc[date, panel.tickers].to_numpy()
        assert np.allclose(y, X @ panel.f.to_numpy() + panel.e.to_numpy())
        daily = data["daily_ret"].reindex(index=panel.e_daily.index,
                                          columns=panel.tickers).fillna(0.0)
        assert np.allclose(daily.to_numpy(),
                           panel.f_daily.to_numpy() @ X.T + panel.e_daily.to_numpy())

    def test_a_name_with_no_exposure_at_t_minus_1_is_dropped_for_that_week(self, data):
        """Entrants have nothing known before the week, so ``lagged`` leaves them out."""
        weekly = data["weekly_ret"].copy()
        date, previous = weekly.index[-1], weekly.index[-2]
        entrant = weekly.columns[0]
        weekly.loc[previous, entrant] = np.nan       # not in the t-1 cross-section
        patched = {**data, "weekly_ret": weekly}

        assert entrant in _timed(patched, "contemporaneous")._panel(date).tickers
        assert entrant not in _timed(patched, "lagged")._panel(date).tickers

    def test_reversal_loses_its_mechanical_factor_return(self, data):
        """The headline symptom, on returns with no cross-sectional structure.

        ``reversal`` at t is ``prod(1 + r) - 1`` over weeks t-3..t, so under
        the contemporaneous timing a name's own week-t return is about half of
        its own regressor: the regression reports a large positive "premium"
        on reversal that is nothing but the identity. Lagging the exposures
        removes it and leaves a number that could go either way.
        """
        weekly = data["weekly_ret"]
        dates = weekly.index[-30:]
        means = {}
        for timing in ("contemporaneous", "lagged"):
            model = _timed(data, timing)
            means[timing] = float(np.mean(
                [model._panel(d).f["reversal"] for d in dates]))

        assert means["contemporaneous"] > 0.004          # ~half a weekly sigma
        assert abs(means["lagged"]) < means["contemporaneous"] / 4

    def test_the_lagged_fit_leaves_more_residual(self, data):
        """The same symptom on the other side: D is fitted on these residuals."""
        _, contemporaneous, _ = _fit(data, n_factors=0)
        _, lagged, _ = _fit(data, n_factors=0, exposure_timing="lagged")
        assert (np.sum(np.asarray(lagged.residuals) ** 2)
                > np.sum(np.asarray(contemporaneous.residuals) ** 2))
        assert lagged.meta["r2_cross_section"] < contemporaneous.meta["r2_cross_section"]

    def test_the_forecast_exposures_stay_at_the_window_end(self, data):
        """``loadings`` is X_T in every timing; ``exposure_path`` is what was regressed.

        X_T is known at T and week T+1 is what it forecasts, so under
        ``lagged`` — whose convention is r_t on X_{t-1} — reporting X_T is
        that convention one step forward rather than an exception to it. The
        two are then deliberately one week apart.
        """
        weekly = data["weekly_ret"]
        model = _timed(data, "lagged", n_factors=0)
        train = weekly.iloc[-T_WINDOW:]
        fit = model.fit(train)

        at_T = model._exposure_panel(train.index[-1]).X.reindex(train.columns)
        assert np.allclose(np.asarray(fit.loadings), at_T.to_numpy())
        assert not np.allclose(fit.exposure_path[-1], np.asarray(fit.loadings))
        assert np.allclose(fit.exposure_path[-1],
                           model._panel(train.index[-1]).X.reindex(
                               train.columns).fillna(0.0).to_numpy())

    def test_live_now_is_the_forecast_panels_columns(self, data):
        """Which columns exist is asked of X_T, not of the last regression.

        The two are one week apart under the default ``lagged`` timing and
        the same matrix under ``contemporaneous``, and a dummy column can be
        live in one and dead in the other — which would pair a forecast
        variance with a structural zero in the risk diagnostics.
        """
        weekly = data["weekly_ret"]
        train = weekly.iloc[-T_WINDOW:]

        default = _timed(data, "contemporaneous", n_factors=0).fit(train)
        assert default.factor_live_now is None                  # nothing to say
        assert np.array_equal(default.live_now, default.factor_live[-1])

        model = _timed(data, "lagged", n_factors=0)
        fit = model.fit(train)
        at_T = model._exposure_panel(train.index[-1])
        assert np.array_equal(fit.live_now, at_T.live)

    def test_realize_factor_returns_follows_the_same_convention(self, data):
        """``r_{T+1}`` on X_T — under ``lagged``, the model's own next regression."""
        weekly = data["weekly_ret"]
        train, r_next = weekly.iloc[-T_WINDOW - 1:-1], weekly.iloc[-1]
        model = _timed(data, "lagged", n_factors=0)
        fit = model.fit(train)

        realized = fit.realize_factor_returns(r_next)
        at_T = model._exposure_panel(train.index[-1])
        assert np.allclose(realized,
                           characteristic_panel.cross_section_factor_returns(
                               at_T, r_next))
        # It is also, bar one week of cross-section drift, what the model's own
        # next fit reports for that week.
        nxt = model._panel(weekly.index[-1]).f.to_numpy()
        assert np.allclose(realized, nxt, atol=1e-8)

    def test_the_cache_key_separates_the_timings(self, data):
        model = _timed(data, "lagged")
        date = data["weekly_ret"].index[-1]
        keys = {t: model.panel_key(date, timing=t)
                for t in characteristic_panel.EXPOSURE_TIMINGS}
        assert len(set(keys.values())) == len(keys)
        # The contemporaneous key is the one every entry on disk was written
        # under before the option existed, unchanged to the character: the
        # timing is appended only when it is not the default.
        tickers = characteristic_panel.valid_cross_section(data["weekly_ret"], date)
        assert keys["contemporaneous"] == characteristic_panel.panel_cache_key(
            date, tickers, BASE_STYLES, 0.5, 1.0, model._classification_digest,
            False, DEFAULT_INDUSTRY_MIN_MEMBERS, "", "",
            characteristic_panel.panel_data_digest(
                date, data["weekly_ret"], data["daily_ret"],
                data["benchmark_weekly_ret"]["SPY"], tickers),
        )
        assert keys["lagged"][:-1] != keys["contemporaneous"][:-1]   # both dates
        assert keys["lagged"][-1] == "lagged"

    def test_a_lagged_run_recomputes_no_exposures(self, data, tmp_path, monkeypatch):
        """The panels a lagged run reads are the ones a default run already wrote."""
        from pipeline.cache import DiskCache

        calls = _counting_compute(monkeypatch)
        train = data["weekly_ret"].iloc[-T_WINDOW:]

        _timed(data, "contemporaneous", DiskCache(tmp_path), n_factors=2).fit(train)
        assert len(calls) == T_WINDOW

        _timed(data, "lagged", DiskCache(tmp_path), n_factors=2).fit(train)
        # One: the date before the window, whose exposures the first lagged
        # regression reads and which no contemporaneous run of this window saw.
        assert len(calls) == T_WINDOW + 1


# ---------------------------------------------------------------------------
# Which styles get built
# ---------------------------------------------------------------------------

class TestResolveStyles:
    def test_none_is_the_default_set(self):
        assert resolve_styles(None) == DEFAULT_STYLES
        # Since 2026-09-19 that set is all five, rate_beta included.
        assert DEFAULT_STYLES == BASE_STYLES + ["rate_beta"]
        # ...and since 2026-09-20 the default set is a *prefix* of STYLE_ORDER
        # rather than the whole of it: `size` and `value` are optional styles
        # that come after it.
        assert STYLE_ORDER[:len(DEFAULT_STYLES)] == DEFAULT_STYLES
        assert STYLE_ORDER[len(DEFAULT_STYLES):] == OPTIONAL_STYLES

    def test_the_four_that_need_no_macro_panel_can_still_be_asked_for(self):
        """The pre-2026-09-19 set, which is what a run without macro pins."""
        assert resolve_styles(BASE_STYLES) == BASE_STYLES
        assert MACRO_STYLES == ["rate_beta"]
        assert not set(BASE_STYLES) & set(MACRO_STYLES)

    def test_a_list_is_reordered_to_the_module_order(self):
        """The order is the module's, because each style is orthogonalized
        against the ones before it."""
        assert resolve_styles(["volatility", "beta"]) == ["beta", "volatility"]
        assert resolve_styles(list(reversed(STYLE_ORDER))) == STYLE_ORDER

    def test_an_unknown_style_raises(self):
        with pytest.raises(ValueError, match="Unknown style"):
            resolve_styles(["beta", "momentumm"])


# ---------------------------------------------------------------------------
# The rate_beta style
# ---------------------------------------------------------------------------

# The default set as of 2026-09-19 — the four above plus ``rate_beta``. Spelled
# out rather than aliased to ``DEFAULT_STYLES`` so the assertions below say what
# columns they expect.
STYLES_WITH_RATE = BASE_STYLES + ["rate_beta"]


class TestRateBeta:
    def test_weekly_rate_changes_are_the_week_on_week_difference(self, data):
        weekly_index = data["weekly_ret"].index
        changes = weekly_rate_changes(data["macro"], weekly_index)
        assert changes.index.equals(weekly_index)
        assert np.isnan(changes.iloc[0])            # no previous level
        assert changes.iloc[1:].notna().all()

        # The level as of each weekly date is the last daily quote on or before
        # it, and the change is the difference of two consecutive such levels.
        level = data["macro"]["treasury_10y"]
        asof = level.reindex(level.index.union(weekly_index)).ffill().reindex(weekly_index)
        assert np.allclose(changes.iloc[1:], asof.diff().iloc[1:])

    def test_a_missing_macro_column_raises(self, data):
        with pytest.raises(ValueError, match="rate_beta"):
            weekly_rate_changes(pd.DataFrame({"vix": [1.0]}),
                                data["weekly_ret"].index)

    def test_it_is_a_column_like_the_other_styles(self, data):
        """Built, standardized, orthogonal to the sectors and to its predecessors."""
        weekly = data["weekly_ret"]
        dates = weekly.index[-T_WINDOW:]
        changes = weekly_rate_changes(data["macro"], weekly.index)
        X, layout, _ = exposure_panel(
            weekly, data["benchmark_weekly_ret"]["SPY"], data["constituents"],
            list(weekly.columns), dates, styles=STYLES_WITH_RATE,
            rate_changes=changes)

        assert list(layout.names[layout.styles]) == STYLES_WITH_RATE
        rate = X[:, :, layout.styles][:, :, -1]
        assert np.allclose(rate.mean(axis=1), 0.0, atol=1e-10)
        assert np.allclose(rate.std(axis=1), 1.0, atol=1e-10)
        sectors = X[:, :, layout.sectors]
        others = X[:, :, layout.styles][:, :, :-1]
        for t in range(X.shape[0]):
            assert np.abs(sectors[t].T @ rate[t]).max() < 1e-8
            assert np.abs(others[t].T @ rate[t]).max() < 1e-8

    def test_it_is_not_the_market_beta(self, data):
        """A different right-hand side gives a different column."""
        weekly = data["weekly_ret"]
        dates = weekly.index[-T_WINDOW:]
        X, layout, _ = exposure_panel(
            weekly, data["benchmark_weekly_ret"]["SPY"], data["constituents"],
            list(weekly.columns), dates, styles=STYLES_WITH_RATE,
            rate_changes=weekly_rate_changes(data["macro"], weekly.index))
        styles = X[-1, :, layout.styles]
        assert not np.allclose(styles[:, 0], styles[:, -1])

    def test_asking_for_it_without_the_macro_panel_raises(self, data):
        model = CharacteristicFactorModel(n_factors=0, styles=STYLES_WITH_RATE)
        with pytest.raises(ValueError, match="rate_beta"):
            model.prepare({k: v for k, v in data.items() if k != "macro"})

    def test_the_model_builds_it_and_the_cache_key_moves(self, data):
        model, fit, _ = _fit(data, n_factors=0, styles=STYLES_WITH_RATE)
        assert fit.names[-1] == "rate_beta"
        assert model.n_factors == K_CHAR + 1

        # The key carries a digest of the yield series, so a revision to it
        # cannot be served a stale panel.
        plain = CharacteristicFactorModel(n_factors=0, styles=BASE_STYLES)
        plain.prepare(data)
        assert model._rate_digest and not plain._rate_digest


# ---------------------------------------------------------------------------
# The sub-industry block
# ---------------------------------------------------------------------------

def _industry_panel(data, universe=None, min_members=MIN_MEMBERS):
    """``exposure_panel`` with the industry block on, over the window's dates."""
    weekly = data["weekly_ret"]
    universe = list(weekly.columns) if universe is None else universe
    return exposure_panel(
        weekly, data["benchmark_weekly_ret"]["SPY"], data["constituents"],
        universe, weekly.index[-T_WINDOW:], styles=BASE_STYLES,
        industries=True, industry_min_members=min_members)


class TestIndustryColumns:
    def test_the_column_set_is_fixed_by_the_whole_table(self, data):
        """A sub-industry needs MIN_MEMBERS tickers in ``constituents`` to exist."""
        labels, sector_index = industry_column_set(data["constituents"], MIN_MEMBERS)
        assert len(labels) == N_INDUSTRY_COLS
        assert "Devices" not in labels               # only two names in the table
        assert "Pharmaceuticals" in labels
        # Each column knows the sector it nests in.
        assert sector_index.shape == (N_INDUSTRY_COLS,)
        pharma = SECTOR_COLUMNS.index("Health Care")
        assert sector_index[labels.index("Pharmaceuticals")] == pharma

    def test_a_sub_industry_in_two_sectors_raises(self, data):
        mixed = data["constituents"].copy()
        mixed.loc[mixed.index[0], "sector"] = "Materials"
        with pytest.raises(ValueError, match="more than one GICS sector"):
            industry_column_set(mixed, MIN_MEMBERS)

    def test_names_are_legal_identifiers(self, data):
        names, _, _ = industry_dummies(data["constituents"],
                                       list(data["weekly_ret"].columns), MIN_MEMBERS)
        assert "ind_Oil_Majors" in names
        assert all(n.startswith("ind_") and n.replace("_", "").isalnum()
                   for n in names)

    def test_a_stock_is_in_at_most_one_industry(self, data):
        _, D, _ = industry_dummies(data["constituents"],
                                   list(data["weekly_ret"].columns), MIN_MEMBERS)
        assert set(np.unique(D.sum(axis=1))) <= {0.0, 1.0}

    def test_below_the_minimum_the_names_are_pooled(self, data):
        """A column short of members *in this universe* is zeroed, not dropped."""
        tickers = list(data["weekly_ret"].columns)
        oil_majors = [t for t, i in zip(data["constituents"]["ticker"],
                                        data["constituents"]["industry"])
                      if i == "Oil Majors"]
        thinned = [t for t in tickers if t != oil_majors[0]]     # three -> two

        names, D_full, _ = industry_dummies(data["constituents"], tickers, MIN_MEMBERS)
        names_thin, D_thin, _ = industry_dummies(data["constituents"], thinned,
                                                 MIN_MEMBERS)
        j = names.index("ind_Oil_Majors")
        assert names_thin == names                  # same K_char either way
        assert D_full[:, j].sum() == 3
        assert D_thin[:, j].sum() == 0              # pooled into sector_Energy

    def test_unknown_sector_gets_no_industry_dummy(self, data):
        """A name that is not in ``constituents`` has no sub-industry either."""
        tickers = list(data["weekly_ret"].columns) + ["GHOST"]
        _, D, _ = industry_dummies(data["constituents"], tickers, MIN_MEMBERS)
        sector_names, D_sector = sector_dummies(data["constituents"], tickers)
        assert D_sector[-1, sector_names.index(UNKNOWN_SECTOR)] == 1.0
        assert D[-1].sum() == 0.0

    def test_the_panel_puts_the_industries_after_the_styles(self, data):
        X, layout, _ = _industry_panel(data)
        assert layout.n_industries == N_INDUSTRY_COLS
        assert list(layout.names[layout.styles]) == BASE_STYLES
        assert all(n.startswith("ind_") for n in layout.names[layout.industries])
        assert X.shape[2] == K_CHAR + N_INDUSTRY_COLS
        # Constant over the window, like the sector dummies.
        assert np.allclose(X[0, :, layout.industries], X[-1, :, layout.industries])

    def test_the_styles_do_not_move_when_the_block_is_switched_on(self, data):
        """The option adds columns; it does not change the ones already there."""
        X_off, layout_off, _ = _panel(data)
        X_on, layout_on, _ = _industry_panel(data)
        assert np.allclose(X_off[:, :, layout_off.styles],
                           X_on[:, :, layout_on.styles])
        assert np.allclose(X_off[:, :, layout_off.sectors],
                           X_on[:, :, layout_on.sectors])


def _fit_industries(data, **kw):
    kw.setdefault("industries", True)
    kw.setdefault("industry_min_members", MIN_MEMBERS)
    return _fit(data, **kw)


class TestIndustryFactorModel:
    def test_factor_count_and_names(self, data):
        model, fit, _ = _fit_industries(data, n_factors=3)
        assert model.n_factors == K_CHAR + N_INDUSTRY_COLS + 3
        assert fit.K == model.n_factors
        assert fit.names[K_CHAR + N_INDUSTRY_COLS:] == ["ResidPC1", "ResidPC2",
                                                       "ResidPC3"]

    def test_the_sector_restriction_still_holds(self, data):
        """Adding a level below the sectors does not disturb the one above."""
        model, fit, _ = _fit_industries(data, n_factors=2)
        sector_cols = [n for n in fit.names if n.startswith("sector_")]
        for date in fit.factor_returns.index:
            panel = model._panels[date]
            counts = panel.X[sector_cols].to_numpy().sum(axis=0)
            f = fit.factor_returns.loc[date, sector_cols].to_numpy()
            assert abs(float(counts @ f)) < 1e-8 * max(np.abs(f).max(), 1e-12)

    def test_sub_industries_sum_to_zero_inside_their_sector(self, data):
        """``sum_i n_i f_i = 0`` over each sector's live sub-industries."""
        model, fit, _ = _fit_industries(data, n_factors=2)
        checked = 0
        for date in fit.factor_returns.index:
            panel = model._panels[date]
            layout = panel.layout
            X = panel.X.to_numpy()
            counts = X[:, layout.industries].sum(axis=0)
            f = fit.factor_returns.loc[date].to_numpy()[layout.industries]
            sector_of = np.asarray(layout.industry_sector)
            for sector in np.unique(sector_of[counts > 0]):
                idx = np.flatnonzero((sector_of == sector) & (counts > 0))
                if len(idx) < 2:
                    continue
                total = float(counts[idx] @ f[idx])
                assert abs(total) < 1e-8 * max(np.abs(f[idx]).max(), 1e-12)
                checked += 1
        assert checked > 0

    def test_a_sole_sub_industry_covering_its_sector_is_dropped(self, data):
        """It *is* the sector column; the pair would be singular."""
        _, fit, _ = _fit_industries(data, n_factors=0)
        electric = fit.factor_returns["ind_Electric_Utilities"]
        assert np.abs(electric).max() == 0.0
        # ...while one that leaves some of its sector pooled is estimated.
        assert np.abs(fit.factor_returns["ind_Pharmaceuticals"]).max() > 0

    def test_a_pooled_sub_industry_has_a_zero_factor_return(self, data):
        """"Devices" has no column at all; its names are only in their sector."""
        _, fit, _ = _fit_industries(data, n_factors=0)
        assert "ind_Devices" not in fit.names

    def test_residuals_stay_orthogonal_to_the_widened_exposures(self, data):
        """``X_t' W_t e_t = 0`` — the restriction is imposed by substitution,
        so it costs the fit nothing it was entitled to."""
        model, fit, train_weekly = _fit_industries(data, n_factors=0)
        scale = np.abs(train_weekly.values).max()
        for t, date in enumerate(fit.factor_returns.index):
            panel = model._panels[date]
            X = panel.X.to_numpy()
            w = panel.weights.to_numpy()
            e = panel.e.to_numpy()
            assert np.abs(X.T @ (e * w)).max() < 1e-6 * scale / (1.0 / w.max())

    def test_the_fit_explains_more_than_without_the_block(self, data):
        _, plain, _ = _fit(data, n_factors=0)
        _, wide, _ = _fit_industries(data, n_factors=0)
        assert wide.meta["r2_char"] > plain.meta["r2_char"]

    def test_the_fixed_point_holds(self, data):
        """Feeding the window-end week back through reproduces that week's
        factor returns — the realized-return path is the model's own solve."""
        for kw in ({"n_factors": 2}, {"n_factors": 0},
                   {"n_factors": 2, "styles": STYLES_WITH_RATE}):
            model, fit, train_weekly = _fit_industries(data, **kw)
            r_last = train_weekly.iloc[-1]
            realized = fit.realize_factor_returns(r_last)
            expected = fit.factor_returns.iloc[-1].to_numpy()
            assert np.allclose(realized, expected, atol=1e-10), kw

    def test_the_daily_factor_returns_come_from_the_panels(self, data):
        model, fit, train_weekly = _fit_industries(data, n_factors=2)
        daily = data["daily_ret"].loc[:train_weekly.index[-1]]
        f_daily = fit.daily_factor_returns(daily)
        assert f_daily.shape == (len(daily), fit.K)
        assert np.isfinite(f_daily).all()


class TestIndustryBlockOfF:
    def test_three_blocks_with_the_industries_diagonal(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4)
        K_named, K_char = K_CHAR, K_CHAR + N_INDUSTRY_COLS
        assert fit.blocks == [(slice(0, K_named), False),
                              (slice(K_named, K_char), True),
                              (slice(K_char, K_char + 4), True)]
        assert fit.block_labels == ["named", "industry", "pca"]

    def test_industry_cov_full_folds_them_into_the_named_block(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4, industry_cov="full")
        K_char = K_CHAR + N_INDUSTRY_COLS
        assert fit.blocks == [(slice(0, K_char), False),
                              (slice(K_char, K_char + 4), True)]
        assert fit.block_labels == ["named", "pca"]

    def test_an_unknown_industry_cov_raises(self):
        with pytest.raises(ValueError, match="industry_cov"):
            CharacteristicFactorModel(industry_cov="blockwise")

    def test_sample_factor_cov_isolates_the_industry_block(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        named, industry = slice(0, K_CHAR), slice(K_CHAR, K_CHAR + N_INDUSTRY_COLS)
        pca = slice(K_CHAR + N_INDUSTRY_COLS, fit.K)
        assert np.abs(F[named, industry]).max() == 0.0
        assert np.abs(F[industry, pca]).max() == 0.0
        block = F[industry, industry].copy()
        np.fill_diagonal(block, 0.0)
        assert np.abs(block).max() == 0.0
        assert np.all(np.diag(F[industry, industry]) > 0)

    def test_industry_cov_full_keeps_the_covariances(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4, industry_cov="full")
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        named, industry = slice(0, K_CHAR), slice(K_CHAR, K_CHAR + N_INDUSTRY_COLS)
        assert np.abs(F[named, industry]).max() > 0.0

    def test_the_vix_exponent_of_the_industry_block_is_gamma_named(self, data):
        """They are named factors; only their *covariance* is restricted."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        vix = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75)
        g = vix.exponents(fit)
        assert np.all(g[:K_CHAR + N_INDUSTRY_COLS] == 1.25)
        assert np.all(g[K_CHAR + N_INDUSTRY_COLS:] == 0.75)

    def test_the_vix_estimator_keeps_the_industry_block_diagonal(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4)
        vix = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75)
        vix.prepare(data)
        F = vix.estimate(fit, fit.factor_returns.index[-1])
        industry = slice(K_CHAR, K_CHAR + N_INDUSTRY_COLS)
        assert np.abs(F[slice(0, K_CHAR), industry]).max() == 0.0
        block = F[industry, industry].copy()
        np.fill_diagonal(block, 0.0)
        assert np.abs(block).max() == 0.0

    def test_a_fit_with_no_labels_is_labelled_by_position(self, data):
        """Backward compatibility: a two-block fit built before labels existed
        keeps the treatment the index-keyed version gave it."""
        _, fit, _ = _fit(data, n_factors=4)
        fit.block_labels = None
        assert [label for _sl, _d, label in fit.labeled_blocks] == ["named", "pca"]
        vix = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75)
        g = vix.exponents(fit)
        assert np.all(g[:K_CHAR] == 1.25) and np.all(g[K_CHAR:] == 0.75)


class TestCalmExponentByBlock:
    """The calm-side exponent is the one dial that tells the three blocks apart.

    The body exponent is ``gamma_named`` over both blocks of named factors
    (above). The calm side is not: the sub-industry dummies are *under*-
    forecast in calm weeks where the market is over-forecast, so the
    steepening that fixes the one makes the other worse. Since 2026-09-20 the
    schema default is therefore ``gamma_calm_named: 2.5`` with
    ``gamma_calm_industry`` and ``gamma_calm_pca`` left None — no calm term at
    all on those two, which keep one straight line on both sides of the knot.
    """

    @staticmethod
    def _slices():
        K_char = K_CHAR + N_INDUSTRY_COLS
        return slice(0, K_CHAR), slice(K_CHAR, K_char), slice(K_char, None)

    def test_the_default_spec_steepens_the_named_block_and_nothing_else(self, data):
        _, fit, _ = _fit_industries(data, n_factors=4)
        est = build_factor_cov("vix", FactorCovSpec())
        named, industry, pca = self._slices()
        g, g_calm = est.exponents(fit), est.calm_exponents(fit)

        assert np.all(g_calm[named] == 2.5)
        # "No calm term" is the calm exponent resolving to the block's own g_k,
        # which makes the hinge identically zero — not a zero exponent.
        assert np.array_equal(g_calm[industry], g[industry])
        assert np.array_equal(g_calm[pca], g[pca])
        assert np.all(g_calm[industry] == 1.25) and np.all(g_calm[pca] == 0.75)

    def test_composing_the_default_covariance_spec_gives_the_same_split(self, data):
        """Not just the estimator: what `presets.compose` builds from the spec."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        est = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(n_factors=4))).factor_cov
        named, industry, pca = self._slices()
        assert np.all(est.calm_exponents(fit)[named] == 2.5)
        assert np.array_equal(est.calm_exponents(fit)[industry],
                              est.exponents(fit)[industry])
        assert np.array_equal(est.calm_exponents(fit)[pca],
                              est.exponents(fit)[pca])

    def test_a_calm_window_discounts_the_named_block_only(self, data):
        """r < 1: the named variances fall further than the linear response."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        named, industry, pca = self._slices()
        date = fit.factor_returns.index[-1]

        def build(**kw):
            est = VixScaledFactorCov(gamma=1.0, gamma_named=1.25,
                                     gamma_pca=0.75, **kw)
            est.prepare(data)
            return est

        linear, calm = build(), build(gamma_calm_named=2.5)
        assert linear.ratio(fit, date) < 1.0, "fixture VIX must end below its median"
        F_lin, F_calm = linear.estimate(fit, date), calm.estimate(fit, date)
        assert np.all(np.diag(F_calm)[named] < np.diag(F_lin)[named])
        assert np.allclose(np.diag(F_calm)[industry], np.diag(F_lin)[industry])
        assert np.allclose(np.diag(F_calm)[pca], np.diag(F_lin)[pca])

    def test_gamma_calm_industry_reaches_the_industry_block_when_set(self, data):
        """The dial exists; it is only its *default* that is off."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        est = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75,
                                 gamma_calm_named=2.5, gamma_calm_industry=0.5)
        named, industry, _pca = self._slices()
        assert np.all(est.calm_exponents(fit)[named] == 2.5)
        assert np.all(est.calm_exponents(fit)[industry] == 0.5)

    def test_the_tail_resolves_over_the_same_three_blocks(self, data):
        """``gamma_tail_*`` mirrors ``gamma_calm_*``, block for block."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        est = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75,
                                 gamma_tail=3.0, gamma_tail_industry=1.25)
        named, industry, pca = self._slices()
        tail = est.tail_exponents(fit)
        assert np.all(tail[named] == 3.0) and np.all(tail[pca] == 3.0)
        assert np.all(tail[industry] == 1.25)      # its own, back to its g_k

    def test_meta_reports_a_scale_per_labelled_block(self, data):
        """Three blocks with three different exponents, three diagnostics columns."""
        _, fit, _ = _fit_industries(data, n_factors=4)
        est = build_factor_cov("vix", FactorCovSpec())
        est.prepare(data)
        meta = est.meta(fit, fit.factor_returns.index[-1])
        assert {"vix_scale_named", "vix_scale_industry",
                "vix_scale_pca"} <= set(meta)
        assert "vix_scale" not in meta
        # industry and pca are on their plain lines; named is steeper, so in a
        # calm window its log scale is the most negative of the three.
        assert meta["vix_scale_named"] < meta["vix_scale_industry"]


class TestIndustryPanelCache:
    def test_the_key_separates_the_options(self, data):
        """A panel built with the block on must never be served to a run
        without it, or vice versa."""
        date = data["weekly_ret"].index[-1]
        base = dict(date=date, tickers=["A", "B"], styles=BASE_STYLES,
                    beta_shrink=0.5, max_return=1.0)
        off = characteristic_panel.panel_cache_key(**base, classification="sec")
        on = characteristic_panel.panel_cache_key(**base, classification="sec",
                                                  industries=True)
        coarser = characteristic_panel.panel_cache_key(
            **base, classification="sec", industries=True, industry_min_members=8)
        rates = characteristic_panel.panel_cache_key(**base, classification="sec",
                                                     rates="abc")
        assert len({off, on, coarser, rates}) == 4

    def test_the_classification_digest_moves_with_the_industries(self, data):
        constituents = data["constituents"]
        reclassified = constituents.copy()
        reclassified.loc[reclassified.index[0], "industry"] = "Something Else"
        digest = characteristic_panel.classification_digest
        assert digest(constituents, False) == digest(reclassified, False)
        assert digest(constituents, True) != digest(reclassified, True)

    def test_a_date_is_still_computed_once(self, data, monkeypatch):
        calls = _counting_compute(monkeypatch)
        model = CharacteristicFactorModel(n_factors=0, industries=True,
                                          industry_min_members=MIN_MEMBERS)
        model.prepare(data, cache={})
        weekly = data["weekly_ret"]
        model.fit(weekly.iloc[-T_WINDOW:])
        model.fit(weekly.iloc[-T_WINDOW - 1:-1])
        # Two windows one week apart, T_WINDOW + 1 dates between them, plus
        # the one before the earlier window that the lagged timing reads.
        assert len(calls) == T_WINDOW + 2
        assert len(set(calls)) == len(calls)


# ---------------------------------------------------------------------------
# Columns that switch on and off: the live mask and the variance around it
# ---------------------------------------------------------------------------

# The Oil Majors sub-industry has exactly MIN_MEMBERS names in the fixture, so
# removing one of them from a week's cross-section takes it below the threshold
# and its column all-zero for that week. ``flickering`` does that on every
# other week of the training window, which is the real artefact in miniature:
# a sub-industry that exists in some weeks of a window and not in others.
FLICKER_TICKER = "TICK012"          # one of the three Oil Majors
FLICKER_COLUMN = "ind_Oil_Majors"
# A sub-industry that covers its whole sector is never estimable at all
# (``live_industries``), so this column is dead in every week of every window.
NEVER_LIVE_COLUMN = "ind_Electric_Utilities"


@pytest.fixture(scope="module")
def flickering():
    """A data dict where one sub-industry column is live on alternate weeks."""
    data = _make_data()
    weekly = data["weekly_ret"]
    weekly.loc[weekly.index[-T_WINDOW::2], FLICKER_TICKER] = np.nan
    return data


def _live_fit(data, **kw):
    kw.setdefault("n_factors", 3)
    return _fit_industries(data, **kw)


class TestLiveMask:
    def test_the_mask_records_which_weeks_each_column_existed(self, flickering):
        _, fit, _ = _live_fit(flickering)
        assert fit.factor_live.shape == (T_WINDOW, fit.K)
        live = pd.DataFrame(fit.factor_live, columns=fit.names)

        # The market, the styles and the populated sectors are always there.
        assert live["market"].all()
        assert live[BASE_STYLES].to_numpy().all()
        assert live[f"sector_{SECTORS[0]}"].all()
        # A sector with nobody in it is dead in every week...
        assert not live["sector_Materials"].any()
        # ...as is a sub-industry that is only ever its own sector.
        assert not live[NEVER_LIVE_COLUMN].any()
        # The residual PCA block is fitted on the whole window.
        assert live[[n for n in fit.names if n.startswith("ResidPC")]].to_numpy().all()

        # And the flickering column is live exactly on the weeks the third
        # Oil Major had a return.
        flicker = live[FLICKER_COLUMN].to_numpy()
        expected = flickering["weekly_ret"][FLICKER_TICKER].iloc[-T_WINDOW:].notna()
        assert np.array_equal(flicker, expected.to_numpy())
        assert factor_cov.MIN_LIVE_WEEKS <= flicker.sum() < T_WINDOW

    def test_a_dead_week_is_a_structural_zero(self, flickering):
        """The mask says what the factor return already shows: exactly 0."""
        _, fit, _ = _live_fit(flickering)
        f = fit.factor_returns[FLICKER_COLUMN].to_numpy()
        dead = ~fit.factor_live[:, fit.names.index(FLICKER_COLUMN)]
        assert np.all(f[dead] == 0.0)
        assert np.abs(f[~dead]).min() > 0.0

    def test_a_model_whose_columns_never_die_reports_nothing_to_correct(self, data):
        """The default path: ``live_block`` is None for every block, which is
        what keeps the correction a no-op bit for bit."""
        _, fit, _ = _fit(data, n_factors=3)
        assert fit.factor_live is not None
        for sl, _diagonal in fit.blocks:
            if sl.start == 0:
                continue                    # the named block *does* hold empty sectors
            assert fit.live_block(sl) is None

    def test_live_now_is_the_window_end_row(self, flickering):
        _, fit, _ = _live_fit(flickering)
        assert np.array_equal(fit.live_now, fit.factor_live[-1])
        _, plain, _ = _fit(_make_data(), n_factors=0)
        plain.factor_live = None
        assert plain.live_now is None


class TestLiveVariances:
    def test_a_diagonal_block_is_estimated_on_the_live_weeks(self, flickering):
        _, fit, _ = _live_fit(flickering)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])

        j = fit.names.index(FLICKER_COLUMN)
        f = fit.factor_returns.to_numpy()[:, j]
        live = fit.factor_live[:, j]
        # ``_ensure_psd`` lifts the whole diagonal by its 1e-8 floor.
        assert F[j, j] == pytest.approx(np.var(f[live], ddof=1), abs=2e-8)
        # ...which is materially larger than the padded estimate it replaces:
        # the dead weeks contribute exactly 0, so the padded variance is
        # roughly (T_live / T) of the live one.
        padded = float(np.cov(f))
        assert F[j, j] > 1.5 * padded
        assert padded / F[j, j] == pytest.approx(live.mean(), rel=0.2)

    def test_an_always_live_column_is_untouched(self, flickering):
        """Only the columns with a dead week move; the rest of the block is
        the plain sample variance it always was."""
        _, fit, _ = _live_fit(flickering)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        j = fit.names.index("ind_Oil_Services")
        assert fit.factor_live[:, j].all()
        f = fit.factor_returns.to_numpy()[:, j]
        assert F[j, j] == pytest.approx(float(np.cov(f)), abs=2e-8)

    def test_a_column_with_no_live_week_is_pooled_not_zeroed(self, flickering):
        """The padded series is all zeros, so the plain sample variance would
        be 0 — a factor the optimizer would read as riskless. It takes the
        block's median instead; its exposure column is zero at the window end
        either way, so this is about not leaving a hole in F."""
        _, fit, _ = _live_fit(flickering)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        j = fit.names.index(NEVER_LIVE_COLUMN)
        industry = fit.blocks[1][0]
        assert not fit.factor_live[:, j].any()
        assert np.abs(fit.factor_returns[NEVER_LIVE_COLUMN]).max() == 0.0
        estimable = [i for i in range(industry.start, industry.stop)
                     if fit.factor_live[:, i].sum() >= factor_cov.MIN_LIVE_WEEKS]
        assert F[j, j] == pytest.approx(np.median([F[i, i] for i in estimable]),
                                        abs=2e-8)
        assert F[j, j] > 0

    def test_a_full_block_is_left_alone(self, flickering):
        """A dead column of a *full* block would need a pairwise-complete
        covariance, which need not be PSD; the named block keeps its
        whole-window estimate, empty sector columns and all."""
        _, fit, _ = _live_fit(flickering)
        named = fit.blocks[0][0]
        fr = fit.factor_returns.to_numpy()
        F = np.zeros((fit.K, fit.K))
        F[named, named] = np.cov(fr[:, named].T)
        before = F[named, named].copy()
        factor_cov.apply_live_weeks(F, fit)
        assert np.array_equal(F[named, named], before)
        # The block really does hold dead columns — this is the case being
        # deliberately left alone, not a vacuous check.
        assert not fit.factor_live[:, named].all()

    def test_the_ewma_path_reweights_the_live_weeks(self, flickering):
        """The decay is still measured from the end of the *window*, not from
        the end of the column's own live subsequence."""
        _, fit, _ = _live_fit(flickering)
        half_life = 13
        F = EwmaFactorCov(half_life=half_life).estimate(
            fit, fit.factor_returns.index[-1])

        j = fit.names.index(FLICKER_COLUMN)
        f = fit.factor_returns.to_numpy()[:, j]
        live = fit.factor_live[:, j]
        w = factor_cov.ewma_weights(T_WINDOW, half_life)[live]
        x = f[live]
        expected = np.average((x - np.average(x, weights=w)) ** 2, weights=w)
        assert F[j, j] == pytest.approx(expected, abs=2e-8)
        assert F[j, j] > 1.5 * factor_cov.ewma_cov(fit.factor_returns.values,
                                                   half_life)[j, j]

    def test_the_vix_estimator_scales_the_live_variance(self, flickering):
        """``vix`` multiplies the base estimate, so it inherits the repair."""
        _, fit, _ = _live_fit(flickering)
        date = fit.factor_returns.index[-1]
        vix = VixScaledFactorCov(gamma=1.0, gamma_named=1.25, gamma_pca=0.75)
        vix.prepare(flickering)
        F = vix.estimate(fit, date)
        base = SampleFactorCov().estimate(fit, date)

        j = fit.names.index(FLICKER_COLUMN)
        r = vix.ratio(fit, date)
        assert F[j, j] == pytest.approx(base[j, j] * r ** 1.25, abs=2e-8)

    def test_a_column_with_too_few_live_weeks_takes_the_block_median(self):
        """One live week is not a sample, and the padded estimate that would
        otherwise stand in for it is orders of magnitude too small. The block's
        own median is the reference class."""
        rng = np.random.RandomState(0)
        fr = rng.randn(40, 4) * 0.01
        live = np.ones((40, 4), dtype=bool)
        live[:, 3] = False
        live[-1, 3] = True                      # one live week out of forty
        out = factor_cov.live_variances(fr, live, min_weeks=26)
        assert np.allclose(out[:3], fr[:, :3].var(axis=0, ddof=1))
        assert out[3] == pytest.approx(np.median(out[:3]))

    def test_nothing_to_pool_toward_reports_nan(self):
        """No column of the block clears the minimum: the caller keeps the
        base estimate rather than inventing a level."""
        fr = np.array([[1.0, 2.0], [0.0, 3.0], [2.0, 4.0]])
        live = np.array([[True, False], [False, False], [True, True]])
        assert np.isnan(factor_cov.live_variances(fr, live, min_weeks=26)).all()
        # ...and with the minimum relaxed, each column is its own live sample.
        out = factor_cov.live_variances(fr, live, min_weeks=2)
        assert out[0] == pytest.approx(np.var([1.0, 2.0], ddof=1))
        assert out[1] == pytest.approx(out[0])  # one live week -> the median


# ---------------------------------------------------------------------------
# The same repair on the GARCH bases, which fit on daily data
# ---------------------------------------------------------------------------

def _flicker_data(dead_weeks):
    """A data dict where the Oil Majors column is dead on ``dead_weeks``.

    ``dead_weeks`` indexes *positions within the training window*, so a slice
    is the readable way to say "every other week", "all but the last three" or
    "the last one".
    """
    data = _make_data()
    weekly = data["weekly_ret"]
    weekly.loc[weekly.index[-T_WINDOW:][dead_weeks], FLICKER_TICKER] = np.nan
    return data


def _daily_window(data, train_weekly):
    """The daily rows of a weekly window, cut the way ``select_window`` cuts them."""
    daily = data["daily_ret"]
    mask = daily.index <= train_weekly.index[-1]
    before = daily.index[daily.index <= train_weekly.index[0]]
    if len(before):
        mask &= daily.index >= before[-1]
    return daily.loc[mask]


def _garch_window(dead_weeks, **kw):
    """A fit with one flickering sub-industry, plus its daily inputs.

    Returns ``(data, fit, date, train_daily, daily_factors, live)`` — everything
    the GARCH bases are handed, so a test can compare what they did with what a
    single column fitted on its own live days gives.
    """
    data = _flicker_data(dead_weeks)
    _, fit, train_weekly = _live_fit(data, **kw)
    train_daily = _daily_window(data, train_weekly)
    daily_factors = pd.DataFrame(fit.daily_factor_returns(train_daily),
                                 index=train_daily.index, columns=fit.names)
    return (data, fit, train_weekly.index[-1], train_daily, daily_factors,
            fit.live_days(train_daily.index))


def _ogarch(data, fit, date, train_daily):
    est = factor_cov.OGarchFactorCov()
    est.prepare(data, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return est.estimate(fit, date, train_daily)


class TestLiveDays:
    """``FactorFit.live_days``: the weekly mask, on the daily calendar."""

    def test_a_dead_day_is_a_structural_zero_too(self):
        """The mask and the daily factor returns agree day for day, which is
        what makes it the right thing to fit a GARCH on."""
        _, fit, _, _, daily_factors, live = _garch_window(slice(0, None, 2))
        assert live.shape == daily_factors.shape
        j = fit.names.index(FLICKER_COLUMN)
        f = daily_factors[FLICKER_COLUMN].to_numpy()
        assert np.all(f[~live[:, j]] == 0.0)
        assert np.abs(f[live[:, j]]).max() > 0.0
        # A whole live week's worth of days, not a rounding of one.
        assert live[:, j].sum() == pytest.approx(
            fit.factor_live[:, j].sum() * len(live) / T_WINDOW, rel=0.1)

    def test_a_model_whose_columns_never_die_reports_nothing(self, data):
        """None is "every day, every column", which is what keeps the GARCH
        path bit-identical for every factor model but this one."""
        _, fit, train_weekly = _fit(data, n_factors=3, industries=False)
        daily = _daily_window(data, train_weekly)
        fit.factor_live = np.ones((T_WINDOW, fit.K), dtype=bool)
        assert fit.live_days(daily.index) is None
        fit.factor_live = None
        assert fit.live_days(daily.index) is None


class TestLiveDayGarchVariances:
    def test_a_flickering_column_is_fitted_on_its_live_days(self):
        """The whole point: the GARCH sees the days the factor existed, and
        nothing else. Fitted on the padded series it sees half a window of
        exact zeros and forecasts less than half the variance."""
        _, fit, _, _, daily_factors, live = _garch_window(slice(0, None, 2))
        j = fit.names.index(FLICKER_COLUMN)
        with warnings.catch_warnings():
            # The *padded* fit divides by a zero conditional variance on the
            # all-dead columns -- one more symptom of what is being replaced.
            warnings.simplefilter("ignore")
            masked = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, live)
            padded = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, None)
            alone = factor_cov.fit_factor_garch(
                daily_factors.loc[live[:, j], [FLICKER_COLUMN]], 1, 1, 1, None)

        assert masked.fitted[j] and not masked.skipped[j]
        assert masked.next_var[j] == pytest.approx(alone.next_var[0])
        # The dead weeks contribute exactly 0, so the padded fit is diluted by
        # roughly the live fraction -- the daily twin of ``live_variances``.
        assert padded.next_var[j] < 0.75 * masked.next_var[j]

    def test_a_flickering_column_keeps_its_own_variance(self):
        """It has a live sample, so it is not pooled: ``ogarch`` reports the
        scaled forecast of the fit above, not the block median."""
        data, fit, date, train_daily, daily_factors, live = _garch_window(
            slice(0, None, 2))
        F = _ogarch(data, fit, date, train_daily)
        j = fit.names.index(FLICKER_COLUMN)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, live)
        scale = factor_cov.OGarchFactorCov()._scales(
            fit.factor_returns.values, daily_factors.values)
        assert F[j, j] == pytest.approx(scale[j] * fits.next_var[j], abs=2e-8)

        industry = fit.blocks[1][0]
        median = np.median([F[i, i] for i in range(industry.start, industry.stop)])
        assert F[j, j] != pytest.approx(median)

    def test_too_few_live_days_takes_the_block_median(self):
        """Three live weeks is fifteen days, below ``MIN_LIVE_DAYS`` and below
        anything ``fit_garch_single`` would fit. No fit is attempted and the
        column takes its block's median, exactly as ``live_variances`` does on
        the weekly path."""
        data, fit, date, train_daily, daily_factors, live = _garch_window(
            slice(0, T_WINDOW - 3))
        j = fit.names.index(FLICKER_COLUMN)
        assert fit.live_now[j]                    # live at the window end...
        assert live[:, j].sum() < factor_cov.MIN_LIVE_DAYS   # ...and nowhere near enough

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, live)
        assert fits.skipped[j] and not fits.fitted[j]
        assert not fits.failed[j]                 # skipped, not a failure to warn about

        F = _ogarch(data, fit, date, train_daily)
        assert F[j, j] == pytest.approx(_block_median(F, fit, j), abs=2e-8)
        assert F[j, j] > 0

    def test_a_column_dead_at_the_window_end_takes_the_block_median(self):
        """Its GARCH converged -- 59 of 60 weeks are live -- but F is a forecast
        about the factors the model holds at T and this one is not among them.
        The block median is a placeholder that is neither a structural zero nor
        a number the optimizer can arbitrage."""
        data, fit, date, train_daily, daily_factors, live = _garch_window(
            slice(T_WINDOW - 1, None))
        j = fit.names.index(FLICKER_COLUMN)
        assert not fit.live_now[j]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, live)
        assert fits.fitted[j]                     # the fit itself is fine
        assert not factor_cov.usable_columns(fit, fits)[j]

        F = _ogarch(data, fit, date, train_daily)
        assert F[j, j] == pytest.approx(_block_median(F, fit, j), abs=2e-8)

    def test_a_never_live_column_is_not_the_psd_floor(self):
        """The bug this replaces: an all-dead column's daily factor returns are
        every one of them exactly zero, the GARCH forecast comes back at the
        1e-8 floor ``_ensure_psd`` leaves, and the risk diagnostics scored a
        real squared factor return against it on the weeks the column came
        back. ``Factor Bias Max`` 327."""
        data, fit, date, train_daily, _, _ = _garch_window(slice(0, None, 2))
        F = _ogarch(data, fit, date, train_daily)
        j = fit.names.index(NEVER_LIVE_COLUMN)
        assert not fit.factor_live[:, j].any()
        assert F[j, j] == pytest.approx(_block_median(F, fit, j), abs=2e-8)
        assert F[j, j] > 1e-6

    def test_a_full_block_is_left_alone(self):
        """Same rule as ``apply_live_weeks``: only diagonal-only blocks are
        repaired. The named block holds dead columns (five empty sectors) and
        keeps whatever its GARCH said."""
        _, fit, _, _, _, live = _garch_window(slice(0, None, 2))
        named = fit.blocks[0][0]
        assert not fit.factor_live[:, named].all()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits = factor_cov.fit_factor_garch(
                pd.DataFrame(np.zeros((1, fit.K)), columns=fit.names), 1, 1, 1)
        var = np.arange(1.0, fit.K + 1)
        usable = factor_cov.usable_columns(fit, fits)
        out = factor_cov.apply_live_days(var, fit, usable)
        assert np.array_equal(out[named], var[named])


def _block_median(F: np.ndarray, fit, j: int) -> float:
    """The median variance of the diagonal-only block column ``j`` sits in."""
    for sl, diagonal_only in fit.blocks:
        if diagonal_only and sl.start <= j < sl.stop:
            return float(np.median(np.diag(F)[sl]))
    raise AssertionError(f"column {j} is not in a diagonal-only block")


class TestLiveDayDccCorrelations:
    """DCC is fitted inside the full blocks, on the columns that have a fit."""

    def _pieces(self):
        data, fit, date, train_daily, daily_factors, live = _garch_window(
            slice(0, None, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits = factor_cov.fit_factor_garch(daily_factors, 1, 1, 1, live)
        F_ewma = factor_cov.ewma_cov(fit.factor_returns.values,
                                     factor_cov.DEFAULT_HALF_LIFE)
        usable = factor_cov.usable_columns(fit, fits)
        R = factor_cov.DCCFactorCov()._correlations(fit, fits, F_ewma, usable)
        return data, fit, date, train_daily, fits, F_ewma, usable, R

    def test_the_recursion_runs_on_the_named_block_alone(self):
        _, fit, _, _, fits, _, usable, R = self._pieces()
        named = fit.blocks[0][0]
        columns = np.flatnonzero(usable[named]) + named.start
        assert 1 < len(columns) < named.stop - named.start   # some named columns are dead
        expected = factor_cov.dcc_correlation_forecast(fits.std_resid[:, columns])
        assert np.allclose(R[np.ix_(columns, columns)], expected)

    def test_dead_columns_get_zero_correlation_with_everything(self):
        _, fit, _, _, _, _, usable, R = self._pieces()
        assert np.isfinite(R).all()
        for j in np.flatnonzero(~usable):
            row = R[j].copy()
            assert row[j] == 1.0
            row[j] = 0.0
            assert not row.any()

    def test_a_diagonal_only_block_never_enters_the_fit(self):
        """Its correlations are discarded by ``_apply_blocks`` whatever the DCC
        says, so estimating them only distorts the (a, b) the kept entries are
        built from."""
        _, fit, _, _, _, _, _, R = self._pieces()
        for sl, diagonal_only in fit.blocks:
            if diagonal_only:
                assert np.array_equal(R[sl, sl], np.eye(sl.stop - sl.start))

    def test_the_parameters_are_actually_estimated(self):
        """Before the restriction they were not. An all-dead column's
        standardized residuals are all zero, ``np.corrcoef`` gives its row of
        ``Qbar`` NaN, every log-likelihood comes back -inf, and the optimiser
        stops at its (0.02, 0.95) start point reporting success. The named
        block's DCC correlations are visibly not the EWMA ones it would
        otherwise have fallen back to."""
        _, fit, _, _, fits, F_ewma, usable, R = self._pieces()
        named = fit.blocks[0][0]
        columns = np.flatnonzero(usable[named]) + named.start
        assert np.isfinite(np.corrcoef(fits.std_resid[:, columns], rowvar=False)).all()
        ewma_R = factor_cov.correlation_from_cov(F_ewma[np.ix_(columns, columns)])
        assert np.abs(R[np.ix_(columns, columns)] - ewma_R).max() > 0.05

    def test_dcc_and_ogarch_still_share_their_variances(self):
        data, fit, date, train_daily, _, _, _, _ = self._pieces()
        dcc = factor_cov.DCCFactorCov()
        dcc.prepare(data, {})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            F_dcc = dcc.estimate(fit, date, train_daily)
        F_ogarch = _ogarch(data, fit, date, train_daily)
        assert np.allclose(np.diag(F_dcc), np.diag(F_ogarch))
        assert not np.allclose(F_dcc, F_ogarch)


class TestDeadFactorDiagnostics:
    def _estimate(self, flickering):
        """A ``CovEstimate`` for the window end, as ``composite`` builds it."""
        from pipeline.estimation.base import CovEstimate
        model, fit, train_weekly = _live_fit(flickering)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        N = len(fit.universe)
        est = CovEstimate(
            B=np.asarray(fit.loadings), F=F, D_diag=np.full(N, 1e-4),
            factor_returns=fit.factor_returns.values,
            loadings=np.asarray(fit.loadings), universe=fit.universe,
            K_primary=fit.K_primary, factor_live=fit.live_now,
            _realized_factor_fn=fit.realize_factor_returns,
        )
        return est, fit, train_weekly

    def test_a_dead_factor_is_nan_in_the_diagnostics_row(self, flickering):
        from pipeline.backtest import risk_diagnostics_row
        est, fit, train_weekly = self._estimate(flickering)
        N = len(fit.universe)
        w = np.full(N, 1.0 / N)
        Sigma = est.B @ est.F @ est.B.T + np.diag(est.D_diag)
        row = risk_diagnostics_row(train_weekly.index[-1], 0, N, est, Sigma, w,
                                   train_weekly.iloc[-1].to_numpy())

        dead = fit.names.index(NEVER_LIVE_COLUMN) + 1
        assert np.isnan(row[f"pred_var_factor_{dead}"])
        assert np.isnan(row[f"realized_var_factor_{dead}"])
        # A live factor still reports both, and the predicted one is F's own
        # diagonal entry.
        live = fit.names.index("market") + 1
        assert row[f"pred_var_factor_{live}"] == pytest.approx(est.F[live - 1, live - 1])
        assert np.isfinite(row[f"realized_var_factor_{live}"])

    def test_an_empty_sector_column_is_dead_too(self, data):
        """The rule is about columns, not about the industry block: six of the
        twelve sector columns are empty in the fixture, and a sector with
        nobody in it has the same structural zero a pooled sub-industry has.
        (On the real universe every sector column is live in every week, which
        is why the default path's diagnostics are unchanged.)"""
        from pipeline.backtest import risk_diagnostics_row
        from pipeline.estimation.base import CovEstimate
        _, fit, train_weekly = _fit(data, n_factors=3)
        F = SampleFactorCov().estimate(fit, fit.factor_returns.index[-1])
        N = len(fit.universe)
        est = CovEstimate(
            B=np.asarray(fit.loadings), F=F, D_diag=np.full(N, 1e-4),
            loadings=np.asarray(fit.loadings), universe=fit.universe,
            K_primary=fit.K_primary, factor_live=fit.live_now,
            _realized_factor_fn=fit.realize_factor_returns,
        )
        w = np.full(N, 1.0 / N)
        Sigma = est.B @ est.F @ est.B.T + np.diag(est.D_diag)
        row = risk_diagnostics_row(train_weekly.index[-1], 0, N, est, Sigma, w,
                                   train_weekly.iloc[-1].to_numpy())
        empty = fit.names.index("sector_Materials") + 1
        assert np.isnan(row[f"pred_var_factor_{empty}"])
        populated = fit.names.index(f"sector_{SECTORS[0]}") + 1
        assert np.isfinite(row[f"pred_var_factor_{populated}"])
        assert all(np.isfinite(row[f"pred_var_factor_{k}"])
                   for k in range(1, fit.K_primary + 1) if fit.live_now[k - 1])


# ---------------------------------------------------------------------------
# The defaults themselves
# ---------------------------------------------------------------------------

class TestTheDefaults:
    """What a spec that names nothing gets, as of 2026-09-19.

    Every other class in this file pins its columns (``_fit``), so this is the
    one place the *defaults* are asserted: the GICS sub-industry block on, all
    five styles including ``rate_beta``, and the sub-industry block's own
    diagonal-only slice of F.
    """

    def test_a_bare_model_takes_every_default_column(self, data):
        """K = market + 12 sectors + 5 styles + sub-industries + residual PCs.

        The sub-industry count is the only data-dependent term: it is however
        many sub-industries clear ``DEFAULT_INDUSTRY_MIN_MEMBERS`` in
        ``constituents``, which on the real S&P 500 table is 38 and gives
        K_char = 1 + 12 + 5 + 38 = 56 (plus k = 5, so K = 61). The fixture's
        table is smaller, so the count is computed from it rather than
        hardcoded -- what is being checked is the arithmetic, not the universe.
        """
        labels, _ = industry_column_set(data["constituents"],
                                        DEFAULT_INDUSTRY_MIN_MEMBERS)
        model = CharacteristicFactorModel()          # no arguments at all
        model.prepare(data)

        K_char = 1 + N_SECTOR_COLS + len(DEFAULT_STYLES) + len(labels)
        assert model.n_factors == K_char + 5         # n_factors default k = 5

        fit = model.fit(data["weekly_ret"].iloc[-T_WINDOW:])
        assert fit.K == K_char + 5
        assert fit.names[0] == "market"
        assert fit.names[K_char - len(labels) - len(DEFAULT_STYLES):
                         K_char - len(labels)] == DEFAULT_STYLES
        assert all(n.startswith("ind_") for n in fit.names[K_char - len(labels):K_char])

    def test_the_sub_industries_get_their_own_diagonal_block_of_F(self, data):
        """Three blocks by default: named, industry (diagonal), pca (diagonal)."""
        labels, _ = industry_column_set(data["constituents"],
                                        DEFAULT_INDUSTRY_MIN_MEMBERS)
        model = CharacteristicFactorModel(n_factors=3)
        model.prepare(data)
        fit = model.fit(data["weekly_ret"].iloc[-T_WINDOW:])

        K_named = 1 + N_SECTOR_COLS + len(DEFAULT_STYLES)
        K_char = K_named + len(labels)
        assert fit.block_labels == ["named", "industry", "pca"]
        assert fit.blocks == [(slice(0, K_named), False),
                              (slice(K_named, K_char), True),
                              (slice(K_char, K_char + 3), True)]

    def test_the_default_needs_the_macro_panel_and_says_which_field_turns_it_off(
            self, data):
        """``rate_beta`` is the one default that needs more than returns + SPY."""
        model = CharacteristicFactorModel()
        with pytest.raises(ValueError, match="covariance.factor_model.styles"):
            model.prepare({k: v for k, v in data.items() if k != "macro"})

    def test_the_default_needs_the_industry_column_and_says_which_field_turns_it_off(
            self, data):
        model = CharacteristicFactorModel()
        thin = {**data, "constituents": data["constituents"].drop(columns=["industry"])}
        with pytest.raises(ValueError, match="covariance.factor_model.industries"):
            model.prepare(thin)

    def test_the_pre_2026_09_19_model_is_still_one_line_of_spec(self, data):
        """``industries: false`` + the four styles gives exactly K_char 17."""
        model = CharacteristicFactorModel(n_factors=5, industries=False,
                                          styles=BASE_STYLES)
        model.prepare(data)
        assert model.n_factors == K_CHAR + 5
