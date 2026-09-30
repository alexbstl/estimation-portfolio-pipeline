"""Stage D: the three stock-signal estimators and the quarterly SUE panel.

What is pinned here is what the pre-registration (``docs/stage_d_preregistration.md``)
promises about each signal, on synthetic data where the right answer is known:

* no value uses data dated after the rebalance date (and, for the SUE, after
  the filing it is dated by);
* residual momentum skips the last month, and reads the model's own residual;
* industry momentum skips the current week and weights by the caps at the start;
* earnings drift is live from the trading day after the filing for 60 trading
  days, then gone;
* ``mu`` is orthogonal to the risk model's exposures — every block for two of
  them, every block but the sub-industries for industry momentum.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.data.earnings import (company_quarters, split_factors,
                                    standardized_surprise)
from pipeline.estimation.base import CovEstimate
from pipeline.returns import build_return_estimator
from pipeline.returns.earnings_drift import live_sue, live_windows
from pipeline.returns.stock_signals import (characteristic_residuals,
                                            industry_return, robust_zscore)

# ---------------------------------------------------------------------------
# A hand-built characteristic estimate: names the model's convention would
# give, exposures and factor returns chosen, returns r = X f + e exactly.
# ---------------------------------------------------------------------------

NAMES = ["market", "sector_Energy", "sector_Financials", "momentum",
         "ind_Oil_Gas", "ind_Banks", "ResidPC1"]
T, N = 70, 30


def _synthetic(seed=0):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-03", periods=T, freq="W-FRI")
    tickers = [f"S{i:02d}" for i in range(N)]
    energy = np.arange(N) < N // 2
    X = np.zeros((N, len(NAMES)))
    X[:, 0] = 1.0
    X[:, 1] = energy
    X[:, 2] = ~energy
    X[:, 3] = rng.randn(N)
    X[:, 4] = energy & (np.arange(N) % 2 == 0)
    X[:, 5] = ~energy & (np.arange(N) % 2 == 0)
    X[:, 6] = rng.randn(N) * 0.1
    path = np.repeat(X[None], T, axis=0)
    f = rng.randn(T, len(NAMES)) * 0.01
    e = rng.randn(T, N) * 0.02
    r = np.einsum("tnk,tk->tn", path[:, :, :6], f[:, :6]) + e
    weekly = pd.DataFrame(r, index=dates, columns=tickers)
    est = CovEstimate(B=X, F=np.eye(len(NAMES)) * 1e-4,
                      D_diag=np.full(N, 4e-4) * (1 + rng.rand(N)),
                      factor_returns=f, loadings=X, exposures=path,
                      universe=tickers, K_primary=len(NAMES), factor_names=NAMES)
    return est, weekly, e


def _with_returns(est, weekly, rows, delta):
    """``weekly`` with ``delta`` added to the given rows, and the matching estimate."""
    changed = weekly.copy()
    changed.iloc[rows] += delta
    return est, changed


# ---------------------------------------------------------------------------
# The shared recipe
# ---------------------------------------------------------------------------

class TestRobustZscore:
    def test_one_enormous_value_does_not_collapse_the_rest(self):
        rng = np.random.RandomState(1)
        raw = rng.randn(500)
        base = robust_zscore(raw)
        spoiled = raw.copy()
        spoiled[0] = 1e6
        z = robust_zscore(spoiled)
        # The others keep their spread and their order; the outlier is clipped.
        assert np.corrcoef(base[1:], z[1:])[0, 1] > 0.99
        assert z[0] == pytest.approx(z.max())
        assert z.std() == pytest.approx(1.0)
        assert z.mean() == pytest.approx(0.0, abs=1e-12)

    def test_missing_values_are_the_mean(self):
        z = robust_zscore(np.array([1.0, np.nan, 3.0, 2.0, np.nan, 5.0]))
        assert z[1] == 0.0 and z[4] == 0.0
        assert z[[0, 2, 3, 5]].mean() == pytest.approx(0.0, abs=1e-12)

    def test_no_spread_is_all_zeros(self):
        assert (robust_zscore(np.full(10, 3.0)) == 0.0).all()


class TestOrthogonality:
    @pytest.mark.parametrize("method", ["residual_momentum", "earnings_drift"])
    def test_mu_is_orthogonal_to_every_exposure(self, method, tmp_path):
        est, weekly, _ = _synthetic()
        estimator = build_return_estimator(method, {})
        if method == "earnings_drift":
            estimator.surprises = live_windows(_surprise_rows(weekly.columns, weekly.index[-5]),
                                               pd.bdate_range("2019-01-01", "2022-12-31"), 60)
        mu = estimator.estimate(est, weekly, None, weekly.index[-1], 0).mu
        assert np.abs(mu).max() > 0
        assert np.abs(est.B.T @ mu).max() < 1e-12

    def test_industry_momentum_keeps_its_industry_bet(self):
        est, weekly, _ = _synthetic()
        estimator = build_return_estimator("industry_momentum", {"min_members": 3})
        estimator.prepare({"constituents": _constituents(weekly.columns),
                           "weekly_ret": weekly})
        mu = estimator.estimate(est, weekly, None, weekly.index[-1], 0).mu
        hedged = [j for j, name in enumerate(NAMES) if not name.startswith("ind_")]
        industry = [j for j, name in enumerate(NAMES) if name.startswith("ind_")]
        assert np.abs(est.B[:, hedged].T @ mu).max() < 1e-12
        assert np.abs(est.B[:, industry].T @ mu).max() > 1e-6


# ---------------------------------------------------------------------------
# 1. Residual momentum
# ---------------------------------------------------------------------------

class TestResidualMomentum:
    def test_the_residual_is_the_characteristic_models_own(self):
        est, weekly, e = _synthetic()
        resid, present = characteristic_residuals(est, weekly)
        assert np.allclose(resid, e)          # the residual PC is not taken out
        assert present.all()

    def test_formula_and_the_skipped_month(self):
        est, weekly, e = _synthetic()
        raw, _ = build_return_estimator("residual_momentum").raw_signal(
            est, weekly, weekly.index[-1])
        span = e[T - 53:T - 4]                # weeks t-52 .. t-4
        assert len(span) == 49
        assert np.allclose(raw, span.sum(axis=0) / span.std(axis=0, ddof=1))

        estimator = build_return_estimator("residual_momentum")
        for rows, moves in [(slice(T - 4, T), False),      # t-3 .. t: the skipped month
                            (slice(T - 5, T - 4), True),   # t-4: inside the span
                            (slice(T - 54, T - 53), False)]:  # t-53: before it
            _, changed = _with_returns(est, weekly, rows, 0.05)
            moved, _ = estimator.raw_signal(est, changed, weekly.index[-1])
            assert (not np.allclose(moved, raw)) == moves

    def test_a_name_needs_forty_weeks_in_the_regression(self):
        est, weekly, _ = _synthetic()
        path = est.exposures.copy()
        path[T - 53:T - 13, 0, :] = 0.0        # name 0 absent for 40 of the 49 weeks
        est.exposures = path
        raw, _ = build_return_estimator("residual_momentum").raw_signal(
            est, weekly, weekly.index[-1])
        assert np.isnan(raw[0]) and np.isfinite(raw[1:]).all()


# ---------------------------------------------------------------------------
# 2. Industry momentum
# ---------------------------------------------------------------------------

def _constituents(tickers):
    """Three sub-industries of ten names each."""
    return pd.DataFrame({"ticker": tickers, "sector": "Energy",
                         "industry": [f"ind{i % 3}" for i in range(len(tickers))]})


class TestIndustryMomentum:
    def _prepared(self, weekly, caps=None):
        estimator = build_return_estimator("industry_momentum", {"min_members": 5})
        estimator.prepare({"constituents": _constituents(weekly.columns),
                           "weekly_ret": weekly})
        estimator.market_caps = caps
        return estimator

    def test_cap_weighted_over_weeks_t26_to_t1_with_caps_at_t27(self):
        est, weekly, _ = _synthetic()
        caps = pd.DataFrame(np.random.RandomState(2).rand(T, N) * 100 + 1,
                            index=weekly.index, columns=weekly.columns)
        estimator = self._prepared(weekly, caps)
        raw, meta = estimator.raw_signal(est, weekly, weekly.index[-1])

        members = np.arange(N) % 3 == 0
        cumulative = (1 + weekly.iloc[T - 27:T - 1]).prod() - 1   # t-26 .. t-1
        weights = caps.iloc[T - 28][members]                       # t-27
        expected = (weights * cumulative[members]).sum() / weights.sum()
        assert np.allclose(raw[members], expected)
        assert meta["industries_cap_weighted"] == 3

        for rows, moves in [(slice(T - 1, T), False),        # week t: skipped
                            (slice(T - 27, T - 26), True),   # t-26: inside
                            (slice(T - 28, T - 27), False)]:  # t-27: before
            _, changed = _with_returns(est, weekly, rows, 0.05)
            moved, _ = estimator.raw_signal(est, changed, weekly.index[-1])
            assert (not np.allclose(moved, raw)) == moves

        later = caps.copy()
        later.iloc[T - 27:] *= 3.0 * np.arange(1, N + 1)   # caps after t-27: unused
        moved, _ = self._prepared(weekly, later).raw_signal(est, weekly, weekly.index[-1])
        assert np.allclose(moved, raw)

    def test_missing_caps_take_the_median_or_fall_back_to_equal(self):
        returns = np.array([[0.1, 0.2, -0.1]])
        value, how = industry_return(returns, np.array([1.0, np.nan, 3.0]))
        assert how == "cap"
        assert value == pytest.approx((1 * 0.1 + 2 * 0.2 + 3 * -0.1) / 6)
        value, how = industry_return(returns, np.full(3, np.nan))
        assert how == "equal" and value == pytest.approx(0.2 / 3)

    def test_small_sub_industries_have_no_value(self):
        est, weekly, _ = _synthetic()
        estimator = build_return_estimator("industry_momentum", {"min_members": 11})
        estimator.prepare({"constituents": _constituents(weekly.columns),
                           "weekly_ret": weekly})
        raw, _ = estimator.raw_signal(est, weekly, weekly.index[-1])
        assert np.isnan(raw).all()


# ---------------------------------------------------------------------------
# 3. Earnings drift: the live window
# ---------------------------------------------------------------------------

def _surprise_rows(tickers, filed):
    return pd.DataFrame({
        "ticker": list(tickers), "cik": 1, "end": filed - pd.Timedelta(days=40),
        "filed": filed, "eps": 1.0, "source": "eps", "seasonal_diff": 0.1,
        "sue": np.linspace(-2, 2, len(tickers)), "valid_from": pd.NaT, "valid_to": pd.NaT})


class TestEarningsDriftWindow:
    DAYS = pd.bdate_range("2021-01-01", periods=200)

    def _frame(self, rows):
        return live_windows(pd.DataFrame(rows).assign(
            cik=1, eps=1.0, source="eps", seasonal_diff=0.1), self.DAYS, 60)

    def test_live_from_the_next_trading_day_for_sixty(self):
        filed = self.DAYS[10]
        frame = self._frame([{"ticker": "A", "end": filed, "filed": filed, "sue": 1.5,
                              "valid_from": pd.NaT, "valid_to": pd.NaT}])
        at = lambda day: live_sue(frame, day, ["A"])["A"]
        assert np.isnan(at(self.DAYS[10]))           # the filing day itself
        assert at(self.DAYS[11]) == 1.5              # trading day 1
        assert at(self.DAYS[70]) == 1.5              # trading day 60
        assert np.isnan(at(self.DAYS[71]))           # trading day 61

    def test_the_latest_filing_wins_even_without_a_sue(self):
        rows = [{"ticker": "A", "end": self.DAYS[0], "filed": self.DAYS[5], "sue": 2.0,
                 "valid_from": pd.NaT, "valid_to": pd.NaT},
                {"ticker": "A", "end": self.DAYS[20], "filed": self.DAYS[30], "sue": np.nan,
                 "valid_from": pd.NaT, "valid_to": pd.NaT}]
        frame = self._frame(rows)
        assert live_sue(frame, self.DAYS[20], ["A"])["A"] == 2.0
        assert np.isnan(live_sue(frame, self.DAYS[40], ["A"])["A"])

    def test_outside_the_identity_window_there_is_no_value(self):
        frame = self._frame([{"ticker": "A", "end": self.DAYS[0], "filed": self.DAYS[5],
                              "sue": 2.0, "valid_from": pd.NaT,
                              "valid_to": self.DAYS[20]}])
        assert live_sue(frame, self.DAYS[15], ["A"])["A"] == 2.0
        assert np.isnan(live_sue(frame, self.DAYS[25], ["A"])["A"])


# ---------------------------------------------------------------------------
# The quarterly SUE panel
# ---------------------------------------------------------------------------

def _fact(start, end, filed, value, form="10-Q"):
    return {"start": str(start.date()), "end": str(end.date()), "filed": str(filed.date()),
            "val": value, "form": form}


def _facts(eps, shares, split_at=None, split=4.0, drop_eps=(), tag_q4=True):
    """Company facts for ``len(eps)`` calendar quarters from 2012.

    ``eps``/``shares`` are on one basis; from quarter ``split_at`` on they are
    *reported* on the post-split basis (EPS / split, shares x split), as a
    first report would be. The fourth quarter is tagged on its own when
    ``tag_q4``; otherwise only the fiscal year is, and it must be derived.
    Quarters in ``drop_eps`` have no EPS tag, only net income.
    """
    ends = pd.date_range("2012-03-31", periods=len(eps), freq="QE")
    eps_facts, share_facts, income_facts = [], [], []
    for q, end in enumerate(ends):
        scale = split if split_at is not None and q >= split_at else 1.0
        start = (end - pd.DateOffset(months=3)) + pd.Timedelta(days=1)
        filed = end + pd.Timedelta(days=40)
        form = "10-K" if end.month == 12 else "10-Q"
        count = shares[q] * scale
        if end.month != 12 or tag_q4:
            if q not in drop_eps:
                eps_facts.append(_fact(start, end, filed, eps[q] / scale, form))
            share_facts.append(_fact(start, end, filed, count, form))
            income_facts.append(_fact(start, end, filed, eps[q] * shares[q], form))
        if end.month == 12:
            year_start = pd.Timestamp(f"{end.year}-01-01")
            year = eps[q - 3:q + 1].sum() / scale
            eps_facts.append(_fact(year_start, end, filed, year, "10-K"))
            share_facts.append(_fact(year_start, end, filed, count, "10-K"))
    return {"facts": {"us-gaap": {
        "EarningsPerShareDiluted": {"units": {"USD/shares": eps_facts}},
        "NetIncomeLoss": {"units": {"USD": income_facts}},
        "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": share_facts}},
    }}}


def _filed_by(facts, date):
    """``facts`` as they stood on ``date``: every fact filed later removed."""
    out = {"facts": {"us-gaap": {}}}
    for concept, body in facts["facts"]["us-gaap"].items():
        out["facts"]["us-gaap"][concept] = {"units": {
            unit: [e for e in entries if pd.Timestamp(e["filed"]) <= date]
            for unit, entries in body["units"].items()}}
    return out


class TestEarningsPanel:
    EPS = 1.0 + np.random.RandomState(4).randn(24) * 0.2
    SHARES = np.full(24, 1e8)

    def test_a_split_is_not_a_surprise(self):
        plain = standardized_surprise(company_quarters(_facts(self.EPS, self.SHARES)))
        split = standardized_surprise(company_quarters(
            _facts(self.EPS, self.SHARES, split_at=13)))
        assert plain["sue"].notna().sum() >= 8
        assert np.allclose(plain["sue"], split["sue"], equal_nan=True)

    def test_the_fourth_quarter_is_derived_when_untagged(self):
        tagged = company_quarters(_facts(self.EPS, self.SHARES))
        derived = company_quarters(_facts(self.EPS, self.SHARES, tag_q4=False))
        assert (derived["source"] == "q4_derived").sum() == 6
        assert np.allclose(tagged["eps"], derived["eps"])

    def test_net_income_over_shares_when_eps_is_missing(self):
        quarters = company_quarters(_facts(self.EPS, self.SHARES, drop_eps=(5,)))
        row = quarters.iloc[5]
        assert row["source"] == "ni_over_shares"
        assert row["eps"] == pytest.approx(self.EPS[5])

    def test_every_sue_uses_only_what_was_filed_by_its_own_filing(self):
        facts = _facts(self.EPS, self.SHARES, split_at=10, tag_q4=False)
        full = standardized_surprise(company_quarters(facts))
        assert full["sue"].notna().sum() >= 8
        for _, row in full.dropna(subset=["sue"]).iterrows():
            known = _filed_by(facts, row["filed"])
            again = standardized_surprise(company_quarters(known)).set_index("end")["sue"]
            assert again[row["end"]] == pytest.approx(row["sue"])

    def test_split_factors_put_every_period_on_the_latest_basis(self):
        factors = split_factors(pd.Series([1e8, 1e8, np.nan, 4e8, 4e8]))
        assert list(factors) == [4.0, 4.0, 1.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# End to end: each estimator through the walk-forward loop
# ---------------------------------------------------------------------------

class TestWalkForward:
    @pytest.mark.parametrize("method", ["residual_momentum", "industry_momentum",
                                        "earnings_drift"])
    def test_runs_on_the_characteristic_risk_model(self, method, tmp_path):
        from pipeline.backtest import run_walk_forward
        from pipeline.estimation import build_covariance_estimator
        from pipeline.specs.schema import (BacktestSpec, ConstraintsSpec,
                                           CovarianceSpec, FactorModelSpec,
                                           IdiosyncraticSpec)
        from tests.conftest import SHORT_PANEL, price_panel
        from tests.test_characteristics import _make_data

        data = _make_data(n_tickers=36, t_history=150)
        data["universe"] = pd.Index(data["weekly_ret"].columns)
        data["prices"] = price_panel(data["daily_ret"])
        data["hist_constituents"] = None
        params = {}
        if method == "earnings_drift":
            path = tmp_path / "surprises.parquet"
            weekly = data["weekly_ret"]
            pd.concat([_surprise_rows(weekly.columns, day)
                       for day in weekly.index[50::6]]).to_parquet(path)
            params = {"surprises_path": str(path)}
        if method == "industry_momentum":
            params = {"min_members": 2}

        cov = build_covariance_estimator(CovarianceSpec(
            method="characteristic",
            factor_model=FactorModelSpec(method="characteristic", n_factors=2),
            idiosyncratic=IdiosyncraticSpec(method="sample")))
        bt = BacktestSpec(window_weeks=60, rebalance_freq=8, risk_aversion=3.0,
                          constraints=ConstraintsSpec(max_position=0.10,
                                                      factor_exp_limit=None),
                          eligibility=SHORT_PANEL)
        result = run_walk_forward(bt, data, tmp_path, cov,
                                  build_return_estimator(method, params),
                                  warmup_weeks=0, suppress_dpp_warning=True,
                                  label=method, verbose=False)
        assert np.allclose(result["oos_weights"].sum(axis=1).values, 1.0, atol=1e-6)
        mu = pd.read_parquet(tmp_path / "backtest" / "mu.parquet")
        assert (mu.abs().max(axis=1) > 0).all()
        assert not (tmp_path / "backtest" / "factor_forecast.parquet").exists()
