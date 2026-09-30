#!/usr/bin/env python
"""Quantile regression as a regime-shift detector: is the lower tail forecastable?

The regime layer (``pipeline/estimation/regime.py``, removed 2026-09-25) read one number, the VIX
ratio ``r_t = VIX_t / median(VIX, trailing 104 weeks)``, and asks whether it is
high. That is a statement about *variance*, and it is symmetric: a VIX ratio of
1.6 says the market is expected to move a lot, not in which direction the
distribution has stretched. Adrian, Boyarchenko and Giannone (2019, "Vulnerable
Growth") found the opposite shape in GDP: tight financial conditions push the
*lower* conditional quantile of future growth far down while the median and the
upper quantile barely move. If the same is true of equity factor returns, a
detector built on the conditional 10th percentile can see something the VIX
ratio cannot — the asymmetry — and, if its inputs are credit and the curve
rather than option prices, it may see it earlier.

This script measures whether that is so. It changes nothing in the pipeline.

The model
---------

For a target ``y_{t,h} = f_{t+1} + ... + f_{t+h}`` (the cumulative weekly
return of the characteristic model's market factor over the next ``h`` weeks)
and a state vector ``z_t`` known at ``t``, the linear conditional-quantile model
(Koenker and Bassett 1978) is

    Q_tau(y_{t,h} | z_t) = a_tau + b_tau' z_t

estimated by minimising the *pinball* (check) loss

    rho_tau(u) = u * (tau - 1[u < 0])

over the pairs. At ``tau = 0.5`` this is least absolute deviations; at
``tau = 0.1`` a residual below the line costs nine times what one above it
does, which is what pins the line at the 10th percentile. The loss is also the
scoring rule: pinball loss is *strictly consistent* for the tau-quantile (its
expectation is minimised only by the true quantile), so a lower out-of-sample
average is a better quantile forecast in the same sense that a lower squared
error is a better mean forecast. ``1 - L_model / L_uncond`` is Koenker and
Machado's R^1 read out of sample, the quantile analogue of an OOS R^2.

**The ABG signature** is a statement about the slopes across tau: if the state
predicts the tail and not the centre, ``|b_{0.10}|`` is large and ``b_{0.50}``
and ``b_{0.90}`` are small. A pure *volatility* state predicts a symmetric
widening instead: ``b_{0.10}`` and ``b_{0.90}`` of equal size and opposite
sign, ``b_{0.50}`` near zero. The two are told apart by the coefficient table.

The state
---------

``conditional_premia.macro_state`` exactly — the one the Stage B premia use:
``log(VIX / trailing-104w median)`` plus the 13-week changes of
``term_spread_10y2y``, ``hy_oas`` and ``treasury_10y``. Three restrictions of
it for attribution: ``vix`` (the log ratio alone — what the regime layer
already has), ``credit`` (the HY OAS change alone — the variable ABG's
financial conditions index is mostly made of, and the one that could plausibly
lead) and ``rates`` (the 10-year change alone, added once the full-state slopes
showed it was the variable carrying the lower tail).

Walk-forward
------------

Refit every 13 weeks on an expanding window. At a refit date ``T`` the usable
pairs are those with ``t + h <= T`` — the target must have been *realised* by
``T``, which for ``h = 13`` discards the last quarter of states. The state is
standardised with the mean and SD of its own history up to ``T``, and the
coefficients are held with those moments until the next refit, so
``b' z_t`` is always one set of units. (Linear quantile regression is
equivariant to an affine change of the regressors, so the standardisation moves
no forecast; it is there so that the coefficient table reads in SDs.) The first
refit needs 260 weeks of pairs at every horizon, which puts the first
out-of-sample forecast in spring 2017.

The unconditional baseline is the empirical tau-quantile of the same realised
pairs, updated every week — a stronger baseline than one held for 13 weeks,
and exactly what an intercept-only quantile regression would return.

The detector
------------

    d_t   = (q10_uncond(t) - q10(t)) / sd_t          sd_t = SD of y over the realised pairs
    iqr_t = (q90(t) - q10(t)) / (q90_uncond(t) - q10_uncond(t))

Sign convention: **higher ``d`` is more stress**, as with the VIX ratio — ``d =
+1`` says the conditional 10th percentile of the next ``h``-week market return
sits one unconditional SD below where it normally is. ``iqr`` is the width of
the conditional 80% interval against the unconditional one, 1.0 being normal:
it is the symmetric-widening reading of the same fit, and comparing it with
``d`` is how much of the detector is asymmetry and how much is variance.

What is scored
--------------

1. Pinball loss by tau and horizon, each state against the
   unconditional quantile, with a circular block-bootstrap SE of the difference (blocks
   of ``max(8, 2h)`` weeks, because the ``h``-week targets overlap); coverage
   (the share of realisations below each forecast quantile, ``tau`` if right).
2. The full-sample coefficient table per tau with Newey-West t-statistics: a
   sandwich ``H^{-1} J H^{-1} / n`` with ``J`` the Bartlett long-run covariance
   of the quantile scores ``x_t (tau - 1[u_t < 0])`` and ``H`` Powell's kernel
   estimate of ``E[f(0 | x) x x']`` (Hall-Sheather bandwidth, as statsmodels
   uses). In-sample by construction — it describes the shape, the walk-forward
   scores the forecast.
3. The detector as a regime signal: rank correlation and OOS R^2 against the
   next four weeks' realised drawdown, worst week and volatility of the market
   factor (and SPY's daily realised vol as a less noisy check), alone and on
   top of the VIX ratio; the lead-lag against the VIX ratio; a hysteresis state
   on ``d`` against the regime layer's own 1.4 / 0.15 VIX state.
4. The champion calendar's saved risk diagnostics bucketed by ``d`` quintile
   instead of by VIX-ratio quintile: if the forecast bias spreads more across
   ``d`` buckets, ``d`` carries risk information the VIX scaling does not use.

Caveats that are part of the answer
-----------------------------------

* The FRED series are read as of the Friday they are dated. HY OAS is published
  with a one-business-day lag, which the pipeline's macro convention ignores
  everywhere; a 13-week change is hardly moved by one day.
* Thresholds for the state comparison and the top-decile hit rate are cut at
  the detector's own quantiles over the out-of-sample period — the convention
  of the VIX buckets (``alpha_diagnostics.vix_bucket_masks``). The detector is
  walk-forward; the cut is not.
* Nine and a half years out of sample, with one 2020 and one 2022, is very
  little tail. Everything here is about a handful of episodes.

What it found (2026-09-23, market factor, OOS 2017-03 -> 2026-09)
-----------------------------------------------------------------

The lower tail is *not* the forecastable part. Pinball skill at ``tau = 0.10``
is -0.6% / +2.0% / +5.4% at h = 1 / 4 / 13 (all |t| < 1), and positive only in
the second half of the sample (2022); the forecastable quantiles are the
*upper* ones (+9% to +16% at ``tau = 0.90``, |t| 1.2-2.1), and the VIX ratio
alone gets all of it — high VIX lifts the conditional q90 and q50, i.e. the
rebound. HY OAS changes widen both tails about equally (b10 ~ -b90), which is a
variance signal, not the ABG shape. The one ABG-shaped slope is the 13-week
change in the 10-year yield (h = 4: b10 -1.27% per SD, t -4.0; b50 -0.53;
b90 0.0). Walk-forward, that shape is recent: until ~2020 the 10-year change
shifted every quantile down (2017 refit: b10 -3.7, b50 -2.3, b90 -1.5), and
b90 reached zero only by 2023. The resulting ``d`` does
not lead the VIX ratio (no lead in levels, changes or a predictive
regression), adds nothing to the VIX ratio as a forecast of next-month
drawdown or volatility, and flags 2018 and 2022 early while missing 2020 and
2025 entirely. What it does carry is the tail the risk model misses: the
champions' realised/predicted variance is ~1.4-1.8x in ``d``'s top decile
against ~1.0 in the VIX's, although the log-ratio regression that would make
that a level shift is not significant (t < 1) — it is a few large weeks.

Usage::

    python scripts/quantile_regime.py --out quantile_regime.txt --save-dir <dir>
    python scripts/quantile_regime.py --factors <dir>/factor_returns.parquet   # reuse the extraction
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pipeline import alpha_diagnostics as ad                          # noqa: E402
from pipeline.estimation.factor_cov import vix_ratio_at               # noqa: E402
from pipeline.returns.conditional_premia import (DEFAULT_STATE_COLS,  # noqa: E402
                                                 VIX_RATIO_COL, macro_state)
from pipeline.risk_diagnostics import first_held_week                 # noqa: E402
from residual_structure import Report                                 # noqa: E402

warnings.filterwarnings("ignore", message=".*[Ii]teration.*")
from statsmodels.regression.quantile_regression import QuantReg      # noqa: E402


def vix_ratio_series(vix: pd.Series, dates, lookback_weeks: int) -> np.ndarray:
    """``r_t`` at each weekly date, each against its own trailing window.

    The span is rolled back by date arithmetic, ``start = d - (lookback - 1)
    weeks``, so at a rebalance date this agrees with
    ``VixScaledFactorCov.ratio``. (Formerly ``regime.vix_ratio_series``.)
    """
    offset = pd.Timedelta(weeks=max(int(lookback_weeks) - 1, 0))
    return np.array([vix_ratio_at(vix, date, date - offset) for date in dates])


def hysteresis_states(ratio: np.ndarray, threshold: float,
                      hysteresis: float) -> np.ndarray:
    """(T,) bool — a Schmitt trigger: enter stress above ``threshold``, leave
    below ``threshold - hysteresis``, otherwise hold. Starts calm.
    (Formerly ``regime.hysteresis_states``.)
    """
    exit_level = threshold - hysteresis
    stress = np.zeros(len(ratio), dtype=bool)
    in_stress = False
    for t, r in enumerate(np.asarray(ratio, dtype=float)):
        in_stress = not (r < exit_level) if in_stress else bool(r > threshold)
        stress[t] = in_stress
    return stress


TAUS = (0.10, 0.25, 0.50, 0.75, 0.90)
HORIZONS = (1, 4, 13)
REFIT_WEEKS = 13
MIN_TRAIN_WEEKS = 260
OOS_BLOCK_WEEKS = 8

# The three states: the Stage B vector and its two attribution restrictions.
STATES = {"full": list(DEFAULT_STATE_COLS),
          "vix": [VIX_RATIO_COL],
          "credit": ["hy_oas"],
          "rates": ["treasury_10y"]}

# The removed regime layer's defaults (its ``regime_threshold`` / ``_hysteresis``).
VIX_THRESHOLD, VIX_HYSTERESIS = 1.4, 0.15
VIX_LOOKBACK_WEEKS = 104

# The detector state: enter above its own 80th percentile, leave below its 70th
# — the same shape as 1.4 / 1.25 on the VIX ratio, which sit near its 83rd and
# 72nd percentiles.
D_ENTER_PCT, D_EXIT_PCT = 0.80, 0.70

# "A bad month": the market factor down more than 5% peak-to-trough inside the
# next four weeks.
DRAWDOWN_HIT = 0.05
EVAL_WEEKS = 4
ANN = np.sqrt(52.0)

CHAMPIONS = {"alpha": ("GE_1.25_RA3", "GE 1.25 RA3"),
             "minvar": ("LO_minvar_tradable", "LO minvar tradable")}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def named_factor_returns(output_dir: Path, log=print) -> pd.DataFrame:
    """The characteristic model's weekly named factor returns, 2012-2026.

    Each week's factor returns come from that week's own cross-sectional
    regression on the lagged exposures (``exposure_timing: lagged``, the
    default), so they are window-independent (``factor_history``'s premise):
    fitting the champion calendar's factor model on windows 52 weeks apart —
    each 104 weeks long, so every week is covered at least once — and taking
    the union gives the whole series. The overlaps are checked, not trusted.
    The residual-PCA columns are dropped; they are window-dependent.
    """
    from pipeline.backtest import select_window
    from pipeline.run_manifest import fit_cache
    from pipeline.data import load_data
    from pipeline.estimation import build_covariance_estimator
    from pipeline.specs import load_spec, resolve_strategy
    from residual_structure import DEFAULT_SPEC, PORTFOLIOS, describe_model
    from run_experiment import CACHE_SUBDIR, _data_config

    spec = load_spec(DEFAULT_SPEC)
    cov_spec, _, bt = resolve_strategy(spec, PORTFOLIOS["minvar"])
    log(f"  model: {describe_model(cov_spec)}")
    data = load_data(output_dir, _data_config(spec.data))
    universe = data["universe"]
    weekly_raw = data["weekly_ret"][universe]
    clip = spec.data.max_weekly_return
    weekly = weekly_raw.fillna(0).clip(-clip, clip)
    daily = data["daily_ret"][universe].fillna(0).clip(-clip, clip)
    data = {**data, "max_weekly_return": clip}

    estimator = build_covariance_estimator(cov_spec)
    estimator.prepare_walk_forward(data, cache=fit_cache(output_dir / CACHE_SUBDIR))
    dates = weekly.index
    first = bt.window_weeks + bt.warmup_weeks - 1          # the first rebalance's window
    ends = list(range(first, len(dates), 52))
    if ends[-1] != len(dates) - 1:
        ends.append(len(dates) - 1)

    store, worst = None, 0.0
    for loc in ends:
        window = select_window(dates[loc], bt, universe, weekly_raw, weekly, daily,
                               data.get("hist_constituents"),
                               daily_raw=data["daily_ret"], prices=data["prices"])
        fit = estimator.factor_model.fit(window.train_weekly)
        frame = fit.factor_returns[[n for n in fit.names
                                    if not str(n).startswith("ResidPC")]]
        if store is None:
            store = frame
            continue
        common = store.index.intersection(frame.index)
        cols = store.columns.intersection(frame.columns)
        if len(common):
            gap = (store.loc[common, cols] - frame.loc[common, cols]).abs().max().max()
            worst = max(worst, float(np.nan_to_num(gap)))
        store = store.combine_first(frame)
    log(f"  {len(store)} weeks {store.index[0].date()} -> {store.index[-1].date()}, "
        f"{len(ends)} windows, max overlap disagreement {worst:.2e}")
    return store.sort_index()


def forward_sum(returns: pd.Series, h: int) -> pd.Series:
    """``y_t = r_{t+1} + ... + r_{t+h}``, indexed by ``t`` (NaN where not yet realised)."""
    return returns.rolling(h).sum().shift(-h)


def forward_path_stats(returns: pd.Series, weeks: int = EVAL_WEEKS) -> pd.DataFrame:
    """The next ``weeks`` weeks' realised risk of a weekly return series, at each ``t``.

    ``drawdown`` is the peak-to-trough loss of the cumulative (summed) path
    ``0, r_{t+1}, r_{t+1}+r_{t+2}, ...`` — positive, a loss; ``worst_week`` the
    largest single weekly loss (positive); ``vol`` the annualised root mean
    square of the weekly returns (no demeaning: four observations cannot
    estimate a mean worth removing). ``fwd_ret`` is the cumulative return.
    """
    r = returns.to_numpy(float)
    n = len(r)
    rows = np.full((n, 4), np.nan)
    for i in range(n - weeks):
        path = np.concatenate([[0.0], np.cumsum(r[i + 1:i + 1 + weeks])])
        drawdown = float(np.max(np.maximum.accumulate(path) - path))
        window = r[i + 1:i + 1 + weeks]
        rows[i] = [path[-1], drawdown, max(0.0, -window.min()),
                   np.sqrt(np.mean(window ** 2)) * ANN]
    return pd.DataFrame(rows, index=returns.index,
                        columns=["fwd_ret", "drawdown", "worst_week", "vol"])


def spy_forward_daily_vol(daily: pd.Series, dates, weeks: int = EVAL_WEEKS) -> pd.Series:
    """SPY's annualised daily realised vol over the ``weeks`` weeks after each date."""
    out = {}
    for date in dates:
        window = daily.loc[(daily.index > date)
                           & (daily.index <= date + pd.Timedelta(weeks=weeks))]
        if len(window) >= 5 * weeks - 2:
            out[date] = float(np.sqrt(np.mean(window.to_numpy() ** 2)) * np.sqrt(252))
    return pd.Series(out, dtype=float).reindex(pd.DatetimeIndex(dates))


# ---------------------------------------------------------------------------
# Quantile regression
# ---------------------------------------------------------------------------

def pinball(u: np.ndarray, tau: float) -> np.ndarray:
    """``rho_tau(u) = u (tau - 1[u < 0])`` with ``u = y - q``. See the module docstring."""
    return u * (tau - (u < 0))


def fit_quantile(X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """``[a, b]`` of ``Q_tau(y | x) = a + b'x`` by interior-point QuantReg."""
    design = np.column_stack([np.ones(len(y)), X])
    return np.asarray(QuantReg(y, design).fit(q=tau, max_iter=5000).params, float)


def quantile_hac_se(X: np.ndarray, y: np.ndarray, params: np.ndarray, tau: float,
                    lags: int) -> np.ndarray:
    """Newey-West standard errors for a linear quantile regression.

    ``Cov(b) = H^{-1} J H^{-1} / n`` where the score of observation ``t`` is
    ``s_t = x_t (tau - 1[u_t < 0])`` and ``J`` is its Bartlett-weighted long-run
    covariance at ``lags`` (the overlap of an ``h``-week target makes the
    scores serially dependent up to ``h - 1`` lags even under the null). ``H``
    estimates ``E[f_u(0 | x) x x']`` with Powell's uniform kernel,
    ``1[|u_t| < c] / (2c)``, on the Hall-Sheather bandwidth converted to the
    residuals' scale — the same construction as statsmodels' ``kernel="cos"``
    sandwich, with the uniform kernel and a HAC middle.
    """
    from statsmodels.regression.quantile_regression import hall_sheather
    design = np.column_stack([np.ones(len(y)), X])
    n = len(y)
    u = y - design @ params
    band = hall_sheather(n, tau)
    iqr = np.subtract(*np.percentile(u, [75, 25]))
    c = min(np.std(u), iqr / 1.34) * (norm.ppf(min(tau + band, 0.999))
                                      - norm.ppf(max(tau - band, 0.001)))
    H = (design * ((np.abs(u) < c) / (2 * c))[:, None]).T @ design / n
    s = design * (tau - (u < 0))[:, None]
    s = s - s.mean(axis=0)
    J = s.T @ s / n
    for lag in range(1, lags + 1):
        g = s[lag:].T @ s[:-lag] / n
        J += (1 - lag / (lags + 1.0)) * (g + g.T)
    Hinv = np.linalg.pinv(H)
    return np.sqrt(np.clip(np.diag(Hinv @ J @ Hinv) / n, 0, None))


def walk_forward(y: pd.Series, state: pd.DataFrame, h: int, oos_start) -> dict:
    """Out-of-sample conditional quantiles, refit every ``REFIT_WEEKS`` weeks.

    Returns ``{"q": DataFrame(date x tau), "uncond": DataFrame(date x tau),
    "sd": Series}``. ``y`` and ``state`` share the weekly index; position ``p``'s
    pairs are the ``t`` with ``t + h <= p``, so at position ``p`` only
    ``y.iloc[:p - h + 1]`` is realised. The forecast at ``p`` uses ``state`` at
    ``p`` in the units of the last refit.
    """
    index = y.index
    Z = state.reindex(index)
    Y = y.to_numpy(float)
    start = int(index.searchsorted(pd.Timestamp(oos_start)))
    q = np.full((len(index), len(TAUS)), np.nan)
    uq = np.full_like(q, np.nan)
    sd = np.full(len(index), np.nan)
    params, mean, scale = None, None, None
    history_params = {}
    for p in range(start, len(index)):
        realised = slice(0, p - h + 1)
        ok = Z.iloc[realised].notna().all(axis=1).to_numpy() & np.isfinite(Y[realised])
        ys = Y[realised][ok]
        if len(ys) < MIN_TRAIN_WEEKS:
            continue
        if params is None or (p - start) % REFIT_WEEKS == 0:
            history = Z.iloc[:p + 1].dropna()
            mean, scale = history.mean(), history.std(ddof=1).replace(0.0, 1.0)
            Xs = ((Z.iloc[realised][ok] - mean) / scale).to_numpy(float)
            params = [fit_quantile(Xs, ys, tau) for tau in TAUS]
            history_params[index[p]] = params
        uq[p] = np.quantile(ys, TAUS)
        sd[p] = ys.std(ddof=1)
        z_now = Z.iloc[p]
        if z_now.notna().all():
            x = np.concatenate([[1.0], ((z_now - mean) / scale).to_numpy(float)])
            q[p] = [float(x @ b) for b in params]
    cols = list(TAUS)
    return {"q": pd.DataFrame(q, index=index, columns=cols),
            "uncond": pd.DataFrame(uq, index=index, columns=cols),
            "sd": pd.Series(sd, index=index),
            "params": history_params, "cols": list(state.columns)}


def full_sample_coefficients(y: pd.Series, state: pd.DataFrame, h: int) -> pd.DataFrame:
    """In-sample slopes and NW t per tau on the whole sample, state in SDs."""
    frame = pd.concat([y.rename("y"), state], axis=1).dropna()
    Z = (frame[state.columns] - frame[state.columns].mean()) / frame[state.columns].std()
    X, Y = Z.to_numpy(float), frame["y"].to_numpy(float)
    lags = max(4, int(np.ceil(1.5 * h)))
    rows = {}
    for tau in TAUS:
        b = fit_quantile(X, Y, tau)
        se = quantile_hac_se(X, Y, b, tau, lags)
        row = {}
        for j, name in enumerate(state.columns, start=1):
            row[(name, "b%")] = 100 * b[j]
            row[(name, "t")] = b[j] / se[j]
        rows[tau] = row
    out = pd.DataFrame(rows).T
    out.index.name = "tau"
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def pinball_table(y: pd.Series, fits: dict, h: int) -> pd.DataFrame:
    """Per tau: OOS pinball skill vs the unconditional quantile, with bootstrap t.

    ``skill_m = 1 - L_m / L_uncond`` (percent; > 0 beats the unconditional
    quantile). ``t_m`` is the mean loss difference over its circular
    block-bootstrap SE; ``t full-vix`` is full state against VIX-only. The two
    halves are the OOS sample cut at its midpoint by count.
    """
    base = fits["full"]
    ok = base["q"].notna().all(axis=1) & y.notna()
    for fit in fits.values():
        ok &= fit["q"].notna().all(axis=1)
    dates = y.index[ok]
    Y = y.loc[dates].to_numpy(float)
    n = len(Y)
    half = np.arange(n) < n // 2
    block = max(OOS_BLOCK_WEEKS, 2 * h)
    rows = {}
    for k, tau in enumerate(TAUS):
        losses = {"uncond": pinball(Y - base["uncond"].loc[dates, tau].to_numpy(), tau)}
        for name, fit in fits.items():
            losses[name] = pinball(Y - fit["q"].loc[dates, tau].to_numpy(), tau)
        L = pd.DataFrame(losses)

        def stat(rows_, L=L):
            m = L.iloc[rows_].mean()
            return pd.Series({f"d_{c}": m["uncond"] - m[c] for c in fits}
                             | {"d_full_vix": m["vix"] - m["full"]})
        point = stat(np.arange(n))
        se = ad.block_bootstrap_se(stat, n, block, n_boot=500)
        row = {}
        for c in fits:
            row[f"skill {c}%"] = 100 * (1 - L[c].mean() / L["uncond"].mean())
            row[f"t {c}"] = point[f"d_{c}"] / se[f"d_{c}"]
        row["t full-vix"] = point["d_full_vix"] / se["d_full_vix"]
        for label, mask in (("H1", half), ("H2", ~half)):
            row[f"full {label}%"] = 100 * (1 - L["full"][mask].mean() / L["uncond"][mask].mean())
        row["cover uncond"] = float(np.mean(Y < base["uncond"].loc[dates, tau].to_numpy()))
        row["cover full"] = float(np.mean(Y < base["q"].loc[dates, tau].to_numpy()))
        rows[tau] = row
    out = pd.DataFrame(rows).T
    out.index.name = f"h={h} tau"
    out.attrs["span"] = (dates[0].date(), dates[-1].date(), n)
    return out


def detector_frame(fits_by_h: dict) -> pd.DataFrame:
    """``d``, ``iqr``, and the three quantiles per state and horizon, one row per week."""
    cols = {}
    for (name, h), fit in fits_by_h.items():
        q, uq, sd = fit["q"], fit["uncond"], fit["sd"]
        key = f"{name}_h{h}"
        cols[f"{key}_d"] = (uq[0.10] - q[0.10]) / sd
        cols[f"{key}_iqr"] = (q[0.90] - q[0.10]) / (uq[0.90] - uq[0.10])
        cols[f"{key}_q10"] = q[0.10]
        cols[f"{key}_q50"] = q[0.50]
        cols[f"{key}_q90"] = q[0.90]
    frame = pd.DataFrame(cols).dropna(how="all")
    frame.index.name = "date"
    return frame


def expanding_ols_r2(target: pd.Series, signals: pd.DataFrame, lag: int,
                     min_rows: int = 104, eval_start=None) -> float:
    """OOS R^2 of an expanding OLS of ``target`` on ``signals`` against the expanding mean.

    At week ``p`` the regression uses rows whose target was realised by ``p``
    (``t + lag <= p``), then predicts row ``p``. The benchmark is the expanding
    mean of the same realised targets, so R^2 > 0 is information beyond the
    target's own history.
    """
    frame = pd.concat([target.rename("y"), signals], axis=1).dropna()
    Y = frame["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(frame)), frame[signals.columns].to_numpy(float)])
    pos = {d: i for i, d in enumerate(target.index)}
    where = np.array([pos[d] for d in frame.index])
    errs_m, errs_b = [], []
    for i in range(len(frame)):
        usable = where <= where[i] - lag
        if usable.sum() < min_rows:
            continue
        if eval_start is not None and frame.index[i] < pd.Timestamp(eval_start):
            continue
        beta, *_ = np.linalg.lstsq(X[usable], Y[usable], rcond=None)
        errs_m.append(Y[i] - X[i] @ beta)
        errs_b.append(Y[i] - Y[usable].mean())
    errs_m, errs_b = np.array(errs_m), np.array(errs_b)
    return float(1 - (errs_m ** 2).sum() / (errs_b ** 2).sum()) if len(errs_b) else np.nan


def signal_table(signals: pd.DataFrame, targets: pd.DataFrame, target: str,
                 eval_start) -> pd.DataFrame:
    """Rank correlation, OOS R^2 alone and on top of the VIX ratio, top-decile hit rate."""
    y = targets[target]
    rows = {}
    for name in signals.columns:
        both = pd.concat([signals[name], y], axis=1).dropna()
        n = len(both)
        rho = spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0]
        se = ad.block_bootstrap_se(
            lambda r, b=both: pd.Series({"rho": spearmanr(b.iloc[r, 0], b.iloc[r, 1])[0]}),
            n, OOS_BLOCK_WEEKS, n_boot=300)["rho"]
        row = {"rho": rho, "rho se": se,
               "R2oos%": 100 * expanding_ols_r2(y, signals[[name]], EVAL_WEEKS,
                                                eval_start=eval_start)}
        if name != "vix ratio":
            row["R2oos +vix%"] = 100 * expanding_ols_r2(
                y, signals[["vix ratio", name]], EVAL_WEEKS, eval_start=eval_start)
        top = both.iloc[:, 0] >= both.iloc[:, 0].quantile(0.9)
        if target == "drawdown":
            row["P(dd>5%|top dec)"] = float((both.iloc[:, 1][top] > DRAWDOWN_HIT).mean())
        else:
            row["mean|top dec"] = float(both.iloc[:, 1][top].mean())
        row["n"] = n
        rows[name] = row
    return pd.DataFrame(rows).T


def cross_correlation(signal: pd.Series, vix: pd.Series, lags=range(-8, 9)) -> pd.Series:
    """``corr(signal_t, vix_{t+k})``; a peak at ``k > 0`` means the signal leads."""
    out = {}
    for k in lags:
        both = pd.concat([signal, vix.shift(-k)], axis=1, sort=True).dropna()
        out[k] = both.corr().iloc[0, 1]
    return pd.Series(out)


def lead_regression(signal: pd.Series, log_vix: pd.Series, ahead: int = 4) -> tuple:
    """``log r_{t+a} - log r_t = c + g log r_t + b s_t``: does ``s`` forecast the VIX move?

    Returns ``(b, NW t of b)`` with the signal standardised; NW at ``ahead + 4``
    lags because the ``a``-week changes overlap.
    """
    frame = pd.concat([(log_vix.shift(-ahead) - log_vix).rename("dv"),
                       log_vix.rename("v"), signal.rename("s")], axis=1).dropna()
    frame["s"] = (frame["s"] - frame["s"].mean()) / frame["s"].std()
    X = np.column_stack([np.ones(len(frame)), frame[["v", "s"]].to_numpy()])
    y = frame["dv"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    s = X * e[:, None]
    lags = ahead + 4
    S = s.T @ s
    for lag in range(1, lags + 1):
        g = s[lag:].T @ s[:-lag]
        S += (1 - lag / (lags + 1.0)) * (g + g.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    return float(beta[2]), float(beta[2] / se[2])


def episodes(state: pd.Series) -> list:
    """``[(start, end, weeks)]`` of the runs of True."""
    out, start = [], None
    for date, on in state.items():
        if on and start is None:
            start = date
        if not on and start is not None:
            out.append((start, prev, int(state.loc[start:prev].sum())))
            start = None
        prev = date
    if start is not None:
        out.append((start, prev, int(state.loc[start:].sum())))
    return out


def bucket_bias(ratio: pd.Series, key: pd.Series) -> pd.DataFrame:
    """``sqrt(mean(realised^2 / predicted))`` by quintile of ``key`` plus its top decile."""
    masks = ad.vix_bucket_masks(key)
    rows = {}
    for name, mask in masks.items():
        u = ratio[mask.reindex(ratio.index).fillna(False)]
        rows[name] = {"n": len(u), "bias": float(np.sqrt(u.mean()))}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output")
    parser.add_argument("--factors", type=Path, default=None,
                        help="a saved factor_returns.parquet (skip the extraction)")
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="write factor_returns.parquet and the detector parquet here")
    parser.add_argument("--out", type=Path, default=None, help="also write the report here")
    args = parser.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 40)
    log = lambda text: print(text, file=sys.stderr, flush=True)     # noqa: E731
    out = Report()
    fmt = lambda f, d=2: out(f.to_string(float_format=lambda v: f"{v:.{d}f}"))  # noqa: E731

    # --- data ---------------------------------------------------------------
    if args.factors and args.factors.exists():
        factors = pd.read_parquet(args.factors)
    else:
        log("Extracting the named factor returns along the champion calendar...")
        factors = named_factor_returns(args.output_dir, log)
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            factors.to_parquet(args.save_dir / "factor_returns.parquet")
    factors.index = pd.DatetimeIndex(factors.index)
    index = factors.index
    market = factors["market"]

    data_dir = args.output_dir / "data"
    macro = pd.read_parquet(data_dir / "macro.parquet")
    spy = pd.read_parquet(data_dir / "benchmark_returns_weekly.parquet")["SPY"]
    spy.index = pd.DatetimeIndex(spy.index)
    spy = spy.reindex(index)
    spy_daily = pd.read_parquet(data_dir / "benchmark_returns_daily.parquet")["SPY"]
    spy_daily.index = pd.DatetimeIndex(spy_daily.index)

    # The raw state series built once on the full panel and aligned to the factor
    # weeks. Every transform is causal (resample-last, ffill, trailing median,
    # backward difference), so this equals building it from macro.loc[:t] at t.
    states = {name: macro_state(macro, index[-1], cols).reindex(index)
              for name, cols in STATES.items()}
    vix_daily = macro["vix"].dropna()
    vix_ratio = pd.Series(vix_ratio_series(vix_daily, index, VIX_LOOKBACK_WEEKS),
                          index=index)
    log_vix = np.log(vix_ratio)

    # Common OOS start: the first week every horizon has MIN_TRAIN_WEEKS pairs.
    first_pair = states["full"].dropna().index[0]
    oos_start = index[index.get_loc(max(first_pair, index[0])) + MIN_TRAIN_WEEKS
                      + max(HORIZONS) - 1]

    out.rule("QUANTILE REGRESSION AS A REGIME DETECTOR (market factor, walk-forward)")
    out(f"Factor weeks: {index[0].date()} -> {index[-1].date()} ({len(index)}), "
        f"characteristic model, lagged exposures (champion calendar)")
    out(f"State z_t:    full = {STATES['full']}  (vix_ratio = log VIX/median104w; "
        f"others 13w changes)")
    out(f"              vix = [vix_ratio]   credit = [hy_oas 13w change]   "
        f"rates = [treasury_10y 13w change]")
    out(f"Walk-forward: expanding, refit every {REFIT_WEEKS}w, >= {MIN_TRAIN_WEEKS} realised "
        f"pairs; OOS forecasts from {oos_start.date()}")

    targets = {"market": market, "SPY": spy}
    fits_by_h, fits_all = {}, {}
    t0 = time.perf_counter()
    for tname, series in targets.items():
        for h in HORIZONS:
            y = forward_sum(series, h)
            for name in STATES:
                fits_all[(tname, name, h)] = walk_forward(y, states[name], h, oos_start)
                if tname == "market":
                    fits_by_h[(name, h)] = fits_all[(tname, name, h)]
            log(f"  {tname} h={h} fitted ({time.perf_counter() - t0:.0f}s)")

    # --- 1. pinball ---------------------------------------------------------
    out.rule("1. OUT-OF-SAMPLE PINBALL SKILL  (skill = 1 - L/L_uncond, %;  t = loss gain / "
             "block-bootstrap SE)")
    for tname, series in targets.items():
        for h in HORIZONS:
            y = forward_sum(series, h)
            fits = {name: fits_all[(tname, name, h)] for name in STATES}
            table = pinball_table(y, fits, h)
            a, b, n = table.attrs["span"]
            out(f"\n[{tname}] h={h}w   OOS {a} -> {b}, n={n}, blocks of "
                f"{max(OOS_BLOCK_WEEKS, 2 * h)}w")
            fmt(table)

    # --- 2. coefficients ----------------------------------------------------
    out.rule("2. FULL-SAMPLE QUANTILE SLOPES, full state (in-sample; b in % return per SD "
             "of z, NW t)")
    out("ABG signature: |b(hy_oas)| at tau 0.10 >> at 0.50 / 0.90. Symmetric widening: "
        "b(0.10) ~ -b(0.90), b(0.50) ~ 0.")
    for h in HORIZONS:
        out(f"\n[market] h={h}w")
        fmt(full_sample_coefficients(forward_sum(market, h),
                                     states["full"], h))
    for name in ("vix", "credit", "rates"):
        out(f"\n[market] single-variable state '{name}': slope (b%, t) by tau and horizon")
        rows = {}
        for h in HORIZONS:
            c = full_sample_coefficients(forward_sum(market, h), states[name], h)
            col = STATES[name][0]
            rows[f"h={h} b%"] = c[(col, "b%")]
            rows[f"h={h} t"] = c[(col, "t")]
        fmt(pd.DataFrame(rows))

    out("\n[market] h=4w, full state: walk-forward slopes at every 4th refit (b% per SD; "
        "is the shape stable, or one episode?)")
    fit = fits_by_h[("full", 4)]
    rows = {}
    for i, (date, params) in enumerate(fit["params"].items()):
        if i % 4 and i != len(fit["params"]) - 1:
            continue
        row = {}
        for k, tau in enumerate(TAUS):
            if tau not in (0.10, 0.50, 0.90):
                continue
            for j, col in enumerate(fit["cols"], start=1):
                row[(f"tau {tau:.2f}", col[:8])] = 100 * params[k][j]
        rows[date.date()] = row
    fmt(pd.DataFrame(rows).T)

    # --- the detector ------------------------------------------------------
    detector = detector_frame(fits_by_h)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        detector.to_parquet(args.save_dir / "quantile_detector.parquet")
        log(f"Wrote {args.save_dir / 'quantile_detector.parquet'}")
    out.rule("DETECTOR SERIES  d = (q10_uncond - q10)/sd  (higher = more left-tail stress);  "
             "iqr = (q90-q10)/uncond")
    keys = ["full_h1_d", "full_h4_d", "full_h13_d", "credit_h4_d", "vix_h4_d",
            "rates_h4_d", "full_h4_iqr"]
    desc = detector[keys].describe(percentiles=[0.1, 0.5, 0.8, 0.9]).T
    fmt(desc[["count", "mean", "std", "min", "10%", "50%", "80%", "90%", "max"]])
    out("\nCorrelations among detectors and the VIX ratio (weekly, OOS span):")
    corr_frame = detector[keys].join(log_vix.rename("log vix ratio"))
    fmt(corr_frame.corr())
    out("\nWhere q10 moves against q50 and q90 (full state, weekly changes, SD in % "
        "return): the asymmetry in the forecasts themselves")
    rows = {}
    for h in HORIZONS:
        k = f"full_h{h}"
        dq = detector[[f"{k}_q10", f"{k}_q50", f"{k}_q90"]]
        rows[f"h={h}"] = {"sd q10": 100 * dq.iloc[:, 0].std(), "sd q50": 100 * dq.iloc[:, 1].std(),
                          "sd q90": 100 * dq.iloc[:, 2].std(),
                          "corr(q10,q90)": dq.iloc[:, 0].corr(dq.iloc[:, 2])}
    fmt(pd.DataFrame(rows).T)

    # --- 3(i). forecasting risk ---------------------------------------------
    path = forward_path_stats(market)
    risk_targets = path.copy()
    risk_targets["spy daily vol"] = spy_forward_daily_vol(spy_daily, index)
    signals = pd.DataFrame({
        "vix ratio": log_vix,
        "d full h4": detector["full_h4_d"],
        "d full h1": detector["full_h1_d"],
        "d full h13": detector["full_h13_d"],
        "d credit h4": detector["credit_h4_d"],
        "d rates h4": detector["rates_h4_d"],
        "iqr full h4": detector["full_h4_iqr"],
    }).loc[detector.index]
    eval_start = index[index.get_loc(detector.index[0]) + 104]
    out.rule("3(i). DOES THE DETECTOR FORECAST NEXT-4-WEEK RISK BEYOND THE VIX RATIO?")
    out(f"Signals on the OOS span {detector.index[0].date()} -> {detector.index[-1].date()}; "
        f"R2oos = expanding OLS vs expanding mean, scored from {eval_start.date()}.")
    out("Targets (market factor, next 4 weeks): drawdown (peak-to-trough loss, +), "
        "worst_week (loss, +), vol (ann RMS); spy daily vol (ann).")
    base = float((risk_targets["drawdown"].loc[detector.index] > DRAWDOWN_HIT).mean())
    out(f"Base rate of a >5% 4-week drawdown on the OOS span: {base:.3f}")
    for target in ["drawdown", "worst_week", "vol", "spy daily vol"]:
        out(f"\n[{target}]")
        fmt(signal_table(signals, risk_targets.loc[detector.index], target, eval_start), 3)

    # --- 3(ii). lead ---------------------------------------------------------
    out.rule("3(ii). LEAD-LAG AGAINST THE VIX RATIO  corr(s_t, log r_{t+k}); k > 0 = s leads")
    lead_signals = {"d full h4": detector["full_h4_d"], "d credit h4": detector["credit_h4_d"],
                    "d vix h4": detector["vix_h4_d"], "d rates h4": detector["rates_h4_d"],
                    "iqr full h4": detector["full_h4_iqr"],
                    "hy_oas 13w chg": states["credit"]["hy_oas"].loc[detector.index]}
    show = [-8, -4, -2, -1, 0, 1, 2, 4, 8]
    rows_lvl, rows_chg = {}, {}
    for name, s in lead_signals.items():
        cc = cross_correlation(s, log_vix)
        rows_lvl[name] = {**{k: cc[k] for k in show}, "peak k": int(cc.idxmax())}
        cc4 = cross_correlation(s.diff(4), log_vix.diff(4))
        rows_chg[name] = {**{k: cc4[k] for k in show}, "peak k": int(cc4.idxmax())}
    out("Levels:")
    fmt(pd.DataFrame(rows_lvl).T)
    out("\n4-week changes (corr(Δ4 s_t, Δ4 log r_{t+k})):")
    fmt(pd.DataFrame(rows_chg).T)
    out("\nPredictive: log r_{t+a} - log r_t = c + g log r_t + b s_t  (s in SDs; NW t)")
    rows = {}
    for name, s in lead_signals.items():
        row = {}
        for a in (1, 4, 8):
            b, t = lead_regression(s, log_vix.loc[detector.index], a)
            row[f"a={a} b"], row[f"a={a} t"] = b, t
        rows[name] = row
    fmt(pd.DataFrame(rows).T)

    # --- 3(iii). states -------------------------------------------------------
    out.rule("3(iii). DETECTOR STATE vs VIX-RATIO STATE")
    d = detector["full_h4_d"].dropna()
    enter, leave = d.quantile(D_ENTER_PCT), d.quantile(D_EXIT_PCT)
    d_state = pd.Series(hysteresis_states(d.to_numpy(), enter, enter - leave), index=d.index)
    v_state = pd.Series(hysteresis_states(vix_ratio.to_numpy(), VIX_THRESHOLD, VIX_HYSTERESIS),
                        index=index).loc[d.index]
    out(f"d state: 'd full h4' enter > {enter:.2f} (own p80), leave < {leave:.2f} (p70).  "
        f"VIX state: ratio enter > {VIX_THRESHOLD}, leave < {VIX_THRESHOLD - VIX_HYSTERESIS}.")
    out(f"d stress {int(d_state.sum())}w in {len(episodes(d_state))} episodes; "
        f"VIX stress {int(v_state.sum())}w in {len(episodes(v_state))} episodes "
        f"(of {len(d)} weeks)")
    rows = {}
    for dv in (False, True):
        for vv in (False, True):
            mask = (d_state == dv) & (v_state == vv)
            p = path.loc[mask[mask].index]
            rows[f"d {'stress' if dv else 'calm'} / vix {'stress' if vv else 'calm'}"] = {
                "weeks": int(mask.sum()),
                "fwd4 ret%": 100 * p["fwd_ret"].mean(),
                "fwd4 vol%": p["vol"].mean() * 100,
                "P(dd>5%)": float((p["drawdown"] > DRAWDOWN_HIT).mean()),
                "mean dd%": 100 * p["drawdown"].mean()}
    fmt(pd.DataFrame(rows).T, 3)

    out("\nVIX-stress episode starts: was the d state already on, and since how many weeks?")
    rows = []
    for start, end, weeks in episodes(v_state):
        before = d_state.loc[:start]
        on = bool(before.iloc[-1])
        lead = 0
        if on:
            run = before[::-1]
            lead = int((run.cumprod()).sum()) - 1
        prior = d_state.loc[start - pd.Timedelta(weeks=8):start]
        rows.append({"vix start": start.date(), "weeks": weeks,
                     "d on at start": on, "d lead w": lead if on else np.nan,
                     "d on in prior 8w": bool(prior.any()),
                     "d at start": float(d.loc[start])})
    fmt(pd.DataFrame(rows), 2)

    out("\nd-stress episodes during VIX calm (d on, VIX off for >= 2 weeks): what followed")
    disagreement = d_state & ~v_state
    rows = []
    for start, end, weeks in episodes(disagreement):
        if weeks < 2:
            continue
        p = path.loc[start:end]
        after_vix = v_state.loc[start:start + pd.Timedelta(weeks=8)].any()
        rows.append({"start": start.date(), "end": end.date(), "weeks": weeks,
                     "fwd4 ret% (mean)": 100 * p["fwd_ret"].mean(),
                     "max dd% next4": 100 * p["drawdown"].max(),
                     "VIX stress within 8w": bool(after_vix)})
    fmt(pd.DataFrame(rows), 2)

    # --- 4. risk diagnostics -----------------------------------------------
    out.rule("4. CHAMPION RISK-FORECAST BIAS BY d QUINTILE vs VIX-RATIO QUINTILE "
             "(sqrt(mean r^2/pred), same dates)")
    out("Q5/Q1 and top/all are bias ratios; 'se' is the block-bootstrap SE of their log "
        "(blocks of 4 rebalances = 8 weeks). The VIX column is flat by design: the model's "
        "VIX exponent was fitted to flatten it.")
    compare = args.output_dir / "backtest_compare" / "champions"
    keys4 = {"vix": None, "d full": "full_h4_d", "d credit": "credit_h4_d",
             "d rates": "rates_h4_d"}
    for i, (label, (dirname, strategy)) in enumerate(CHAMPIONS.items()):
        bt_dir = compare / dirname / "backtest"
        rd = pd.read_parquet(bt_dir / "risk_diagnostics.parquet")
        rd.index = pd.DatetimeIndex(rd.index)
        oos = pd.read_parquet(bt_dir / "oos_returns.parquet")[f"{strategy}_OOS"]
        oos.index = pd.DatetimeIndex(oos.index)
        realised = first_held_week(oos, rd, 2)
        frame = pd.DataFrame({
            "port": realised ** 2 / rd["pred_var_port"],
            "market": rd["realized_var_factor_1"] / rd["pred_var_factor_1"],
            "vix": rd["vix_ratio"],
            **{k: detector[c].reindex(rd.index) for k, c in keys4.items() if c}}).dropna()
        frame = frame[frame["port"] > 0]
        out(f"\n[{strategy}]  {len(frame)} rebalances {frame.index[0].date()} -> "
            f"{frame.index[-1].date()}")
        # The market factor's F is the same object in both champions; print it once.
        for piece in (("port", "market") if i == 0 else ("port",)):
            table = pd.concat({key: bucket_bias(frame[piece], frame[key])["bias"]
                               for key in keys4}, axis=1).T
            quint = ["Q1 (calm)", "Q2", "Q3", "Q4", "Q5 (stress)"]

            def spread(rows_, piece=piece):
                sub = frame.iloc[rows_]
                vals = {}
                for key in keys4:
                    b = bucket_bias(sub[piece], sub[key])["bias"]
                    allb = float(np.sqrt(sub[piece].mean()))
                    vals[f"{key}|q"] = np.log(b["Q5 (stress)"] / b["Q1 (calm)"])
                    vals[f"{key}|t"] = np.log(b["Top decile"] / allb)
                return pd.Series(vals)
            se = ad.block_bootstrap_se(spread, len(frame), 4, n_boot=500)
            allb = float(np.sqrt(frame[piece].mean()))
            table["Q5/Q1"] = table["Q5 (stress)"] / table["Q1 (calm)"]
            table["se log"] = [se[f"{k}|q"] for k in keys4]
            table["top/all"] = table["Top decile"] / allb
            table["se log "] = [se[f"{k}|t"] for k in keys4]
            table["max/min"] = table[quint].max(axis=1) / table[quint].min(axis=1)
            out(f"  {piece} bias (1 = calibrated, > 1 under-forecast; all = {allb:.3f}):")
            fmt(table, 3)
        # log(r^2/pred) on both keys at once: does d add to the VIX ratio?
        y = np.log(frame["port"].to_numpy())
        rows = {}
        for key in ("d full", "d credit", "d rates"):
            X = np.column_stack([np.ones(len(frame)),
                                 ((frame[["vix", key]] - frame[["vix", key]].mean())
                                  / frame[["vix", key]].std()).to_numpy()])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ beta
            XtXi = np.linalg.inv(X.T @ X)
            sc = X * e[:, None]
            S = sc.T @ sc
            for lag in range(1, 5):
                g = sc[lag:].T @ sc[:-lag]
                S += (1 - lag / 5.0) * (g + g.T)
            se_b = np.sqrt(np.diag(XtXi @ S @ XtXi))
            rows[f"vix + {key}"] = {"b vix": beta[1], "t vix": beta[1] / se_b[1],
                                    "b d": beta[2], "t d": beta[2] / se_b[2]}
        out("  log(r^2/pred_port) = a + b_vix z(vix ratio) + b_d z(d)   (NW 4 rebalances)")
        fmt(pd.DataFrame(rows).T, 3)

    if args.out:
        out.write(args.out)
        log(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
