"""
Score a risk model on how well Sigma_t predicted realized risk, independent of mu.

The walk-forward loop writes one row per rebalance step to
``risk_diagnostics.parquet``: the predicted weekly variance of the chosen
weights, of the equal-weight portfolio over the same active names, and of each
primary factor, plus the squared realized factor return over the following week
(see ``pipeline/backtest.py::risk_diagnostics_row``). This module turns those
predictions and the strategy's realized OOS returns into scores.

The four scores, all on a *variance* prediction ``s2_t`` and a realized return
``r_t`` over the same week:

  * **bias statistic** (Barra's B) — ``std(r_t / sqrt(s2_t))``. Standardise each
    realized return by the volatility that was predicted for it; if the risk
    model is right, the standardised series has unit variance. Above 1 the model
    under-forecast risk, below 1 it over-forecast.
  * **mean log variance ratio** — ``mean(log(r_t^2 / s2_t))``. Same question in
    log space, where over- and under-forecasts weigh symmetrically; negative
    means over-forecast.
  * **Mincer-Zarnowitz** — OLS of ``r_t^2`` on ``s2_t`` with an intercept. A
    slope of 1 with a zero intercept says the prediction is not only unbiased on
    average but tracks the cross-time variation in realized variance.
  * **QLIKE** — ``mean(r_t^2/s2_t - log(r_t^2/s2_t) - 1)``, the Gaussian
    quasi-likelihood loss (Patton 2011). Zero when the forecast is exactly the
    realized variance and positive otherwise, and — unlike the bias statistic —
    it is *robust to a noisy proxy*: a squared weekly return is an unbiased but
    very noisy estimate of that week's variance, and QLIKE is one of the two
    loss functions (with MSE) whose ranking of two models is unchanged by that
    noise. Lower is better, and it penalises under-forecasting harder than
    over-forecasting, which is the asymmetry a risk model should be scored on.

Those four score a whole run at once. ``add_rolling_calibration`` is the same
question asked *over time*: the bias statistic over the trailing 52 rebalance
rows, so a model that was calibrated in 2018 and is not in 2025 is visible as
such. It writes ``backtest/risk_diagnostics_rolling.parquet`` next to the
per-step frame the backtest saved, and its summary is the ``Roll Bias ...``
columns of the risk table.

Horizon convention: ``pred_var_port`` is a *one-week* variance formed at a
rebalance date, while the weights are then held for ``rebalance_freq`` weeks. It
is scored against the first held week — the week immediately following the
rebalance date — which is the only week the prediction was made for. The later
held weeks are ignored here.
"""
import numpy as np
import pandas as pd

WEEKLY_FREQ = 52

# Squaring a realized return can give an exact zero; log(0) is not a score.
VAR_FLOOR = 1e-12

# Trailing rebalance rows the rolling calibration is measured over, and the band
# a rolling bias is called calibrated in. 0.8-1.25 is symmetric in the ratio
# (1/0.8 = 1.25): a forecast 25% too low and one 20% too high are equally wrong.
ROLLING_WINDOW = 52
CALIBRATION_BAND = (0.8, 1.25)


def _aligned(realized: pd.Series, pred_var: pd.Series):
    """The two series on the dates they share, with non-finite entries dropped."""
    frame = pd.concat([pd.Series(realized).rename("realized"),
                       pd.Series(pred_var).rename("pred_var")], axis=1, join="inner")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame[frame["pred_var"] > 0]
    return frame["realized"], frame["pred_var"]


def bias_statistic(realized: pd.Series, pred_var: pd.Series) -> float:
    """``std(realized_t / sqrt(pred_var_t))`` over the aligned dates.

    1.0 is unbiased, above 1 means the model under-forecast risk (realized
    moves were larger than predicted), below 1 means it over-forecast. The
    standard deviation is the sample one (ddof=1) and is taken about the series'
    own mean, so a non-zero mean return does not by itself inflate the bias.
    """
    r, s2 = _aligned(realized, pred_var)
    if len(r) < 2:
        return np.nan
    return float((r / np.sqrt(s2)).std())


def _mean_log_ratio(realized_var: pd.Series, pred_var: pd.Series) -> float:
    """``mean(log(realized_var_t / pred_var_t))``, realized floored at VAR_FLOOR."""
    rv, s2 = _aligned(realized_var, pred_var)
    if len(rv) == 0:
        return np.nan
    return float(np.log(np.maximum(rv, VAR_FLOOR) / s2).mean())


def log_variance_ratio(realized: pd.Series, pred_var: pd.Series) -> float:
    """``mean(log(realized_t^2 / pred_var_t))``; negative means over-forecast.

    The squared realized return is clipped at a tiny floor so that a week with
    an exactly zero return does not produce ``log 0``.
    """
    r, s2 = _aligned(realized, pred_var)
    return _mean_log_ratio(r ** 2, s2)


def qlike(realized: pd.Series, pred_var: pd.Series) -> float:
    """``mean(realized^2/pred - log(realized^2/pred) - 1)`` (Patton 2011).

    The Gaussian quasi-likelihood loss, written so that a perfect forecast
    scores exactly 0: with ``x = realized^2 / pred``, ``x - log x - 1`` is zero
    at ``x = 1`` and strictly positive everywhere else, steeply so as ``x``
    grows (an under-forecast) and gently as ``x -> 0`` (an over-forecast).

    Lower is better. The squared realized return is floored at ``VAR_FLOOR``,
    the same floor ``log_variance_ratio`` uses, so a week with an exactly zero
    return does not produce ``log 0``.
    """
    r, s2 = _aligned(realized, pred_var)
    if len(r) == 0:
        return np.nan
    ratio = np.maximum(r ** 2, VAR_FLOOR) / s2
    return float((ratio - np.log(ratio) - 1.0).mean())


def mincer_zarnowitz(realized: pd.Series, pred_var: pd.Series) -> tuple[float, float]:
    """OLS of ``realized_t^2`` on ``pred_var_t`` with an intercept -> (slope, intercept).

    Slope 1 and intercept 0 is the ideal: the predicted variance is an unbiased
    forecast of realized variance *and* moves one-for-one with it. A slope well
    below 1 says the model's variation over time is too large relative to what
    realized variance actually does.
    """
    r, s2 = _aligned(realized, pred_var)
    # A constant prediction carries no information about the variation in
    # realized variance, and the regression is singular.
    if len(r) < 3 or s2.max() == s2.min():
        return np.nan, np.nan
    slope, intercept = np.polyfit(s2.values, (r.values ** 2), 1)
    return float(slope), float(intercept)


def rolling_bias(realized: pd.Series, pred_var: pd.Series, window: int = 52) -> pd.Series:
    """The bias statistic over a rolling ``window`` of dates, for plots.

    The first ``window - 1`` entries are NaN, as with any pandas rolling
    statistic.
    """
    r, s2 = _aligned(realized, pred_var)
    return (r / np.sqrt(s2)).rolling(window).std()


def rolling_factor_bias(risk_diag: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.Series:
    """The factor bias statistic over a rolling ``window`` of rebalance rows.

    The primary factors are *pooled*: each row contributes the mean of
    ``realized_var_factor_k / pred_var_factor_k`` across its factors, and the
    statistic is the square root of the mean of that over the window —
    ``sqrt(mean_{t, k}(realized / predicted))``, the rolling version of the
    ``Factor Bias`` column. One number per date rather than one per factor,
    because the question here is whether the factor block's *level* is drifting.

    Indexed by ``risk_diag.index``; NaN until ``window`` rows have both a
    prediction and a realized week.
    """
    numbers = _factor_numbers(risk_diag)
    if not numbers:
        return pd.Series(np.nan, index=risk_diag.index)
    ratios = pd.DataFrame({
        k: risk_diag[f"realized_var_factor_{k}"] / risk_diag[f"pred_var_factor_{k}"]
        for k in numbers
    }, index=risk_diag.index).replace([np.inf, -np.inf], np.nan)
    pooled = ratios.mean(axis=1).dropna()
    return np.sqrt(pooled.rolling(window).mean()).reindex(risk_diag.index)


def add_rolling_calibration(risk_diag: pd.DataFrame, oos_returns: pd.Series,
                            rebalance_freq: int,
                            window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """``risk_diag`` plus the two rolling calibration columns.

    ``rolling_bias_<window>``         the portfolio bias statistic over the
                                      trailing ``window`` *rebalance rows*
                                      (not weeks), scored the same way the
                                      whole-run ``Vol Bias`` is: the realized
                                      return of each prediction's first held
                                      week over its predicted volatility.
    ``rolling_factor_bias_<window>``  ``rolling_factor_bias`` — the same over
                                      the primary factors, pooled.

    Both are NaN until ``window`` scored rows exist, and on any row with no
    realized week (the last one always). The frame is a copy; the saved
    ``risk_diagnostics.parquet`` is never rewritten.
    """
    out = risk_diag.copy()
    realized = first_held_week(oos_returns, risk_diag, rebalance_freq)
    out[f"rolling_bias_{window}"] = rolling_bias(
        realized, risk_diag["pred_var_port"], window).reindex(risk_diag.index)
    out[f"rolling_factor_bias_{window}"] = rolling_factor_bias(risk_diag, window)
    return out


def rolling_calibration_summary(rolling: pd.DataFrame,
                                window: int = ROLLING_WINDOW,
                                band: tuple = CALIBRATION_BAND) -> pd.Series:
    """The four risk-table columns describing a ``rolling_bias`` series.

    ``Roll Bias Last`` is where the model stands now, ``Min`` / ``Max`` how far
    it wandered over the run, and ``% Out [lo,hi]`` the share of the steps that
    *have* a rolling bias whose value falls outside ``band`` — one number for
    "how often was this model materially mis-scaled".
    """
    column = f"rolling_bias_{window}"
    series = (rolling[column].dropna() if column in rolling.columns
              else pd.Series(dtype=float))
    if series.empty:
        return pd.Series({"Roll Bias Last": np.nan, "Roll Bias Min": np.nan,
                          "Roll Bias Max": np.nan,
                          f"% Out [{band[0]},{band[1]}]": np.nan})
    outside = (series < band[0]) | (series > band[1])
    return pd.Series({
        "Roll Bias Last": round(float(series.iloc[-1]), 3),
        "Roll Bias Min": round(float(series.min()), 3),
        "Roll Bias Max": round(float(series.max()), 3),
        f"% Out [{band[0]},{band[1]}]": round(float(outside.mean()) * 100, 1),
    })


# ---------------------------------------------------------------------------
# Per-direction decomposition (k-frame models only)
# ---------------------------------------------------------------------------

def _direction_numbers(risk_diag: pd.DataFrame) -> list[int]:
    """The j of every ``pred_dir_j`` column that has a ``real_dir_j`` partner."""
    numbers = []
    for column in risk_diag.columns:
        if column.startswith("pred_dir_"):
            j = int(column.rsplit("_", 1)[1])
            if f"real_dir_{j}" in risk_diag.columns:
                numbers.append(j)
    return sorted(numbers)


def has_directions(risk_diag: pd.DataFrame) -> bool:
    """True when the frame carries the per-direction columns (``frame.enabled``)."""
    return bool(_direction_numbers(risk_diag)) and "pred_spec" in risk_diag.columns


def direction_bias(risk_diag: pd.DataFrame) -> pd.DataFrame:
    """Where the portfolio's risk forecast went wrong, direction by direction.

    Only meaningful for a model presented as a k-frame
    (``covariance.frame.enabled``), which is what writes the ``pred_dir_j`` /
    ``real_dir_j`` / ``pred_spec`` / ``real_spec`` / ``real_cross`` columns —
    see ``pipeline/backtest.py::direction_diagnostics``. The predicted pieces
    sum to ``w' Sigma w`` and the realized ones to ``(w' r)^2``, so their
    difference is the whole of the portfolio's forecast error and can be split:

        Bias       sqrt(mean(real_j) / mean(pred_j))   1.0 is unbiased, above 1
                                                       under-forecast — the same
                                                       root-mean-square ratio
                                                       ``factor_risk_metrics``
                                                       uses, the sign having been
                                                       squared away
        Pred/Real  the mean predicted and realized contribution, in weekly
                   variance units
        Gap        ``mean(real) - mean(pred)``
        Gap Share  that gap as a share of the total gap, so the rows say which
                   direction the portfolio-level bias actually came from. Shares
                   sum to 1 and can be negative: a direction that was
                   over-forecast offsets the others.

    One row per direction (``Direction 1 .. k``), plus ``Specific`` for the part
    of the return orthogonal to every direction and ``Cross`` for the cross
    products between them, which the model predicts as zero (F is diagonal in
    the frame) and so has no ``Bias``. Directions a step did not have — the
    active rank varies from window to window under ``rank: mp`` — are simply NaN
    on that step and are averaged over the steps that did have them, which ``n``
    counts.

    Returns an empty frame when the columns are absent.
    """
    numbers = _direction_numbers(risk_diag)
    if not numbers or "pred_spec" not in risk_diag.columns:
        return pd.DataFrame()

    pairs = [(f"Direction {j}", f"pred_dir_{j}", f"real_dir_{j}") for j in numbers]
    pairs.append(("Specific", "pred_spec", "real_spec"))

    rows = {}
    for label, pred_col, real_col in pairs:
        real, pred = _aligned(risk_diag[real_col], risk_diag[pred_col])
        mean_pred = float(pred.mean()) if len(pred) else np.nan
        mean_real = float(real.mean()) if len(real) else np.nan
        rows[label] = pd.Series({
            "Bias": np.sqrt(mean_real / mean_pred) if len(pred) and mean_pred > 0 else np.nan,
            "Pred": mean_pred, "Real": mean_real, "Gap": mean_real - mean_pred,
            "n": int(len(real)),
        })

    cross = pd.Series(risk_diag.get("real_cross", np.nan)).replace(
        [np.inf, -np.inf], np.nan).dropna()
    rows["Cross"] = pd.Series({
        "Bias": np.nan, "Pred": 0.0,
        "Real": float(cross.mean()) if len(cross) else np.nan,
        "Gap": float(cross.mean()) if len(cross) else np.nan,
        "n": int(len(cross)),
    })

    table = pd.DataFrame(rows).T
    total_gap = table["Gap"].sum()
    table["Gap Share"] = table["Gap"] / total_gap if total_gap != 0 else np.nan
    table = table[["Bias", "Pred", "Real", "Gap", "Gap Share", "n"]]
    table["n"] = table["n"].astype(int)
    table.index.name = "Direction"
    return table


def direction_summary(table: pd.DataFrame, top: int = 3) -> str:
    """A one-line reading of ``direction_bias``: the ``top`` directions plus the rest.

    The directions are ranked by absolute gap share, so the line names the ones
    that actually carry the portfolio's forecast error, and ``Specific`` and
    ``Cross`` are always shown because they are the two places the *factor*
    story can be wrong without any single direction looking wrong.
    """
    if table.empty:
        return ""
    directions = table[table.index.str.startswith("Direction")]
    ranked = directions.reindex(
        directions["Gap Share"].abs().sort_values(ascending=False).index)[:top]
    parts = [f"{label} {row['Gap Share']:+.0%} (bias {row['Bias']:.2f})"
             for label, row in ranked.iterrows()]
    for label in ("Specific", "Cross"):
        if label in table.index:
            row = table.loc[label]
            bias = f", bias {row['Bias']:.2f}" if np.isfinite(row["Bias"]) else ""
            parts.append(f"{label} {row['Gap Share']:+.0%}{bias}")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Per-strategy tables
# ---------------------------------------------------------------------------

def first_held_week(oos_returns: pd.Series, risk_diag: pd.DataFrame,
                    rebalance_freq: int) -> pd.Series:
    """Realized strategy return of the first week each prediction's weights are held.

    The weights chosen at a rebalance date are held for ``rebalance_freq``
    weeks; ``oos_returns`` is weekly and dated by the week the return was
    earned, so those weeks are the ``rebalance_freq`` entries *after* the
    rebalance date. The prediction is a one-week variance, so only the first of
    them is scored. The returned series is indexed by the rebalance date, so it
    aligns with ``risk_diag``.
    """
    returns = pd.Series(oos_returns).dropna()
    realized = {}
    for date in risk_diag.index:
        held = returns.loc[returns.index > date][:rebalance_freq]
        if len(held) > 0:
            realized[date] = float(held.iloc[0])
    return pd.Series(realized, dtype=float).reindex(risk_diag.index)


def portfolio_risk_metrics(oos_returns: pd.Series, risk_diag: pd.DataFrame,
                           rebalance_freq: int) -> pd.Series:
    """Score ``pred_var_port`` against the realized return of the first held week.

    ``QLIKE`` is the Patton (2011) quasi-likelihood loss over the same dates —
    a *loss*, so lower is better and 0 is unattainable in practice (a squared
    weekly return is a noisy proxy for the week's variance), useful only for
    ranking two models on the same returns.

    ``Pred Vol`` is the mean predicted weekly volatility annualised
    (``mean(sqrt(pred_var_port)) * sqrt(52)``, in percent) and ``Realized Vol``
    the annualised standard deviation of the same first-held weeks — so the two
    are computed over the same dates and are directly comparable. ``n`` is how
    many rebalance dates had both a prediction and a realized week.
    """
    pred_var = risk_diag["pred_var_port"]
    realized = first_held_week(oos_returns, risk_diag, rebalance_freq)
    r, s2 = _aligned(realized, pred_var)

    slope, intercept = mincer_zarnowitz(realized, pred_var)
    ann = np.sqrt(WEEKLY_FREQ) * 100
    return pd.Series({
        "Vol Bias": round(bias_statistic(realized, pred_var), 3),
        "QLIKE": round(qlike(realized, pred_var), 3),
        "Log Var Ratio": round(log_variance_ratio(realized, pred_var), 3),
        "MZ Slope": round(slope, 3),
        "MZ Intercept": round(intercept, 6),
        "Pred Vol": round(float(np.sqrt(s2).mean()) * ann, 2) if len(s2) else np.nan,
        "Realized Vol": round(float(r.std()) * ann, 2) if len(r) > 1 else np.nan,
        "n": int(len(r)),
    })


def _factor_numbers(risk_diag: pd.DataFrame) -> list[int]:
    """The k of every ``pred_var_factor_k`` column that has a realized partner."""
    numbers = []
    for column in risk_diag.columns:
        if column.startswith("pred_var_factor_"):
            k = int(column.rsplit("_", 1)[1])
            if f"realized_var_factor_{k}" in risk_diag.columns:
                numbers.append(k)
    return sorted(numbers)


def factor_risk_metrics(risk_diag: pd.DataFrame) -> pd.DataFrame:
    """Per primary factor: bias statistic and mean log variance ratio.

    ``realized_var_factor_k`` is already a squared return, so the bias statistic
    is computed as ``sqrt(mean(realized_var / pred_var))`` — a root-mean-square
    ratio rather than the standard deviation used for the portfolio, since the
    sign of the factor return was squared away. The reading is the same: 1.0 is
    unbiased, above 1 under-forecast, below 1 over-forecast.

    One row per factor, indexed ``Factor 1 .. Factor K_primary``; ``n`` is how
    many steps contributed (the last step has no realized week).
    """
    rows = {}
    for k in _factor_numbers(risk_diag):
        realized_var, pred_var = _aligned(risk_diag[f"realized_var_factor_{k}"],
                                          risk_diag[f"pred_var_factor_{k}"])
        bias = (float(np.sqrt((realized_var / pred_var).mean()))
                if len(realized_var) else np.nan)
        rows[f"Factor {k}"] = pd.Series({
            "Bias": round(bias, 3),
            "Log Var Ratio": round(_mean_log_ratio(realized_var, pred_var), 3),
            "n": int(len(realized_var)),
        })
    table = pd.DataFrame(rows).T
    table.index.name = "Factor"
    return table


def factor_bias_summary(factor_table: pd.DataFrame) -> pd.Series:
    """The min, max and median factor bias — the three columns the risk table carries.

    A spread far from 1 in either direction says the factor covariance is
    mis-scaled factor by factor even when the portfolio-level bias looks fine.
    """
    bias = (factor_table["Bias"].astype(float)
            if "Bias" in factor_table.columns else pd.Series(dtype=float))
    bias = bias.dropna()
    if bias.empty:
        return pd.Series({"Factor Bias Min": np.nan, "Factor Bias Max": np.nan,
                          "Factor Bias Median": np.nan})
    return pd.Series({
        "Factor Bias Min": round(float(bias.min()), 3),
        "Factor Bias Max": round(float(bias.max()), 3),
        "Factor Bias Median": round(float(bias.median()), 3),
    })
