"""
Score a risk model on how well Sigma_t predicted realized risk, independent of mu.

The walk-forward loop writes one row per rebalance step to
``risk_diagnostics.parquet``: the predicted weekly variance of the chosen
weights, of the equal-weight portfolio over the same active names, and of each
primary factor, plus the squared realized factor return over the following week
(see ``pipeline/backtest.py::risk_diagnostics_row``). This module turns those
predictions and the strategy's realized OOS returns into scores.

The three scores, all on a *variance* prediction ``s2_t`` and a realized return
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
