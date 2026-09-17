"""
Univariate (GJR-)GARCH: fitting, and running the recursion at fixed parameters.

Both covariance components fit GARCH models — ``factor_cov`` on daily factor
returns, ``idio`` on daily residual returns — so the fitting routines, the
parameter layout, and the variance recursion live here and are imported by
both.

The model is a constant-mean GJR-GARCH(p, o, q) on returns scaled by 100
(``arch`` optimises far more comfortably in percent), with ``e_t = 100 r_t - mu``:

    h_t = omega + sum_i alpha_i e^2_{t-i}
                + sum_j gamma_j e^2_{t-j} 1[e_{t-j} < 0]
                + sum_k beta_k h_{t-k}

``o = 1`` turns on the single leverage term, which is what makes it GJR rather
than plain GARCH. ``arch`` reports the parameters of such a model in the order
``[mu, omega, alpha_1..alpha_p, gamma_1..gamma_o, beta_1..beta_q]``.

Two ways to run it. ``fit_garch_single`` / ``fit_garch_parallel`` *optimise* the
parameters, which is the expensive part (hundreds of assets, refit only every
``refit_freq`` walk-forward steps). ``garch_variance_paths`` *evaluates* the
recursion above at parameters already fitted, vectorised over assets, which is
cheap enough to redo at every step so the variance path always ends at today.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed

# ``arch`` fits on returns x 100; variances therefore come back x 100^2.
PERCENT = 100.0

# The optimiser needs a reasonable sample; below this the asset gets no fit.
MIN_OBSERVATIONS = 100


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_garch_single(ticker, daily_returns, p=1, o=0, q=1, starting_values=None):
    """Fit one constant-mean GJR-GARCH(p, o, q) column.

    Returns ``(ticker, conditional variances (Series, in the units of
    ``daily_returns``), parameter vector)``, or ``(ticker, None, None)`` when
    there are fewer than ``MIN_OBSERVATIONS`` observations or the fit raises.
    """
    try:
        r = daily_returns[ticker].dropna() * PERCENT
        if len(r) < MIN_OBSERVATIONS:
            return ticker, None, None
        model = arch_model(r, vol="GARCH", p=p, o=o, q=q, rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=False, starting_values=starting_values)
        cond_var = res.conditional_volatility ** 2 / PERCENT ** 2
        return ticker, cond_var, res.params.values.copy()
    except Exception:
        return ticker, None, None


def fit_garch_parallel(tickers, daily_returns, p=1, o=0, q=1, n_jobs=-1, prev_params=None):
    """Fit per-asset GARCH in parallel. ``prev_params`` warm-starts each fit."""
    prev = prev_params or {}
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(fit_garch_single)(t, daily_returns, p, o, q, prev.get(t))
        for t in tickers
    )
    garch_vars, new_params = {}, {}
    for ticker, cond_var, params in results:
        if cond_var is not None:
            garch_vars[ticker] = cond_var
            new_params[ticker] = params
    return pd.DataFrame(garch_vars), new_params


# ---------------------------------------------------------------------------
# The recursion at fixed parameters
# ---------------------------------------------------------------------------

def unpack_params(params, p: int, o: int, q: int):
    """Split ``arch``'s constant-mean GJR-GARCH parameter vector into its blocks.

    ``params`` is one vector ``(2 + p + o + q,)`` or a stack of them
    ``(N, 2 + p + o + q)``. Returns ``(mu, omega, alpha, gamma, beta)`` with the
    lag blocks *lag-major*: ``alpha[i]`` is the i-th lag's coefficient, a scalar
    for one asset and an ``(N,)`` array for a stack. That is what lets the same
    recursion serve one factor and five hundred stocks.
    """
    theta = np.asarray(params, dtype=float)
    mu, omega = theta[..., 0], theta[..., 1]
    alpha = np.moveaxis(theta[..., 2:2 + p], -1, 0)
    gamma = np.moveaxis(theta[..., 2 + p:2 + p + o], -1, 0)
    beta = np.moveaxis(theta[..., 2 + p + o:2 + p + o + q], -1, 0)
    return mu, omega, alpha, gamma, beta


def gjr_step(omega, alpha, gamma, beta, e2_lags, neg_lags, h_lags):
    """One step of the GJR-GARCH(p, o, q) variance recursion.

        h = omega + sum_i alpha_i e2_lags[i]
                  + sum_j gamma_j neg_lags[j]
                  + sum_k beta_k h_lags[k]

    The three lag sequences are *most recent first*: ``e2_lags[0]`` is
    e^2_{t-1}, ``neg_lags[0]`` is e^2_{t-1} 1[e_{t-1} < 0], ``h_lags[0]`` is
    h_{t-1}. They may be longer than the model's orders; the extra entries are
    ignored. Every value is a scalar or an ``(N,)`` array, so the step is
    vectorised over assets when the parameters are.
    """
    h = np.array(omega, dtype=float, copy=True)
    for i, a in enumerate(alpha):
        h = h + a * e2_lags[i]
    for j, g in enumerate(gamma):
        h = h + g * neg_lags[j]
    for k, b in enumerate(beta):
        h = h + b * h_lags[k]
    return h


def forecast_next_variance(params, r_pct, h_pct, p: int, o: int, q: int) -> float:
    """One-step-ahead variance h_{T+1} of a constant-mean GJR-GARCH(p, o, q).

    ``r_pct`` (returns) and ``h_pct`` (conditional variances) must both be on
    the percent scale the models are fitted on — ``fit_garch_single`` divides
    the variance back by 100^2, so multiply it up again before passing it here.
    With ``e_t = r_t - mu``:

        h_{T+1} = omega + sum_i alpha_i e^2_{T+1-i}
                        + sum_j gamma_j e^2_{T+1-j} 1[e_{T+1-j} < 0]
                        + sum_k beta_k h_{T+1-k}

    Returns the forecast on the percent^2 scale it was given.
    """
    mu, omega, alpha, gamma, beta = unpack_params(params, p, o, q)
    e = np.asarray(r_pct, dtype=float) - mu
    e2 = e ** 2
    neg = e2 * (e < 0)
    h = np.asarray(h_pct, dtype=float)
    return float(gjr_step(omega, alpha, gamma, beta, e2[::-1], neg[::-1], h[::-1]))


@dataclass
class GarchPaths:
    """A fixed-parameter filter run over one window, in the units of the input."""
    daily_var: pd.DataFrame     # (T, n) conditional variance h_t, dated like the input
    next_var: pd.Series         # (n,) one-step-ahead forecast h_{T+1}


def garch_variance_paths(returns: pd.DataFrame, params: dict,
                         p: int = 1, o: int = 1, q: int = 1) -> GarchPaths:
    """Run the GJR-GARCH recursion at *already fitted* parameters, all assets at once.

    ``params`` maps column name -> the parameter vector ``fit_garch_single``
    returned. Columns without an entry are skipped; the rest are filtered
    together, one vectorised ``gjr_step`` per date, which is what makes it cheap
    enough to redo at every walk-forward step (N ~ 500, T ~ 520) instead of only
    at a refit.

    The recursion is run one step past the end of the sample, so ``next_var`` is
    the same h_{T+1} that ``forecast_next_variance`` computes, by the same code.

    Pre-sample values: e^2 and h start at the window's mean e^2 per asset, and
    the leverage term at half of it (about half the shocks are negative). With
    beta near 1 that choice is forgotten within a few months, and the windows
    this runs on are two years long. A missing return is treated as a zero
    shock (e_t = 0) rather than dropped, so every asset keeps the same dates.
    """
    names = [c for c in returns.columns if c in params]
    if not names:
        empty = pd.DataFrame(index=returns.index, columns=pd.Index([], dtype=object), dtype=float)
        return GarchPaths(daily_var=empty, next_var=pd.Series(dtype=float))

    mu, omega, alpha, gamma, beta = unpack_params(
        np.vstack([params[c] for c in names]), p, o, q)

    r = returns[names].values * PERCENT
    e = np.where(np.isnan(r), 0.0, r - mu)
    e2 = e ** 2
    neg = e2 * (e < 0)

    T, N = e.shape
    lags = max(p, o, q)
    backcast = e2.mean(axis=0)

    e2_pad = np.vstack([np.tile(backcast, (lags, 1)), e2])
    neg_pad = np.vstack([np.tile(0.5 * backcast, (lags, 1)), neg])
    h_pad = np.empty((lags + T + 1, N))
    h_pad[:lags] = backcast

    for t in range(T + 1):
        row = lags + t
        # ``x[row - 1::-1]`` is the history most recent first — a view, not a copy.
        h_pad[row] = gjr_step(omega, alpha, gamma, beta,
                              e2_pad[row - 1::-1], neg_pad[row - 1::-1], h_pad[row - 1::-1])

    h = np.maximum(h_pad[lags:], 0.0) / PERCENT ** 2
    return GarchPaths(
        daily_var=pd.DataFrame(h[:T], index=returns.index, columns=names),
        next_var=pd.Series(h[T], index=names),
    )
