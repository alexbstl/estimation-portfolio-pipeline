"""Stage D: stock-specific signals, turned into a residual alpha the same way.

Stages A to C forecast a premium per *column* of the risk model (``mu = X pi``).
The estimators here forecast something about the *stock* instead, and all of
them hand it to the optimizer by one recipe (Grinold & Kahn 2000, "alpha = IC x
volatility x score"):

    z   = robust_zscore(raw)                     median/MAD clip at 3, then mean 0 / SD 1
    mu  = ic_prior * sqrt(D) * z                 D: the risk model's weekly specific variance
    mu <- mu - B (B'B)^+ B' mu                   residualised on the risk model's exposures

The last step makes ``B' mu = 0``: the alpha carries no bet on any factor the
risk model prices, so what the backtest scores is the stock-specific part and
nothing else. A subclass may keep one block out of that projection
(``unhedged_groups``) when the signal is *meant* to live there.

The pre-registration — the formulas, the bar, the windows, and the one
amendment (the robust clip) — is ``docs/stage_d_preregistration.md``; the spec is
``specs/alpha_stageD.yaml``. Two of the three estimators live here;
``earnings_drift`` has its own module because it reads a data file.

Timing convention, shared by all three: the training window ends on the
rebalance date ``t``, and its last row is week ``t`` — the week ending on the
rebalance date, whose return is known when the book is traded. "Weeks
``t-52 .. t-4``" are rows ``T-53 .. T-5`` of a window ``T`` rows long.
"""
from __future__ import annotations

from abc import abstractmethod

import numpy as np
import pandas as pd

from pipeline.estimation.characteristics import (DEFAULT_INDUSTRY_MIN_MEMBERS,
                                                 orthogonalize,
                                                 weekly_fundamental_values)

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .factor_history import factor_group

# Grinold's IC prior: the forecast skill ``mu`` is scaled to. Fixed by the
# pre-registration; it sets the size of ``mu`` against the risk term and moves
# no source-level number (the IC is a rank correlation).
DEFAULT_IC_PRIOR = 0.02

# The robust clip: median +/- 3 robust SD, the robust SD being the MAD scaled
# to the normal's SD.
CLIP_ROBUST_SD = 3.0
MAD_TO_SD = 1.4826


# ---------------------------------------------------------------------------
# raw signal -> mu
# ---------------------------------------------------------------------------

def robust_zscore(raw, n_sd: float = CLIP_ROBUST_SD) -> np.ndarray:
    """Clip at ``median +/- n_sd`` robust SDs, then rescale to mean 0 / SD 1.

    The robust SD is ``1.4826 x MAD``, which no single value can move — the
    reason this is not ``characteristics.winsorize_and_standardize``, whose
    raw-moment clip one EDGAR tagging error (an EPS of 860,000 dollars) turns
    into a constant cross-section (pre-registration, Amendment 1). A MAD of
    zero (more than half the names at one value) falls back to the SD. NaN
    entries — a name with no value — come back 0, the cross-sectional mean;
    a cross-section with no spread comes back all zeros.
    """
    x = np.asarray(raw, dtype=float)
    out = np.zeros_like(x)
    valid = np.isfinite(x)
    if valid.sum() < 2:
        return out
    values = x[valid]
    center = np.median(values)
    scale = MAD_TO_SD * np.median(np.abs(values - center))
    if not scale > 0:
        scale = values.std()
    clipped = np.clip(values, center - n_sd * scale, center + n_sd * scale)
    spread = clipped.std()
    if spread > 0:
        out[valid] = (clipped - clipped.mean()) / spread
    return out


def grinold_mu(z, specific_var, ic_prior: float) -> np.ndarray:
    """``ic_prior * sqrt(D) * z`` — a one-week residual alpha, in weekly units."""
    return ic_prior * np.sqrt(np.maximum(np.asarray(specific_var, dtype=float), 0.0)) \
        * np.asarray(z, dtype=float)


def factor_groups(cov_est) -> list:
    """The group of every column of ``B``: market, sector, style, industry or residual.

    Read off the estimate's factor names (``factor_history.factor_group``, which
    raises on a basis that is not the characteristic model's). Columns a
    residual step stacked beyond the named ones are residual.
    """
    names = list(cov_est.factor_names or [])
    groups = [factor_group(name) for name in names]
    return groups + ["residual"] * (cov_est.B.shape[1] - len(groups))


class StockSignalEstimator(ReturnEstimator):
    """The shared recipe: ``raw_signal`` -> robust z -> Grinold -> residualised.

    A subclass implements ``raw_signal`` (one number per name in the window,
    NaN for "no value") and, if its signal belongs to a block of the risk model
    by design, names that block in ``unhedged_groups``.

    Parameters
    ----------
    ic_prior : float
        The IC ``mu`` is scaled to (Grinold). 0.02 by the pre-registration.
    frequency : str or None
        Accepted and ignored: the spec's ``returns.frequency`` is injected into
        every estimator's parameters, and these signals are weekly.
    """

    # Groups of B the residualisation leaves alone. Empty: hedge everything.
    unhedged_groups: tuple = ()

    def __init__(self, ic_prior: float = DEFAULT_IC_PRIOR, frequency: str = None):
        self.ic_prior = float(ic_prior)
        self.frequency = frequency

    @abstractmethod
    def raw_signal(self, cov_est, train_weekly: pd.DataFrame, date) -> tuple:
        """``(raw (N,) array over train_weekly's columns, meta dict)``."""

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None,
                 step=0, **kwargs) -> ReturnEstimate:
        raw, meta = self.raw_signal(cov_est, train_weekly, date)
        z = robust_zscore(raw)
        mu = grinold_mu(z, cov_est.D_diag, self.ic_prior)

        groups = factor_groups(cov_est)
        hedged = [j for j, group in enumerate(groups) if group not in self.unhedged_groups]
        mu = orthogonalize(mu, np.asarray(cov_est.B, dtype=float)[:, hedged])

        meta.update({"n_names": int(len(raw)),
                     "n_with_value": int(np.isfinite(raw).sum()),
                     "unhedged_groups": list(self.unhedged_groups)})
        return ReturnEstimate(mu=mu, meta=meta)


# ---------------------------------------------------------------------------
# 1. Residual momentum
# ---------------------------------------------------------------------------

# Weeks t-52 .. t-4: 49 weeks, the last month (t-3 .. t) skipped.
RESIDUAL_MOMENTUM_FIRST_LAG = 52
RESIDUAL_MOMENTUM_SKIP = 4
# A name needs this many of the 49 weeks in the regression to have a value.
RESIDUAL_MOMENTUM_MIN_WEEKS = 40


def characteristic_residuals(cov_est, train_weekly: pd.DataFrame) -> tuple:
    """``(e (T, N), present (T, N) bool)``: the weekly characteristic-model residuals.

        e_{i,s} = r_{i,s} - X_{i,s-1}' f_s

    over the characteristic block (every column but the residual PCs), read off
    the estimate's own exposure path and factor returns — under the default
    ``lagged`` timing the path row ``s`` is ``X_{s-1}``, so this is exactly the
    residual of the week-``s`` cross-sectional regression the risk model ran,
    before its residual-PCA stage. ``present`` is where the name was in that
    regression (a non-zero market exposure): elsewhere its return in the window
    is a filled zero and ``e`` means nothing.
    """
    if cov_est.exposures is None or cov_est.factor_returns is None:
        raise ValueError(
            "residual_momentum needs the risk model's exposure path and factor "
            "returns (CovEstimate.exposures / factor_returns); use the "
            "characteristic covariance with raw exposures (the default).")
    groups = factor_groups(cov_est)
    char = [j for j, group in enumerate(groups) if group != "residual"]
    path = np.asarray(cov_est.exposures, dtype=float)
    f = np.asarray(cov_est.factor_returns, dtype=float)
    r = train_weekly.to_numpy(dtype=float)
    e = r - np.einsum("tnk,tk->tn", path[:, :, char], f[:, char])
    present = path[:, :, groups.index("market")] != 0.0
    return e, present


@register_return_estimator("residual_momentum")
class ResidualMomentumEstimator(StockSignalEstimator):
    """Residual momentum (Blitz, Huij & Martens 2011).

        RM_i = sum_{s=t-52..t-4} e_{i,s} / sd_{s=t-52..t-4}(e_{i,s})

    ``e`` is the characteristic model's own weekly residual
    (``characteristic_residuals``); the last month is skipped, as in
    price momentum, to step over the one-month reversal. Only weeks the name
    was in the regression count, and it needs ``RESIDUAL_MOMENTUM_MIN_WEEKS``
    of the 49. Blitz et al.'s point is that the residual strips out the
    factor exposures that make plain momentum crash when the factors turn; here
    the residualisation of ``mu`` against ``B`` removes whatever is left of
    them, the residual PCs included.
    """

    def raw_signal(self, cov_est, train_weekly, date):
        e, present = characteristic_residuals(cov_est, train_weekly)
        T = len(train_weekly)
        first = T - 1 - RESIDUAL_MOMENTUM_FIRST_LAG
        last = T - 1 - RESIDUAL_MOMENTUM_SKIP
        if first < 0:
            return np.full(e.shape[1], np.nan), {"short_window": True}
        span, live = e[first:last + 1], present[first:last + 1]
        n = live.sum(axis=0)
        total = np.where(live, span, 0.0).sum(axis=0)
        enough = n >= RESIDUAL_MOMENTUM_MIN_WEEKS
        mean = np.divide(total, n, out=np.zeros(len(n)), where=enough)
        squares = np.where(live, (span - mean) ** 2, 0.0).sum(axis=0)
        sd = np.sqrt(np.divide(squares, n - 1, out=np.zeros(len(n)), where=enough))
        raw = np.full(len(n), np.nan)
        usable = enough & (sd > 0)
        raw[usable] = total[usable] / sd[usable]
        return raw, {"span_weeks": last - first + 1}


# ---------------------------------------------------------------------------
# 2. Industry momentum
# ---------------------------------------------------------------------------

# Weeks t-26 .. t-1: 26 weeks, the current week skipped. Caps are read at
# t-27, the start of the span.
INDUSTRY_MOMENTUM_FIRST_LAG = 26
INDUSTRY_MOMENTUM_SKIP = 1


def industry_return(returns: np.ndarray, caps: np.ndarray) -> tuple:
    """One sub-industry's buy-and-hold return over the span -> ``(value, weighting)``.

    ``returns`` is (weeks, n) for its names, ``caps`` (n,) their market caps at
    the start. Cap-weighted, a name with no cap taking the median cap of those
    that have one; ``"equal"`` when none has one.
    """
    cumulative = np.prod(1.0 + returns, axis=0) - 1.0
    known = np.isfinite(caps) & (caps > 0)
    if not known.any():
        return float(cumulative.mean()), "equal"
    weights = np.where(known, caps, np.median(caps[known]))
    return float(weights @ cumulative / weights.sum()), "cap"


@register_return_estimator("industry_momentum")
class IndustryMomentumEstimator(StockSignalEstimator):
    """Industry momentum (Moskowitz & Grinblatt 1999).

        IM_g = sum_{i in g} cap_i R_i / sum_{i in g} cap_i,   R_i = prod_{s=t-26..t-1}(1 + r_{i,s}) - 1

    per GICS sub-industry ``g`` (``constituents['industry']``, today's
    classification — the risk model's sub-industry block carries the same
    survivorship caveat), over the active names at ``t``; every name gets its
    sub-industry's value. Cap-weighted buy-and-hold, weights the market caps at
    week ``t-27`` (price x shares from the latest filing, what the ``size``
    style uses); see ``industry_return`` for a missing cap. A sub-industry with
    fewer than ``min_members`` active names gives no value.

    **This is a factor-timing signal.** The sub-industry is a column of the
    risk model, so ``mu`` is residualised against every block *but* that one
    (``unhedged_groups``): it is a bet on the industry block by design, and the
    only one of the three signals that is not stock-specific once hedged.

    Parameters
    ----------
    min_members : int
        Active names a sub-industry needs; the risk model's own
        ``industry_min_members``.
    """

    unhedged_groups = ("industry",)

    def __init__(self, ic_prior: float = DEFAULT_IC_PRIOR,
                 min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS,
                 frequency: str = None):
        super().__init__(ic_prior=ic_prior, frequency=frequency)
        self.min_members = int(min_members)
        self.industry_of = None
        self.market_caps = None

    def prepare(self, data: dict) -> None:
        constituents = data.get("constituents")
        if constituents is None or "industry" not in constituents:
            raise ValueError("industry_momentum needs data['constituents'] with an "
                             "'industry' column (the GICS sub-industry).")
        self.industry_of = constituents.set_index("ticker")["industry"]
        # Market caps over the whole weekly index, once. Without the EDGAR
        # slice there are none, and every sub-industry is equal-weighted.
        fundamentals = data.get("fundamentals")
        if fundamentals is None or fundamentals.empty or data.get("prices") is None:
            self.market_caps = None
            return
        size = weekly_fundamental_values(fundamentals, data["prices"],
                                         data["weekly_ret"].index, styles=["size"])["size"]
        self.market_caps = np.exp(size)

    def raw_signal(self, cov_est, train_weekly, date):
        if self.industry_of is None:
            raise ValueError("industry_momentum was not prepared: run it through "
                             "run_walk_forward, or call prepare(data) first.")
        T, N = train_weekly.shape
        start = T - 1 - INDUSTRY_MOMENTUM_FIRST_LAG
        stop = T - 1 - INDUSTRY_MOMENTUM_SKIP
        raw = np.full(N, np.nan)
        if start < 1:
            return raw, {"short_window": True}
        tickers = train_weekly.columns
        returns = train_weekly.to_numpy(dtype=float)[start:stop + 1]
        cap_date = train_weekly.index[start - 1]
        caps = (self.market_caps.loc[cap_date].reindex(tickers).to_numpy(dtype=float)
                if self.market_caps is not None and cap_date in self.market_caps.index
                else np.full(N, np.nan))

        labels = self.industry_of.reindex(tickers).to_numpy()
        weighting = {"cap": 0, "equal": 0}
        for label in pd.unique(labels[pd.notna(labels)]):
            members = np.flatnonzero(labels == label)
            if len(members) < self.min_members:
                continue
            value, how = industry_return(returns[:, members], caps[members])
            raw[members] = value
            weighting[how] += 1
        return raw, {"cap_date": cap_date, "industries_cap_weighted": weighting["cap"],
                     "industries_equal_weighted": weighting["equal"]}
