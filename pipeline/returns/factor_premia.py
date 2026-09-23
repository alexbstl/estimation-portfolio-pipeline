"""Expected returns from shrunk long-run factor premia, in the risk model's basis.

    mu = X_T @ pi_hat

``pi_hat`` is a vector of *premia* — the long-run average weekly return of each
named factor, shrunk toward a prior — and ``X_T`` is the window-end
characteristic exposure matrix. Nothing here is a timing signal: the forecast
for momentum is the same number this week and next, and what moves ``mu`` from
one rebalance to the next is the cross-section drifting across the exposures.

Two things make this different from the Kalman family it sits next to.

**The basis.** With ``frame`` off, a composed characteristic estimate has
``B = [X_T | L]`` — the characteristic exposures at the window end, then the
residual-PCA loadings (``composite.FactorCovarianceEstimator.fit_window``). So
``basis.loadings @ mu_factor`` with the residual entries zeroed is *exactly*
``X_T pi``, and the alpha bets only on directions the risk model prices. The
previous alpha family forecast ten PCA factors refitted every window in a space
the risk model does not use, so most of what it bet on the risk model was
treating as idiosyncratic.

**The estimand.** A premium is a location parameter, so the annual-to-weekly
conversion is ``/ 52``, not ``/ sqrt(52)`` — ``2%`` a year is ``0.000385`` a
week, which is the scale ``mu`` ends up at and the reason ``horizon_weeks``
exists as a knob.

The shrinkage is the textbook normal-normal posterior (Jorion 1986 applied it
to exactly this problem; see ``docs/sources.md``). For factor ``k`` with live
history ``H_k`` of length ``n_k``::

    m_k   = mean(H_k)                      the sample premium
    se_k^2 = var(H_k, ddof=1) / n_k        its standard error
    pi0_k = the prior mean for k's group   (annualised parameter / 52)
    tau_g = the prior SD of the premium    (annualised parameter / 52)
    w_k   = tau_g^2 / (tau_g^2 + se_k^2)
    pi_k  = w_k m_k + (1 - w_k) pi0_k

``w`` is the weight the data gets, and it is a ratio of two *premium*
variances, not of return variances. Worked example, a style: weekly SD ``0.5%``
and ``tau_style = 2%/yr``. At ``n = 104`` (the first window), ``se^2 =
0.005^2/104 = 2.40e-7`` against ``tau^2 = (0.02/52)^2 = 1.48e-7``, so ``w =
0.38`` — the data gets a bit over a third of the say. By ``n = 300`` the
standard error has fallen to ``8.3e-8`` and ``w = 0.64``. Nine years of weekly
data is not much evidence about a mean, and the arithmetic says so.

Two corners of that formula are the levers:

* ``tau_g = 0`` pins a whole group to its prior. With ``prior: zero`` that
  *excludes* the group — which is how a "styles only" variant is written
  (``tau: {sector: 0, industry: 0}``) rather than by adding an estimator. A
  single factor can be pinned the same way, by naming it instead of its group
  (``tau: {reversal: 0}``).
* ``n_k < min_history_weeks`` sets ``w_k = 0`` outright. A sub-industry that
  has been live for eleven weeks has a sample mean, and it is noise.

**The market is excluded by default.** Every champion constraint set carries
``sum(w) = 1``, so adding a constant to every stock's ``mu`` changes the
objective by a constant and moves no weight; the market column of ``X_T`` is
all ones, so its premium is exactly that constant. What survives is the
cross-sectional market bet, which lives in the orthogonalised ``beta`` style
and is priced there. ``include_market: true`` puts it back for a run whose
constraints do not sum to one.

**Sectors and sub-industries are relative.** The panel's identification
restrictions make the sectors sum to zero inside the market and the
sub-industries sum to zero inside their sector
(``characteristic_panel``), so a sector premium is "this sector against the
universe", not a return. With ``prior: zero`` and ``tau_sector = 1%/yr`` most
of them shrink to nearly nothing, and ``meta["premia"]`` reports ``w`` per
factor so that is visible rather than assumed.

Why the usual factor-accuracy table says nothing here: it correlates ``f_hat_t``
with ``f_real_t`` *through time*, and a shrunk premium barely moves through
time, so the correlation is ~0/0 by construction. The source-level metrics that
do apply are the asset-level IC and ``alpha_diagnostics.premium_accuracy``,
which compares the level of each forecast premium against the level the factor
actually realized.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ReturnEstimate, ReturnEstimator, register_return_estimator
from .basis import basis_for
from .factor_history import FactorReturnHistory, factor_group

# Premia are quoted annualised in the spec and used weekly. A mean scales
# linearly with the horizon, so this is a division, not a square root.
WEEKS_PER_YEAR = 52.0

# Prior SD of each group's premium, annualised. These are statements about how
# far from the prior mean the truth plausibly is: 2%/yr for a style says a
# style premium of 6%/yr would be a surprise, which is about right for the
# published estimates and wide enough not to crush a real one.
DEFAULT_TAU = {"market": 0.03, "sector": 0.01, "industry": 0.01, "style": 0.02}

# Prior means for the styles under ``prior: literature``, annualised, per one
# standard deviation of exposure (the style columns are standardised, so that
# is the unit they are in). Signs and rough magnitudes from the papers in
# ``docs/sources.md``; the two zeros are deliberate — a market beta premium is
# the equity premium itself, which the market column already carries, and
# nothing in the literature pins a sign on rate beta.
DEFAULT_LITERATURE_PRIORS = {
    "momentum": +0.03,      # Jegadeesh-Titman 1993
    "reversal": -0.02,      # Jegadeesh 1990, short-horizon reversal
    "volatility": -0.02,    # Ang-Hodrick-Xing-Zhang 2006, the low-vol anomaly
    "beta": 0.0,            # Frazzini-Pedersen 2014: flat-to-negative, not signed here
    "rate_beta": 0.0,
    "size": -0.01,          # Fama-French 1992, on log market cap
    "value": +0.02,         # Fama-French 1992, on book-to-market
}

# The equity premium, annualised: the prior mean of the market factor under
# ``prior: literature``. Unused by default, the market being excluded.
DEFAULT_MARKET_PRIOR = 0.05


def shrink_premium(history, prior_mean: float, tau: float,
                   min_history: int) -> dict:
    """The normal-normal posterior premium for one factor. Weekly units.

    ``history`` is the factor's live weekly returns, ``prior_mean`` and ``tau``
    are already weekly. Returns the five numbers ``meta["premia"]`` carries:
    ``m`` (sample mean), ``se`` (its standard error), ``w`` (the weight the
    data gets), ``pi`` (the shrunk premium) and ``n``.

    The data gets no weight at all in three cases, each of which is a statement
    that the sample mean carries no usable information: fewer than
    ``min_history`` weeks, fewer than two weeks (no standard error exists), or
    ``tau = 0`` (the group is pinned to its prior by configuration). The weight
    is written ``1 / (1 + se^2/tau^2)`` rather than ``tau^2/(tau^2 + se^2)`` so
    that a very large ``tau`` gives ``w -> 1`` instead of ``inf/inf``.
    """
    values = np.asarray(history, dtype=float)
    n = int(len(values))
    if n == 0:
        return {"m": np.nan, "se": np.nan, "w": 0.0, "pi": prior_mean, "n": 0}

    m = float(np.mean(values))
    se = float(np.sqrt(np.var(values, ddof=1) / n)) if n >= 2 else np.nan

    if n < min_history or n < 2 or tau <= 0:
        w = 0.0
    else:
        w = float(1.0 / (1.0 + (se ** 2) / (tau ** 2)))
    return {"m": m, "se": se, "w": w, "pi": w * m + (1.0 - w) * prior_mean, "n": n}


@register_return_estimator("factor_premia")
class FactorPremiaEstimator(ReturnEstimator):
    """``mu = horizon_weeks * X_T @ pi_hat`` from shrunk long-run factor premia.

    See the module docstring for the estimand and the shrinkage. The state this
    carries between walk-forward steps is one ``FactorReturnHistory``: the
    expanding store of every weekly factor return it has been shown, which is
    what makes the premium a long-run average rather than a window average.

    Parameters
    ----------
    horizon_weeks : int
        How many weeks of premium ``mu`` states. The premium is a per-week
        mean, so ``mu`` scales linearly with it; this is the knob for the scale
        of ``mu`` against the risk term, and the one to sweep rather than the
        risk aversion (see the mu diagnostics' ``mu_std`` vs ``ra_term_scale``).
        ``factor_forecast`` stays weekly whatever this is, so
        ``factor_forecast.parquet`` is comparable across horizons.

        The scaling is exact only for a slow exposure. ``reversal`` is a
        four-week signal: a stock's reversal exposure has turned over entirely
        by week 13, so ``13 * pi_reversal`` claims a premium the position will
        not be held long enough to earn. Give reversal ``tau: 0`` in a long-
        horizon row, or cap the horizon per style.
    min_history_weeks : int
        Below this many live weeks a factor gets its prior, full stop.
    prior : {"zero", "literature"}
        Where the prior means come from. ``zero`` puts ``pi0 = 0`` on every
        group — the honest null, and the primary cell. ``literature`` takes the
        styles from ``literature_priors`` and the market from ``market_prior``;
        sectors and sub-industries are relative contrasts with no published
        level, so they stay at zero either way.
    include_market : bool
        Whether the market premium enters ``mu``. False by default: under a
        ``sum(w) = 1`` constraint a constant in ``mu`` moves nothing. The
        premium is still estimated and reported in ``meta["premia"]``, with
        ``pi`` set to the applied value of 0.
    tau : dict
        Prior SD of the premium, annualised, keyed by group *or* by an
        individual factor name — a name wins over its group, which is how one
        style is pinned without touching the rest. ``0`` pins the factor (or
        the group) to its prior; with ``prior: zero`` that excludes it. So
        ``tau: {sector: 0, industry: 0}`` is the "styles only" variant and
        ``tau: {reversal: 0}`` drops the one style whose exposure turns over
        too fast to earn a long-horizon premium.
    literature_priors : dict
        Annualised prior means per style, used only under ``prior: literature``.
        A style absent from the dict gets 0.
    market_prior : float
        Annualised prior mean for the market, used only under
        ``prior: literature``.
    frequency : str or None
        Accepted and ignored. The spec's ``returns.frequency`` is injected into
        every estimator's parameters; a premium is a weekly mean of weekly
        factor returns and has no daily form.
    """

    def __init__(self, horizon_weeks: int = 1, min_history_weeks: int = 104,
                 prior: str = "zero", include_market: bool = False,
                 tau: dict = None, literature_priors: dict = None,
                 market_prior: float = DEFAULT_MARKET_PRIOR,
                 frequency: str = None):
        if prior not in ("zero", "literature"):
            raise ValueError(
                f"factor_premia prior must be 'zero' or 'literature', got {prior!r}")
        self.horizon_weeks = int(horizon_weeks)
        self.min_history_weeks = int(min_history_weeks)
        self.prior = prior
        self.include_market = bool(include_market)
        self.tau = {**DEFAULT_TAU, **(tau or {})}
        self.literature_priors = {**DEFAULT_LITERATURE_PRIORS,
                                  **(literature_priors or {})}
        self.market_prior = float(market_prior)
        self.frequency = frequency
        self.history = FactorReturnHistory()

    # -- the priors --------------------------------------------------------
    def prior_mean(self, name: str, group: str) -> float:
        """Weekly prior mean for one factor. See the ``prior`` parameter."""
        if self.prior == "zero":
            return 0.0
        if group == "market":
            return self.market_prior / WEEKS_PER_YEAR
        if group == "style":
            return self.literature_priors.get(name, 0.0) / WEEKS_PER_YEAR
        return 0.0        # sectors and sub-industries: relative, no level

    def prior_sd(self, name: str, group: str) -> float:
        """Weekly prior SD of the premium for one factor.

        A ``tau`` entry under the factor's own name wins over the one under its
        group, so a single style can be pinned to its prior without moving the
        rest of the block. See the ``tau`` parameter.
        """
        return float(self.tau.get(name, self.tau.get(group, 0.0))) / WEEKS_PER_YEAR

    # -- the estimate ------------------------------------------------------
    def estimate(self, cov_est, train_weekly, train_daily=None, date=None,
                 step=0, **kwargs) -> ReturnEstimate:
        basis = basis_for(cov_est, kwargs)
        names = basis.primary_factor_names()
        # Raises on a basis whose columns are not named characteristic factors,
        # naming the spec settings that fix it. Deliberately the first thing
        # that happens: a PCA or eigenframe basis has no window-independent
        # factors to average, and a store seeded from one would be nonsense.
        groups = [factor_group(name) for name in names]

        factor_returns = np.asarray(basis.factor_returns, dtype=float)
        if len(factor_returns) != len(train_weekly.index):
            raise ValueError(
                f"factor_premia: the basis has {len(factor_returns)} weeks of "
                f"factor returns but the training window has "
                f"{len(train_weekly.index)} dates — the store keys history by "
                f"date and cannot align them"
            )

        named = [j for j, group in enumerate(groups) if group != "residual"]
        self.history.append(train_weekly.index, factor_returns[:, named],
                            [names[j] for j in named])

        premia, pi = {}, np.zeros(len(names))
        for j in named:
            name, group = names[j], groups[j]
            entry = shrink_premium(self.history.history(name),
                                   self.prior_mean(name, group),
                                   self.prior_sd(name, group),
                                   self.min_history_weeks)
            pi[j] = entry["pi"]
            premia[name] = entry

        meta = {"premia": premia, "horizon_weeks": self.horizon_weeks}
        pi = self.condition(pi, names, groups, date=date, step=step,
                            macro=kwargs.get("macro"), meta=meta)

        # After the hook, deliberately: a conditioning step that tilted the
        # market premium must not put the constant back. Under sum(w) = 1 it is
        # added to every stock's mu and moves exactly nothing, whatever moved
        # it. The premium itself stays in ``meta["premia"]``, where ``pi`` is
        # always the value that was *applied*.
        for j in named:
            if groups[j] == "market" and not self.include_market:
                pi[j] = 0.0
            premia[names[j]]["pi"] = pi[j]

        # Residual-PCA columns keep mu_factor = 0 (no premium), and so do any
        # extra columns a residual step stacked beyond K_primary.
        mu_factor = np.zeros(basis.K_total)
        mu_factor[:len(pi)] = self.horizon_weeks * pi
        meta["mu_factor"] = mu_factor

        return ReturnEstimate(
            mu=basis.loadings @ mu_factor,
            meta=meta,
            factor_forecast=pi,        # weekly, whatever the horizon
        )

    # -- the hook Stage B hangs off ---------------------------------------
    def condition(self, pi, names, groups, date, step, macro, meta):
        """The premia actually applied, given whatever state the caller knows.

        Stage A returns ``pi`` untouched — a long-run premium is by definition
        the same number in every state, and that is the null the next stage has
        to beat. ``conditional_premia`` overrides this to add ``beta_k' z_t``
        (or to swap in a regime-specific premium) and writes what it did into
        ``meta``, which is the only thing a subclass may mutate here.

        ``pi`` arrives before the market column is zeroed, so a subclass sees
        the market premium it was actually shown; the zeroing happens after,
        in ``estimate``, precisely so that this hook cannot undo it.
        """
        return pi
