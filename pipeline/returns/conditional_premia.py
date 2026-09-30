"""Stage B: the long-run factor premia, conditioned on a macro / volatility state.

Stage A (``factor_premia``) forecasts a *level*: one shrunk long-run premium
per named characteristic factor, the same number this week and next. This
module asks the obvious follow-up — **is that premium different when credit is
widening, or when the VIX is above its own recent median?** — and answers it
with the smallest model that can:

    f_{k,s+1} - pi_k  =  beta_k' z_s  +  e

per named factor ``k``, where ``pi_k`` is exactly Stage A's shrunk premium (the
level, unchanged and computed the same way) and ``z_s`` is a standardised state
vector of at most a handful of macro variables. The forecast is then

    mu_{k,t}  =  pi_k  +  beta_k' z_t

and ``mu = X_T @ mu_t`` on the risk model's own basis, as before. Everything
Stage A does — the expanding factor-return store, the normal-normal shrinkage,
the market column's exclusion, the residual block's zero — it inherits
verbatim; this is a *deviation* model bolted onto the level, not a replacement
for it.

**``lam -> inf`` recovers Stage A exactly**, which is what makes the comparison
clean: ``CPz lam inf`` and ``FPz`` are the same numbers bit for bit, so
whatever the grid shows is the conditioning and nothing else. (``lam: .inf`` in
a spec is handled as the limit rather than as a very large number, so the
recovery is exact and not merely close.)

The state
---------

``z`` has four entries by default, chosen to be the things that are known
weekly, mean-reverting, and plausibly connected to which factors pay:

* ``vix_ratio`` — ``log(VIX_t / median(VIX, trailing 104 weeks))``. The level
  of the VIX drifts across a decade; its ratio to its own recent median does
  not, which is the convention the risk side already uses
  (``VixScaledFactorCov.ratio``, ``alpha_diagnostics.vix_ratio``,
  ``scripts/vix_gamma_fit``). The log is taken so that "twice the median" and
  "half the median" are the same distance from calm in opposite directions.
* ``term_spread_10y2y``, ``hy_oas``, ``treasury_10y`` — as **13-week changes**,
  not levels. A yield or a spread is not stationary over 2010-2026 (the 10-year
  runs from 1.4% to 5%), so a regression on the level fits the sample's drift
  and forecasts nothing; a quarterly change is the move, which is the part that
  could plausibly be news about a factor.

Any other macro column can be named in ``state_cols`` and enters as its
13-week change; ``vix_ratio`` is the one pseudo-column, meaning the log ratio
above rather than a change in the VIX. That is also how the vix-only variant is
written (``state_cols: [vix_ratio]``) without a second parameter.

**Walk-forward cleanliness.** The state is built from ``macro.loc[:date]``
resampled ``W-FRI`` and forward-filled, exactly as ``MacroKalmanEstimator``
does it, so the slice itself is the guarantee: nothing dated after the
rebalance can enter, and the ``ffill`` can only carry a stale value forward,
never an unpublished one. That holds because the walk-forward hands every
return estimator the macro panel dated by *release* day
(``data.macro.available_macro``), not by the day each value describes. Standardisation is then over the *expanding* history
— the mean and SD of every week in that slice — and is recomputed at each
refit, not once over the whole sample. The historical ``z_s`` used in the
regression are therefore standardised with moments known at ``date``, which is
the honest reading of "what the model could have fitted then"; they are not
standardised with each ``s``'s own point-in-time moments, which would be
per-row-clean but would make the design matrix a different object in every row.
The pairs themselves are ``s + 1 <= date`` by construction: the targets come
out of the Stage A store, which only ever sees training-window dates.

The ridge, and what ``lam`` is in
---------------------------------

``beta_k = (Z'Z + lam * 52 * I)^{-1} Z' y_k`` — no intercept, because the
intercept is ``pi_k`` and it has already been estimated, with shrinkage, on the
whole history rather than on the pairs.

``lam`` is quoted in **years of prior evidence that the coefficient is zero**.
The columns of ``Z`` are standardised, so ``Z'Z ~ T * I`` for ``T`` pairs, and
on that (near-orthogonal) design the ridge shrinks each coefficient toward zero
by the factor

    T / (T + 52 * lam)

which is the normal-normal weight again, with ``52 * lam`` weeks of prior
standing against ``T`` weeks of data. That is the reason for the 52: a penalty
quoted in weeks would have to be re-chosen for every sample length, where "ten
years of prior" means the same thing to a reader whatever ``T`` is.

At the ``T ~ 500`` weekly pairs this backtest reaches by the end of the
selection window:

    lam = 3    ->  500 / 656  = 0.76   light: the data mostly wins
    lam = 10   ->  500 / 1020 = 0.49   the default: about half
    lam = 30   ->  500 / 2060 = 0.24   heavy: a quarter of the OLS tilt
    lam = inf  ->  0                   Stage A exactly

Below ``min_pairs`` usable pairs a factor gets no coefficients at all rather
than a fitted zero — a sub-industry that has been live for eleven weeks has a
regression, and it is noise. The fit is repeated every ``refit_freq`` steps
(13 by default, a quarter of biweekly rebalances) and the coefficients are held
between refits *together with the standardisation they were fitted under*, so
``beta_k' z_t`` is always an inner product in one set of units.

The regime alternative
----------------------

``conditioning: "regime"`` answers the same question with no regression at all.
Split the store's weeks in two by the VIX ratio — calm at or below its trailing
median, stress above — take the sample premium of each factor in each half, and
shrink it toward the *pooled* Stage A premium with the same normal-normal
weight Stage A uses, with ``n`` the weeks in that half. Today's half picks
which one is applied.

The two are not the same model in degree; they are different in kind. The ridge
is linear and symmetric: it says a factor pays ``+beta`` when the state is one
SD high and ``-beta`` when it is one SD low, and it uses every week to say so.
The regime split is a step function with no slope inside either half, which can
represent "momentum simply stops working above the median" — something no
linear term in ``z`` can say — at the cost of throwing away the ordering inside
each half and halving the sample behind each number. With ``min_history_weeks``
in front of it, a state that has not accumulated enough weeks falls back to the
pooled premium, so early in the walk-forward the regime variant *is* Stage A
and only separates as the store fills.

Why this is worth scoring even when Stage A did not clear its bar: Stage A's
forecast barely moves through time, so the time-series factor-accuracy table is
~0/0 on it by construction and only ``premium_accuracy`` (levels) could say
anything. A conditioned premium *does* move, which puts the ordinary
factor-forecast correlation back on the table as a real measurement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import register_return_estimator
from .factor_premia import (DEFAULT_MARKET_PRIOR, FactorPremiaEstimator,
                            WEEKS_PER_YEAR, shrink_premium)

# The one pseudo-column of ``state_cols``: not a macro column but a transform
# of one, ``log(VIX / trailing median VIX)``. Everything else in ``state_cols``
# is a real macro column and enters as its ``state_change_weeks`` change.
VIX_RATIO_COL = "vix_ratio"

# Four state variables: volatility against its own recent level, the shape of
# the curve, the price of credit, and the level of rates. See the module
# docstring for why the last three are changes and not levels.
DEFAULT_STATE_COLS = [VIX_RATIO_COL, "term_spread_10y2y", "hy_oas", "treasury_10y"]

# The trailing window of the VIX median, in weeks. The same two years the risk
# side's VIX scaling uses, so "calm" means the same thing on both sides.
STATE_WINDOW_WEEKS = 104

# The horizon of the macro changes, in weeks: one quarter. Short enough to be
# news, long enough not to be the week's noise.
STATE_CHANGE_WEEKS = 13


def macro_state(macro: pd.DataFrame, date, state_cols,
                resample: str = "W-FRI",
                window_weeks: int = STATE_WINDOW_WEEKS,
                change_weeks: int = STATE_CHANGE_WEEKS) -> pd.DataFrame:
    """The raw (unstandardised) state series on the weekly grid, up to ``date``.

    One column per entry of ``state_cols``, in that order: ``vix_ratio`` is
    ``log(VIX / rolling median)``, anything else is that macro column's
    ``change_weeks``-week difference. The frame is ``macro.loc[:date]``
    resampled and forward-filled first — the same two lines as
    ``MacroKalmanEstimator._get_macro_weekly``, and the same guarantee: the
    slice is what makes this walk-forward clean.

    Rows with any missing entry are dropped, because a ridge row needs the
    whole vector: that costs the first ``change_weeks`` weeks of the macro
    history, which are long before the first rebalance.
    """
    wanted = {("vix" if col == VIX_RATIO_COL else col) for col in state_cols}
    missing = sorted(col for col in wanted if col not in macro.columns)
    if missing:
        raise ValueError(
            f"conditional_premia: the macro frame has no column(s) {missing}. "
            f"state_cols names macro columns (plus the pseudo-column "
            f"{VIX_RATIO_COL!r}, which needs 'vix'); the frame carries "
            f"{sorted(macro.columns)[:8]}..."
        )

    weekly = (macro[sorted(wanted)].loc[:date]
              .resample(resample).last().ffill().astype(float))

    built = {}
    for col in state_cols:
        if col == VIX_RATIO_COL:
            # min_periods so the ratio exists long before the window is full;
            # the alternative is throwing away the first two years of state.
            median = weekly["vix"].rolling(window_weeks,
                                           min_periods=change_weeks).median()
            built[col] = np.log(weekly["vix"] / median)
        else:
            built[col] = weekly[col].diff(change_weeks)

    frame = pd.DataFrame(built, columns=list(state_cols))
    return frame.replace([np.inf, -np.inf], np.nan).dropna(how="any")


def vix_log_ratio(macro: pd.DataFrame, date, resample: str = "W-FRI",
                  window_weeks: int = STATE_WINDOW_WEEKS,
                  change_weeks: int = STATE_CHANGE_WEEKS) -> pd.Series:
    """``log(VIX / trailing median)`` on the weekly grid — the regime variable.

    The same series ``macro_state`` builds for ``vix_ratio``, on its own,
    because the regime split needs it whether or not it is in ``state_cols``.
    Positive is stress (the VIX above its own trailing median), negative calm.
    """
    return macro_state(macro, date, [VIX_RATIO_COL], resample,
                       window_weeks, change_weeks)[VIX_RATIO_COL]


def ridge_beta(Z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """``(Z'Z + lam * 52 I)^{-1} Z'y`` — no intercept. See the module docstring.

    ``lam`` is in years of prior evidence that the coefficient is zero, which
    on a standardised design (``Z'Z ~ T I``) makes the shrinkage factor
    ``T / (T + 52 lam)``. An infinite ``lam`` is the Stage A limit and is
    returned as an exact zero rather than as the result of dividing by a very
    large number, so that ``lam: .inf`` reproduces Stage A bit for bit.
    """
    Z = np.asarray(Z, dtype=float)
    if not np.isfinite(lam):
        return np.zeros(Z.shape[1])
    penalty = float(lam) * WEEKS_PER_YEAR * np.eye(Z.shape[1])
    return np.linalg.solve(Z.T @ Z + penalty, Z.T @ np.asarray(y, dtype=float))


@register_return_estimator("conditional_premia")
class ConditionalPremiaEstimator(FactorPremiaEstimator):
    """Stage A's premia plus ``beta_k' z_t``, or a premium per VIX regime.

    Every Stage A parameter is accepted and means the same thing; the estimator
    *is* a ``FactorPremiaEstimator`` with the ``condition`` hook filled in, and
    with the conditioning turned off (``lam: .inf``) it is Stage A.

    Parameters
    ----------
    conditioning : {"ridge", "regime"}
        ``ridge`` fits ``f_{k,s+1} - pi_k = beta_k' z_s`` per factor and adds
        ``beta_k' z_t`` to the premium. ``regime`` estimates a premium per VIX
        half instead and picks today's. See the module docstring for why they
        differ in kind and not only in degree.
    lam : float
        Ridge penalty in **years of prior evidence that beta = 0**: the
        coefficients are shrunk toward zero by ``T / (T + 52 lam)`` on a
        standardised design with ``T`` pairs. 10 is about half at the ~500
        pairs this backtest reaches; ``.inf`` is Stage A exactly. Ignored under
        ``conditioning: regime``, which has no coefficients.
    state_cols : list of str
        The state, in order. ``vix_ratio`` is the log ratio of the VIX to its
        trailing median; every other entry is a macro column, entering as its
        ``state_change_weeks``-week change. Keep it short — this is a handful
        of coefficients per factor against a few hundred weekly pairs.
    refit_freq : int
        Refit the coefficients every this many walk-forward steps (0 = fit once
        and keep). The premia ``pi_k`` themselves are re-shrunk at *every* step
        regardless; only the deviation model is held. 13 steps is a quarter of
        biweekly rebalances.
    min_pairs : int
        Below this many usable ``(z_s, f_{k,s+1})`` pairs a factor gets no
        coefficients at all and keeps its Stage A premium. A column that has
        only just become estimable has only just become estimable.
    state_window_weeks, state_change_weeks : int
        The VIX median's trailing window and the macro changes' horizon.
    macro_resample : str
        The weekly grid, ``W-FRI`` as everywhere else.
    """

    def __init__(self, conditioning: str = "ridge", lam: float = 10.0,
                 state_cols: list = None, refit_freq: int = 13,
                 min_pairs: int = 104,
                 state_window_weeks: int = STATE_WINDOW_WEEKS,
                 state_change_weeks: int = STATE_CHANGE_WEEKS,
                 macro_resample: str = "W-FRI",
                 # --- everything below is Stage A's, unchanged --------------
                 horizon_weeks: int = 1, min_history_weeks: int = 104,
                 prior: str = "zero", include_market: bool = False,
                 tau: dict = None, literature_priors: dict = None,
                 market_prior: float = DEFAULT_MARKET_PRIOR,
                 frequency: str = None):
        super().__init__(horizon_weeks=horizon_weeks,
                         min_history_weeks=min_history_weeks, prior=prior,
                         include_market=include_market, tau=tau,
                         literature_priors=literature_priors,
                         market_prior=market_prior, frequency=frequency)
        if conditioning not in ("ridge", "regime"):
            raise ValueError(
                f"conditional_premia conditioning must be 'ridge' or 'regime', "
                f"got {conditioning!r}")
        self.conditioning = conditioning
        self.lam = float(lam)
        self.state_cols = list(state_cols) if state_cols else list(DEFAULT_STATE_COLS)
        self.refit_freq = int(refit_freq)
        self.min_pairs = int(min_pairs)
        self.state_window_weeks = int(state_window_weeks)
        self.state_change_weeks = int(state_change_weeks)
        self.macro_resample = macro_resample

        # The fitted deviation model, held between refits together with the
        # standardisation it was fitted under.
        self._beta = {}
        self._n_pairs = {}
        self._state_mean = None
        self._state_sd = None
        self._fitted = False

    # -- the hook ----------------------------------------------------------
    def condition(self, pi, names, groups, date, step, macro, meta):
        """Stage A's ``pi``, tilted by today's state. See the module docstring.

        Without a macro frame there is no state and this is Stage A, silently:
        the estimator is still a perfectly good premium model, and refusing to
        run would make the spec's ``data`` block a hard dependency of a
        forecast that has a sensible answer without it.
        """
        meta["conditioning"] = self.conditioning
        if macro is None or not len(macro):
            meta["state"] = {}
            return pi
        if self.conditioning == "regime":
            return self._regime_premia(pi, names, groups, date, macro, meta)
        return self._ridge_premia(pi, names, groups, date, step, macro, meta)

    # -- ridge -------------------------------------------------------------
    def _ridge_premia(self, pi, names, groups, date, step, macro, meta):
        """``pi_k + beta_k' z_t``, refitting the coefficients when due."""
        state = macro_state(macro, date, self.state_cols, self.macro_resample,
                            self.state_window_weeks, self.state_change_weeks)
        if not len(state):
            meta["state"] = {}
            return pi

        due = (not self._fitted
               or (self.refit_freq > 0 and step % self.refit_freq == 0))
        if due:
            self._fit(state, pi, names, groups)

        if self._state_mean is None:
            meta["state"] = {}
            return pi

        # The last weekly row of a frame built from ``macro.loc[:date]``: the
        # state as of the rebalance, standardised in the units the coefficients
        # were fitted in rather than in today's.
        z = ((state.iloc[-1] - self._state_mean) / self._state_sd).to_numpy(float)

        conditioned = np.array(pi, dtype=float)
        for j, name in enumerate(names):
            beta = self._beta.get(name)
            if beta is not None:
                conditioned[j] = pi[j] + float(beta @ z)

        meta["state"] = dict(zip(self.state_cols, (float(v) for v in z)))
        meta["state_date"] = state.index[-1]
        meta["beta_norm"] = {name: float(np.linalg.norm(beta))
                             for name, beta in self._beta.items()}
        meta["beta"] = {name: beta.copy() for name, beta in self._beta.items()}
        meta["n_pairs"] = dict(self._n_pairs)
        meta["n_conditioned"] = len(self._beta)
        self._record_tilt(meta, names, pi, conditioned)
        return conditioned

    def _fit(self, state, pi, names, groups) -> None:
        """Refit every factor's deviation coefficients on the store's own clock.

        The pairing is ``(z at the week before t, f_k at t)`` for every live
        week ``t`` of factor ``k``, where "the week before" is read off the
        *store's* index rather than off the calendar — so a sub-industry whose
        dead weeks were dropped is still paired with the state of the week
        that actually preceded each of its live ones, and no gap in the
        history silently becomes a one-week lag of a different length.
        """
        mean = state.mean()
        sd = state.std(ddof=1).replace(0.0, 1.0)
        Z = (state - mean) / sd

        clock = self.history.frame.index
        self._beta, self._n_pairs = {}, {}
        self._state_mean, self._state_sd = mean, sd
        self._fitted = True
        if len(clock) < 2:
            return

        # Each week mapped to the week that preceded it in the store.
        previous = pd.Series(clock[:-1], index=clock[1:])

        for j, name in enumerate(names):
            if groups[j] == "residual":
                continue
            history = self.history.history(name)
            targets = history.index.intersection(previous.index)
            if not len(targets):
                continue
            source = pd.DatetimeIndex(previous.loc[targets].to_numpy())
            usable = source.isin(Z.index)
            if not usable.any():
                continue

            X = Z.loc[source[usable]].to_numpy(dtype=float)
            y = history.loc[targets[usable]].to_numpy(dtype=float) - pi[j]
            self._n_pairs[name] = int(len(y))
            if len(y) < self.min_pairs:
                continue
            self._beta[name] = ridge_beta(X, y, self.lam)

    # -- regime ------------------------------------------------------------
    def _regime_premia(self, pi, names, groups, date, macro, meta):
        """One premium per VIX half, shrunk toward the pooled one, today's picked.

        Weeks whose VIX ratio is unknown (the first few of the macro history,
        before the trailing median exists) belong to neither half and are
        dropped from both — they are not evidence about either state.
        """
        log_ratio = vix_log_ratio(macro, date, self.macro_resample,
                                  self.state_window_weeks,
                                  self.state_change_weeks)
        if not len(log_ratio):
            meta["state"] = {}
            return pi

        today = float(log_ratio.iloc[-1])
        stress_now = today > 0.0
        stress = log_ratio > 0.0

        conditioned = np.array(pi, dtype=float)
        n_state = {}
        for j, name in enumerate(names):
            if groups[j] == "residual":
                continue
            history = self.history.history(name)
            # NaN (an unknown week) compares False against either state, which
            # is the drop this docstring promises.
            in_state = history[stress.reindex(history.index) == stress_now]
            entry = shrink_premium(in_state, pi[j],
                                   self.prior_sd(name, groups[j]),
                                   self.min_history_weeks)
            conditioned[j] = entry["pi"]
            n_state[name] = entry["n"]

        meta["state"] = {VIX_RATIO_COL: today}
        meta["state_date"] = log_ratio.index[-1]
        meta["regime"] = "stress" if stress_now else "calm"
        meta["n_pairs"] = n_state
        meta["n_conditioned"] = sum(1 for name in n_state
                                    if n_state[name] >= self.min_history_weeks)
        self._record_tilt(meta, names, pi, conditioned)
        return conditioned

    # -- reporting ---------------------------------------------------------
    @staticmethod
    def _record_tilt(meta, names, pi, conditioned) -> None:
        """Per factor: the unconditional premium and what the state did to it.

        ``meta["premia"][name]["pi"]`` is overwritten by ``estimate`` with the
        premium that was *applied*, so the unconditional one would otherwise be
        lost — and the difference between them is the whole of what Stage B
        adds, which makes it the number to read first.
        """
        premia = meta.get("premia", {})
        for j, name in enumerate(names):
            if name in premia:
                premia[name]["pi_uncond"] = float(pi[j])
                premia[name]["tilt"] = float(conditioned[j] - pi[j])
