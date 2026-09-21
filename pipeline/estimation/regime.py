"""
State-conditional factor variances: the regime layer of the ``vix`` factor covariance.

The "simple model" (2026-09-20) corrects two *constant* errors of the named
block of F — its correlations are too strong by one factor everywhere
(``factor_cov.corr_shrink``) and its calm-window variances are too high by one
hinge (``factor_cov.gamma_calm_named``). What those leave behind is the part
that is not constant, and the measurement is sharp about what it is
(scratchpad ``corr_legs.py``, 2026-09-20): with the model's own weights, the
realized variance of the *sector + style* leg relative to the *market* leg,
``V_s / V_m``, is about 0.45 in the calmest quintile of the VIX ratio and about
0.19 in the most stressed one, while the model predicts 0.42-0.50 in every
bucket. The legs move apart in stress and F does not let them: one exponent
``gamma_named`` scales all 18 named factors by the same power of r, so the
*ratio* between any two named variances is whatever the 104-week window said,
whatever the state.

This module is the answer to that and to nothing else: **per-factor,
state-conditional variances, with the correlations left exactly as they are**.
The correlations are pooled over all weeks and shrunk by ``corr_shrink``
because that is what the evidence asks for — the hedge correlation error was
measured as a level error, the same in every VIX bucket and in both calendar
halves, so there is nothing regime-like in it to estimate — and because a
state-conditional 18 x 18 correlation matrix estimated from the ~64 stress
weeks in the whole sample would be far worse than the pooled one.

**The three pieces.**

1. A **state** ``s_t in {calm, stress}``, from the same VIX ratio
   ``r_t = VIX_t / median(VIX over the trailing window)`` the exponent already
   uses, with hysteresis so that it does not flicker (``hysteresis_states``).
2. A **per-factor stress/calm variance ratio** ``rho_k``, estimated from the
   expanding history of weekly factor returns *net of the VIX exponent's own
   response* (``net_of_exponent``, then ``state_variance_ratios``) and shrunk
   toward its block's pooled value James-Stein style.
3. A **normalization** ``c_k`` that makes the layer redistribute the window's
   variance between the states rather than add level to it
   (``state_multipliers``).

The result is a (K,) vector of multipliers on the factor *variances*, applied
by ``factor_cov.VixScaledFactorCov`` as the diagonal congruence
``F -> S F S`` with ``S = diag(sqrt(m))`` — the same shape of operation as the
VIX exponent itself, and with the same three consequences: every correlation of
the matrix it is applied to survives exactly, every zero survives (so the block
structure and any diagonal-only block do), and PSD-ness cannot break because
every ``m_k`` is positive.

**Which factors it touches.** Every block the factor model does *not* label
``pca`` — under the default characteristic model that is the 18-column named
block (market + 12 sectors + 5 styles) and the 38-column sub-industry block,
the latter diagonal-only and treated column by column just the same. The
residual PCA block is left to ``gamma_pca``: it is a rotation chosen on the
window, its columns are not the same object from window to window, and a
per-factor stress/calm ratio for "residual PC 3" would be a statement about a
different direction at every date. A factor model that reports no blocks at all
(plain PCA) has no named block, and the layer is a no-op on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants that are statements about the estimator rather than dials
# ---------------------------------------------------------------------------

REGIME_METHODS = ("none", "vix_state", "vix_soft")

# Live weeks a factor needs in *each* state before its own ratio is used rather
# than its block's pooled one. Eight is a fortnightly rebalance's quarter: small
# enough that the named block (live in every week) clears it as soon as the
# history holds a stress episode at all, large enough that a sub-industry dummy
# that existed for three stress weeks does not get a ratio of its own. The
# James-Stein weight below is the real defence — a block whose ratios are mostly
# noise is pooled whatever this is — and this only decides which columns enter
# the pooling.
MIN_STATE_WEEKS = 8

# ``rho_k`` is clipped to this range. The **floor of 1** says the layer never
# cuts a factor's variance in stress *below* its calm level. Read on the netted
# ratios (``net_of_exponent``) that is a statement about this layer only, and a
# deliberate one: a netted ratio below 1 means the VIX exponent has already
# supplied more than the whole state response for that factor, and the honest
# reading of it is "the exponent has this column covered", not "cut its stress
# variance further". Letting the layer cut it would be the one direction of
# error a risk model cannot afford, on evidence that is mostly the exponent's
# own curve. It is why the layer is, on the real data, a market-and-a-few-
# sectors correction rather than an 18-column one. The **cap of 25** is five in
# volatility terms, far above anything the netted named block produces (the
# market's is ~1.5; it was ~5 on the raw returns) and there only to keep a
# column with eight fluke stress weeks from dominating its block's
# normalization.
RHO_FLOOR = 1.0
RHO_CAP = 25.0


# ---------------------------------------------------------------------------
# The state series
# ---------------------------------------------------------------------------

def vix_ratio_at(vix: pd.Series, date, start) -> float:
    """``VIX_t / median(VIX over [start, date])``, or 1.0 when there is no history.

    The one definition of the VIX ratio in the pipeline:
    ``factor_cov.VixScaledFactorCov.ratio`` calls it with the window's first
    factor-return week as ``start``, and ``vix_ratio_series`` below calls it
    once per historical week with the same trailing span measured in weeks. 1.0
    is "nothing to say" — the ratio at which the exponent's multiplier is 1 and
    the state machine below is calm.
    """
    if vix is None or date is None:
        return 1.0
    window = vix.loc[start:date]
    history = window if len(window) else vix.loc[:date]
    if len(history) == 0:
        return 1.0
    median = float(history.median())
    latest = float(history.iloc[-1])
    if not (median > 0 and np.isfinite(latest)):
        return 1.0
    return float(latest / median)


def vix_ratio_series(vix: pd.Series, dates, lookback_weeks: int,
                     cache: dict = None) -> np.ndarray:
    """``r_t`` at each weekly date, each against its own trailing window.

    The state of a *past* week has to be the state that week was in, judged the
    way the estimator judges today: the VIX at that week's end against the
    median of the daily quotes over the ``lookback_weeks`` before it. So the
    span is rolled back by date arithmetic, ``start = d - (lookback - 1)
    weeks``, which on the regular W-FRI grid the pipeline resamples to is the
    same day as ``fit.factor_returns.index[0]`` would be for a window ending at
    ``d``. At a rebalance date this therefore agrees with
    ``VixScaledFactorCov.ratio`` — the same trailing median of the same daily
    quotes — and the earliest weeks of the history get a full-length window
    rather than a truncated one.

    ``cache`` is an optional dict memoising ``date -> r``; the walk-forward loop
    asks for the same several hundred weeks at every step, and the median is the
    expensive part.
    """
    cache = {} if cache is None else cache
    offset = pd.Timedelta(weeks=max(int(lookback_weeks) - 1, 0))
    out = np.empty(len(dates))
    for i, date in enumerate(dates):
        if date not in cache:
            cache[date] = vix_ratio_at(vix, date, date - offset)
        out[i] = cache[date]
    return out


def hysteresis_states(ratio: np.ndarray, threshold: float,
                      hysteresis: float) -> np.ndarray:
    """(T,) bool — True where the VIX ratio series is in the *stress* state.

    A plain threshold on ``r`` flickers: a series that crosses 1.4 and falls
    back over and over would label alternate weeks stress and calm, and then
    ``rho_k`` would be estimated by splitting one episode's weeks between the
    two states it is supposed to tell apart. So the switch is asymmetric — a
    Schmitt trigger, and the same device a Markov-switching model's smoothed
    probabilities produce for free:

        enter stress when  r_t > threshold
        leave  stress when  r_t < threshold - hysteresis
        otherwise hold whatever state the previous week was in

    The band ``[threshold - hysteresis, threshold]`` is therefore "stay put",
    and the series starts calm (an unresolved first week is not evidence of
    stress). ``hysteresis = 0`` is the plain threshold, which is what makes
    ``vix_soft`` converge on ``vix_state`` as its width goes to zero.
    """
    ratio = np.asarray(ratio, dtype=float)
    exit_level = threshold - hysteresis
    stress = np.zeros(len(ratio), dtype=bool)
    in_stress = False
    for t, r in enumerate(ratio):
        if in_stress:
            in_stress = not (r < exit_level)
        else:
            in_stress = bool(r > threshold)
        stress[t] = in_stress
    return stress


def stress_weights(ratio: np.ndarray, threshold: float, width: float) -> np.ndarray:
    """(T,) soft stress weight ``w_t in (0, 1)`` — the continuous cousin of the state.

        w_t = sigmoid((log r_t - log threshold) / width)

    A logistic in *log*-ratio units, so it is centred at ``r = threshold`` and
    symmetric in the same coordinate the VIX exponent is linear in. ``width`` is
    that coordinate's roll-over distance, the same units as ``factor_cov.width``.

    As ``width -> 0`` this is the indicator ``1[r_t > threshold]``, which is
    ``hysteresis_states`` at zero hysteresis — the two methods are one family,
    and ``vix_soft`` is what a per-factor VIX gamma looks like when the response
    is allowed only two levels instead of a slope: ``rho_k ** w_t`` is
    ``exp(w_t log rho_k)``, a per-factor elasticity evaluated on a bounded
    version of the log ratio rather than on the log ratio itself.

    The weight deliberately ignores the hysteresis: a sigmoid does not flicker,
    so there is nothing for a dead band to fix, and a path-dependent soft weight
    would be two mechanisms doing one job. The hysteresis still shapes the
    *states* that ``rho_k`` is estimated from, which both methods share.
    """
    z = (np.log(np.maximum(np.asarray(ratio, dtype=float), 1e-12))
         - np.log(threshold)) / width
    # 1 / (1 + exp(-z)), written so that a large |z| cannot overflow.
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))),
                    np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


# ---------------------------------------------------------------------------
# The per-factor stress / calm variance ratio
# ---------------------------------------------------------------------------

def net_of_exponent(returns: np.ndarray, log_scale: np.ndarray) -> np.ndarray:
    """``f_tk / exp(phi_k(x_t) / 2)`` — the block's returns with the exponent undone.

    ``phi_k`` is the VIX exponent's log multiplier on factor k's *variance*
    (``factor_cov.vix_log_scale``: body exponent plus the tail and calm hinges),
    so a return carries ``exp(phi_k / 2)`` of it and this divides that out.
    ``log_scale`` is (T,) — the exponents are constant within a labelled block
    by construction — or (T, k); ``phi = 0`` returns the returns themselves,
    which is what the ``replace_exponent`` reading gets, the exponent having
    been zeroed on exactly these blocks.

    This is the whole of the 2026-09-21 correction. See
    ``state_variance_ratios`` for why ``rho_k`` has to be measured on these and
    not on the raw returns.
    """
    phi = np.asarray(log_scale, dtype=float)
    if phi.ndim == 1:
        phi = phi[:, None]
    return np.asarray(returns, dtype=float) * np.exp(-phi / 2.0)


def state_variance_ratios(returns: np.ndarray, live: np.ndarray,
                          stress: np.ndarray) -> tuple:
    """``(rho, info)`` for one block: per-factor stress/calm variance ratios.

    ``returns`` is the (T, k) expanding history of the block's weekly factor
    returns **net of the VIX exponent** (``net_of_exponent``), ``live`` the
    (T, k) mask of the weeks each column existed in (all True for a block whose
    columns are fixed), and ``stress`` the (T,) state series. Returns the (k,)
    vector of shrunk ratios and a dict of what went into it.

    **Why net of the exponent.** The layer is a *second* multiplier on the same
    variances the VIX exponent already scales: the composed multiplier on
    factor k is ``exp(phi_k(x_t)) m_k``, so ``rho_k`` has to be the state
    response the exponent has **not** already taken. Measured on the raw
    returns it is the whole of it, and the two multiply: the exponent
    ``r ** 1.25`` supplies about 2.4x of market variance between a calm week
    and a stressed one, the raw ratio comes out at ``rho_market = 5.5``, and
    the product over-forecasts the stress market variance by exactly that 2.4
    (37.1 against a realized 15.5, x 1e4; README, *The regime layer*). Dividing
    each past week's return by ``exp(phi_k(x_t) / 2)`` — the same per-block
    curve the estimator applies at the rebalance date, evaluated at that week's
    own VIX ratio — leaves the ratio of what the exponent cannot explain, which
    the same table says is near ``5.5 / 2.4 ~ 2.3``. It is the exponent's *shape
    in r* that is divided out, not its level: a week's multiplier is the same
    number the estimator would have used that week, so the two measurements are
    of the same curve and cannot double-count it.

    **The ratio itself.** For each column,

        rho_hat_k = mean{ f_tk^2 : t stress, k live } / mean{ f_tk^2 : t calm, k live }

    — second moments *about zero*, not variances about a state-conditional
    mean. Weekly factor returns have a mean indistinguishable from zero at this
    sample size, and a mean estimated inside the stress state from a few dozen
    weeks is mostly noise that would be subtracted from exactly the number the
    layer is trying to measure. A column with fewer than ``MIN_STATE_WEEKS``
    live weeks in *either* state has no ratio of its own and takes its block's.

    **The shrinkage, in logs.** A variance ratio is multiplicative, so it is
    shrunk in log space: ``l_k = log rho_hat_k`` toward the block's pooled
    ``l_bar = mean_k l_k`` (the log of the geometric-mean ratio), which shrinks
    ``rho`` and ``1 / rho`` by the same amount and cannot produce a negative
    variance on the way. The weight is the James-Stein one in its empirical-Bayes
    reading — each ``l_k`` is a noisy view of a true ``l_k*``, the true ones
    scattered about ``l_bar`` with variance ``tau^2``, and the posterior weight
    on the observation is ``tau^2 / (tau^2 + sigma^2)``:

        sigma^2 = mean_k (2 / n_s,k + 2 / n_c,k)        # sampling variance of l_k
        S^2     = sum_k (l_k - l_bar)^2                 # observed dispersion
        tau^2   = max(0, S^2 / (m - 1) - sigma^2)       # the part noise cannot explain
        w       = tau^2 / (tau^2 + sigma^2) = max(0, 1 - (m - 1) sigma^2 / S^2)

    ``sigma^2`` is the sampling variance of the log of a ratio of two averages of
    squares, ``Var(log(mean of n squares)) ~ 2 / n`` for each half. Read the
    weight as the last line: the numerator is how much dispersion pure noise
    would produce across the block's m columns and the denominator how much
    there actually is, so **a block whose spread is no more than its own noise
    floor is pooled outright** — ``w = 0``, every column takes ``rho_bar``, and
    the layer says only "this block as a whole moves by this much". Few stress
    weeks is exactly that case: ``sigma^2`` grows like ``2 / n_s`` and swallows
    ``S^2``. It is the ``(m - 1)`` in the numerator rather than the minimax
    ``(m - 3)`` that makes this so — the minimax constant leaves a floor of
    ``2 / (m - 1)`` on the weight even against pure noise, which is the right
    trade for total squared error over the block and the wrong one here, where
    the cost of a wrong per-factor ratio is a mis-scaled factor rather than a
    slightly worse mean. A block with three or fewer estimable columns has too
    little to estimate ``tau^2`` from at all and is pooled outright.

    The result is clipped to ``[RHO_FLOOR, RHO_CAP]``; see those constants.
    """
    f2 = np.asarray(returns, dtype=float) ** 2
    live = np.asarray(live, dtype=bool)
    in_stress = live & np.asarray(stress, dtype=bool)[:, None]
    in_calm = live & ~np.asarray(stress, dtype=bool)[:, None]

    n_s, n_c = in_stress.sum(axis=0), in_calm.sum(axis=0)
    m_s = np.where(in_stress, f2, 0.0).sum(axis=0) / np.maximum(n_s, 1)
    m_c = np.where(in_calm, f2, 0.0).sum(axis=0) / np.maximum(n_c, 1)

    estimable = ((n_s >= MIN_STATE_WEEKS) & (n_c >= MIN_STATE_WEEKS)
                 & (m_s > 0) & (m_c > 0))
    info = {"n_stress": int(n_s.max(initial=0)), "n_calm": int(n_c.max(initial=0)),
            "n_estimable": int(estimable.sum()), "shrink_weight": 0.0,
            "rho_pooled": 1.0}
    if not estimable.any():
        # No column of this block has seen both states often enough: there is
        # no ratio to estimate and the layer leaves the block alone.
        return np.ones(f2.shape[1]), info

    log_rho = np.zeros(f2.shape[1])
    log_rho[estimable] = np.log(m_s[estimable] / m_c[estimable])
    pooled = float(log_rho[estimable].mean())

    m = int(estimable.sum())
    sigma_sq = float(np.mean(2.0 / n_s[estimable] + 2.0 / n_c[estimable]))
    spread = float(((log_rho[estimable] - pooled) ** 2).sum())
    weight = (0.0 if m <= 3 or spread <= 0
              else float(np.clip(1.0 - (m - 1) * sigma_sq / spread, 0.0, 1.0)))

    shrunk = np.where(estimable, pooled + weight * (log_rho - pooled), pooled)
    info.update({"shrink_weight": weight,
                 "rho_pooled": float(np.clip(np.exp(pooled), RHO_FLOOR, RHO_CAP))})
    return np.clip(np.exp(shrunk), RHO_FLOOR, RHO_CAP), info


# ---------------------------------------------------------------------------
# From ratios to multipliers
# ---------------------------------------------------------------------------

def state_multipliers(rho: np.ndarray, window_weights: np.ndarray,
                      live_window: np.ndarray, weight_now: float) -> np.ndarray:
    """(k,) multiplier on each factor variance at this step, normalized to the window.

    The layer must *redistribute* the window's variance between the states, not
    add level to it — the level is the VIX exponent's job and the two would
    otherwise fight over the same number. So each factor's multiplier is

        m_k = c_k rho_k ** w_now,    c_k chosen so that  mean_t (c_k rho_k ** w_t) = 1

    over the weeks ``t`` of the *current window* (the weeks whose sample
    variance is what F holds for this factor), which gives

        c_k = 1 / mean_t (rho_k ** w_t).

    In the hard-state case ``w_t`` is 0 or 1 and that mean is
    ``(1 - pi_s) + pi_s rho_k`` with ``pi_s`` the fraction of the window's weeks
    in stress, so

        calm:    m_k = 1 / ((1 - pi_s) + pi_s rho_k)        <= 1
        stress:  m_k = rho_k / ((1 - pi_s) + pi_s rho_k)    >= 1

    and the time-average of ``m_k`` over the window's own states is exactly 1:
    the window's sample variance for factor k is preserved, split into a calm
    level and a stress level ``rho_k`` times larger. With ``rho_k = 1`` (a
    factor with no state dependence, or a block that was pooled to nothing) both
    are 1 and the layer is the identity on that column.

    ``pi_s`` is taken over each column's **live** weeks, because that is the
    sample F's own variance for that column was estimated over
    (``factor_cov.live_variances``): a sub-industry dummy that existed for the
    last 20 weeks of the window is normalized against the states of those 20
    weeks, not of all 104.

    ``window_weights`` is (T,) — the states of the current window as 0/1 for
    ``vix_state``, the soft weights for ``vix_soft`` — and ``weight_now`` the
    same quantity at the rebalance date. Written in this one form both methods
    are the same estimator and the soft one converges on the hard one exactly as
    its width goes to zero.
    """
    log_rho = np.log(np.asarray(rho, dtype=float))
    live = np.asarray(live_window, dtype=bool)
    powers = np.exp(np.outer(np.asarray(window_weights, dtype=float), log_rho))
    n_live = live.sum(axis=0)
    mean_power = np.where(live, powers, 0.0).sum(axis=0) / np.maximum(n_live, 1)
    normalizer = np.where((n_live > 0) & (mean_power > 0),
                          1.0 / np.where(mean_power > 0, mean_power, 1.0), 1.0)
    return normalizer * np.exp(weight_now * log_rho)


# ---------------------------------------------------------------------------
# The expanding history of weekly factor returns
# ---------------------------------------------------------------------------

class FactorReturnHistory:
    """Every weekly factor return the walk-forward loop has been shown, so far.

    ``rho_k`` needs both states, and a single 104-week window rarely holds
    enough stress weeks to see one: over the whole sample there are about 64,
    and they arrive in a handful of episodes. So the ratio is estimated on an
    *expanding* history instead — every week of every window seen up to the
    current rebalance date, and nothing after it.

    **How the history is built, and why this way.** Each window hands over its
    whole (T, K) panel; only the weeks after the last one already stored are
    kept, so the first call seeds the store with the first window's 104 weeks
    (all of them at or before that rebalance date, so the walk-forward
    discipline holds) and each later call appends the ``rebalance_freq`` weeks
    that have appeared since. The alternative — recomputing every past window's
    factor returns from the cached panels — would give the same weeks a second
    time under later windows' universes; this way each week is recorded once,
    as the window that first saw it computed it, which is also the cheapest.

    The columns are aligned by *name*, which is what makes this sound at all:
    the characteristic model's named and sub-industry columns are the same
    objects at every date (``market``, ``sector_energy``, a GICS sub-industry
    code), so appending to them accumulates one factor's history. A column that
    appears later — a sub-industry that crosses its member threshold for the
    first time — simply has NaN before it, and the live mask records that it was
    not there.

    ``live`` is the parallel (T, K) mask of the weeks each column existed in
    (all True for a model whose columns are fixed, and False wherever a week
    predates a column's first appearance).
    """

    def __init__(self):
        self.returns: pd.DataFrame = None
        self.live: pd.DataFrame = None

    def extend(self, fit) -> None:
        """Record whatever weeks of ``fit``'s window are not in the store yet."""
        returns = fit.factor_returns
        live = pd.DataFrame(
            True if fit.factor_live is None else np.asarray(fit.factor_live, dtype=bool),
            index=returns.index, columns=returns.columns)
        if self.returns is None:
            self.returns, self.live = returns.copy(), live
            return
        fresh = returns.index > self.returns.index[-1]
        if not fresh.any():
            return
        self.returns = pd.concat([self.returns, returns.loc[fresh]])
        self.live = pd.concat([self.live, live.loc[fresh]]).fillna(False).astype(bool)

    def block(self, names) -> tuple:
        """``(returns, live)`` as (T, k) arrays for the columns ``names``, NaNs zeroed.

        A NaN return is a week the column did not exist in, which the live mask
        already records; zeroing it keeps the second moments below from
        propagating NaN into a column that is perfectly estimable over the weeks
        it *was* there.
        """
        returns = self.returns.reindex(columns=names).to_numpy(dtype=float)
        live = self.live.reindex(columns=names).fillna(False).astype(bool).to_numpy()
        return np.nan_to_num(returns), live & np.isfinite(returns)


# ---------------------------------------------------------------------------
# The layer itself
# ---------------------------------------------------------------------------

class StateConditionalVariances:
    """The regime layer: ``factor_cov.regime_method`` and the fields under it.

    Off (``method: "none"``) it is a hard no-op — ``rescale`` returns the very
    object it was given and ``meta`` is empty — so every default path through
    ``VixScaledFactorCov`` is what it was, bit for bit.

    On, one call to ``multipliers`` per rebalance does all of it:

    1. extend the expanding factor-return history with the window's new weeks;
    2. price every week in it at its own VIX ratio, and run the state machine
       over the result;
    3. per block of named factors, divide each week's returns by the VIX
       multiplier the exponent gives that block at that week's own ratio
       (``net_of_exponent``), estimate the per-factor stress/calm variance
       ratio ``rho_k`` from what is left, and shrink it toward the block's
       pooled value (``state_variance_ratios``);
    4. turn ``rho_k`` and today's state into a multiplier on each factor's
       variance, normalized so the window's own variance is preserved
       (``state_multipliers``).

    **How it composes with the VIX exponent.** The exponent sets the *level* of
    factor risk — one number ``r ** g_k`` scaling the whole block — and this
    layer sets the *relative* response of the factors inside the block, since
    its multipliers average to 1 over the window by construction. Both are
    diagonal congruences, so they commute and each preserves the other's
    correlations; the composed multiplier on factor k's variance is
    ``exp(phi_k) * m_k``. Which is exactly why step 3 nets the exponent out of
    the returns first: ``rho_k`` measured on the raw ones would contain the
    response ``exp(phi_k)`` is about to supply a second time, and the product
    over-forecasts stress by that factor (``state_variance_ratios``).
    ``replace_exponent`` is the other reading of the same
    question: it sets ``g_k`` (body, tail and calm alike) to **zero** on exactly
    the blocks this layer covers, so the two-state variances carry the whole of
    those blocks' VIX response and the exponent is left with only the residual
    PCA block. Both modes are worth scoring because they disagree about what the
    continuous part of the response is worth: the exponent moves with every
    tick of r and this layer only with a crossing, so ``replace_exponent: true``
    is a bet that the crossing is the whole signal.
    """

    def __init__(self, method: str = "none", threshold: float = 1.4,
                 hysteresis: float = 0.15, width: float = 0.15,
                 replace_exponent: bool = False):
        if method not in REGIME_METHODS:
            raise ValueError(f"factor_cov.regime_method must be one of "
                             f"{list(REGIME_METHODS)}, got {method!r}")
        threshold, hysteresis, width = float(threshold), float(hysteresis), float(width)
        if threshold <= 0:
            raise ValueError(f"factor_cov.regime_threshold is a VIX ratio and "
                             f"must be positive, got {threshold}")
        if not 0.0 <= hysteresis < threshold:
            raise ValueError(f"factor_cov.regime_hysteresis is how far below "
                             f"the threshold the state has to fall before it "
                             f"leaves stress, so it must lie in "
                             f"[0, {threshold}); got {hysteresis}")
        if width <= 0:
            raise ValueError(f"factor_cov.regime_width is the log-ratio "
                             f"distance the soft stress weight rolls over and "
                             f"must be positive, got {width}")
        self.method = method
        self.threshold = threshold
        self.hysteresis = hysteresis
        self.width = width
        self.replace_exponent = bool(replace_exponent)

        self._vix = None
        self._history = FactorReturnHistory()
        self._ratio_cache = {}
        self._last = None            # (date, multipliers, meta) for the step just priced
        # ``(fit, slice, x) -> phi(x)``, the owning estimator's own VIX curve for
        # one block, which ``multipliers`` divides out of the factor returns
        # before measuring ``rho_k``. Set by ``prepare``; None means "no
        # exponent to net", which is the raw ratio — the right answer for a
        # layer exercised on its own algebra, and what ``replace_exponent``
        # arrives at anyway by zeroing the exponent itself.
        self._log_scale = None

    # -- wiring ------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.method != "none"

    @property
    def replaces_exponent(self) -> bool:
        """Whether the named blocks' VIX exponents should be zeroed.

        False whenever the layer is off, so the flag cannot change anything on
        its own.
        """
        return self.enabled and self.replace_exponent

    def prepare(self, vix: pd.Series, log_scale=None) -> None:
        """Take the daily VIX series and forget any previous walk-forward run.

        ``log_scale(fit, block_slice, x)`` is the owning estimator's per-block
        VIX curve ``phi(x)`` at arbitrary log ratios — ``VixScaledFactorCov.
        block_log_scale`` — which ``multipliers`` evaluates at every past week's
        own ratio to net the exponent out of the returns ``rho_k`` is measured
        on. Passing none leaves the raw returns.
        """
        self._vix = vix
        self._log_scale = log_scale
        self._history = FactorReturnHistory()
        self._ratio_cache = {}
        self._last = None

    @staticmethod
    def blocks(fit) -> list:
        """``[(slice, names)]`` — the blocks of named factors this layer prices.

        Every labelled block but ``pca``: the characteristic model's named block
        and its sub-industry block, and nothing at all for a fit that reports no
        blocks (plain PCA), where there is no named block to condition.
        """
        return [(sl, list(fit.factor_returns.columns[sl]))
                for sl, _diagonal_only, label in fit.labeled_blocks if label != "pca"]

    # -- the estimate ------------------------------------------------------

    def block_returns(self, fit, sl, names, ratio: np.ndarray) -> tuple:
        """``(returns, live)`` for one block, net of the exponent's own response.

        The history's weeks for the columns ``names``, each divided by
        ``exp(phi(x_t) / 2)`` with ``phi`` the VIX exponent this block would
        have been given at that week's ratio ``r_t`` (``net_of_exponent``, and
        ``state_variance_ratios`` for why). The exponents are constant within a
        labelled block, so one curve serves all of its columns.
        """
        returns, live = self._history.block(names)
        if self._log_scale is None:
            return returns, live
        phi = self._log_scale(fit, sl, np.log(np.asarray(ratio, dtype=float)))
        return net_of_exponent(returns, phi), live

    def multipliers(self, fit, date) -> tuple:
        """``(m, meta)`` — the (K,) variance multipliers at ``date``, and diagnostics.

        Memoised on the date, because ``VixScaledFactorCov.estimate`` and its
        ``meta`` both ask for the same step and the history extension must not
        be done twice.
        """
        if not self.enabled:
            return None, {}
        if self._last is not None and self._last[0] == date:
            return self._last[1], self._last[2]

        self._history.extend(fit)
        history = self._history.returns.index
        lookback = len(fit.factor_returns)
        ratio = vix_ratio_series(self._vix, history, lookback, self._ratio_cache)
        stress = hysteresis_states(ratio, self.threshold, self.hysteresis)

        # Today's state, and the weights the window's weeks are normalized over.
        # ``vix_state`` weights a week 0 or 1 by its state; ``vix_soft`` weights
        # it by the sigmoid, and the two coincide as the width goes to zero.
        weights = (stress.astype(float) if self.method == "vix_state"
                   else stress_weights(ratio, self.threshold, self.width))
        in_window = history.isin(fit.factor_returns.index)
        window_weights, weight_now = weights[in_window], float(weights[-1])

        K = fit.factor_returns.shape[1]
        m = np.ones(K)
        meta = {"regime_ratio": float(ratio[-1]),
                "regime_state": float(stress[-1]),
                "regime_stress_weight": weight_now,
                "regime_n_stress": float(stress.sum())}
        for i, (sl, names) in enumerate(self.blocks(fit)):
            returns, live = self.block_returns(fit, sl, names, ratio)
            rho, info = state_variance_ratios(returns, live, stress)
            m[sl] = state_multipliers(rho, window_weights, live[in_window], weight_now)
            if i == 0:
                # The first named block is the one the diagnosis is about, and
                # its first column is the market under the characteristic
                # model. One block's worth of diagnostics is enough to tell a
                # saved run apart and to see the layer working.
                meta.update({"regime_shrink": info["shrink_weight"],
                             "regime_rho_pooled": info["rho_pooled"],
                             "regime_rho_market": float(rho[0]),
                             "regime_mult_market": float(m[sl][0])})

        self._last = (date, m, meta)
        return m, meta

    def rescale(self, F: np.ndarray, fit, date) -> np.ndarray:
        """``S F S`` with ``S = diag(sqrt(m))``, or ``F`` itself when the layer is off.

        The same congruence the VIX exponent is applied by, for the same
        reasons: the off-diagonal entry ``(i, j)`` picks up
        ``sqrt(m_i m_j)`` — the geometric mean of what the two variances picked
        up — so every correlation of ``F`` survives exactly, every structural
        zero survives, and a positive ``m`` cannot break PSD-ness.

        Returns ``F`` unchanged (the same object) when the layer is off or when
        the fit has no named block, so the default path is untouched.
        """
        m = self.multipliers(fit, date)[0]
        if m is None or np.all(m == 1.0):
            return F
        s = np.sqrt(m)
        return F * np.outer(s, s)

    def meta(self, fit, date) -> dict:
        """What the layer did at this step, or ``{}`` when it is off.

        ``regime_ratio`` is the VIX ratio the state was decided on (the same
        number ``vix_ratio`` reports), ``regime_state`` is 1.0 in stress and 0.0
        in calm, ``regime_stress_weight`` the soft weight that multiplier was
        actually built from (equal to the state under ``vix_state``), and
        ``regime_n_stress`` how many weeks of the expanding history are in
        stress so far — the sample size behind every ``rho_k``.
        ``regime_shrink`` is the James-Stein weight left on the first named
        block's own ratios (0 is fully pooled, 1 fully per-factor),
        ``regime_rho_pooled`` that block's pooled ratio, and
        ``regime_rho_market`` / ``regime_mult_market`` the ratio and the
        finished variance multiplier of its first column.
        """
        return self.multipliers(fit, date)[1]
