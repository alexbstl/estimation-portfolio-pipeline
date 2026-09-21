"""
Walk-forward backtest: proper OOS evaluation with re-estimation at each rebalance.

One step of ``run_walk_forward``, in the order the loop reads:

1. ``select_window`` cuts the training window at the rebalance date and works out
   the *active* sub-universe — index members with enough data in the window.
   Everything downstream lives in that sub-universe; weights are scattered back
   to the full universe only for storage.
2. Degenerate cases short-circuit: fewer active names than factors, or the
   ``equal`` benchmark strategy, both get 1/N over the actives.
3. ``cov_estimator.fit_window`` produces the ``CovEstimate`` (B, F, D_diag).
4. ``alpha_basis_for_step`` produces the ``AlphaBasis`` — the factor space mu is
   forecast in. By default it is the risk model's own; with ``returns.basis``
   set it is a factor model of the alpha model's own, fitted on the same window.
5. ``ret_estimator.estimate`` produces mu from the basis. It never learns how
   the covariance was made.
6. ``apply_cov_corrections`` folds in the F/D/Sigma corrections an adaptive
   controller may have emitted, and returns Sigma_t = B F B' + diag(D).
7. ``risk_aversion_for_step`` conditions RA on VIX and applies the controller's
   ra_multiplier on top.
8. ``solve_step`` maps last step's weights onto the active names, builds the
   tax-aware sell penalty, and solves the cached CVXPY problem.
9. The step records weights, the risk-parity benchmark, a mu diagnostic row, a
   risk diagnostic row (predicted variances now, realized ones next week), the
   signal-level record (mu and sigma per name, and the factor forecast beside
   the factor returns the next eight weeks delivered), and holding-age
   statistics.

After the loop, weights are forward-filled to weekly and multiplied by realized
returns to give the OOS series. Everything is written to ``output_dir/backtest/``.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .data import get_constituent_mask
from .metrics import performance_metrics
from .portfolio import (
    SolverStats, factor_model_cov, make_parametric_problem, solve_optimization,
)
from .returns.basis import AlphaBasis
from .specs import BacktestSpec

# Minimum data coverage in a training window for a ticker to count as active.
MIN_DATA_COVERAGE = 0.5

# How many weeks of realized factor returns each factor forecast is stored
# against (``factor_forecast.parquet``). The forecast is a one-week expected
# return, but the question the alpha diagnostics ask is how long the signal
# stays informative, so the realized side is kept week by week and the
# cumulative horizons are summed at analysis time. Eight weeks is four
# biweekly rebalances — past the point where a signal that only works at the
# holding horizon would have shown itself.
ALPHA_HORIZON_WEEKS = 8


# ---------------------------------------------------------------------------
# One training window
# ---------------------------------------------------------------------------

@dataclass
class Window:
    """The training window at one rebalance date, restricted to active names."""
    train_dates: pd.Index          # weekly dates in the window
    active_mask: np.ndarray        # (N_full,) bool over the full universe
    active_tickers: pd.Index       # the active names, in full-universe order
    train_weekly: pd.DataFrame     # (T_w, N_active)
    train_daily: pd.DataFrame      # (T_d, N_active)

    @property
    def n_active(self) -> int:
        return len(self.active_tickers)


def select_window(date, bt: BacktestSpec, universe, weekly_raw, weekly_filled,
                  daily_filled, hist_constituents) -> Window:
    """Cut the training window at ``date`` and pick the active sub-universe.

    A ticker is active when it is an index member at ``date`` (point-in-time
    membership) and has data for at least ``MIN_DATA_COVERAGE`` of the window —
    coverage is measured on the raw returns, before NaNs were filled with zeros.
    """
    all_dates = weekly_filled.index
    date_loc = all_dates.get_loc(date)
    win_start = max(0, date_loc - bt.window_weeks + 1) if bt.window_type == "rolling" else 0
    train_dates = all_dates[win_start:date_loc + 1]

    is_member = get_constituent_mask(date, universe, hist_constituents)
    has_data = (weekly_raw.loc[train_dates].notna().mean() >= MIN_DATA_COVERAGE).values
    active_mask = is_member & has_data
    active_tickers = universe[active_mask]

    # Daily returns run up to the rebalance date, and back to the start of the
    # weekly window when the window is rolling.
    daily_mask = daily_filled.index <= date
    if bt.window_type == "rolling":
        before_start = daily_filled.index[daily_filled.index <= train_dates[0]]
        if len(before_start) > 0:
            daily_mask &= daily_filled.index >= before_start[-1]

    return Window(
        train_dates=train_dates,
        active_mask=active_mask,
        active_tickers=active_tickers,
        train_weekly=weekly_filled.loc[train_dates][active_tickers],
        train_daily=daily_filled.loc[daily_mask][active_tickers],
    )


def scatter_to_universe(w_active, active_mask, n_full) -> np.ndarray:
    """Place sub-universe weights back into a full-universe vector."""
    w_full = np.zeros(n_full)
    w_full[np.where(active_mask)[0]] = w_active
    return w_full


def equal_weights(active_mask, n_full) -> np.ndarray:
    """1/N over the active names, zero elsewhere."""
    n_active = int(active_mask.sum())
    if n_active == 0:
        return np.zeros(n_full)
    return scatter_to_universe(1.0 / n_active, active_mask, n_full)


# ---------------------------------------------------------------------------
# The per-step pieces
# ---------------------------------------------------------------------------

def alpha_basis_for_step(est, train_weekly, alpha_factor_model, alpha_basis_name):
    """The factor space this step's mu is forecast in.

    Without ``alpha_factor_model`` it is the risk model's own — exactly what the
    return estimators used to read off the ``CovEstimate``. With one, that model
    is fitted on the same training window and the basis comes from its fit, so
    changing the risk model leaves the alpha model alone. The fit is done here,
    once per step, and lives no longer than the step.
    """
    if alpha_factor_model is None:
        return AlphaBasis.from_cov_estimate(est)
    return AlphaBasis.from_fit(alpha_factor_model.fit(train_weekly),
                               name=alpha_basis_name)


def stack_correction(est, correction):
    """Widen ``(B, F)`` so Sigma gains the asset-space term ``L C L'``.

    The optimizer's objective is written on ``(B, F, D_diag)``, not on Sigma, so
    an asset-space correction cannot reach it as a matrix addition. Stacking is
    the plain way through: ``B_ext = [B | L]`` and ``F_ext = blockdiag(F, C)``
    give ``B_ext F_ext B_ext' = B F B' + L C L'`` exactly, and the CVXPY problem
    cache already keys on K, so a wider one is just another cache entry.

    One visible side effect: ``factor_exp_limit`` constrains ``||B' w||_inf``,
    so with the correction stacked it also caps the portfolio's exposure to the
    alpha basis's factors. That is defensible — they are factors the model
    believes carry risk — but it is a change to the constraint set, and it is
    why the fixed-alpha comparison runs the characteristic rows with
    ``factor_exp_limit: null`` anyway.
    """
    K, M = est.F.shape[0], correction.C.shape[0]
    F_ext = np.zeros((K + M, K + M))
    F_ext[:K, :K] = est.F
    F_ext[K:, K:] = correction.C
    return np.hstack([est.B, correction.L]), F_ext


def apply_cov_corrections(est, ret_est) -> np.ndarray:
    """Fold the return estimator's corrections into ``est``; return Sigma_t.

    Adaptive controllers report estimation risk as additive terms on the factor
    covariance and the idiosyncratic variances (see ``ReturnEstimate``). They are
    applied here, in the loop, so that the covariance and return estimators stay
    ignorant of each other.

    ``F_correction`` is in the risk model's factor space and is added to F.
    ``Sigma_correction`` is the same statement in asset space, for a controller
    that forecast in a different basis; it is stacked into ``(B, F)``, which
    adds ``L C L'`` to Sigma and carries it through to the optimizer unchanged.
    """
    if ret_est.F_correction is not None:
        est.F = est.F + ret_est.F_correction
    if ret_est.D_correction is not None:
        est.D_diag = est.D_diag + ret_est.D_correction
    if ret_est.Sigma_correction is not None:
        est.B, est.F = stack_correction(est, ret_est.Sigma_correction)
    return factor_model_cov(est.B, est.F, est.D_diag)


def risk_aversion_for_step(base_ra, dra, vix_weekly, train_dates, date, ra_multiplier):
    """Risk aversion for this step, or None to leave the optimizer's default.

    Two multiplicative channels on top of the configured RA: VIX relative to its
    in-window median (raised to ``dra.gamma``, clipped to [floor, cap]), and the
    return estimator's own ``ra_multiplier``.
    """
    ra_t = None
    if dra.enabled and vix_weekly is not None:
        vix_train = vix_weekly.loc[train_dates[0]:date]
        if len(vix_train) > 0:
            vix_t = vix_train.iloc[-1]
            vix_med = vix_train.median()
            if vix_med > 0 and not np.isnan(vix_t):
                multiplier = (vix_t / vix_med) ** dra.gamma
                ra_t = base_ra * max(dra.floor, min(multiplier, dra.cap))
    if ra_multiplier is not None:
        ra_t = (ra_t if ra_t is not None else base_ra) * ra_multiplier
    return ra_t


class ProblemCache:
    """Parametric CVXPY problems, keyed by (n_active, k_actual).

    A problem is rebuilt only when those dimensions change. ``k_actual`` can
    exceed ``cov_estimator.n_factors`` when the covariance estimator stacks extra
    factors (e.g. POET absorbing residual structure).
    """

    def __init__(self, bt: BacktestSpec, constraints_dict: dict, tax_aware: bool):
        self._bt = bt
        self._constraints = constraints_dict
        self._tax_aware = tax_aware
        self._cache = {}

    def get(self, n_active: int, k_actual: int):
        key = (n_active, k_actual)
        if key not in self._cache:
            self._cache[key] = make_parametric_problem(
                n_active, k_actual, self._constraints, self._bt.risk_aversion,
                self._bt.tc_penalty, tax_aware=self._tax_aware, l2_reg=self._bt.l2_reg)
        return self._cache[key]


def sell_penalty_vector(bt: BacktestSpec, holding_age, active_tickers):
    """Per-asset sell penalty: highest for names bought recently.

    The penalty decays linearly from ``tc_penalty * tax_multiplier`` at age 0 to
    plain ``tc_penalty`` once a position has been held ``holding_threshold_weeks``
    — a stand-in for short-term capital gains tax.
    """
    age = holding_age.reindex(active_tickers, fill_value=0).values
    age_frac = np.clip(age / bt.holding_threshold_weeks, 0.0, 1.0)
    return bt.tc_penalty * (1.0 + (bt.tax_multiplier - 1.0) * (1.0 - age_frac))


def solve_step(problems: ProblemCache, bt: BacktestSpec, est, mu, window: Window,
               w_prev_series, holding_age, ra_t, tax_aware, suppress_dpp_warning,
               stats=None):
    """Solve the mean-variance problem on the active sub-universe."""
    w_prev_active = (w_prev_series.reindex(window.active_tickers, fill_value=0.0).values
                     if w_prev_series is not None else None)
    sell_penalty = (sell_penalty_vector(bt, holding_age, window.active_tickers)
                    if tax_aware else None)

    n_active, k_actual = window.n_active, est.F.shape[0]
    prob, params = problems.get(n_active, k_actual)
    return solve_optimization(
        prob, params, mu, est.B, est.F, est.D_diag,
        w_prev_active, n_active, k_actual,
        max_position=bt.constraints.max_position,
        min_position=bt.constraints.min_position,
        constituent_mask=None,  # already filtered to active members
        suppress_dpp_warning=suppress_dpp_warning,
        sell_penalty_vec=sell_penalty,
        ra_t=ra_t,
        constraints_dict=bt.constraints.to_dict(),
        stats=stats)


def risk_parity_weights(Sigma_t) -> np.ndarray:
    """Inverse-volatility benchmark weights on the active sub-universe."""
    sigma_i = np.sqrt(np.maximum(np.diag(Sigma_t), 1e-12))
    w_rp = 1.0 / sigma_i
    return w_rp / w_rp.sum()


def mu_diagnostics_row(date, step, n_active, ret_est, Sigma_t, base_ra,
                       basis=None) -> dict:
    """One row of the per-step mu summary written to mu_diagnostics.parquet.

    ``alpha_basis`` / ``alpha_basis_k`` appear only when the alpha basis was
    configured explicitly — with the default basis the frame's columns are
    exactly what they were before ``returns.basis`` existed.
    """
    mu = ret_est.mu
    mu_abs = np.abs(mu)
    diag_sigma = np.sqrt(np.diag(Sigma_t))
    row = {
        "date": date, "step": step,
        "n_active": n_active,
        "mu_mean": float(np.mean(mu)), "mu_std": float(np.std(mu)),
        "mu_min": float(np.min(mu)), "mu_max": float(np.max(mu)),
        "mu_abs_median": float(np.median(mu_abs)),
        "mu_nz_count": int(np.count_nonzero(mu_abs > 1e-12)),
        "sigma_mean": float(np.mean(diag_sigma)),
        "ra_term_scale": float(base_ra * np.mean(diag_sigma)**2),
    }
    for key in ("a_used", "phi_norm", "phi_nonzero"):
        if key in ret_est.meta:
            row[key] = ret_est.meta[key]
    if basis is not None and not basis.is_risk_model:
        row["alpha_basis"] = basis.name
        row["alpha_basis_k"] = basis.K_primary
    return row


def factor_forecast_row(date, step, basis, f_hat, forward_returns) -> dict:
    """One row of ``factor_forecast.parquet``: what was forecast, and what came.

    A factor-timing alpha model forecasts ``f_hat`` and the loadings turn it
    into ``mu = L f_hat``. Portfolio-level evaluation scores the composition of
    the forecast, the loadings, the covariance and the constraints all at once;
    this row is the forecast on its own, next to the thing it was a forecast
    *of*.

    Columns, with ``<name>`` running over ``basis.primary_factor_names()``:

      * ``f_hat_<name>``        the expected weekly return of that factor,
                                exactly the vector the optimizer's mu was built
                                from.
      * ``f_real_w<h>_<name>``  the realized return of that factor in week
                                ``h`` after ``date``, for ``h = 1 ..
                                ALPHA_HORIZON_WEEKS``, measured in **the basis
                                as it stood at** ``date`` — not a refit. That
                                is the whole point: the basis is refitted every
                                window and a PCA eigenvector can rotate or flip
                                sign between steps, so a realized return taken
                                from a later window's basis would be a
                                different factor and the correlation with
                                ``f_hat`` would be noise. Holding the loadings
                                fixed is also what makes the horizon-``h``
                                cumulative return the simple sum
                                ``f_real_w1 + ... + f_real_wh``.

    Weeks the sample does not reach (the last few rebalance dates) are NaN, so
    a horizon is averaged over the steps that had it.

    ``basis.realize_factor_returns`` is the basis's own inverse — exact for the
    orthonormal PCA loadings every live spec pins, and the model's own answer
    for anything else (see ``AlphaBasis.realize_factor_returns``).
    """
    names = basis.primary_factor_names()
    K = len(names)
    f_hat = np.asarray(f_hat, dtype=float)

    row = {"date": date, "step": step}
    row.update({f"f_hat_{name}": float(f_hat[j]) if j < len(f_hat) else np.nan
                for j, name in enumerate(names)})

    for h in range(1, ALPHA_HORIZON_WEEKS + 1):
        if h <= len(forward_returns):
            realized = np.asarray(basis.realize_factor_returns(forward_returns[h - 1]),
                                  dtype=float)
        else:
            realized = np.full(K, np.nan)
        row.update({f"f_real_w{h}_{name}": (float(realized[j]) if j < len(realized)
                                            else np.nan)
                    for j, name in enumerate(names)})
    return row


def direction_diagnostics(est, w, r_next) -> dict:
    """Split the predicted and realized portfolio variance over the frame directions.

    Only for an estimate presented as a k-frame
    (``covariance.frame.enabled``, see ``pipeline/estimation/frame.py``), where
    ``B`` is an orthonormal Q and ``F`` is ``diag(lambda)``. For any other model
    ``B`` has no orthogonal directions to decompose along and this is not
    computed, which is also what keeps the default frame's columns unchanged.

    With ``a_j = w' q_j`` the portfolio's exposure to direction j and
    ``b_j = q_j' r_next`` that direction's realized return over the following
    week:

        pred_dir_j  = a_j^2 lambda_j          what the model said direction j
                                              would contribute to w' Sigma w
        real_dir_j  = (a_j b_j)^2             what it did contribute
        pred_spec   = sum_i w_i^2 D_i         the specific block's prediction
        real_spec   = (w' (r - Q Q' r))^2     the part of the realized return
                                              orthogonal to every direction
        real_cross  = (w' r)^2 - sum_j real_dir_j - real_spec

    The three realized pieces add up to the realized portfolio variance by
    construction: ``w' r = sum_j a_j b_j + w' e`` and squaring it leaves the
    cross products, which is what ``real_cross`` collects. The predicted pieces
    add up to ``w' Sigma w`` exactly, there being no cross term in a diagonal
    F. So the gap between the two is attributable direction by direction, which
    is the decomposition ``risk_diagnostics.direction_bias`` reports.

    ``lambda`` is read as ``diag(F)`` and Q as the first ``n_active`` columns of
    ``B``, so an adaptive controller's stacked ``Sigma_correction`` (extra
    columns after the frame) is excluded and an ``F_correction``'s off-diagonal
    part is ignored — the frame directions are still scored against what the
    optimizer saw on the diagonal.
    """
    k = int(est.meta["frame"]["n_active"])
    Q = np.asarray(est.B, dtype=float)[:, :k]
    lam = np.diag(est.F)[:k]

    a = w @ Q                                        # (k,) portfolio exposures
    row = {f"pred_dir_{j + 1}": float(a[j] ** 2 * lam[j]) for j in range(k)}
    row["pred_spec"] = float(np.sum(w ** 2 * est.D_diag))

    if r_next is None:
        row.update({f"real_dir_{j + 1}": np.nan for j in range(k)})
        row["real_spec"] = np.nan
        row["real_cross"] = np.nan
        return row

    b = Q.T @ r_next                                 # (k,) realized direction returns
    real_dir = (a * b) ** 2
    row.update({f"real_dir_{j + 1}": float(real_dir[j]) for j in range(k)})
    row["real_spec"] = float((w @ (r_next - Q @ b)) ** 2)
    row["real_cross"] = float((w @ r_next) ** 2 - real_dir.sum() - row["real_spec"])
    return row


def risk_diagnostics_row(date, step, n_active, est, Sigma_t, w_opt_active,
                         r_next_active) -> dict:
    """One row of the per-step risk summary written to risk_diagnostics.parquet.

    What the risk model predicted at ``date``, and what the next week delivered:

      * ``pred_var_port``       w' Sigma_t w for the chosen active weights
      * ``pred_var_ew``         the same for 1/N over the active names
      * ``pred_var_factor_k``   diag(F)[k-1], the predicted weekly variance of
                                primary factor k
      * ``realized_var_factor_k``  the squared realized return of factor k over
                                the week after ``date``, the factor model's own
                                (``CovEstimate.realize_factor_returns``); NaN on
                                the last step, which has no next week. Both
                                halves are NaN for a factor whose exposure
                                column is *dead* at this date — a sub-industry
                                below its member threshold, an empty sector —
                                because there F forecasts a factor that does
                                not exist here and the realized return is a
                                structural zero, so the ratio of the two is an
                                artefact and not a bias
                                (``CovEstimate.factor_live``)
      * ``r2_*``                what the factor model explained on this window,
                                when it reports it: the characteristic model's
                                ``r2_char`` (the weekly cross-sectional
                                regression) and ``r2_total`` (after the residual
                                PCA). Absent for models that report neither.
      * ``pred_dir_j`` / ``real_dir_j`` / ``pred_spec`` / ``real_spec`` /
                                ``real_cross``  the per-direction split of the
                                predicted and realized portfolio variance, only
                                when the estimate was presented as a k-frame
                                (see ``direction_diagnostics``). The number of
                                direction columns is the window's active rank,
                                so it varies from step to step and the missing
                                ones are NaN.
      * ``vra_*``               whatever a calibration step recorded in
                                ``est.meta`` — the volatility regime
                                adjustment's ``vra_lambda`` (``mode: total``) or
                                ``vra_lambda_F`` / ``vra_lambda_D``
                                (``mode: blocks``). Absent when no calibration
                                ran, so the frame's columns are unchanged by
                                default.
      * ``dshrink_*``           what the specific-risk shrinkage did to D at
                                this step (``covariance.idiosyncratic.shrink``):
                                the mean weight left on the stocks' own
                                estimates, the mean ``|log(D'/D)|``, the trace
                                ratio ``sum(D')/sum(D)`` and the group count.
                                Absent when no shrinkage ran, which is the
                                default.
      * ``jse_c`` / ``pc1_mean_abs``  what the factor model's James-Stein
                                eigenvector shrinkage did to the leading
                                eigenvector at this step — the shrinkage
                                coefficient and the cross-sectional mean it
                                shrinks toward. Absent unless
                                ``covariance.factor_model.jse_pc1`` is on,
                                which is not the default. The *frame's*
                                ``shrink: jse_pc1`` is a separate step and
                                writes its own ``jse_*`` set here — ``jse_c``,
                                ``jse_hz``, ``jse_ell_sq``, ``jse_lambda_1``,
                                ``jse_sin_sq``, ``jse_angle_moved`` (see
                                ``pipeline/estimation/frame.py::_jse_pc1``);
                                it runs last, so if both are on the frame's
                                ``jse_c`` is the one in the row.
      * ``vix_*``               where the VIX stood at this step and what it did
                                to F, when the factor covariance is the ``vix``
                                estimator: ``vix_ratio`` and the log multiplier
                                on the factor variances — ``vix_scale`` when
                                every factor gets the same one, else one
                                ``vix_scale_<label>`` per labelled block of F
                                (``vix_scale_named``, ``vix_scale_industry``,
                                ``vix_scale_pca``; D is never scaled). The
                                industry column appears only for a model that
                                reports that block *and* an exponent that tells
                                it apart from the named one — which the default
                                ``gamma_calm_named: 2.5`` against
                                ``gamma_calm_industry: null`` does, below the
                                calm knot. Absent for every other ``factor_cov``.
      * ``eig_*``               what ``factor_cov.eig_shrink: nonlinear`` did to
                                the full (named) block of F at this step:
                                ``eig_shrink_min_ratio`` and
                                ``eig_shrink_max_ratio``, the extremes of
                                ``lam_tilde / lam``, and ``eig_ratio_j`` for
                                each direction counting from the largest — so
                                ``eig_ratio_1`` is 1.0, the leading eigenvalue
                                being kept exactly. Absent when the option is
                                off; ``nonlinear`` is the default since
                                2026-09-20.
      * ``regime_*``            what ``factor_cov.regime_method`` did at this
                                step, when it is on: ``regime_ratio`` (the VIX
                                ratio the state was decided on),
                                ``regime_state`` (1.0 in stress, 0.0 in calm),
                                ``regime_stress_weight`` (the soft weight the
                                multiplier was built from — equal to the state
                                under ``vix_state``), ``regime_n_stress`` (how
                                many weeks of the expanding history are in
                                stress so far, the sample size behind every
                                ``rho_k``), ``regime_shrink`` (the James-Stein
                                weight left on the first named block's own
                                ratios, 0 fully pooled and 1 fully per-factor),
                                ``regime_rho_pooled`` and
                                ``regime_rho_market`` / ``regime_mult_market``.
                                Absent when the layer is off, which is the
                                default.
      * ``corr_shrink``         the constant fraction
                                ``factor_cov.corr_shrink`` pulled each full
                                block's correlation matrix toward the identity
                                at this step, variances untouched. Absent only
                                when it is 0.0; the default is 0.15 since
                                2026-09-20.
      * ``corr_eig_*``          what ``factor_cov.corr_eig_shrink: nonlinear``
                                did to the *correlation* matrix of the same
                                block: ``corr_eig_min_ratio`` and
                                ``corr_eig_max_ratio``, the extremes of
                                ``lam_tilde / lam`` over R's spectrum, and
                                ``corr_eig_ratio_j`` for each direction
                                counting from the largest — so
                                ``corr_eig_ratio_1`` is 1.0 under the default
                                ``corr_eig_exempt_leading``. Absent when the
                                option is off, which is the default: it is an
                                instrument, not an adopted correction.

    ``Sigma_t`` and ``est.F`` are the *corrected* ones (after
    ``apply_cov_corrections``), so the row scores what the optimizer actually
    saw. Only the primary factors are recorded: extra factors stacked by a
    residual step (POET) are not part of any factor model's own answer for a
    week's factor returns.

    **What the realized factor return is.** Each factor model says for itself
    what factor returns it would have assigned to the next week's cross-section
    with the window-end exposures held fixed — the plain projection
    ``r_next @ loadings`` for orthonormal PCA loadings, the observed ETF returns
    for the FWL model's ETF block, and for the characteristic model its own
    constrained weighted cross-sectional regression re-run on that week
    (``FactorFit.realize_factor_returns``). So ``realized_var_factor_k`` is a
    forecast error of ``F[k, k]`` under every factor model, and not, as it once
    was, a projection that only the PCA loadings inverted: the characteristic
    model's market column is all ones, so the projection there was the *sum* of
    several hundred weekly returns against the variance of one regression
    coefficient, orders of magnitude apart. What stays approximate is the
    exposure timing — the exposures are the window's last, not the ones the
    model would estimate at the following date — and, in the FWL fallback where
    the next week's ETF returns are missing, the ETF factor returns themselves.
    A k-frame estimate is the exception that needs no model: its loadings are
    orthonormal by construction and its factors are the frame's directions, so
    the realized return of direction j is ``q_j' r_next``, the same projection
    the direction rows below use.

    Predicted variances are weekly, in squared decimal return units. The
    realized *portfolio* variance is not computed here: it comes from the saved
    OOS return series in ``pipeline/risk_diagnostics.py``.
    """
    K_primary = est.K_primary or est.F.shape[0]
    w_ew = np.full(len(w_opt_active), 1.0 / len(w_opt_active))
    row = {
        "date": date, "step": step,
        "n_active": n_active,
        "pred_var_port": float(w_opt_active @ Sigma_t @ w_opt_active),
        "pred_var_ew": float(w_ew @ Sigma_t @ w_ew),
    }
    F_diag = np.diag(est.F)
    live = est.factor_live
    realized = None if r_next_active is None else est.realize_factor_returns(r_next_active)
    for k in range(1, K_primary + 1):
        if live is not None and k <= len(live) and not live[k - 1]:
            # The factor does not exist at this date: its exposure column is
            # all zero, so F's entry for it is a forecast about nothing and its
            # realized return is a structural zero. Scoring one against the
            # other is what made ``Factor Bias Max`` unreadable with the
            # sub-industry block on; both are NaN and the factor-level
            # diagnostics skip the week (``risk_diagnostics._aligned``).
            row[f"pred_var_factor_{k}"] = np.nan
            row[f"realized_var_factor_{k}"] = np.nan
            continue
        row[f"pred_var_factor_{k}"] = float(F_diag[k - 1])
        # A factor the model does not realize — an extra one a residual step
        # stacked past K if K_primary was never set, or any of them on an
        # estimate with no factor space — has no realized variance.
        row[f"realized_var_factor_{k}"] = (
            float(realized[k - 1] ** 2) if realized is not None and k <= len(realized)
            else np.nan)
    if "frame" in est.meta:
        row.update(direction_diagnostics(est, w_opt_active, r_next_active))
    for key, value in est.meta.items():
        if key.startswith(("vra_", "r2_", "dshrink_", "jse_", "pc1_", "vix_",
                           "eig_", "corr_", "regime_")):
            row[key] = float(value)
    return row


def update_holding_stats(w_prev_series, w_opt_full, holding_age, rebalance_freq,
                         holding_threshold_weeks, st_turnover_frac, st_weight_frac):
    """Age surviving positions, reset the rest, and record short-term turnover."""
    w_prev_arr = w_prev_series.values
    still_held = (np.abs(w_prev_arr) > 1e-10) & (np.abs(w_opt_full) > 1e-10)
    exited = np.abs(w_opt_full) <= 1e-10
    holding_age[still_held] += rebalance_freq
    holding_age[exited] = 0
    holding_age[~still_held & ~exited] = 0  # newly entered

    dw = np.abs(w_opt_full - w_prev_arr)
    total_turnover = dw.sum()
    is_young = holding_age.values < holding_threshold_weeks
    st_turnover_frac.append(dw[is_young].sum() / total_turnover
                            if total_turnover > 1e-12 else 0.0)
    total_weight = np.abs(w_opt_full).sum()
    st_weight_frac.append(np.abs(w_opt_full[is_young]).sum() / total_weight
                          if total_weight > 1e-12 else 0.0)


def forward_week_returns(weekly_ret_full, date, active_tickers, n_weeks):
    """The active names' returns for each of the ``n_weeks`` weeks after ``date``.

    A list of ``(N_active,)`` arrays, shortest-last: the first entry is the
    week immediately following ``date`` — the first week the chosen weights
    are held, and the only week a one-week variance forecast was made for —
    and the list runs out near the end of the sample, so the last rebalance
    date gets an empty list.

    The risk diagnostics want only the first entry; the alpha diagnostics want
    the whole list, to score one forecast against horizons of one to
    ``ALPHA_HORIZON_WEEKS`` weeks. Both read it from here so the sample is cut
    the same way for each.
    """
    all_dates = weekly_ret_full.index
    start = all_dates.get_loc(date) + 1
    stop = min(start + n_weeks, len(all_dates))
    return [weekly_ret_full.iloc[i].reindex(active_tickers).values
            for i in range(start, stop)]


def wide_by_date(series_by_date: dict, universe) -> pd.DataFrame:
    """``{date: Series over that step's active names}`` -> a date x universe frame.

    The active sub-universe changes from step to step, so the per-step Series
    are on different names; stacking them on the full universe leaves NaN
    wherever a name was not active, which is the honest entry — a name with no
    forecast is not a name forecast to return zero.
    """
    frame = pd.DataFrame(series_by_date).T.reindex(columns=universe)
    frame.index.name = "date"
    return frame


def backtest_returns(weights_df, returns_df) -> pd.Series:
    """Weights forward-filled to every week, applied to next week's returns."""
    first_rebal = weights_df.index[0]
    all_weekly = returns_df.loc[first_rebal:].index
    w = weights_df.reindex(all_weekly).ffill()
    r = returns_df.loc[all_weekly]
    return (w.shift(1) * r).sum(axis=1).dropna()


# ---------------------------------------------------------------------------
# The walk-forward loop
# ---------------------------------------------------------------------------

def run_walk_forward(bt: BacktestSpec, data: dict, output_dir: Path,
                     cov_estimator, ret_estimator, *,
                     alpha_factor_model=None, alpha_basis_name: str = "alpha",
                     warmup_weeks: int = 0, max_weekly_return: float = 1.0,
                     cache=None, suppress_dpp_warning: bool = False,
                     label: str = None, verbose: bool = True):
    """
    Run walk-forward OOS backtest.

    Parameters
    ----------
    bt : BacktestSpec — portfolio construction / rebalance parameters
    data : dict — output of ``pipeline.data.load_data``
    output_dir : Path — results are written to ``output_dir/backtest/``
    cov_estimator : CovarianceEstimator — produces (B, F, D_diag) per window
    ret_estimator : ReturnEstimator — produces mu per window (required)
    alpha_factor_model : FactorModel or None — the alpha model's own factor
        space (``returns.basis`` in the spec). None means the alpha model
        forecasts in the risk model's factors, as it always did.
    alpha_basis_name : str — what to call that basis in the mu diagnostics
    warmup_weeks : int — weeks skipped before the first rebalance (filter burn-in)
    max_weekly_return : float — clip weekly/daily returns to +/- this (0 = off)
    cache : dict-like or None — the shared fit cache (a dict, or
        ``pipeline.cache.DiskCache`` to share fits across processes/runs)
    label : str or None — name used for the strategy return column

    Returns dict with keys: oos_weights, oos_weights_smoothed, oos_returns,
    metrics, holding_stats, n_solver_fallbacks.
    """
    if ret_estimator is None:
        raise ValueError("run_walk_forward requires a return estimator (ret_estimator=None)")

    bt_dir = output_dir / "backtest"
    bt_dir.mkdir(parents=True, exist_ok=True)

    # Prepare returns — keep the full universe as a superset for storage, keep
    # the raw (NaN-bearing) weekly frame for the coverage check.
    universe = data["universe"]
    weekly_ret_raw = data["weekly_ret"][universe]
    weekly_ret_full = weekly_ret_raw.fillna(0)
    daily_ret_full = data["daily_ret"][universe].fillna(0)
    if max_weekly_return > 0:  # clip penny-stock artifacts and data errors
        weekly_ret_full = weekly_ret_full.clip(-max_weekly_return, max_weekly_return)
        daily_ret_full = daily_ret_full.clip(-max_weekly_return, max_weekly_return)
    # An estimator that reads the *raw* panels out of the data dict rather than
    # the window it is handed — the characteristic factor model, whose per-date
    # panels are deliberately window-independent — has to apply the same clip,
    # so the number travels with the data.
    data = {**data, "max_weekly_return": max_weekly_return}
    hist_constituents = data.get("hist_constituents")
    macro = data.get("macro")

    N_full = len(universe)
    K = cov_estimator.n_factors
    all_dates = weekly_ret_full.index
    rebalance_dates = all_dates[bt.window_weeks + warmup_weeks::bt.rebalance_freq]

    tax_aware = bt.tax_multiplier > 1.0 and bt.tc_penalty > 0
    problems = ProblemCache(bt, bt.constraints.to_dict(), tax_aware)
    solver_stats = SolverStats()

    # Dynamic risk aversion from VIX
    dra = bt.dynamic_ra
    vix_weekly = None
    if dra.enabled and macro is not None and "vix" in macro.columns:
        vix_weekly = macro["vix"].resample("W-FRI").last().ffill()

    if verbose:
        print(f"Walk-forward backtest:")
        print(f"  Strategy:       {bt.strategy}")
        print(f"  Window:         {bt.window_type}, {bt.window_weeks}w")
        print(f"  Rebalance freq: every {bt.rebalance_freq} week(s)")
        print(f"  Universe:        {N_full} tickers (superset, dynamic per step)")
        print(f"  Rebalance dates: {len(rebalance_dates)} "
              f"({rebalance_dates[0].date()} -> {rebalance_dates[-1].date()})")
        if tax_aware:
            print(f"  Tax-aware sell penalty: multiplier={bt.tax_multiplier}, "
                  f"threshold={bt.holding_threshold_weeks}w")
        if vix_weekly is not None:
            print(f"  Dynamic RA: gamma={dra.gamma}, floor={dra.floor}, "
                  f"cap={dra.cap}, base_ra={bt.risk_aversion}")
        if alpha_factor_model is not None:
            print(f"  Alpha basis:    {alpha_basis_name} "
                  f"({alpha_factor_model.n_factors} factors), separate from the risk model")

    cov_estimator.prepare_walk_forward(data, cache=cache)
    if alpha_factor_model is not None:
        alpha_factor_model.prepare(data, cache)

    # Storage — w_prev and holding_age are indexed by ticker, since the active
    # sub-universe changes from step to step.
    oos_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)
    rp_weights = pd.DataFrame(index=rebalance_dates, columns=universe, dtype=float)
    mu_diagnostics = []
    risk_diagnostics = []
    # The signal-level record: mu and sigma over the active names at each step,
    # and the factor forecast for the estimators that make one. Kept as dicts
    # of Series keyed by rebalance date and assembled into wide frames after
    # the loop — see the save block for what each file is.
    mu_by_date = {}
    sigma_by_date = {}
    factor_forecasts = []
    holding_age = pd.Series(0, index=universe, dtype=int)
    st_turnover_frac = []   # fraction of turnover from positions held < threshold
    st_weight_frac = []     # fraction of |portfolio weight| in positions held < threshold
    n_active_history = []
    w_prev_series = None

    for step, date in enumerate(tqdm(rebalance_dates, desc="Walk-forward",
                                     disable=not verbose)):
        window = select_window(date, bt, universe, weekly_ret_raw, weekly_ret_full,
                               daily_ret_full, hist_constituents)
        n_active_history.append(window.n_active)

        if window.n_active < K + 1:
            # Too few active names for a factor model — equal-weight them.
            w_opt_full = equal_weights(window.active_mask, N_full)
            rp_weights.loc[date] = w_opt_full

        elif bt.strategy == "equal":
            w_opt_full = equal_weights(window.active_mask, N_full)

        else:
            est = cov_estimator.fit_window(window.train_weekly, window.train_daily,
                                           date, step)
            basis = alpha_basis_for_step(est, window.train_weekly,
                                         alpha_factor_model, alpha_basis_name)
            ret_est = ret_estimator.estimate(est, window.train_weekly, window.train_daily,
                                             date, step, macro=macro, basis=basis)
            Sigma_t = apply_cov_corrections(est, ret_est)
            ra_t = risk_aversion_for_step(bt.risk_aversion, dra, vix_weekly,
                                          window.train_dates, date, ret_est.ra_multiplier)
            mu_diagnostics.append(mu_diagnostics_row(date, step, window.n_active,
                                                     ret_est, Sigma_t, bt.risk_aversion,
                                                     basis))

            w_opt_active = solve_step(problems, bt, est, ret_est.mu, window,
                                      w_prev_series, holding_age, ra_t,
                                      tax_aware, suppress_dpp_warning, solver_stats)

            # The weeks after this rebalance, cut once and read twice: the risk
            # diagnostics score the first of them, the alpha diagnostics all of
            # them.
            forward = forward_week_returns(weekly_ret_full, date,
                                           window.active_tickers, ALPHA_HORIZON_WEEKS)
            risk_diagnostics.append(risk_diagnostics_row(
                date, step, window.n_active, est, Sigma_t, w_opt_active,
                forward[0] if forward else None))

            mu_by_date[date] = pd.Series(ret_est.mu, index=window.active_tickers)
            sigma_by_date[date] = pd.Series(np.sqrt(np.maximum(np.diag(Sigma_t), 0.0)),
                                            index=window.active_tickers)
            if ret_est.factor_forecast is not None:
                factor_forecasts.append(factor_forecast_row(
                    date, step, basis, ret_est.factor_forecast, forward))

            w_opt_full = scatter_to_universe(w_opt_active, window.active_mask, N_full)
            rp_weights.loc[date] = scatter_to_universe(
                risk_parity_weights(Sigma_t), window.active_mask, N_full)

        oos_weights.loc[date] = w_opt_full
        if w_prev_series is not None:
            update_holding_stats(w_prev_series, w_opt_full, holding_age,
                                 bt.rebalance_freq, bt.holding_threshold_weeks,
                                 st_turnover_frac, st_weight_frac)
        w_prev_series = pd.Series(w_opt_full, index=universe)

    # --- Save per-step outputs -------------------------------------------------
    oos_weights.to_parquet(bt_dir / "oos_weights.parquet")

    if mu_diagnostics:
        pd.DataFrame(mu_diagnostics).set_index("date").to_parquet(
            bt_dir / "mu_diagnostics.parquet")

    if risk_diagnostics:
        pd.DataFrame(risk_diagnostics).set_index("date").to_parquet(
            bt_dir / "risk_diagnostics.parquet")

    # --- The signal-level record (``pipeline/alpha_diagnostics.py``) ----------
    # Three files that say what the alpha model actually claimed, so that a run
    # can be asked whether its signal or its implementation is the problem.
    # None of them is read by the backtest or the evaluation, and a strategy
    # with no such claim to make simply writes fewer of them.
    #
    #   mu.parquet               rebalance date x full universe: the mu the
    #                            optimizer was handed, NaN for a name that was
    #                            not active that step (which is *not* zero —
    #                            zero is a real forecast, absence is not).
    #   sigma.parquet            the same shape: sqrt(diag(Sigma_t)) after the
    #                            corrections, i.e. the per-name volatility the
    #                            optimizer priced mu against. The transfer
    #                            coefficient needs both halves of mu/sigma.
    #   factor_forecast.parquet  one row per step, the factor forecast beside
    #                            the realized factor returns of the following
    #                            weeks (``factor_forecast_row``). Absent for an
    #                            estimator that does not forecast in factor
    #                            space.
    if mu_by_date:
        wide_by_date(mu_by_date, universe).to_parquet(bt_dir / "mu.parquet")
        wide_by_date(sigma_by_date, universe).to_parquet(bt_dir / "sigma.parquet")
    if factor_forecasts:
        pd.DataFrame(factor_forecasts).set_index("date").to_parquet(
            bt_dir / "factor_forecast.parquet")

    # Holding stats skip the first rebalance — there is no w_prev to compare to.
    holding_stats = pd.DataFrame({
        "ST Turnover Frac": st_turnover_frac,
        "ST Weight Frac": st_weight_frac,
    }, index=rebalance_dates[1:])
    holding_stats.to_parquet(bt_dir / "holding_stats.parquet")

    # --- OOS returns and metrics -----------------------------------------------
    if verbose and n_active_history:
        print(f"  Active universe: {min(n_active_history)}-{max(n_active_history)} tickers "
              f"(mean {np.mean(n_active_history):.0f})")
    if verbose and solver_stats.n_fallbacks:
        print(f"  Solver fallbacks: {solver_stats.n_fallbacks} of "
              f"{len(rebalance_dates)} steps kept the previous weights")

    strategy_col = f"{label}_OOS" if label else f"{bt.strategy}_OOS"
    ret_raw = backtest_returns(oos_weights, weekly_ret_full)
    results_dict = {
        strategy_col: ret_raw,
        "EW_Bench": weekly_ret_full.loc[ret_raw.index].mean(axis=1),
    }
    if rp_weights.notna().any().any():
        results_dict["RP_Bench"] = backtest_returns(rp_weights.dropna(how="all"),
                                                    weekly_ret_full)

    results = pd.DataFrame(results_dict).dropna()
    results.to_parquet(bt_dir / "oos_returns.parquet")

    metrics = results.apply(performance_metrics)
    if verbose:
        print("\n" + "=" * 60)
        print("OOS PERFORMANCE METRICS (Walk-Forward)")
        print("=" * 60)
        print(metrics.T.to_string())

    return {
        "oos_weights":          oos_weights,
        "oos_weights_smoothed": None,
        "oos_returns":          results,
        "metrics":              metrics,
        "holding_stats":        holding_stats,
        "n_solver_fallbacks":   solver_stats.n_fallbacks,
    }
