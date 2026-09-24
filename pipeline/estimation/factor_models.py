"""
Factor models: turn a window of weekly returns into factor returns + loadings.

    r_t (N,)  ≈  loadings @ f_t + e_t

A ``FactorModel`` knows nothing about time-varying exposures, factor covariance,
or idiosyncratic variance — those are separate components. It only defines the
factor space for the window.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .base import make_registry, project_daily
from .characteristic_panel import (
    CONTEMPORANEOUS, EXPOSURE_TIMINGS, LAGGED, MAX_RETURN,
    classification_digest, compute_panel, cross_section_factor_returns,
    fundamentals_digest, lagged_panel, pair_digest, panel_cache_key,
    panel_data_digest, valid_cross_section,
)
from .characteristics import (
    DEFAULT_INDUSTRY_MIN_MEMBERS, DEFAULT_STYLES, FUNDAMENTAL_STYLES,
    RATE_COLUMN, SECTOR_COLUMNS, SECTOR_FALLBACKS, apply_sector_fallback,
    industry_column_set, resolve_styles, weekly_fundamental_values,
    weekly_rate_changes,
)
from .shrinkage import shrink_and_project, shrink_eigenvectors


@dataclass
class FactorFit:
    """Factor structure estimated on one training window."""
    factor_returns: pd.DataFrame        # (T, K) indexed by training dates
    loadings: np.ndarray                # (N, K) asset -> factor projection
    residuals: np.ndarray               # (T, N) weekly residuals r - f @ loadings'
    K_primary: int                      # factors that dynamic return estimators should model
    names: list                         # factor names, length K
    universe: Optional[list] = None     # tickers, in the row order of ``loadings``
    # Optional block structure for F: list of (slice, diagonal_only). Used by
    # models whose factor blocks are orthogonal by construction (e.g. FWL).
    blocks: Optional[list] = None
    # Optional name per block, parallel to ``blocks``. A factor-covariance
    # estimator that treats blocks differently reads the name rather than the
    # position (``factor_cov.VixScaledFactorCov`` gives each block its own VIX
    # exponent); one that only needs the *shape* of F ignores it. None means
    # "label by position", which is what the two-block fits meant all along —
    # see ``labeled_blocks``.
    block_labels: Optional[list] = None
    # Optional (T, K) boolean mask: which weeks of the window each factor
    # column actually existed in. A factor model whose columns are fixed (PCA)
    # reports None, which means "every week, every column". The characteristic
    # model's dummy columns switch on and off with the cross-section — a sector
    # with nobody in it, a sub-industry below ``industry_min_members`` — and a
    # dead week's factor return is a *structural* zero, not a small
    # realization. ``factor_cov`` reads this so that a diagonal-only block's
    # variances are estimated on the weeks its factors existed, and
    # ``backtest.risk_diagnostics_row`` so that a dead factor's predicted and
    # realized variance are NaN rather than a ratio of two artefacts.
    factor_live: Optional[np.ndarray] = None
    # Optional (K,) boolean mask overriding ``live_now``: which factors the
    # *forecast* exposures support, when those are not the last row of
    # ``factor_live``. Only the characteristic model under
    # ``exposure_timing: lagged`` (its default) reports it — there the
    # window's last regression ran on X_{T-1} while the forecast is made on
    # X_T, and a dummy column can be live in one and dead in the other. None
    # means "the last row of ``factor_live``", which is every other model and
    # the ``contemporaneous`` timing.
    factor_live_now: Optional[np.ndarray] = None
    # Optional custom daily projection (T_d, K); default is daily @ loadings.
    daily_factor_fn: Optional[Callable] = None
    # Optional custom realization of one week's factor returns (K,), taking a
    # Series on ``universe``; default is r @ loadings. See
    # ``realize_factor_returns``.
    realized_factor_fn: Optional[Callable] = None
    # Optional (T, N, K) path of loadings, for models that estimate one
    # (``pca_kalman``). ``RawExposures`` passes it through as B_t's history.
    exposure_path: Optional[np.ndarray] = None
    # Optional pair that moves variance out of the factor block and into D
    # without changing the total. A model that wants its factor covariance
    # scaled down — the characteristic model under
    # ``factor_model.pca_variance: debiased``, whose residual PCA eigenvalues
    # are inflated by estimation noise — reports both:
    #
    #   ``factor_var_scale``   (K,) multiplier on each factor's variance, 1.0
    #                          where nothing changes. ``composite`` applies it
    #                          to the finished F as the congruence
    #                          ``S F S``, ``S = diag(sqrt(scale))``, so it
    #                          composes with whatever the factor covariance
    #                          estimator did (the VIX rescaling is the same
    #                          shape of operation), keeps every zero and every
    #                          correlation of F, and cannot break its PSD-ness.
    #   ``residual_var_shift`` (N,) weekly variance the scaling took out of
    #                          ``B F B'``, per name, for ``D`` to pick up:
    #                          ``sum_k (1 - scale_k) var(f_k) B_ik^2``. Adding
    #                          it leaves ``diag(Sigma)`` exactly where it was.
    #
    # None for both is "nothing to move", which is every model but that one and
    # is the code path the pipeline had before they existed.
    factor_var_scale: Optional[np.ndarray] = None
    residual_var_shift: Optional[np.ndarray] = None
    # Whatever the model wants to report about this window, copied onto
    # ``CovEstimate.meta``. The backtest writes the ``r2_*`` keys (the
    # characteristic model's explained variance) into the risk diagnostics.
    meta: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return self.factor_returns.shape[1]

    @property
    def labeled_blocks(self) -> list:
        """``[(slice, diagonal_only, label)]`` — the blocks, each with a name.

        ``blocks`` stays a list of ``(slice, diagonal_only)`` pairs, which is
        all an estimator that only imposes the *shape* of F needs
        (``factor_cov._apply_blocks``). This adds the names.

        A fit that reports no ``block_labels`` is labelled by position:
        ``"named"`` first and ``"pca"`` for the rest. That is exactly the rule
        the VIX estimator applied when it keyed on the index, so every fit
        written before labels existed — the FWL model's ETF + residual-PCA
        pair, the characteristic model's own — keeps the treatment it had.
        """
        blocks = self.blocks or []
        if self.block_labels is not None:
            return [(sl, diagonal, label)
                    for (sl, diagonal), label in zip(blocks, self.block_labels)]
        return [(sl, diagonal, "named" if i == 0 else "pca")
                for i, (sl, diagonal) in enumerate(blocks)]

    def live_block(self, sl) -> Optional[np.ndarray]:
        """The (T, k) live mask of block ``sl``, or None when it has no dead week.

        "None" is the answer for a model that reports no mask at all *and* for
        a block every one of whose columns was live in every week of the
        window, so a caller can take None to mean "nothing to correct" and keep
        the code path it had. That is what makes the correction a no-op — bit
        for bit, not merely numerically — whenever the columns never switch
        off, which is every model but the characteristic one with its dummy
        blocks on.
        """
        if self.factor_live is None:
            return None
        mask = np.asarray(self.factor_live, dtype=bool)[:, sl]
        return None if mask.all() else mask

    def live_days(self, daily_index) -> Optional[np.ndarray]:
        """The (T_d, K) *daily* live mask, or None when there is nothing to mask.

        The daily analogue of ``factor_live``: a day is live for column j
        exactly when the week it falls in is. The week a day belongs to is the
        first weekly date at or after it, clipped to the window — the same rule
        ``daily_factor_returns`` maps days to weeks with (the characteristic
        model's ``daily_factor_fn`` reads each day's factor return off the
        panel of that week), so the mask lines up day for day with the daily
        factor returns it describes, and a day the mask calls dead is a day
        whose factor return is a structural zero.

        The GARCH-family factor covariance estimators read this so that a
        per-factor GARCH is fitted on the days its factor existed rather than
        on a series padded with runs of zeros; see
        ``factor_cov.fit_factor_garch``.

        None for a fit that reports no ``factor_live`` at all, and for one
        whose every column is live in every week — the same "nothing to
        correct" contract as ``live_block``, so every model whose columns are
        fixed keeps the code path it had, bit for bit.
        """
        if self.factor_live is None:
            return None
        live = np.asarray(self.factor_live, dtype=bool)
        if live.all():
            return None
        weeks = np.clip(self.factor_returns.index.searchsorted(daily_index),
                        0, len(live) - 1)
        return live[weeks]

    @property
    def live_now(self) -> Optional[np.ndarray]:
        """(K,) bool — which factors the *window-end* cross-section supports.

        The window end is the exposure date every forecast is made on: ``F`` is
        a prediction about the factors the model holds at T, and
        ``realize_factor_returns`` scores it by re-running the window-end
        regression on the following week. A column dead at T is dead in both
        halves of that comparison, and the risk diagnostics report NaN for it.

        Normally that is the last row of ``factor_live``, the window's last
        regression. A model whose last regression did not run on the forecast
        exposures — the characteristic model under ``exposure_timing:
        lagged``, whose week T is regressed on X_{T-1} — says so by reporting
        ``factor_live_now`` as well, and that wins: what matters here is which
        columns *the forecast* has, not which the last estimate had.
        """
        if self.factor_live_now is not None:
            return np.asarray(self.factor_live_now, dtype=bool)
        return None if self.factor_live is None else np.asarray(
            self.factor_live, dtype=bool)[-1]

    def daily_factor_returns(self, train_daily: pd.DataFrame) -> np.ndarray:
        """Project daily asset returns onto this window's factors -> (T_d, K).

        The model's own ``daily_factor_fn`` when it has one (the FWL model
        projects through its ETF block), otherwise
        ``train_daily[universe].fillna(0) @ loadings``.

        Factor covariance estimators that fit dynamics on daily data call this;
        a weekly variance is 5 x the daily one, the convention
        ``pipeline/returns/factor_state.py`` also uses.
        """
        if self.daily_factor_fn is not None:
            return self.daily_factor_fn(train_daily)
        return project_daily(train_daily, self.universe, self.loadings)

    def realize_factor_returns(self, r_next) -> np.ndarray:
        """One week of asset returns -> (K,) factor returns this model would report.

        ``r_next`` is a single week's cross-section aligned to ``universe`` (a
        Series indexed by ticker, or an array in that order) — in practice the
        week *after* the window, which the risk diagnostics score ``diag(F)``
        against (``backtest.risk_diagnostics_row``). The exposures are held at
        the window end: this is what the model would have called that week's
        factor returns knowing today's exposures, not a refit.

        The default is the projection ``r_next @ loadings``, which inverts the
        factor model exactly when the loadings are orthonormal — PCA, and the
        residual PCA half of a hybrid. A model whose loadings are not
        orthonormal answers for itself through ``realized_factor_fn``, exactly
        as ``daily_factor_fn`` overrides the daily projection: the
        characteristic model re-runs its cross-sectional regression, the FWL
        model reads its ETF block off the observable ETF returns, and the
        Kalman-loading model regresses on its filtered exposures. Names with no
        return that week are handled as each model handles them in its own fit.
        """
        r = self.aligned_returns(r_next)
        if self.realized_factor_fn is not None:
            return np.asarray(self.realized_factor_fn(r), dtype=float)
        return np.nan_to_num(r.to_numpy(dtype=float)) @ np.asarray(self.loadings)

    def aligned_returns(self, r_next) -> pd.Series:
        """``r_next`` as a Series on ``universe``, however it arrived.

        The one place the alignment is done, so every ``realized_factor_fn``
        can assume a Series indexed by ticker with NaN for a name that has no
        return that week.
        """
        if isinstance(r_next, pd.Series):
            return r_next if self.universe is None else r_next.reindex(self.universe)
        return pd.Series(np.asarray(r_next, dtype=float), index=self.universe)


class FactorModel(ABC):
    def prepare(self, data: dict, cache=None) -> None:
        """Called once before the walk-forward loop (e.g. to grab ETF returns).

        ``cache`` is the shared dict-like fit cache (a dict, or
        ``pipeline.cache.DiskCache``), or None for no caching. Only the
        characteristic model uses it; the others ignore it.
        """

    @abstractmethod
    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        ...

    @property
    @abstractmethod
    def n_factors(self) -> int:
        """Nominal factor count."""


register_factor_model, build_factor_model, list_factor_models = make_registry("factor model")


# ---------------------------------------------------------------------------
# PCA (latent statistical factors)
# ---------------------------------------------------------------------------

@register_factor_model("pca")
class PCAFactorModel(FactorModel):
    """PCA on demeaned weekly returns with optional JSE eigenvector shrinkage.

    ``half_life`` (in weeks) makes the decomposition recency-weighted: every
    week gets a weight ``w_t = 0.5 ** ((T - 1 - t) / half_life)``, normalised to
    sum to one, and the eigenvectors are those of the weighted covariance

        S = sum_t w_t (x_t - xbar_w) (x_t - xbar_w)',   xbar_w = sum_t w_t x_t

    so a factor structure that only appeared recently is not averaged away by
    two years of the old one. ``half_life=None`` (the default) is the plain
    equal-weighted PCA.

    Either way the factor returns are the *unweighted* projection of every week
    in the window onto the loadings, so the factor covariance and the residual
    variance downstream still see the whole window.
    """

    def __init__(self, n_factors: int = 10, jse_pc1: bool = False,
                 shrink_all_pcs: bool = False, half_life: Optional[int] = None):
        self._K = n_factors
        self.half_life = half_life
        self._shrink_cfg = {"jse_pc1": jse_pc1, "shrink_all_pcs": shrink_all_pcs,
                            "ledoit_wolf": False}

    @property
    def n_factors(self) -> int:
        return self._K

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        K = self._K
        ret_filled = train_weekly.fillna(0)

        if self.half_life is None:
            ret_demeaned = ret_filled - ret_filled.mean(axis=0)
            pca = PCA()
            pca.fit(ret_demeaned)
            scores, components, coeffs = shrink_and_project(
                ret_demeaned, pca, K, cfg=self._shrink_cfg, verbose=False,
            )
        else:
            scores, components, coeffs = weighted_pca(
                ret_filled.values, K, self.half_life, cfg=self._shrink_cfg,
            )

        names = [f"PC{i+1}" for i in range(K)]
        factor_returns = pd.DataFrame(scores, index=train_weekly.index, columns=names)
        loadings = components.T                                  # (N, K)
        residuals = ret_filled.values - scores @ components      # (T, N)
        return FactorFit(
            factor_returns=factor_returns, loadings=loadings, residuals=residuals,
            K_primary=K, names=names, universe=list(train_weekly.columns),
            meta=jse_meta(self._shrink_cfg, components, coeffs),
        )


def jse_meta(cfg: dict, components: np.ndarray, coeffs) -> dict:
    """What the JSE step did to the leading eigenvector, for the diagnostics.

    ``jse_c`` is the shrinkage coefficient ``c = max(0, 1 - nu^2 / s^2)`` — 1 is
    no shrinkage, 0 is collapse onto the uniform direction — and
    ``pc1_mean_abs`` is ``|mean(q_1)|``, the cross-sectional mean JSE shrinks
    *toward*. The mean is what makes the correction bite: ``m + c (q - m)``
    moves nothing when ``m`` is 0, whatever ``c`` is, so the pair has to be read
    together. Shrinkage preserves the mean exactly, so the post-shrink
    eigenvector gives the same number as the raw one.

    Empty when JSE is off, which keeps the default path's diagnostics columns
    exactly what they were.
    """
    if not cfg.get("jse_pc1", False) or len(components) == 0:
        return {}
    return {"jse_c": float(coeffs[0]),
            "pc1_mean_abs": float(abs(np.mean(components[0])))}


def exponential_weights(T: int, half_life: int) -> np.ndarray:
    """``w_t = 0.5 ** ((T - 1 - t) / half_life)``, normalised to sum to 1."""
    age = np.arange(T - 1, -1, -1, dtype=float)      # T-1 for the oldest week, 0 for the last
    w = 0.5 ** (age / float(half_life))
    return w / w.sum()


def weighted_pca(returns: np.ndarray, K: int, half_life: int, cfg: dict):
    """Top-K eigenvectors of the recency-weighted covariance -> (scores, components).

    ``returns`` is the raw (T, N) window. The weighted mean and covariance are

        xbar_w = sum_t w_t x_t,   S = sum_t w_t (x_t - xbar_w)(x_t - xbar_w)'

    with ``w`` from ``exponential_weights``. ``S`` is eigen-decomposed with
    ``np.linalg.eigh`` (N x N; ~500 x 500 here, a few tens of milliseconds) and
    its top K eigenvectors are the loadings. Eigenvector signs are arbitrary, so
    each is flipped to make its largest-magnitude entry positive — the same
    convention scikit-learn's PCA uses, which keeps the two paths comparable.

    ``scores`` is the *unweighted* projection ``(x_t - xbar_w) L`` for every week
    in the window: the weights choose the factor space, they do not shorten the
    sample the factor covariance is measured on.

    JSE eigenvector shrinkage is applied here directly rather than through
    ``shrink_and_project``, which needs a fitted sklearn ``PCA`` object; the
    formula (``shrink_eigenvectors``) is the same one, on the weighted
    eigenvectors and eigenvalues.

    Returns ``(scores, components, coeffs)``, the last being the per-eigenvector
    JSE shrinkage coefficients (all 1.0 when shrinkage is off).
    """
    T = returns.shape[0]
    w = exponential_weights(T, half_life)
    centered = returns - w @ returns
    S = (centered * w[:, None]).T @ centered

    eigvals, eigvecs = np.linalg.eigh(S)             # ascending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]                         # all of them: JSE needs the spectrum
    components = eigvecs[:, order[:K]].T             # (K, N), rows are eigenvectors
    signs = np.sign(components[np.arange(K), np.abs(components).argmax(axis=1)])
    components *= np.where(signs == 0, 1.0, signs)[:, None]

    components, coeffs = shrink_eigenvectors(components, eigvals, T, cfg=cfg,
                                             verbose=False)
    return centered @ components.T, components, coeffs


# ---------------------------------------------------------------------------
# FWL hybrid: observable ETF factors + PCA on the residuals
# ---------------------------------------------------------------------------

@register_factor_model("fwl")
class FWLFactorModel(FactorModel):
    """Frisch-Waugh-Lovell hybrid factor model.

    Stage 1: regress asset returns on ETF returns (observable factors, OLS).
    Stage 2: PCA on the residuals -> latent factors orthogonal to the ETF block.

    ``n_factors`` is the number of *residual* PCA factors; the ETF count is
    whatever ETF series have data in the window.
    """

    def __init__(self, n_factors: int = 5):
        self._K_pca = n_factors
        self._etf_weekly = None
        self._etf_daily = None

    @property
    def n_factors(self) -> int:
        n_etf = 0 if self._etf_weekly is None else self._etf_weekly.shape[1]
        return n_etf + self._K_pca

    def prepare(self, data: dict, cache=None) -> None:
        etf_wr = data.get("etf_weekly_ret")
        if etf_wr is None or etf_wr.empty:
            raise ValueError(
                "The FWL factor model requires ETF return data. Run collect_data() "
                "with etf_tickers configured, or check that etf_returns_weekly.parquet exists."
            )
        self._etf_weekly = etf_wr
        self._etf_daily = data.get("etf_daily_ret", pd.DataFrame())

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        universe = list(train_weekly.columns)
        N = len(universe)

        etf_weekly = self._etf_weekly.reindex(train_weekly.index)
        etf_weekly = etf_weekly.dropna(axis=1, how="all").ffill().fillna(0)
        etf_names = list(etf_weekly.columns)
        K_etf = len(etf_names)

        Y = train_weekly.fillna(0).values      # (T, N)
        X = etf_weekly.values                  # (T, K_etf)
        T = Y.shape[0]

        XtX = X.T @ X + 1e-8 * np.eye(K_etf)
        B_etf = np.linalg.solve(XtX, X.T @ Y).T          # (N, K_etf)
        residuals = Y - X @ B_etf.T                       # (T, N)

        K_pca = max(min(self._K_pca, min(T, N) - 1, N - K_etf), 1)
        resid_demeaned = residuals - residuals.mean(axis=0)
        pca = PCA(n_components=K_pca)
        scores = pca.fit_transform(resid_demeaned)        # (T, K_pca)
        pca_loadings = pca.components_.T                  # (N, K_pca)

        K_total = K_etf + K_pca
        loadings = np.hstack([B_etf, pca_loadings])       # (N, K_total)
        factor_returns = pd.DataFrame(
            np.hstack([X, scores]), index=train_weekly.index,
            columns=etf_names + [f"ResidPC{i+1}" for i in range(K_pca)],
        )
        final_residuals = residuals - scores @ pca_loadings.T

        etf_daily = self._etf_daily

        def daily_factor_fn(train_daily: pd.DataFrame) -> np.ndarray:
            etf_d = etf_daily.reindex(train_daily.index)[etf_names].ffill().fillna(0).values
            daily_vals = train_daily[universe].fillna(0).values
            daily_resid = daily_vals - etf_d @ B_etf.T
            return np.hstack([etf_d, daily_resid @ pca_loadings])

        etf_weekly_full = self._etf_weekly
        window_end = train_weekly.index[-1]

        def realized_factor_fn(r_next: pd.Series) -> np.ndarray:
            """Next week's factor returns: observed ETFs, then the residual PCA.

            The ETF block is *observable*, so its realized factor returns are
            not estimated at all: they are the ETF returns of the week after the
            window, read off the same panel stage 1 regressed on. That half is
            exact. The residual block is the orthonormal projection of what the
            ETF block leaves, ``(r - B_etf f_etf) @ L``, which is exact in the
            same sense the PCA model's is — L's columns are orthonormal — but
            only given ``f_etf``, and it holds ``B_etf`` at the window-end
            estimate rather than re-running stage 1 on a window that includes
            the week being scored.

            The fallback, when the next week's ETF returns are missing (the last
            week of the panel, or a gap in the ETF history), is the
            least-squares projection of ``r_next`` on ``B_etf``. That one is an
            approximation: ``B_etf``'s columns are neither orthonormal nor
            uncorrelated, so the fitted ``f_etf`` is the cross-sectional
            regression's answer rather than the ETFs' own.
            """
            r = np.nan_to_num(r_next.to_numpy(dtype=float))
            f_etf = None
            future = etf_weekly_full.loc[etf_weekly_full.index > window_end, etf_names]
            if len(future) and future.iloc[0].notna().all():
                f_etf = future.iloc[0].to_numpy(dtype=float)
            if f_etf is None:
                f_etf = np.linalg.solve(B_etf.T @ B_etf + 1e-8 * np.eye(K_etf),
                                        B_etf.T @ r)
            return np.concatenate([f_etf, (r - B_etf @ f_etf) @ pca_loadings])

        return FactorFit(
            factor_returns=factor_returns, loadings=loadings, residuals=final_residuals,
            K_primary=K_total, names=list(factor_returns.columns),
            universe=universe,
            blocks=[(slice(0, K_etf), False), (slice(K_etf, K_total), True)],
            daily_factor_fn=daily_factor_fn, realized_factor_fn=realized_factor_fn,
        )


# ---------------------------------------------------------------------------
# PCA + Kalman-filtered loadings, with the factor returns re-estimated on them
# ---------------------------------------------------------------------------

@register_factor_model("pca_kalman")
class KalmanPCAFactorModel(FactorModel):
    """PCA factors whose loadings are Kalman-filtered *and* whose factor returns
    are re-estimated on the filtered loadings, so one model defines all of Sigma.

    Three steps on each window:

    1. PCA (``PCAFactorModel``, honouring ``n_factors``, ``jse_*``,
       ``half_life``) gives loadings L and factor returns f^PCA.
    2. The per-asset exposure Kalman (``exposures.run_kalman_filter``) filters
       ``r_it = b_it' f^PCA_t`` with a random-walk / AR(1) state, giving a path
       of loadings B_t (T, N, K). Its observation noise is the weekly variance
       of the PCA residuals, the panel ``SampleIdioVar`` builds — D itself does
       not exist yet at factor-model time.
    3. The factor returns are re-estimated cross-sectionally on those filtered
       loadings, one least-squares fit per week, and the residuals are what that
       fit leaves:

           f_t = (B_t' B_t + 1e-8 I)^{-1} B_t' r_t,    e_t = r_t - B_t f_t

    The fit reports ``loadings = B_T`` (the last filtered exposure), the
    re-estimated f, and those residuals. Every part of

        Sigma = B_T F B_T' + diag(D)

    then comes from the same model of returns: F is the covariance of factor
    returns defined against B, and D the variance of residuals defined against
    B. The ``pca`` model with ``exposure: kalman`` does not have that property —
    its factor block uses B while F and D are defined against L, and the two
    differ by about 49% in norm on real windows, which is why minimum-variance
    portfolios built on it under-forecast their own risk roughly twofold.

    Pair it with ``exposure: { method: raw }`` — the ``pca_kalman_consistent``
    preset does — so the exposure step passes B_T and its path straight through.
    """

    def __init__(self, n_factors: int = 10, jse_pc1: bool = False,
                 shrink_all_pcs: bool = False, half_life: Optional[int] = None,
                 q_scale: float = 1e-4, a_diag: float = 1.0):
        self._pca = PCAFactorModel(n_factors=n_factors, jse_pc1=jse_pc1,
                                   shrink_all_pcs=shrink_all_pcs, half_life=half_life)
        self.q_scale = q_scale
        self.a_diag = a_diag

    @property
    def n_factors(self) -> int:
        return self._pca.n_factors

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        # Local import: exposures.py imports FactorFit from this module.
        from .exposures import run_kalman_filter

        pca_fit = self._pca.fit(train_weekly)
        universe = list(train_weekly.columns)
        K = pca_fit.K

        # Observation noise: the weekly variance of the PCA residuals, constant
        # over the window (what SampleIdioVar's panel is). The filter floors it.
        resid_var = np.var(np.asarray(pca_fit.residuals), axis=0, ddof=1)
        obs_var = pd.DataFrame(
            np.broadcast_to(resid_var, (len(train_weekly), len(universe))),
            index=train_weekly.index, columns=universe,
        )
        exposures, _ = run_kalman_filter(
            train_weekly, pca_fit.factor_returns, universe, garch_weekly=obs_var,
            n_factors=K, q_scale=self.q_scale, a_diag=self.a_diag,
        )

        R = train_weekly.fillna(0).values                    # (T, N)
        ridge = 1e-8 * np.eye(K)
        factor_returns = np.empty((len(R), K))
        for t in range(len(R)):
            B = exposures[t]
            factor_returns[t] = np.linalg.solve(B.T @ B + ridge, B.T @ R[t])
        residuals = R - np.einsum("tnk,tk->tn", exposures, factor_returns)

        B_T = exposures[-1]                                  # (N, K)
        # The daily factor returns are a cross-sectional regression on B_T, not
        # a projection through it: B_T's columns are not orthonormal, so
        # daily @ B_T would not invert the factor model the way it does for PCA.
        daily_pinv = np.linalg.solve(B_T.T @ B_T + ridge, B_T.T)   # (K, N)

        def daily_factor_fn(train_daily: pd.DataFrame) -> np.ndarray:
            return train_daily[universe].fillna(0).values @ daily_pinv.T

        def realized_factor_fn(r_next: pd.Series) -> np.ndarray:
            """The same cross-sectional regression on B_T, for one week.

            The weekly twin of ``daily_factor_fn``, and the same argument: the
            window's own factor returns are ``(B_t' B_t)^{-1} B_t' r_t`` week by
            week, so the week after the window is that solve at ``B_T``. A
            missing return is the filled 0 the fit gives it.
            """
            return daily_pinv @ np.nan_to_num(r_next.to_numpy(dtype=float))

        names = list(pca_fit.factor_returns.columns)
        return FactorFit(
            factor_returns=pd.DataFrame(factor_returns, index=train_weekly.index,
                                        columns=names),
            loadings=B_T, residuals=residuals, K_primary=K, names=names,
            universe=universe, daily_factor_fn=daily_factor_fn,
            realized_factor_fn=realized_factor_fn, exposure_path=exposures,
        )


# ---------------------------------------------------------------------------
# Characteristic ("small Barra") factors + PCA on the residuals
# ---------------------------------------------------------------------------

def _series_digest(series: pd.Series) -> str:
    """Short, process-stable hash of a float Series — its values and its dates.

    The panel cache is keyed on everything a panel depends on. ``rate_beta``
    depends on a macro series, which a re-download can revise; this is how that
    revision reaches the key. ``hash()`` is salted per process and would not.
    """
    values = np.ascontiguousarray(series.to_numpy(dtype=float))
    index = np.ascontiguousarray(series.index.view("int64"))
    digest = hashlib.sha1(values.tobytes())
    digest.update(index.tobytes())
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Debiasing a sample eigenvalue (factor_model.pca_variance: "debiased")
# ---------------------------------------------------------------------------

# The fraction of a direction's in-sample excess variance that
# ``spiked_oos_variance`` never shrinks below. Measured, not derived — see the
# "floor below the transition" paragraph there for what it is a measurement of
# and why the asymptotics leave room for one.
SUBTHRESHOLD_EXCESS_FLOOR = 0.30


def direction_noise(loadings: np.ndarray, residual_var: np.ndarray) -> np.ndarray:
    """``sigma^2`` *along each factor direction* — ``sum_i L_ik^2 var(u_i)``.

    Marchenko-Pastur and the spiked-covariance results below are statements
    about a panel whose noise is homoskedastic: every column the same variance
    ``sigma^2``. A panel of stock residuals is nothing of the sort — the
    per-name residual variances span two orders of magnitude — and one flat
    ``sigma^2 = mean var(u_i)`` is the wrong unit for a leading eigenvector,
    which loads on the *high*-variance names precisely because that is where
    the variance is. Measured on the real windows, a flat ``sigma^2`` puts the
    leading residual eigenvalue at 91 noise units, where the direction's own
    noise level puts it at 17; the first reads as an overwhelming signal and
    barely shrinks at all (0.92), the second as a solid but noisy one (0.56),
    and what the next week actually delivers is 0.58 of the sample eigenvalue.

    The direction's own noise level is the honest local unit: the variance the
    model's *diagonal* already claims along ``L_k``, which for an orthonormal
    ``L_k`` is the quadratic form ``L_k' diag(var(u)) L_k``. ``var(u_i)`` is
    the window's leftover after the k directions were projected out, so it is
    the estimator's own answer to "what is name i's noise", and using it keeps
    the correction inside the model rather than importing a second one.
    """
    L = np.asarray(loadings, dtype=float)
    return (L ** 2 * np.asarray(residual_var, dtype=float)[:, None]).sum(axis=0)


def spiked_oos_variance(lam, sigma2, gamma: float,
                        excess_floor: float = SUBTHRESHOLD_EXCESS_FLOOR
                        ) -> np.ndarray:
    """Variance a *sample* eigenvector direction carries out of sample.

    The sample eigenvalue of a leading direction is not an estimate of anything
    a forecast wants: it is the variance of the panel along the direction
    chosen to maximise it, so it is biased up twice over — the population spike
    is smaller than the sample eigenvalue, *and* the sample eigenvector is not
    the population one, so even that smaller spike is only partly captured.
    Both effects have a closed form in the spiked-covariance model
    (Baik-Ben Arous-Peche; see docs/sources.md).

    Write ``s = lambda / sigma^2`` for the sample eigenvalue in units of the
    direction's own noise level (``direction_noise``) and ``gamma = N / df``.
    A population eigenvalue ``ell`` in the same units, above the phase
    transition ``ell > 1 + sqrt(gamma)``, shows up at

        s  =  ell (1 + gamma / (ell - 1))                                 (1)

    which inverts to
    ``ell = [(s + 1 - gamma) + sqrt((s + 1 - gamma)^2 - 4 s)] / 2``, and the
    squared overlap of the sample eigenvector ``v_hat`` with the population one
    is

        cos^2 = (1 - gamma / (ell - 1)^2) / (1 + gamma / (ell - 1)).       (2)

    What the factor covariance is a forecast *of* is next week's
    ``var(e v_hat) = v_hat' Sigma v_hat``, and under ``Sigma = sigma^2 (I +
    (ell - 1) v v')`` that is

        sigma^2 (1 + (ell - 1) cos^2)                                      (3)

    — the noise the direction carries whatever happens, plus the part of the
    spike the *estimated* direction actually points at. (3) is what is
    returned. It is not ``sigma^2 ell``, the population eigenvalue: that would
    be the right answer only if ``v_hat`` were the population eigenvector,
    which at ``gamma`` around 4 it is emphatically not (``cos^2`` runs 0.7 down
    to 0 over the five kept directions on the real panel).

    Below the transition ``s <= (1 + sqrt(gamma))^2`` the discriminant in (1)
    vanishes: no population spike is distinguishable from noise at this
    ``N/df``, ``cos^2`` is 0, and the direction is worth ``sigma^2``. The two
    branches meet exactly there, so the correction is continuous in ``lambda``.

    **The floor below the transition** (``excess_floor``). (3) is also what
    Donoho-Gavish-Johnstone (2018) call the optimal shrinker for Frobenius loss
    on ``Sigma`` in this model — their ``eta = 1 + (ell - 1) cos^2`` in noise
    units is (3) term for term — so moving to the DGJ shrinkers changes
    nothing here and, in particular, does not rescue a sub-threshold
    direction: every loss they treat sends ``cos^2`` to 0 below the
    transition, because asymptotically the sample direction there is
    orthogonal to the population one and carries only noise.

    The pipeline's residual panel says otherwise. Measured on the champion
    walk-forward, the five kept residual-PCA directions realise the week after
    each window 0.60 / 0.29 / 0.44 / 0.39 / 0.30 of their sample eigenvalue,
    while (3) gives them 0.53 / 0.33 / 0.24 / 0.22 / 0.18 — right at k = 1 and
    k = 2, which are detectable, and roughly 1.6x too small at k = 3, 4, 5,
    which are not and collapse to ``sigma^2``. Written as the fraction of the
    *in-sample excess* each direction keeps,

        rho   = (oos variance - sigma^2) / (lambda - sigma^2),               (4)

    which is ``(ell - 1) cos^2 / (s - 1)`` above the transition and exactly 0
    below it, the measurement is 0.57 / 0.23 / 0.38 / 0.32 / 0.21 — a median of
    0.31 with no sign of the cliff the asymptotics put between k = 2 and k = 3.
    So the correction is floored at that fraction:

        lambda' = sigma^2 + max(rho, excess_floor) (lambda - sigma^2).        (5)

    ``excess_floor`` is the one measured number in this estimator rather than a
    derived one, and it is here precisely because the asymptotics have nothing
    to say where it binds: at ``gamma`` around 4 the phase transition sits at
    ``(1 + sqrt(gamma))^2`` around 9 noise units, and a direction carrying real
    but sub-detectable residual structure is indistinguishable from one
    carrying none. Above the transition (4) is already above the floor for the
    directions that matter, so the floor changes those not at all: it is a
    floor on the sub-threshold branch in everything but name.
    ``excess_floor = 0.0`` recovers the pure BBP / DGJ estimator.

    ``sigma2`` is a scalar or one value per direction; the result is capped at
    ``lambda``, so the correction never *raises* a variance. The cap can only
    bind at ``gamma < 1`` — more observations than names, where (3) exceeds the
    sample eigenvalue by ``sigma^2 (1 - gamma)`` — which is not the regime this
    is for.
    """
    lam = np.asarray(lam, dtype=float)
    sigma2 = np.broadcast_to(np.asarray(sigma2, dtype=float), lam.shape)
    out = np.array(lam, dtype=float, copy=True)
    usable = (sigma2 > 0) & np.isfinite(sigma2) & np.isfinite(lam)
    if not usable.any():
        return out
    s = np.where(usable, lam / np.where(usable, sigma2, 1.0), 0.0)
    detectable = usable & (s > (1.0 + np.sqrt(gamma)) ** 2)
    disc = np.maximum((s + 1.0 - gamma) ** 2 - 4.0 * s, 0.0)
    ell = ((s + 1.0 - gamma) + np.sqrt(disc)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = gamma / (ell - 1.0)
        cos2 = (1.0 - spread / (ell - 1.0)) / (1.0 + spread)
    cos2 = np.clip(np.nan_to_num(cos2, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    oracle = np.where(detectable, sigma2 * (1.0 + (ell - 1.0) * cos2), sigma2)
    # (5): the floor is on the *excess* over the direction's own noise level,
    # not on the variance, so a direction whose sample eigenvalue is already at
    # or below that level is left alone rather than raised to meet a floor.
    excess = np.maximum(lam - sigma2, 0.0)
    retained = np.where(excess > 0, (oracle - sigma2) / np.where(excess > 0, excess, 1.0), 0.0)
    out[usable] = (sigma2 + np.maximum(retained, excess_floor) * excess)[usable]
    return np.minimum(out, lam)


@register_factor_model("characteristic")
class CharacteristicFactorModel(FactorModel):
    """Characteristic factors + PCA on what they leave: an FWL hybrid.

        Sigma = X F_char X' + L F_pca L' + diag(D)

    Stage 1 is a *known-exposure* model. The exposures X_t are built from
    observable characteristics (market, GICS sector dummies, the beta /
    momentum / reversal / volatility styles, and optionally a GICS sub-industry
    dummy block and a ``rate_beta`` style -- see
    ``pipeline/estimation/characteristics.py`` for every formula), and the
    factor returns are what a weighted cross-sectional regression of that
    week's returns on them gives:

        r_t = X_t f_t + e_t,   weights w_i = 1 / sigma_i,

    with ``sigma_i`` the stock's trailing 26-week volatility (floored) -- the
    usual weighting, which stops the noisiest names from setting the factor
    returns. The regression is identified by ``sum_s n_s f_s = 0`` over the
    sector factors, and -- with the sub-industry block on -- by one such
    restriction per sector over its sub-industries
    (``characteristic_panel.restriction_matrix``).

    **Exposure timing** (``exposure_timing``, default ``lagged`` since
    2026-09-21). Which week's exposures the weekly regression reads, and the
    one place this model used to have a look-ahead in it. ``lagged`` is
    standard practice (Barra USE4): ``r_t`` on ``X_{t-1}``, the previous
    weekly date's exposures *and* weights, on the names that have both a
    return at t and an exposure row at t-1. It is built by pairing two
    per-date panels (``characteristic_panel.lagged_panel``), so it recomputes
    no exposure and invalidates no cached panel.

    ``contemporaneous`` is what the model did before that date, and regresses
    ``r_t`` on ``X_t``: ``reversal`` at t is the cumulative return of weeks
    t-3..t, so the response sits inside its own regressor, and ``volatility``,
    ``beta`` and ``rate_beta`` each contain week t as one of their 26 or 52
    observations. What that does, measured over 663 weeks of the real panel:
    ``reversal``'s "factor return" is +1.44% a week with a t of 56 and its own
    AR(1) is +0.25, the cross-sectional R^2 is 0.60 against 0.44, and the
    residual panel E — which the stage-2 PCA and every residual diagnostic run
    on — is 32% smaller than the same regression run honestly, which is a
    ``D`` understated by a factor of 1.47. It stays reachable so that the
    comparison specs scored before the flip still reproduce.

    What does *not* move is the forecast. ``loadings`` is ``X_T`` in every
    timing, because X_T is known at T and the object being forecast is week
    T+1; ``realize_factor_returns`` regresses ``r_{T+1}`` on X_T for the same
    reason, which under ``lagged`` is precisely the model's own convention
    one step forward. ``exposure_path[t]`` records what the *regression* at t
    used, which is X_{t-1} under ``lagged`` — so under that timing
    ``exposure_path[-1]`` and ``loadings`` are one week apart, deliberately:
    the first is what the factor returns are coefficients of, the second is
    what the covariance is applied to. (``RawExposures`` passes the path
    through to the Luenberger observer and to ``AlphaBasis.exposures``, both
    of which pair it with the factor returns of the same week, which is the
    reading that stays correct.)

    **The sub-industry block** (``industries``, on by default since
    2026-09-19) adds one dummy per GICS sub-industry with at least
    ``industry_min_members`` names, nested inside the sectors: a sub-industry
    factor is a deviation from its sector just as a sector factor is a
    deviation from the market. It takes K_char from 18 to 56 on the real
    universe, which is why ``factor_cov.industry_cov`` defaults to giving it
    its own diagonal-only block of F rather than estimating a 56 x 56
    covariance from 104 weeks (see ``_blocks``). A sub-industry too small at a
    date has its names pooled into their sector for that date, exactly as an
    empty sector column is dropped. It carries the sector block's survivorship
    caveat in a sharper form -- ``constituents`` is today's classification --
    which is documented in ``characteristics.py``, in ``FactorModelSpec`` and
    in the README. ``industries: false`` restores the pre-2026-09-19 columns.

    **None of stage 1 depends on the training window**, so none of it is done
    here: ``characteristic_panel.compute_panel`` builds X_t, f_t, e_t and that
    week's daily regressions once per *date*, on the full cross-section at that
    date, and ``fit`` stacks the cached pieces into a window. What that buys and
    what it changes:

    * A week of history used to be rebuilt once per rebalance that saw it --
      about fifty times over a run -- and now once, so the model costs roughly
      what the PCA one does.
    * The factor returns are estimated on every index member at that date with a
      return that week (~500), not on the window's active sub-universe (~460):
      a bigger cross-section, and one number per date rather than one per
      (date, window) pair.
    * A name the window holds but that date's cross-section does not gets an
      all-zero exposure row and a zero residual. Its return
      in ``train_weekly`` is a filled 0 for the same reason, so the residual is
      right; ``meta["n_absent"]`` counts the entries.

    The panels are memoised in the shared fit cache (``prepare``'s ``cache``,
    one entry per date under ``<output>/cache/characteristic``) and in a dict
    on the model, which is what makes a run with no disk cache still compute
    each date once.

    Stage 2 is PCA on the residual panel E (T, N): the top ``n_factors``
    eigenvectors L of its covariance, residual factor returns ``E L``, and the
    final residuals ``E - (E L) L'``. ``n_factors = 0`` skips it, leaving the
    characteristic block alone.

    The fit reports ``loadings = [X_T | L]``, ``factor_returns = [f | E L]`` and
    ``K_primary = K_char + k``, with ``blocks`` saying that the halves are
    uncorrelated and that the PCA half is diagonal -- so every ``factor_cov``
    method keeps ``F = blockdiag(F_char, diag(F_pca))``, or
    ``blockdiag(F_named, diag(F_ind), diag(F_pca))`` with the sub-industry
    block on. ``block_labels`` names them, which is how the VIX estimator knows
    which exponent the sub-industries take (``gamma_industry``, and
    ``gamma_named`` while that is unset). It also reports
    ``factor_live``, the (T, K) mask of which weeks each column existed in: a
    dummy column with nobody in it at a date has a factor return of exactly 0
    there, and a diagonal-only block's variances are estimated on the live
    weeks rather than on the padded series (``factor_cov.apply_live_weeks``).
    Unlike PCA, the
    exposures here are *not* orthonormal and they change from week to week, so:

    * The daily factor returns are **not** ``daily @ loadings``. That projection
      inverts a factor model only when the loadings are orthonormal; here the
      characteristic block is neither orthonormal nor constant. ``daily_factor_fn``
      instead reads each day's factor returns off the panel of the week it falls
      in -- the same constrained weighted regression, run on that day with X
      held fixed within the week -- and projects the daily residuals onto L for
      the PCA block.
    * The *realized* factor return of a week is not ``r @ loadings`` either, and
      for the same reason -- the market column is all ones, so that projection
      would be the sum of several hundred stock returns while F's first entry is
      the variance of one regression coefficient. ``realize_factor_returns``
      re-runs the same constrained regression on that week's returns with X_T
      held fixed, which is what the risk diagnostics score F against.
    * ``GarchIdioVar`` forms its daily residuals as
      ``daily - daily_factor_returns @ loadings.T``, i.e. against ``X_T`` rather
      than against each day's own week. That is an approximation -- the sector
      and market columns are constant and the standardized styles drift slowly,
      so the two differ only in the style columns -- and it is the one place in
      the pipeline where this model's exposures are treated as static.

    **The residual PCA block's variance** (``pca_variance``, 2026-09-20). By
    default ``F_pca`` is the sample variance of ``g = E L`` over the same
    window ``L`` was fitted on, which is the top-k eigenvalues of ``E'E/T``.
    Those overstate what the block is worth out of sample, badly and
    measurably: on the champion walk-forward the week after each window
    realises 0.43 of the in-sample eigenvalue (0.58 at k = 1, 0.36 by k = 5),
    and the deployed books' residual-PCA bias statistic sits at 0.42 where a
    calibrated block would give 1. There is no spectral gap in the residual
    spectrum for the choice of k to sit in — eigenvalue 5 is 0.029 of the
    residual trace and eigenvalue 6 is 0.027 — so the kept directions are
    largely estimation noise, and a sample eigenvalue is the variance along
    the direction *chosen* to maximise it.

    ``pca_variance: debiased`` replaces them with ``spiked_oos_variance``, the
    spiked-covariance (BBP) estimate of what a sample eigenvector direction
    carries out of sample, and hands the difference back to ``D`` so that each
    name's total residual variance is unchanged (see ``_debias``). ``sample``
    is the default and leaves every number exactly where it was.

    **The fundamental styles and the SIC sector fallback** (2026-09-20, both
    off by default). ``styles`` may name ``size`` (log market cap) and ``value``
    (book-to-market), which read the SEC EDGAR slice ``data["fundamentals"]``
    joined to each weekly date by *filing* date; ``prepare`` resolves the two
    panels once and raises a sentence about the spec if the parquet has never
    been pulled. ``sector_fallback: "sic"`` gives the ~150 names in the
    ``Unknown`` sector dummy the sector their SEC filer classification maps to,
    which is a partial, coarse answer to the point-in-time classification
    caveat above -- partial because SIC is about the filer and has no GICS
    sub-industry granularity, so a resolved name gets a sector and no
    sub-industry. Both are priced in ``specs/fundamentals_compare.yaml``.

    Parameters: ``n_factors`` is the number of *residual PCA* factors k (0 is
    allowed, and is the other end of the same question ``pca_variance`` asks —
    the block's variance shrunk all the way to nothing, rather than partway);
    ``pca_variance`` is ``"sample"`` or ``"debiased"`` above;
    ``jse_pc1`` and ``shrink_all_pcs`` apply James-Stein eigenvector
    shrinkage to that PCA block only, with the noise variance read off the
    *full* residual spectrum rather than the k kept eigenvalues (see ``fit``);
    ``beta_shrink`` is how far the raw 52-week beta is shrunk toward 1
    (0.5 = halfway); ``styles`` selects the style columns and is always
    reordered to ``characteristics.STYLE_ORDER``, because each style is
    orthogonalized against its predecessors -- ``None`` is
    ``characteristics.DEFAULT_STYLES``, all five of them, ``rate_beta``
    included; ``industries`` and ``industry_min_members`` configure the
    sub-industry block above, ``industry_cov`` its block of F (it reaches
    here from ``FactorCovSpec`` -- see ``presets._factor_model``), and
    ``sector_fallback`` is ``"none"`` or ``"sic"`` as above; and
    ``exposure_timing`` is ``"lagged"`` (the default) or
    ``"contemporaneous"`` as above.

    **What a bare ``CharacteristicFactorModel()`` is**, on the real universe:
    K_char = 1 market + 12 sectors + 5 styles + 38 sub-industries = 56, plus
    k = 5 residual PCA factors, so K = 61. The sub-industry count is the only
    part that depends on the data -- it is however many sub-industries have
    ``industry_min_members`` tickers in ``constituents`` -- so it is 0 until
    ``prepare`` has seen that table.
    """

    def __init__(self, n_factors: int = 5, jse_pc1: bool = False,
                 shrink_all_pcs: bool = False, beta_shrink: float = 0.5,
                 styles: Optional[list] = None, industries: bool = True,
                 industry_min_members: int = DEFAULT_INDUSTRY_MIN_MEMBERS,
                 industry_cov: str = "diagonal",
                 pca_variance: str = "sample",
                 sector_fallback: str = "none",
                 exposure_timing: str = LAGGED):
        self._K_pca = int(n_factors)
        self.beta_shrink = beta_shrink
        self.styles = resolve_styles(styles)
        self.industries = bool(industries)
        if exposure_timing not in EXPOSURE_TIMINGS:
            raise ValueError(f"factor_model.exposure_timing must be one of "
                             f"{list(EXPOSURE_TIMINGS)}, got {exposure_timing!r}")
        self.exposure_timing = exposure_timing
        if sector_fallback not in SECTOR_FALLBACKS:
            raise ValueError(f"factor_model.sector_fallback must be one of "
                             f"{list(SECTOR_FALLBACKS)}, got {sector_fallback!r}")
        self.sector_fallback = sector_fallback
        self.industry_min_members = int(industry_min_members)
        if industry_cov not in ("diagonal", "full"):
            raise ValueError(f"industry_cov must be 'diagonal' or 'full', "
                             f"got {industry_cov!r}")
        self.industry_cov = industry_cov
        if pca_variance not in ("sample", "debiased"):
            raise ValueError(f"factor_model.pca_variance must be 'sample' or "
                             f"'debiased', got {pca_variance!r}")
        self.pca_variance = pca_variance
        self._shrink_cfg = {"jse_pc1": jse_pc1, "shrink_all_pcs": shrink_all_pcs,
                            "ledoit_wolf": False}
        self._constituents = None
        self._benchmark_weekly = None
        self._weekly_ret = None
        self._daily_ret = None
        self._hist_constituents = None
        self._max_return = MAX_RETURN
        self._classification_digest = None
        self._rate_changes = None
        self._rate_digest = ""
        self._fundamental_values = None
        self._fundamentals_digest = ""
        self._n_resolved_sectors = 0
        self._n_industries = 0
        self._cache = None
        self._panels = {}
        self._regression_panels = {}
        self._data_digests = {}

    @property
    def n_factors(self) -> int:
        """K = market + the twelve sector columns + styles + industries + residual PCs.

        Exact, and the same at every date: both dummy column sets are fixed
        (``characteristics.SECTOR_COLUMNS`` and ``industry_column_set``), so
        this does not depend on which names a window happens to hold. The
        industry count is only known once ``prepare`` has seen
        ``constituents``; before that it reads as 0, which is what it is when
        the block is off.
        """
        return (1 + len(SECTOR_COLUMNS) + len(self.styles) + self._n_industries
                + self._K_pca)

    def prepare(self, data: dict, cache=None) -> None:
        constituents = data.get("constituents")
        if constituents is None or "sector" not in constituents:
            raise ValueError(
                "The characteristic factor model needs data['constituents'] with a "
                "'sector' column for the sector dummies."
            )
        if self.industries and "industry" not in constituents:
            raise ValueError(
                "The sub-industry block needs an 'industry' column in "
                "data['constituents'] for the dummies, and it is on by "
                "default. Re-run collect_data(), or turn the block off with "
                "covariance.factor_model.industries: false."
            )
        benchmark = data.get("benchmark_weekly_ret")
        if benchmark is None or "SPY" not in getattr(benchmark, "columns", []):
            raise ValueError(
                "The characteristic factor model needs SPY in "
                "data['benchmark_weekly_ret'] for the beta style. Run collect_data(), "
                "or check that benchmark_returns_weekly.parquet exists."
            )
        # The SIC sector fallback is resolved once, here, and everything below
        # this line sees a plain ``constituents`` table: the model hands the
        # amended classification to ``compute_panel`` and the panel layer never
        # learns that a fallback exists. ``apply_sector_fallback`` is a no-op
        # returning the frame itself when the setting is "none", so the default
        # path allocates nothing and the classification digest is unchanged.
        constituents, self._n_resolved_sectors = apply_sector_fallback(
            constituents, data.get("fundamentals"), self.sector_fallback)

        self._constituents = constituents
        self._benchmark_weekly = benchmark["SPY"]
        # The cross-section each date is fitted on starts from the *clean*
        # universe (``data['universe']``, ~672 names) rather than every column
        # of the return panel: the columns the universe filter rejected are the
        # short, illiquid, penny-priced ones the rest of the pipeline never
        # looks at either. Point-in-time membership narrows it further, per
        # date — see ``characteristic_panel``.
        universe = data.get("universe")
        self._weekly_ret = data["weekly_ret"] if universe is None \
            else data["weekly_ret"][universe]
        self._daily_ret = data["daily_ret"]
        self._hist_constituents = data.get("hist_constituents")
        self._max_return = float(data.get("max_weekly_return", MAX_RETURN))
        self._classification_digest = classification_digest(constituents,
                                                            self.industries)
        self._n_industries = 0
        if self.industries:
            labels, _ = industry_column_set(constituents, self.industry_min_members)
            self._n_industries = len(labels)

        # ``rate_beta`` is the one style that needs something other than the
        # return panel and SPY (``characteristics.MACRO_STYLES``), and it is a
        # default, so *this* is the check a run without a macro panel hits. It
        # is resolved here, once, so that failure is a sentence about the spec
        # at setup rather than a KeyError mid-walk-forward -- and so that the
        # per-date panels are handed a plain Series.
        self._rate_changes, self._rate_digest = None, ""
        if "rate_beta" in self.styles:
            macro = data.get("macro")
            if macro is None or getattr(macro, "empty", True) \
                    or RATE_COLUMN not in getattr(macro, "columns", []):
                raise ValueError(
                    f"The 'rate_beta' style needs a '{RATE_COLUMN}' column in "
                    f"data['macro'] (the 10-year Treasury yield), and it is "
                    f"on by default. Run collect_data(), or turn it off with "
                    f"covariance.factor_model.styles: "
                    f"[beta, momentum, reversal, volatility]."
                )
            self._rate_changes = weekly_rate_changes(macro, self._weekly_ret.index)
            self._rate_digest = _series_digest(self._rate_changes)

        # The fundamental styles (``size``, ``value`` and, since 2026-09-24, the
        # six annual ones) get the same treatment for the same reason: they
        # are the only styles that read a file rather than the return
        # panel, so the file is resolved once -- into one (T, N) frame each over the
        # whole weekly index -- and a missing parquet is a sentence about the
        # spec here rather than a KeyError forty windows in. The digest goes
        # into the panel cache key, so a re-pull that actually changed a filing
        # re-computes and one that did not costs nothing.
        self._fundamental_values, self._fundamentals_digest = None, ""
        if any(style in self.styles for style in FUNDAMENTAL_STYLES):
            fundamentals = data.get("fundamentals")
            self._fundamental_values = weekly_fundamental_values(
                fundamentals, data.get("prices"), self._weekly_ret.index,
                styles=[s for s in self.styles if s in FUNDAMENTAL_STYLES])
            self._fundamentals_digest = fundamentals_digest(fundamentals)

        self._cache = cache
        self._panels = {}
        self._regression_panels = {}
        self._data_digests = {}

    # -- per-date panels ----------------------------------------------------

    def panel_key(self, date, tickers=None, timing=CONTEMPORANEOUS) -> tuple:
        """The shared-cache key for this date's panel, this model's settings.

        Public because it is the only way to ask, from outside a run, *which*
        cache entries a configuration can still reach —
        ``scripts/cache_health.py`` rebuilds the champion calendar's keys with
        it to tell live entries from orphans. Everything it needs was resolved
        in ``prepare``.

        ``timing`` defaults to ``contemporaneous``, which is the key of the
        *exposure* panel at ``date`` — the entry every timing is built from,
        and the only kind of entry that existed before 2026-09-21. Asked for a
        lagged timing it returns the key of the derived panel instead, whose
        return digest covers both dates because that is what the panel is a
        function of: the exposures at t-1 and the returns at t.
        """
        if tickers is None:
            tickers = valid_cross_section(self._weekly_ret, date,
                                          self._hist_constituents)
        returns = panel_data_digest(date, self._weekly_ret, self._daily_ret,
                                    self._benchmark_weekly, tickers)
        if timing != CONTEMPORANEOUS:
            previous = self._previous_date(date)
            if previous is None:
                raise ValueError(
                    f"{date} is the first weekly date of the panel, so there "
                    f"is no {timing!r} panel at it to key — the regression "
                    f"there falls back to the contemporaneous one (see "
                    f"``_panel``).")
            returns = pair_digest(returns, self._data_digest(previous))
        return panel_cache_key(
            date, tickers, self.styles, self.beta_shrink, self._max_return,
            self._classification_digest, self.industries,
            self.industry_min_members, self._rate_digest,
            self._fundamentals_digest, returns, timing,
        )

    def _data_digest(self, date) -> str:
        """``panel_data_digest`` at ``date``, on that date's own cross-section.

        Memoised, because a lagged key needs the digest of the date *before*
        it as well as its own, and consecutive dates ask for the same one
        twice. The slicing is the expensive half, not the hash (see
        ``panel_data_digest``), so the dict is worth its size: one short string
        per date of the history.
        """
        if date not in self._data_digests:
            tickers = valid_cross_section(self._weekly_ret, date,
                                          self._hist_constituents)
            self._data_digests[date] = panel_data_digest(
                date, self._weekly_ret, self._daily_ret,
                self._benchmark_weekly, tickers)
        return self._data_digests[date]

    def _previous_date(self, date):
        """The weekly date before ``date``, or None at the start of the panel."""
        loc = self._weekly_ret.index.get_loc(date)
        return self._weekly_ret.index[loc - 1] if loc > 0 else None

    def _exposure_panel(self, date):
        """The contemporaneous panel at ``date``: memo, then shared cache, then computed.

        Always the exposures *at* ``date`` regressed on that week's returns,
        whatever ``exposure_timing`` is, because it is both the panel the
        default timing uses and the ingredient the other two are built from
        (``characteristic_panel.lagged_panel``) — and it is what the forecast
        needs at the window end in every timing (``fit``).
        """
        if date in self._panels:
            return self._panels[date]

        tickers = valid_cross_section(self._weekly_ret, date, self._hist_constituents)
        key = self.panel_key(date, tickers)
        panel = self._cache.get(key) if self._cache is not None else None
        if panel is None:
            panel = compute_panel(
                date, self._weekly_ret, self._daily_ret, self._benchmark_weekly,
                self._constituents, self._hist_constituents, styles=self.styles,
                beta_shrink=self.beta_shrink, max_return=self._max_return,
                industries=self.industries,
                industry_min_members=self.industry_min_members,
                rate_changes=self._rate_changes,
                fundamental_values=self._fundamental_values,
            )
            if self._cache is not None:
                self._cache[key] = panel
        self._panels[date] = panel
        return panel

    def _panel(self, date):
        """The panel the regression at ``date`` uses, under this model's timing.

        ``contemporaneous`` is ``_exposure_panel`` itself and the same object,
        so the default path is the one it always was. Either lagged timing
        pairs the previous date's exposures with this week's returns, built
        from two contemporaneous panels that the shared cache already has.

        **The first weekly date of the panel has no t-1** and so falls back to
        its contemporaneous panel. It is a real fallback rather than a dropped
        row because ``fit`` is handed a window of dates and must return a
        factor return for each: dropping one would desynchronise the window
        from ``train_weekly``. In a run it never arrives — the styles need
        ``LOOKBACK_WEEKS`` of history behind them, so the first date any
        window can contain is a year and a bit into the return panel — and it
        exists for the tests and for a caller that hands the model a panel
        starting exactly where its window does.
        """
        if self.exposure_timing == CONTEMPORANEOUS:
            return self._exposure_panel(date)
        if date in self._regression_panels:
            return self._regression_panels[date]

        previous = self._previous_date(date)
        if previous is None:
            panel = self._exposure_panel(date)
        else:
            key = self.panel_key(date, timing=self.exposure_timing)
            panel = self._cache.get(key) if self._cache is not None else None
            if panel is None:
                panel = lagged_panel(
                    date, self._exposure_panel(previous),
                    self._exposure_panel(date), self._weekly_ret,
                    self._daily_ret, self._max_return,
                )
                if self._cache is not None:
                    self._cache[key] = panel
        self._regression_panels[date] = panel
        return panel

    def _window_panels(self, dates) -> list:
        """The window's panels, each date computed or loaded at most once.

        Both dicts are pruned to the window first. The walk-forward only ever
        moves forward, so a date that has left the window never comes back, and
        pruning keeps what the model holds one window wide (~13 MB) instead of
        growing to the whole history. Fitting an *earlier* window than the last
        one is therefore correct but not free -- it recomputes.

        Under a lagged timing the contemporaneous panel of the date *before*
        the window is held too, since the window's first regression reads it;
        it is pruned on the next window like any other.
        """
        wanted = set(dates)
        if self.exposure_timing != CONTEMPORANEOUS and len(dates):
            wanted.add(self._previous_date(dates[0]))
        self._panels = {d: p for d, p in self._panels.items() if d in wanted}
        self._regression_panels = {d: p for d, p in self._regression_panels.items()
                                   if d in wanted}
        return [self._panel(d) for d in dates]

    # -- the window ---------------------------------------------------------

    def _blocks(self, layout, k: int):
        """``(blocks, labels)`` — the block structure of F for this fit.

        Two blocks without the sub-industry block (``industries: false``): the
        named characteristic factors (market, sectors, styles) full, and the
        residual PCA factors diagonal because they are orthonormal directions
        of a covariance and uncorrelated by construction.

        With the sub-industry block on — the default since 2026-09-19 —
        ``industry_cov`` decides between two blocks and three:

        * ``"diagonal"`` (the default) makes the industries a **third block,
          diagonal-only**: each sub-industry factor keeps its own variance,
          and every covariance — with the market, with the sectors, with the
          styles, with the residual PCs, and with each other — is zero. This is
          not cosmetic. F is estimated on T = 104 weekly observations; the
          named block alone is 18 x 18, and the industries take it to 56 x 56,
          where the sample covariance has more parameters than data and its
          off-diagonal entries are mostly estimation noise that the optimizer
          is free to arbitrage. A sub-industry factor is by construction a
          *deviation* from its sector (the sum-to-zero restriction in
          ``characteristic_panel``), so "uncorrelated with the level it is a
          deviation from" is also the natural prior, not merely the convenient
          one.
        * ``"full"`` puts the industries in the named block and estimates the
          whole 56 x 56, which is the honest comparison the choice was made
          against on 2026-09-19 rather than assumed: it left ``Factor Bias
          Max`` at 21.6 where the diagonal block gives 2.0, so ``diagonal``
          stayed the default.

        The industry block is **labelled** rather than merely positioned, and
        its label is its own: it is a *named* block as far as the VIX exponent
        goes (``factor_cov.VixScaledFactorCov`` gives it ``gamma_named``, since
        a sub-industry factor is an observable-exposure factor like a sector
        one), while its *covariance* is restricted. Those are two different
        statements and the label keeps them apart.
        """
        K_named = layout.named.stop
        K_char = layout.K
        blocks = [(slice(0, K_named), False)]
        labels = ["named"]
        if layout.n_industries and self.industry_cov == "diagonal":
            blocks.append((slice(K_named, K_char), True))
            labels.append("industry")
        else:
            # No industries, or "full": one block over every named column.
            blocks = [(slice(0, K_char), False)]
        if k > 0:
            blocks.append((slice(K_char, K_char + k), True))
            labels.append("pca")
        return blocks, labels

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        universe = list(train_weekly.columns)
        dates = train_weekly.index
        T, N = train_weekly.shape

        panels = self._window_panels(dates)
        char_names = list(panels[-1].f.index)
        K_char = len(char_names)

        # The exposures the *forecast* is made on: always the window end's own,
        # X_T, whatever timing the regressions used. They are known at T and
        # the object being forecast is week T+1, so under ``lagged`` — whose
        # convention is r_t on X_{t-1} — this is that same convention applied
        # one step forward, not an exception to it. Under ``contemporaneous``
        # it is ``panels[-1]`` and the same object, so nothing moves.
        forecast = self._exposure_panel(dates[-1])

        f_char = np.array([p.f.to_numpy() for p in panels])              # (T, K_char)
        X = np.stack([p.X.reindex(universe).fillna(0.0).to_numpy()
                      for p in panels])                                  # (T, N, K_char)
        X_T = forecast.X.reindex(universe).fillna(0.0).to_numpy()        # (N, K_char)
        E = np.array([p.e.reindex(universe).to_numpy() for p in panels])  # (T, N), NaN = absent
        n_absent = int(np.isnan(E).sum())
        E = np.nan_to_num(E)

        # Residual PCA: k factors orthogonal to the characteristic block by
        # construction, because they are fitted on what it left over.
        k = max(min(self._K_pca, min(T, N) - 1), 0)
        jse = {}
        if k > 0:
            # The decomposition is *full* (all min(T, N) components) even though
            # only k are kept: the JSE noise variance of the leading eigenvector
            # is a statement about the whole spectrum (every gap
            # ``lam_0 - lam_j`` enters ``eigenvector_noise_variance``), so
            # handing ``shrink_eigenvectors`` only the top k eigenvalues would
            # understate the noise by orders of magnitude and make ``jse_pc1``
            # a near no-op here. The full decomposition is min(T, N) long, and
            # with T < N (T = 104 weeks against ~450 names in the backtest)
            # that is the whole nonzero spectrum bar the one rank the centering
            # costs — the other N - T directions of the residual covariance are
            # exactly empty, so they contribute nothing to drop.
            pca = PCA()
            pca.fit(E - E.mean(axis=0))
            L, coeffs = shrink_eigenvectors(pca.components_[:k],
                                            pca.explained_variance_, T,
                                            cfg=self._shrink_cfg, verbose=False)
            jse = jse_meta(self._shrink_cfg, L, coeffs)
            L = L.T                                        # (N, k)
            f_pca = E @ L                                  # (T, k)
            residuals = E - f_pca @ L.T
            pca_debias = self._debias(L, f_pca, residuals, E, K_char)
            loadings = np.hstack([X_T, L])
            factor_values = np.hstack([f_char, f_pca])
            names = char_names + [f"ResidPC{i+1}" for i in range(k)]
        else:
            L = np.zeros((N, 0))
            residuals = E
            loadings = X_T
            factor_values = f_char
            names = char_names
            pca_debias = {}
        blocks, block_labels = self._blocks(panels[-1].layout, k)

        # Which weeks each column existed in. A dummy column with nobody in it
        # at a date -- an empty sector, a sub-industry below
        # ``industry_min_members`` -- is all-zero there and its factor return
        # is a structural 0 rather than a week in which the factor happened not
        # to move; see ``DatePanel.live``. The residual PCA columns are fitted
        # on the whole window and are live in all of it by construction.
        factor_live = np.array([p.live for p in panels])              # (T, K_char)
        # Which columns the *forecast* has, which is the window-end exposure
        # panel's own answer rather than the last regression's. The two differ
        # only under a lagged timing, and then only for a dummy column that
        # crossed its member threshold between the two weeks; ``None`` under
        # the default timing leaves ``live_now`` exactly as it was.
        live_now = None if forecast is panels[-1] else np.concatenate(
            [forecast.live, np.ones(k, dtype=bool)])
        if k > 0:
            factor_live = np.hstack([factor_live, np.ones((T, k), dtype=bool)])

        # The exposure path B_t = [X_t | L]: X really does move within the
        # window, and ``RawExposures`` passes the path through unchanged.
        exposure_path = np.concatenate(
            [X, np.broadcast_to(L, (T, N, L.shape[1]))], axis=2)

        Y = train_weekly.fillna(0).values                  # (T, N)
        total = float(np.sum(Y ** 2))
        meta = {
            # On the window's own names, so the two stay comparable and
            # ``r2_total`` is what the residual PCA adds to ``r2_char``.
            "r2_char": 1.0 - float(np.sum(E ** 2)) / total if total > 0 else np.nan,
            "r2_total": 1.0 - float(np.sum(residuals ** 2)) / total if total > 0 else np.nan,
            # ...and the R^2 of the per-date regressions themselves, which are
            # fitted on the full cross-section rather than on this window. The
            # *median* over the window's dates: a handful of weeks in the panel
            # have a corrupt price series behind one name (a reused ticker whose
            # prices alternate between two instruments), and the one enormous
            # residual that leaves would set a mean.
            "r2_cross_section": float(np.nanmedian([p.r2 for p in panels])),
            "n_absent": n_absent,
            # How many names the SIC fallback pulled out of the Unknown sector
            # bucket (0 with ``sector_fallback: none``, which is the default).
            "n_sic_sectors": self._n_resolved_sectors,
            **jse,
            **pca_debias.get("meta", {}),
        }

        def daily_factor_fn(train_daily: pd.DataFrame) -> np.ndarray:
            """Each day's factor returns, off the panel of the week it falls in.

            ``daily @ loadings`` is not a valid projection here (see the class
            docstring). The week a day belongs to is the first weekly date at or
            after it, clipped to the window -- the same rule the panels are built
            on -- and the PCA block is that day's residual projected on L.
            """
            week = np.clip(dates.searchsorted(train_daily.index), 0, T - 1)
            f_daily = np.zeros((len(train_daily), K_char))
            pca_block = np.zeros((len(train_daily), k))
            for t in np.unique(week):
                rows = np.flatnonzero(week == t)
                days = train_daily.index[rows]
                panel = panels[t]
                f_daily[rows] = panel.f_daily.reindex(days).fillna(0.0).to_numpy()
                if k > 0:
                    resid = panel.e_daily.reindex(index=days, columns=universe)
                    pca_block[rows] = resid.fillna(0.0).to_numpy() @ L
            return np.hstack([f_daily, pca_block]) if k > 0 else f_daily

        max_return = self._max_return
        in_last_panel = np.isin(universe, forecast.tickers)

        def realized_factor_fn(r_next: pd.Series) -> np.ndarray:
            """Next week's factor returns through the window-end panel.

            The characteristic block is the panel's own constrained weighted
            cross-sectional regression (``cross_section_factor_returns``) run on
            next week's returns with the window-end exposures X_T held fixed —
            the same solve, on the same cross-section, that produced the
            window-end date's own ``f`` and ``f_daily``. It is exact in
            the sense that matters here: it is the number the model itself would
            report for that week, which is what ``diag(F)`` is a forecast of.
            What it is not is the *next* date's factor return, which the model
            would compute on the next date's exposures and its own
            cross-section.

            Under ``exposure_timing: lagged`` this stops being an
            approximation of the model's convention and becomes it: the model
            regresses week t on the exposures of t-1, so week T+1 on X_T is
            exactly what its own next fit would do, bar the one week of
            cross-section drift.

            The residual block is then that week's characteristic residual
            projected onto the orthonormal L, ``(r - X_T f) @ L``, as in the
            fit. A name outside the window-end cross-section contributes no
            residual (it has an all-zero exposure row and a zero residual when
            the window is assembled), and neither does one with no return that
            week.
            """
            f = cross_section_factor_returns(forecast, r_next, max_return)
            if k == 0:
                return f
            r = np.clip(r_next.to_numpy(dtype=float), -max_return, max_return)
            e = np.where(in_last_panel & np.isfinite(r), r - X_T @ f, 0.0)
            return np.concatenate([f, e @ L])

        return FactorFit(
            factor_returns=pd.DataFrame(factor_values, index=dates, columns=names),
            loadings=loadings, residuals=residuals, K_primary=K_char + k,
            names=names, universe=universe, blocks=blocks,
            block_labels=block_labels, factor_live=factor_live,
            factor_live_now=live_now,
            daily_factor_fn=daily_factor_fn, realized_factor_fn=realized_factor_fn,
            exposure_path=exposure_path, meta=meta,
            factor_var_scale=pca_debias.get("factor_var_scale"),
            residual_var_shift=pca_debias.get("residual_var_shift"),
        )

    def _debias(self, L, f_pca, residuals, E, K_char: int) -> dict:
        """The residual PCA block's variance correction, or ``{}`` when off.

        ``pca_variance: "sample"`` (the default) returns an empty dict, the
        ``FactorFit`` reports no ``factor_var_scale`` and no
        ``residual_var_shift``, and ``composite`` takes the code path it had
        before this existed — bit for bit, not merely numerically.

        ``"debiased"`` replaces the block's variances by
        ``spiked_oos_variance``: what each sample eigenvector direction is
        worth *out* of sample, measured in the direction's own noise level
        (``direction_noise``). That is strictly less than the in-sample
        eigenvalue, so the correction only ever takes variance away, and what
        it takes is handed straight back to ``D``:

            scale_k     = lambda'_k / lambda_k                      (<= 1)
            shift_i     = sum_k (1 - scale_k) lambda_k L_ik^2

        **Why hand it back, rather than refit the GARCH on ``e - L g'`` with
        ``g' = sqrt(scale) g`` the shrunk projection.** The criterion is that
        the *total* residual variance of each name comes out unchanged — the
        correction is a claim about how the residual splits between the block
        and the diagonal, not about how much of it there is, and the total is
        the one part of the split the in-sample decomposition already gets
        right (``var(e_i) = var(u_i) + sum_k lambda_k L_ik^2`` exactly). The
        shift above does that by construction: ``D_i + sum_k lambda'_k L_ik^2
        = D_i^old + sum_k lambda_k L_ik^2``. Refitting on the shrunk residual
        does not — it leaves ``(1 - sqrt(scale_k))^2 lambda_k`` in direction k
        against the ``scale_k lambda_k`` the block claims, and those sum to
        ``lambda_k`` only at ``scale_k`` of 0 or 1, undershooting the total by
        ``2 sqrt(scale_k) (1 - sqrt(scale_k)) lambda_k`` everywhere in
        between — 46% of the block's variance at the measured ``scale`` of
        0.36. It is also the more expensive of the two: the GARCH fits are
        keyed on the daily residual panel, so changing that panel means
        refitting every name on every window, where the shift is a vector add
        on a finished ``D``.

        ``gamma = N / df`` counts the names whose residual actually varies: a
        name outside a date's cross-section has an all-zero column, and
        counting those would understate the aspect ratio the correction is a
        function of.
        """
        if self.pca_variance != "debiased":
            return {}
        T = E.shape[0]
        lam = np.var(f_pca, axis=0, ddof=1)
        noise = direction_noise(L, np.var(residuals, axis=0, ddof=1))
        n_eff = int((E.var(axis=0) > 0).sum())
        lam_hat = spiked_oos_variance(lam, noise, n_eff / max(T - 1, 1))
        scale = np.where(lam > 0, lam_hat / np.where(lam > 0, lam, 1.0), 1.0)
        shift = (L ** 2) @ (lam - lam_hat)
        return {
            "factor_var_scale": np.concatenate([np.ones(K_char), scale]),
            "residual_var_shift": shift,
            "meta": {
                # The variance-weighted shrink the block took, which is the one
                # number that says how hard the correction bit this window.
                "pca_var_scale": float(lam_hat.sum() / lam.sum()) if lam.sum() > 0
                                 else np.nan,
                "pca_var_scale_pc1": float(scale[0]) if len(scale) else np.nan,
            },
        }
