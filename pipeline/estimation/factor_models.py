"""
Factor models: turn a window of weekly returns into factor returns + loadings.

    r_t (N,)  ≈  loadings @ f_t + e_t

A ``FactorModel`` knows nothing about time-varying exposures, factor covariance,
or idiosyncratic variance — those are separate components. It only defines the
factor space for the window.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .base import make_registry, project_daily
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
    # Optional custom daily projection (T_d, K); default is daily @ loadings.
    daily_factor_fn: Optional[Callable] = None
    # Optional (T, N, K) path of loadings, for models that estimate one
    # (``pca_kalman``). ``RawExposures`` passes it through as B_t's history.
    exposure_path: Optional[np.ndarray] = None

    @property
    def K(self) -> int:
        return self.factor_returns.shape[1]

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


class FactorModel(ABC):
    def prepare(self, data: dict) -> None:
        """Called once before the walk-forward loop (e.g. to grab ETF returns)."""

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
            scores, components, _ = shrink_and_project(
                ret_demeaned, pca, K, cfg=self._shrink_cfg, verbose=False,
            )
        else:
            scores, components = weighted_pca(
                ret_filled.values, K, self.half_life, cfg=self._shrink_cfg,
            )

        names = [f"PC{i+1}" for i in range(K)]
        factor_returns = pd.DataFrame(scores, index=train_weekly.index, columns=names)
        loadings = components.T                                  # (N, K)
        residuals = ret_filled.values - scores @ components      # (T, N)
        return FactorFit(
            factor_returns=factor_returns, loadings=loadings, residuals=residuals,
            K_primary=K, names=names, universe=list(train_weekly.columns),
        )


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

    components, _ = shrink_eigenvectors(components, eigvals, T, cfg=cfg, verbose=False)
    return centered @ components.T, components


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

    def prepare(self, data: dict) -> None:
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

        return FactorFit(
            factor_returns=factor_returns, loadings=loadings, residuals=final_residuals,
            K_primary=K_total, names=list(factor_returns.columns),
            universe=universe,
            blocks=[(slice(0, K_etf), False), (slice(K_etf, K_total), True)],
            daily_factor_fn=daily_factor_fn,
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

        names = list(pca_fit.factor_returns.columns)
        return FactorFit(
            factor_returns=pd.DataFrame(factor_returns, index=train_weekly.index,
                                        columns=names),
            loadings=B_T, residuals=residuals, K_primary=K, names=names,
            universe=universe, daily_factor_fn=daily_factor_fn,
            exposure_path=exposures,
        )
