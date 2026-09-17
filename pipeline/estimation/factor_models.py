"""
Factor models: turn a window of weekly returns into factor returns + loadings.

    r_t (N,)  ≈  loadings @ f_t + e_t

A ``FactorModel`` knows nothing about time-varying exposures, factor covariance,
or idiosyncratic variance — those are separate components. It only defines the
factor space for the window.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .base import make_registry, project_daily
from .characteristics import ALL_STYLES, BETA_WEEKS, exposure_panel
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
    # Whatever the model wants to report about this window, copied onto
    # ``CovEstimate.meta``. The backtest writes the ``r2_*`` keys (the
    # characteristic model's explained variance) into the risk diagnostics.
    meta: dict = field(default_factory=dict)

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


# ---------------------------------------------------------------------------
# Characteristic ("small Barra") factors + PCA on the residuals
# ---------------------------------------------------------------------------

def restriction_matrix(sector_counts: np.ndarray, K_char: int, S: int) -> np.ndarray:
    """(K_char, K_char - 1) matrix imposing ``sum_s n_s f_s = 0`` by substitution.

    The market column is the sum of the sector dummies, so X has exactly one
    redundant column and the cross-sectional regression is not identified
    without a constraint. The standard one is that the sector factor returns,
    weighted by the number of stocks in each sector, sum to zero: the market
    factor then carries the universe's average return and a sector factor is a
    deviation from it.

    The constraint is imposed by substitution rather than with a Lagrangian.
    Write the last sector's factor return in terms of the others,

        f_S = -(1 / n_S) * sum_{s < S} n_s f_s,

    so the full coefficient vector is ``f = R g`` for the free parameters
    ``g = (market, sectors 1..S-1, styles)``. ``R`` is the identity on every
    free coefficient, with one extra row -- the one for sector S -- holding
    ``-n_s / n_S``. Regressing on ``X R`` and mapping back with ``R`` then gives
    the constrained fit, and since ``X`` has rank ``K_char - 1`` and ``X R`` has
    ``K_char - 1`` independent columns, the two span the same space: the
    residual is exactly the unconstrained one, and the constraint only picks
    which of the equivalent coefficient vectors is reported.
    """
    R = np.zeros((K_char, K_char - 1))
    last = S                                   # row index of the last sector column
    free = [j for j in range(K_char) if j != last]
    for col, row in enumerate(free):
        R[row, col] = 1.0
    n_last = sector_counts[-1]
    for s in range(S - 1):                     # sector columns 1 .. S-1 live at rows 1..S-1
        R[last, s + 1] = -sector_counts[s] / n_last
    return R


def constrained_wls_solver(X: np.ndarray, weights: np.ndarray, R: np.ndarray,
                           ridge: float = 1e-10) -> np.ndarray:
    """(K_char, N) matrix M with ``f = M r`` for one date's constrained WLS fit.

    Minimises ``sum_i w_i (r_i - x_i' f)^2`` subject to the sector constraint
    ``f = R g``, with ``w_i = 1 / sigma_i``:

        g = ((XR)' W (XR))^{-1} (XR)' W r,    f = R g,
        M = R ((XR)' W (XR))^{-1} (XR)' W.

    Returning the matrix rather than the fit lets the same date's weights and
    exposures be reused for every trading day inside the week.
    """
    XR = X @ R                                    # (N, K_char - 1)
    WXR = XR * weights[:, None]
    gram = XR.T @ WXR + ridge * np.eye(XR.shape[1])
    return R @ np.linalg.solve(gram, WXR.T)


@register_factor_model("characteristic")
class CharacteristicFactorModel(FactorModel):
    """Characteristic factors + PCA on what they leave: an FWL hybrid.

        Sigma = X F_char X' + L F_pca L' + diag(D)

    Stage 1 is a *known-exposure* model. The exposures X_t are built from
    observable characteristics (market, GICS sector dummies, and the beta /
    momentum / reversal / volatility styles -- see
    ``pipeline/estimation/characteristics.py`` for every formula), and the
    factor returns are what a weighted cross-sectional regression of that
    week's returns on them gives:

        r_t = X_t f_t + e_t,   weights w_i = 1 / sigma_i,

    with ``sigma_i`` the stock's trailing 26-week volatility (floored) -- the
    usual weighting, which stops the noisiest names from setting the factor
    returns. The regression is identified by ``sum_s n_s f_s = 0`` over the
    sector factors (``restriction_matrix``).

    Stage 2 is PCA on the residual panel E (T, N): the top ``n_factors``
    eigenvectors L of its covariance, residual factor returns ``E L``, and the
    final residuals ``E - (E L) L'``. ``n_factors = 0`` skips it, leaving the
    characteristic block alone.

    The fit reports ``loadings = [X_T | L]``, ``factor_returns = [f | E L]`` and
    ``K_primary = K_char + k``, with ``blocks`` saying that the two halves are
    uncorrelated and that the PCA half is diagonal -- so every ``factor_cov``
    method keeps ``F = blockdiag(F_char, diag(F_pca))``. Unlike PCA, the
    exposures here are *not* orthonormal and they change from week to week, so:

    * The daily factor returns are **not** ``daily @ loadings``. That projection
      inverts a factor model only when the loadings are orthonormal; here the
      characteristic block is neither orthonormal nor constant. ``daily_factor_fn``
      instead re-runs the same constrained weighted cross-sectional regression on
      each trading day, using the exposures of the week that day falls in (X is
      held fixed within a week, since the characteristics are weekly), and
      projects the daily residuals onto L for the PCA block.
    * ``GarchIdioVar`` forms its daily residuals as
      ``daily - daily_factor_returns @ loadings.T``, i.e. against ``X_T`` rather
      than against each day's own week. That is an approximation -- the sector
      and market columns are constant and the standardized styles drift slowly,
      so the two differ only in the style columns -- and it is the one place in
      the pipeline where this model's exposures are treated as static.

    Parameters: ``n_factors`` is the number of *residual PCA* factors k (0 is
    allowed); ``jse_pc1`` and ``shrink_all_pcs`` apply James-Stein eigenvector
    shrinkage to that PCA block only; ``beta_shrink`` is how far the raw
    52-week beta is shrunk toward 1 (0.5 = halfway); ``styles`` selects which of
    ``characteristics.ALL_STYLES`` to include, and is always ordered as that
    list orders them, because the styles are orthogonalized against their
    predecessors.
    """

    def __init__(self, n_factors: int = 5, jse_pc1: bool = False,
                 shrink_all_pcs: bool = False, beta_shrink: float = 0.5,
                 styles: Optional[list] = None):
        self._K_pca = int(n_factors)
        self.beta_shrink = beta_shrink
        self.styles = [s for s in ALL_STYLES if styles is None or s in styles]
        self._shrink_cfg = {"jse_pc1": jse_pc1, "shrink_all_pcs": shrink_all_pcs,
                            "ledoit_wolf": False}
        self._constituents = None
        self._benchmark_weekly = None
        self._benchmark_daily = None
        self._weekly_ret = None
        self._n_sectors = 11          # GICS has 11; corrected once prepare() has run

    @property
    def n_factors(self) -> int:
        """Nominal K = market + sectors + styles + residual PCs.

        Only the backtest's minimum-universe check reads this, and it is only
        approximate: the true sector count is a property of each window's
        universe, which may drop a sector or add the ``Unknown`` bucket. Before
        ``prepare`` it is GICS's 11, after it the number of sectors in
        ``constituents``.
        """
        return 1 + self._n_sectors + len(self.styles) + self._K_pca

    def prepare(self, data: dict) -> None:
        constituents = data.get("constituents")
        if constituents is None or "sector" not in constituents:
            raise ValueError(
                "The characteristic factor model needs data['constituents'] with a "
                "'sector' column for the sector dummies."
            )
        benchmark = data.get("benchmark_weekly_ret")
        if benchmark is None or "SPY" not in getattr(benchmark, "columns", []):
            raise ValueError(
                "The characteristic factor model needs SPY in "
                "data['benchmark_weekly_ret'] for the beta style. Run collect_data(), "
                "or check that benchmark_returns_weekly.parquet exists."
            )
        self._constituents = constituents
        self._benchmark_weekly = benchmark["SPY"]
        # Kept for symmetry with the weekly benchmark; the daily step needs no
        # benchmark, because beta is a weekly exposure held fixed within a week.
        self._benchmark_daily = data.get("benchmark_daily_ret")
        self._weekly_ret = data["weekly_ret"]
        self._n_sectors = int(constituents["sector"].nunique(dropna=False))

    def _history(self, universe: list, dates: pd.Index) -> pd.DataFrame:
        """The window's weekly returns plus the 52 weeks of lookback the styles need."""
        cols = [c for c in universe if c in self._weekly_ret.columns]
        history = self._weekly_ret.loc[:dates[-1], cols]
        history = history.iloc[-(len(dates) + BETA_WEEKS + 1):]
        # A name with no history at all in the panel still needs a column.
        return history.reindex(columns=universe)

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        universe = list(train_weekly.columns)
        dates = train_weekly.index
        T, N = train_weekly.shape

        X, char_names, sector_counts, vol = exposure_panel(
            self._history(universe, dates), self._benchmark_weekly,
            self._constituents, universe, dates,
            styles=self.styles, beta_shrink=self.beta_shrink,
        )
        K_char = X.shape[2]
        S = len(sector_counts)
        R_constraint = restriction_matrix(sector_counts, K_char, S)
        weights = 1.0 / vol                                # (T, N), sigma already floored

        # One constrained weighted cross-sectional regression per week.
        Y = train_weekly.fillna(0).values                  # (T, N)
        solvers = np.empty((T, K_char, N))
        f_char = np.empty((T, K_char))
        for t in range(T):
            solvers[t] = constrained_wls_solver(X[t], weights[t], R_constraint)
            f_char[t] = solvers[t] @ Y[t]
        E = Y - np.einsum("tnk,tk->tn", X, f_char)         # (T, N) weekly residuals

        # Residual PCA: k factors orthogonal to the characteristic block by
        # construction, because they are fitted on what it left over.
        k = max(min(self._K_pca, min(T, N) - 1), 0)
        if k > 0:
            pca = PCA(n_components=k)
            pca.fit(E - E.mean(axis=0))
            L, _ = shrink_eigenvectors(pca.components_, pca.explained_variance_, T,
                                       cfg=self._shrink_cfg, verbose=False)
            L = L.T                                        # (N, k)
            f_pca = E @ L                                  # (T, k)
            residuals = E - f_pca @ L.T
            loadings = np.hstack([X[-1], L])
            factor_values = np.hstack([f_char, f_pca])
            names = char_names + [f"ResidPC{i+1}" for i in range(k)]
            blocks = [(slice(0, K_char), False), (slice(K_char, K_char + k), True)]
        else:
            L = np.zeros((N, 0))
            residuals = E
            loadings = X[-1]
            factor_values = f_char
            names = char_names
            blocks = [(slice(0, K_char), False)]

        # The exposure path B_t = [X_t | L]: X really does move within the
        # window, and ``RawExposures`` passes the path through unchanged.
        exposure_path = np.concatenate(
            [X, np.broadcast_to(L, (T, N, L.shape[1]))], axis=2)

        total = float(np.sum(Y ** 2))
        meta = {
            "r2_char": 1.0 - float(np.sum(E ** 2)) / total if total > 0 else np.nan,
            "r2_total": 1.0 - float(np.sum(residuals ** 2)) / total if total > 0 else np.nan,
        }

        def daily_factor_fn(train_daily: pd.DataFrame) -> np.ndarray:
            """Per-day constrained WLS on the exposures of that day's week.

            ``daily @ loadings`` is not a valid projection here (see the class
            docstring), so each day is re-fitted with the solver matrix of the
            week it belongs to -- the first weekly date at or after the day,
            clipped to the window -- and the PCA block is the daily residual
            projected on L.
            """
            week = np.clip(dates.searchsorted(train_daily.index), 0, T - 1)
            Rd = train_daily[universe].fillna(0).values    # (T_d, N)
            f_daily = np.empty((len(Rd), K_char))
            resid_daily = np.empty_like(Rd)
            for t in np.unique(week):
                rows = week == t
                f_daily[rows] = Rd[rows] @ solvers[t].T
                resid_daily[rows] = Rd[rows] - f_daily[rows] @ X[t].T
            if k == 0:
                return f_daily
            return np.hstack([f_daily, resid_daily @ L])

        return FactorFit(
            factor_returns=pd.DataFrame(factor_values, index=dates, columns=names),
            loadings=loadings, residuals=residuals, K_primary=K_char + k,
            names=names, universe=universe, blocks=blocks,
            daily_factor_fn=daily_factor_fn, exposure_path=exposure_path, meta=meta,
        )
