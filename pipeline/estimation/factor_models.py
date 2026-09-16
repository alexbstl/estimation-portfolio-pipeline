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
from .shrinkage import shrink_and_project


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
    """PCA on demeaned weekly returns with optional JSE eigenvector shrinkage."""

    def __init__(self, n_factors: int = 10, jse_pc1: bool = False,
                 shrink_all_pcs: bool = False):
        self._K = n_factors
        self._shrink_cfg = {"jse_pc1": jse_pc1, "shrink_all_pcs": shrink_all_pcs,
                            "ledoit_wolf": False}

    @property
    def n_factors(self) -> int:
        return self._K

    def fit(self, train_weekly: pd.DataFrame) -> FactorFit:
        K = self._K
        ret_filled = train_weekly.fillna(0)
        ret_demeaned = ret_filled - ret_filled.mean(axis=0)

        pca = PCA()
        pca.fit(ret_demeaned)
        scores, components, _ = shrink_and_project(
            ret_demeaned, pca, K, cfg=self._shrink_cfg, verbose=False,
        )
        names = [f"PC{i+1}" for i in range(K)]
        factor_returns = pd.DataFrame(scores, index=train_weekly.index, columns=names)
        loadings = components.T                                  # (N, K)
        residuals = ret_filled.values - scores @ components      # (T, N)
        return FactorFit(
            factor_returns=factor_returns, loadings=loadings, residuals=residuals,
            K_primary=K, names=names, universe=list(train_weekly.columns),
        )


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
