"""
Factor covariance estimators: F_t (K, K) for one window.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from .base import make_registry
from .factor_models import FactorFit
from .shrinkage import ledoit_wolf_from_returns


class FactorCovEstimator(ABC):
    def prepare(self, data: dict) -> None:
        """Called once before the walk-forward loop."""

    @abstractmethod
    def estimate(self, fit: FactorFit, date) -> np.ndarray:
        ...


register_factor_cov, build_factor_cov, list_factor_covs = make_registry("factor covariance estimator")


def _ensure_psd(F: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    F = (F + F.T) / 2
    min_eig = np.linalg.eigvalsh(F).min()
    if min_eig < eps:
        F = F + (eps - min_eig) * np.eye(F.shape[0])
    return F


@register_factor_cov("sample")
class SampleFactorCov(FactorCovEstimator):
    """Sample covariance of the window's factor returns.

    Honours the factor model's block structure (blocks are kept uncorrelated,
    diagonal-only blocks keep only their variances). Optional Ledoit-Wolf
    shrinkage toward scaled identity.
    """

    def __init__(self, ledoit_wolf: bool = False, lw_alpha: Optional[float] = None):
        self.ledoit_wolf = ledoit_wolf
        self.lw_alpha = lw_alpha

    def estimate(self, fit: FactorFit, date) -> np.ndarray:
        fr = fit.factor_returns.values
        K = fr.shape[1]
        if fit.blocks:
            F = np.zeros((K, K))
            for sl, diagonal_only in fit.blocks:
                block = np.atleast_2d(np.cov(fr[:, sl].T))
                if diagonal_only:
                    block = np.diag(np.diag(block))
                F[sl, sl] = block
            F = _ensure_psd(F)
        else:
            F = np.atleast_2d(np.cov(fr.T))
        if self.ledoit_wolf:
            F, _ = ledoit_wolf_from_returns(fr, alpha=self.lw_alpha)
        return F


# ---------------------------------------------------------------------------
# Macro-conditioned factor variances
# ---------------------------------------------------------------------------

def macro_weekly_diffs(macro: pd.DataFrame) -> pd.DataFrame:
    """Weekly (W-FRI) first differences of the macro panel, prefixed ``macro_``."""
    mw = (
        macro
        .astype(float)
        .reindex(pd.date_range(macro.index.min(), macro.index.max(), freq="D"))
        .ffill()
        .resample("W-FRI")
        .last()
        .ffill()
        .diff()
        .dropna(how="all")
    )
    mw.columns = [f"macro_{c}" for c in mw.columns]
    return mw


def fit_macro_factor_var(factor_returns: pd.DataFrame, macro: pd.DataFrame,
                         rolling_window: int = 63, n_factors: Optional[int] = None,
                         ridge_alpha: float = 0.0) -> Optional[pd.DataFrame]:
    """Regress rolling factor variances on weekly macro diffs. Returns betas (per PC) or None."""
    macro_weekly = macro_weekly_diffs(macro.dropna(how="all"))
    common_idx = factor_returns.index.intersection(macro_weekly.index)
    factor_aligned = factor_returns.loc[common_idx]
    macro_aligned = macro_weekly.loc[common_idx]
    if n_factors is not None:
        factor_aligned = factor_aligned.iloc[:, :n_factors]

    pc_vars = factor_aligned.rolling(rolling_window).var().dropna()
    macro_reg = macro_aligned.loc[pc_vars.index]
    if len(macro_reg) < 10:
        return None

    betas = {}
    for pc in pc_vars.columns:
        reg = Ridge(alpha=ridge_alpha, fit_intercept=True) if ridge_alpha > 0 else LinearRegression()
        reg.fit(macro_reg.values, pc_vars[pc].values)
        betas[pc] = dict(zip(macro_reg.columns, reg.coef_))
        betas[pc]["intercept"] = reg.intercept_
    return pd.DataFrame(betas).T


def predict_factor_cov(F_static: np.ndarray, betas: pd.DataFrame, macro_t: pd.Series) -> np.ndarray:
    """Rescale the leading factor variances by their macro prediction, keeping correlations."""
    K = F_static.shape[0]
    d_static = np.sqrt(np.maximum(np.diag(F_static), 1e-12))
    corr = F_static / np.outer(d_static, d_static)
    predicted_vars = d_static ** 2

    macro_cols = [c for c in betas.columns if c != "intercept"]
    for k in range(min(K, len(betas))):
        row = betas.iloc[k]
        pred = row["intercept"]
        for col in macro_cols:
            if col in macro_t.index:
                pred += row[col] * macro_t[col]
        predicted_vars[k] = max(pred, 1e-8)

    d_pred = np.sqrt(predicted_vars)
    return _ensure_psd(np.outer(d_pred, d_pred) * corr)


@register_factor_cov("macro")
class MacroConditionedFactorCov(SampleFactorCov):
    """Sample F with leading variances conditioned on weekly macro changes."""

    def __init__(self, window: int = 63, n_factors: Optional[int] = None,
                 ridge_alpha: float = 0.0, ledoit_wolf: bool = False,
                 lw_alpha: Optional[float] = None):
        super().__init__(ledoit_wolf=ledoit_wolf, lw_alpha=lw_alpha)
        self.window = window
        self.n_factors = n_factors
        self.ridge_alpha = ridge_alpha
        self._macro = None
        self._macro_diffs = None

    def prepare(self, data: dict) -> None:
        macro = data.get("macro")
        if macro is None or macro.empty:
            raise ValueError("factor_cov.method='macro' requires macro data")
        self._macro = macro
        self._macro_diffs = macro_weekly_diffs(macro)

    def estimate(self, fit: FactorFit, date) -> np.ndarray:
        F_static = super().estimate(fit, date)
        betas = fit_macro_factor_var(
            fit.factor_returns, self._macro.loc[:date],
            rolling_window=self.window, n_factors=self.n_factors,
            ridge_alpha=self.ridge_alpha,
        )
        if betas is None or date not in self._macro_diffs.index:
            return F_static
        return predict_factor_cov(F_static, betas, self._macro_diffs.loc[date])
