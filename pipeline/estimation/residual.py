"""
Residual-structure steps: absorb off-diagonal residual covariance into extra
factors so the (B, F, D_diag) contract is preserved with a larger K.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .base import make_registry
from .factor_models import FactorFit
from .poet import poet_threshold, absorb_into_factors


class ResidualStructure(ABC):
    @abstractmethod
    def absorb(self, fit: FactorFit, B: np.ndarray, F: np.ndarray):
        """Return (B_aug, F_aug, factor_returns_aug (T, K+M), loadings_aug (N, K+M))."""


register_residual_structure, build_residual_structure, list_residual_structures = \
    make_registry("residual structure")


@register_residual_structure("poet")
class POETResidual(ResidualStructure):
    """POET-threshold the residual correlation matrix and stack its leading
    eigenstructure as M extra factors (Fan, Liao & Mincheva 2013).

    Optional, in no champion row, and deliberately not repaired. Known defect
    (audit A08): the caller keeps the full diagonal D, so the variance these
    extra factors absorb is counted twice. Left as is because POET does not
    fit this problem: it estimates a p x p residual correlation matrix from a
    104-week window with p about 440, so the threshold (about 1.4 noise
    standard deviations) lets thousands of spurious entries through, and the
    whole residual layer is only about 3% of a minimum-variance book's
    variance, so even a correct POET could move its forecast volatility by
    about 1%. Measured 2026-09-30 with ``scripts/residual_structure.py``; the
    numbers are in ``docs/decisions.md``. Fix the diagonal before using it.
    """

    def __init__(self, C: float = 0.5, n_factors: Optional[int] = None,
                 thres: str = "soft", matrix: str = "cor"):
        self.C = C
        self.n_factors = n_factors
        self.thres = thres
        self.matrix = matrix

    def absorb(self, fit, B, F):
        residuals = fit.residuals                      # (T, N)
        D_poet = poet_threshold(residuals, C=self.C, thres=self.thres, matrix=self.matrix)
        B_aug, F_aug, _, M = absorb_into_factors(D_poet, B, F, n_resid_factors=self.n_factors)

        eigvals, eigvecs = np.linalg.eigh(D_poet)
        top = eigvecs[:, np.argsort(eigvals)[::-1][:M]]          # (N, M)
        factor_returns_aug = np.hstack([fit.factor_returns.values, residuals @ top])
        loadings_aug = np.hstack([np.asarray(fit.loadings), top])
        return B_aug, F_aug, factor_returns_aug, loadings_aug
