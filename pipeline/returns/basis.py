"""The alpha basis: the factor space a return estimator forecasts in.

The alpha model says what each stock is expected to return; the risk model says
how stocks co-move. Both are statements about assets, and they meet only at the
optimizer. In between, the estimators that forecast in factor space need *a*
factor space to work in: factor returns to filter, loadings to project the
filtered state back through, and an observation noise. That bundle is an
``AlphaBasis``, and it reaches ``ReturnEstimator.estimate`` as its own ``basis=``
keyword rather than being read off the ``CovEstimate``.

Two ways one is built, both from the same window:

* ``from_cov_estimate(est)`` — the risk model's own factor space. This is the
  default and reproduces what the estimators used to read off the covariance
  directly: ``loadings`` is the risk model's ``B``, ``factor_var`` is
  ``diag(F)``, the daily projection is the estimate's own.
* ``from_fit(fit)`` — any registered ``FactorModel``'s fit on the same window,
  selected by ``returns.basis`` in the spec. Swapping the risk model then no
  longer silently swaps the alpha model with it.

The one deliberate channel back the other way is unchanged: an adaptive
controller may still steer the covariance and the risk aversion (see
``ReturnEstimate``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from pipeline.estimation.base import project_daily

# ``AlphaBasis.name`` for the basis taken from the risk model's own estimate.
# Any other name is an explicitly configured alpha factor model, which is what
# ``is_risk_model`` (and with it the covariance-correction channel) turns on.
RISK_MODEL_BASIS = "risk"


@dataclass
class AlphaBasis:
    """The factor space one window's return estimate is built in.

    Attributes
    ----------
    factor_returns : (T_w, K) weekly factor returns over the training window.
    loadings : (N, K) asset <- factor projection, i.e. ``mu = loadings @ mu_factor``.
        Note the direction: this is the *B*-like matrix. For a basis taken from
        a ``CovEstimate`` it is literally that estimate's ``B``; for one taken
        from a ``FactorFit`` it is the fit's loadings, which for an orthonormal
        model (PCA) project both ways.
    factor_var : (K,) weekly factor variances — the observation noise the
        Kalman family used to read from ``diag(F)``.
    K_primary : how many of the K factors have modelled return dynamics. A
        residual step (POET) or a hybrid model stacks extra columns that get
        ``mu_factor = 0``.
    universe : tickers in the row order of ``loadings``, or None.
    exposures : (T_w, N, K) path of loadings, or None. Only ``luenberger``
        needs it.
    name : ``"risk"`` for the risk model's own factor space, otherwise the
        configured alpha factor model's method name — what the mu diagnostics
        record and what ``is_risk_model`` tests.
    factor_names : the factor model's own names for the K columns, or None.
        See ``primary_factor_names``.
    """

    factor_returns: np.ndarray
    loadings: np.ndarray
    factor_var: np.ndarray
    K_primary: int
    universe: Optional[list] = None
    exposures: Optional[np.ndarray] = None
    name: str = RISK_MODEL_BASIS
    factor_names: Optional[list] = None

    # Custom daily projection (e.g. the characteristic model's per-day
    # cross-sectional regression). None falls back to ``daily @ loadings``.
    daily_factor_fn: Optional[Callable] = None

    # The model's own inverse: one week of asset returns -> the factor returns
    # it would report for that week. None falls back to ``r @ loadings``. See
    # ``realize_factor_returns``.
    realized_factor_fn: Optional[Callable] = None

    # -- shapes ------------------------------------------------------------
    @property
    def N(self) -> int:
        return self.loadings.shape[0]

    @property
    def K_total(self) -> int:
        return self.loadings.shape[1]

    @property
    def is_risk_model(self) -> bool:
        """True when this basis *is* the risk model's factor space.

        The covariance-correction channel reads it: a controller's error
        covariance lives in whichever factor space it measured the error in, so
        it can be added to ``F`` only when that space is the risk model's own.
        """
        return self.name == RISK_MODEL_BASIS

    def primary_factor_names(self) -> list:
        """Names for the ``K_primary`` factors that carry modelled dynamics.

        These are the keys an estimator's factor-space state is carried on from
        one step to the next (``adaptive_channels.AdaptiveChannels.start``): the
        basis is refitted every window, and a model whose columns depend on the
        cross-section — the characteristic model's sectors and sub-industries —
        gains and loses some as names come and go. Aligning on the names keeps
        each factor's state with that factor instead of with its old position.

        A basis from a ``FactorFit`` has the model's own names, and so does one
        from a ``CovEstimate`` a composed estimator produced: that estimate
        carries ``factor_names`` through from the fit. Two cases have none and
        fall back to positional labels ``f0..fk`` — an eigenframe estimate,
        whose directions are mixtures of the named columns and so cannot
        inherit their names, and an estimate assembled by hand (a test, a
        whole-estimator plug-in that sets no names).

        The names matter to three readers: the column labels of
        ``backtest/factor_forecast.parquet``, the keys an adaptive controller
        carries its per-factor state on, and ``factor_premia``, which has to
        know which column is a style, which a sector and which a residual PC —
        and refuses to run on positional labels rather than guess.
        """
        if self.factor_names is not None:
            return list(self.factor_names[:self.K_primary])
        return [f"f{i}" for i in range(self.K_primary)]

    def daily_factor_returns(self, train_daily: pd.DataFrame) -> np.ndarray:
        """Project daily asset returns onto this basis -> (T_d, K)."""
        if self.daily_factor_fn is not None:
            return self.daily_factor_fn(train_daily)
        return project_daily(train_daily, self.universe, self.loadings)

    def realize_factor_returns(self, r_next) -> np.ndarray:
        """One week of asset returns -> the factor returns *this basis* reports.

        The inverse of ``mu = loadings @ f``, and the thing a factor forecast
        has to be scored against: ``f_hat`` was a statement about these
        numbers, so the alpha diagnostics need the basis's own answer for the
        week that followed, not the risk model's.

        ``r_next`` is a single week's cross-section in the row order of
        ``loadings`` (the window's active names). The underlying model answers
        when it can — ``FactorFit.realize_factor_returns`` for a basis from a
        fit, ``CovEstimate.realize_factor_returns`` for the risk model's own —
        and otherwise the projection ``r_next @ loadings`` is used, which
        inverts the model *exactly* for orthonormal loadings (PCA, which is
        what ``returns.basis`` pins in every live spec) and is indicative at
        best for anything else.

        The result may be shorter than ``K_total`` — a composed estimate
        realizes only its primary factors — so callers that want the primary
        block take ``[:K_primary]`` and tolerate a short answer.
        """
        if self.realized_factor_fn is not None:
            return np.asarray(self.realized_factor_fn(r_next), dtype=float)
        return np.nan_to_num(np.asarray(r_next, dtype=float)) @ self.loadings

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_cov_estimate(cls, est) -> "AlphaBasis":
        """The risk model's own factor space — the default basis.

        Every field is the one the return estimators used to read straight off
        the ``CovEstimate``, so a basis built this way changes no number.
        """
        K_total = est.F.shape[0]
        return cls(
            factor_returns=est.factor_returns,
            loadings=est.B,
            factor_var=np.diag(est.F).copy(),
            K_primary=est.K_primary if est.K_primary is not None else K_total,
            universe=est.universe,
            exposures=est.exposures,
            name=RISK_MODEL_BASIS,
            factor_names=est.factor_names,
            daily_factor_fn=est.get_daily_factor_returns,
            realized_factor_fn=est.realize_factor_returns,
        )

    @classmethod
    def from_fit(cls, fit, name: str = "alpha") -> "AlphaBasis":
        """A basis from any registered factor model's fit on the window.

        The observation noise is the sample variance of the window's factor
        returns — ``diag`` of what ``factor_cov: sample`` would produce, which
        is what the risk-model basis supplies.
        """
        factor_returns = np.asarray(fit.factor_returns)
        return cls(
            factor_returns=factor_returns,
            loadings=np.asarray(fit.loadings),
            factor_var=np.var(factor_returns, axis=0, ddof=1),
            K_primary=fit.K_primary,
            universe=fit.universe,
            exposures=fit.exposure_path,
            name=name,
            factor_names=list(fit.names),
            daily_factor_fn=fit.daily_factor_returns,
            realized_factor_fn=fit.realize_factor_returns,
        )


def basis_for(cov_est, kwargs: dict) -> AlphaBasis:
    """The basis a return estimator should use: the given one, or the risk model's.

    Every estimator that forecasts in factor space starts with this line. The
    backtest loop always passes ``basis=``; a direct call (a test, a notebook)
    need not, and then the risk model's own factors are used, as before.
    """
    basis = kwargs.get("basis")
    return basis if basis is not None else AlphaBasis.from_cov_estimate(cov_est)
