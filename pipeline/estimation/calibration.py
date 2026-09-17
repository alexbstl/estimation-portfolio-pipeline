"""
Calibration: rescale a finished (F, D) by the model's own recent forecast bias.

The factor model gets the *shape* of risk from the cross-section and its *level*
from a 104-week window, so the level lags a change of regime by construction.
A calibration step is the cheap correction: measure how wrong the last few
forecasts turned out to be, and scale the covariance by that much.

    Sigma_t = B (lambda_F^2 F) B' + diag(lambda_D^2 D)

``method: none`` (the default) skips the step entirely and leaves Sigma exactly
as the components built it.

**The reference portfolio.** The factor bias has to be measured on *some*
portfolio — K factors have to be aggregated into one number somehow — and it
must not be the one the optimizer chose: the optimizer picks its weights by
minimising this very covariance, so scoring the model on them would feed the
optimizer's own preferences back into the model. The equal-weight portfolio over
the step's active names is the model-level choice: it depends on the universe
and on nothing else, so lambda describes the covariance rather than the strategy.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import make_registry

# A predicted variance below this is a degenerate estimate, not a forecast; it
# would turn one step's ratio into an arbitrarily large number. 1e-12 is a
# 0.0001% weekly volatility.
MIN_PRED_VAR = 1e-12


class Calibration(ABC):
    """A post-processing step on a finished ``CovEstimate``."""

    def prepare(self, data: dict) -> None:
        """Called once before the walk-forward loop; resets any carried state."""

    @abstractmethod
    def apply(self, est, train_weekly: pd.DataFrame, date) -> None:
        """Rescale ``est.F`` / ``est.D_diag`` in place and record what was done
        in ``est.meta``."""


register_calibration, build_calibration, list_calibrations = make_registry("calibration")


# ---------------------------------------------------------------------------
# Volatility regime adjustment
# ---------------------------------------------------------------------------

@dataclass
class _Record:
    """One step's forecast, kept only until the following week has happened.

    Everything is indexed by ticker because the active universe changes from
    step to step; a name that has since left simply contributes nothing.

    A record is realised at the very next rebalance — the week it forecast is
    then inside the training window — so at most one or two are ever pending and
    holding the (N, K) loadings here costs nothing.
    """
    date: pd.Timestamp
    weights: pd.Series          # (N,) 1/N over the step's active names
    loadings: pd.DataFrame      # (N, K) asset -> factor projection
    wB: np.ndarray              # (K,) w' B, the reference portfolio's exposures
    D: pd.Series                # (N,) predicted idiosyncratic variances
    pred_var: float             # w' Sigma w
    pred_factor_var: float      # w' B F B' w


@register_calibration("vra")
class VolatilityRegimeAdjustment(Calibration):
    """Barra's volatility regime adjustment, measured on the model's own forecasts.

    At every rebalance the estimator records what it predicted; one step later
    the week that prediction was made for has happened, and the record is scored
    against the training window's own weekly returns ``r`` (the week after the
    record's date). Writing ``w`` for the equal-weight reference portfolio and
    ``L`` for the loadings:

        total     r_p = w' r                  against  w' Sigma w
        factor    r_f = (w' B) (L' r)         against  w' B F B' w
        residual  e_i = r_i - L_i (L' r)      against  D_i, pooled over names

    The bias over the trailing ``window`` realised steps is the root mean square
    of the standardised quantity — Barra's B, pooled as an RMS rather than a
    standard deviation because each ratio is already a squared return:

        lambda = sqrt( mean( realized^2 / predicted ) ),  clipped to [floor, cap]

    ``mode: total`` measures the one portfolio-level lambda and scales both
    blocks by it: ``F *= lambda^2``, ``D *= lambda^2``. It changes the *level* of
    risk and leaves its shape — every correlation, every relative variance —
    untouched, so a mean-variance portfolio sees it as a time-varying risk
    aversion. ``mode: blocks`` measures ``lambda_F`` on the factor forecast and
    ``lambda_D`` on the residual one and scales each block by its own, which
    also moves the balance between systematic and idiosyncratic risk and so can
    change the shape of the optimal portfolio.

    **Why the residual bias is cross-sectional, not the reference portfolio's
    residual return.** The obvious mirror of the factor line would be
    ``(w' r - r_f)^2`` against ``sum_i w_i^2 D_i``. It does not work: ``r_f``
    is the projection of the realized return onto the factor span, and the
    equal-weight portfolio lies almost entirely *inside* that span (the leading
    principal component is close to uniform), so the projection absorbs most of
    the portfolio's idiosyncratic return too. The leftover is a small fraction
    of what ``sum_i w_i^2 D_i`` predicts, and ``lambda_D`` would sit on its floor
    whatever D did. Pooling the standardised residuals over names asks the same
    question — is D the right size? — of every name at once, needs no portfolio,
    and is what Barra's specific-risk bias statistic does. It understates the
    residuals by the projection's own leverage, ``E[e_i^2] = D_i (1 - |L_i|^2)``
    with ``sum_i |L_i|^2 = K``, which is a K/N effect: 2% for K=10 on 500 names.

    Until ``window`` records have been realised there is nothing to measure and
    lambda is 1, so the model runs unadjusted through the start of the backtest.

    The recorded forecast is always the *unadjusted* one. lambda therefore
    measures the raw model's bias at every step rather than the bias of its own
    previous correction, which keeps the adjustment a function of the model and
    not a feedback loop chasing itself.
    """

    def __init__(self, window: int = 26, mode: str = "total",
                 floor: float = 0.5, cap: float = 2.0):
        if mode not in ("total", "blocks"):
            raise ValueError(f"calibration mode must be 'total' or 'blocks', got {mode!r}")
        self.window = int(window)
        self.mode = mode
        self.floor = float(floor)
        self.cap = float(cap)
        self._pending: list[_Record] = []
        self._ratios: list[tuple[float, float, float]] = []

    def prepare(self, data: dict) -> None:
        self._pending = []
        self._ratios = []

    # -- one walk-forward step ------------------------------------------------

    def apply(self, est, train_weekly: pd.DataFrame, date) -> None:
        self._realise(train_weekly)
        lambda_F, lambda_D = self._lambdas()

        # Recorded before the scaling, so the history is of the raw model.
        self._pending.append(self._record(est, date))

        est.F = est.F * lambda_F ** 2
        est.D_diag = est.D_diag * lambda_D ** 2
        if self.mode == "total":
            est.meta["vra_lambda"] = lambda_F
        else:
            est.meta["vra_lambda_F"] = lambda_F
            est.meta["vra_lambda_D"] = lambda_D

    def _record(self, est, date) -> _Record:
        """What this estimate forecasts for the reference portfolio and for D."""
        names = list(est.universe)
        w = np.full(len(names), 1.0 / len(names))
        wB = w @ est.B
        pred_factor_var = float(wB @ est.F @ wB)
        return _Record(
            date=date,
            weights=pd.Series(w, index=names),
            loadings=pd.DataFrame(np.asarray(est.loadings), index=names),
            wB=wB,
            D=pd.Series(est.D_diag, index=names),
            pred_var=pred_factor_var + float(np.sum(w ** 2 * est.D_diag)),
            pred_factor_var=pred_factor_var,
        )

    def _realise(self, train_weekly: pd.DataFrame) -> None:
        """Score every pending record whose following week is now in the window.

        A record whose date has dropped out of the rolling training window can
        never be realised and is discarded; one whose following week has not
        happened yet stays pending.
        """
        weeks = train_weekly.index
        still_pending = []
        for record in self._pending:
            if record.date < weeks[0]:
                continue                       # fell out of the training window
            position = weeks.searchsorted(record.date, side="right")
            if position >= len(weeks):
                still_pending.append(record)   # no following week yet
                continue
            self._ratios.append(self._score(record, train_weekly.iloc[position]))
        self._pending = still_pending

    def _score(self, record: _Record, r_next: pd.Series) -> tuple[float, float, float]:
        """(total, factor, residual) squared-standardised returns for one record."""
        r = r_next.reindex(record.weights.index).fillna(0.0).values
        loadings = record.loadings.values
        factor_returns = loadings.T @ r                       # (K,) the week's f
        residuals = r - loadings @ factor_returns             # (N,) what f misses

        realized = float(record.weights.values @ r)
        realized_factor = float(record.wB @ factor_returns)
        return (
            realized ** 2 / max(record.pred_var, MIN_PRED_VAR),
            realized_factor ** 2 / max(record.pred_factor_var, MIN_PRED_VAR),
            float(np.mean(residuals ** 2 / np.maximum(record.D.values, MIN_PRED_VAR))),
        )

    def _lambdas(self) -> tuple[float, float]:
        """(lambda_F, lambda_D) from the trailing ``window`` realised steps."""
        if len(self._ratios) < self.window:
            return 1.0, 1.0
        recent = np.array(self._ratios[-self.window:], dtype=float)
        if self.mode == "total":
            lam = self._clip(np.sqrt(recent[:, 0].mean()))
            return lam, lam
        return (self._clip(np.sqrt(recent[:, 1].mean())),
                self._clip(np.sqrt(recent[:, 2].mean())))

    def _clip(self, lam: float) -> float:
        return float(min(max(lam, self.floor), self.cap))
