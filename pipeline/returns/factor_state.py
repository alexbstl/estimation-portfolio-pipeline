"""Shared scaffolding for estimators that filter a latent state on factor returns.

``factor_kalman``, ``robust_kalman``, ``dual_kalman`` and ``robust_dual_kalman``
differ only in which filter they run. Everything around the filter is the same,
and lives here:

1. pick the observation series — weekly ``basis.factor_returns``, or daily
   ``basis.daily_factor_returns(train_daily)`` when ``frequency="daily"``;
2. keep the first ``K_primary`` factors. A residual step (POET) or a hybrid
   model may stack extra factors; those have no modelled return dynamics;
3. take the basis's factor variances as the observation noise, divided by the
   frequency scale (a daily observation carries 1/5 of a week's variance);
4. run the filter, take its last state, scale it back to weekly;
5. zero-pad to ``K_total`` and project to assets: ``mu = loadings @ mu_factor``.

Every one of those five reads the ``AlphaBasis``, not the ``CovEstimate``: the
factor space the alpha model forecasts in is its own input (see ``basis.py``).
With the default basis it *is* the risk model's, and the numbers are unchanged.

A subclass implements ``_filter_factor_state`` and nothing else.
"""
from abc import abstractmethod

import numpy as np

from . import ReturnEstimate, ReturnEstimator
from .basis import basis_for

# Weekly observations per daily observation — daily filters are calibrated with
# weekly parameters, so their process noise and their output are rescaled by it.
DAILY_TO_WEEKLY = 5.0


class FactorStateEstimator(ReturnEstimator):
    """Base class for the Kalman-family estimators. Subclasses set ``frequency``
    in ``__init__`` and implement ``_filter_factor_state``."""

    frequency = "weekly"

    def estimate(self, cov_est, train_weekly, train_daily=None, date=None, step=0, **kwargs):
        basis = basis_for(cov_est, kwargs)
        K_total = basis.K_total
        K = basis.K_primary

        if self.frequency == "daily" and train_daily is not None:
            factor_arr = basis.daily_factor_returns(train_daily)[:, :K]
            freq_scale = DAILY_TO_WEEKLY
        else:
            factor_arr = basis.factor_returns[:, :K]
            freq_scale = 1.0

        F_diag = basis.factor_var[:K] / freq_scale
        if len(factor_arr) > 0:
            mu_primary = self._filter_factor_state(factor_arr, F_diag, freq_scale)
        else:
            mu_primary = np.zeros(K)

        # Stacked residual factors (POET etc.) keep mu = 0.
        mu_factor = np.zeros(K_total)
        mu_factor[:K] = mu_primary

        return ReturnEstimate(mu=basis.loadings @ mu_factor,
                              meta={"mu_factor": mu_factor},
                              factor_forecast=mu_primary)

    @abstractmethod
    def _filter_factor_state(self, factor_arr, F_diag, freq_scale) -> np.ndarray:
        """Run the filter and return the weekly expected factor returns.

        Parameters
        ----------
        factor_arr : (T, K) observed factor returns at the chosen frequency.
        F_diag : (K,) observation noise, already divided by ``freq_scale``.
        freq_scale : 5.0 for daily observations, 1.0 for weekly. Pass it to the
            runner (it divides the process noise) and multiply the filtered
            state by it to return to weekly units.

        Returns
        -------
        (K,) expected factor returns for the primary factors.
        """
