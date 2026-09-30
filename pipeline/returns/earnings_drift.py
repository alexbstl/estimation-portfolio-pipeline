"""Stage D: post-earnings-announcement drift, from standardized unexpected earnings.

    raw_i(t) = SUE of the name's latest filing, if that filing is 1..60 trading days old at t

Bernard & Thomas (1989) found that prices keep moving in the direction of an
earnings surprise for about sixty trading days after it is announced; Foster,
Olsen & Shevlin (1984) defined the surprise used here, the seasonal-random-walk
SUE. The quarterly panel is built by ``pipeline/data/earnings.py`` from the
cached EDGAR company facts — see that module for the EPS, the fallback, the
derived fourth quarter and the split basis — and written to
``output/data/earnings_surprises.parquet``::

    python -m pipeline.data.earnings

From there to ``mu`` is the shared Stage D recipe (``stock_signals``): robust z,
Grinold's ``IC x sqrt(D) x z``, residualised on every column of ``B``.
Pre-registration: ``docs/stage_d_preregistration.md``.

**Dating.** A row is dated by its filing (``filed``). EDGAR gives the day, not
the time, and a 10-Q filed after the close cannot be traded on that day, so a
filing becomes usable on the first trading day *after* it, and stays live for
``live_days`` trading days counted from there (the daily return panel's
calendar). At a rebalance date only the name's *latest* usable filing counts —
if that filing has no SUE (too little history), the name has no value, rather
than falling back to an older surprise the market has already seen replaced.
A row is used only inside its identity's ``valid_from`` / ``valid_to``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data.earnings import DEFAULT_OUTPUT

from . import register_return_estimator
from .stock_signals import DEFAULT_IC_PRIOR, StockSignalEstimator

# Bernard & Thomas's drift window, in trading days.
DEFAULT_LIVE_DAYS = 60


def live_windows(surprises: pd.DataFrame, trading_days: pd.DatetimeIndex,
                 live_days: int) -> pd.DataFrame:
    """Add ``first_live`` / ``last_live``: the trading days a row's SUE is live on.

    ``first_live`` is the first trading day strictly after ``filed``;
    ``last_live`` the ``live_days``-th trading day counting it as the first
    (``Timestamp.max`` when the calendar ends before that). A filing after the
    last trading day is never live.
    """
    out = surprises.copy()
    first = trading_days.searchsorted(pd.DatetimeIndex(out["filed"]), side="right")
    last = first + live_days - 1
    n = len(trading_days)
    out["first_live"] = [trading_days[i] if i < n else pd.NaT for i in first]
    out["last_live"] = [trading_days[j] if j < n else
                        (pd.Timestamp.max if i < n else pd.NaT)
                        for i, j in zip(first, last)]
    return out


def live_sue(surprises: pd.DataFrame, date, tickers) -> pd.Series:
    """The live SUE of each ticker at ``date`` (NaN for none). See the module docstring.

    ``surprises`` carries ``live_windows``' two columns. Of each ticker's rows
    whose identity covers ``date`` and which were usable by then, the latest
    filing wins; its SUE counts if ``date`` is still inside its live window.
    """
    date = pd.Timestamp(date)
    rows = surprises[surprises["ticker"].isin(tickers)
                     & (surprises["first_live"] <= date)
                     & (surprises["valid_from"].isna() | (surprises["valid_from"] <= date))
                     & (surprises["valid_to"].isna() | (surprises["valid_to"] >= date))]
    latest = rows.sort_values(["filed", "end"]).groupby("ticker").tail(1)
    latest = latest[latest["last_live"] >= date]
    return latest.set_index("ticker")["sue"].reindex(tickers)


@register_return_estimator("earnings_drift")
class EarningsDriftEstimator(StockSignalEstimator):
    """Post-earnings-announcement drift: the live SUE, as a residual alpha.

    Parameters
    ----------
    ic_prior : float
        Grinold's IC, as for every Stage D signal (0.02).
    live_days : int
        Trading days a surprise stays live after its filing (60).
    surprises_path : str
        The SUE panel ``python -m pipeline.data.earnings`` writes.
    """

    def __init__(self, ic_prior: float = DEFAULT_IC_PRIOR,
                 live_days: int = DEFAULT_LIVE_DAYS,
                 surprises_path: str = str(DEFAULT_OUTPUT),
                 frequency: str = None):
        super().__init__(ic_prior=ic_prior, frequency=frequency)
        self.live_days = int(live_days)
        self.surprises_path = str(surprises_path)
        self.surprises = None

    def prepare(self, data: dict) -> None:
        path = Path(self.surprises_path)
        if not path.exists():
            raise ValueError(
                f"earnings_drift needs the SUE panel at {path}. Build it from the "
                f"cached EDGAR company facts with `python -m pipeline.data.earnings` "
                f"(no download).")
        self.surprises = live_windows(pd.read_parquet(path),
                                      pd.DatetimeIndex(data["daily_ret"].index),
                                      self.live_days)

    def raw_signal(self, cov_est, train_weekly, date):
        if self.surprises is None:
            raise ValueError("earnings_drift was not prepared: run it through "
                             "run_walk_forward, or call prepare(data) first.")
        sue = live_sue(self.surprises, date, train_weekly.columns)
        return sue.to_numpy(dtype=float), {"n_live": int(sue.notna().sum())}
