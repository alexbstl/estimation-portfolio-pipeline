"""Trading and borrow costs, debited from the realised returns.

The backtest's return series is what the held book earned on prices alone —
the *gross* series. The optimizer's ``tc_penalty`` shapes which trades are
chosen; it never touched that series, so every number reported before this
module existed was gross of costs (audit, "Economic P&L is incomplete"). Here
the P&L pays, and this module is the one statement of how:

    net_t = gross_t
            - bps_per_side * 1e-4 * sum |trade weight| debited in week t
            - borrow_bps_per_year * 1e-4 / 52 * short gross exposure held in week t

**Which trades.** Every row of the trade ledger (``trades.parquet``): the
discretionary rebalance trades *and* the forced ones — exits, cuts to bounds,
and positions sold for want of a price. A trade nobody chose still pays the
spread.

**When a trade is paid.** A trade dated ``d`` is made at the close of ``d``,
out of the book's value then, so it is debited from the return of the first
week *after* ``d`` — the first week the traded book earns. That puts the first
rebalance's purchase of the whole book from cash (which has no week of its own:
nothing was held going into it) in the first return. A trade on or after the
last return week has no later week and is debited from the last one, so
nothing in the ledger goes unpaid.

**Borrow** is charged on the short side of the book *held* during the week (the
drifted weights, ``backtest.book_path``), not on the target, because that is
what is on loan.

The costs are additive per week, a first-order approximation: the exact debit
would compound (``(1 - c)(1 + r) - 1``), which differs by ``c * r`` — a basis
point of cost on a 1% week is 1e-6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 52
BPS = 1e-4

# Columns of ``costs.parquet``, per week of the return series.
COST_COLUMNS = ("gross", "traded", "short_exposure", "trading_cost", "borrow_cost", "net")


def debit_week(trade_dates, weeks: pd.DatetimeIndex) -> np.ndarray:
    """Position in ``weeks`` of the return each trade is debited from.

    The first week strictly after the trade's date; past the last week, the
    last week (see the module docstring).
    """
    position = np.searchsorted(weeks.values, pd.DatetimeIndex(trade_dates).values,
                               side="right")
    return np.minimum(position, len(weeks) - 1)


def traded_per_week(trades: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    """``sum |trade weight|`` debited in each of ``weeks``, from the ledger."""
    traded = np.zeros(len(weeks))
    if len(trades) and len(weeks):
        np.add.at(traded, debit_week(trades.index, weeks),
                  trades["weight"].abs().to_numpy(dtype=float))
    return pd.Series(traded, index=weeks, name="traded")


def cost_frame(gross: pd.Series, short_exposure: pd.Series, trades: pd.DataFrame,
               costs) -> pd.DataFrame:
    """The week-by-week cost account: gross, what was paid, and net.

    ``gross`` is the book's weekly return, ``short_exposure`` the short side's
    gross weight held each of those weeks (a positive number), ``trades`` the
    ledger and ``costs`` a ``CostsSpec``. Returns one row per week with
    ``COST_COLUMNS``; ``net`` is the series every primary metric is computed on.
    """
    weeks = pd.DatetimeIndex(gross.index)
    traded = traded_per_week(trades, weeks)
    short = short_exposure.reindex(weeks).fillna(0.0)
    trading_cost = traded * costs.bps_per_side * BPS
    borrow_cost = short * costs.borrow_bps_per_year * BPS / WEEKS_PER_YEAR
    frame = pd.DataFrame({
        "gross": gross.to_numpy(dtype=float),
        "traded": traded.to_numpy(),
        "short_exposure": short.to_numpy(dtype=float),
        "trading_cost": trading_cost.to_numpy(),
        "borrow_cost": borrow_cost.to_numpy(),
    }, index=weeks)
    frame["net"] = frame["gross"] - frame["trading_cost"] - frame["borrow_cost"]
    frame.index.name = "date"
    return frame


def break_even_bps(frame: pd.DataFrame, rf: pd.Series | None = None) -> float:
    """The per-side trading cost, in bp, at which the excess return is zero.

    Solves ``mean(gross - borrow - rf) = b * 1e-4 * mean(traded)`` for ``b``,
    with borrow held at its configured rate: above ``b`` bp per side the book
    earns less than the risk-free rate. Negative when the book loses to the
    risk-free rate before any trading cost; NaN when it never trades.
    ``rf`` is the weekly risk-free return already on ``frame``'s index (the
    evaluation aligns it); None is a zero rate.
    """
    rf = 0.0 if rf is None else rf.to_numpy(dtype=float)
    excess = (frame["gross"] - frame["borrow_cost"] - rf).mean()
    traded = frame["traded"].mean()
    if not traded > 0:
        return np.nan
    return float(excess / (traded * BPS))
