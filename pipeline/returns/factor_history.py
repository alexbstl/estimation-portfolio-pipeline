"""The expanding store of realized factor returns, and what a factor name means.

A long-run factor premium is a mean, and a mean wants every week it can get.
The walk-forward loop hands a return estimator one *window* at a time (104
weeks by default), so an estimator that averages only inside its window throws
away the history behind it and re-estimates the same premium from scratch at
every step. This module is the alternative: a store the estimator appends each
window to, keeping the union of every week it has ever been shown.

That only works because the characteristic model's weekly factor returns are
**window-independent**. Each week's factor returns come from that week's own
cross-sectional regression on that week's own exposures
(``characteristic_panel.cross_section_factor_returns``), read out of a
per-date panel that the window never touches — so the number this window
reports for 2019-03-15 is the number every other window reports for it. A PCA
basis has no such property: its eigenvectors are fitted on the window, they
rotate and flip sign between windows, and "the return of PC3 in 2019-03-15"
means a different thing each time it is asked. ``append`` therefore *checks*
the overlap rather than trusting it, and says exactly that when it disagrees.

Walk-forward cleanliness is by construction: the only dates that ever enter
the store are the dates of a training window, and every one of those is at or
before the rebalance date.

Known limitation: the weeks before the first window — the 2010-2012 warmup the
backtest spends filling its first 104 weeks — are never shown to the store, so
a premium's first estimate rests on 104 weeks rather than on everything the
data holds. A pre-seed hook that walks the panel back from the first window
can come later; nothing here assumes it does not exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.estimation.characteristics import (INDUSTRY_PREFIX, SECTOR_COLUMNS,
                                                 STYLE_ORDER)

# The residual-PCA columns of a hybrid factor model, ``ResidPC1..k``. They sit
# *inside* ``K_primary`` (``factor_models.CharacteristicFactorModel.fit``), so
# the boundary between the named block and the residual block is a fact about
# names, not about positions — which is the whole reason ``CovEstimate`` now
# carries ``factor_names``.
RESIDUAL_PREFIX = "ResidPC"

# Groups a factor name can belong to. The premium prior and its shrinkage
# strength are set per group (``factor_premia.FactorPremiaEstimator``), because
# what is known a priori about a style premium ("momentum is positive, a couple
# of percent a year") is nothing like what is known about a sector's.
FACTOR_GROUPS = ("market", "sector", "style", "industry", "residual")


def factor_group(name: str) -> str:
    """Which of ``FACTOR_GROUPS`` a characteristic-model factor name belongs to.

    The naming convention is fixed by
    ``characteristics.characteristic_exposures``: ``market``, then
    ``sector_<GICS>`` for each of ``SECTOR_COLUMNS``, then the styles in
    ``STYLE_ORDER``, then ``ind_<slug>`` per sub-industry, then ``ResidPC1..k``
    from the residual PCA.

    Anything else is not a characteristic-model factor, and rather than guess a
    group for it this raises and names the three spec settings that put the
    caller in a named basis. ``PC1`` means the alpha basis was pinned to a PCA
    model (``returns.basis``); ``f0`` means the estimate carried no names at
    all, which is the eigenframe presentation (``frame.enabled``) or a
    covariance method with no factor model behind it.
    """
    if name == "market":
        return "market"
    if name.startswith("sector_") and name[len("sector_"):] in SECTOR_COLUMNS:
        return "sector"
    if name in STYLE_ORDER:
        return "style"
    if name.startswith(INDUSTRY_PREFIX):
        return "industry"
    if name.startswith(RESIDUAL_PREFIX):
        return "residual"
    raise ValueError(
        f"{name!r} is not a characteristic-model factor name, so there is no "
        f"premium group for it. A factor premium is a statement about a named, "
        f"window-independent factor; set 'returns.basis: null' (forecast in the "
        f"risk model's own space), 'covariance.factor_model.method: "
        f"characteristic' and 'covariance.frame.enabled: false' (the eigenframe's "
        f"directions are mixtures and carry no names)."
    )


# Groups whose columns are dummies that switch off. A sector with nobody in it
# at a date, or a sub-industry below ``industry_min_members``, has an all-zero
# exposure column that week, and the cross-sectional regression reports a
# factor return of exactly ``0.0`` for it — a structural zero, not a week the
# factor happened not to move. See ``DatePanel.live``, which is where the risk
# side draws the same distinction before taking a variance. A live WLS
# coefficient off a real cross-section is never exactly 0.0, so testing the
# float against zero identifies the dead weeks exactly.
DUMMY_GROUPS = ("sector", "industry")


class FactorReturnHistory:
    """Every weekly factor return the estimator has been shown, by name.

    One instance per estimator, living across the whole walk-forward: each
    window ``append``s itself and the store keeps the union. Columns are factor
    names, so a sub-industry that appears (enough members at last) simply gains
    a column with NaN behind it, and one that disappears keeps the history it
    had.

    Only named factors are stored: ``ResidPC*`` columns are dropped on the way
    in, because a residual PC *is* window-dependent — it is refitted on each
    window's residuals — and carries no premium worth averaging.
    """

    def __init__(self):
        self.frame = pd.DataFrame(dtype=float)

    # -- reading -----------------------------------------------------------
    @property
    def last_date(self):
        """The newest date in the store, or None while it is empty."""
        return self.frame.index[-1] if len(self.frame) else None

    @property
    def names(self) -> list:
        """The factor names the store holds a column for."""
        return list(self.frame.columns)

    def history(self, name: str) -> pd.Series:
        """The live weekly returns of one factor: the series a premium averages.

        Two kinds of entry are dropped:

        * **NaN** — the weeks before this column existed in the store at all
          (a sub-industry that only later reached its member threshold), which
          the outer join on names leaves behind.
        * **exactly 0.0, for a sector or a sub-industry** — the structural zero
          of a week the dummy was dead (see ``DUMMY_GROUPS``). Keeping them
          would not bias the mean toward zero so much as *dilute* it: a
          sub-industry live in half its weeks would have its premium halved by
          weeks in which it did not exist.

        A style or the market is never dropped: its column is live at every
        date, so a 0.0 there would be a genuine (and essentially impossible)
        realization.
        """
        if name not in self.frame.columns:
            return pd.Series(dtype=float)
        column = self.frame[name].dropna()
        if factor_group(name) in DUMMY_GROUPS:
            column = column[column != 0.0]
        return column

    def n(self, name: str) -> int:
        """How many live weeks of history ``name`` has."""
        return int(len(self.history(name)))

    # -- writing -----------------------------------------------------------
    def append(self, dates, values, names) -> None:
        """Add one window's factor returns; keep the weeks the store has not seen.

        ``values`` is (T_w, K) in the row order of ``dates`` and the column
        order of ``names``. Rows at or before ``last_date`` are already held:
        they are **checked** against what is stored and then discarded, and
        only the strictly newer rows are appended. New names widen the frame
        (an outer join), with NaN behind them for the weeks before the store
        knew about them.

        Rows are the unit, which has one visible consequence: a name appearing
        for the first time picks up history only from the dates this window
        *added*, not from the ones it shares with the store. A sub-industry
        that has just reached its member threshold therefore starts its premium
        from a handful of weeks rather than from the window — and with
        ``min_history_weeks`` in front of it that is the right conservatism,
        since a column that has only just become estimable has only just become
        estimable.

        The check is the one thing standing between this store and silent
        nonsense, so it is an exception rather than a warning: if the same week
        gets two different factor returns from two windows, the basis is not
        window-independent and averaging across windows is meaningless.
        """
        block = pd.DataFrame(np.asarray(values, dtype=float),
                             index=pd.DatetimeIndex(dates), columns=list(names))
        block = block[[c for c in block.columns if factor_group(c) != "residual"]]

        if not len(self.frame):
            self.frame = block
            return

        shared_rows = block.index.intersection(self.frame.index)
        shared_cols = block.columns.intersection(self.frame.columns)
        if len(shared_rows) and len(shared_cols):
            old = self.frame.loc[shared_rows, shared_cols].to_numpy(dtype=float)
            new = block.loc[shared_rows, shared_cols].to_numpy(dtype=float)
            # A cell either side has never had a value for is not a
            # disagreement — only two *stated* numbers can disagree.
            stated = np.isfinite(old) & np.isfinite(new)
            differs = stated & ~np.isclose(old, new)   # np.allclose, cell by cell
            if differs.any():
                date = shared_rows[np.flatnonzero(differs.any(axis=1))[0]]
                raise ValueError(
                    f"factor returns for {date.date()} differ between windows — "
                    f"factor_premia needs a window-independent basis (the "
                    f"characteristic model); a PCA basis rotates every window"
                )

        fresh = block.loc[block.index > self.frame.index[-1]]
        if len(fresh):
            self.frame = pd.concat([self.frame, fresh])
