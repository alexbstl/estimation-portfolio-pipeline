"""scripts/refit_select.py: the constants-refit selection rule on synthetic scores."""
import numpy as np
import pandas as pd

from scripts.refit_select import select, settings_frame

BOOKS = ("LO minvar tradable", "LS minvar GE 1.25", "LS minvar unconstrained")


def _risk(overrides: dict) -> pd.DataFrame:
    """Every (book, cs, calm) at Vol Bias 0.92 / QLIKE 1.50 / % Out 24, then overrides."""
    rows = {}
    for book in BOOKS:
        for cs in (0.0, 0.15):
            for calm in ("off", "2.5"):
                rows[f"{book} cs{cs:.2f} calm{calm}"] = {
                    "Vol Bias": 0.92, "QLIKE": 1.50, "% Out [0.8,1.25]": 24.0}
    frame = pd.DataFrame(rows).T
    for (name, col), value in overrides.items():
        frame.loc[name, col] = value
    return frame


def test_ties_go_to_fewer_corrections():
    # Every setting scores the same: the rule falls through to "fewest corrections".
    table, (cs, calm) = select(settings_frame(_risk({})))
    assert cs == 0.0 and np.isnan(calm)


def test_closest_to_one_wins_unless_a_constraint_fails():
    lo = "LO minvar tradable"
    risk = _risk({(f"{lo} cs0.00 calm2.5", "Vol Bias"): 1.00,
                  (f"{lo} cs0.15 calmoff", "Vol Bias"): 0.98})
    assert select(settings_frame(risk))[1][0] == 0.0
    # (a): the closest one's QLIKE is too much worse than the default's.
    risk.loc[f"{lo} cs0.00 calm2.5", "QLIKE"] = 1.53
    table, (cs, calm) = select(settings_frame(risk))
    assert (cs, calm if not np.isnan(calm) else None) == (0.15, None)
    assert table.set_index(["cs", "calm"]).loc[(0.0, 2.5), "fails"] == "a"
    # (c): an LS book moves away from 1 by more than 0.03.
    risk.loc["LS minvar unconstrained cs0.15 calmoff", "Vol Bias"] = 0.80
    table, _ = select(settings_frame(risk))
    row = table[(table.cs == 0.15) & table.calm.isna()].iloc[0]
    assert row["fails"] == "c"
