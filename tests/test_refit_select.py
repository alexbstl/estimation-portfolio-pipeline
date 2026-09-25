"""scripts/refit_select.py: the constants-refit selection rules on synthetic scores."""
import numpy as np
import pandas as pd
import pytest

from scripts.refit_select import select, select_rule2, settings_frame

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


# ---------------------------------------------------------------------------
# Rule 2: the worst of three bucket biases, MZ slope in a band
# ---------------------------------------------------------------------------

def _rule2_frame(overrides: dict) -> pd.DataFrame:
    """Every setting at bias 0.92 in all three groups, MZ 1.0, QLIKE 1.50; then overrides.

    ``overrides`` maps ``(book, cs, calm, column)`` to a value; the ``worst``
    column is recomputed from the three biases afterwards.
    """
    frame = settings_frame(_risk({}))
    frame = frame.assign(bias_all=0.92, bias_q1=0.92, bias_top=0.92, mz=1.0)
    for (book, cs, calm, col), value in overrides.items():
        hit = (frame.book == book) & (frame.cs == cs) & (
            frame.calm.isna() if calm is None else frame.calm == calm)
        frame.loc[hit, col] = value
    frame["worst"] = (frame[["bias_all", "bias_q1", "bias_top"]] - 1).abs().max(axis=1)
    return frame


def test_rule2_scores_the_worst_group_not_the_average():
    lo = "LO minvar tradable"
    # (0, 2.5) is right on average but badly under-forecast at the stress end;
    # (0.15, off) is a little off everywhere and wins.
    frame = _rule2_frame({(lo, 0.0, 2.5, "bias_all"): 1.00,
                          (lo, 0.0, 2.5, "bias_top"): 1.20,
                          (lo, 0.15, None, "bias_all"): 0.97,
                          (lo, 0.15, None, "bias_q1"): 0.96,
                          (lo, 0.15, None, "bias_top"): 1.03})
    table, (cs, calm) = select_rule2(frame)
    assert cs == 0.15 and np.isnan(calm)
    assert table.iloc[0]["worst"] == pytest.approx(0.04)


def test_rule2_constraints_and_empty_winner():
    lo = "LO minvar tradable"
    frame = _rule2_frame({(lo, 0.0, 2.5, "bias_all"): 1.0, (lo, 0.0, 2.5, "bias_q1"): 1.0,
                          (lo, 0.0, 2.5, "bias_top"): 1.0, (lo, 0.0, 2.5, "mz"): 1.44})
    table, _ = select_rule2(frame)
    assert table.set_index(["cs", "calm"]).loc[(0.0, 2.5), "fails"] == "a"
    # (c): an LS book's all-weeks bias moves 0.05 further from 1 than the default's
    frame.loc[(frame.book == "LS minvar GE 1.25") & (frame.cs == 0.0)
              & (frame.calm == 2.5), "bias_all"] = 0.87
    frame.loc[(frame.book == lo) & (frame.cs == 0.0) & (frame.calm == 2.5), "mz"] = 1.0
    table, _ = select_rule2(frame)
    assert table.set_index(["cs", "calm"]).loc[(0.0, 2.5), "fails"] == "c"
    # every candidate row outside the MZ band: nothing is admissible
    frame.loc[frame.book == lo, "mz"] = 2.0
    table, winner = select_rule2(frame)
    assert winner is None and not table.winner.any()
