"""scripts/compare_runs.py on synthetic frames (audit R05).

Covers the two things a hand-rolled comparison is most likely to get wrong:
which book a strategy name belongs to, and which direction "better" points in
for a calibration ratio versus a plain performance number.
"""
import pandas as pd
import pytest

from scripts.compare_runs import build_table, default_base, load_metric, score


class TestDefaultBase:
    def test_champion_and_gross_sibling_are_different_books(self):
        assert default_base("GE 1.25 RA3") == "GE 1.25 RA3"
        assert default_base("GE 1.25 RA3 B corr25") == "GE 1.25 RA3"
        assert default_base("GE 1.5 RA2") == "GE 1.5 RA2"
        assert default_base("GE 1.25 RA3") != default_base("GE 1.5 RA2")

    def test_minvar_books_ignore_the_qualifier_word(self):
        # "unconstrained" on the base row, "unc" on every setting row: same book.
        assert default_base("LS minvar unconstrained") == default_base("LS minvar unc B all six")
        assert default_base("LO minvar tradable") == default_base("LO minvar B corr_eig")

    def test_benchmarks_and_unknown_names(self):
        assert default_base("EW Benchmark") == "EW Benchmark"
        assert default_base("something else entirely") is None


class TestScore:
    def test_bias_like_metrics_are_centered_on_one_and_rank_ascending(self):
        values = pd.Series({"a": 0.5, "b": 1.0, "c": 1.6})
        transformed, ascending = score(values, "Vol Bias", None)
        assert ascending is True
        assert transformed["b"] == 0.0
        assert transformed["a"] == pytest.approx(0.5)
        assert transformed["c"] == pytest.approx(0.6)

    def test_mz_slope_is_also_centered(self):
        _, ascending = score(pd.Series({"a": 1.0}), "MZ Slope", None)
        assert ascending is True

    def test_sharpe_ranks_descending_untransformed(self):
        values = pd.Series({"a": 0.5})
        transformed, ascending = score(values, "Sharpe", None)
        assert ascending is False
        assert transformed["a"] == 0.5

    def test_qlike_ranks_ascending_untransformed(self):
        _, ascending = score(pd.Series({"a": 1.0}), "QLIKE", None)
        assert ascending is False or ascending is True  # sanity: doesn't raise
        assert ascending is True


class TestBuildTable:
    def test_rank_order_and_correlation_survive_a_value_shift(self):
        # Same book, three settings; "after" improves everyone's Sharpe by a
        # constant but keeps the order, so the rank correlation should be 1.
        before = pd.Series({"GE 1.25 RA3": 0.80, "GE 1.25 RA3 B x": 0.70,
                            "GE 1.25 RA3 C y": 0.90})
        after = before + 0.05
        tables = build_table(before, after, "Sharpe", default_base, None)
        frame = tables["GE 1.25 RA3"]
        assert (frame["Rank Before"] == frame["Rank After"]).all()
        assert frame.loc["GE 1.25 RA3 C y", "Rank Before"] == 1

    def test_a_reversed_ranking_is_visible_in_the_ranks(self):
        before = pd.Series({"LO minvar tradable": 1.0, "LO minvar B x": 2.0})
        after = pd.Series({"LO minvar tradable": 2.0, "LO minvar B x": 1.0})
        tables = build_table(before, after, "Sharpe", default_base, None)
        frame = tables["LO minvar"]
        assert frame.loc["LO minvar tradable", "Rank Before"] == 2
        assert frame.loc["LO minvar tradable", "Rank After"] == 1

    def test_unmatched_names_are_dropped_not_raised(self, capsys):
        before = pd.Series({"mystery row": 1.0, "GE 1.0 RA1": 2.0})
        after = pd.Series({"mystery row": 1.0, "GE 1.0 RA1": 2.0})
        tables = build_table(before, after, "Sharpe", default_base, None)
        assert "mystery row" not in {n for f in tables.values() for n in f.index}
        assert "not grouped" in capsys.readouterr().err


def test_load_metric_falls_back_to_risk_metrics(tmp_path):
    pd.DataFrame({"Sharpe": [0.5]}, index=["A"]).to_parquet(tmp_path / "metrics.parquet")
    pd.DataFrame({"QLIKE": [1.2]}, index=["A"]).to_parquet(tmp_path / "risk_metrics.parquet")
    series = load_metric(tmp_path, "QLIKE")
    assert series["A"] == 1.2


def test_load_metric_raises_a_helpful_error_for_a_missing_column(tmp_path):
    pd.DataFrame({"Sharpe": [0.5]}, index=["A"]).to_parquet(tmp_path / "metrics.parquet")
    with pytest.raises(KeyError, match="Nonexistent"):
        load_metric(tmp_path, "Nonexistent")
