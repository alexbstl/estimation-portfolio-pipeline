"""scripts/bucket_bias.py: per-VIX-bucket forecast bias on synthetic frames."""
import numpy as np
import pandas as pd

from pipeline import alpha_diagnostics as ad
from scripts.bucket_bias import bucket_table, load_pairs


def _pairs(scale_calm: float, n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Returns drawn at variance 1e-4 * scale, scale_calm in the calm half."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2014-01-03", periods=n, freq="W-FRI")
    ratio = pd.Series(np.linspace(0.5, 2.0, n), index=index)
    true_var = np.where(ratio < ratio.median(), 1e-4 * scale_calm, 1e-4)
    r = rng.standard_normal(n) * np.sqrt(true_var)
    return pd.DataFrame({"r": r, "s2": 1e-4, "vix_ratio": ratio}, index=index)


def test_calm_overforecast_shows_in_the_calm_bucket_only():
    pairs = _pairs(scale_calm=0.25)
    table = bucket_table(pairs, ad.vix_bucket_masks(pairs["vix_ratio"]))
    assert table.loc["All", "n"] == len(pairs)
    assert abs(table.loc["Q1 (calm)", "bias"] - 0.5) < 0.1     # sqrt(0.25)
    assert abs(table.loc["Q5 (stress)", "bias"] - 1.0) < 0.15
    assert table.loc["Q1 (calm)", "n"] == 100


def test_load_pairs_reads_the_first_held_week(tmp_path):
    index = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    folder = tmp_path / "LO_book" / "backtest"
    folder.mkdir(parents=True)
    diag = pd.DataFrame({"pred_var_port": [1e-4, 2e-4], "vix_ratio": [0.8, 1.2]},
                        index=index[[0, 2]])
    diag.to_parquet(folder / "risk_diagnostics.parquet")
    pd.DataFrame({"LO book_OOS": np.arange(6) / 100.0}, index=index).to_parquet(
        folder / "oos_returns.parquet")
    pairs = load_pairs(tmp_path, "LO book", rebalance_freq=2)
    assert list(pairs["r"]) == [0.01, 0.03]          # the week after each date
    assert list(pairs["s2"]) == [1e-4, 2e-4]
