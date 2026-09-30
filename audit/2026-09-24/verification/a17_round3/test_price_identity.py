"""Independent post-fix expectations for A17-R4; temporary synthetic data only.

The historical round-two test deliberately asserted the old collision before
exposing its consequences. These expectations require the repaired behavior.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_fundamentals import _returns_panel, _prices_panel, _annual_fundamentals, _constituents, TICKERS
from pipeline import run_manifest as rm
from pipeline.estimation.factor_models import CharacteristicFactorModel


def inputs():
    weekly = _returns_panel()
    return {"weekly_ret": weekly, "daily_ret": weekly, "prices": _prices_panel(weekly.index),
            "benchmark_weekly_ret": weekly[["T00"]].rename(columns={"T00": "SPY"}),
            "constituents": _constituents(TICKERS), "fundamentals": _annual_fundamentals(TICKERS),
            "universe": TICKERS}


def model(data, cache, styles, timing):
    result = CharacteristicFactorModel(n_factors=0, styles=styles, industries=False, exposure_timing=timing)
    result.prepare(data, cache=cache)
    return result


@pytest.mark.parametrize("styles", [["size"], ["value"], ["earnings_yield"], ["payout"]])
@pytest.mark.parametrize("timing", ["contemporaneous", "lagged"])
def test_price_only_update_rekeys_and_warm_equals_cold(tmp_path, styles, timing):
    data = inputs()
    date = data["weekly_ret"].index[-1]
    cache = rm.fit_cache(tmp_path / "warm")
    old = model(data, cache, styles, timing)
    old_X = old._panel(date).X.copy()
    changed = {**data, "prices": data["prices"].copy()}
    changed["prices"]["T00"] *= 2
    warm = model(changed, cache, styles, timing)
    cold = model(changed, rm.fit_cache(tmp_path / "cold"), styles, timing)
    assert old.panel_key(date, timing=timing) != warm.panel_key(date, timing=timing)
    assert not np.allclose(old_X, cold._panel(date).X)
    np.testing.assert_allclose(warm._panel(date).X, cold._panel(date).X, rtol=1e-12, atol=1e-12)
    # Preparing the same instance again must also discard its memoized digests.
    old.prepare(changed, cache=cache)
    assert old.panel_key(date, timing=timing) == warm.panel_key(date, timing=timing)


def test_previous_week_price_change_invalidates_cached_lagged_panel(tmp_path):
    data = inputs()
    date, previous = data["weekly_ret"].index[-1], data["weekly_ret"].index[-2]
    cache = rm.fit_cache(tmp_path / "warm")
    old = model(data, cache, ["size", "value"], "lagged")
    old._panel(date)
    changed = {**data, "prices": data["prices"].copy()}
    changed["prices"].loc[previous, "T00"] *= 2
    warm = model(changed, cache, ["size", "value"], "lagged")
    cold = model(changed, rm.fit_cache(tmp_path / "cold"), ["size", "value"], "lagged")
    assert old.panel_key(date) == warm.panel_key(date)
    assert old.panel_key(date, timing="lagged") != warm.panel_key(date, timing="lagged")
    assert not np.allclose(old._panel(date).X, cold._panel(date).X)
    np.testing.assert_allclose(warm._panel(date).X, cold._panel(date).X, rtol=1e-12, atol=1e-12)
