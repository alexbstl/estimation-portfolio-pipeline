"""Session-wide test setup."""
import pytest

from pipeline.returns import macro_kalman


@pytest.fixture(autouse=True, scope="session")
def _macro_kalman_availability_acknowledged():
    """Mark macro_kalman's once-per-process availability warning as already given.

    Otherwise whichever test first runs the estimator fails under
    ``-W error::UserWarning`` for a known, documented limitation. The warning
    itself is tested in ``test_returns.py`` (``TestMacroAvailability``).
    """
    macro_kalman._availability_warned = True
    yield


def price_panel(daily_ret):
    """A daily price panel consistent with a synthetic daily return panel.

    ``run_walk_forward`` reads ``data["prices"]`` for the point-in-time
    eligibility rule (``BacktestSpec.eligibility``); the synthetic data dicts
    are built from returns, so this compounds them from 100, NaN wherever the
    return is NaN (no price that day).
    """
    return 100.0 * (1.0 + daily_ret.fillna(0.0)).cumprod().where(daily_ret.notna())


# The synthetic panels are a few years long at most, shorter than the default
# three-year history rule, so the walk-forward tests switch it off and let the
# window's own coverage test decide. The rule itself is tested in test_data.py.
from pipeline.specs.schema import EligibilitySpec  # noqa: E402

SHORT_PANEL = EligibilitySpec(min_history_weeks=None)
