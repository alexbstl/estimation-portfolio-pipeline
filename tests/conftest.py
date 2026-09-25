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
