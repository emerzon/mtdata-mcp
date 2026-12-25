import pytest

from ._market import add_bars


@pytest.fixture
def market(broker):
    """The made-up broker with EURUSD at 1.10000 / 1.10010, and hours that move by 0.1% on average."""
    return add_bars(broker)
