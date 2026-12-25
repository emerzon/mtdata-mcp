import pytest

from ._market import add_bars


@pytest.fixture
def market(broker, monkeypatch):
    """The made-up broker with EURUSD at 1.10000 / 1.10010, and hours that move by 0.1% on average."""
    read = broker.history_deals_get
    # The package takes a group of symbols, too. The code checks the symbol of each deal again.
    monkeypatch.setattr(broker, "history_deals_get", lambda *window, group=None, **selector: read(*window, **selector))
    return add_bars(broker)
