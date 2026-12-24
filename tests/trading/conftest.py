import pytest

from tests.trading._broker import Broker


@pytest.fixture
def broker(monkeypatch):
    """A made-up broker with EURUSD at 1.10000 / 1.10010, a hedging account of 10,000 USD, and no keys in use."""
    from mtdata.core.trading.use_cases import common

    common._TRADE_IDEMPOTENCY_STORE.clear()
    return Broker().add().install(monkeypatch)
