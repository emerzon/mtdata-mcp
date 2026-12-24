import pytest

from ._market import NOW, Market


@pytest.fixture
def market(monkeypatch):
    """Open a made-up market at a given moment. MT5 keeps New York time plus 7 hours, as with most forex brokers."""

    def open_market(now: str = NOW) -> Market:
        return Market(now).install(monkeypatch, server_tz="America/New_York+7")

    return open_market
