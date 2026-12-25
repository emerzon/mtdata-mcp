import pytest

from tests.core.market_scan._market import ScanMarket


@pytest.fixture
def market(monkeypatch):
    """Opens a market at a time in UTC. Its bars have one timeframe."""
    return lambda now="2026-12-22 15:30:20", timeframe="H1", **settings: ScanMarket(now, timeframe, **settings).install(monkeypatch)
