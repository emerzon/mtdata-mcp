import pytest

from ._providers import OptionMarket, contract


@pytest.fixture
def market(monkeypatch):
    """AAPL at 230 with calls and puts from 210 to 250 for two expirations, 17 and 45 days away."""
    market = OptionMarket(monkeypatch)
    market.chains = {
        day: [contract(side, strike) for strike in (210.0, 220.0, 230.0, 240.0, 250.0) for side in ("call", "put")]
        for day in ("2026-12-18", "2027-01-15")
    }
    return market
