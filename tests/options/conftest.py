import pytest

from ._formulas import black_price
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


@pytest.fixture
def quoted_market(market):
    """The same for 17 and 31 days, with quotes at a volatility of 30%, to which a model can be fitted."""
    market.chains = {
        day: [
            contract(side, float(strike), bid=price - 0.05, ask=price + 0.05)
            for strike in range(170, 300, 5) for side in ("call", "put")
            for price in [black_price(230.5, strike, days / 365, 0.3, side=side) + 0.06]
        ]
        for day, days in (("2026-12-18", 17), ("2027-01-01", 31))
    }
    return market
