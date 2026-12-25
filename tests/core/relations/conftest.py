import gc

import pytest

from ._market import NOW, Market


@pytest.fixture
def market(monkeypatch):
    """A made-up market without symbols. MT5 keeps New York time plus 7 hours, as with most forex brokers."""
    # statsmodels tidies up the memory whenever it corrects p-values, which takes longer than the rest of a call.
    monkeypatch.setattr(gc, "collect", lambda *_: 0)

    def open_market(now: str = NOW) -> Market:
        return Market(now).install(monkeypatch, server_tz="America/New_York+7")

    return open_market
