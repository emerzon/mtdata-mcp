import pytest

from ._market import NOW, Market


@pytest.fixture
def market(monkeypatch):
    """Open a made-up market at a given moment. MT5 keeps New York time plus 7 hours, as with most forex brokers."""

    def open_market(now: str = NOW) -> Market:
        return Market(now).install(monkeypatch, server_tz="America/New_York+7")

    return open_market


@pytest.fixture(params=["oldest bar", "error"])
def before_history(monkeypatch, request):
    """What MT5 answers for a time before its history."""
    monkeypatch.setattr(Market, "fails_before_history", request.param == "error")
    return request.param
