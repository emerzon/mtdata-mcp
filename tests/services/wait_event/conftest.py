import pytest

from tests.services.wait_event._broker import Broker


@pytest.fixture
def broker(monkeypatch):
    """A broker on a Wednesday at noon, with EURUSD at 1.1 quoted every second."""
    return Broker().add("EURUSD").install(monkeypatch)
