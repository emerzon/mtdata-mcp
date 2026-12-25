import pytest

from tests.services.wait_event._broker import Broker


@pytest.fixture
def broker(monkeypatch) -> Broker:
    """A made-up broker on Wednesday, 18 March 2026, 12:00 UTC. Give it quotes with ``tape`` or ``path``."""
    return Broker().install(monkeypatch)
