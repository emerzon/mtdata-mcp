import pytest

from tests.services.news._feed import Feed


@pytest.fixture
def feed(monkeypatch):
    """The news tool on made-up providers. It is 2 December 2026, 15:00 UTC."""
    return Feed(monkeypatch)
