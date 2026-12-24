from datetime import datetime
from zoneinfo import ZoneInfo

import finvizfinance.util
import pytest

from mtdata.services.finviz import client
from tests.services.finviz._site import Site


@pytest.fixture
def site(monkeypatch):
    """finviz.com for one test: what it serves is put into ``site.pages``."""
    if not hasattr(finvizfinance.util, "set_session"):
        pytest.fail("These tests need the finvizfinance version of pyproject.toml. Run: pip install -e .")
    monkeypatch.setattr(client, "_closed_until", 0.0)
    client._pages.clear()
    stand_in = Site()
    finvizfinance.util.set_session(stand_in)
    yield stand_in
    finvizfinance.util.set_session(None)
    client._pages.clear()


@pytest.fixture
def new_york(monkeypatch):
    """Sets the clock of the Finviz tools, for example ``new_york("2026-12-22 10:00")``."""

    def set_time(text: str) -> None:
        moment = datetime.fromisoformat(text).replace(tzinfo=ZoneInfo("America/New_York"))
        monkeypatch.setattr("mtdata.services.finviz.dates.finviz_now", lambda: moment)

    return set_time
