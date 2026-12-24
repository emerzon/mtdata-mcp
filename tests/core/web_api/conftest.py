"""Fixtures for the routes of the Web API, which call the real tools."""

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.utils.mt5 import mt5_connection

from ...levels._terminal import legs
from ._broker import Broker, local_client


@pytest.fixture
def broker(mt5_module, monkeypatch):
    """BTCUSD, which trades at any time, swings between 1000 and 1100. The last bid is 1050."""
    monkeypatch.setattr(mt5_connection, "connected", False)
    return Broker(legs([1_000, 1_100] * 20 + [1_050], bars=60), step=900).plug_in(mt5_module, monkeypatch)


@pytest.fixture
def client(monkeypatch):
    """A local program while no token is configured, whatever the developer's own .env says."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", WebApiRuntimeSettings)
    return local_client()
