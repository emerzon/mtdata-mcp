"""Fixtures for the routes of the Web API, which call the real tools."""

import time

import numpy as np
import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.utils.mt5 import mt5_connection

from ._broker import Broker, local_client


def daily_swings(days: int = 25) -> np.ndarray:
    """Closes of 15 minutes. Each day goes from 1050 up to 1100, down to 1000 and back, and today does so until now.

    The pivot levels of the last day then meet the turning points at any time of day, so that there is a confluence.
    """
    def day(bars: int) -> np.ndarray:
        return np.interp(np.arange(1, bars + 1) / bars, (0, 1 / 4, 2 / 3, 1), (1_050, 1_100, 1_000, 1_050))

    return np.concatenate((np.tile(day(96), days), day(int(time.time() % 86_400 // 900) + 1)))


@pytest.fixture
def broker(mt5_module, monkeypatch):
    """BTCUSD, which trades at any time. The last bid is 1050."""
    monkeypatch.setattr(mt5_connection, "connected", False)
    monkeypatch.setattr("mtdata.core.mt5_gateway.terminal_is_running", lambda: True)
    return Broker(daily_swings(), step=900).plug_in(mt5_module, monkeypatch)


@pytest.fixture
def client(monkeypatch):
    """A local program while no token is configured, whatever the developer's own .env says."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", WebApiRuntimeSettings)
    return local_client()
