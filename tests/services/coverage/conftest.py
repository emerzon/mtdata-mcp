"""The tests in this folder run against a stand-in for MT5 that answers every call."""

import sys

import pytest

from ._helpers import _mt5_stub


@pytest.fixture(autouse=True)
def _answering_mt5(monkeypatch):
    monkeypatch.setitem(sys.modules, "MetaTrader5", _mt5_stub)
