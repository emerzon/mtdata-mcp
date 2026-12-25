"""Requests that regime_detect refuses, and which bars it reads."""

import pytest

from mtdata.core.regime import api

from ._market import STATISTICAL


@pytest.mark.parametrize("method", [*STATISTICAL, "all"])
def test_prices_are_no_input_for_statistical_methods(monkeypatch, method):
    """Half of 30 random walks had a "price regime" with high reliability."""
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: pytest.fail("asked the terminal"))
    answer = api.regime_detect(symbol="BTCUSD", method=method, target="price", json=True)
    assert answer["error_code"] == "invalid_target"
    assert f"method={method} looks at returns" in answer["error"]
