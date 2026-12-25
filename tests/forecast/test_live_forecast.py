"""A live forecast knows the present price, although it learns from closed bars only."""

import numpy as np
import pytest

from mtdata.core.forecast import forecast_generate
from tests.services.candles._market import NOW, Market


@pytest.fixture
def market(monkeypatch):
    """Hourly bars of a forex pair, 30 minutes after the opening of the running one. It has moved by a given log change."""

    def open_market(moved=0.0, *, now=NOW):
        market = Market(now).install(monkeypatch, server_tz="America/New_York+7")
        rows = market.load("EURUSD", "H1", 80)
        running = np.flatnonzero(rows["time"] <= market.raw(market.now))[-1]
        last = rows["close"][running - 1]
        now = np.round(last * np.exp(moved), 5)
        rows["close"][running], rows["low"][running], rows["high"][running] = now, min(now, last), max(now, last)
        return last, now

    return open_market


def _ask(**settings):
    return forecast_generate(**{"symbol": "EURUSD", "timeframe": "H1", "horizon": 4, "json": True, **settings})


def test_the_present_price_stands_beside_the_last_close(market):
    last, now = market(0.0004)
    answer = _ask()
    assert (answer["last_price"], answer["current_price"]) == (last, now)
    assert list(answer).index("current_price") == list(answer).index("last_price") + 1
    assert answer["last_observation_time"] == "2026-12-22T15:00Z"


@pytest.mark.parametrize("now, settings", [
    (NOW, {"as_of": "2026-12-22T15:10Z"}), (NOW, {"end": "2026-12-22T15:10Z"}), ("2026-12-19 12:00", {}),
    (NOW, {"target_spec": {"column": "tick_volume"}}),
])
def test_forecasts_of_the_past_and_in_closed_markets_know_no_present_price(market, now, settings):
    market(0.0004, now=now)
    assert "current_price" not in _ask(**settings)


def test_a_price_that_has_left_the_range_of_the_running_bar_is_named(market):
    market(0.0005)
    assert "warnings" not in _ask()
    _, now = market(0.02)
    assert _ask()["warnings"][0]["message"].startswith(f"The price is {now} now. That is outside the range of the running bar")
