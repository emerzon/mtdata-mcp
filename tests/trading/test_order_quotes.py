"""Which quotes are good enough for an order."""

import pytest

from tests.trading._broker import place, preview

BUY_WITH_LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
SELL_WITH_LEVELS = {"order_type": "SELL", "stop_loss": 1.105, "take_profit": 1.09}


@pytest.mark.parametrize("order", [BUY_WITH_LEVELS, SELL_WITH_LEVELS])
def test_an_order_needs_no_spread(broker, order):
    """A quarter of the quotes of EURUSD in quiet minutes have bid = ask, and every order failed at such a moment."""
    broker.quote(1.1, 1.1)
    shown = preview(**order)
    assert shown["preview_ok"] is True and shown["spread_pips"] == 0
    assert place(**order)["success"] is True


@pytest.mark.parametrize("bid, ask", [(1.1, 1.0999), (1.1, 0.0), (0.0, 1.1)])
def test_a_crossed_or_one_sided_quote_stops_an_order(broker, bid, ask):
    broker.quote(bid, ask)
    assert preview(**BUY_WITH_LEVELS)["preview_ok"] is False
    assert place(**BUY_WITH_LEVELS)["success"] is False and not broker.sent


def test_a_price_that_the_terminal_does_not_update_is_named(broker, monkeypatch):
    """The answer said: 'The last quote of EURUSD is 0s old. Orders need one of the last 60 s.'"""
    broker.add("GBPUSD", price=1.3)  # Its quotes show that the clock is right.
    current = broker.symbol_info_tick

    def outdated(name):
        tick = current(name)
        return tick._replace(time=tick.time - 90, time_msc=tick.time_msc - 90_000) if name == "EURUSD" else tick

    monkeypatch.setattr(broker, "symbol_info_tick", outdated)
    for answer in (preview(**BUY_WITH_LEVELS), place(**BUY_WITH_LEVELS)):
        assert answer["error_code"] == "quote_stale" and "newer quotes have arrived" in answer["error"]
    assert not broker.sent


def test_two_different_quotes_of_the_same_moment_stop_an_order(broker, monkeypatch):
    """Only the preview compared the cached quote with the last tick. The live order went out at either price."""
    cached = broker.symbol_info_tick
    monkeypatch.setattr(broker, "symbol_info_tick", lambda name: (tick := cached(name))._replace(
        bid=tick.bid + 0.0003, ask=tick.ask + 0.0003,
    ))
    for answer in (preview(**BUY_WITH_LEVELS), place(**BUY_WITH_LEVELS)):
        assert (answer["success"], answer["error_code"]) == (False, "quote_source_conflict")
    assert not broker.sent
