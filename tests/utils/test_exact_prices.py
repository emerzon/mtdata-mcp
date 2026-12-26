"""The terminal returns some prices with a rounding error, such as 1.1160700000000001. The adapter takes it out."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.utils.mt5 import _with_exact_prices, mt5
from tests._terminal import HOUR, RATES, Served, Terminal

OFF = 1.1160700000000001


@pytest.fixture(params=["America/New_York+7", "UTC"])
def terminal(monkeypatch, request):
    """A terminal whose prices are off by the last digit, with a clock that needs a conversion, or none."""
    own_clock = {} if request.param != "UTC" else {"offset": lambda _epoch: 0.0}
    terminal = Terminal("2026-12-08 13:20", **own_clock).add("EURUSD", price=OFF)
    terminal.add_bars("EURUSD", terminal.TIMEFRAME_H1, [terminal.now - age * HOUR for age in range(60)])
    for field in ("open", "high", "low", "close"):
        terminal.bars["EURUSD", terminal.TIMEFRAME_H1][field] = OFF
    return terminal.install(monkeypatch, server_tz=request.param)


def test_bars_and_ticks_have_the_price_that_was_quoted(terminal):
    assert OFF != 1.11607
    for rows in (
        mt5.copy_rates_from("EURUSD", terminal.TIMEFRAME_H1, terminal.now, 5),
        mt5.copy_rates_from_pos("EURUSD", terminal.TIMEFRAME_H1, 0, 5),
    ):
        assert {field: set(rows[field].tolist()) for field in ("open", "high", "low", "close")} == dict.fromkeys(
            ("open", "high", "low", "close"), {1.11607},
        )
    for ticks in (
        mt5.copy_ticks_from("EURUSD", terminal.now - 60, 10, terminal.COPY_TICKS_ALL),
        mt5.copy_ticks_range("EURUSD", terminal.now - 60, terminal.now, terminal.COPY_TICKS_ALL),
    ):
        assert set(ticks["bid"].tolist()) == {1.11607}
        assert set(ticks["ask"].tolist()) == {1.11617}


def test_quotes_positions_orders_and_deals_have_it_too(terminal):
    opened = terminal.now - HOUR
    terminal.positions = [terminal.row("Position", ticket=1, time=opened, price_open=OFF, sl=OFF, tp=0.0, volume=0.07)]
    terminal.orders = [terminal.row("Order", ticket=2, time_setup=opened, price_open=OFF, sl=OFF, tp=1.2, type=2, state=1)]
    terminal.deals = [terminal.row("Deal", ticket=3, order=3, position_id=3, time=opened, price=OFF, profit=-1.1)]

    assert [mt5.symbol_info_tick("EURUSD").bid, mt5.symbol_info("EURUSD").bid] == [1.11607, 1.11607]
    position, = mt5.positions_get()
    assert (position.price_open, position.sl, position.tp, position.volume) == (1.11607, 1.11607, 0.0, 0.07)
    order, = mt5.orders_get()
    assert (order.price_open, order.sl, order.tp) == (1.11607, 1.11607, 1.2)
    deal, = mt5.history_deals_get(opened - 60, terminal.now)
    assert (deal.price, deal.profit) == (1.11607, -1.1)
    assert position.time == order.time_setup == deal.time == opened


def test_replies_the_order_book_and_the_last_close_have_it_too(terminal):
    """The price of a fill and the best bid of the book were shown with the error."""
    terminal.order_send = lambda _request: Served(retcode=10009, price=OFF, bid=OFF, ask=0.0, volume=0.07, order=5)
    reply = mt5.order_send({"symbol": "EURUSD"})
    assert (reply.retcode, reply.price, reply.bid, reply.ask, reply.volume, reply.order) == (10009, 1.11607, 1.11607, 0, 0.07, 5)
    terminal.order_send = lambda _request: None
    assert mt5.order_send({"symbol": "EURUSD"}) is None

    terminal.market_book_get = lambda _name: (Served(type=2, price=OFF, volume=3, volume_dbl=3.0),)
    level, = mt5.market_book_get("EURUSD")
    assert (level.type, level.price, level.volume_dbl) == (2, 1.11607, 3.0)
    terminal.market_book_get = lambda _name: None
    assert mt5.market_book_get("EURUSD") is None

    terminal.symbols["EURUSD"].session_close = OFF
    assert mt5.symbol_info("EURUSD").session_close == 1.11607


@pytest.mark.parametrize(("digits", "lowest", "highest"), [
    (5, 0.5, 2.0), (3, 80, 220), (2, 1_000, 120_000), (0, 1e6, 9e7), (8, 1e-6, 1e-3), (5, 1e-5, 2e5),
])
def test_every_price_becomes_the_decimal_that_a_level_would_have(digits, lowest, highest):
    rng = np.random.default_rng(0)
    quoted = np.array([float(f"{price:.{digits}f}") for price in rng.uniform(lowest, highest, 5_000)])
    rows = np.zeros(len(quoted), RATES)
    rows["low"] = np.choose(rng.integers(0, 3, len(quoted)), [quoted, np.nextafter(quoted, 0), np.nextafter(quoted, np.inf)])
    rows["high"] = quoted
    assert (rows["low"] != quoted).sum() > 3_000

    exact = _with_exact_prices(rows)
    assert (exact["low"] == quoted).all()
    assert (exact["high"] == quoted).all()


def test_an_absurd_price_does_not_round_the_others():
    rows = np.zeros(4, RATES)
    rows["low"] = [1.11607, 1e12, np.nan, np.inf]
    np.testing.assert_array_equal(_with_exact_prices(rows)["low"], [1.11607, 1e12, np.nan, np.inf])


def test_rows_that_must_not_be_changed_are_copied_and_other_answers_pass():
    rows = np.full(2, OFF, dtype=[("close", float)])
    rows.flags.writeable = False
    assert _with_exact_prices(rows)["close"].tolist() == [1.11607, 1.11607]
    assert rows["close"].tolist() == [OFF, OFF]
    for other in (None, [1, 2], SimpleNamespace(close=OFF)):
        assert _with_exact_prices(other) is other
