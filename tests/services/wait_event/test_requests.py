"""What a wait can be asked for, how the watchers can be written, and which symbols are meant."""

import json

import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest
from tests.services.wait_event._broker import Broker

TOUCH = {"type": "price_touch_level", "level": 1.0}


def problem(answer: dict) -> tuple[str, str]:
    assert answer["success"] is False
    return answer["error_code"], answer["error"]


@pytest.mark.parametrize("request_, words", [
    ({}, "Provide exactly one of timeframe or max_wait_seconds."),
    ({"timeframe": "M1", "max_wait_seconds": 5}, "Do not combine timeframe with max_wait_seconds."),
    ({"symbol": "EURUSD", "max_wait_seconds": 5}, "add watch_for for a monitored duration wait"),
    ({"symbol": "EURUSD", "symbols": ["GBPUSD"], "timeframe": "M1"}, "symbol and symbols cannot be combined."),
    ({"max_wait_seconds": 5, "end_on": [{"type": "candle_close"}]}, "end_on requires a top-level timeframe"),
    ({"symbol": "EURUSD", "timeframe": "M1", "end_on": [{"type": "candle_close", "timeframe": "M5"}]},
     "end_on timeframes must match the top-level timeframe"),
    ({"symbols": [], "timeframe": "M1"}, "symbols"),
    ({"symbols": ["EURUSD", "eurusd"], "timeframe": "M1"}, "must be unique"),
    ({"symbols": [f"S{number}" for number in range(13)], "timeframe": "M1"}, "at most 12"),
])
def test_a_request_that_does_not_fit_together_says_so(broker, request_, words):
    code, text = problem(broker.ask(**{"symbol": None, **request_}))
    assert code == "wait_event_invalid_request" and words in text
    assert broker.passed == 0.0


@pytest.mark.parametrize("watcher, words", [
    ("price_touch_level", "level"),
    ({"symbol": "EURUSD"}, "missing 'type'"),
    ("price_level_touch", "unknown event type 'price_level_touch'"),
    ({"type": "sl_hit", "ticket": 5}, "watch_for.0.sl_hit.ticket: use position_ticket"),
    ({"type": "order_filled", "ticket": 5}, "watch_for.0.order_filled.ticket: use order_ticket"),
    ({"type": "sl_hit", "price": 5}, "sl_hit has no such field, but symbol, order_ticket, position_ticket, magic, side"),
    ({"type": "order_filled", "symbol": "USDJPY"}, "watch_for symbols must belong to the symbols basket"),
    ("{not json", "JSON is invalid"),
    ({"type": "tick_count_spike", "threshold_value": 2, "window": {"kind": "ticks", "value": 5}},
     "Ticks can only be counted in a window of minutes."),
])
def test_a_watcher_that_cannot_work_is_refused(broker, watcher, words):
    broker.add("GBPUSD")
    answer = broker.ask(None, symbols=["EURUSD", "GBPUSD"], timeframe="M1", watch_for=[watcher])
    code, text = problem(answer)
    assert code.startswith("wait_event_invalid") and words in text


def test_an_unknown_event_is_answered_with_the_names_of_all(broker):
    """'Use another supported type' did not help. The most similar name is a trap: that of stop_hit is tp_hit."""
    _, text = problem(broker.watch("stop_hit"))

    for name in ("sl_hit", "tp_hit", "stop_threat", "order_cancelled", "position_closed", "price_enter_zone", "tick_count_drought"):
        assert name in text
    assert "Did you mean" not in text
    for near, meant in (("order_canceled", "order_cancelled"), ("SL_HIT", "sl_hit"), ("position_close", "position_closed")):
        assert f"Did you mean {meant}?" in problem(broker.watch(near))[1]


@pytest.mark.parametrize("side", ["BUY", "buy", "Buy"])
def test_a_side_can_be_written_like_in_the_lists_of_positions(broker, side):
    broker.position(600)
    broker.position(601, side="sell")
    for ticket, after in ((601, 3), (600, 5)):
        broker.close(ticket, after=after)

    assert broker.watch({"type": "position_closed", "side": side})["position_ticket"] == 600


@pytest.mark.parametrize("event", [
    {"type": "price_enter_zone", "lower": float("nan"), "upper": 4},
    {"type": "price_enter_zone", "lower": 4, "upper": 4},
    {"type": "price_touch_level", "level": float("inf")},
    {"type": "price_touch_level", "level": 4, "tolerance": -1},
    {"type": "price_break_level", "level": 4, "confirm_ticks": True},
    {"type": "volume_spike", "threshold_value": True},
    {"type": "volume_spike", "threshold_value": 2, "window": {"kind": "ticks", "value": 1.5}},
    {"type": "volume_spike", "threshold_value": 2, "window": {"kind": "minutes", "value": 1e-9}},
])
def test_impossible_numbers_are_refused(event):
    with pytest.raises(ValidationError):
        WaitEventRequest(watch_for=[event], max_wait_seconds=1)


@pytest.mark.parametrize("key", ["order_ticket", "position_ticket", "magic"])
def test_tickets_are_whole_numbers_of_metatrader(key):
    largest = (1 << 64) - 1
    request = WaitEventRequest(max_wait_seconds=1, watch_for=[{"type": "order_filled", key: str(largest)}])
    assert getattr(request.watch_for[0], key) == largest
    for bad in ("", True, 1.0, 3.9, largest + 1, -1):
        with pytest.raises(ValidationError):
            WaitEventRequest(max_wait_seconds=1, watch_for=[{"type": "order_filled", key: bad}])


def test_a_price_needs_a_symbol(broker):
    code, text = problem(broker.watch(TOUCH, symbol=None))
    assert code == "wait_event_invalid_watch_spec" and "symbol" in text


@pytest.mark.parametrize("watchers", [
    ["order_cancelled"], "order_cancelled", [{"type": "order_cancelled"}], {"type": "order_cancelled"},
    json.dumps([{"type": "order_cancelled"}]), [json.dumps({"type": "order_cancelled"})],
])
def test_watchers_can_be_names_objects_or_json(broker, watchers):
    broker.order(700)
    broker.finish(700, after=5)
    assert broker.ask(max_wait_seconds=10, watch_for=watchers)["event"] == "order_cancelled"


@pytest.mark.parametrize("watchers", [
    None, [], {}, [{}], ["candle_close"], ["M5"], [{"timeframe": "M5"}], [{"type": "candle_close", "timeframe": "M5"}],
])
def test_without_a_real_watcher_a_timeframe_waits_for_the_candle_only(broker, watchers):
    broker.path("EURUSD", {0: 1.1})
    broker.position(600)
    broker.close(600, after=5, reason="SL")

    answer = broker.ask(timeframe="M5", watch_for=watchers)

    assert (answer["status"], broker.passed) == ("boundary_reached", pytest.approx(301.0, abs=0.2))
    assert "matched" not in answer
    assert not broker.reads["positions_get"]


def test_a_watcher_without_a_symbol_watches_the_whole_basket(broker):
    for name in ("GBPUSD", "USDJPY"):
        broker.add(name)
    broker.order(700, symbol="USDJPY")
    broker.finish(700, after=5)

    answer = broker.ask(None, symbols=["eurusd", " gbpusd "], max_wait_seconds=10, watch_for=["order_cancelled"], detail="full")

    assert answer["status"] == "timeout"
    assert [watcher["symbol"] for watcher in answer["criteria"]["watch_for"]] == ["EURUSD", "GBPUSD"]


@pytest.mark.parametrize("asked", ["EUR/USD", "eur/usd", "eurusd", "EURUSD"])
@pytest.mark.parametrize("watchers", [{"max_wait_seconds": 10, "watch_for": [TOUCH]}, {"timeframe": "M1"}])
def test_other_spellings_of_a_symbol_are_understood(broker, asked, watchers):
    """Other tools took EUR/USD, and this one did not find it."""
    broker.path("EURUSD", {0: 1.1, 5: 0.9})
    assert broker.ask(asked, **watchers)["symbol"] == "EURUSD"


@pytest.mark.parametrize("name, asked", [("EURUSDm", "EURUSDm"), ("US500.cash", "US500.CASH")])
def test_the_answer_spells_a_symbol_like_the_broker(monkeypatch, name, asked):
    broker = Broker().add(name, path="Other").install(monkeypatch)
    broker.path(name, {0: 1.1, 5: 0.9})

    answer = broker.ask(None, symbols=[asked], max_wait_seconds=10, watch_for=[{**TOUCH, "symbol": asked.upper()}])

    assert (answer["symbol"], answer["symbols"]) == (name, [name])


@pytest.mark.parametrize("request_", [
    {"timeframe": "M1"}, {"max_wait_seconds": 5, "watch_for": ["order_filled"]},
])
def test_an_unknown_symbol_is_refused_before_anything_is_waited_for(broker, request_):
    answer = broker.ask(None, symbols=["EURUSD", "EURUSX"], **request_)

    assert problem(answer) == ("symbol_not_found", "MetaTrader does not know the symbol EURUSX.")
    assert answer["details"]["did_you_mean"][0]["symbol"] == "EURUSD"
    assert broker.passed == 0.0


def test_hidden_symbols_are_hidden_again(broker):
    broker.add("GBPUSD", visible=False)
    broker.ask("GBPUSD", timeframe="M1")
    assert not broker.symbols["GBPUSD"].visible

    broker.add("NOTFOUND", visible=False)
    select = broker.symbol_select
    broker.symbol_select = lambda name, enable=True: name != "NOTFOUND" and select(name, enable)
    answer = broker.ask(None, symbols=["GBPUSD", "NOTFOUND"], timeframe="M1")
    assert problem(answer)[0] == "wait_event_symbol_unavailable"
    assert not broker.symbols["GBPUSD"].visible


def test_a_terminal_that_cannot_be_reached_is_named(broker):
    broker.terminal_info = lambda: None
    broker.initialize = lambda *_args, **_kwargs: False
    assert problem(broker.ask(timeframe="M1"))[0] == "mt5_connection_error"
