"""What a wait can be asked for, how the watchers can be written, and which symbols are meant."""

import json

import pytest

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
    ({"type": "order_filled", "symbol": "USDJPY"}, "watch_for symbols must belong to the symbols basket"),
    ("{not json", "JSON is invalid"),
    ({"type": "tick_count_spike", "threshold_value": 2, "window": {"kind": "ticks"}, "baseline_window": {"kind": "ticks", "value": 60}},
     "requires a minutes window"),
])
def test_a_watcher_that_cannot_work_is_refused(broker, watcher, words):
    broker.add("GBPUSD")
    answer = broker.ask(None, symbols=["EURUSD", "GBPUSD"], timeframe="M1", watch_for=[watcher])
    code, text = problem(answer)
    assert code.startswith("wait_event_invalid") and words in text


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

    assert (answer["status"], broker.passed) == ("boundary_reached", 301.0)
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
