"""What the answer of a wait says, in JSON and as text."""

import json
from pathlib import Path

import pytest

from mtdata.core.data import wait_event

STOP = {"event", "position_ticket", "position_side", "closed_volume", "remaining_volume", "price", "profit", "event_time_utc"}
PRICE = {"bid", "ask"}
WAIT = {"success", "status", "matched", "symbol", "waited_seconds", "source"}


@pytest.fixture
def broker(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.position(600)
    return broker


def test_an_event_is_told_once_with_the_numbers_that_matter(broker):
    broker.close(600, after=5.9, reason="SL", price=1.0949, profit=-51.0)

    answer = broker.watch("sl_hit")

    assert set(answer) == WAIT | PRICE | STOP | {"reason"}
    assert (answer["success"], answer["status"], answer["matched"]) == (True, "matched", True)
    assert (answer["event_time_utc"], answer["waited_seconds"]) == (broker.time(5.9, "milliseconds"), 6.0)


def test_the_full_answer_adds_what_was_asked_and_all_events_of_the_moment(broker):
    broker.position(601)
    for ticket in (600, 601):
        broker.close(ticket, after=5.9, reason="SL")

    answer = broker.watch("sl_hit", detail="full")

    assert [event["position_ticket"] for event in answer["events"]] == [600, 601]
    assert "also" not in answer
    assert answer["criteria"] == {
        "watch_for": [{"type": "sl_hit", "symbol": "EURUSD"}], "accept_preexisting": False,
    }
    assert (answer["polls"], answer["started_at_utc"], answer["observed_at_utc"]) == (
        13, broker.time(0, "milliseconds"), broker.time(6, "milliseconds"),
    )
    assert answer["meta"]["freshness"][0]["status"] == "live"


def test_the_short_answer_names_the_other_events_of_the_moment(broker):
    """Two targets were hit by the same tick, and the answer had only one of them. The next wait does not tell the other."""
    broker.add("GBPUSD")
    broker.position(601)
    broker.position(602, symbol="GBPUSD")
    broker.order(700)
    for ticket in (600, 601, 602):
        broker.close(ticket, after=5.9, reason="TP")
    broker.finish(700, after=5.9)

    answer = broker.watch("tp_hit", "position_closed", {"type": "tp_hit", "magic": 0}, "order_cancelled", symbol=None)

    assert (answer["event"], answer["position_ticket"], answer["symbol"]) == ("tp_hit", 600, "EURUSD")
    assert answer["also"] == [
        {"event": "tp_hit", "position_ticket": 601}, {"event": "tp_hit", "symbol": "GBPUSD", "position_ticket": 602},
        {"event": "position_closed", "position_ticket": 600}, {"event": "position_closed", "position_ticket": 601},
        {"event": "position_closed", "symbol": "GBPUSD", "position_ticket": 602},
        {"event": "order_cancelled", "order_ticket": 700},
    ]


def test_levels_that_are_reached_at_once_are_told_apart(broker):
    broker.path("EURUSD", {0: 1.0840, 5: 1.0870})
    levels = [{"type": "price_touch_level", "level": level} for level in (1.0850, 1.0860)]

    answer = broker.watch(*levels)

    assert (answer["level"], answer["also"]) == (1.0850, [{"event": "price_touch_level", "level": 1.0860}])
    assert "also" not in broker.ask(max_wait_seconds=0, watch_for=levels[:1], accept_preexisting=True)


@pytest.mark.parametrize("watchers", [["sl_hit", "position_closed"], ["position_closed", "sl_hit"]])
def test_the_first_watcher_decides_which_of_several_events_is_told(broker, watchers):
    broker.close(600, after=5.9, reason="SL")

    answer = broker.watch(*watchers, detail="full")

    assert answer["event"] == watchers[0]
    assert [event["event"] for event in answer["events"]] == watchers


@pytest.mark.parametrize("name", [
    "trader", "agent_intraday_trend", "agent_liquidity_scalper", "agent_range_reversion", "agent_risk_supervisor",
])
def test_the_wait_of_every_prompt_names_a_stop(broker, name):
    """MetaTrader closes the position with an order of its own. The supervisor was told of a new order to sell."""
    text = (Path(__file__).parents[3] / f"prompts/{name}.md").read_text(encoding="utf-8")
    watchers, _ = json.JSONDecoder().raw_decode(text, text.index("watch_for=") + len("watch_for="))
    broker.close(600, after=5.2, reason="SL")

    answer = broker.ask(timeframe="M5", watch_for=watchers)

    assert (answer["event"], answer["reason"], broker.passed) == ("position_closed", "stop_loss", 5.5)


def test_a_wait_without_an_event_says_how_long_it_was_and_what_to_do(broker):
    answer = broker.watch("sl_hit", seconds=10)

    assert set(answer) == {
        "success", "status", "error", "error_code", "request_id", "symbol", "waited_seconds", "max_wait_seconds",
        "remediation",
    }
    assert (answer["success"], answer["status"], answer["error_code"]) == (False, "timeout", "wait_event_timeout")
    assert (answer["waited_seconds"], answer["max_wait_seconds"]) == (10.0, 10.0)
    assert answer["error"] == "None of the watched events happened within 10 s."


@pytest.mark.parametrize("watchers, extra", [({}, set()), ({"watch_for": [{"type": "sl_hit"}]}, {"matched"})])
def test_the_end_of_a_candle_is_a_success_also_while_watching(broker, watchers, extra):
    """'Until the candle closes or the stop is hit' is the normal use. It failed, and the answer had no candle."""
    answer = broker.ask(timeframe="M1", **watchers)

    assert set(answer) == WAIT - {"matched"} | extra | PRICE | {"timeframe", "boundary_utc", "closed_candle"}
    assert (answer["success"], answer["status"]) == (True, "boundary_reached")
    assert answer.get("matched") is (False if watchers else None)
    assert answer["boundary_utc"] == broker.time(60)
    assert set(answer["closed_candle"]) == {
        "open_time_utc", "open", "high", "low", "close", "tick_volume", "change_pct", "range_pct",
    }


def test_the_full_candle_adds_the_lowest_spread_and_the_time_of_the_broker(broker):
    answer = broker.ask(timeframe="M1", detail="full")

    assert (answer["closed_candle"]["spread_low"], answer["closed_candle"]["spread_low_points"]) == (0.0001, 10)
    assert answer["boundary_broker_time"] == "2026-03-18T15:01:00+03:00"


def test_a_timer_says_only_that_the_time_is_over(broker):
    answer = broker.ask(None, max_wait_seconds=5)
    assert answer == {"success": True, "status": "completed", "waited_seconds": 5.0}


def test_without_a_symbol_the_whole_account_is_watched(broker):
    broker.add("GBPUSD")
    broker.position(601, symbol="GBPUSD")
    broker.close(601, after=5, reason="SL")

    answer = broker.ask(None, timeframe="M5", watch_for=["position_closed"])

    assert (answer["symbol"], answer["reason"], broker.passed) == ("GBPUSD", "stop_loss", 5.0)


def test_a_wait_for_the_clock_needs_no_symbol(broker):
    answer = broker.ask(None, timeframe="M5")
    assert answer == {
        "success": True, "status": "boundary_reached", "timeframe": "M5", "boundary_utc": broker.time(300),
        "waited_seconds": 301.0,
    }
    assert not broker.reads["terminal_info"]


@pytest.mark.parametrize("stop, price", [(1.08487, 1.08493), (156.432, 156.441), (87654.32, 87655.01)])
def test_text_shows_every_digit_of_a_price(broker, stop, price):
    """Four digits made 1.085 of a stop at 1.08487, which is 1.3 pips away."""
    broker.positions.clear()
    broker.position(600, sl=stop)
    broker.path("EURUSD", {0: price})

    text = wait_event(
        symbol="EURUSD", max_wait_seconds=5, watch_for=[{"type": "stop_threat", "distance": 1.0}],
    )

    assert f"stop_price: {stop}" in text and f"current_price: {price}" in text
