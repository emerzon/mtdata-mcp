"""The short answer to a live order: what was asked for and what came of it, each thing once. Full detail has the rest."""

import pytest

from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, LOST, Broker, codes

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
ORDERS = {
    "BUY": LEVELS,
    "BUY_LIMIT": {**LEVELS, "price": 1.099, "expiration": "DAY"},
    "BUY_STOP_LIMIT": {**LEVELS, "price": 1.103, "stop_limit_price": 1.102},
}
WAITS = {"ticket": 1001, "volume": 0.1, **LEVELS, "order_status": "working", "magic": 234000, "comment": "mine"}
SHORT = {
    "BUY": {
        "ticket": 1001, "volume": 0.1, "price": 1.1001, "slippage_points": 0.0, **LEVELS, "risk_currency": 51.0,
        "magic": 234000, "comment": "mine", "deal": 1002,
    },
    "BUY_LIMIT": {**WAITS, "price": 1.099, "expiration": "2026-12-22T22:00:00Z"},
    "BUY_STOP_LIMIT": {**WAITS, "price": 1.103, "stop_limit_price": 1.102, "expiration": "GTC"},
}
ALWAYS = {"success", "symbol", "order_type", "dry_run", "order_sent", "warnings", "request_id", "correlation_id", "source"}


def live(kind="BUY", form=json_answer, **more):
    return form("trade_place", **{
        "symbol": "EURUSD", "volume": 0.1, "order_type": kind, "comment": "mine", "dry_run": False,
        **ORDERS.get(kind, {}), **more,
    })


@pytest.mark.parametrize("kind", ORDERS)
def test_a_live_order_is_answered_in_short_with_the_names_of_the_request(broker, kind):
    """1,300 characters with four names for the volume and three for the ticket, but neither BUY nor the end of the order."""
    answer = live(kind)
    assert {name: value for name, value in answer.items() if name not in ALWAYS} == SHORT[kind]
    assert (answer["success"], answer["order_type"], answer["order_sent"]) == (True, kind, True)
    assert codes(answer) == ["guardrails_not_configured"]


@pytest.mark.parametrize("kind", ORDERS)
def test_the_text_of_a_live_order_is_no_longer_than_that_of_a_preview(broker, kind):
    shown, done = live(kind, text_answer, dry_run=True), live(kind, text_answer)
    assert len(done) < 620 and len(done) <= len(shown)


def lose_the_stop(broker):
    broker.takes_levels, broker.refuses = False, lambda request: 10016 if request["action"] == broker.TRADE_ACTION_SLTP else 0


def fill_a_part(broker):
    broker.depth = 0.04


SITUATIONS = {
    "nothing special": lambda broker: None, "a part": fill_a_part, "no stop": lose_the_stop,
    "refused": lambda broker: broker.replies.append(broker.TRADE_RETCODE_REJECT),
    "lost": lambda broker: broker.replies.append(LOST),
    "queued": lambda broker: broker.replies.append(broker.TRADE_RETCODE_PLACED),
}


@pytest.mark.parametrize("situation", SITUATIONS)
@pytest.mark.parametrize("kind", ["BUY", "BUY_LIMIT"])
def test_full_detail_has_the_same_facts_and_more(kind, situation):
    answers = []
    for detail in ("compact", "full"):
        with pytest.MonkeyPatch.context() as patch:
            broker = Broker().add().install(patch)
            SITUATIONS[situation](broker)
            answers.append(live(kind, detail=detail))
    short, full = ({name: value for name, value in answer.items() if name not in ("request_id", "correlation_id", "source")}
                   for answer in answers)
    assert {name: full.get(name) for name in short} == short and len(full) > len(short)


@pytest.mark.parametrize("situation, shown", [
    ("a part", {
        "error_code": "partially_filled", "volume": 0.04, "unfilled_volume": 0.06, "retcode": 10010, "risk_currency": 20.4,
    }),
    ("no stop", {
        "error_code": "protection_not_applied", "protection_status": "auto_closed_after_sl_tp_fail", "ticket": 1001,
    }),
    ("refused", {"error_code": "request_rejected", "retcode": 10006, "order_accepted": False}),
    ("queued", {"error_code": "order_queued", "execution_status": "queued", "volume": 0.0, "unfilled_volume": 0.1}),
])
def test_what_went_wrong_is_in_the_short_answer(broker, situation, shown):
    SITUATIONS[situation](broker)
    answer = live()
    assert answer["success"] is False and answer.items() >= shown.items(), answer


def test_the_levels_are_those_of_the_terminal(broker):
    """sl_tp_result has shown that the broker chose another stop. Now only full detail has it."""
    def with_another_stop(request):
        done = broker.execute(request)
        broker._change(done.order, sl=1.0949)
        return done

    broker.replies = [with_another_stop]
    answer = live()
    assert (answer["stop_loss"], answer["take_profit"], answer["risk_currency"]) == (1.0949, 1.11, 52.0)
    assert answer["warnings"][0] == {
        "code": "broker_adjusted", "message": "The broker has set stop_loss 1.0949 instead of 1.095.",
    }


def test_a_position_that_has_no_stop_says_so(broker):
    answer = live(stop_loss=None, take_profit=None, require_stop_loss=False)
    assert answer["stop_loss"] is None and "take_profit" not in answer and "risk_currency" not in answer
    assert "no_stop_loss" in codes(answer)


def test_a_position_that_its_stop_has_closed_already_can_still_be_found(broker):
    """It has no ticket any more. In the history, its number is that of the order."""
    broker.on_send = lambda _request: broker.hit_stop(1001)
    answer = live()
    assert (answer["success"], answer["order"], answer["protection_status"]) == (True, 1001, "position_closed_already")
    assert answer["exit"]["price"] == 1.09499 and not {"ticket", "stop_loss", "risk_currency"} & answer.keys()


def test_on_a_netting_account_the_answer_shows_what_the_position_has_now(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5, sl=1.09)
    answer = live(stop_loss=None, take_profit=None)
    assert (answer["volume"], answer["position_volume"], answer["position_effect"]) == (0.1, 0.6, "increases")
    assert (answer["stop_loss"], answer["risk_currency"]) == (1.09, 101.0)  # of the part that this order has added
    answer = live("SELL", stop_loss=None, take_profit=None)
    assert (answer["volume"], answer["position_volume"], answer["stop_loss"]) == (0.1, 0.5, 1.09)
    assert "risk_currency" not in answer


def test_the_answer_to_a_repeated_key_uses_the_same_names(broker):
    first, again = live(idempotency_key="k"), live(idempotency_key="k")
    assert again["duplicate"] is True and "filled_volume" not in again
    for name in ("ticket", "order_type", "volume", "price", "deal", "idempotency_key"):
        assert again[name] == first[name], name
