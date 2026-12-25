"""Changes of a ticket while the broker fills or closes it, or while another program changes it, too.

The terminal serves one program at a time, but others can act between any two calls of mtdata.
"""

import pytest

from tests.core._terminal import json_answer
from tests.trading._broker import BUY, SELL, close, codes, modify, place

WAITING = {
    "BUY_LIMIT": {"price": 1.09, "stop_loss": 1.085}, "SELL_LIMIT": {"price": 1.11, "stop_loss": 1.115},
    "BUY_STOP": {"price": 1.11, "stop_loss": 1.105}, "SELL_STOP": {"price": 1.09, "stop_loss": 1.095},
}


def order(broker, kind="BUY_LIMIT", **more):
    ticket = place(order_type=kind, **{**WAITING.get(kind, {}), **more})["order"]
    broker.sent.clear()
    return ticket


def position(broker, side=BUY):
    return broker.open(side, 0.1, sl=1.095, tp=1.12) if side == BUY else broker.open(side, 0.1, sl=1.105, tp=1.08)


def between_the_looks(broker, monkeypatch, act, times=1):
    """Others act after mtdata has read the ticket, but before it looks at it again to send the change."""
    info, left = broker.symbol_info, [act] * times

    def symbol_info(name):
        if left:
            left.pop()()
        return info(name)

    monkeypatch.setattr(broker, "symbol_info", symbol_info)


# --- while the broker fills or closes it


@pytest.mark.parametrize("change", [{"stop_loss": 1.08}, {"price": 1.08, "stop_loss": 1.07}])
@pytest.mark.parametrize("beyond", [0.0, 0.0001])
def test_a_change_that_meets_the_fill_says_that_the_position_is_open(broker, change, beyond):
    """'Too close to the price to be changed. Wait until the price has moved.', while a position with the old stop opened."""
    ticket = order(broker)
    broker.meanwhile(lambda: broker.fill(ticket, 1.09 - beyond, takes=0.3))
    start, answer = broker.now, modify(ticket, **change)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "order_already_filled", True), answer
    assert f"position {ticket} (BUY 0.1 EURUSD) is open. Its stop loss is 1.085." in answer["error"]
    assert (answer["stop_loss"], len(broker.sent)) == (1.085, 1) and 0.3 <= broker.now - start < 1


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("kind", WAITING)
def test_a_new_stop_is_not_refused_because_of_a_price_that_nobody_changes(broker, kind, dry_run):
    """'price 465.06 must be below the ask 465.04', for a request that named only a stop."""
    ticket, price = order(broker, kind), WAITING[kind]["price"]
    broker.fill(ticket, price + (-1e-4 if kind in ("BUY_LIMIT", "SELL_STOP") else 1e-4), takes=0.3)
    answer = modify(ticket, stop_loss=1.08 if "BUY" in kind else 1.12, dry_run=dry_run)
    assert (answer["success"], answer["error_code"]) == (False, "order_being_filled") and not broker.sent
    assert answer["error"] == f"The market has reached the price {price} of pending order {ticket}, so the broker is filling it now."


def test_a_stop_limit_order_whose_trigger_is_reached_becomes_a_limit_order(broker):
    ticket = order(broker, "BUY_STOP_LIMIT", price=1.11, stop_limit_price=1.105, stop_loss=1.1)
    broker.quote(1.1101, 1.1102)
    answer = modify(ticket, stop_loss=1.09)
    assert answer["error_code"] == "order_being_triggered" and "becoming a BUY_LIMIT order at 1.105" in answer["error"]


@pytest.mark.parametrize("side, happens, change, level", [
    (BUY, "hit_stop", {"take_profit": 1.13}, "stop loss 1.095"), (SELL, "hit_stop", {"take_profit": 1.07}, "stop loss 1.105"),
    (BUY, "hit_target", {"stop_loss": 1.097}, "take profit 1.12"), (SELL, "hit_target", {"stop_loss": 1.103}, "take profit 1.08"),
])
def test_a_level_that_is_being_carried_out_is_no_wrong_level(broker, side, happens, change, level):
    """'stop_loss 61.1219 must be below the bid', for a request that named only a target. The stop had been reached."""
    ticket = position(broker, side)
    getattr(broker, happens)(ticket, takes=0.3)
    answer = modify(ticket, **change)
    assert (answer["success"], answer["error_code"], len(broker.sent)) == (False, "position_being_closed", 0)
    assert f"reached the {level} of position {ticket}" in answer["error"] and "trade_get_open" in answer["remediation"]


@pytest.mark.parametrize("change", [{"clear_stop_loss": True}, {"stop_loss": 1.09}, {"take_profit": 1.13}])
def test_a_change_that_meets_the_stop_says_that_the_position_is_closed(broker, change):
    """'Wait until the price has moved', while the broker was closing the position."""
    ticket = position(broker)
    broker.meanwhile(lambda: broker.hit_stop(ticket, takes=0.3))
    start, answer = broker.now, modify(ticket, **change)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "position_closed", True), answer
    assert f"Position {ticket}" in answer["error"] and "The change came too late." in answer["error"]
    assert broker.now - start == pytest.approx(0.5, abs=0.2) and len(broker.sent) == 1


@pytest.mark.parametrize("bid, code", [(1.0949, "position_being_closed"), (1.1, "order_frozen")])
def test_a_refusal_that_lasts_is_explained_after_a_second(broker, bid, code):
    """A broker can also freeze levels that are only close to the market."""
    ticket, broker.refuses = position(broker), lambda _request: broker.TRADE_RETCODE_FROZEN
    broker.meanwhile(lambda: broker.quote(bid, bid + 1e-4))
    start, answer = broker.now, modify(ticket, clear_stop_loss=True)
    assert (answer["success"], answer["error_code"], answer["retcode"]) == (False, code, 10029)
    assert broker.now - start == pytest.approx(1.0) and broker.book


@pytest.mark.parametrize("change, happens, code, words", [
    ({"price": 1.091}, "fill", "order_already_filled", "Its stop loss is 1.085"),
    ({"stop_loss": 1.097}, "hit_stop", "position_closed", "The change came too late"),
])
def test_a_change_that_comes_too_late_is_not_blamed_on_the_order(broker, change, happens, code, words):
    """'It does not take this type of order. Use another order type.', for an order that had just been filled."""
    ticket = order(broker) if "price" in change else position(broker)
    broker.meanwhile(lambda: getattr(broker, happens)(ticket))
    start, answer = broker.now, modify(ticket, **change)
    assert (answer["success"], answer["error_code"], answer["order_sent"], answer["retcode"]) == (False, code, True, 10013)
    assert words in answer["error"] and broker.now == start


def test_an_order_whose_position_is_closed_by_now_is_not_called_a_position(broker):
    """'Of a position, only stop_loss and take_profit can be changed.', for one that its stop had closed already."""
    ticket = order(broker)
    broker.meanwhile(lambda: (broker.fill(ticket), broker.hit_stop(ticket)))
    for request, sent in (({"stop_loss": 1.08}, True), ({"price": 1.08}, False)):
        answer = modify(ticket, **request)
        assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "position_closed", sent)
        assert f"Order {ticket} (BUY_LIMIT EURUSD) was filled at" in answer["error"]
        assert f"Position {ticket} (long EURUSD) was closed at" in answer["error"]


def test_the_risk_is_that_of_what_others_have_left_of_the_position(broker):
    ticket = position(broker)
    broker.on_send = lambda _request: (setattr(broker, "on_send", None), broker.execute({
        "action": broker.TRADE_ACTION_DEAL, "symbol": "EURUSD", "volume": 0.06, "type": SELL, "type_filling": 1, "position": ticket,
    }))
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["volume"], answer["risk_to_stop"]["after"]) == (0.04, 12.0) and broker.book[0][1] == 0.04


def test_a_position_that_is_stopped_out_during_the_change_is_named(broker):
    ticket = position(broker)
    broker.on_send = lambda _request: broker.hit_stop(ticket)
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "position_closed", True)
    assert "Nothing was sent" not in answer["error"]


def test_a_ticket_that_is_gone_and_not_in_the_history_yet_is_named_all_the_same(broker, monkeypatch):
    ticket = position(broker)
    broker.on_send = lambda _request: broker.hit_stop(ticket)
    monkeypatch.setattr(broker, "history_deals_get", lambda *_window, **_filters: ())
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["error_code"], answer["error"]) == (
        "position_closed", f"There is nothing left to change: position {ticket} is gone.",
    )


def test_an_order_that_is_filled_between_two_looks_is_found_as_a_position(broker, monkeypatch):
    """It was no position yet, and no order any more, so the answer spoke of a position with another ticket."""
    ticket, orders = order(broker), broker.orders_get

    def filled(**filters):
        monkeypatch.setattr(broker, "orders_get", orders)
        broker.fill(ticket)
        return orders(**filters)

    monkeypatch.setattr(broker, "orders_get", filled)
    answer = modify(ticket, stop_loss=1.08)
    assert (answer["success"], answer["new_stop_loss"]) == (True, 1.08) and broker.book[0][2] == 1.08


# --- while another program changes it


def test_what_another_program_has_just_set_is_not_undone(broker, monkeypatch):
    """The request had the target from before, and put it back. The answer said verified."""
    ticket = position(broker)
    between_the_looks(broker, monkeypatch, lambda: broker._change(ticket, tp=1.13))
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["take_profit"]) == (True, 1.13) and broker.book == [("BUY", 0.1, 1.097, 1.13)]
    assert len(broker.sent) == 1 and "changed_by_others" not in codes(answer)


@pytest.mark.parametrize("kind", ["position", "order"])
def test_a_ticket_that_changes_all_the_time_is_left_alone(broker, monkeypatch, kind):
    ticket = position(broker) if kind == "position" else order(broker)
    targets = iter((1.13, 1.14, 1.15))
    between_the_looks(broker, monkeypatch, lambda: broker._change(ticket, tp=next(targets)), times=3)
    answer = modify(ticket, stop_loss=1.08)
    assert (answer["success"], answer["error_code"], answer["retryable"]) == (False, f"{kind}_changed", True) and not broker.sent
    assert modify(ticket, stop_loss=1.08)["success"] is True


def test_a_change_of_the_other_level_right_afterwards_is_not_blamed_on_the_broker(broker):
    """After 1.6 s, the answer said that the broker had set other values than the ones that were asked for."""
    ticket = position(broker)
    broker.on_send = lambda _request: broker._change(ticket, tp=1.13)
    start, answer = broker.now, modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["verification_status"], answer["new_stop_loss"]) == (True, "verified", 1.097)
    assert answer["take_profit"] == 1.13 and "broker_adjusted" not in answer and broker.now == start
    assert [row["message"] for row in answer["warnings"] if row["code"] == "changed_by_others"] == [
        f"Another program has changed position {ticket} meanwhile: take_profit is 1.13, not 1.12.",
    ]


@pytest.mark.parametrize("kind", ["position", "order"])
def test_a_change_that_another_program_undoes_is_lost_and_not_late(broker, kind):
    """'The terminal does not show it yet', with the advice not to send it again. It never came."""
    ticket = position(broker) if kind == "position" else order(broker, take_profit=1.12)
    old = 1.095 if kind == "position" else 1.085
    broker.on_send = lambda _request: broker._change(ticket, sl=old, tp=1.13)
    answer = modify(ticket, stop_loss=1.08)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "change_overwritten", True)
    assert (answer["stop_loss"], answer["take_profit"]) == (old, 1.13) and f"stop_loss is {old}, not 1.08" in answer["error"]
    assert "broker_adjusted" not in answer
    broker.on_send = None
    assert modify(ticket, stop_loss=1.08)["verification_status"] == "verified"


# --- while a stop limit order is triggered


STOP_LIMIT = {"kind": "BUY_STOP_LIMIT", "price": 1.11, "stop_limit_price": 1.105, "stop_loss": 1.1}


def test_a_triggered_stop_limit_order_does_not_get_its_trigger_as_the_new_limit(broker, monkeypatch):
    """A new stop moved the limit up to the old trigger, where the order was filled at once, and the answer said verified."""
    ticket = order(broker, **STOP_LIMIT)
    between_the_looks(broker, monkeypatch, lambda: broker.trigger(ticket))
    answer = modify(ticket, stop_loss=1.09)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "order_changed", False)
    assert f"Order {ticket} is a BUY_LIMIT at 1.105 now, because its trigger was reached." in answer["error"] and not broker.sent
    assert modify(ticket, stop_loss=1.09)["success"] is True and broker.orders[0].price_open == 1.105


def test_a_limit_that_a_change_has_moved_to_the_trigger_is_named_with_the_way_back(broker):
    """Between the last look and the broker, nobody can keep it from happening."""
    ticket = order(broker, **STOP_LIMIT)
    broker.meanwhile(lambda: broker.trigger(ticket))
    answer = modify(ticket, stop_loss=1.09)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "order_changed", True)
    assert "is a BUY_LIMIT at 1.11 now" in answer["error"] and "instead of 1.105" in answer["error"]
    assert f"trade_modify --ticket {ticket} --price 1.105 --dry-run false" in answer["remediation"]
    # The broker keeps the second price of such an order, but it has no meaning any more.
    assert (broker.orders[0].price_open, broker.orders[0].price_stoplimit) == (1.11, 1.105)
    answer = modify(ticket, stop_loss=1.1)
    assert "stop_limit_price" not in answer and answer["risk_to_stop"]["after"] == 100.0
    assert modify(ticket, price=1.105)["success"] is True


def test_the_lists_show_no_second_price_once_the_trigger_was_reached(broker):
    """A BUY_LIMIT at 1.11 'with a stop_limit_price of 1.105' looked as if it still bought at 1.105, as it was ordered."""
    ticket = order(broker, **STOP_LIMIT)

    def shown():
        (listed,), (known,) = json_answer("trade_get_pending")["items"], json_answer(
            "trade_session_context", symbol="EURUSD",
        )["pending_orders"]
        rows = listed, known, close(ticket=ticket, target="pending", dry_run=True)
        return {(row["order_type"], row["trigger_price"], row.get("stop_limit_price")) for row in rows}

    assert shown() == {("BUY_STOP_LIMIT", 1.11, 1.105)}
    broker.meanwhile(lambda: broker.trigger(ticket))
    modify(ticket, stop_loss=1.09)
    assert broker.orders[0].price_stoplimit == 1.105 and shown() == {("BUY_LIMIT", 1.11, None)}


def test_a_change_that_the_broker_refuses_because_of_the_trigger_can_be_sent_again(broker):
    """The market had left the trigger again, so the broker refused its price. The advice was only to look."""
    ticket = order(broker, **STOP_LIMIT)
    broker.meanwhile(lambda: (broker.trigger(ticket), broker.quote(1.108, 1.1081)))
    answer = modify(ticket, stop_loss=1.09)
    assert (answer["success"], answer["error_code"], answer["retcode"]) == (False, "order_changed", 10015)
    assert "Send the change again if you still want it." in answer["remediation"]
    assert modify(ticket, stop_loss=1.09)["success"] is True and broker.orders[0].price_open == 1.105


@pytest.mark.parametrize("change, shown", [
    ({"stop_loss": 1.09}, {"price": 1.105, "new_stop_loss": 1.09}),
    ({"stop_limit_price": 1.104}, {"previous_price": 1.105, "new_price": 1.104, "stop_loss": 1.1}),
])
def test_an_order_that_is_triggered_right_after_the_change_is_shown_as_it_is_now(broker, change, shown):
    ticket = order(broker, **STOP_LIMIT)
    broker.on_send = lambda _request: broker.trigger(ticket)
    answer = modify(ticket, **change)
    assert (answer["success"], answer["verification_status"], answer["order_type"]) == (True, "verified", "BUY_LIMIT"), answer
    assert answer.items() >= shown.items() and "order_triggered" in codes(answer) and "changed_by_others" not in codes(answer)


def test_a_change_is_reported_although_the_terminal_cannot_value_its_stop(broker, monkeypatch):
    """The stop was moved, but the answer was that nobody knows the outcome: a mere figure had failed."""
    def gone(*_args):
        raise ConnectionError("the terminal went away")

    ticket = position(broker)
    broker.on_send = lambda _request: monkeypatch.setattr(broker, "order_calc_profit", gone)
    monkeypatch.setattr(broker, "_valued", lambda row: row)
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["new_stop_loss"]) == (True, 1.097), answer
    assert broker.book == [("BUY", 0.1, 1.097, 1.12)] and "result_at_stop" not in answer
