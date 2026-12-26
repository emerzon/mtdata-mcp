"""Whether a pending order waits with the stop loss and the target that it was to have. Nobody looks when it is filled."""

import pytest

from tests.trading._broker import SELL, codes, messages, place

LEVELS = {"stop_loss": 1.085, "take_profit": 1.11}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, **LEVELS}


def actions(broker):
    names = ("PENDING", "MODIFY", "SLTP", "REMOVE")
    return [next(name for name in names if request["action"] == getattr(broker, f"TRADE_ACTION_{name}")) for request in broker.sent]


@pytest.mark.parametrize("stored, text", [
    ({"sl": 1.05}, "The broker has set stop_loss 1.05 instead of 1.085."),
    ({"tp": 0.0}, "The broker has set no take_profit instead of 1.11."),
    ({"sl": 1.084, "tp": 1.12}, "The broker has set stop_loss 1.084 instead of 1.085 and take_profit 1.12 instead of 1.11."),
])
def test_the_answer_shows_the_levels_that_the_broker_keeps(broker, stored, text):
    """It showed those that were asked for, without a warning."""
    broker.on_send = lambda _request: broker._change(1001, **stored)
    answer = place(**WAITING)
    kept = {**LEVELS, **{{"sl": "stop_loss", "tp": "take_profit"}[name]: level or None for name, level in stored.items()}}
    assert answer["success"] is True and len(broker.sent) == 1
    assert {name: answer.get(name) for name in LEVELS} == kept
    assert messages(answer, "broker_adjusted") == [text]


@pytest.mark.parametrize("order", [WAITING, {**WAITING, "order_type": "BUY_STOP_LIMIT", "price": 1.105, "stop_limit_price": 1.1}])
def test_an_order_that_has_lost_its_stop_gets_it_again(broker, order):
    """After the fill, hours later, the position had none."""
    broker.takes_levels = False
    answer = place(**order, expiration="2 hours")
    assert (answer["success"], answer["stop_loss"], answer["take_profit"]) == (True, 1.085, 1.11)
    ((waits, ends),) = [((row.sl, row.tp), row.time_expiration) for row in broker.orders]
    assert waits == (1.085, 1.11) and ends and actions(broker) == ["PENDING", "MODIFY"]
    assert "broker_adjusted" not in codes(answer)


@pytest.mark.parametrize("trouble", ["refuses it", "forgets it", "gives no answer"])
def test_an_order_that_cannot_keep_its_stop_is_cancelled(broker, trouble):
    def modify(request):
        if trouble == "forgets it":
            broker.execute({**request, "sl": 0.0})
        return broker.reply(
            {"refuses it": broker.TRADE_RETCODE_INVALID_STOPS, "forgets it": broker.TRADE_RETCODE_DONE}[trouble], request,
        ) if trouble != "gives no answer" else None

    broker.takes_levels, broker.replies = False, [broker.execute, modify]
    answer = place(**WAITING)
    assert not broker.orders and actions(broker) == ["PENDING", "MODIFY", "REMOVE"]
    assert (answer["success"], answer["error_code"], answer["order_status"]) == (False, "protection_not_applied", "cancelled")
    assert "mtdata has cancelled it. Nothing was bought or sold." in answer["error"] and answer["stop_loss"] is None
    assert ("stop loss or target are not allowed" in answer["error"]) is (trouble == "refuses it")


def test_an_order_that_can_neither_get_its_stop_nor_be_cancelled_raises_the_alarm(broker):
    broker.takes_levels, broker.refuses = False, lambda request: (
        0 if request["action"] == broker.TRADE_ACTION_PENDING else broker.TRADE_RETCODE_REJECT
    )
    answer = place(**WAITING)
    assert (answer["success"], answer["error_code"], answer["ticket"]) == (False, "protection_not_applied", 1001)
    assert "did not keep the stop loss 1.085 of order 1001" in answer["error"]
    assert "trade_modify --ticket 1001 --stop-loss 1.085 --dry-run false" in answer["remediation"]


@pytest.mark.parametrize("lag", [0.5, 60.0])
def test_an_order_that_the_terminal_does_not_show_yet_is_left_alone(broker, lag):
    """Nobody has seen that its stop is missing."""
    broker.lag, start = lag, broker.now
    answer = place(**WAITING)
    assert (answer["success"], answer["stop_loss"], len(broker.sent)) == (True, 1.085, 1) and broker.now - start <= 1.1
    assert ("levels_not_checked" in codes(answer)) is (lag > 1)


def test_an_order_is_not_cancelled_because_the_list_of_orders_cannot_be_read(broker, monkeypatch):
    broker.on_send = lambda _request: monkeypatch.setattr(broker, "orders_get", lambda **_filters: None)
    answer = place(**WAITING)
    assert (answer["success"], len(broker.sent)) == (True, 1) and "levels_not_checked" in codes(answer)


@pytest.mark.parametrize("takes_levels", [True, False])
def test_an_order_that_is_filled_at_once_is_not_called_waiting(broker, takes_levels):
    """The answer said working. Its position gets the stop, too."""
    broker.takes_levels, broker.on_send = takes_levels, lambda request: "position" in request or broker.fill(1001)
    answer = place(order_type="SELL_LIMIT", price=1.1002, stop_loss=1.105)
    assert (answer["success"], answer["order_status"], answer["stop_loss"]) == (True, "filled", 1.105)
    assert broker.book == [("SELL", 0.1, 1.105, 0.0)] and broker.positions[0].type == SELL
    assert actions(broker) == (["PENDING"] if takes_levels else ["PENDING", "SLTP"])


@pytest.mark.parametrize("lag, filled, status", [(0.0, False, "working"), (0.0, True, "filled"), (60.0, False, "working")])
def test_an_order_without_levels_is_read_back_as_well(broker, lag, filled, status):
    """It was called working although the market had taken it at once. Without levels there is nothing to warn of."""
    broker.lag, broker.on_send = lag, lambda _request: broker.fill(1001) if filled else None
    answer = place(order_type="SELL_LIMIT", price=1.1002, require_stop_loss=False)
    assert (answer["success"], answer["order_status"], answer["stop_loss"], len(broker.sent)) == (True, status, None, 1)
    assert "levels_not_checked" not in codes(answer)
