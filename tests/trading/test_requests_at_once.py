"""Two requests at the same moment, in two threads as in a server. Each fits below a limit, and both together do not."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from mtdata.core.trading import execution, orders
from mtdata.core.trading.use_cases import place as place_order
from tests.trading._broker import BUY, close, modify, place


@pytest.fixture
def pause(monkeypatch):
    """Hold the next order or change back right before its request, after it has been checked against the limits."""
    def _arm():
        def send(mt5, request, send=orders.send_order_once):
            if not checked.is_set():
                checked.set()
                assert go_on.wait(10)
            return send(mt5, request)

        checked, go_on = threading.Event(), threading.Event()
        for module in (orders, execution):
            monkeypatch.setattr(module, "send_order_once", send)
        return checked, go_on
    return _arm


@pytest.mark.parametrize("first", ["order", "change"])
def test_an_order_and_a_wider_stop_do_not_use_the_same_room(broker, limits, pause, first):
    """trade_modify did not wait for trade_place, so 1.45% were at risk with a limit of 1%. A closer stop never waits."""
    held, other = (broker.open(BUY, 0.1, sl=sl) for sl in (1.0990, 1.0995))  # 0.1% and 0.05% of the equity
    waiting = place(order_type="BUY_LIMIT", price=1.08, stop_loss=1.0799)["ticket"]
    limits(MAX_RISK_PCT_OF_EQUITY="1")
    calls = [lambda: place(stop_loss=1.095), lambda: modify(held, stop_loss=1.094)]  # 0.51% and 0.6%
    checked, go_on = pause()
    with ThreadPoolExecutor() as pool:
        early = pool.submit(calls[first == "change"])
        assert checked.wait(10)
        late = pool.submit(calls[first == "order"])
        with pytest.raises(TimeoutError):
            late.result(timeout=0.2)
        assert pool.submit(modify, other, stop_loss=1.0997).result(timeout=10)["success"] is True
        assert pool.submit(close, ticket=waiting, target="pending").result(timeout=10)["success"] is True
        go_on.set()
    assert early.result()["success"] is True and late.result()["guardrail_rule"] == "wallet_risk"


def test_an_order_waits_until_the_terminal_shows_the_one_before(broker, limits, monkeypatch):
    """The list can be a moment behind the broker. Both orders were accepted then, because the second did not count the first."""
    def look(*arguments, look=place_order._find_placed):
        looking.set()
        assert go_on.wait(10)
        return look(*arguments)

    looking, go_on, broker.lag = threading.Event(), threading.Event(), 0.5
    monkeypatch.setattr(place_order, "_find_placed", look)
    limits(MAX_TOTAL_EXPOSURE_LOTS="0.15")
    order = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}
    with ThreadPoolExecutor() as pool:
        first = pool.submit(place, **order)
        assert looking.wait(10)
        second = pool.submit(place, **order)
        with pytest.raises(TimeoutError):
            second.result(timeout=0.2)
        go_on.set()
    assert first.result()["success"] is True and second.result()["guardrail_rule"] == "account_risk"


@pytest.mark.parametrize("meanwhile, accepted", [
    (lambda broker, held: broker._change(held, sl=1.08), True),  # The new stop is a closer one now, which always works.
    (lambda broker, _held: broker.quote(1.105, 1.1051), False),  # More would be lost up to the stop.
])
def test_the_limits_judge_what_is_there_after_the_wait(broker, limits, pause, meanwhile, accepted):
    held = broker.open(BUY, 0.1, sl=1.099)
    limits(MAX_RISK_PCT_OF_EQUITY="1")
    checked, go_on = pause()
    with ThreadPoolExecutor() as pool:
        order = pool.submit(place, volume=0.01, stop_loss=1.099)
        assert checked.wait(10)
        change = pool.submit(modify, held, stop_loss=1.092 if not accepted else 1.0895)
        with pytest.raises(TimeoutError):
            change.result(timeout=0.2)
        meanwhile(broker, held)
        go_on.set()
    assert order.result()["success"] is True
    assert (change.result()["success"], change.result().get("guardrail_rule")) == (accepted, None if accepted else "wallet_risk")


def test_what_others_have_changed_while_a_request_waited_for_its_turn_counts(broker, pause):
    """The ticket is read again then: another program has moved the target, and this change must not undo that."""
    held = broker.open(BUY, 0.1, sl=1.099, tp=1.12)
    checked, go_on = pause()
    with ThreadPoolExecutor() as pool:
        pool.submit(place, stop_loss=1.095)
        assert checked.wait(10)
        change = pool.submit(modify, held, stop_loss=1.09)
        with pytest.raises(TimeoutError):
            change.result(timeout=0.2)
        broker._change(held, tp=1.13)
        go_on.set()
    assert change.result()["success"] is True and broker.book[0] == ("BUY", 0.1, 1.09, 1.13)
