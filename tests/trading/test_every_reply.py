"""Whatever the broker answers: an order trades once, a repeated key never again, and no stop goes missing without a word."""

import itertools

import pytest

from tests.trading._broker import BUY, SELL, Broker, close, modify, place

ACCOUNTS = {"hedging": (False, None), "netting": (True, None), "netting, long": (True, BUY), "netting, short": (True, SELL)}
ORDERS = {
    "BUY": {"stop_loss": 1.09, "take_profit": 1.12},
    "SELL": {"stop_loss": 1.11},
    "BUY_LIMIT": {"price": 1.095, "stop_loss": 1.09},
}
CARRIED_OUT = ("done", "lost", "TIMEOUT", "ERROR", "CONNECTION", "PLACED", "partial", "requote first", "interrupted")
NOT_CARRIED_OUT = ("timeout only", "NO_MONEY", "MARKET_CLOSED", "never left", "pipe closed")
ALARMS = {"protection_not_applied", "protection_not_verified", "position_levels_lost"}


def scripted(broker, name):
    """The replies to the first requests."""
    def answered(request):
        done = broker.execute(request)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{name}"), request, order=done.order if name == "PLACED" else 0)

    def interrupted(request):
        broker.execute(request)
        raise KeyboardInterrupt

    return {
        "done": [broker.execute],
        "lost": [broker.lose_reply],
        "partial": [lambda request: broker.execute(request, volume=0.2, retcode=broker.TRADE_RETCODE_DONE_PARTIAL)],
        "requote first": [broker.TRADE_RETCODE_REQUOTE, broker.execute],
        "interrupted": [interrupted],
        "timeout only": [broker.TRADE_RETCODE_TIMEOUT],
        "NO_MONEY": [broker.TRADE_RETCODE_NO_MONEY],
        "MARKET_CLOSED": [broker.TRADE_RETCODE_MARKET_CLOSED],
        "never left": [broker.refuse((-2, "Invalid params"))],
        "pipe closed": [ConnectionError("pipe closed")],
    }.get(name, [answered])


def state(broker):
    return broker.book, len(broker.orders), len(broker.sent)


@pytest.mark.parametrize("reply", CARRIED_OUT + NOT_CARRIED_OUT)
@pytest.mark.parametrize("account", ACCOUNTS)
def test_an_order_trades_once_and_keeps_its_stop(monkeypatch, account, reply):
    netting, held = ACCOUNTS[account]
    for (kind, levels), takes_levels in itertools.product(ORDERS.items(), (True, False)):
        if kind == "BUY_LIMIT" and reply in ("partial", "requote first"):
            continue  # Such replies only concern market orders.
        broker = Broker(netting=netting).add().install(monkeypatch)
        if held is not None:
            broker.open(held, 0.4, sl=1.09 if held == BUY else 1.11)
        before, broker.takes_levels, broker.replies = broker.book, takes_levels, scripted(broker, reply)
        case = f"{account} {reply} {kind} {takes_levels}"
        order = {"order_type": kind, "volume": 0.8, "idempotency_key": case}
        if held is None or kind != ("BUY" if held == BUY else "SELL"):  # Otherwise it takes over those of the position.
            order.update(levels)
        try:
            answer = place(**order)
        except KeyboardInterrupt:
            answer = {}
        trades = {row.order for row in broker.deals if row.comment.startswith("mtdata order")}  # Closes say AUTO-CLOSE.
        done = reply in CARRIED_OUT
        assert len(trades) + len(broker.orders) == done, case
        if not done:
            assert broker.book == before and answer["success"] is False, case
        elif reply != "interrupted":
            assert answer["error_code"] != "order_send_ambiguous" if "error_code" in answer else answer["success"] is True, case
            stops = [stop for _side, _volume, stop, _target in broker.book] + [order.sl for order in broker.orders]
            assert all(stops) or answer["error_code"] in ALARMS, case

        after = state(broker)
        again = place(**order)
        if done or answer["error_code"] == "order_send_ambiguous":
            assert state(broker) == after, case
            assert again.get("duplicate") or again["error_code"] == "idempotency_request_in_progress", case
        else:  # A clear refusal frees the key.
            assert again.get("duplicate") is None and len(broker.sent) > after[2], case


@pytest.mark.parametrize("lag", [0.0, 0.5])
@pytest.mark.parametrize("target", ["part", "whole", "several"])
@pytest.mark.parametrize("reply", CARRIED_OUT + NOT_CARRIED_OUT)
def test_a_close_closes_once_and_the_answer_is_true(monkeypatch, reply, target, lag):
    broker = Broker().add().install(monkeypatch)
    tickets = [broker.open(BUY, 1.0), broker.open(BUY, 0.5, magic=3)]
    broker.lag, broker.replies = lag, scripted(broker, reply)
    wanted = {
        "part": {"ticket": tickets[0], "volume": 0.4}, "whole": {"ticket": tickets[0]},
        "several": {"close_all": True, "confirm_close_all": True},
    }[target]
    expected = {"part": [0.6, 0.5], "whole": [0.5], "several": []}[target]
    try:
        answer = close(**wanted, idempotency_key=f"{reply} {target} {lag}")
    except KeyboardInterrupt:
        answer = {}
    left = [volume for _side, volume, _sl, _tp in broker.book]
    if answer:
        rows = answer.get("results", [answer])
        assert answer["success"] is (left == expected), answer
        for row in rows:  # Whatever the answer claims to be closed or open has to be the case.
            volume = next((held.volume for held in broker.positions if held.ticket == row["ticket"]), 0.0)
            if row["result"] in ("closed", "reduced", "partly_closed", "not_closed"):
                assert row["position_volume_left"] == pytest.approx(volume), row
                assert row["result"] != "closed" or volume == 0, row
            else:
                assert row["result"] == "unknown" and not answer["success"] and answer["ambiguous"] is True, row

    requests, traded = len(broker.sent), bool(broker.deals)
    again = close(**wanted, idempotency_key=f"{reply} {target} {lag}")
    if traded:  # The key must keep it from trading again.
        assert [volume for _side, volume, _sl, _tp in broker.book] == left and len(broker.sent) == requests
        assert again.get("duplicate") or again["error_code"] == "idempotency_request_in_progress"
    elif answer.get("ambiguous") is None:  # A clear refusal frees the key.
        assert again.get("duplicate") is None and len(broker.sent) > requests


@pytest.mark.parametrize("lag", [0.0, 0.5, 60.0])
@pytest.mark.parametrize("change", [{"stop_loss": 1.095}, {"price": 1.096}])
@pytest.mark.parametrize("reply", sorted({*CARRIED_OUT, *NOT_CARRIED_OUT} - {"partial", "requote first"}))
def test_a_change_is_sent_once_and_the_answer_is_true(monkeypatch, reply, change, lag):
    broker = Broker().add().install(monkeypatch)
    waiting = "price" in change
    ticket = place(order_type="BUY_LIMIT", **ORDERS["BUY_LIMIT"])["order"] if waiting else broker.open(BUY, 1.0, sl=1.09)
    broker.lag, broker.replies = lag, scripted(broker, reply)
    try:
        answer = modify(ticket, **change, idempotency_key=f"{reply} {change} {lag}")
    except KeyboardInterrupt:
        answer = {"success": False, "ambiguous": True}
    done = reply in CARRIED_OUT
    assert (broker.orders[0].price_open if waiting else broker.book[0][2]) == (
        change.get("price", 1.095) if done else 1.095 if waiting else 1.09
    )
    if answer["success"]:
        assert done and answer["verification_status"] == ("pending" if lag > 1 else "verified"), answer
    else:
        assert answer.get("ambiguous") is True or not done, answer

    requests = len(broker.sent)
    again = modify(ticket, **change, idempotency_key=f"{reply} {change} {lag}")
    if done or answer.get("ambiguous"):
        assert again.get("duplicate") or again["error_code"] == "idempotency_request_in_progress"
        assert len(broker.sent) == requests
    else:  # A clear refusal frees the key.
        assert again.get("duplicate") is None and len(broker.sent) > requests
