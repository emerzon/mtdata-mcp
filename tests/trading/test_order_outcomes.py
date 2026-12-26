"""Orders whose outcome is not clear from the reply, and positions that miss their levels."""

import pytest

from mtdata.shared.request_context import request_id_scope
from tests.trading._broker import BUY, SELL, Broker, messages, place

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}


def answered(broker, code):
    """The broker carries out the request, but answers with another code."""
    def reply(request):
        done = broker.execute(request)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{code}"), request, order=done.order if code == "PLACED" else 0)
    return reply


@pytest.mark.parametrize("reply", ["lost", "TIMEOUT", "ERROR", "CONNECTION", "LOCKED", "PLACED"])
def test_an_order_without_a_clear_reply_is_looked_up(broker, reply):
    """The position was open with its levels, and the answer had neither ticket nor price."""
    broker.replies = [broker.lose_reply if reply == "lost" else answered(broker, reply)]
    answer = place(**LEVELS, idempotency_key="k")
    assert (answer["success"], answer["position_ticket"], answer["price"]) == (True, 1001, 1.1001), answer
    assert answer["protection_status"] == "protected"
    (found,) = messages(answer, "reply_missing")
    assert ("order number" if reply == "PLACED" else "mark in the comment") in found
    assert place(**LEVELS, idempotency_key="k")["duplicate"] is True and len(broker.sent) == 1


def test_a_part_that_was_filled_although_the_request_was_locked_uses_the_key_up(broker):
    broker.replies = [lambda request: broker.execute(request, volume=0.05, retcode=broker.TRADE_RETCODE_LOCKED)]
    answer = place(**LEVELS, idempotency_key="k")
    assert (answer["error_code"], answer["filled_volume"]) == ("partially_filled", 0.05)
    assert place(**LEVELS, idempotency_key="k")["duplicate"] is True and len(broker.sent) == 1


@pytest.mark.parametrize("order", [LEVELS, WAITING])
def test_a_request_that_the_broker_calls_locked_is_only_looked_up_for_a_second(broker, order):
    """It is a refusal in all likelihood, so its key stays free."""
    broker.replies = [broker.TRADE_RETCODE_LOCKED]
    start, answer = broker.now, place(**order, idempotency_key="k")
    assert broker.now - start <= 1.0
    assert (answer["error_code"], answer["order_accepted"], answer["retryable"]) == ("request_locked", False, True)
    assert answer["error"] == "The broker refused the order: it is working on another request."
    assert place(**order, idempotency_key="k")["success"] is True


def test_a_comment_of_the_user_stays_as_it_is(broker):
    """Programs look up their positions by it. The order is then recognised by all that is known about it."""
    broker.replies = [broker.lose_reply]
    answer = place(**LEVELS, comment="my strategy")
    assert broker.sent[0]["comment"] == "my strategy"
    assert answer["success"] is True and "comment, volume and prices" in messages(answer, "reply_missing")[0]


def test_the_mark_fits_into_the_longest_comment_of_mtdata(broker):
    place(**WAITING)
    comment = broker.sent[0]["comment"]
    assert comment.startswith("mtdata pending order ") and len(comment) == 29


def test_a_waiting_order_without_a_reply_is_looked_up_too(broker):
    broker.replies = [broker.lose_reply]
    answer = place(**WAITING)
    assert (answer["success"], answer["order"]) == (True, broker.orders[0].ticket)


@pytest.mark.parametrize("code, numbered", [("DONE_PARTIAL", True), ("DONE_PARTIAL", False), ("DONE", False), ("PLACED", False)])
def test_a_waiting_order_that_the_broker_has_accepted_is_there(broker, code, numbered):
    """With 'partly done' for an answer, it was success=false without any error, and whoever repeated it had two."""
    def accepted(request):
        done = broker.execute(request)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{code}"), request, order=done.order if numbered else 0)

    broker.replies = [accepted]
    answer = place(**WAITING)
    assert (answer["success"], answer["order"], answer["order_status"]) == (True, broker.orders[0].ticket, "working"), answer


def test_a_waiting_order_that_was_filled_at_once_is_not_called_waiting(broker):
    """The look-up found the deal, and the answer said order_status=working and fill_status=not_filled."""
    def filled(request):
        broker.open(BUY, 0.1, 1.09, sl=1.085, comment=request["comment"], ticket=77)
        broker._record_deal(77, 78, BUY, 0, 77, 0.1, 1.09, request["magic"], "EURUSD", request["comment"])

    broker.replies = [filled]
    answer = place(**WAITING)
    assert (answer["success"], answer["order_status"], answer["fill_status"]) == (True, "filled", "filled")
    assert (answer["order"], answer["deal"], answer["price"]) == (77, 78, 1.09)


def test_a_fill_that_comes_in_two_deals_is_waited_for(broker, monkeypatch):
    """After the first deal the answer said that the rest was cancelled, while it was filled half a second later."""
    def first_part(request):
        done = broker.execute(request, volume=0.04)
        broker.rest = (broker.now + 0.5, done.order, request)
        return broker.reply(broker.TRADE_RETCODE_PLACED, request, order=done.order)

    def deals(*args, **filters):
        if broker.rest and broker.now >= broker.rest[0]:
            (_at, order, request), broker.rest = broker.rest, None
            broker._change(order, volume=0.1)
            broker._record_deal(order, order + 50, BUY, 0, order, 0.06, 1.1001, request["magic"], "EURUSD", request["comment"])
        return known(*args, **filters)

    broker.rest, known = None, broker.history_deals_get
    monkeypatch.setattr(broker, "history_deals_get", deals)
    broker.replies = [first_part]
    answer = place(**LEVELS)
    assert (answer["success"], answer["filled_volume"], answer["protection_status"]) == (True, 0.1, "protected"), answer


@pytest.mark.parametrize("fills, rest", [(["IOC"], "was cancelled"), (["RETURN"], "is still waiting")])
def test_what_became_of_the_rest_depends_on_the_way_to_fill(broker, fills, rest):
    """In MetaTrader, only an order of the type RETURN goes on after a partial fill."""
    broker.strict = False
    refused = [broker.TRADE_RETCODE_INVALID_FILL] * (2 if fills == ["RETURN"] else 0)
    broker.replies = [
        *refused, lambda request: broker.execute(request, volume=0.04, retcode=broker.TRADE_RETCODE_DONE_PARTIAL),
    ]
    answer = place(**LEVELS)
    assert broker.sent[-1]["type_filling"] == getattr(broker, f"ORDER_FILLING_{fills[0]}")
    assert f"0.04 of 0.1 lots were filled, and the rest {rest}" in answer["error"]


@pytest.mark.parametrize("replies", [[ConnectionError("pipe closed")], ["INVALID_FILL", ConnectionError("pipe closed")]])
def test_a_connection_that_breaks_during_the_send_leaves_the_order_unknown(broker, replies):
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{reply}") if isinstance(reply, str) else reply for reply in replies]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["last_error"]["exception"]) == ("order_send_ambiguous", "ConnectionError")
    assert len(broker.sent) == len(replies)


@pytest.mark.parametrize("takes_levels", [True, False])
@pytest.mark.parametrize("volume", [None, True, 0.0, -0.1, 0.2, float("inf"), float("nan")])
def test_a_fill_without_a_believable_volume_is_looked_up_and_gets_its_stop(broker, volume, takes_levels):
    """mtdata stopped at once, so a position that the broker had opened without its stop stayed like that."""
    def strange(request):
        reply = broker.execute(request)
        reply.volume = volume
        return reply

    broker.replies, broker.takes_levels = [strange], takes_levels
    answer = place(**LEVELS)
    assert (answer["success"], answer["position_ticket"], answer["filled_volume"]) == (True, 1001, 0.1), answer
    assert answer["protection_status"] == "protected" and broker.book == [("BUY", 0.1, 1.095, 1.11)]


def test_a_fill_without_a_volume_that_nobody_finds_says_where_to_look(broker):
    broker.replies = [broker.TRADE_RETCODE_DONE]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["ambiguous"]) == ("fill_volume_unverified", True)
    assert broker.sent[0]["comment"] in answer["remediation"] and "trade_history" in answer["related_tools"]


def test_an_order_that_cannot_be_found_stays_unknown(broker):
    broker.replies = [broker.TRADE_RETCODE_CONNECTION]
    start = broker.now
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["ambiguous"], answer["order_sent"]) == ("order_send_ambiguous", True, True)
    assert "trade_history" in answer["related_tools"] and "did not find it" in answer["error"]
    assert 3 < broker.now - start < 5 and len(broker.sent) == 1


@pytest.mark.parametrize("other", [{"magic": 5}, {"comment": "mtdata order abcdef12"}, {"symbol": "GBPUSD"}])
def test_another_position_is_not_taken_for_the_order(broker, other):
    broker.add("GBPUSD")
    broker.open(BUY, 0.1, **{"comment": "mine", **other})
    broker.replies = [broker.TRADE_RETCODE_TIMEOUT]
    assert place(**LEVELS, comment="mine")["error_code"] == "order_send_ambiguous"


@pytest.mark.parametrize("other", [{"volume": 0.2}, {"sl": 1.08}, {"tp": 1.12}])
@pytest.mark.parametrize("own", [LEVELS, WAITING])
def test_the_order_of_another_copy_of_the_same_program_is_not_taken_for_the_own_one(broker, own, other):
    """Symbol, side, magic number and comment were the same. Its other stop was called an adjustment by the broker."""
    broker.replies = [lambda request: broker.execute({**request, **other}) and None]
    assert place(**own, comment="grid bot")["error_code"] == "order_send_ambiguous"


def test_another_order_of_a_grid_is_not_taken_for_the_lost_one(broker):
    """All orders of a grid bot have the same comment, magic number and volume. The answer had the ticket of its neighbour."""
    broker.replies = [lambda request: broker.execute({**request, "price": 1.08}) and None]
    assert place(order_type="BUY_LIMIT", price=1.09, require_stop_loss=False, comment="grid bot")["error_code"] == (
        "order_send_ambiguous"
    )


def test_a_close_of_a_part_is_not_taken_for_the_lost_order(broker):
    """It carries the comment of its position. The answer was that the SELL order is filled, although it never arrived."""
    ticket = broker.open(BUY, 0.3, comment="grid bot")
    part = {"position": ticket, "type": SELL, "price": 1.1}  # Another program does so at the same moment.
    broker.replies = [lambda request: broker.execute({**request, **part}) and None]
    answer = place(order_type="SELL", require_stop_loss=False, comment="grid bot")
    assert answer["error_code"] == "order_send_ambiguous" and broker.book == [("BUY", 0.2, 0.0, 0.0)]


@pytest.mark.parametrize("comment", [None, "grid bot"])
@pytest.mark.parametrize("filled", [False, True])
def test_a_lost_stop_limit_order_is_found_although_its_trigger_was_reached(broker, comment, filled):
    """It is a limit order at another price then, and the answer was that nobody knows what became of it."""
    broker.replies = [broker.lose_reply]
    broker.on_send = lambda _request: (broker.trigger(1001), filled and broker.fill(1001))
    answer = place(order_type="BUY_STOP_LIMIT", price=1.11, stop_limit_price=1.105, stop_loss=1.1, comment=comment)
    assert (answer["success"], answer["ticket"]) == (True, 1001), answer
    assert answer["order_status"] == ("filled" if filled else "working")


def test_two_orders_that_look_the_same_leave_the_outcome_open(broker):
    broker.replies = [lambda request: broker.execute(request) and broker.execute(request) and None]
    assert place(**LEVELS, comment="grid bot")["error_code"] == "order_send_ambiguous" and len(broker.book) == 2


@pytest.mark.parametrize("pause", [0, 60])
@pytest.mark.parametrize("netting", [False, True])
def test_an_older_order_with_the_same_comment_is_not_taken_for_the_new_one(monkeypatch, netting, pause):
    """If the first order was less than two seconds old, the second was reported as filled, with the ticket of the first."""
    broker = Broker(netting=netting).add().install(monkeypatch)
    order = {"comment": "mine", "require_stop_loss": False}
    place(**order)
    broker.wait(pause)
    broker.replies = [broker.TRADE_RETCODE_TIMEOUT]
    assert place(**order)["error_code"] == "order_send_ambiguous"


def test_a_client_that_repeats_its_request_id_does_not_mix_up_two_orders(broker):
    """The mark in the comment was the start of X-Request-ID. A lost order was then reported as filled, found by its mark."""
    with request_id_scope("order-2026-12-22"):
        place(**LEVELS)
        broker.replies = [broker.TRADE_RETCODE_TIMEOUT]
        assert place(**LEVELS)["error_code"] == "order_send_ambiguous"
    marks = [request["comment"].removeprefix("mtdata order ") for request in broker.sent]
    assert len(set(marks)) == 2 and all(len(mark) == 8 for mark in marks)


@pytest.mark.parametrize("pc_error", [-9.0, 9.0])
def test_a_clock_that_is_a_few_seconds_off_does_not_hide_the_order(monkeypatch, pc_error):
    broker = Broker(pc_error=pc_error).add().install(monkeypatch)
    broker.replies = [broker.lose_reply]
    assert place(**LEVELS, comment="mine")["position_ticket"] == 1001


@pytest.mark.parametrize("reply", ["done", "lost", "TIMEOUT", "PLACED"])
def test_a_position_is_not_closed_because_its_levels_show_up_late(broker, reply):
    """The terminal's list follows the broker a moment later. The position was read once and closed at once."""
    broker.takes_levels, broker.levels_lag = False, 0.5
    second = {"done": broker.execute, "lost": broker.lose_reply}.get(reply) or answered(broker, reply)
    broker.replies = [broker.execute, second]
    answer = place(**LEVELS)
    assert answer["protection_status"] == "protected" and len(broker.sent) == 2
    assert broker.book == [("BUY", 0.1, 1.095, 1.11)]


def test_levels_that_never_show_up_cost_the_position_after_two_seconds(broker):
    broker.takes_levels, broker.levels_lag = False, 60
    start = broker.now
    answer = place(**LEVELS)
    assert answer["protection_status"] == "auto_closed_after_sl_tp_fail" and not broker.book
    assert 1.5 < broker.now - start < 3


def test_a_position_whose_levels_are_refused_is_closed_at_once_with_one_clear_text(broker):
    """The answer said that the position was closed, and to run trade_modify and trade_get_open immediately."""
    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["protection_status"]) == ("protection_not_applied", "auto_closed_after_sl_tp_fail")
    assert "mtdata closed it again at 1.1" in answer["error"] and not broker.book
    assert not any("trade_" in str(row) for row in answer.get("warnings", ()) if "MTDATA_TRADE" not in str(row))


def test_a_position_that_somebody_else_closes_first_is_no_alarm(broker):
    def gone(request):
        broker._change(request["position"], sl=1.0999)
        broker.hit_stop(request["position"])
        return broker.execute(request)

    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS, gone]
    answer = place(**LEVELS)
    assert (answer["protection_status"], broker.book) == ("auto_closed_after_sl_tp_fail", [])
    assert "it is closed already" in answer["error"] and "remediation" not in answer


def test_a_position_that_can_neither_be_protected_nor_closed_raises_the_alarm(broker):
    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS, broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = place(**LEVELS)
    assert answer["success"] is False and answer["protection_status"] == "unprotected_position"
    assert "trade_modify --ticket 1001 --stop-loss 1.095 --take-profit 1.11 --dry-run false" in answer["remediation"]


def test_a_stop_that_is_hit_at_once_is_no_failure(broker):
    """After 4.7 seconds the answer was AUTO-CLOSE FAILED, although the stop had done its work."""
    def hit(request):
        done = broker.execute(request)
        broker.hit_stop(done.order, 1.0948)
        return done

    broker.replies = [hit]
    start = broker.now
    answer = place(**LEVELS)
    assert (answer["success"], answer["protection_status"]) == (True, "position_closed_already")
    assert messages(answer, "position_closed_already") == ["The position was closed again at 1.0948 by its stop loss."]
    assert broker.now == start and len(broker.sent) == 1


def others_close(broker, *parts):
    """Another program closes parts of each new position before mtdata can look at it."""
    def act(request):
        if request["action"] != broker.TRADE_ACTION_DEAL or "position" in request:
            return
        for number, lots in enumerate(parts):
            broker.quote(1.1 + 0.001 * number, 1.1001 + 0.001 * number)
            broker.execute({**request, "position": broker.positions[-1].ticket, "volume": lots, "type": SELL, "sl": 0.0, "tp": 0.0})
    broker.on_send = act


@pytest.mark.parametrize("takes_levels", [True, False])
@pytest.mark.parametrize("levels, status, shown", [
    (LEVELS, "protected", (1.095, 1.11)), ({"require_stop_loss": False}, None, (0.0, 0.0)),
])
def test_a_position_that_is_closed_in_part_at_once_is_not_called_closed(broker, levels, status, shown, takes_levels):
    """The answer had no ticket, and nobody set the stop of the rest if the broker had left it out."""
    broker.takes_levels = takes_levels
    others_close(broker, 0.04)
    answer = place(**levels)
    assert (answer["success"], answer["position_ticket"], answer["position_volume"]) == (True, 1001, 0.06)
    assert answer.get("protection_status") == status and broker.book == [("BUY", 0.06, *shown)]
    assert messages(answer, "position_reduced") == [
        "Another request has closed a part of the position already: 0.06 of 0.1 lots are open.",
    ]


def test_only_what_is_left_of_a_position_is_closed_if_its_levels_are_refused(broker):
    broker.takes_levels = False
    others_close(broker, 0.04)
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS]
    assert place(**LEVELS)["protection_status"] == "auto_closed_after_sl_tp_fail"
    assert broker.sent[-1]["volume"] == 0.06 and not broker.book


@pytest.mark.parametrize("levels", [LEVELS, {"require_stop_loss": False}])
@pytest.mark.parametrize("parts, price", [((0.1,), 1.1), ((0.04, 0.06), 1.1006)])
def test_a_position_that_others_close_completely_at_once_is_gone(broker, levels, parts, price):
    """Without a stop, the answer said only that the order was filled, and had no ticket."""
    others_close(broker, *parts)
    start, answer = broker.now, place(**levels)
    assert (answer["success"], answer["protection_status"], answer["exit"]["price"]) == (True, "position_closed_already", price)
    assert messages(answer, "position_closed_already") == [f"The position was closed again at {price} by another request."]
    assert "position_reduced" not in str(answer) and not broker.book and broker.now == start


@pytest.mark.parametrize("own, shown", [
    ({"stop_loss": 1.095}, (1.095, 1.12)), ({"stop_loss": 1.095, "take_profit": 1.11}, (1.095, 1.11)),
])
def test_a_level_that_the_broker_has_set_itself_stays(broker, own, shown):
    def with_a_target(request):
        done = broker.execute(request)
        broker._change(done.order, sl=0.0, tp=1.12)
        return done

    broker.replies = [with_a_target]
    assert place(**own)["protection_status"] == "protected"
    assert broker.book == [("BUY", 0.1, *shown)]


def test_levels_that_the_broker_adjusts_a_little_are_shown(broker):
    def adjusted(request):
        done = broker.execute(request)
        broker._change(done.order, sl=1.0949)
        return done

    broker.replies = [adjusted]
    result = place(**LEVELS)["sl_tp_result"]
    assert result["adjustment"] == {"sl": {"requested": 1.095, "applied": 1.0949}} and result["status"] == "applied"


def test_hedging_accounts_close_only_the_new_position(monkeypatch):
    broker = Broker().add().install(monkeypatch)
    broker.open(BUY, 0.1, sl=1.09)
    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS]
    place(**LEVELS)
    assert broker.book == [("BUY", 0.1, 1.09, 0.0)]
