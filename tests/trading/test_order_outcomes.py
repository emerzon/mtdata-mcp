"""Orders whose outcome is not clear from the reply, and positions that miss their levels."""

import pytest

from tests.trading._broker import BUY, Broker, place

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}


def messages(answer, code):
    return [row["message"] for row in answer.get("warnings", ()) if isinstance(row, dict) and row["code"] == code]


def answered(broker, code):
    """The broker carries out the request, but answers with another code."""
    def reply(request):
        done = broker.execute(request)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{code}"), request, order=done.order if code == "PLACED" else 0)
    return reply


@pytest.mark.parametrize("reply", ["lost", "TIMEOUT", "ERROR", "CONNECTION", "PLACED"])
def test_an_order_without_a_clear_reply_is_looked_up(broker, reply):
    """The position was open with its levels, and the answer had neither ticket nor price."""
    broker.replies = [broker.lose_reply if reply == "lost" else answered(broker, reply)]
    answer = place(**LEVELS)
    assert (answer["success"], answer["position_ticket"], answer["price"]) == (True, 1001, 1.1001), answer
    assert answer["protection_status"] == "protected"
    (found,) = messages(answer, "reply_missing")
    assert ("order number" if reply == "PLACED" else "mark in the comment") in found
    assert len(broker.sent) == 1


def test_a_comment_of_the_user_stays_as_it_is(broker):
    """Programs look up their positions by it. The order is then recognised by all that is known about it."""
    broker.replies = [broker.lose_reply]
    answer = place(**LEVELS, comment="my strategy")
    assert broker.sent[0]["comment"] == "my strategy"
    assert answer["success"] is True and "magic number, comment and time" in messages(answer, "reply_missing")[0]


def test_the_mark_fits_into_the_longest_comment_of_mtdata(broker):
    place(**WAITING)
    comment = broker.sent[0]["comment"]
    assert comment.startswith("mtdata pending order ") and len(comment) == 29


def test_a_waiting_order_without_a_reply_is_looked_up_too(broker):
    broker.replies = [broker.lose_reply]
    answer = place(**WAITING)
    assert (answer["success"], answer["order"]) == (True, broker.orders[0].ticket)


@pytest.mark.parametrize("replies", [[ConnectionError("pipe closed")], ["INVALID_FILL", ConnectionError("pipe closed")]])
def test_a_connection_that_breaks_during_the_send_leaves_the_order_unknown(broker, replies):
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{reply}") if isinstance(reply, str) else reply for reply in replies]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["last_error"]["exception"]) == ("order_send_ambiguous", "ConnectionError")
    assert len(broker.sent) == len(replies)


@pytest.mark.parametrize("volume", [None, True, 0.0, -0.1, 0.2, float("inf"), float("nan")])
def test_a_fill_without_a_believable_volume_is_left_alone(broker, volume):
    def strange(request):
        reply = broker.execute(request)
        reply.volume = volume
        return reply

    broker.replies = [strange]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["ambiguous"]) == ("fill_volume_unverified", True)
    assert len(broker.sent) == 1 and broker.book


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


def test_an_older_order_with_the_same_comment_is_not_taken_for_the_new_one(broker):
    place(**LEVELS, comment="mine")
    broker.wait(60)
    broker.replies = [broker.TRADE_RETCODE_TIMEOUT]
    assert place(**LEVELS, comment="mine")["error_code"] == "order_send_ambiguous"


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
        broker.hit_stop(done.order)
        return done

    broker.replies = [hit]
    start = broker.now
    answer = place(**LEVELS)
    assert (answer["success"], answer["protection_status"]) == (True, "position_closed_already")
    assert messages(answer, "position_closed_already") == ["The position was closed again at 1.095 by its stop loss."]
    assert broker.now == start and len(broker.sent) == 1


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
