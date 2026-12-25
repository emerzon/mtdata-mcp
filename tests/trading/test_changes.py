"""Changes of positions and pending orders: what the broker gets, and what the answer says about it."""

import pytest

from tests._terminal import utc
from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, SELL, Broker, close, codes, modify, place


def position(broker, side=BUY, volume=1.0, **levels):
    return broker.open(side, volume, **{"sl": 1.095, "tp": 1.12, **levels} if side == BUY else {"sl": 1.105, "tp": 1.08, **levels})


def order(broker, order_type="BUY_LIMIT", price=1.09, stop_loss=1.085, **more):
    ticket = place(order_type=order_type, price=price, stop_loss=stop_loss, **more)["order"]
    broker.sent.clear()
    return ticket


def warning(answer, code):
    return next(row["message"] for row in answer["warnings"] if row["code"] == code)


# --- what a new stop means


@pytest.mark.parametrize("side, stop_loss, change, risk", [
    (BUY, 1.098, "tightened", (500.0, 200.0)), (BUY, 1.0, "widened", (500.0, 10_000.0)),
    (SELL, 1.102, "tightened", (490.0, 190.0)), (SELL, 1.15, "widened", (490.0, 4_990.0)),
])
def test_the_answer_shows_the_old_stop_and_what_can_be_lost_now(broker, side, stop_loss, change, risk):
    """A typing error that moved a stop from 1.095 to 1.0 passed the preview without a remark."""
    ticket = position(broker, side)
    for dry_run in (True, False):
        answer = modify(ticket, stop_loss=stop_loss, dry_run=dry_run)
        assert (answer["success"], answer["previous_stop_loss"], answer["new_stop_loss"]) == (
            True, 1.095 if side == BUY else 1.105, stop_loss,
        )
        assert answer["stop_change"] == change
        assert (answer["risk_to_stop"]["before"], answer["risk_to_stop"]["after"]) == risk
        assert ("stop_widened" in codes(answer)) is (change == "widened")
        assert answer["take_profit"] == (1.12 if side == BUY else 1.08) and "previous_take_profit" not in answer
    if change == "widened":
        assert f"{risk[1]:,.2f} can be lost ({risk[1] / 100:.1f}% of the equity) instead of {risk[0]:,.2f}" in warning(
            answer, "stop_widened",
        )


@pytest.mark.parametrize("before, request_, change", [
    ({"sl": 1.095}, {"clear_stop_loss": True}, "removed"), ({"sl": 0.0}, {"stop_loss": 1.095}, "added"),
    ({"sl": 0.0}, {"take_profit": 1.13}, None), ({"sl": 1.095}, {"take_profit": 1.13}, None),
])
def test_a_stop_that_comes_or_goes_has_a_name(broker, before, request_, change):
    """Live, the text said nothing about a stop that was removed, or that was missing before and after."""
    ticket = position(broker, **before)
    text = text_answer("trade_modify", ticket=ticket, dry_run=False, **request_)
    assert (f"stop_change: {change}" in text) is (change is not None)
    stop = broker.book[0][2]
    assert stop == (0.0 if change == "removed" else 1.095 if change == "added" else before["sl"])
    assert ("nothing limits the loss of position" in text) is (stop == 0.0)


def test_a_new_target_shows_the_stop_and_what_can_be_lost_all_the_same(broker):
    answer = modify(position(broker), take_profit=1.13)
    assert (answer["risk_to_stop"], answer["result_at_stop"]) == ({"after": 500.0, "after_pct_of_equity": 5.0}, {"after": -500.0})
    without = json_answer("trade_modify", ticket=position(broker, sl=0.0), take_profit=1.13)
    assert without["stop_loss"] is None and not {"risk_to_stop", "result_at_stop"} & without.keys()


@pytest.mark.parametrize("side, stop, result", [
    (BUY, 1.0953, {"before": -500.0, "after": -470.0}), (BUY, 1.1, {"before": -500.0, "after": 0.0}),
    (BUY, 1.102, {"before": -500.0, "after": 200.0}), (SELL, 1.098, {"before": -500.0, "after": 200.0}),
])
def test_the_answer_says_what_the_trade_brings_at_its_new_stop(broker, side, stop, result):
    """At break-even it still said that something could be lost, counted from the present price."""
    ticket = position(broker, side)
    broker.quote(*((1.104, 1.1041) if side == BUY else (1.0959, 1.096)))
    for dry_run in (True, False):
        assert modify(ticket, stop_loss=stop, dry_run=dry_run)["result_at_stop"] == result


def test_a_stop_that_moves_with_its_order_is_not_called_unchanged(broker):
    """'stop_change: unchanged' stood next to an old and a new stop, and the risk was missing."""
    answer = modify(order(broker), price=1.091, stop_loss=1.086)
    assert (answer["previous_stop_loss"], answer["new_stop_loss"]) == (1.085, 1.086)
    assert "stop_change" not in answer and answer["risk_to_stop"]["after"] == 50.0 and "result_at_stop" not in answer


def test_the_advice_to_set_limits_only_comes_with_a_higher_risk(broker):
    """172 characters about guardrails stood under every tightened stop."""
    ticket = position(broker)
    assert "guardrails_not_configured" not in codes(modify(ticket, stop_loss=1.098))
    assert "guardrails_not_configured" in codes(modify(ticket, stop_loss=1.09))


@pytest.mark.parametrize("change, name, risk", [
    ({"price": 1.095}, "widened", (50.0, 100.0)), ({"price": 1.087}, "tightened", (50.0, 20.0)),
    ({"stop_loss": 1.08}, "widened", (50.0, 100.0)), ({"clear_stop_loss": True}, "removed", (50.0, None)),
])
def test_the_risk_of_a_waiting_order_counts_from_its_entry(broker, change, name, risk):
    ticket = order(broker)
    for dry_run in (True, False):
        answer = modify(ticket, dry_run=dry_run, **change)
        assert answer["stop_change"] == name
        assert (answer["risk_to_stop"]["before"], answer["risk_to_stop"].get("after")) == risk


def test_the_risk_of_a_stop_limit_order_counts_from_its_limit(broker):
    """It is filled at the limit, not where it is triggered."""
    ticket = order(broker, "BUY_STOP_LIMIT", 1.11, 1.10, stop_limit_price=1.105)
    assert modify(ticket, stop_loss=1.101)["risk_to_stop"] == {
        "before": 50.0, "before_pct_of_equity": 0.5, "after": 40.0, "after_pct_of_equity": 0.4,
    }


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_new_stop_that_protects_nothing_is_refused_as_for_a_new_order(monkeypatch, dry_run):
    """A typing error moved the stop to where four times the account would be lost, and the preview said yes."""
    broker = Broker().add().install(monkeypatch)
    ticket = position(broker)
    for stop, code, words in (
        (0.005, "stop_loss_too_far", "clear_stop_loss=true"), (0.9, "stop_loss_exceeds_equity", "Use a closer stop."),
    ):
        answer = modify(ticket, stop_loss=stop, dry_run=dry_run)
        assert (answer["success"], answer["blockers"]) == (False, [code]) and words in answer["remediation"]
    broker._change(ticket, sl=0.005)  # It can be there already, and must not stop anybody from moving the target.
    assert modify(ticket, take_profit=1.13, dry_run=dry_run)["success"] is True


@pytest.mark.parametrize("before, stop_loss, warned", [
    (1.095, 1.098, False), (1.095, 1.09, True), (0.0, 1.09, True), (1.0, 1.05, False), (0.0, 1.098, False),
])
def test_a_stop_that_costs_much_is_named_if_it_costs_more_than_before(broker, before, stop_loss, warned):
    answer = modify(position(broker, volume=0.5, sl=before), stop_loss=stop_loss)
    assert answer["success"] is True and ("high_risk" in codes(answer)) is warned


def test_a_new_stop_inside_the_spread_is_named(broker):
    ticket = position(broker)
    assert "stop_within_spread" in codes(modify(ticket, stop_loss=1.09995))
    assert "stop_within_spread" not in codes(modify(ticket, take_profit=1.13))
    waiting = order(broker)
    for price, warned in ((1.0852, False), (1.0851, True)):  # The stop stays, and the entry comes close to it.
        assert ("stop_within_spread" in codes(modify(waiting, price=price))) is warned


def test_a_price_that_is_rounded_is_shown(monkeypatch):
    """The answer pretended that the user had asked for the rounded price."""
    broker = Broker().add(
        "US500", price=6010.0, spread=50, digits=2, point=0.01, trade_tick_size=0.25, trade_contract_size=1.0,
    ).install(monkeypatch)
    ticket = broker.open(BUY, 1.0, 6010.0, symbol="US500")
    for dry_run in (True, False):
        answer = modify(ticket, stop_loss=5999.90, dry_run=dry_run)
        assert answer["new_stop_loss"] == 6000.0 and "5999.9 is sent as 6000.0" in warning(answer, "price_rounded")


# --- what the broker gets


def test_the_level_that_is_not_named_stays(broker):
    ticket = position(broker)
    modify(ticket, stop_loss=1.097)
    modify(ticket, take_profit=1.13)
    assert broker.book == [("BUY", 1.0, 1.097, 1.13)]
    assert broker.sent[0] == {
        "action": broker.TRADE_ACTION_SLTP, "symbol": "EURUSD", "position": ticket, "sl": 1.097, "tp": 1.12, "magic": 234000,
    }


def test_values_that_are_there_already_are_not_sent(broker):
    first, second = position(broker), order(broker)
    for answer in (modify(first, stop_loss=1.095), modify(second, price=1.09), modify(first, take_profit=1.12, dry_run=True)):
        assert (answer["success"], answer["no_change"], answer["no_action"]) == (True, True, True)
        assert not answer.get("order_sent") and "warnings" not in answer
    assert not broker.sent


def test_a_waiting_order_keeps_what_is_not_changed(monkeypatch):
    broker = Broker().add().install(monkeypatch)
    ticket = order(broker, "BUY_STOP_LIMIT", 1.11, 1.10, stop_limit_price=1.105, take_profit=1.13, volume=0.5)
    broker.orders[0] = broker.orders[0]._replace(volume_current=0.3)
    answer = modify(ticket, stop_loss=1.101)
    (request,) = broker.sent
    assert [request[name] for name in ("order", "type", "volume", "price", "stoplimit", "sl", "tp")] == [
        ticket, broker.ORDER_TYPE_BUY_STOP_LIMIT, 0.3, 1.11, 1.105, 1.101, 1.13,
    ]
    assert "comment" not in request
    assert (answer["price"], answer["stop_limit_price"], answer["new_stop_loss"]) == (1.11, 1.105, 1.101)


def test_the_price_of_an_order_stays_if_only_its_stop_changes(monkeypatch):
    """A price between two steps of the symbol was moved to the next step, without being asked for."""
    broker = Broker().add(trade_tick_size=5e-5).install(monkeypatch)
    ticket = order(broker)
    broker.orders[0] = broker.orders[0]._replace(price_open=1.09003)
    answer = modify(ticket, stop_loss=1.08)
    assert broker.sent[0]["price"] == 1.09003 and (answer["price"], codes(answer)) == (
        1.09003, ["stop_widened", "guardrails_not_configured"],
    )


@pytest.mark.parametrize("kind, stored, shown", [
    ("GTC", None, "GTC"), ("SPECIFIED", "2026-12-27 02:07", "2026-12-27T02:07:00Z"),
    # An order that ends with a day has the start of this day on the broker's clock.
    ("DAY", "2026-12-21 22:00", "2026-12-22T22:00:00Z"), ("SPECIFIED_DAY", "2026-12-26 22:00", "2026-12-27T22:00:00Z"),
])
def test_the_end_of_an_order_stays_whatever_its_kind_is(broker, kind, stored, shown):
    """The date was left out for orders that end with a day, so a broker refused every change of them."""
    ticket, code, ends = order(broker), getattr(broker, f"ORDER_TIME_{kind}"), utc(stored) if stored else 0
    broker.orders[0] = broker.orders[0]._replace(type_time=code, time_expiration=ends)
    answer = modify(ticket, price=1.091)
    (request,) = broker.sent
    assert request["type_time"] == code and ("expiration" in request) is kind.startswith("SPECIFIED")
    assert (broker.orders[0].type_time, broker.orders[0].time_expiration) == (code, ends)
    assert (answer["success"], answer["expiration"], answer["verification_status"]) == (True, shown, "verified")


def test_a_new_end_is_shown_as_a_time(broker):
    ticket = order(broker, expiration="2 hours")
    answer = modify(ticket, expiration="2026-12-23 12:00 UTC")
    assert (answer["previous_expiration"], answer["new_expiration"]) == ("2026-12-22T16:00:00Z", "2026-12-23T12:00:00Z")
    assert answer["expiration_broker_time"] == "2026-12-23T14:00:00+02:00"
    assert modify(ticket, expiration="GTC")["new_expiration"] == "GTC"
    assert broker.orders[0].type_time == broker.ORDER_TIME_GTC


def test_an_order_can_be_changed_to_end_with_the_trading_day(broker):
    """The real broker takes that, and mtdata said that DAY is only for new orders."""
    ticket = order(broker)
    for dry_run in (True, False):
        answer = modify(ticket, expiration="DAY", dry_run=dry_run)
        assert (answer["success"], answer["new_expiration"]) == (True, "2026-12-22T22:00:00Z")
        assert answer["expiration_broker_time"] == "2026-12-23T00:00:00+02:00" and "broker_adjusted" not in answer
    assert broker.orders[0].type_time == broker.ORDER_TIME_DAY
    assert modify(ticket, expiration="DAY")["no_change"] is True


def test_an_end_in_the_same_minute_is_no_change(broker):
    """The broker cuts the seconds, so mtdata waited for an end that never came: 'not visible yet', for ever."""
    ticket = order(broker)
    broker.wait(10)
    start, answer = broker.now, modify(ticket, expiration="3 hours")
    assert (answer["new_expiration"], answer["verification_status"]) == ("2026-12-22T17:01:00Z", "verified")
    assert broker.now == start and "broker_adjusted" not in answer
    broker.wait(30)
    assert modify(ticket, expiration="3 hours")["no_change"] is True
    broker.wait(60)
    assert modify(ticket, expiration="3 hours")["new_expiration"] == "2026-12-22T17:02:00Z"


def test_a_new_end_follows_the_rules_of_a_new_order(monkeypatch):
    """A broker that ends orders with a date refused every new end, because it got a time."""
    broker = Broker().add(expiration_mode=8).install(monkeypatch)
    ticket = order(broker, expiration="2026-12-28")
    answer = modify(ticket, expiration="2026-12-30")
    assert (broker.sent[0]["type_time"], answer["success"]) == (broker.ORDER_TIME_SPECIFIED_DAY, True)
    assert (answer["new_expiration"], answer["expiration_broker_time"]) == ("2026-12-30T22:00:00Z", "2026-12-31T00:00:00+02:00")
    assert broker.orders[0].time_expiration == utc("2026-12-29 22:00") and "broker_adjusted" not in answer
    assert modify(ticket, expiration="2026-12-30")["no_change"] is True
    for dry_run in (True, False):
        assert modify(ticket, expiration="2 hours", dry_run=dry_run)["error_code"] == "expiration_not_allowed"
    assert len(broker.sent) == 1


@pytest.mark.parametrize("volumes, code", [({"volume_current": 0.0}, "invalid_pending_order_volume"),
                                           ({"type": 99}, "unsupported_pending_order_type")])
def test_an_order_that_makes_no_sense_is_left_alone(broker, volumes, code):
    ticket = order(broker)
    broker.orders[0] = broker.orders[0]._replace(**volumes)
    assert modify(ticket, price=1.091)["error_code"] == code and not broker.sent


def test_a_position_that_does_not_say_its_side_is_left_alone(broker):
    ticket = position(broker)
    broker._change(ticket, type=None)
    broker._valued = lambda row: row
    assert modify(ticket, stop_loss=1.09)["error_code"] == "unknown_position_side" and not broker.sent


def test_a_level_that_stays_has_to_keep_its_distance_as_well(monkeypatch):
    """Both levels go out in one request, so both are checked."""
    broker = Broker().add(trade_stops_level=30).install(monkeypatch)
    answer = modify(position(broker, sl=1.0999), take_profit=1.13)
    assert (answer["error_code"], broker.sent) == ("invalid_stop_loss", [])


def test_a_limit_price_is_only_for_orders_that_have_one(broker):
    """Once its trigger is reached, a stop limit order is a plain limit order, and nothing said so."""
    waiting, stop = order(broker, "BUY_STOP_LIMIT", 1.11, 1.10, stop_limit_price=1.105), order(broker, "BUY_STOP", 1.11, 1.10)
    broker.trigger(waiting)
    broker.quote(1.1, 1.1001)
    for ticket, explained in ((waiting, True), (stop, False)):
        answer = modify(ticket, stop_limit_price=1.104)
        assert answer["error_code"] == "stop_limit_price_not_allowed" and not broker.sent
        text = f"order {ticket} is a BUY_LIMIT. If you placed it as BUY_STOP_LIMIT, its trigger was reached, and price is its limit now."
        assert (text in answer["error"]) is explained


# --- what became of it


@pytest.mark.parametrize("lag", [0.06, 0.8])
@pytest.mark.parametrize("change", [{"stop_loss": 1.085}, {"price": 1.091}])
def test_values_that_show_up_late_are_waited_for(broker, lag, change):
    """The old stop was called verified, and adjusted by the broker, so an agent corrected a stop that was right."""
    ticket = order(broker, stop_loss=1.08) if "price" in change else position(broker, sl=1.08)
    broker.lag = lag
    answer = modify(ticket, **change)
    (name, value), = change.items()
    assert (answer["success"], answer["verification_status"], answer[f"new_{name}"]) == (True, "verified", value)
    assert "broker_adjusted" not in answer


def test_values_that_do_not_show_up_within_a_second_are_not_called_verified(broker):
    ticket, broker.lag = position(broker), 60.0
    start, answer = broker.now, modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["verification_status"], answer["new_stop_loss"]) == (True, "pending", 1.097)
    assert "change_not_visible_yet" in codes(answer) and "broker_adjusted" not in answer
    assert 0.5 < broker.now - start < 2


def test_an_end_that_the_broker_moves_is_shown_with_the_one_asked_for(broker):
    ticket = order(broker)
    broker.replies = [lambda request: broker.execute({**request, "expiration": request["expiration"] + 60})]
    answer = modify(ticket, expiration="2026-12-23 12:00 UTC")
    assert (answer["success"], answer["broker_adjusted"]) == (True, True)
    assert (answer["requested_expiration"], answer["new_expiration"]) == ("2026-12-23T12:00:00Z", "2026-12-23T12:01:00Z")


def test_values_that_the_broker_adjusts_are_shown_with_the_ones_asked_for(broker):
    ticket = position(broker)
    broker.replies = [lambda request: broker.execute({**request, "sl": 1.0969})]
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["broker_adjusted"], answer["verification_status"]) == (True, True, "verified")
    assert (answer["previous_stop_loss"], answer["requested_stop_loss"], answer["new_stop_loss"]) == (1.095, 1.097, 1.0969)


@pytest.mark.parametrize("change", [{"stop_loss": 1.085}, {"price": 1.091}])
@pytest.mark.parametrize("reply", ["lost", "TIMEOUT", "PLACED", "NO_CHANGES"])
def test_the_list_decides_after_a_reply_that_is_not_final(broker, reply, change):
    """After 10008 the answer was 'Failed to modify position', while the stop was set already."""
    def answered(request):
        broker.execute(request)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{reply}"), request)

    ticket = order(broker, stop_loss=1.08) if "price" in change else position(broker, sl=1.08)
    broker.replies = [broker.lose_reply if reply == "lost" else answered]
    answer = modify(ticket, **change)
    assert (answer["success"], answer["verification_status"], len(broker.sent)) == (True, "verified", 1), answer


@pytest.mark.parametrize("reply, success, code", [
    ("TIMEOUT", False, "order_send_ambiguous"), ("NO_CHANGES", False, "change_not_applied"), ("PLACED", True, None),
])
def test_a_change_that_does_not_show_is_no_silent_success(broker, reply, success, code):
    ticket = position(broker)
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{reply}")]
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer.get("error_code"), answer["order_sent"]) == (success, code, True)
    assert answer.get("ambiguous") is (True if reply == "TIMEOUT" else None)
    assert answer.get("verification_status") == ("pending" if success else None) and broker.book[0][2] == 1.095


@pytest.mark.parametrize("reply, success", [("DONE", True), ("TIMEOUT", False), ("NO_CHANGES", False)])
def test_a_list_that_cannot_be_read_afterwards_proves_nothing(broker, monkeypatch, reply, success):
    def blind(request):
        monkeypatch.setattr(broker, "positions_get", lambda **_filters: None)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{reply}"), request)

    ticket = position(broker)
    broker.replies = [blind]
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["order_sent"], len(broker.sent)) == (success, True, 1)
    assert answer["verification_status"] == "pending" if success else "cannot be read now" in answer["error"]


def test_a_refusal_names_the_reason(broker):
    ticket = position(broker)
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = modify(ticket, stop_loss=1.097)
    assert answer["error"] == f"The broker refused to change position {ticket}: the market is closed."
    assert (answer["error_code"], answer["retcode_name"], answer["order_sent"]) == (
        "market_closed", "TRADE_RETCODE_MARKET_CLOSED", True,
    )


def test_a_change_that_does_not_leave_the_computer_was_not_sent(broker):
    broker.replies = [broker.refuse((-8, "AutoTrading disabled"))]
    answer = modify(position(broker), stop_loss=1.097)
    assert (answer["error_code"], answer["order_sent"]) == ("order_not_sent", False)


def test_the_text_of_the_broker_is_no_comment(broker):
    """Modify and cancel called it 'comment', which is the tag of an order."""
    answer = modify(position(broker), stop_loss=1.097, detail="full")
    assert answer["broker_message"] == "Request executed" and "comment" not in answer
    assert "broker_message" not in modify(1001, stop_loss=1.098)


# --- tickets that are something else


@pytest.mark.parametrize("dry_run", [True, False])
def test_an_order_that_has_just_been_filled_is_not_just_missing(broker, dry_run):
    ticket = order(broker)
    broker.fill(ticket)
    answer = modify(ticket, price=1.091, dry_run=dry_run)
    assert (answer["success"], answer["error_code"]) == (False, "order_already_filled")
    assert f"position {ticket} (BUY 0.1 EURUSD) is open" in answer["error"] and "stop_loss" in answer["remediation"]
    assert modify(ticket, stop_loss=1.08)["success"] is True


def test_a_price_is_not_for_a_position(broker):
    """Its order may have been filled at once, so the answer must not speak of a pending order."""
    answer = modify(position(broker, sl=0.0), price=1.09)
    assert answer["error"] == "Order 1001 was filled, and position 1001 (BUY 1 EURUSD) is open. It has no stop loss."
    assert (answer["stop_loss"], answer["take_profit"], broker.sent) == (None, 1.12, [])


def test_a_position_that_is_closed_says_when(broker):
    """An agent that moves a stop learns that the stop was hit, instead of 'not found'."""
    ticket = position(broker)
    close(ticket=ticket)
    answer = modify(ticket, stop_loss=1.097)
    assert (answer["success"], answer["error_code"]) == (False, "position_closed") and "was closed at 2026-12-22" in answer["error"]


def test_a_position_with_a_new_ticket_is_changed_and_named(broker):
    old = position(broker)
    new = broker.reopen(old)
    answer = modify(old, stop_loss=1.097)
    assert (answer["success"], answer["ticket"]) == (True, new) and str(old) in warning(answer, "ticket_changed")


# --- previews


@pytest.mark.parametrize("kind", ["position", "order"])
def test_a_preview_is_no_yes_while_the_terminal_cannot_trade(broker, kind):
    ticket = position(broker) if kind == "position" else order(broker)
    broker.autotrading = False
    answer = modify(ticket, stop_loss=1.08, dry_run=True)
    assert (answer["success"], answer["preview_ok"], answer["blockers"]) == (False, False, ["execution_not_ready"])
    assert "AutoTrading" in answer["error"] and not broker.sent


def test_a_blocked_preview_names_every_reason(broker):
    answer = modify(position(broker), stop_loss=1.2, take_profit=1.0, dry_run=True)
    assert answer["blockers"] == ["invalid_stop_loss", "invalid_take_profit"] and not broker.sent


@pytest.mark.parametrize("side, missing, success", [(BUY, "ask", True), (BUY, "bid", False), (SELL, "bid", True)])
def test_a_stop_can_be_moved_while_the_other_side_of_the_quote_is_missing(broker, side, missing, success):
    """Only the price that would close the position says whether a stop is possible."""
    ticket = position(broker, side)
    broker.quote(**{"bid": 1.1, "ask": 1.1001, missing: 0.0})
    answer = modify(ticket, stop_loss=1.097 if side == BUY else 1.103)
    assert (answer["success"], len(broker.sent)) == (success, int(success))
    assert success or answer["error_code"] == "quote_unavailable" and "There is no bid" in answer["error"]


def test_an_old_quote_does_not_keep_anybody_from_moving_a_stop(monkeypatch):
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59").install(monkeypatch)
    ticket = position(broker)
    assert modify(ticket, stop_loss=1.097, dry_run=True)["preview_ok"] is True
    assert modify(ticket, stop_loss=1.097)["success"] is True


@pytest.mark.parametrize("change, texts", [
    ({"price": 1e-9}, ["price must be a price above zero, not 1e-09."]),
    ({}, ["Pending order {ticket} has no valid price to keep."]),
])
def test_a_price_that_is_none_is_refused_once(broker, change, texts):
    ticket = order(broker)
    if not change:
        broker.orders[0] = broker.orders[0]._replace(price_open=0.0)
    answer = modify(ticket, stop_loss=1.08, **change)
    assert answer["error"] == " ".join(texts).format(ticket=ticket) and not broker.sent


@pytest.mark.parametrize("request_, code", [
    ({"stop_loss": 0}, "protection_clear_requires_flag"), ({"take_profit": 0}, "protection_clear_requires_flag"),
    ({"clear_stop_loss": True, "stop_loss": 1.09}, "conflicting_protection_fields"), ({}, "no_modification_fields"),
    ({"expiration": "gibberish"}, "invalid_pending_expiration"), ({"expiration": 0}, "invalid_pending_expiration"),
])
def test_a_request_that_makes_no_sense_changes_nothing(broker, request_, code):
    ticket = position(broker)
    for dry_run in (True, False):
        answer = modify(ticket, dry_run=dry_run, **request_)
        assert (answer["success"], answer["error_code"], answer["ticket"]) == (False, code, ticket)
        assert not {"no_action", "validation", "validation_passed"} & answer.keys()
    assert not broker.sent
