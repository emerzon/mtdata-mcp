"""Live closes: what reaches the broker, what is open afterwards, and what the answer says about it."""

from types import SimpleNamespace

import pytest

from mtdata.core.trading import closing
from tests.core._terminal import text_answer
from tests.trading._broker import BUY, SELL, Broker, close, codes, place

INSTANT = 1  # SYMBOL_TRADE_EXECUTION_INSTANT


def answered(broker, name, *, carried_out=True):
    """The broker carries out the request, or not, and answers with this code."""
    def reply(request):
        done = broker.execute(request) if carried_out else None
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{name}"), request, order=done.order if done else 0)
    return reply


# --- one position


@pytest.mark.parametrize("side, opposite, price", [(BUY, SELL, 1.1), (SELL, BUY, 1.1001)])
def test_a_close_sends_the_opposite_order_for_the_whole_position(broker, side, opposite, price):
    other, ticket = broker.open(side, 0.5), broker.open(side, 0.3, magic=7)
    answer = close(ticket=ticket, comment="time is over")
    (request,) = broker.sent
    assert (request["type"], request["volume"], request["price"], request["position"], request["magic"]) == (
        opposite, 0.3, price, ticket, 7,
    )
    assert request["comment"] == "time is over"
    assert (answer["success"], answer["result"], answer["closed_volume"], answer["position_volume_left"]) == (
        True, "closed", 0.3, 0,
    )
    assert [row.ticket for row in broker.positions] == [other]


def test_after_a_partial_close_every_reader_sees_what_is_left(broker):
    """remaining_volume was 0 in JSON and 0.75 in the text of MCP: the rest of the order, and that of the position."""
    ticket = broker.open(BUY, 1.0)
    answer = close(ticket=ticket, volume=0.25)
    assert (answer["success"], answer["closed_volume"], answer["position_volume_left"]) == (True, 0.25, 0.75)
    assert "unfilled_volume" not in answer and broker.book == [("BUY", 0.75, 0.0, 0.0)]
    text = text_answer("trade_close", ticket=ticket, volume=0.25, dry_run=False)
    assert "position_volume_left: 0.5" in text and "remaining_volume" not in text


def test_a_short_answer_names_everything_once(broker):
    """It had 32 fields and the ticket four times."""
    ticket = broker.open(BUY, 0.6)
    answer = close(ticket=ticket, volume=0.21)
    assert answer["position_volume_left"] == 0.39  # It was 0.39999999999999997.
    assert [key for key, value in answer.items() if value == ticket] == ["ticket"]
    assert not {"attempts", "retcode", "comment", "volume"} & answer.keys()
    full = close(ticket=ticket, detail="full")
    assert full["attempts"][0]["retcode"] == broker.TRADE_RETCODE_DONE
    assert (full["entry_price"], full["quoted_price"], str(full["slippage_points"])) == (1.1, 1.1, "0.0")


def test_the_result_counts_swap_and_commission(broker):
    """A trade that lost 28.50 USD was reported with a profit of 20."""
    broker.commission = 3.5
    ticket = broker.open(BUY, 1.0, 1.0998, swap=-45.0)
    answer = close(ticket=ticket)
    assert [answer[name] for name in ("profit", "swap", "commission", "fee", "net_pnl")] == [20.0, -45.0, -3.5, 0.0, -28.5]
    assert "commission for opening" in answer["net_pnl_note"]


def test_each_part_has_its_own_result(broker):
    """The deals of earlier parts have the same position, and lie only seconds back."""
    ticket = broker.open(BUY, 1.0, 1.0998)
    first = close(ticket=ticket, volume=0.5)
    broker.quote(1.1002, 1.1003)
    second = close(ticket=ticket, volume=0.25)
    assert [answer["net_pnl"] for answer in (first, second)] == [10.0, 10.0]


def test_a_deal_that_does_not_show_yet_gives_no_result(broker, monkeypatch):
    monkeypatch.setattr(broker, "history_deals_get", lambda *_args, **_filters: ())
    ticket = broker.open(BUY, 1.0, 1.0998)
    answer = close(ticket=ticket)
    assert (answer["success"], answer["profit"], answer["net_pnl"], answer["price"]) == (True, None, None, 1.1)
    assert "trade_history" in answer["net_pnl_note"]


@pytest.mark.parametrize("volume, code, word", [
    (1.5, "invalid_volume", "has only 1 lots"), (0.005, "invalid_volume", "0.01"), (0.123, "invalid_volume", "step"),
])
def test_a_volume_that_does_not_fit_is_refused_in_the_preview_too(broker, volume, code, word):
    ticket = broker.open(BUY, 1.0)
    for answer in (close(ticket=ticket, volume=volume, dry_run=True), close(ticket=ticket, volume=volume)):
        assert (answer["success"], answer["error_code"]) == (False, code) and word in answer["error"], answer
    assert not broker.sent


def test_what_would_stay_open_has_to_be_a_volume_that_the_broker_allows(monkeypatch):
    # close-1: real brokers take any rest, and so does the made-up one. Only mtdata refuses it.
    broker = Broker().add(volume_min=0.1).install(monkeypatch)
    ticket = broker.open(BUY, 1.0)
    for dry_run in (True, False):
        answer = close(ticket=ticket, volume=0.95, dry_run=dry_run)
        assert answer["error_code"] == "invalid_volume" and "0.05 lots would stay open" in answer["error"]
    assert not broker.sent


# --- a position that is larger than the largest order


@pytest.mark.parametrize("held, volume, least, parts", [
    (12.0, None, 0.01, [5.0, 5.0, 2.0]), (12.0, 7.0, 0.01, [5.0, 2.0]), (10.0, None, 0.01, [5.0, 5.0]),
    (5.05, None, 0.1, [4.95, 0.1]),
])
def test_a_position_above_the_largest_order_is_closed_in_parts(monkeypatch, held, volume, least, parts):
    """The broker refused the close, and mtdata a partial one, because more than one order would have stayed open."""
    broker = Broker(equity=1e6).add(volume_max=5.0, volume_min=least).install(monkeypatch)
    ticket = broker.open(BUY, held)
    shown = close(ticket=ticket, volume=volume, dry_run=True)
    assert shown["orders_needed"] == len(parts) and codes(shown) == ["closed_in_parts"]
    answer = close(ticket=ticket, volume=volume)
    assert [request["volume"] for request in broker.sent] == parts
    assert answer["success"] is True and answer["closed_volume"] == sum(parts)
    assert sum(lots for _side, lots, _sl, _tp in broker.book) == pytest.approx(held - sum(parts))


def test_a_stop_that_closes_the_last_part_is_told_apart_from_the_parts_before(monkeypatch):
    broker = Broker(equity=1e6).add(volume_max=5.0).install(monkeypatch)
    ticket = broker.open(BUY, 12.0, sl=1.09)
    broker.replies = [lambda request: (broker.execute(request), broker.hit_stop(ticket))[0]]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["closed_volume"], answer["position_volume_left"]) == (True, 5.0, 0)
    assert "closed the rest" in answer["message"] and not broker.book


@pytest.mark.parametrize("limits", [
    {"volume_max": 0.005, "volume_min": 0.01}, {"volume_max": 0.5, "volume_min": 2.0}, {"volume_max": None, "volume_min": None},
])
def test_limits_that_make_no_sense_leave_the_volume_to_the_broker(limits):
    assert closing.parts(1.0, SimpleNamespace(volume_step=0.01, **limits)) == 1


@pytest.mark.parametrize("second", ["MARKET_CLOSED", "TIMEOUT"])
def test_the_first_refusal_or_unclear_reply_ends_a_close_in_parts(monkeypatch, second):
    broker = Broker(equity=1e6).add(volume_max=5.0).install(monkeypatch)
    ticket = broker.open(BUY, 12.0)
    broker.replies = [broker.execute, getattr(broker, f"TRADE_RETCODE_{second}")]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["closed_volume"], len(broker.sent)) == (False, 5.0, 2)
    if second == "MARKET_CLOSED":
        assert (answer["result"], answer["position_volume_left"], answer["unfilled_volume"]) == ("partly_closed", 7.0, 7.0)
        assert "Only 5 of 12 lots" in answer["error"] and "the market is closed" in answer["error"]
    else:
        assert (answer["result"], answer["error_code"], answer["ambiguous"]) == ("unknown", "order_send_ambiguous", True)


# --- what the broker answers


def test_a_refusal_says_why_and_what_to_do(broker):
    """It read 'Failed to send close order' with order_sent=false, whatever the reason was."""
    ticket = broker.open(BUY, 0.1)
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = close(ticket=ticket)
    assert answer["error"] == f"The broker refused to close position {ticket}: the market is closed."
    assert (answer["error_code"], answer["retcode"], answer["retcode_name"]) == (
        "market_closed", 10018, "TRADE_RETCODE_MARKET_CLOSED",
    )
    assert (answer["success"], answer["order_sent"], answer["result"]) == (False, True, "not_closed")
    assert answer["remediation"] and "last_error" not in answer and "Success" not in str(answer)
    assert len(broker.sent) == 1


def test_a_request_that_does_not_leave_the_computer_was_not_sent(broker):
    ticket = broker.open(BUY, 0.1)
    broker.replies = [broker.refuse((-8, "AutoTrading disabled"))]
    answer = close(ticket=ticket)
    assert (answer["error_code"], answer["order_sent"]) == ("order_not_sent", False)
    assert "AutoTrading disabled" in answer["error"]


@pytest.mark.parametrize("reply", ["lost", "TIMEOUT", "ERROR", "CONNECTION", "PLACED"])
def test_after_an_unclear_reply_one_look_shows_that_the_position_is_gone(broker, reply):
    """The user was told to look whether the position was still open, and a repeated close could follow."""
    ticket = broker.open(BUY, 0.1)
    broker.replies = [broker.lose_reply if reply == "lost" else answered(broker, reply)]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["position_volume_left"]) == (True, "closed", 0), answer
    assert answer["closed_volume"] == 0.1 and len(broker.sent) == 1


@pytest.mark.parametrize("reply, result, code", [
    ("TIMEOUT", "unknown", "order_send_ambiguous"), ("PLACED", "queued", "order_queued"),
])
def test_a_position_that_is_still_listed_after_an_unclear_reply_stays_an_open_question(broker, reply, result, code):
    ticket = broker.open(BUY, 0.1)
    broker.replies = [answered(broker, reply, carried_out=False)]
    start, answer = broker.now, close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["error_code"]) == (False, result, code)
    assert "before you send it again" in answer["remediation"]
    assert broker.now - start < 2 and len(broker.sent) == 1


def test_a_part_that_was_closed_without_a_reply_is_counted(broker):
    ticket, broker.depth, broker.replies = broker.open(BUY, 0.5), 0.2, [broker.lose_reply]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], len(broker.sent)) == (False, "unknown", 1)
    assert (answer["closed_volume"], answer["position_volume_left"]) == (0.2, 0.3)


def test_a_position_that_was_closed_in_the_meantime_is_no_failure(broker):
    ticket = broker.open(BUY, 0.1, sl=1.09)
    broker.replies = [lambda request: (broker.hit_stop(ticket), broker.execute(request))[1]]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["closed_volume"]) == (True, "already_closed", 0)


def test_a_partial_close_that_somebody_else_makes_unnecessary_is_not_called_a_closed_position(broker):
    """The answer said that the position was gone, with 0.7 lots still open."""
    ticket = broker.open(BUY, 1.0)

    def meanwhile(request):
        broker._change(ticket, volume=0.7)
        return broker.reply(broker.TRADE_RETCODE_MARKET_CLOSED, request)

    broker.replies = [meanwhile]
    answer = close(ticket=ticket, volume=0.3)
    assert (answer["success"], answer["result"], answer["error_code"]) == (False, "not_closed", "market_closed")
    assert answer["position_volume_left"] == 0.7


@pytest.mark.parametrize("request_, success, result, left", [
    ({}, False, "partly_closed", 0.3), ({"volume": 0.1}, True, "closed", 0.6),
])
def test_what_an_order_adds_during_the_close_is_still_open(monkeypatch, request_, success, result, left):
    """On a netting account. The answer was success=true and position_volume_left=0."""
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket = broker.open(BUY, 0.4)
    order = place(order_type="BUY_LIMIT", price=1.09, volume=0.3, require_stop_loss=False)["order"]
    broker.replies = [lambda request: (broker.fill(order), broker.execute(request))[1]]
    answer = close(ticket=ticket, **request_)
    assert (answer["success"], answer["result"], answer["position_volume_left"]) == (success, result, left)
    assert broker.book[0][1] == left and "still_listed" not in codes(answer)


@pytest.mark.parametrize("lag, warnings", [(0.5, []), (60.0, ["still_listed"])])
def test_the_word_of_the_broker_that_a_position_is_closed_is_compared_with_the_list(broker, lag, warnings):
    ticket, broker.lag = broker.open(BUY, 0.1, sl=1.09), lag
    broker.replies = [lambda request: (broker.execute(request), broker.reply(broker.TRADE_RETCODE_POSITION_CLOSED, request))[1]]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], codes(answer)) == (True, "already_closed", warnings)


def test_a_list_that_lags_behind_does_not_make_a_close_uncertain(broker):
    broker.lag = 0.5
    ticket = broker.open(BUY, 1.0, 1.0998)
    answer = close(ticket=ticket, volume=0.4)
    assert (answer["success"], answer["position_volume_left"], answer["net_pnl"]) == (True, 0.6, 8.0)
    broker.lag = 60.0
    answer = close(ticket=ticket)
    assert (answer["success"], answer["position_volume_left"], codes(answer)) == (True, 0, ["still_listed"])


@pytest.mark.parametrize("volume", [None, True, 0.0, -0.1, 0.4, float("inf"), float("nan")])
def test_a_fill_without_a_believable_volume_is_settled_by_the_list(broker, volume):
    def strange(request):
        reply = broker.execute(request)
        reply.volume = volume
        return reply

    ticket = broker.open(BUY, 0.3)
    broker.replies = [strange]
    answer = close(ticket=ticket, volume=0.2)
    assert (answer["success"], answer["closed_volume"], answer["position_volume_left"]) == (True, 0.2, 0.1)


def test_a_market_that_cannot_take_everything_closes_a_part(broker):
    """Fill-or-kill came first, so nothing was closed."""
    broker.depth = 6.0
    ticket = broker.open(BUY, 10.0)
    answer = close(ticket=ticket)
    assert broker.sent[0]["type_filling"] == broker.ORDER_FILLING_IOC
    assert (answer["success"], answer["result"], answer["closed_volume"], answer["unfilled_volume"]) == (
        False, "partly_closed", 6.0, 4.0,
    )
    assert "Only 6 of 10 lots" in answer["error"] and broker.book[0][1] == 4.0


@pytest.mark.parametrize("later", [True, False])
def test_a_rest_that_stays_in_the_market_is_not_closed_a_second_time(broker, later):
    """The advice was to close the rest, while the order for it was still working. On a netting account that opens a position."""
    broker.strict, ticket = False, broker.open(BUY, 1.0)

    def a_part_first(request):
        reply = broker.execute(request, volume=0.4, retcode=broker.TRADE_RETCODE_DONE_PARTIAL)
        if later:
            broker.execute({**request, "volume": 0.6})
            broker.deals[-1] = broker.deals[-1]._replace(order=reply.order)
        return reply

    broker.replies = [broker.TRADE_RETCODE_INVALID_FILL, broker.TRADE_RETCODE_INVALID_FILL, a_part_first]
    answer = close(ticket=ticket)
    assert broker.sent[-1]["type_filling"] == broker.ORDER_FILLING_RETURN
    if later:
        assert (answer["success"], answer["closed_volume"], answer["position_volume_left"]) == (True, 1.0, 0)
    else:
        assert (answer["success"], answer["error_code"], answer["closed_volume"]) == (False, "order_queued", 0.4)
        assert "Only 0.4 of 1 lots are closed so far" in answer["error"] and "before you send it again" in answer["remediation"]


def test_a_symbol_that_only_knows_fill_or_kill_gets_that_first(monkeypatch):
    broker = Broker().add(filling_mode=1).install(monkeypatch)
    close(ticket=broker.open(BUY, 0.1))
    assert [request["type_filling"] for request in broker.sent] == [broker.ORDER_FILLING_FOK]


# --- new tries


@pytest.mark.parametrize("busy, times", [
    ("PRICE_OFF", 2), ("TOO_MANY_REQUESTS", 2), ("LOCKED", 2), ("REQUOTE", 3), ("PRICE_CHANGED", 3), ("INVALID_FILL", 1),
])
def test_a_refusal_that_passes_is_tried_again(broker, busy, times):
    """'Too many requests' and its relatives ended a close at once."""
    ticket = broker.open(BUY, 0.1)
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{busy}")] * times
    assert close(ticket=ticket)["success"] is True
    assert len(broker.sent) == times + 1 and not broker.book


def test_a_busy_broker_is_not_asked_for_ever(broker):
    ticket = broker.open(BUY, 0.1)
    broker.refuses = lambda _request: broker.TRADE_RETCODE_TOO_MANY_REQUESTS
    start, answer = broker.now, close(ticket=ticket, detail="full")
    assert (answer["error_code"], answer["tries"], len(broker.sent)) == ("too_many_requests", 5, 5)
    assert 3.5 < broker.now - start < 5 and broker.book


def test_a_position_that_is_gone_is_not_closed_a_second_time(broker):
    """After 'request locked', an earlier request for the same position may still have been carried out."""
    ticket = broker.open(BUY, 0.1)
    broker.replies = [answered(broker, "LOCKED")]
    answer = close(ticket=ticket)
    assert (answer["success"], len(broker.sent)) == (True, 1)


@pytest.mark.parametrize("busy", ["TOO_MANY_REQUESTS", "REQUOTE"])
def test_no_try_closes_more_than_what_is_left_of_the_position(broker, busy):
    """On a netting account, the volume of the first try would have opened a position in the other direction."""
    ticket = broker.open(BUY, 1.0)

    def somebody_closes_a_part(request):
        broker._change(ticket, volume=0.4)
        return broker.reply(getattr(broker, f"TRADE_RETCODE_{busy}"), request)

    broker.replies = [somebody_closes_a_part]
    answer = close(ticket=ticket)
    if busy == "REQUOTE":
        assert (len(broker.sent), answer["error_code"], answer["position_volume_left"]) == (1, "position_changed", 0.4)
    else:
        assert [request["volume"] for request in broker.sent] == [1.0, 0.4]


def test_a_failure_inside_mtdata_after_the_send_leaves_the_outcome_open(broker, monkeypatch):
    def fails(*_args, **_more):
        raise RuntimeError("strange reply")

    monkeypatch.setattr(closing.validation, "_market_fill_observation", fails)
    ticket = broker.open(BUY, 0.1)
    broker.replies = [lambda request: broker.reply(broker.TRADE_RETCODE_DONE, request)]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["ambiguous"]) == (False, "unknown", True)
    assert len(broker.sent) == 1


def test_a_single_failed_read_right_before_the_send_does_not_stop_a_close(broker, monkeypatch):
    known, reads = broker.positions_get, []

    def second_read_fails(**filters):
        reads.append(filters)
        return None if len(reads) == 2 else known(**filters)

    ticket = broker.open(BUY, 0.1)
    monkeypatch.setattr(broker, "positions_get", second_read_fails)
    assert close(ticket=ticket)["success"] is True


def test_a_try_that_does_not_leave_the_computer_does_not_hide_the_ones_before(broker):
    ticket = broker.open(BUY, 0.1)
    broker.replies = [broker.TRADE_RETCODE_REQUOTE, broker.refuse((-10004, "No IPC connection"))]
    answer = close(ticket=ticket)
    assert (answer["error_code"], answer["order_sent"]) == ("order_not_sent", True)


def test_a_close_works_without_the_data_of_the_symbol(broker, monkeypatch):
    def fails(_name):
        raise OSError("pipe closed")

    ticket = broker.open(BUY, 0.1)
    monkeypatch.setattr(broker, "symbol_info", fails)
    assert close(ticket=ticket, detail="full")["success"] is True and not broker.book


def test_no_try_follows_an_unclear_reply(broker):
    ticket = broker.open(BUY, 0.1)
    broker.replies = [ConnectionError("pipe closed"), broker.execute]
    answer = close(ticket=ticket)
    assert (answer["error_code"], answer["last_error"]["exception"]) == ("order_send_ambiguous", "ConnectionError")
    assert len(broker.sent) == 1 and broker.book


# --- the price


@pytest.mark.parametrize("spread, allowed", [(0, 20), (10, 20), (500, 1000)])
def test_the_allowed_slippage_grows_with_the_spread(monkeypatch, spread, allowed):
    """20 points are 0.20 USD for BTCUSD, whose spread is 5 USD."""
    broker = Broker().add().install(monkeypatch)
    broker.quote(1.1, round(1.1 + spread * 1e-5, 5))
    close(ticket=broker.open(BUY, 0.1))
    assert broker.sent[0]["deviation"] == allowed


def test_without_a_limit_a_close_follows_the_price(monkeypatch):
    """Getting out counts more than the price, so each new try starts from the newest quote."""
    broker = Broker().add(trade_exemode=INSTANT).install(monkeypatch)
    ticket = broker.open(BUY, 0.1)

    def falls(request):
        broker.quote(1.09, 1.0901)
        return broker.reply(broker.TRADE_RETCODE_REQUOTE, request)

    broker.replies = [falls]
    answer = close(ticket=ticket, detail="full")
    assert [request["price"] for request in broker.sent] == [1.1, 1.09]
    assert (answer["success"], answer["quoted_price"], answer["slippage_points"]) == (True, 1.1, 1000)


def test_a_limit_of_the_user_counts_from_the_first_quote(monkeypatch):
    broker = Broker().add(trade_exemode=INSTANT).install(monkeypatch)
    ticket = broker.open(BUY, 0.1)

    def falls(by):
        def reply(request):
            broker.quote(round(broker.symbols["EURUSD"].price - by, 5), 1.1001)
            return broker.reply(broker.TRADE_RETCODE_REQUOTE, request)
        return reply

    broker.replies = [falls(0.0002), falls(0.0004)]
    answer = close(ticket=ticket, deviation=50)
    assert [request["deviation"] for request in broker.sent] == [50, 30]
    assert (answer["error_code"], answer["order_sent"]) == ("price_moved_beyond_deviation", True) and broker.book


def test_a_limit_of_the_user_holds_for_all_tries_of_a_close(monkeypatch):
    """It counted anew after each pause for a busy broker, so a limit of 50 points let the price fall by 60."""
    broker = Broker().add(trade_exemode=INSTANT).install(monkeypatch)
    ticket = broker.open(BUY, 0.1)

    def busy(request):
        broker.quote(round(request["price"] - 0.0003, 5), 1.1001)
        return broker.reply(broker.TRADE_RETCODE_TOO_MANY_REQUESTS, request)

    broker.replies = [busy, busy]
    answer = close(ticket=ticket, deviation=50)
    assert [request["deviation"] for request in broker.sent] == [50, 20]
    assert (answer["error_code"], answer["order_sent"]) == ("price_moved_beyond_deviation", True) and broker.book


def test_a_limit_that_the_broker_ignores_stops_no_close(broker):
    ticket = broker.open(BUY, 0.1)

    def busy(request):
        broker.quote(1.09, 1.0901)
        return broker.reply(broker.TRADE_RETCODE_TOO_MANY_REQUESTS, request)

    broker.replies = [busy]
    assert close(ticket=ticket, deviation=5)["success"] is True


@pytest.mark.parametrize("deviation, prices", [(None, [1.1, 1.0999]), (20, [1.1, 1.0999]), (5, [1.1])])
def test_the_price_that_the_broker_offers_counts_if_the_terminal_lags_behind(monkeypatch, deviation, prices):
    """The terminal still showed the price that had just been refused, so every try was refused again."""
    broker = Broker().add(trade_exemode=INSTANT).install(monkeypatch)
    ticket = broker.open(BUY, 0.1)

    def offers(request):
        reply = broker.reply(broker.TRADE_RETCODE_REQUOTE, request)
        reply.bid = 1.0999
        return reply

    broker.replies = [offers]
    answer = close(ticket=ticket, deviation=deviation)
    assert [request["price"] for request in broker.sent] == prices
    assert answer["success"] is (len(prices) == 2), answer


def test_a_limit_without_any_effect_is_named(broker):
    ticket = broker.open(BUY, 0.1)
    for dry_run in (True, False):
        assert "deviation_has_no_effect" in codes(close(ticket=ticket, deviation=5, dry_run=dry_run))
