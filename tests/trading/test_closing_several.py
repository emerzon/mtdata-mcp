"""Live closes and cancels of several positions or orders, and what the answer says if not all of them work."""

import pytest

from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, SELL, Broker, close, codes, place

EVERYTHING = {"close_all": True, "confirm_close_all": True}


@pytest.fixture
def three(broker):
    return [broker.open(BUY, volume) for volume in (0.1, 0.2, 0.3)]


@pytest.fixture
def waiting(broker):
    tickets = [place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08, volume=volume)["order"] for volume in (0.1, 0.2)]
    broker.sent.clear()
    return tickets


def results(answer):
    return {row["ticket"]: row["result"] for row in answer["results"]}


def test_a_bulk_close_lists_every_position_and_the_sum(broker):
    broker.commission = 2.0
    gain, loss = broker.open(BUY, 1.0, 1.0998), broker.open(SELL, 0.5, 1.0996, swap=-1.0)
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["closed_count"], results(answer)) == (True, 2, {gain: "closed", loss: "closed"})
    assert [row["net_pnl"] for row in answer["results"]] == [18.0, -27.0] and answer["net_pnl"] == -9.0


def test_a_partly_failed_bulk_close_names_the_ticket_and_the_reason(broker, three):
    """There was no error at the top, and the text of MCP showed an empty retcode_name."""
    broker.refuses = lambda request: broker.TRADE_RETCODE_FROZEN if request["position"] == three[1] else 0
    text = text_answer("trade_close", dry_run=False, **EVERYTHING)
    assert f"2 of 3 positions are closed, but not {three[1]}. The broker refused to close position {three[1]}:" in text
    for part in ("success: false", "error_code: order_frozen", "partial_failure: true", "closed_count: 2",
                 f"positions_left[1]: {three[1]}", "TRADE_RETCODE_FROZEN"):
        assert part in text, part


@pytest.mark.parametrize("reply", ["partial", "PLACED"])
def test_closes_that_are_not_complete_are_no_failure_without_a_word(broker, three, reply):
    """'Failed to close any targeted positions', although most of the volume was closed. A program then closes again."""
    def answered(request):
        if reply == "partial":
            return broker.execute(request, volume=0.05, retcode=broker.TRADE_RETCODE_DONE_PARTIAL)
        return broker.reply(broker.TRADE_RETCODE_PLACED, request, order=broker.execute(request).order)

    broker.replies = [answered] * 3
    answer = close(**EVERYTHING)
    if reply == "PLACED":  # They were carried out a moment later.
        assert (answer["success"], answer["closed_count"], broker.book) == (True, 3, [])
        return
    assert (answer["success"], answer["partial_failure"], answer["partly_closed_count"]) == (False, True, 3)
    assert answer["error_code"] == "partly_closed" and "0.05 of 0.1 lots" in answer["error"]
    assert [row["position_volume_left"] for row in answer["results"]] == [0.05, 0.15, 0.25]


def test_a_position_that_its_stop_has_closed_during_the_run_is_no_failure(broker, three):
    """Its row was 'Position no longer open.', and the whole answer success=false."""
    def stopped(request):
        broker._change(three[2], sl=1.09)
        broker.hit_stop(three[2])
        return broker.execute(request)

    broker.replies = [stopped]
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["closed_count"], answer["already_closed_count"]) == (True, 2, 1)
    assert len(broker.sent) == 2


def test_a_position_that_does_not_match_any_more_stays_open(broker):
    """Its profit has turned into a loss since the positions were listed."""
    first, second = broker.open(BUY, 0.1, 1.09), broker.open(BUY, 0.2, 1.0999)

    def falls(request):
        done = broker.execute(request)
        broker.quote(1.0995, 1.0996)
        return done

    broker.replies = [falls]
    answer = close(pnl_filter="profit", **EVERYTHING)
    assert results(answer) == {first: "closed", second: "skipped"} and len(broker.sent) == 1
    assert answer["success"] is True and "not in profit" in answer["results"][1]["error"]
    assert answer["results"][1]["position_volume_left"] == 0.2


def test_a_position_that_stays_open_on_purpose_does_not_count_as_closed(broker):
    """The error said '2 of 3 positions are closed' next to closed_count 1."""
    broker.open(BUY, 0.1, 1.09)
    broker.open(BUY, 0.2, 1.0999)
    broker.open(BUY, 0.3, 1.08)

    def falls(request):
        done = broker.execute(request)
        broker.quote(1.0995, 1.0996)
        return done

    broker.replies = [falls, broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = close(pnl_filter="profit", **EVERYTHING)
    assert (answer["closed_count"], answer["skipped_count"], answer["not_closed_count"]) == (1, 1, 1)
    assert answer["error"].startswith("1 of 3 positions are closed")


def test_a_sum_that_misses_a_deal_says_so(broker, three, monkeypatch):
    monkeypatch.setattr(broker, "history_deals_get", lambda *_args, **_filters: ())
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["net_pnl"]) == (True, None) and "trade_history will" in answer["net_pnl_note"]


@pytest.mark.parametrize("who, code, remedy", [
    ("CLIENT", "autotrading_disabled", "Algo Trading"), ("SERVER", "autotrading_disabled_by_broker", "Ask the broker"),
])
def test_nothing_more_is_sent_once_automatic_trading_is_switched_off(broker, three, who, code, remedy):
    """Five requests went out, although the first refusal showed that none can work."""
    broker.refuses = lambda _request: getattr(broker, f"TRADE_RETCODE_{who}_DISABLES_AT")
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["error_code"], len(broker.sent)) == (False, code, 1)
    assert remedy in answer["remediation"] and answer["positions_left"] == three and answer["partial_failure"] is False
    assert ["Not tried" in row["error"] for row in answer["results"]] == [False, True, True]


def test_a_position_that_was_not_tried_any_more_is_not_called_open_if_it_is_gone(broker, three):
    def stopped(request):
        broker._change(three[2], sl=1.09)
        broker.hit_stop(three[2])
        return broker.reply(broker.TRADE_RETCODE_CLIENT_DISABLES_AT, request)

    broker.replies = [stopped]
    answer = close(**EVERYTHING)
    assert answer["positions_left"] == three[:2] and results(answer)[three[2]] == "already_closed"


@pytest.mark.parametrize("code", ["TRADE_DISABLED", "CONNECTION", "MARKET_CLOSED"])
def test_a_refusal_that_may_concern_one_symbol_does_not_stop_the_others(broker, three, code):
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{code}")] * 2
    answer = close(**EVERYTHING)
    assert len(broker.sent) == 3 and answer["closed_count"] == 1


def test_a_broker_that_limits_the_rate_still_closes_everything(broker):
    """Ten of twelve positions stayed open, after 0.00 seconds."""
    for _ in range(12):
        broker.open(BUY, 0.1)
    times = []

    def at_most_two_in_half_a_second(_request):
        times[:] = [time for time in times if time > broker.now - 0.5]
        if len(times) >= 2:
            return broker.TRADE_RETCODE_TOO_MANY_REQUESTS
        times.append(broker.now)
        return 0

    broker.refuses = at_most_two_in_half_a_second
    start, answer = broker.now, close(**EVERYTHING)
    assert (answer["success"], answer["closed_count"]) == (True, 12) and not broker.book
    assert broker.now - start < 20


def test_a_broker_that_stays_busy_ends_a_run_before_the_client_gives_up(broker):
    """With all tries for each of them, twelve positions would take more than a minute."""
    for _ in range(12):
        broker.open(BUY, 0.1)
    broker.refuses = lambda _request: broker.TRADE_RETCODE_TOO_MANY_REQUESTS
    start, answer = broker.now, close(**EVERYTHING)
    assert (answer["success"], answer["error_code"]) == (False, "too_many_requests") and 14 < broker.now - start < 17


def test_the_lists_are_read_once_for_all_positions(broker, monkeypatch):
    for _ in range(20):
        broker.open(BUY, 0.1)
    broker.lag = 0.3
    start = broker.now
    assert close(**EVERYTHING)["closed_count"] == 20 and broker.now - start < 2


@pytest.mark.parametrize("priority, order", [("loss_first", [0.3, 0.1, 0.2]), ("profit_first", [0.2, 0.1, 0.3]),
                                             ("largest_first", [0.3, 0.2, 0.1]), (None, [0.1, 0.2, 0.3])])
def test_the_priority_counts_swap_like_the_result(broker, priority, order):
    broker.open(BUY, 0.1, 1.1)
    broker.open(BUY, 0.2, 1.099)  # 20 USD in profit
    broker.open(BUY, 0.3, 1.099, swap=-45.0)  # 30 USD in profit, but a loss with swap
    close(close_priority=priority, **EVERYTHING)
    assert [request["volume"] for request in broker.sent] == order


def test_symbol_side_magic_and_profit_select_the_positions(monkeypatch):
    broker = Broker().add().add("GBPUSD", price=1.25).install(monkeypatch)
    broker.open(BUY, 0.1, magic=1)
    broker.open(SELL, 0.2, magic=1)
    broker.open(BUY, 0.3, 1.25, symbol="GBPUSD", magic=1)
    broker.open(BUY, 0.4, magic=2)
    broker.open(BUY, 0.5, 1.05, magic=1)
    close(symbol="EURUSD", side="LONG", magic=1, pnl_filter="loss", confirm_close_all=True)
    assert not broker.sent
    close(symbol="EURUSD", side="LONG", magic=1, pnl_filter="profit", confirm_close_all=True)
    close(symbol="EURUSD", side="LONG", magic=1, confirm_close_all=True)
    assert [request["volume"] for request in broker.sent] == [0.5, 0.1]


def test_the_magic_number_zero_selects_the_trades_of_a_person_and_not_everything(broker):
    broker.open(BUY, 0.1, magic=0)
    broker.open(BUY, 0.2, magic=7)
    assert close(magic=0, confirm_close_all=True)["closed_count"] == 1
    assert [row.magic for row in broker.positions] == [7]


# --- pending orders


def test_a_cancel_sends_what_metatrader_documents_and_names_the_order(broker, waiting):
    answer = close(target="pending", ticket=waiting[1])
    assert broker.sent == [{"action": broker.TRADE_ACTION_REMOVE, "order": waiting[1]}]
    assert (answer["success"], answer["result"], answer["order_type"], answer["trigger_price"]) == (
        True, "cancelled", "BUY_LIMIT", 1.09,
    )
    assert [row.ticket for row in broker.orders] == waiting[:1]


def test_a_bulk_cancel_lists_every_order(broker, waiting):
    answer = close(target="pending", **EVERYTHING)
    assert (answer["success"], answer["cancelled_count"], results(answer)) == (
        True, 2, dict.fromkeys(waiting, "cancelled"),
    )


@pytest.mark.parametrize("moment", ["before the preview", "before the cancel", "during the cancel"])
@pytest.mark.parametrize("netting", [False, True])
def test_an_order_that_was_filled_is_not_just_missing(monkeypatch, netting, moment):
    """'Pending order not found', or 'not completed by MT5', and no word about the position that is open now."""
    broker = Broker(netting=netting).add().install(monkeypatch)
    if netting:
        broker.open(BUY, 0.1)
    ticket = place(order_type="BUY_LIMIT", price=1.09, volume=0.3, **({} if netting else {"stop_loss": 1.08}),
                   require_stop_loss=False)["order"]
    if moment == "during the cancel":
        broker.replies = [lambda request: (broker.fill(ticket), broker.execute(request))[1]]
    else:
        broker.fill(ticket)
    answer = close(target="pending", ticket=ticket, dry_run=moment == "before the preview")
    assert (answer["success"], answer["error_code"]) == (False, "order_already_filled"), answer
    assert "filled" in answer["error"] and "trade_get_open" in answer["remediation"]
    if moment == "during the cancel" or not netting:
        assert f"({'BUY 0.4 EURUSD' if netting else 'BUY 0.3 EURUSD'}) is open" in answer["error"]


def test_a_cancel_at_the_moment_of_the_fill_names_the_new_position(broker, waiting):
    """'Not cancelled, wait until the price has moved', and 0.3 s later there was a position that nobody expected."""
    broker.fill(waiting[0], takes=0.3)
    answer = close(target="pending", ticket=waiting[0])
    assert (answer["success"], answer["result"], answer["error_code"]) == (False, "filled", "order_already_filled")
    assert f"position {waiting[0]} (BUY 0.1 EURUSD) is open" in answer["error"]


def test_a_refused_cancel_says_why(broker, waiting):
    broker.refuses = lambda request: broker.TRADE_RETCODE_FROZEN if request["order"] == waiting[0] else 0
    answer = close(target="pending", **EVERYTHING)
    assert (answer["success"], answer["error_code"], answer["pending_orders_left"]) == (False, "order_frozen", waiting[:1])
    assert f"1 of 2 pending orders are cancelled, but not {waiting[0]}. The broker refused to cancel" in answer["error"]


@pytest.mark.parametrize("carried_out", [True, False])
def test_a_cancel_without_a_clear_reply_is_settled_by_the_list(broker, waiting, carried_out):
    broker.replies = [broker.lose_reply if carried_out else broker.TRADE_RETCODE_TIMEOUT]
    answer = close(target="pending", ticket=waiting[0])
    assert (answer["success"], answer["result"]) == ((True, "cancelled") if carried_out else (False, "unknown"))
    assert answer.get("ambiguous") is (None if carried_out else True) and len(broker.sent) == 1


def test_a_busy_broker_gets_the_cancel_again(broker, waiting):
    broker.replies = [broker.TRADE_RETCODE_TOO_MANY_REQUESTS]
    assert close(target="pending", **EVERYTHING)["success"] is True and len(broker.sent) == 3


def test_an_order_that_is_gone_is_not_cancelled_a_second_time(broker, waiting):
    """'Request locked' can mean that an earlier request for the same order is being carried out."""
    broker.replies = [lambda request: (broker.execute(request), broker.reply(broker.TRADE_RETCODE_LOCKED, request))[1]]
    answer = close(target="pending", ticket=waiting[0])
    assert (answer["success"], answer["result"], len(broker.sent)) == (True, "already_gone", 1)


# --- trades of others


def test_a_scope_that_reaches_the_trades_of_others_says_so(broker, waiting):
    """An agent that closed 'its' EURUSD positions ended those of other programs, and nothing said so."""
    broker.open(BUY, 0.1)
    broker.open(BUY, 3.0, 1.0998, magic=777, comment="GridBot")
    broker.open(SELL, 1.0, magic=0)
    for dry_run in (True, False):
        answer = close(symbol="EURUSD", target="all_exposure", confirm_close_all=True, dry_run=dry_run)
        groups = {row["magic"]: (row["count"], row["volume"], row["comment"]) for row in answer["by_magic"]}
        assert groups[777] == (1, 3.0, "GridBot") and groups[0] == (1, 1.0, None) and groups[234000][:2] == (3, 0.4)
        assert "2 of 5 do not have mtdata's own magic number 234000" in str(answer["warnings"])


@pytest.mark.parametrize("who", ["a waiting order", "another program"])
def test_a_position_that_was_opened_during_the_close_is_named(broker, three, who):
    """success=true meant that nothing is open any more, and a new position of the same strategy was open."""
    ticket = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08, volume=0.2)["order"]

    def first(request):
        if who == "a waiting order":
            broker.fill(ticket)
        else:
            broker.open(BUY, 0.2, ticket=ticket)
            broker.open(BUY, 5.0, magic=7)  # not of this scope
        return broker.execute(request)

    broker.replies = [first]
    answer = close(magic=234000, confirm_close_all=True)
    assert (answer["success"], answer["closed_count"]) == (True, 3) and codes(answer)[0] == "opened_meanwhile"
    assert f"position {ticket} (BUY 0.2 EURUSD)" in answer["warnings"][0]["message"] and "5" not in answer["warnings"][0]["message"]


def test_a_position_that_turns_into_a_profit_during_the_close_is_no_new_one(broker):
    ticket, _later = broker.open(BUY, 0.1, 1.09), broker.open(BUY, 0.1, 1.11)
    broker.on_send = lambda _request: broker.quote(1.12, 1.1201)
    answer = close(symbol="EURUSD", pnl_filter="profit", confirm_close_all=True)
    assert results(answer) == {ticket: "closed"} and "warnings" not in answer


@pytest.mark.parametrize("scope, count", [({"symbol": "EURUSD"}, 2), ({"magic": 234000}, 2), ({"magic": 7}, 0),
                                          ({"symbol": "EURUSD", "pnl_filter": "profit"}, 0), ({"ticket": 1003}, 0)])
def test_orders_that_go_on_waiting_are_named_before_and_after_a_close(broker, waiting, scope, count):
    broker.open(BUY, 0.1, ticket=1003)
    for dry_run in (True, False, False):  # The last time, no position is open.
        answer = close(confirm_close_all=True, dry_run=dry_run, **scope)
        assert codes(answer) == ["orders_still_waiting"] * bool(count), answer
        if count:
            text = answer["warnings"][0]["message"]
            assert "go on waiting: 2." in text and "--target all_exposure" in text
    assert len(broker.orders) == 2


@pytest.mark.parametrize("scope", [{"magic": 777}, {"symbol": "EURUSD"}, {"ticket": 1001}])
def test_there_is_no_such_warning_where_it_would_be_noise(broker, scope):
    broker.open(BUY, 0.1, magic=777 if "symbol" not in scope else 234000)
    answer = close(dry_run=True, **scope)
    assert answer["success"] is True and "by_magic" not in answer and "warnings" not in answer


def test_json_and_text_have_the_same_fields(broker, three):
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = json_answer("trade_close", dry_run=False, **EVERYTHING)
    text = text_answer("trade_close", close_all=True)
    assert answer["closed_count"] == 2 and all(str(row["ticket"]) for row in answer["results"])
    assert str(three[0]) in text and str(three[1]) not in text
