"""Which positions and orders trade_close means. The preview and the live run must always mean the same ones."""

import itertools

import pytest

from mtdata.core.trading.use_cases.close import close_fill
from tests.core._terminal import text_answer
from tests.trading._broker import BUY, SELL, Broker, close, codes, modify, place


def both(broker, **request):
    """The answers of preview and live run to the same request. The preview must send nothing."""
    confirmed = {} if "ticket" in request else {"confirm_close_all": True}
    shown = close(dry_run=True, **request)
    assert not broker.sent
    return shown, close(**request, **confirmed)


def waiting(broker, **order):
    ticket = place(**{"order_type": "BUY_LIMIT", "price": 1.09, "volume": 0.3, "stop_loss": 1.08, **order})["order"]
    broker.sent.clear()
    return ticket


# --- a ticket that is not what the user thinks


def test_a_position_that_was_reversed_is_not_closed_by_its_old_number(monkeypatch):
    """success=true, nothing sent, and the position still open. trade_history shows the old number, too."""
    broker = Broker(netting=True).add().install(monkeypatch)
    old = broker.open(BUY, 0.5)
    place(order_type="SELL", volume=0.8, stop_loss=1.12)
    broker.sent.clear()
    (now,) = broker.positions
    for answer in both(broker, ticket=old):
        assert (answer["success"], answer["error_code"]) == (False, "ticket_changed")
        assert f"It is now position {now.ticket} (SELL 0.3 EURUSD)." in answer["error"]
        assert f"--ticket {now.ticket}" in answer["remediation"]
    assert broker.book == [("SELL", 0.3, 1.12, 0.0)]


def test_a_position_that_the_broker_has_opened_again_is_named_by_its_new_ticket(broker):
    old = broker.open(BUY, 0.5)
    new = broker.reopen(old)
    for answer in both(broker, ticket=old):
        assert answer["error_code"] == "ticket_changed" and str(new) in answer["error"]
    assert close(ticket=new)["success"] is True


def test_a_position_that_is_closed_already_needs_nothing_more(broker):
    ticket = broker.open(BUY, 0.5)
    close(ticket=ticket)
    broker.sent.clear()
    broker.wait(3600)
    for answer in both(broker, ticket=ticket):
        assert (answer["success"], answer["result"], answer["no_action"]) == (True, "already_closed", True)
        assert f"Position {ticket} (long EURUSD) was closed at 2026-12-22T14:00:00Z." in answer["message"]


def test_a_partial_close_of_a_closed_position_is_no_success(broker):
    """Whoever wants to keep the rest open must not read that all went well."""
    ticket = broker.open(BUY, 0.5)
    close(ticket=ticket)
    for answer in (close(ticket=ticket, volume=0.1, dry_run=True), close(ticket=ticket, volume=0.1)):
        assert (answer["success"], answer["error_code"]) == (False, "position_closed") and "was closed at" in answer["error"]


def test_a_position_that_the_terminal_does_not_list_yet_is_not_called_closed(broker, monkeypatch):
    """Its newest deal has opened it, but the answer was success=true."""
    ticket = place(stop_loss=1.09)["position_ticket"]
    broker.sent.clear()
    with monkeypatch.context() as late:
        late.setattr(broker, "positions_get", lambda **_filters: ())
        for answer in both(broker, ticket=ticket):
            assert (answer["success"], answer["error_code"]) == (False, "ticket_not_found")
            assert "has not closed it" in answer["error"]


def test_the_ticket_of_a_waiting_order_gets_the_right_advice(broker):
    """It said to find the ticket with trade_get_pending and to try again with that exact ticket, which failed again."""
    ticket = waiting(broker)
    for answer in (*both(broker, ticket=ticket), close(ticket=ticket, volume=0.1)):
        assert (answer["success"], answer["error_code"]) == (False, "ticket_is_pending_order")
        assert "pending order" in answer["error"] and "BUY_LIMIT 0.3 EURUSD at 1.09" in answer["error"]
        assert "--target pending" in answer["remediation"]
    assert len(broker.orders) == 1 and not broker.sent


def test_an_order_that_was_cancelled_already_needs_nothing_more(broker):
    ticket = waiting(broker)
    close(ticket=ticket, target="pending")
    broker.sent.clear()
    for answer in both(broker, ticket=ticket, target="pending"):
        assert (answer["success"], answer["result"], answer["no_action"]) == (True, "already_gone", True)
        assert "was canceled at" in answer["message"]


def test_a_cancelled_order_is_no_position_but_known(broker):
    """The advice was to find the ticket with trade_get_pending and to try again."""
    ticket = waiting(broker)
    close(ticket=ticket, target="pending")
    broker.sent.clear()
    for answer in (*both(broker, ticket=ticket), modify(ticket, stop_loss=1.07)):
        assert (answer["success"], answer["error_code"]) == (False, "order_gone") and "was canceled at" in answer["error"]
        assert "retry with that exact ticket" not in answer["remediation"]


@pytest.mark.parametrize("target", ["positions", "pending"])
def test_a_history_that_cannot_be_read_does_not_count_as_checked(broker, monkeypatch, target):
    ticket = broker.open(BUY, 0.1)
    close(ticket=ticket)
    broker.sent.clear()
    for name in ("history_deals_get", "history_orders_get"):
        monkeypatch.setattr(broker, name, lambda *_args, **_filters: None)
    for answer in both(broker, ticket=ticket, target=target):
        assert (answer["error_code"], answer["checked_scopes"]) == ("ticket_not_found", ["positions", "pending_orders"])


@pytest.mark.parametrize("target", ["positions", "pending"])
def test_a_ticket_that_nobody_knows_was_looked_for_everywhere(broker, target):
    """The answer claimed that pending orders had been checked, although nobody had read them."""
    broker.open(BUY, 0.1)
    waiting(broker)
    for answer in both(broker, ticket=4711, target=target):
        assert (answer["success"], answer["error_code"]) == (False, "ticket_not_found")
        assert answer["checked_scopes"] == ["positions", "pending_orders", "history"]
    assert not broker.sent


# --- preview and live run


@pytest.mark.parametrize("scope, word", [
    ({"symbol": "GBPUSD"}, "belongs to EURUSD, not to GBPUSD"), ({"magic": 5}, "has the magic number 234000, not 5"),
    ({"side": "SELL"}, "is a BUY position, not a SELL position"), ({"pnl_filter": "loss"}, "is not in loss"),
])
def test_a_ticket_outside_of_the_scope_is_refused_in_both(monkeypatch, scope, word):
    """With pnl_filter the preview was an error, and the live call a success that had done nothing."""
    broker = Broker().add().add("GBPUSD", price=1.25).install(monkeypatch)
    ticket = broker.open(BUY, 0.1, 1.09)
    for answer in both(broker, ticket=ticket, **scope):
        assert (answer["success"], answer["error_code"]) == (False, "ticket_not_in_scope") and word in answer["error"]


SCOPES = {
    "all": {"close_all": True}, "symbol": {"symbol": "EURUSD"}, "side": {"side": "SELL"}, "magic": {"magic": 7},
    "winners": {"close_all": True, "pnl_filter": "profit"}, "losers": {"symbol": "EURUSD", "pnl_filter": "loss"},
    "nothing": {"magic": 99}, "largest": {"close_all": True, "close_priority": "largest_first"},
}


@pytest.mark.parametrize("scope", SCOPES)
def test_the_preview_lists_exactly_what_the_live_run_closes(monkeypatch, scope):
    broker = Broker().add().add("GBPUSD", price=1.25).install(monkeypatch)
    for side, symbol, magic, price in itertools.product((BUY, SELL), ("EURUSD", "GBPUSD"), (7, 8), (-0.001, 0.001)):
        broker.open(side, round(0.1 + 0.01 * len(broker.positions), 2), broker.symbols[symbol].price + price, symbol=symbol,
                    magic=magic)
    order = waiting(broker, magic=7)
    shown, done = both(broker, **SCOPES[scope])
    assert [row.ticket for row in broker.orders] == [order]
    assert [row["ticket"] for row in shown["matched_positions"]] == [request["position"] for request in broker.sent]
    assert shown["matched_count"] == done.get("closed_count", 0) == {"all": 16, "symbol": 8, "side": 8, "magic": 8,
                                                                     "winners": 8, "losers": 4, "nothing": 0, "largest": 16}[scope]
    assert shown.get("no_action") is done.get("no_action") is (True if scope == "nothing" else None)


def test_the_preview_of_a_part_shows_what_that_part_brings(broker):
    """It showed the volume and the profit of the whole position."""
    ticket = broker.open(BUY, 1.0, 1.0998, swap=-4.0)
    shown = close(ticket=ticket, volume=0.25, dry_run=True)
    assert (shown["volume"], shown["profit"], shown["swap"], shown["net_profit"]) == (1.0, 20.0, -4.0, 16.0)
    assert (shown["close_volume"], shown["close_net_profit"], shown["position_volume_left"]) == (0.25, 4.0, 0.75)
    assert close(ticket=ticket, volume=0.25)["profit"] == 5.0


@pytest.mark.parametrize("request_", [
    {"close_all": True}, {"target": "all_exposure", "close_all": True}, {"target": "pending", "close_all": True},
])
def test_the_text_for_assistants_names_every_ticket_of_a_preview(broker, request_):
    """The preview of a flatten asked for the confirmation without a ticket, a count or a volume."""
    positions, orders = [broker.open(BUY, 0.1), broker.open(SELL, 0.2, comment="GridBot")], [waiting(broker), waiting(broker)]
    text = text_answer("trade_close", **request_)
    wanted = {None: positions, "pending": orders, "all_exposure": positions + orders}[request_.get("target")]
    assert all(str(ticket) in text for ticket in wanted) and "preview_ok: true" in text
    assert "required_confirmation" in text and ("BUY_LIMIT" in text) is ("target" in request_)


@pytest.mark.parametrize("switch, word", [("autotrading", "AutoTrading"), ("connected", "broker")])
@pytest.mark.parametrize("target", ["positions", "pending"])
def test_a_preview_is_no_yes_while_the_terminal_cannot_trade(broker, target, switch, word):
    """It said preview_ok, and in an emergency the user learned that nothing can be closed."""
    ticket = broker.open(BUY, 0.1) if target == "positions" else waiting(broker)
    setattr(broker, switch, False)
    shown = close(ticket=ticket, target=target, dry_run=True)
    assert (shown["success"], shown["preview_ok"]) == (False, False) and word in str(shown)
    broker.sent.clear()


@pytest.mark.parametrize("scope", [{"close_all": True}, {"symbol": "EURUSD"}, {"side": "BUY"}, {"magic": 234000}])
def test_a_preview_needs_no_confirmation_but_asks_for_it(broker, scope):
    broker.open(BUY, 0.1)
    shown = close(dry_run=True, **scope)
    assert shown["preview_ok"] is True and shown["required_confirmation"] == "--confirm-close-all true"
    refused = close(**scope)
    assert (refused["error_code"], refused["order_sent"], broker.sent) == ("confirmation_required", False, [])
    assert "required_confirmation" not in close(confirm_close_all=True, dry_run=True, **scope)


# --- the request itself


@pytest.mark.parametrize("request_, code, word", [
    ({}, "close_scope_required", "--close-all true"),
    ({"target": "all_exposure", "side": "BUY"}, "close_scope_required", "which pending orders"),
    ({"symbol": "EURUSD", "volume": 0.1}, "invalid_close_target_options", "needs its ticket"),
    ({"ticket": 1001, "volume": 0.1, "pnl_filter": "loss"}, "invalid_close_target_options", "pnl_filter"),
    ({"ticket": 1001, "close_all": True}, "invalid_close_target_options", "close_all"),
    ({"ticket": 1001, "target": "all_exposure"}, "invalid_close_target_options", "all_exposure"),
    ({"symbol": "EURUSD", "target": "all_exposure", "pnl_filter": "loss"}, "invalid_close_target_options", "pnl_filter"),
    ({"ticket": 1001, "target": "pending", "side": "BUY"}, "invalid_close_target_options", "side"),
    ({"ticket": 1001, "target": "pending", "volume": 0.1}, "invalid_close_target_options", "volume"),
    ({"ticket": 1001, "target": "pending", "deviation": 5, "close_priority": "loss_first"}, "invalid_close_target_options",
     "deviation, close_priority"),
])
def test_a_request_that_contradicts_itself_is_refused_before_anything_is_read(broker, monkeypatch, request_, code, word):
    monkeypatch.setattr(broker, "positions_get", lambda **_filters: pytest.fail("nothing to look for"))
    for dry_run in (True, False):
        answer = close(dry_run=dry_run, **request_)
        assert (answer["success"], answer["error_code"]) == (False, code) and word in answer["error"], answer


@pytest.mark.parametrize("listed, asked", [
    ("EURUSDm", "EURUSDm"), ("EURUSDm", "eurusdm"), ("EURUSD.r", "eurusd.r"), ("US500.cash", "US500.cash"), ("EURUSD_i", "EURUSD_I"),
    ("EURUSD", "EUR/USD"), ("EURUSD", "eurusd"),
])
def test_a_symbol_is_found_as_in_the_other_tools(monkeypatch, listed, asked):
    """trade_get_open listed the positions, and trade_close did not know the symbol."""
    broker = Broker().add(listed).install(monkeypatch)
    broker.open(BUY, 0.1, symbol=listed)
    shown, done = both(broker, symbol=asked)
    assert (shown["matched_count"], done["closed_count"]) == (1, 1), (shown, done)


def test_a_close_never_reaches_a_symbol_that_differs_only_in_upper_and_lower_case(monkeypatch):
    broker = Broker().add("EURUSDm").add("EURUSDM").install(monkeypatch)
    broker.open(BUY, 0.1, symbol="EURUSDm")
    broker.open(BUY, 0.2, symbol="EURUSDM")
    assert close(symbol="EURUSDm", confirm_close_all=True)["closed_count"] == 1
    assert [row.symbol for row in broker.positions] == ["EURUSDM"]


def test_an_unknown_symbol_is_not_an_empty_account(broker):
    for answer in both(broker, symbol="NOPE"):
        assert (answer["success"], answer["error_code"]) == (False, "symbol_not_found")
    for answer in both(broker, symbol="EURUSD"):
        assert (answer["success"], answer["message"]) == (True, "No open position matches.")


@pytest.mark.parametrize("change", [{"side": "SELL"}, {"magic": 7}, {"symbol": "GBPUSD"}])
def test_the_automatic_close_never_reaches_a_position_that_it_does_not_mean(broker, change):
    """trade_place closes a position that did not get its stop. By then another one could have its number."""
    ticket = broker.open(BUY, 0.1)
    answer = close_fill(**{
        "ticket": ticket, "volume": 0.1, "symbol": "EURUSD", "side": "BUY", "magic": 234000, "comment": "", **change,
    })
    assert (answer["success"], answer["error_code"], broker.sent) == (False, "ticket_not_in_scope", [])


def test_a_waiting_order_of_another_symbol_is_not_cancelled(broker):
    broker.add("GBPUSD", price=1.25)
    ticket = waiting(broker)
    for answer in both(broker, ticket=ticket, symbol="GBPUSD", target="pending"):
        assert answer["error_code"] == "ticket_not_in_scope"
    assert not broker.sent


@pytest.mark.parametrize("comment, changed", [("time is over", False), ("a comment that is much too long", True)])
def test_a_comment_that_has_to_be_shortened_is_shown(broker, comment, changed):
    ticket = broker.open(BUY, 0.1)
    for answer in (close(ticket=ticket, comment=comment, dry_run=True), close(ticket=ticket, comment=comment)):
        assert ("comment_changed" in codes(answer)) is changed
    assert broker.deals[-1].comment == comment[:24]
    assert "comment_has_no_effect" in codes(close(ticket=waiting(broker), target="pending", comment="x", dry_run=True))


# --- lists that change or make no sense


@pytest.mark.parametrize("change", [{"type": SELL}, {"symbol": "GBPUSD"}, {"magic": 22}])
def test_a_position_that_changes_before_the_send_is_left_alone(broker, monkeypatch, change):
    ticket, known, reads = broker.open(BUY, 0.1, magic=11), broker.positions_get, []

    def changes_after_the_first_read(**filters):
        rows = known(**filters)
        reads.append(filters)
        if len(reads) == 1:
            broker._change(ticket, **change)
        return rows

    broker.add("GBPUSD", price=1.25)
    monkeypatch.setattr(broker, "positions_get", changes_after_the_first_read)
    answer = close(symbol="EURUSD", magic=11, confirm_close_all=True)
    assert not broker.sent and answer["results"][0]["result"] == "skipped"
    assert answer["results"][0]["error_code"] == "close_scope_changed"


@pytest.mark.parametrize("target", ["positions", "pending"])
@pytest.mark.parametrize("bad_ticket", [1001, None, True, 7.1, 2**64])
def test_a_list_with_doubtful_tickets_stops_everything(broker, target, bad_ticket):
    first = broker.open(BUY, 0.1) if target == "positions" else waiting(broker)
    rows = broker.positions if target == "positions" else broker.orders
    rows.append(rows[0]._replace(ticket=first if bad_ticket == 1001 else bad_ticket))
    for answer in both(broker, close_all=True, target=target):
        assert (answer["success"], answer["error_code"]) == (False, "invalid_target_tickets")
    assert not broker.sent


@pytest.mark.parametrize("change, code", [({"volume": 0.0}, "invalid_volume"), ({"type": None}, "unknown_position_side")])
def test_a_position_that_makes_no_sense_blocks_the_preview_and_not_the_others(broker, change, code):
    strange, good = broker.open(BUY, 0.1), broker.open(BUY, 0.2)
    broker._change(strange, **change)
    broker._valued = lambda row: row
    shown, done = both(broker, close_all=True)
    assert (shown["success"], shown["error_code"], shown["blockers"]) == (False, code, [code])
    assert (done["success"], done["error_code"], done["closed_count"]) == (False, code, 1)
    assert [request["position"] for request in broker.sent] == [good]


def test_an_error_with_one_position_does_not_keep_the_others_open(broker, monkeypatch):
    broker.add("GBPUSD", price=1.25)
    broker.open(BUY, 0.1, 1.25, symbol="GBPUSD")
    broker.open(BUY, 0.2)
    known = broker.symbol_info_tick
    monkeypatch.setattr(broker, "order_calc_profit", lambda *_args: 0.0)
    monkeypatch.setattr("mtdata.core.trading.closing.next_part", lambda lots, info: 1 / 0 if info.name == "GBPUSD" else lots)
    answer = close(close_all=True, confirm_close_all=True)
    assert (answer["success"], answer["error_code"], answer["closed_count"]) == (False, "internal_execution_error", 1)
    assert "division" in answer["error"] and known("GBPUSD") is not None


def test_a_total_without_all_of_its_parts_is_no_total(broker):
    broker.open(BUY, 0.1)
    second = broker.open(BUY, 0.2)
    broker._valued = lambda row: row._replace(profit=None if row.ticket == second else 5.0)
    shown = close(close_all=True, dry_run=True)
    assert shown["close_net_profit"] is None and shown["close_volume"] == 0.3
