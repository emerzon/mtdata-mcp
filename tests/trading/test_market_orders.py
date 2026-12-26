"""Market orders of trade_place, from the request that reaches the broker to what the answer says about the fill."""

import pytest

from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, SELL, Broker, close, codes, place, preview

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
FOR_SELL = {"order_type": "SELL", "stop_loss": 1.105, "take_profit": 1.09}


@pytest.mark.parametrize("order, side, price", [(LEVELS, BUY, 1.1001), (FOR_SELL, SELL, 1.1)])
def test_a_market_order_goes_out_with_its_levels(broker, order, side, price):
    answer = place(**order)
    (request,) = broker.sent
    assert (request["type"], request["price"], request["sl"], request["tp"]) == (
        side, price, order["stop_loss"], order["take_profit"],
    )
    assert (answer["success"], answer["filled_volume"]) == (True, 0.1)
    assert (answer["price"], answer["position_ticket"]) == (price, 1001)
    assert answer["protection_status"] == "protected" and answer["slippage_points"] == 0


@pytest.mark.parametrize("wrong, code, word", [
    ({"stop_loss": 1.1}, "invalid_stop_loss", "below the bid 1.1"),
    ({"stop_loss": 1.2}, "invalid_stop_loss", "below the bid 1.1"),
    ({"take_profit": 1.09}, "invalid_take_profit", "above the entry price 1.1001"),
    ({**FOR_SELL, "stop_loss": 1.09}, "invalid_stop_loss", "above the ask 1.1001"),
    ({**FOR_SELL, "take_profit": 1.2}, "invalid_take_profit", "below the entry price 1.1"),
    ({"stop_loss": -250}, "invalid_stop_loss", "must be a price above zero, not -250.0."),
    ({"volume": 0.001}, "invalid_volume", "0.01"),
    ({"price": 1.1}, "price_not_allowed", "BUY_LIMIT"),
    ({"expiration": "2 hours"}, "expiration_not_allowed", "Only pending orders expire"),
    ({"stop_limit_price": 1.1}, "stop_limit_price_not_allowed", "BUY_STOP_LIMIT"),
    ({"symbol": "NOPE"}, "symbol_not_found", "NOPE"),
])
def test_a_wrong_order_is_refused_with_a_code_of_its_own(broker, wrong, code, word):
    """All of these answered trade_place_error, so a program could not tell a wrong request from a passing problem."""
    for answer in (place(**{**LEVELS, **wrong}), preview(**{**LEVELS, **wrong})):
        assert (answer["success"], answer["error_code"]) == (False, code)
        assert word in answer["error"] and answer["blockers"] == [code]
    assert not broker.sent


def test_a_symbol_without_decimals_can_be_traded(monkeypatch):
    broker = Broker().add("JP225", price=40_000.0, digits=0, point=1.0, trade_contract_size=1.0).install(monkeypatch)
    assert preview(symbol="JP225", stop_loss=39_500, take_profit=41_000)["sl_distance_points"] == 510
    answer = place(symbol="JP225", stop_loss=39_500.4, take_profit=41_000)
    assert (answer["success"], codes(answer)[0]) == (True, "price_rounded")
    assert broker.book == [("BUY", 0.1, 39_500.0, 41_000.0)]


def test_a_target_between_bid_and_ask_is_refused(broker):
    """Its price was reached as soon as it was set, and the trade closed with a loss."""
    broker.quote(1.1, 1.101)
    for answer in (preview(stop_loss=1.095, take_profit=1.1005), place(stop_loss=1.095, take_profit=1.1005)):
        assert answer["error_code"] == "invalid_take_profit" and "with a loss" in answer["error"]


def test_the_freeze_level_does_not_stop_new_orders(monkeypatch):
    """It is about changing orders that exist. For new ones only trade_stops_level counts."""
    broker = Broker().add(trade_freeze_level=1000, trade_stops_level=50).install(monkeypatch)
    assert place(stop_loss=1.099, take_profit=1.11)["success"] is True
    answer = place(stop_loss=1.0997)
    assert "at least 50 points" in answer["error"] and "The nearest price is 1.0995" in answer["error"]
    assert len(broker.sent) == 1


@pytest.mark.parametrize("order, words", [
    ({"stop_loss": 0.005}, "stop_loss 0.005 is 99% below the bid 1.1,"),
    ({"stop_loss": 50}, "stop_loss 50.0 is 45 times the bid 1.1,"),
    ({"order_type": "SELL", "stop_loss": 50}, "stop_loss 50.0 is 45 times the ask 1.1001,"),
    ({"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 0.21}, "stop_loss 0.21 is 81% below the entry price 1.09,"),
])
def test_a_stop_typed_as_a_distance_is_no_protection(monkeypatch, order, words):
    """It was only compared with the equity, so it passed if the position was small compared with the account."""
    broker = Broker(equity=1_000_000.0).add().install(monkeypatch)
    for answer in (preview(**order), place(**order)):
        assert answer["blockers"] == ["stop_loss_too_far"] and words in answer["error"]
        assert "not its distance" in answer["remediation"] and "require_stop_loss=false" in answer["remediation"]
    assert not broker.sent
    assert place(stop_loss=0.44)["protection_status"] == "protected"  # 60% away can be meant.


def test_a_stop_that_costs_more_than_the_account_is_no_protection(broker):
    for answer in (preview(volume=1.0, stop_loss=0.9), place(volume=1.0, stop_loss=0.9)):
        assert answer["blockers"] == ["stop_loss_exceeds_equity"]
        assert "20,010 would be lost, more than the 10,000 in the account" in answer["error"]
    assert not broker.sent


def test_a_target_typed_as_a_distance_is_named(broker):
    """SELL BTCUSD with target 500 at a price of 49,470 went out without a word."""
    order = {"order_type": "SELL", "stop_loss": 1.105, "take_profit": 0.02}
    for answer in (preview(**order), place(**order)):
        assert answer["success"] is True and "take_profit_too_far" in codes(answer)
    assert "take_profit 0.02 is 98% below the ask 1.1001, so it will hardly ever be reached" in str(answer["warnings"])
    wrong_side = preview(stop_loss=1.095, take_profit=0.02)
    assert (wrong_side["error_code"], wrong_side["remediation"]) == (
        "invalid_take_profit", "Give the price of the target, not its distance.",
    )


@pytest.mark.parametrize("order, words", [
    ({"stop_loss": 1.095}, "The bid is 1.0949 now and has reached stop_loss 1.095."),
    ({"order_type": "SELL", "stop_loss": 1.12, "take_profit": 1.095}, "The ask is 1.095 now and has reached take_profit 1.095."),
])
def test_a_level_that_the_price_has_passed_by_now_is_named(broker, order, words):
    """The answer pointed to a smallest distance that the preview would show. It was zero, so no preview showed it."""
    broker.meanwhile(lambda: broker.quote(1.0949, 1.095))
    answer = place(**order)
    assert answer["error_code"] == "invalid_stops" and words in answer["error"] and not broker.book


def test_an_order_needs_a_stop_but_no_target(broker):
    """A stop without a target was refused as unprotected, and the only way around also switched off the stop."""
    for answer in (preview(stop_loss=1.095), place(stop_loss=1.095)):
        assert answer["success"] is True and "no_take_profit" in codes(answer)
    assert answer["protection_status"] == "protected"
    for answer in (preview(), place()):
        assert answer["error_code"] == "missing_stop_loss" and "require_stop_loss=false" in answer["remediation"]
    assert len(broker.sent) == 1
    without = place(require_stop_loss=False)
    assert without["success"] is True and "no_stop_loss" in codes(without)


def test_the_old_switch_is_refused_with_the_name_of_the_new_one():
    with pytest.raises(ValueError, match="require_sl_tp is now called require_stop_loss"):
        place(require_sl_tp=False)


def test_prices_are_rounded_to_the_steps_of_the_symbol_and_the_answer_says_so(monkeypatch):
    """The preview showed the prices as typed, and nobody was told that others were sent."""
    broker = Broker().add(
        "US500", price=7300.0, spread=2, digits=2, point=0.25, trade_tick_size=0.25, trade_contract_size=1.0,
    ).install(monkeypatch)
    order = {"symbol": "US500", "stop_loss": 7250.13, "take_profit": 7400.0}
    shown, done = preview(**order), place(**order)
    assert (shown["stop_loss"], broker.sent[0]["sl"]) == (7250.25, 7250.25)
    for answer in (shown, done):
        assert codes(answer)[0] == "price_rounded" and "7250.13 is sent as 7250.25" in answer["warnings"][0]["message"]


def test_a_partial_fill_says_what_to_do(broker):
    """The answer was only success=false, and an agent sent the full volume again."""
    broker.replies = [lambda request: broker.execute(request, volume=0.04, retcode=broker.TRADE_RETCODE_DONE_PARTIAL)]
    text = text_answer("trade_place", symbol="EURUSD", volume=0.1, order_type="BUY", dry_run=False, **LEVELS)
    for part in (
        "error_code: partially_filled", "Only 0.04 of 0.1 lots were filled", "ticket 1001",
        "Do not send the full volume again",
        "\nvolume: 0.04", "unfilled_volume: 0.06", "stop_loss: 1.095",
    ):
        assert part in text, part


def test_an_order_that_waits_for_its_fill_is_no_failure_without_a_word(broker):
    broker.replies = [broker.TRADE_RETCODE_PLACED]
    answer = place(**LEVELS)
    assert (answer["success"], answer["error_code"], answer["filled_volume"]) == (False, "order_queued", 0)
    assert "trade_get_open" in answer["error"] and "position_ticket" not in answer


@pytest.mark.parametrize("name, code, retryable", [
    ("NO_MONEY", "not_enough_money", False), ("MARKET_CLOSED", "market_closed", False),
    ("CLIENT_DISABLES_AT", "autotrading_disabled", False), ("TOO_MANY_REQUESTS", "too_many_requests", True),
    ("INVALID_STOPS", "invalid_stops", False), ("REJECT", "request_rejected", False),
])
def test_a_refusal_by_the_broker_has_a_reason_and_a_remedy(broker, name, code, retryable):
    """Twelve different codes read 'Failed to send order', next to a warning about the trade that was submitted."""
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{name}")]
    answer = place(**LEVELS)
    assert (answer["error_code"], answer["retryable"]) == (code, retryable)
    assert answer["error"].startswith("The broker refused the order: ") and answer["remediation"]
    assert (answer["order_sent"], answer["order_accepted"]) == (True, False)
    assert "guardrails_not_configured" not in codes(answer)


def test_the_first_request_uses_a_fill_mode_that_the_symbol_allows(monkeypatch):
    for allowed, mode in ((1, 0), (2, 1), (3, 1), (0, 1)):
        broker = Broker().add(filling_mode=allowed).install(monkeypatch)
        broker.strict = bool(allowed)
        assert place(**LEVELS)["success"] is True
        assert [request["type_filling"] for request in broker.sent] == [mode]


def test_the_price_of_a_fill_comes_from_the_deal_if_the_reply_has_none(broker):
    """Some live accounts answer with a price of zero, and the answer had no price at all."""
    def without_price(request):
        reply = broker.execute(request)
        reply.price = 0.0
        return reply

    broker.replies = [without_price]
    answer = place(**LEVELS)
    assert (answer["price"], answer["price_source"]) == (1.1001, "deal")


def requoted(broker, points):
    def reply(_request):
        bid = broker.symbols["EURUSD"].price + points * 1e-5
        broker.quote(bid, bid + 1e-4)
        return broker.TRADE_RETCODE_REQUOTE
    return reply


def test_requotes_cannot_add_up_to_more_than_the_allowed_slippage(broker):
    """Each requote was accepted with the full allowance again: with 20 points allowed, 600 were possible."""
    broker.replies = [requoted(broker, 8), requoted(broker, 8), requoted(broker, 8)]
    answer = place(**LEVELS, deviation=20)
    assert [request["deviation"] for request in broker.sent] == [20, 12, 4]
    assert answer["error_code"] == "price_moved_beyond_deviation" and not broker.book
    assert (answer["quoted_price"], answer["price_now"]) == (1.1001, pytest.approx(1.10034))


def test_a_requote_within_the_allowance_is_accepted_and_reported(broker):
    broker.replies = [requoted(broker, 8)]
    answer = place(**LEVELS, deviation=20)
    assert (answer["quoted_price"], answer["price"], answer["slippage_points"]) == (1.1001, pytest.approx(1.10018), 8)


def test_the_price_is_read_after_the_pause_and_not_before(broker, monkeypatch):
    """It was read first, so it was 0.15 s old when it went out, and the next requote was likelier."""
    start, current = broker.now, broker.symbol_info_tick

    def rising(name):
        if broker.now > start + 0.1:
            broker.quote(1.10005, 1.10015)
        return current(name)

    monkeypatch.setattr(broker, "symbol_info_tick", rising)
    broker.replies = [broker.TRADE_RETCODE_REQUOTE]
    place(**LEVELS)
    assert [request["price"] for request in broker.sent] == [1.1001, 1.10015]
    assert broker.now - start == pytest.approx(0.15, abs=1e-3)


@pytest.mark.parametrize("spread, limit, allowed", [(5, None, 20), (400, None, 800), (400, "300", 300)])
def test_the_usual_allowance_follows_the_spread(monkeypatch, limits, spread, limit, allowed):
    """20 points are a 25th of the spread of BTCUSD, and half a percent of the price of LTCUSD."""
    broker = Broker().add(spread=spread, trade_exemode=1).install(monkeypatch)
    if limit:
        limits(SAFETY_MAX_DEVIATION=limit)
    shown, answer = preview(**LEVELS), place(**LEVELS)
    assert shown["deviation"] == answer["deviation"] == broker.sent[0]["deviation"] == allowed


def test_the_allowance_of_the_first_quote_is_shown_after_a_requote(monkeypatch):
    """The answer showed that of the last quote, which had another spread, next to the quote of the first."""
    broker = Broker().add(spread=30, trade_exemode=1).install(monkeypatch)

    def narrower(_request):
        broker.quote(1.1002, 1.1003)
        return broker.TRADE_RETCODE_REQUOTE

    broker.replies = [narrower]
    answer = place(**LEVELS)
    assert [request["deviation"] for request in broker.sent] == [60, 60]
    assert (answer["quoted_price"], answer["deviation"]) == (1.1003, 60)


def test_a_broker_that_ignores_the_allowance_is_named(monkeypatch):
    Broker().add(trade_exemode=2).install(monkeypatch)
    assert "deviation_has_no_effect" in codes(preview(**LEVELS, deviation=5))
    usual = preview(**LEVELS)
    assert "deviation_has_no_effect" not in codes(usual) and "deviation" not in usual


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_symbol_outside_market_watch_waits_for_its_first_quote(monkeypatch, dry_run):
    """The first order failed, and the preview blamed the stop because bid and ask were still zero."""
    broker = Broker().add(visible=False).install(monkeypatch)
    broker.first_quote_after = 0.3
    answer = place(**LEVELS, dry_run=dry_run)
    assert answer["success"] is True, answer
    assert broker.symbols["EURUSD"].visible is not dry_run


@pytest.mark.parametrize("order, reply, visible", [
    ({}, None, False), (LEVELS, "NO_MONEY", False), (LEVELS, "TIMEOUT", True), (LEVELS, None, True),
])
def test_a_symbol_that_was_switched_on_for_a_refused_order_is_hidden_again(broker, order, reply, visible):
    """It stayed in Market Watch, and nobody had asked for it."""
    broker.symbols["EURUSD"].visible = False
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{reply}")] if reply else []
    place(**order)
    assert broker.symbols["EURUSD"].visible is visible
    broker.symbols["EURUSD"].visible = True
    broker.replies = [broker.TRADE_RETCODE_NO_MONEY]
    place(**LEVELS)
    assert broker.symbols["EURUSD"].visible is True  # It was there before.


def test_a_symbol_that_cannot_be_switched_on_is_refused(broker, monkeypatch):
    broker.symbols["EURUSD"].visible = False
    monkeypatch.setattr(broker, "symbol_select", lambda *_args: False)
    assert place(**LEVELS)["error_code"] == "symbol_unavailable" and not broker.sent


def test_an_old_quote_stops_a_market_order_after_a_minute(monkeypatch):
    for seconds, sent in ((45, 1), (75, 0)):
        broker = Broker().add(every=1000.0).install(monkeypatch)
        broker.now = broker.now // 1000 * 1000 + seconds
        answer = place(**LEVELS)
        assert len(broker.sent) == sent, answer
    assert answer["error_code"] == "quote_stale" and "s old. Orders need one of the last 60 s" in answer["error"]


@pytest.mark.parametrize("settings, code", [
    ({"trade_mode": 0}, "symbol_trading_disabled"), ({"trade_mode": 3}, "symbol_close_only"),
    ({"trade_mode": 2}, "symbol_short_only"), ({"order_mode": 2}, "order_type_not_allowed"),
])
def test_waiting_for_the_market_is_no_advice_if_the_broker_never_takes_the_order(monkeypatch, settings, code):
    """'Try again after 2026-12-28T14:30:00Z', for a symbol that is switched off."""
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59", **settings).install(monkeypatch)
    for answer in (preview(**LEVELS), place(**LEVELS)):
        assert (answer["blockers"], "ry again" in str(answer)) == ([code], False)
        assert "another" in answer["remediation"] and "symbol or account" in answer["remediation"]
    assert not broker.sent


def test_an_order_against_a_position_says_that_it_does_not_close_it(broker):
    """Whoever wanted to close a position with it paid for a second one, and held both."""
    first = broker.open(BUY, 0.1, sl=1.09)
    for order in (FOR_SELL, {"order_type": "SELL_LIMIT", "price": 1.105, "stop_loss": 1.12}):
        for answer in (preview(**order), place(**order)):
            (text,) = [row["message"] for row in answer["warnings"] if row["code"] == "opposite_position"]
            assert text == (
                f"You have BUY 0.1 EURUSD (ticket {first}). This order opens another position, and does not close it. "
                "Use trade_close for that."
            )
    for _ in range(4):
        broker.open(BUY, 0.1)
    assert "and 2 more. This order opens another position, and does not close them." in str(preview(**FOR_SELL)["warnings"])
    assert "opposite_position" in codes(preview(**LEVELS))  # Against the short one that the order above has opened.


@pytest.mark.parametrize("netting", [False, True])
def test_only_opposite_positions_on_a_hedging_account_are_named(monkeypatch, netting):
    broker = Broker(netting=netting).add().add("GBPUSD").install(monkeypatch)
    broker.open(BUY if not netting else SELL, 0.1, sl=1.09 if not netting else 1.12)
    broker.open(SELL, 0.1, symbol="GBPUSD")
    assert "opposite_position" not in codes(preview(volume=0.2, **LEVELS))


def test_a_closed_market_is_named(monkeypatch):
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59").install(monkeypatch)
    for answer in (preview(**LEVELS), place(**LEVELS)):
        assert answer["error_code"] == "market_closed_weekend"
        assert "is closed for the weekend until 2026-12-20T22:00:00Z." in answer["error"]
        assert answer["next_market_open"] == "2026-12-20T22:00:00Z"
    assert not broker.sent


def test_no_opening_is_promised_for_a_market_whose_hours_nobody_knows(monkeypatch):
    """'Closed until 22:00, try again after 22:00', but gold opened at 23:00, and the next answer was that its quote is old."""
    broker = Broker("2026-12-19 12:00").add("XAUUSD", last_quote="2026-12-18 21:59", path="Metals").install(monkeypatch)
    ticket = broker.open(BUY, 0.1, symbol="XAUUSD")
    for answer in (preview("XAUUSD", **LEVELS), place("XAUUSD", **LEVELS), close(ticket=ticket, dry_run=True)):
        assert answer["error_code"] == "market_closed_weekend"
        assert "is closed for the weekend and does not open before 2026-12-20T22:00:00Z." in answer["error"]
        assert "market_status" in answer["remediation"] and not answer.get("next_market_open")


def test_what_an_order_leaves_of_the_margin_is_a_warning(monkeypatch):
    """8.5 lots went out without a word, and after the fill mtdata itself called the margin critical."""
    Broker().add().install(monkeypatch)
    shown = preview(volume=8.5, **LEVELS)
    assert shown["preview_ok"] is True and shown["margin_level_after_pct"] == pytest.approx(106.9)
    assert codes(shown) == ["high_risk", "margin_critical_after"]
    assert codes(preview(**LEVELS)) == []


@pytest.mark.parametrize("volume, required", [(0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.5, 110.03)])
def test_the_margin_after_an_order_counts_which_positions_it_covers(broker, volume, required):
    """On a hedging account, BUY 0.3 against SELL 0.2 frees margin. The preview showed half of the real level."""
    broker.open(SELL, 0.2, sl=1.12)
    order = {"volume": volume, "stop_loss": 1.095}
    shown = preview(**order)
    assert place(**order)["success"] is True
    assert shown.get("margin_level_after_pct", 0.0) == round(broker.account_info().margin_level, 1)
    assert shown["margin_required"] == required


def test_a_limit_does_not_stop_an_order_that_frees_margin(broker, limits):
    broker.open(SELL, 0.2, sl=1.12)  # A margin level of 4545%, and 9090% with half of it covered.
    limits(MIN_MARGIN_LEVEL_PCT="5000")
    assert place(volume=0.05, stop_loss=1.095)["success"] is True
    assert place(volume=0.7, stop_loss=1.095)["error_code"] == "trade_guardrail_blocked"


def test_an_order_whose_margin_is_set_free_by_what_it_covers_is_not_too_large(broker):
    broker.open(SELL, 5.0, sl=1.101)
    assert place(volume=12.0, stop_loss=1.0999)["success"] is True and broker.account_info().margin_level > 100


@pytest.mark.parametrize("check", [None, "refused", "broken"])
def test_without_an_answer_of_the_terminal_the_margin_is_calculated(broker, monkeypatch, check):
    def order_check(request):
        if check == "broken":
            raise RuntimeError("no such function")
        return check and broker.reply(broker.TRADE_RETCODE_INVALID, request)

    monkeypatch.setattr(broker, "order_check", order_check)
    assert preview(**LEVELS)["margin_required"] == 110.01


def test_too_large_an_order_is_refused_with_the_volume_that_fits(broker):
    for answer in (preview(volume=10, **LEVELS), place(volume=10, **LEVELS)):
        assert answer["error_code"] == "margin_insufficient" and "At most 9.09 lots fit the free margin" in answer["remediation"]
        assert "trade_risk_analyze finds a volume that fits your stop" in answer["remediation"]
    assert place(volume=9.09, **LEVELS)["success"] is True


def test_an_answer_shows_the_same_in_json(broker):
    answer = json_answer("trade_place", symbol="EURUSD", volume=0.1, order_type="BUY", dry_run=False, detail="full", **LEVELS)
    assert (answer["quoted_price"], answer["price"], answer["sl_tp_result"]["status"]) == (1.1001, 1.1001, "applied")
