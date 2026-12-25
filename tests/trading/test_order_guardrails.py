"""Guardrails of live orders, checked against the account that the order goes to."""

import pytest

from tests.trading._broker import BUY, Broker, modify, place, preview


@pytest.mark.parametrize("setting, order", [
    ({"SAFETY_REDUCE_ONLY": "true"}, {"order_type": "SELL"}),
    ({"MAX_VOLUME": "0.01", "GUARDRAILS_IGNORE_ON_DEMO": "true"}, {"order_type": "BUY"}),
])
def test_the_first_order_of_a_process_knows_the_account(monkeypatch, limits, setting, order):
    """Every command of the CLI is a new process. Its order was refused, because the limits were checked before
    anything had connected to the terminal: no position could be seen, and a demo account did not look like one."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5)
    broker.answers = False
    limits(**setting)
    answer = place(**order, require_stop_loss=False)
    assert answer["success"] is True and len(broker.sent) == 1, answer


ORDERS = [{"stop_loss": 1.095}, {"order_type": "BUY_LIMIT", "price": 1.095, "stop_loss": 1.09}]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("setting, rule, word", [
    ({"BLOCKED_SYMBOLS": "EURUSD"}, "symbol_policy", "blocked by guardrail policy"),
    ({"MAX_VOLUME": "0.05"}, "symbol_policy", "0.05"),
    ({"MAX_VOLUME_BY_SYMBOL": "EURUSD:0.05"}, "symbol_policy", "0.05"),
    ({"SAFETY_MAX_DEVIATION": "10"}, "safety_policy", "Deviation 30"),
    ({"MAX_RISK_PCT_OF_EQUITY": "0.4"}, "wallet_risk", "equity"),
    ({"MAX_TOTAL_EXPOSURE_LOTS": "0.05"}, "account_risk", "exposure"),
])
def test_every_kind_of_limit_stops_preview_and_live_order(broker, limits, order, setting, rule, word):
    limits(**setting)
    for answer in (preview(**order, deviation=30), place(**order, deviation=30)):
        assert (answer["success"], answer["guardrail_blocked"], answer["guardrail_rule"]) == (False, True, rule), answer
        assert word in answer["error"]
    assert not broker.sent


def test_the_kill_switch_stops_every_order(broker, limits, monkeypatch):
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits()
    for answer in (preview(stop_loss=1.095), place(stop_loss=1.095)):
        assert (answer["guardrail_rule"], answer["success"]) == ("trading_disabled", False)
    assert not broker.sent


def test_a_change_that_the_limits_refuse_does_not_count_as_sent(broker, limits, monkeypatch):
    """The answer names the position, and that passed for a sign that a request had gone out: order_sent=true."""
    held = broker.open(BUY, 0.1, sl=1.09)
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits()
    answer = modify(held, stop_loss=1.08)
    assert (answer["guardrail_rule"], answer["order_sent"]) == ("trading_disabled", False)
    assert not broker.sent


@pytest.mark.parametrize("waiting", [False, True])
def test_a_wider_stop_counts_once_against_the_limits(broker, limits, waiting):
    """What is changed is among the open positions and orders as well. With its old stop on top, it would be too much."""
    ticket = place(order_type="BUY_LIMIT", price=1.1, stop_loss=1.095)["order"] if waiting else broker.open(BUY, 0.1, sl=1.095)
    broker.quote(1.1001, 1.1002)
    limits(MAX_RISK_PCT_OF_EQUITY="0.9")
    assert modify(ticket, stop_loss=1.092)["success"] is True
    for dry_run in (True, False):  # The code is that of trade_place, and the text names the limit.
        answer = modify(ticket, stop_loss=1.09, dry_run=dry_run)
        assert (answer["success"], answer["error_code"], answer["guardrail_rule"]) == (
            False, "trade_guardrail_blocked", "wallet_risk",
        )
        assert "of equity, exceeding the configured limit of 0.90%" in answer["error"]


@pytest.mark.parametrize("order", ORDERS)
def test_an_order_within_the_limits_goes_out(broker, limits, order):
    limits(MAX_VOLUME="0.1", MAX_RISK_PCT_OF_EQUITY="1.0", MAX_TOTAL_EXPOSURE_LOTS="0.1", SAFETY_REQUIRE_STOP_LOSS="true")
    assert preview(**order)["preview_ok"] is place(**order)["success"] is True
    assert "guardrails_not_configured" not in str(place(**order))


def test_a_symbol_that_is_not_on_the_list_gets_a_sample_of_it(broker, limits):
    limits(ALLOWED_SYMBOLS="USDJPY,GBPUSD")
    answer = place(stop_loss=1.095)
    assert (answer["error_code"], answer["allowed_symbols_sample"]) == ("symbol_not_in_allowlist", ["GBPUSD", "USDJPY"])
    assert "allowlist configuration" in answer["suggestion"]


@pytest.mark.parametrize("list_name, snapshot", [("orders_get", "orders"), ("positions_get", "positions")])
def test_a_list_that_cannot_be_read_stops_an_order_that_depends_on_it(broker, limits, monkeypatch, list_name, snapshot):
    limits(MAX_TOTAL_EXPOSURE_LOTS="5")
    monkeypatch.setattr(broker, list_name, lambda **_filters: None)
    answer = place(stop_loss=1.095)
    assert (answer["error_code"], answer["guardrail_blocked"]) == (f"{snapshot}_snapshot_unavailable", True)
    assert not broker.sent


def test_the_limits_count_at_the_price_after_a_requote(broker, limits):
    limits(MAX_RISK_PCT_OF_EQUITY="0.55")

    def requote(_request):
        broker.quote(1.101, 1.1011)
        return broker.TRADE_RETCODE_REQUOTE

    broker.replies = [requote]
    answer = place(stop_loss=1.095, deviation=500)
    assert answer["guardrail_rule"] == "wallet_risk" and len(broker.sent) == 1 and not broker.book


def test_a_stop_that_a_requote_has_overtaken_ends_the_order(broker):
    def requote(_request):
        broker.quote(1.094, 1.0941)
        return broker.TRADE_RETCODE_PRICE_CHANGED

    broker.replies = [requote]
    answer = place(stop_loss=1.095, deviation=500)
    assert (answer["error_code"], answer["order_accepted"]) == ("invalid_stop_loss", False)
    assert len(broker.sent) == 1 and not broker.book
