"""What trade_session_context tells a client about positions, orders and the market, on a made-up broker."""

import pytest

from mtdata.core.trading import trade_account_info, trade_get_open, trade_get_pending
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from tests._terminal import utc
from tests.trading._broker import BUY, SELL, place, session
from tests.trading.test_risk_and_broker_rules import analyze


def _rows(tool, request):
    return tool(request=request, __cli_raw=True)["items"]


def test_a_short_position_without_a_stop_is_shown_as_such(broker):
    broker.open(SELL, 0.3, 1.105)
    broker.open(BUY, 0.1, 1.095, sl=1.09, tp=1.12)

    answer = session()

    assert [(row["side"], row["entry_price"], row["sl"], row["tp"]) for row in answer["open_positions"]] == [
        ("SELL", 1.105, None, None), ("BUY", 1.095, 1.09, 1.12),
    ]
    assert answer["protection_warning"].startswith("1 of 2 open position(s) are missing a stop-loss")


def test_a_stop_limit_order_shows_both_of_its_prices(broker):
    place(order_type="SELL_STOP_LIMIT", price=1.09, stop_limit_price=1.092, stop_loss=1.1)
    place(order_type="BUY_LIMIT", price=1.08, stop_loss=1.07, take_profit=1.1)

    orders = session()["pending_orders"]

    assert [(row["order_type"], row["trigger_price"], row.get("stop_limit_price"), row["sl"], row["tp"]) for row in orders] == [
        ("SELL_STOP_LIMIT", 1.09, 1.092, 1.1, None), ("BUY_LIMIT", 1.08, None, 1.07, 1.1),
    ]


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_the_rows_are_those_of_the_tools_for_positions_and_orders(broker, detail):
    """A field that is renamed there must not get lost here."""
    broker.open(SELL, 0.3, 1.105, swap=-1.5, comment="by hand")
    place(order_type="BUY_STOP_LIMIT", price=1.12, stop_limit_price=1.119, stop_loss=1.11)
    answer = session(detail=detail)
    for name, tool, request in (
        ("open_positions", trade_get_open, TradeGetOpenRequest), ("pending_orders", trade_get_pending, TradeGetPendingRequest),
    ):
        expected = _rows(tool, request(symbol="EURUSD"))[0]
        shown = answer[name][0] if detail == "compact" else answer[name]["items"][0]
        assert {key: value for key, value in shown.items() if value != expected.get(key)} == {}
        left_out = {key for key, value in expected.items() if value is not None and key not in shown}
        assert left_out <= {"contract_units", "notional_account", "swap", "net_profit"}


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
@pytest.mark.parametrize("mode, direction, blockers", [
    (4, "both", []), (1, "long", []), (2, "short", []), (3, "close_only", ["symbol_close_only"]),
    (0, "none", ["symbol_trading_disabled"]),
])
def test_the_direction_that_the_broker_allows_is_shown(broker, detail, mode, direction, blockers):
    """A close-only symbol looked like a market that opens later, and a long-only one like any other."""
    broker.symbols["EURUSD"].trade_mode = mode
    answer = session(detail=detail)
    assert (answer["allowed_direction"], answer["trade_ready"]["blockers"]) == (direction, blockers)
    assert answer["trade_ready"]["readiness_status"] == ("blocked" if blockers else "ready")
    if blockers:  # An order gives the same reason.
        assert place(stop_loss=1.09, dry_run=True)["error_code"] == blockers[0]


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
@pytest.mark.parametrize("now, status, reason", [
    ("2026-12-19 12:00", "weekend_closed", "weekend"), ("2026-12-25 12:00", "holiday_closed", "holiday"),
])
def test_a_closed_market_is_named_with_the_reason(broker, detail, now, status, reason):
    broker.now = utc(now)
    broker.symbols["EURUSD"].last_quote = utc("2026-12-18 21:59") if reason == "weekend" else utc("2026-12-24 21:59")
    answer = session(detail=detail)
    assert (answer["market_status"], answer["market_status_reason"]) == (status, reason)
    assert f"market_closed_{reason}" in answer["trade_ready"]["blockers"]


@pytest.mark.parametrize("settings, blocker", [
    ({"BLOCKED_SYMBOLS": "EURUSD"}, "symbol_blocked"), ({"ALLOWED_SYMBOLS": "USDJPY"}, "symbol_blocked"),
    ({"MAX_VOLUME_BY_SYMBOL": "USDJPY:1"}, "symbol_blocked"), ({}, "trading_disabled"),
])
@pytest.mark.parametrize("exempt", ["false", "true"])
def test_settings_that_stop_every_order_stop_the_session_too(broker, limits, monkeypatch, settings, blocker, exempt):
    """It said ready, and trade_place then refused the order. The switch counts on exempt demo accounts, too."""
    if blocker == "trading_disabled":
        monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits(**settings, GUARDRAILS_IGNORE_ON_DEMO=exempt)
    ready = session()["trade_ready"]
    counts = exempt == "false" or blocker == "trading_disabled"
    assert (ready["readiness_status"], ready["blockers"]) == (("blocked", [blocker]) if counts else ("ready", []))
    assert (place(stop_loss=1.095)["success"] is True) is (ready["blockers"] == [])
    account = trade_account_info(__cli_raw=True)
    assert account["new_exposure_allowed"] is (blocker != "trading_disabled")
    assert [warning["code"] for warning in account.get("warnings", ())] == (
        ["orders_blocked_by_setting"] if blocker == "trading_disabled" else []
    )


def test_the_largest_volume_by_the_settings_is_shown(broker, limits):
    limits(MAX_VOLUME="0.5", MAX_VOLUME_BY_SYMBOL="EURUSD:0.2")
    assert session()["trade_ready"]["max_volume"] == 0.2


def test_the_sizing_tool_minds_the_switch_on_exempt_demo_accounts(broker, limits, monkeypatch):
    """It suggested 0.09 lots, which trade_place refused."""
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits(GUARDRAILS_IGNORE_ON_DEMO="true")
    sizing = analyze(direction="long", stop_loss=1.09)["position_sizing"]
    assert sizing["suggested_volume"] == 0.0 and "Trading is disabled" in str(sizing)
