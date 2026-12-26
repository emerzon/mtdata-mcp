"""What trade_session_context tells a client about positions, orders and the market, on a made-up broker."""

from types import SimpleNamespace

import pytest

from mtdata.core.trading import trade_account_info, trade_get_open, trade_get_pending
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from tests._terminal import utc
from tests.trading._broker import BUY, SELL, Broker, place, session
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
    assert answer["protection_warning"] == "Position 1001 has no stop loss, so nothing limits its loss."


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
    assert detail == "full" or "is_tradable" not in answer  # It was true, although nothing could be opened.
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


def test_a_symbol_outside_of_market_watch_can_be_traded_all_the_same(broker):
    """It was blocked because its market was not open, next to a live quote. MetaTrader has no quote of hidden symbols."""
    seen = session()["trade_ready"]
    broker.symbols["EURUSD"].visible = False
    answer = session()
    assert answer["trade_ready"] == seen and seen["readiness_status"] == "ready" and answer["is_session_open"] is True
    assert place(stop_loss=1.095, dry_run=True)["preview_ok"] is True
    assert broker.symbols["EURUSD"].visible is False


@pytest.mark.parametrize("settings, blocker", [
    ({"BLOCKED_SYMBOLS": "EURUSD"}, "symbol_blocked"), ({"ALLOWED_SYMBOLS": "USDJPY"}, "symbol_blocked"),
    ({"MAX_VOLUME_BY_SYMBOL": "USDJPY:1"}, "symbol_blocked"), ({"MAX_VOLUME": "0"}, "symbol_blocked"),
    ({"MAX_VOLUME_BY_SYMBOL": "EURUSD:0"}, "symbol_blocked"), ({}, "trading_disabled"),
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


@pytest.mark.parametrize("settings", [
    {"SAFETY_REDUCE_ONLY": "true"}, {"MAX_TOTAL_EXPOSURE_LOTS": "1"}, {"MAX_FLOATING_LOSS": "400"},
    {"MIN_MARGIN_LEVEL_PCT": "1000"}, {"MAX_VOLUME": "0.005"}, {"MIN_MARGIN_LEVEL_PCT": "1000", "MAX_FLOATING_LOSS": "400"},
])
@pytest.mark.parametrize("exempt", ["false", "true"])
def test_a_limit_that_refuses_every_order_by_now_is_a_blocker(broker, limits, monkeypatch, settings, exempt):
    """The session said ready with no blockers, so an agent did its whole analysis for an order that could not go out."""
    broker.open(BUY, 1.0, sl=1.09)
    monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: SimpleNamespace(
        **{**vars(info()), "profit": -500.0},
    ))
    assert session()["trade_ready"]["blockers"] == []
    limits(**settings, GUARDRAILS_IGNORE_ON_DEMO=exempt)
    ready, names = session()["trade_ready"], [name.lower() for name in settings]
    assert (ready["readiness_status"], ready["blockers"]) == (("blocked", names) if exempt == "false" else ("ready", []))
    assert {*names} <= {*trade_account_info(__cli_raw=True)["guardrail_rules"]} or exempt == "true"
    for side, stop in (("BUY", 1.09), ("SELL", 1.11)):
        answer = place(order_type=side, volume=0.01, stop_loss=stop, dry_run=True)
        assert answer["preview_ok"] is (exempt == "true"), answer


@pytest.mark.parametrize("settings", [
    {"SAFETY_REQUIRE_STOP_LOSS": "true"}, {"MAX_RISK_PCT_OF_EQUITY": "20"}, {"MAX_TOTAL_EXPOSURE_LOTS": "1.01"},
])
def test_a_limit_that_an_order_with_a_stop_can_meet_is_no_blocker(broker, limits, settings):
    broker.open(BUY, 1.0, sl=1.09)
    limits(**settings)
    assert session()["trade_ready"]["blockers"] == []
    assert place(volume=0.01, stop_loss=1.095, dry_run=True)["preview_ok"] is True


@pytest.mark.parametrize("mode, blockers", [(4, []), (1, ["safety_reduce_only"]), (2, [])])
def test_reduce_only_leaves_the_side_that_reduces_a_netting_position(monkeypatch, limits, mode, blockers):
    broker = Broker(netting=True).add(trade_mode=mode).install(monkeypatch)
    broker.open(BUY, 1.0, sl=1.09)
    limits(SAFETY_REDUCE_ONLY="true")
    assert session()["trade_ready"]["blockers"] == blockers


def test_the_largest_volume_by_the_settings_is_shown(broker, limits):
    limits(MAX_VOLUME="0.5", MAX_VOLUME_BY_SYMBOL="EURUSD:0.2")
    assert session()["trade_ready"]["max_volume"] == 0.2


def test_the_sizing_tool_minds_the_switch_on_exempt_demo_accounts(broker, limits, monkeypatch):
    """It suggested 0.09 lots, which trade_place refused."""
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits(GUARDRAILS_IGNORE_ON_DEMO="true")
    answer = analyze(direction="long", stop_loss=1.09)
    assert answer["position_sizing"]["suggested_volume"] == 0.0 and "MTDATA_TRADING_ENABLED=0" in answer["error"]


def test_without_a_connection_the_session_fails_like_every_other_tool(broker, monkeypatch):
    """It reported success, and the CLI ended with 0."""
    monkeypatch.setattr(broker, "initialize", lambda *_args, **_kwargs: False)
    broker.answers = False
    answer = session()
    assert (answer["success"], answer["error_code"]) == (False, "mt5_connection_error") and answer["remediation"]
    assert "trade_ready" not in answer


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
@pytest.mark.parametrize("list_name, section, code", [
    ("orders_get", "pending_orders", "orders_snapshot_unavailable"),
    ("positions_get", "open_positions", "positions_snapshot_unavailable"),
    ("account_info", "account", "account_snapshot_unavailable"),
])
def test_a_part_that_cannot_be_read_names_the_reason(broker, monkeypatch, detail, list_name, section, code):
    monkeypatch.setattr(broker, list_name, lambda **_filters: None)
    answer = session(detail=detail)
    assert (answer["success"], answer["partial_failure"]) == (True, True)
    assert answer[section]["error_code"] == code and "from MT5" in answer[section]["error"] and answer[section]["remediation"]
    assert answer["trade_ready"]["readiness_status"] == "unknown"


def test_the_text_of_an_unexpected_exception_is_not_shown(broker, monkeypatch):
    monkeypatch.setattr(broker, "orders_get", lambda **_filters: (object(),))
    answer = session()
    assert answer["pending_orders"]["error"] == "Unable to fetch pending orders."


def test_positions_in_other_symbols_are_counted_or_their_count_is_missed(broker, monkeypatch):
    """If the count could not be read, nothing was said, as if there were no other positions."""
    broker.add("GBPUSD", price=1.3)
    assert session()["portfolio_positions_count"] == 0
    for symbol in ("EURUSD", "GBPUSD", "GBPUSD"):
        broker.open(BUY, 0.1, symbol=symbol, sl=1.0, tp=2.0)
    assert (session()["portfolio_positions_count"], len(session()["open_positions"])) == (3, 1)

    positions = broker.positions_get
    monkeypatch.setattr(broker, "positions_get", lambda **filters: positions(**filters) if filters else None)
    answer = session()
    assert answer["partial_failure"] is True and "portfolio_positions_count" not in answer
    assert [warning["code"] for warning in answer["warnings"]] == ["positions_snapshot_unavailable"]


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_a_list_that_is_not_complete_says_so(broker, detail):
    """The two oldest of 52 positions were missing without a word, and so were their lots in every sum."""
    def add(count):
        for _ in range(count):
            broker.wait(1)
            broker.open(BUY, 0.01, sl=1.09, tp=1.2)
            broker.orders.append(broker._order(broker._next(), 2, "EURUSD", 0.01, price_open=1.08, sl=1.07))

    add(50)
    assert "warnings" not in session(detail=detail)

    add(2)
    answer = session(detail=detail)
    rows = answer["open_positions"] if detail == "compact" else answer["open_positions"]["items"]
    assert (len(rows), rows[-1]["ticket"]) == (50, broker.positions[-1].ticket)
    assert {warning["code"]: warning["message"] for warning in answer["warnings"]} == {
        "positions_left_out": (
            "Only the newest 50 of 52 open positions are listed. trade_get_open shows all of them, page by page."
        ),
        "orders_left_out": (
            "Only the newest 50 of 52 pending orders are listed. trade_get_pending shows all of them, page by page."
        ),
    }


def test_a_large_portfolio_is_counted_with_one_read(broker, monkeypatch):
    broker.add("GBPUSD", price=1.3)
    reads = []
    listed = broker.positions_get
    monkeypatch.setattr(broker, "positions_get", lambda **filters: reads.append(filters) or listed(**filters))
    session()
    for _ in range(12):
        broker.open(BUY, 0.1, 1.3, symbol="GBPUSD")
    assert session()["portfolio_positions_count"] == 12
    assert reads == [{"symbol": "EURUSD"}, {}] * 2


@pytest.mark.parametrize("detail", ["standard", "summary"])
def test_only_the_full_answer_is_longer(broker, detail):
    """The summary was over twice as long as the short answer, and its rows had lost the time of opening."""
    broker.open(SELL, 0.3, 1.105)
    answer = session(detail=detail)
    assert answer.keys() == session().keys()
    assert "open_time" in answer["open_positions"][0]
