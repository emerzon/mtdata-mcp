from inspect import unwrap

import pytest

from mtdata.core.trading import context
from mtdata.core.trading.requests import TradeSessionContextRequest


def _session(monkeypatch, book, *, portfolio=None, detail="compact", quote=None):
    monkeypatch.setattr(context, "create_trading_gateway", lambda: object())
    monkeypatch.setattr(context, "resolve_trading_symbol_request", lambda req, gateway: (req, None))
    monkeypatch.setattr(context, "trade_account_info", lambda: {
        "execution_ready": True, "margin_free": 1000., "equity": 1000., "margin": 0.,
    })
    monkeypatch.setattr(context, "market_ticker", lambda **kw: {
        "usable_for_live_trading": True, "data_stale": False, **(quote or {}),
    })
    monkeypatch.setattr(context, "_trade_session_tradability", lambda symbol: {"can_open_new_positions": True})

    def positions(request):
        if not request.symbol:
            return portfolio
        if isinstance(book, Exception):
            raise book
        return book

    monkeypatch.setattr(context, "trade_get_open", positions)
    monkeypatch.setattr(context, "trade_get_pending", lambda **kw: {"success": True, "items": []})
    return unwrap(context.trade_session_context)(TradeSessionContextRequest(symbol="BTCUSD", detail=detail))


@pytest.mark.parametrize("book", [
    None, RuntimeError("provider offline"), {"success": False, "count": 0}, {"available": False, "items": []},
    {"success": True}, {"count": True}, {"count": -1}, {"count": 0.5},
    {"count": 0, "items": [{"ticket": 12}]}, {"count": 0, "total_count": 12},
    {"items": [None]}, {"count": 0, "has_more": True},
    {"count": 0, "total_count": 0, "pagination": {"total": 2}},
])
def test_unavailable_book_cannot_be_flat_or_trade_ready(monkeypatch, book):
    result = _session(monkeypatch, book)
    assert result["state"] == "unknown"
    assert result["partial_failure"] is True
    assert "open_positions_unavailable" in result["trade_ready"]["blockers"]
    assert result["pending_orders_count"] == 0
    assert "open_positions_count" not in result


def test_session_counts_total_exposure_not_page_length(monkeypatch):
    page = {"items": [{"ticket": 1}], "total_count": 21}
    result = _session(monkeypatch, page, portfolio={"count": 20, "total_count": 32})
    assert result["state"] == "open_position"
    assert result["open_positions_count"] == 21
    assert result["other_positions_count"] == 11
    assert result["portfolio_positions_count"] == 32
    assert "count" not in page


def test_full_session_preserves_returned_counts_alongside_book_totals(monkeypatch):
    page = {"count": 1, "items": [{"ticket": 42}], "pagination": {"total": 15}}
    result = _session(monkeypatch, page, portfolio={"count": 17}, detail="full")
    assert result["open_positions"]["count"] == len(result["open_positions"]["items"]) == 1
    assert result["open_positions"]["total_count"] == 15
    assert result["other_positions_count"] == 2


@pytest.mark.parametrize("status, session_open, current", [
    ({"status": "holiday_closed"}, False, False),
    ({"status": "session_closed"}, False, False),
    ({"status": "quote_not_live_ready", "tradable_now": False}, None, False),
    ({"status": "probably_open", "tradable_now": False, "can_open_new_positions": True}, True, False),
    ({"status": "open", "tradable_now": True, "can_open_new_positions": False}, True, False),
    ({"status": "unknown"}, None, None),
    ({"tradable_now": "false"}, None, None),
    ({"status": "trade_mode_allows_opening"}, None, None),
    ({"status": "probably_open", "tradable_now": True, "can_open_new_positions": True}, True, True),
])
def test_current_session_permission_is_independent_of_broker_mode(monkeypatch, status, session_open, current):
    monkeypatch.setattr(context, "_check_symbol_market_status", lambda *a, **kw: {
        "trade_mode_allows_opening": True, "is_tradable": True, **status,
    })
    market = context._trade_session_tradability("BTCUSD")
    assert market["is_session_open"] is session_open
    assert market["now_tradable"] is current
    ready = context._build_trade_ready(
        {"execution_ready": True, "margin_free": 1000., "equity": 1000., "margin": 0.},
        {"usable_for_live_trading": True, "data_stale": False},
        market,
    )
    assert ready["trade_mode_allows_opening"] is True
    assert ready["execution_preconditions_allow_open"] is (current is True)
    assert ready["readiness_status"] == {True: "ready", False: "blocked", None: "unknown"}[current]


@pytest.mark.parametrize("override, blocker", [
    ({"execution_ready": None}, "account_execution_unknown"),
    ({"execution_ready": "false"}, "account_execution_unknown"),
    ({"execution_ready_strict": False}, "account_execution_not_ready"),
    ({"execution_hard_blockers": ["disconnected"]}, "disconnected"),
    ({"new_exposure_allowed": False}, "account_opening_not_allowed"),
    ({"trade_allowed": False}, "account_opening_not_allowed"),
    ({"margin_free": float("inf")}, "free_margin_unknown"),
    ({"margin_free": True}, "free_margin_unknown"),
    ({"equity": float("nan")}, "margin_stress_unknown"),
])
def test_preconditions_require_observed_account_readiness_and_margin(override, blocker):
    ready = context._build_trade_ready(
        {"execution_ready": True, "margin_free": 1000., "equity": 1000., "margin": 0., **override},
        {"usable_for_live_trading": True, "data_stale": False},
        {"can_open_new_positions": True},
    )
    assert ready["execution_preconditions_allow_open"] is False
    assert blocker in ready["blockers"]
    if blocker == "free_margin_unknown":
        assert ready["margin_available_positive"] is None


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("quote, blocker", [
    ({"bid": 10., "ask": 10.}, "quote_locked"),
    ({"bid": 11., "ask": 10.}, "quote_spread_not_executable"),
    ({"bid": True, "ask": 10.}, "quote_spread_not_executable"),
    ({"timestamp_in_future": True}, "quote_future_timestamp"),
    ({"send_path_tick_fresh": False, "send_path_freshness_error": "cached tick missing"}, "submission_tick_not_fresh"),
])
def test_session_retains_quote_vetoes_even_with_a_live_display_flag(monkeypatch, quote, blocker, detail):
    result = _session(monkeypatch, {"count": 0}, quote=quote, detail=detail)
    assert result["trade_ready"]["blockers"] == [blocker]
    assert result["execution_preconditions_allow_open"] is False
    assert result["quote_quality"]["status"] != "usable"
    for section in ("quote", "quote_quality"):
        assert result[section]["usable_for_live_trading"] is False
        if blocker == "submission_tick_not_fresh":
            assert result[section]["send_path_tick_fresh"] is False
            assert result[section]["send_path_freshness_error"] == "cached tick missing"
