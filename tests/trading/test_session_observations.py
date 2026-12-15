from inspect import unwrap

import pytest

from mtdata.core.trading import context
from mtdata.core.trading.requests import TradeSessionContextRequest


def _session(monkeypatch, book, *, portfolio=None, detail="compact"):
    monkeypatch.setattr(context, "create_trading_gateway", lambda: object())
    monkeypatch.setattr(context, "resolve_trading_symbol_request", lambda req, gateway: (req, None))
    monkeypatch.setattr(context, "trade_account_info", lambda: {"execution_ready": True, "margin_free": 1000.})
    monkeypatch.setattr(context, "market_ticker", lambda **kw: {"usable_for_live_trading": True, "data_stale": False})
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
