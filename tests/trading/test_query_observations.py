from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import positions
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from mtdata.core.trading.use_cases.query import (
    run_trade_get_open,
    run_trade_get_pending,
)


def _read(rows, *, pending=False, economics=None, **kwargs):
    book = [SimpleNamespace(**{"symbol": "EURUSD", "time": 1700000000, **row}) for row in rows]
    gateway = SimpleNamespace(
        ensure_connection=Mock(), positions_get=Mock(return_value=book), orders_get=Mock(return_value=book),
        symbol_info=lambda symbol: (economics or {}).get(symbol),
    )
    read, request = (
        (run_trade_get_pending, TradeGetPendingRequest) if pending else (run_trade_get_open, TradeGetOpenRequest)
    )
    return read(
        request(**kwargs), gateway=gateway, use_client_tz=lambda: False,
        format_time_minimal=str, format_time_minimal_local=str, mt5_epoch_to_utc=float,
        normalize_limit=lambda value: value, comment_row_metadata=lambda _: {},
    )


@pytest.mark.parametrize("pending", [False, True])
def test_ticket_and_symbol_both_restrict_overbroad_broker_results(pending):
    rows = [
        {"ticket": 7, "symbol": "USDJPY"}, {"ticket": 8}, {"ticket": 7.}, {"ticket": "7", "magic": 9},
    ]
    selected = _read(rows, pending=pending, symbol="eurusd", ticket=7)
    assert len(selected) == 1 and selected[0]["magic"] == 9
    assert "message" in _read(rows, pending=pending, ticket=55)[0]


@pytest.mark.parametrize("pending,valid", [(True, "ORDER_TYPE_BUY_STOP_LIMIT"), (False, "POSITION_TYPE_BUY")])
def test_side_filters_reject_flags_and_unknown_type_suffixes(pending, valid):
    rows = [{"ticket": i, "type": value} for i, value in enumerate(
        [False, True, "BUY_UNKNOWN", valid, "0", 1.1, "Sell Canceled"], 1,
    )]
    assert [r["ticket"] for r in _read(rows, pending=pending, side="buy")] == [4, 5]
    assert "message" in _read(rows, pending=pending, side="sell")[0]
    if pending:
        assert [r["ticket"] for r in _read(rows, pending=True, order_type="buy_stop_limit")] == [4]


def test_open_positions_share_a_quote_and_respect_spread_veto():
    payload = {"items": [{"symbol": "EURUSD", "ticket": i} for i in range(2)]}
    gateway = SimpleNamespace(symbol_info_tick=Mock(return_value=SimpleNamespace(time=1000, bid=1., ask=1.)))
    positions._attach_open_position_quote_context(payload, gateway, now_epoch=1001, account_currency="USD")
    gateway.symbol_info_tick.assert_called_once()
    assert payload["quote_freshness_summary"]["live_usable_quotes"] == 0
    assert all(row["usable_for_live_trading"] is False and row["spread_quality"] == "locked" for row in payload["items"])


def test_stream_recovery_cannot_override_missing_submission_tick():
    gateway = SimpleNamespace(
        symbol_info_tick=Mock(side_effect=RuntimeError("unavailable")), COPY_TICKS_ALL=0,
        copy_ticks_range=lambda *_: [{"time": 1000, "bid": 1., "ask": 1.01}],
    )
    payload = {"items": [{"symbol": "EURUSD", "price_current": 1.02}]}
    positions._attach_open_position_quote_context(payload, gateway, now_epoch=1001, account_currency="USD")
    row = payload["items"][0]
    assert row["price_current"] == 1.02 and row["quote_source"] == "mt5.copy_ticks_range"
    assert row["send_path_tick_fresh"] is row["usable_for_live_trading"] is False


def test_largest_first_pages_use_account_notional_before_lot_volume():
    rows = [
        {"ticket": 1, "volume": 2., "price_current": 1.1},
        {"ticket": 2, "volume": .5, "price_current": 18000., "symbol": "INDEX.CFD"},
        {"ticket": 3, "volume": 4., "price_current": 1.2, "symbol": "UNKNOWN"},
    ]
    economics = {
        "EURUSD": SimpleNamespace(trade_tick_value=10., trade_tick_size=.0001),
        "INDEX.CFD": SimpleNamespace(trade_tick_value=100., trade_tick_size=1.),
    }
    first = _read(rows, economics=economics, close_priority="largest_first", limit=1)
    assert first["items"][0]["ticket"] == 2
    tail = _read(rows, economics=economics, close_priority="largest_first", cursor=first["next_cursor"])
    assert [item["ticket"] for item in tail["items"]] == [1, 3]


@pytest.mark.parametrize("bad", [True, None, float("inf"), float("-inf"), "bad"])
def test_profit_filters_and_priority_only_use_observed_amounts(bad):
    rows = [{"ticket": 1, "profit": bad, "swap": bad}, {"ticket": 2, "profit": -.1}, {"ticket": 3, "profit": 0.}]
    result = _read(rows, close_priority="profit_first")
    assert [item["ticket"] for item in result] == [3, 2, 1]
    assert result[-1]["profit"] is result[-1]["swap"] is None
    assert [item["ticket"] for item in _read(rows, pnl_filter="loss")] == [2]
    assert "message" in _read(rows, pnl_filter="profit")[0]
