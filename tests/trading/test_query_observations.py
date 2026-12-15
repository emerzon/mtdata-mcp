from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
