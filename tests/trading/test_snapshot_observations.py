from types import SimpleNamespace

import pytest

from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from mtdata.core.trading.use_cases.query import (
    run_trade_get_open,
    run_trade_get_pending,
)


def _query(rows, *, pending=False, **options):
    gateway = SimpleNamespace(
        ensure_connection=lambda: None, positions_get=lambda: rows, orders_get=lambda: rows,
    )
    run, request = (
        (run_trade_get_pending, TradeGetPendingRequest) if pending
        else (run_trade_get_open, TradeGetOpenRequest)
    )
    return run(
        request(**options), gateway=gateway, use_client_tz=lambda: False,
        format_time_minimal=str, format_time_minimal_local=str, mt5_epoch_to_utc=float,
        normalize_limit=lambda limit: limit, comment_row_metadata=lambda _: {},
    )


@pytest.mark.parametrize("pending", [True, False])
def test_cursor_visits_tied_and_undated_tickets_once_despite_broker_order(pending):
    field = "time_setup" if pending else "time_update"
    rows = [
        {"ticket": 9, field: 20, f"{field}_msc": 20100},
        {"ticket": 2, field: 20, f"{field}_msc": 20200},
        {"ticket": 3, field: 20, f"{field}_msc": 20200},
        {"ticket": 4, field: 0, "time": 21},
        {"ticket": 6, field: float("inf")},
        {"ticket": 1},
    ]
    cursor = None
    for expected in [4, 3, 2, 9, 6, 1]:
        page = _query(rows, pending=pending, limit=1, cursor=cursor)
        assert [item["ticket"] for item in page["items"]] == [expected]
        cursor = page.get("next_cursor")
        rows.reverse()
    assert cursor is None
