from types import SimpleNamespace

import pytest

from mtdata.core.trading.requests import (
    TradeGetOpenRequest,
    TradeGetPendingRequest,
    TradeHistoryRequest,
    TradeJournalAnalyzeRequest,
    TradeVarCvarRequest,
)
from mtdata.core.trading.use_cases.query import (
    run_trade_get_open,
    run_trade_get_pending,
)
from mtdata.utils.continuation import (
    decode_continuation_cursor,
    encode_continuation_cursor,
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
        normalize_limit=lambda limit: limit,
        comment_row_metadata=lambda text: {"comment_visible_length": len(text or "")},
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


@pytest.mark.parametrize("pending", [True, False])
def test_full_snapshot_comment_metadata_follows_side_filter(pending):
    result = _query([
        {"ticket": 1, "type": 2 if pending else 0, "comment": "open"},
        {"ticket": 2, "type": 3 if pending else 1, "comment": "second"},
    ], pending=pending, side="SELL", detail="full")
    assert len(result) == 1
    assert result[0]["ticket"] == 2
    assert result[0]["comment_visible_length"] == 6


@pytest.mark.parametrize("model,fields", [
    (TradeGetOpenRequest, ["limit"]),
    (TradeGetPendingRequest, ["limit"]),
    (TradeHistoryRequest, ["limit", "minutes_back"]),
    (TradeJournalAnalyzeRequest, ["limit", "minutes_back", "min_sample", "breakdown_limit"]),
    (TradeVarCvarRequest, ["lookback", "horizon_bars", "min_observations"]),
])
def test_read_and_analysis_counts_require_whole_observations(model, fields):
    for field in fields:
        for invalid in (True, "2.00000000000000001"):
            with pytest.raises(ValueError):
                model(**{field: invalid})
        assert getattr(model(**{field: "2.0"}), field) == 2


@pytest.mark.parametrize("changes", [
    {"last_ticket": True}, {"last_ticket": 1.5}, {"last_ticket": 2**64}, {"last_ticket": 0},
    {"last_milliseconds": True}, {"last_milliseconds": "nan"}, {"issued_at": True},
])
def test_trade_query_rejects_invalid_cursor_keys(changes):
    rows = [{"ticket": 2**64 - 1}, {"ticket": 2**64 - 2}]
    payload = decode_continuation_cursor(
        _query(rows, limit=1)["next_cursor"],
        invalid_message="invalid", unsupported_version_message="version", expected_versions=1,
    )
    cursor = encode_continuation_cursor({**payload, **changes})
    assert _query(rows, cursor=cursor)["error_code"] == "trade_query_invalid_cursor"


@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize("other", [None, 2., True, "001", 0])
def test_snapshot_cannot_page_past_an_unidentifiable_ticket(pending, other):
    rows = [{"ticket": 1}, {"ticket": other}]
    page = _query(rows, limit=1, pending=pending)
    assert page["error_code"] == "trade_pagination_ambiguous_tickets"
    assert "next_cursor" not in page


@pytest.mark.parametrize("new_order", [[], [1, 3], [3, 2, 1], [1, 3, 2], [2, 3]])
def test_priority_pages_require_the_same_tickets_through_the_boundary(new_order):
    def ranked(order, **options):
        rows = [{"ticket": ticket, "profit": -i} for i, ticket in enumerate(order)]
        return _query(rows, limit=2, close_priority="profit_first", **options)

    cursor = ranked([1, 2, 3])["next_cursor"]
    result = ranked(new_order, cursor=cursor)
    assert result["error_code"] == "trade_query_priority_changed"
    assert "without cursor" in result["remediation"]


def test_priority_prefix_covers_all_previous_pages_and_allows_price_changes():
    def page(profits, **options):
        rows = [{"ticket": i, "profit": profit} for i, profit in enumerate(profits, 1)]
        return _query(rows, limit=1, close_priority="loss_first", **options)

    first = page([-5, -4, -3])
    second = page([-6, -5, -2], cursor=first["next_cursor"])
    last = page([-7, -6, -1], cursor=second["next_cursor"])
    assert [p["items"][0]["ticket"] for p in (first, second, last)] == [1, 2, 3]
    changed = page([-1, -6, -7], cursor=second["next_cursor"])
    assert changed["error_code"] == "trade_query_priority_changed"
