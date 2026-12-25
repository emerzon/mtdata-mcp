from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from mtdata.core.data.requests import DataFetchTicksRequest
from mtdata.core.data.use_cases import run_data_fetch_ticks
from mtdata.utils.continuation import encode_continuation_cursor

BOUNDS = dict(symbol="TEST", start="2025-01-01", end="2025-01-02")
TICK_PAGE = dict(
    v=3, **BOUNDS, selection="first_n", offset=3, at=1_735_689_600_500, known=2,
    resolved_start="2025-01-01T00:00:00.000000Z", resolved_end="2025-01-02T23:59:59.999999Z",
)


@pytest.mark.parametrize("change", [
    {"selection": "last_n"}, {"offset": True}, {"offset": 0}, {"offset": 3.1}, {"at": None}, {"at": -1}, {"known": 0},
    {"v": 2}, {"symbol": "OTHER"}, {"start": None},
    {"v": 1, "timeframe": "H1", "resume_start": "2025-01-01T12:00:00.000001Z"},
    {"resolved_start": None}, {"resolved_start": "yesterday"}, {"resolved_end": []},
    {"resolved_end": "2024-12-31T23:59:59.999999Z"},
])
def test_invalid_tick_continuation_never_reaches_gateway(change):
    cursor = encode_continuation_cursor({**TICK_PAGE, **change})
    result = run_data_fetch_ticks(
        DataFetchTicksRequest(**BOUNDS, selection="first_n", cursor=cursor),
        gateway=SimpleNamespace(ensure_connection=lambda: pytest.fail("unexpected connection")),
        fetch_ticks_impl=lambda **kw: pytest.fail("unexpected provider call"),
    )
    assert result["error_code"] == "data_fetch_ticks_invalid_cursor"


def test_omitted_tick_selection_inherits_cursor_direction():
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        return {"success": True, "count": 0, "data": []}

    run_data_fetch_ticks(
        DataFetchTicksRequest(**BOUNDS, cursor=encode_continuation_cursor(TICK_PAGE)),
        gateway=SimpleNamespace(ensure_connection=lambda: None),
        fetch_ticks_impl=provider,
    )
    assert calls[0]["range_selection"] == "first_n"
    assert calls[0]["resume"] == (1_735_689_600_500, 2)
    assert calls[0]["end"] == TICK_PAGE["resolved_end"]


def test_tick_continuation_validates_frozen_range_after_relative_start_has_moved():
    bounds = {**BOUNDS, "start": "1 hour ago"}
    cursor = encode_continuation_cursor({**TICK_PAGE, **bounds})
    calls = []
    run_data_fetch_ticks(
        DataFetchTicksRequest(**bounds, cursor=cursor),
        gateway=SimpleNamespace(ensure_connection=lambda: None),
        fetch_ticks_impl=lambda **kw: calls.append(kw) or {"success": True, "count": 0, "data": []},
    )
    assert calls[0]["start"] == TICK_PAGE["resolved_start"]


def test_current_day_reverse_tick_pages_freeze_the_first_read_cutoff():
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        return {
            "success": True, "count": 1, "data": [{"time": kwargs["end"]}],
            "_tick_page": {"source_returned": 1, "has_more": len(calls) == 1, "resume": (1_735_689_600_500, 1)},
        }

    before = datetime.now(timezone.utc)
    today = before.date().isoformat()
    request = DataFetchTicksRequest(symbol="TEST", start=today, end=today, limit=1)
    gateway = SimpleNamespace(ensure_connection=lambda: None)
    first = run_data_fetch_ticks(request, gateway=gateway, fetch_ticks_impl=provider)
    after = datetime.now(timezone.utc)
    assert before <= datetime.fromisoformat(calls[0]["end"]) <= after
    run_data_fetch_ticks(
        request.model_copy(update={"cursor": first["pagination"]["next_cursor"]}),
        gateway=gateway, fetch_ticks_impl=provider,
    )
    assert calls[0]["end"] == calls[1]["end"]
