from types import SimpleNamespace

import pytest

from mtdata.core.data.requests import DataFetchTicksRequest
from mtdata.core.data.use_cases import run_data_fetch_ticks
from mtdata.utils.continuation import encode_continuation_cursor

BOUNDS = dict(symbol="TEST", start="2025-01-01", end="2025-01-02")
TICK_PAGE = dict(
    v=2, **BOUNDS, selection="first_n", offset=3,
    resolved_start="2025-01-01T00:00:00.000000Z", resolved_end="2025-01-02T23:59:59.999999Z",
)


@pytest.mark.parametrize("change", [
    {"selection": "last_n"}, {"offset": True}, {"offset": 0}, {"offset": 3.1},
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


@pytest.mark.parametrize("version", [1, 2])
def test_omitted_tick_selection_inherits_cursor_direction(version):
    payload = dict(v=version, **BOUNDS, selection="first_n", offset=3) if version == 1 else TICK_PAGE
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        return {"success": True, "count": 0, "data": []}

    run_data_fetch_ticks(
        DataFetchTicksRequest(**BOUNDS, cursor=encode_continuation_cursor(payload)),
        gateway=SimpleNamespace(ensure_connection=lambda: None),
        fetch_ticks_impl=provider,
    )
    assert calls[0]["range_selection"] == "first_n"
    assert calls[0]["page_offset"] == 3
    assert calls[0]["end"] == TICK_PAGE["resolved_end"]
