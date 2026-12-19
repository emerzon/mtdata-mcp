import pytest

from mtdata.core._mcp_tools import _select_output_fields
from mtdata.core.cli.api import _result_has_tool_error


@pytest.mark.parametrize("tool, field", [
    ("data_fetch_candles", "close"), ("data_fetch_ticks", "bid"),
    ("symbols_list", "symbol"), ("market_scan", "rsi"),
    ("data_fetch_candles", "spread_available"), ("data_fetch_ticks", "flags_decoded"),
    ("market_scan", "quote_age_seconds"), ("market_scan", "sma_distance_pct"),
])
@pytest.mark.parametrize("empty", [False, True])
def test_known_and_misspelled_fields_on_empty_and_nonempty_pages(tool, field, empty):
    payload = {"success": True, "data": [] if empty else [{field: 1}]}
    projected = _select_output_fields(payload, f"data.{field}", tool_name=tool)
    assert projected == payload
    typo = _select_output_fields(payload, "data.clsoe", tool_name=tool)
    assert typo["unresolved_output_fields"] == ["data.clsoe"]
    assert typo["success"] is False


def test_empty_group_listing_has_a_separate_row_contract():
    payload = {"success": True, "list_mode": "groups", "data": [], "empty": True}
    projected = _select_output_fields(payload, "data.group,data.symbol_count", tool_name="symbols_list")
    assert projected == {"success": True, "empty": True, "data": []}
    assert _select_output_fields(payload, "data.symbol", tool_name="symbols_list")["success"] is False


def test_empty_candle_projection_respects_declared_indicator_columns():
    payload = {"success": True, "empty": True, "empty_reason": "market_closed_weekend",
               "data": [], "indicator_columns": ["rsi_14"]}
    result = _select_output_fields(payload, "data.rsi_14", tool_name="data_fetch_candles")
    assert result == {"success": True, "empty": True, "empty_reason": "market_closed_weekend", "data": []}
    assert _select_output_fields(payload, "data.rsi_17", tool_name="data_fetch_candles")["success"] is False


@pytest.mark.parametrize("key", ["rows", "data", "details", "quote"])
def test_quote_projection_preserves_each_original_gate(key):
    quotes = [
        {"symbol": "A", "quote_as_of": "2025-01-01T12:00Z", "bid": 1.1,
         "quote_stale": False, "quote_usable_for_live_trading": False},
        {"symbol": "B", "quote_as_of": "2025-01-01T09:00Z", "bid": 2.1,
         "quote_stale": True, "quote_usable_for_live_trading": False},
    ]
    values = quotes if key in {"rows", "data"} else quotes[0]
    assert _select_output_fields({key: values}, f"{key}.bid")[key] == values


def test_partial_failure_survives_row_selection():
    status = {"partial_failure": True, "requested_count": 2, "succeeded_count": 1,
              "failed_count": 1, "failed_items": [{"symbol": "B"}], "missing_symbols": ["B"]}
    data = [{"symbol": "A"}]
    assert _select_output_fields({"data": data, **status}, "data.symbol") == {"data": data, **status}
    complete = _select_output_fields({"data": data, "failed_count": 0}, "data.symbol")
    assert complete == {"data": data}


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("eligible", [True, False])
def test_preview_projection_preserves_cli_exit_status(wrapped, eligible):
    preview = {"preview": {"preview_ok": eligible, "other": 10}}
    payload = {"success": True, "symbol": "EURUSD", **({"idea": preview} if wrapped else preview)}
    projected = _select_output_fields(payload, "symbol")
    assert _result_has_tool_error(projected) is (not eligible)
    assert (projected["idea"] if wrapped else projected)["preview"] == {"preview_ok": eligible}
