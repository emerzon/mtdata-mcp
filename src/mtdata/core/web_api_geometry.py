"""Price levels, positions and orders for the chart."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from ..utils.coercion import coerce_finite_float as _as_float
from ._mcp_tools import shape_public_tool_output
from .tool_calling import call_tool_sync_structured
from .web_api_errors import http_error, require_success


def get_levels_response(
    tool: Any, *, tool_name: str, found_in: Sequence[str], detail: str = "compact", **settings: Any
) -> Dict[str, Any]:
    """Answer like the tool that finds the price levels. If none of the fields ``found_in`` holds any, answer 404."""
    answer = require_success(call_tool_sync_structured(tool, detail=detail, **settings), operation=tool_name)
    if not any(answer.get(name) for name in found_in):
        raise http_error("No price levels found.", code=f"{tool_name}_missing", operation=tool_name)
    return shape_public_tool_output(answer, detail=detail, tool_name=tool_name)


def count_rows(answer: Dict[str, Any]) -> int:
    """The number of all open positions or waiting orders, also of those that are not on this page."""
    return answer.get("total_count", len(answer["items"]))


def _exposure_rows(items: List[Dict[str, Any]], price_field: str) -> List[Dict[str, Any]]:
    """Rows with the price at which a position was opened or an order waits, never with the current price."""
    rows: List[Dict[str, Any]] = []
    for item in items:
        row = {
            "ticket": item["ticket"],
            "type": item.get("order_type") or item.get("side"),
            "volume": _as_float(item.get("volume")),
            "price": _as_float(item.get(price_field)),
            "stop_limit_price": _as_float(item.get("stop_limit_price")) or None,  # 0 for all other order types
            "sl": _as_float(item.get("sl")),
            "tp": _as_float(item.get("tp")),
        }
        rows.append({name: value for name, value in row.items() if value is not None})
    return rows


def get_exposure_response(
    *,
    symbol: str,
    open_tool: Any,
    pending_tool: Any,
) -> Dict[str, Any]:
    from .trading.requests import TradeGetOpenRequest, TradeGetPendingRequest

    answer: Dict[str, Any] = {"success": True, "symbol": symbol}
    for name, tool, request, price_field in (
        ("positions", open_tool, TradeGetOpenRequest(symbol=symbol, limit=500), "entry_price"),
        ("pending", pending_tool, TradeGetPendingRequest(symbol=symbol, limit=500), "trigger_price"),
    ):
        # Beyond the limit, the tools keep the newest rows.
        result = require_success(call_tool_sync_structured(tool, request=request), operation="get_exposure")
        answer[name] = _exposure_rows(result["items"], price_field)
        if count_rows(result) > len(result["items"]):
            answer[f"{name}_total"] = count_rows(result)
    return answer
