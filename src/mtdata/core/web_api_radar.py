"""Routes for the watchlist of the Web UI: radar, account and news."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ._mcp_tools import shape_public_tool_output
from .radar import MarketRadarRequest, run_market_radar
from .tool_calling import call_tool_sync_structured
from .web_api_errors import error_for_exception, require_success


def get_radar_response(
    *,
    symbols: Optional[str],
    timeframe: str,
    rank_by: str,
    limit: int,
) -> Dict[str, Any]:
    request = MarketRadarRequest(
        symbols=(symbols or "").strip() or None, timeframe=timeframe, rank_by=rank_by, limit=limit
    )
    result = run_market_radar(request)
    if not result.get("rows"):
        require_success(result, operation="get_radar")
    return shape_public_tool_output(
        result,
        detail="compact",
        tool_name="market_radar",
    )


def get_news_response(*, symbol: Optional[str]) -> Dict[str, Any]:
    """The rows of the news tool as one list in its order: about the symbol, then the next events, then the rest."""
    from .news import news

    result = require_success(call_tool_sync_structured(news, symbol=symbol), operation="news")
    answer = shape_public_tool_output(result, tool_name="news")
    rows = [{"bucket": bucket, **row} for bucket in answer.pop("row_keys", ()) for row in answer.pop(bucket)]
    # This route has one page. What the tool says about its pages would lead nowhere.
    for name in ("row_key", "returned", "limit_scope", "compact_global_limit", "pagination", "bucket_truncation"):
        answer.pop(name, None)
    return {**answer, "items": rows}


def get_session_strip_response(*, symbol: Optional[str]) -> Dict[str, Any]:
    """Sum up the account and the market of the symbol. A section that fails gives its reason and stops no other."""
    from .market_status import market_status
    from .trading.account import trade_account_info
    from .trading.positions import trade_get_open
    from .trading.requests import TradeGetOpenRequest

    answer: Dict[str, Any] = {"success": True}
    failed: Dict[str, str] = {}

    def read(section: str, tool: Any, **arguments: Any) -> Dict[str, Any]:
        try:
            return require_success(call_tool_sync_structured(tool, **arguments), operation="get_session_strip")
        except Exception as exc:
            failed[section] = error_for_exception(exc, operation="get_session_strip").detail["error"]
            return {}

    def pick(full: Dict[str, Any], *names: str) -> Dict[str, Any]:
        return {name: full[name] for name in names if full.get(name) not in (None, "")}

    if account := read("account", trade_account_info):
        answer["account"] = pick(account, "server", "company", "equity", "balance", "currency", "is_demo")
    if positions := read("exposure", trade_get_open, request=TradeGetOpenRequest(limit=1)):
        answer["exposure_count"] = positions["pagination"]["total"]
    if symbol and (market := read("market_status", market_status, symbol=symbol)):
        answer["market_status"] = pick(market, "status", "can_open_new_positions", "reason")
    if failed:
        answer.update(partial_failure=True, failed_sections=failed)
    return answer
