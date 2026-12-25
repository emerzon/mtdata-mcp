"""Tool discovery catalog."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Dict, Literal, Optional

from pydantic import Field

from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import build_pagination_meta

from ..shared.request_context import called_by_mcp_client
from ..shared.schema import DetailLiteral
from ..shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category
from ..utils.coercion import exact_integer
from ._mcp_instance import mcp
from ._mcp_tools import (
    TOOLS_LEFT_OUT,
    TOOLS_SETTING,
    registered_tool_catalog_entry,
)
from .detail_levels import meant_detail
from .tool_search import find_tools

logger = logging.getLogger(__name__)

ToolCategory = Literal[*TOOL_CATEGORY_IDS]

_BEST_MATCHES = 10
_WHOLE_SCHEMAS = 5  # One has up to 16,000 characters.
_ABOUT_THE_SWITCH = ("enabled", "enable_env", "status", "why_disabled", "recommended_alternative")


@mcp.tool()
def tools_list(
    category: Optional[ToolCategory] = None,
    search: Annotated[Optional[str], Field(
        description="What the tool should do, in plain words such as cancel order, or the name of a tool.",
    )] = None,
    limit: Annotated[Optional[int], Field(
        ge=1,
        description=(
            "Most tools of one page. By default the 10 best for a search, 5 with detail=full, and otherwise all."
        ),
    )] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
    include_related: bool = False,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """List all tools by category, or find those that fit a question, best first.

    detail=standard names their parameters, and detail=full has the input schema of each, 5 per page.
    """

    def _run() -> Dict[str, Any]:
        try:
            first = exact_integer(offset)
        except (TypeError, ValueError):
            first = -1
        if first < 0:
            return {"error": "offset must be a non-negative integer."}
        try:
            size = None if limit is None else exact_integer(limit)
        except (TypeError, ValueError):
            size = 0
        if size is not None and size < 1:
            return {"error": "limit must be a positive integer."}
        if category and category not in TOOL_CATEGORY_IDS:
            return {
                "success": False,
                "error": f"Unknown category '{category}'. Valid categories: {', '.join(sorted(TOOL_CATEGORY_IDS))}.",
                "error_code": "invalid_category",
                "operation": "tools_list",
                "valid_categories": sorted(TOOL_CATEGORY_IDS),
            }
        detail_mode = meant_detail("tools_list", detail)
        question = (search or "").strip()
        found = find_tools(category=category or "", search=question)
        switched_off = [name for name in found if registered_tool_catalog_entry(name).get("enabled") is False]
        usable = [name for name in found if name not in switched_off]

        whole = detail_mode == "full"
        size = size or (_WHOLE_SCHEMAS if whole else _BEST_MATCHES if question else max(len(usable), 1))
        if whole and called_by_mcp_client():  # A whole page must fit into the memory of an assistant.
            size = min(size, _WHOLE_SCHEMAS)
        page = usable[first : first + size]
        out: Dict[str, Any] = {
            "success": True,
            "tools": [_row(name, detail_mode, include_related) for name in page],
            "row_key": "tools",
            "count": len(page),
            "pagination": build_pagination_meta(total=len(usable), returned=len(page), offset=first, limit=size),
        }
        if question and not found:
            out["note"] = "No tool fits this search. Use other words, or call tools_list without it to see all tools."
        if any(TOOLS_LEFT_OUT.get(name) == TOOLS_SETTING for name in page):
            out["note"] = f"This server does not offer the tools with offered=false. {TOOLS_SETTING} adds them."
        if category or question or detail_mode != "compact":
            out["filters"] = {"category": category, "search": question or None}
        if detail_mode != "compact":
            out["detail"] = detail_mode
            out["categories"] = {}
            for name in usable:
                out["categories"].setdefault(tool_catalog_category(name), []).append(name)
        if switched_off:
            out["gated_count"] = len(switched_off)
            if category or question or detail_mode != "compact":
                out["gated_tools"] = [_switched_off_row(name, detail_mode, include_related) for name in switched_off]
        out["catalog_source"] = "rebuilt"
        return out

    return run_logged_operation(
        logger,
        operation="tools_list",
        category=category,
        search=search,
        limit=limit,
        offset=offset,
        include_related=include_related,
        detail=detail,
        func=_run,
    )


def _row(name: str, detail: str, include_related: bool) -> Dict[str, Any]:
    row = registered_tool_catalog_entry(name, detail=detail)
    if not include_related:
        row.pop("related_tools", None)
    if detail == "compact":
        for key in _ABOUT_THE_SWITCH:
            row.pop(key, None)
    if TOOLS_SETTING in TOOLS_LEFT_OUT.values():
        row["offered"] = name not in TOOLS_LEFT_OUT
    return row


def _switched_off_row(name: str, detail: str, include_related: bool) -> Dict[str, Any]:
    row = registered_tool_catalog_entry(name, detail=detail)
    if not include_related:
        row.pop("related_tools", None)
    if detail == "full":
        return row
    return {key: row[key] for key in (*_ABOUT_THE_SWITCH, "name", "category", "related_tools") if key in row}
