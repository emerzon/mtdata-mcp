"""The MCP server: FastMCP with our own reading of what a client sends."""

from __future__ import annotations

import difflib
import inspect
import logging
from typing import Any, Collection, Mapping, Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError

from mtdata.shared.error_envelope import build_error_payload

from ..utils.coercion import parse_bool_like
from ..utils.minimal_output import format_result_minimal
from ._mcp_tools import request_model_of
from .output_serialization import dumps_json

logger = logging.getLogger(__name__)

# What other trading programs call an argument, and former names. A search for similar names finds none of these.
_KNOWN_AS = {
    "sl": ("stop_loss",),
    "tp": ("take_profit",),
    "side": ("order_type", "direction"),
    "direction": ("order_type", "side"),
    "action": ("order_type",),
    "type": ("order_type", "option_type"),
    **dict.fromkeys(("lot", "lots", "size", "quantity", "qty"), ("volume",)),
    **dict.fromkeys(("id", "position", "position_id", "position_ticket", "order_ticket"), ("ticket",)),
    "slippage": ("deviation",),
    "profit_only": ("pnl_filter=profit",),
    "loss_only": ("pnl_filter=loss",),
    **dict.fromkeys(("ticker", "instrument", "pair"), ("symbol", "symbols")),
    **dict.fromkeys(("tf", "interval"), ("timeframe", "timeframes")),
    **dict.fromkeys(("bars", "count"), ("limit", "lookback")),
    "from": ("start",),
    "to": ("end",),
}


class ToolServer(FastMCP):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Refuse names that the tool does not have. The library drops them, and with ``sl`` the stop of an order."""
        tool = self._tool_manager.get_tool(name)
        if tool is not None:
            _refuse_unknown_names(name, arguments, tool.parameters["properties"], request_model_of(inspect.unwrap(tool.fn)))
        return await super().call_tool(name, arguments)


def _refuse_unknown_names(
    tool_name: str, arguments: Mapping[str, Any], known: Collection[str], model: Optional[type[BaseModel]]
) -> None:
    unknown = [name for name in arguments if name not in known]
    if not unknown:
        return
    advice = {name: _advice(name, known, model) for name in unknown}
    named = ", ".join(f"{name} ({text})" if text else name for name, text in advice.items())
    payload = build_error_payload(
        f"Unknown argument{'s' if len(unknown) > 1 else ''}: {named}. The tool did not run.",
        code="invalid_input",
        operation=tool_name,
        remediation="Correct the names and call again.",
    )
    payload["valid_arguments"] = list(known)
    logger.warning("operation=%s request_id=%s refused: %s", tool_name, payload["request_id"], payload["error"])
    raise ToolError(_as_text(payload, as_json=parse_bool_like(arguments.get("json")) is True))


def _advice(name: str, known: Collection[str], model: Optional[type[BaseModel]]) -> str:
    """What to write instead of a name that the tool does not have, if there is a good guess."""
    if model is not None:
        try:
            model.model_validate({name: None})
        except ValidationError as exc:
            # Request models explain the names that they had before.
            for error in exc.errors():
                text = error["msg"].removeprefix("Value error, ")
                if text.startswith(f"{name} was removed"):
                    return text.removeprefix(f"{name} ")
    for meant in _KNOWN_AS.get(name.lower(), ()):
        if meant.partition("=")[0] in known:
            return f"use {meant}"
    similar = difflib.get_close_matches(name.lower(), known, n=2)
    return f"did you mean {' or '.join(similar)}?" if similar else ""


def _as_text(answer: Any, *, as_json: bool) -> str:
    return dumps_json(answer, indent=None, separators=(",", ":")) if as_json else format_result_minimal(answer)
