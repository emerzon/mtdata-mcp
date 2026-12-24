"""The MCP server: FastMCP with our own reading of what a client sends."""

from __future__ import annotations

import difflib
import inspect
from typing import Any, Collection, Mapping, Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic import BaseModel, ValidationError

from ..utils.coercion import parse_bool_like
from ._mcp_tools import TOOLS_LEFT_OUT, answer_text, refusal, request_model_of
from .tool_texts import as_arguments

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
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        """Hand a tool what the client sent, and nothing else.

        The library would drop names that the tool does not have, and with ``sl`` the stop of an order. It would also
        pass on the defaults of omitted arguments, so that a tool could not tell what was given.
        """
        tool = self._tool_manager.get_tool(name)
        if tool is None:
            raise ToolError(
                f"This server does not offer {name}. The setting {TOOLS_LEFT_OUT[name]} adds it."
                if name in TOOLS_LEFT_OUT else f"Unknown tool: {name}"
            )
        known = tool.parameters["properties"]
        model = request_model_of(inspect.unwrap(tool.fn))
        given = tool.fn_metadata.pre_parse_json(arguments)
        details = {}
        try:
            if unknown := [key for key in given if key not in known]:
                details["valid_arguments"] = list(known)
                raise ValueError(_unknown_names(unknown, known, model))
            # A request model checks its fields itself, and accepts more spellings than their types, such as side=long.
            if model is None:
                given = _checked_values(tool.fn_metadata.arg_model, given)
        except ValueError as exc:
            as_json = parse_bool_like(arguments.get("json")) is True
            text = answer_text({**refusal(exc, operation=name), **details}, as_json=as_json)
            raise ToolError(as_arguments(text)) from None
        return await tool.fn(**given)


def _checked_values(declared: type[BaseModel], given: Mapping[str, Any]) -> dict[str, Any]:
    """Check values against the parameters of a tool that has no request model, and convert them."""
    checked = declared.model_validate(given)
    names = {key: field.alias or key for key, field in declared.model_fields.items()}
    # Of an object, pydantic drops the keys that it does not know. The tool reads or refuses them.
    return {
        name: given[name] if isinstance(given[name], dict) else getattr(checked, key)
        for key, name in names.items() if name in given
    }


def _unknown_names(unknown: Collection[str], known: Collection[str], model: Optional[type[BaseModel]]) -> str:
    advice = {name: _advice(name, known, model) for name in unknown}
    named = ", ".join(f"{name} ({text})" if text else name for name, text in advice.items())
    return f"Unknown argument{'s' if len(advice) > 1 else ''}: {named}."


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
