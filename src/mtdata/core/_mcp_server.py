"""The MCP server: FastMCP with our own reading of what a client sends."""

from __future__ import annotations

import difflib
import inspect
from collections import deque
from types import UnionType
from typing import (
    Annotated,
    Any,
    Collection,
    Mapping,
    Optional,
    Union,
    get_args,
    get_origin,
)

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.lowlevel.server import request_ctx
from mcp.server.session import ServerSession
from mcp.shared.session import RequestResponder
from mcp.types import CallToolResult
from pydantic import BaseModel, ValidationError

from ..utils.coercion import parse_bool_like
from ._mcp_tools import TOOLS_LEFT_OUT, mcp_result, refusal, request_model_of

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
    "ticket": ("position_ticket",),  # trade_history finds all deals of the ticket from trade_get_open with it.
    **dict.fromkeys(("risk_pct", "desired_risk_pct"), ('sizing={"risk_pct": ...}', "risk_pct")),
    "slippage": ("deviation",),
    "profit_only": ("pnl_filter=profit",),
    "loss_only": ("pnl_filter=loss",),
    **dict.fromkeys(("ticker", "instrument", "pair"), ("symbol", "symbols")),
    **dict.fromkeys(("tf", "interval"), ("timeframe", "timeframes")),
    "bars": ("lookback", "window_bars", "limit"),
    "count": ("limit", "lookback", "window_bars"),
    "fetch_limit": ("lookback",),
    "from": ("start",),
    **dict.fromkeys(("to", "until"), ("end", "as_of")),
    # The same thing has two names in our own tools.
    "as_of": ("end",),
    "end": ("as_of",),
    "lookback": ("window_bars",),
    "window_bars": ("lookback",),
    "entry": ("price",),
    "price": ("entry",),
    "query": ("search", "search_term"),
}


def _answer_every_call_once() -> None:
    """Keep the server running when a cancellation crosses the answer to the same call.

    The MCP library up to version 1.30.0 fails then, and over stdio the whole program ends (python-sdk issue 2416).
    Its next version makes the same two checks.
    """
    respond, cancel = RequestResponder.respond, RequestResponder.cancel

    async def respond_once(self: RequestResponder, response: Any) -> None:
        if not self.cancelled:
            await respond(self, response)

    async def cancel_once(self: RequestResponder) -> None:
        if self._entered and not self._completed:  # One that has not begun yet ends in call_tool.
            await cancel(self)

    RequestResponder.respond, RequestResponder.cancel = respond_once, cancel_once


class _CallsInFlight(dict):
    """The calls of a session by their number, and the numbers of its latest cancellations.

    The library drops a cancellation that it reads before its call, or before the call has begun. Over HTTP both are
    requests of their own, and after a pause the server reads them at once.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cancelled: deque[Any] = deque(maxlen=100)

    def __contains__(self, number: object) -> bool:  # The library asks this for cancellations only.
        self.cancelled.append(number)
        return super().__contains__(number)


def _note_every_cancellation() -> None:
    begin = ServerSession.__init__

    def begin_with_notes(self: ServerSession, *args: Any, **kwargs: Any) -> None:
        begin(self, *args, **kwargs)
        self._in_flight = _CallsInFlight()

    ServerSession.__init__ = begin_with_notes


def _was_cancelled() -> bool:
    """Whether the client has cancelled this call already, although it begins only now."""
    call = request_ctx.get(None)
    if call is None or call.request_id not in (cancelled := call.session._in_flight.cancelled):
        return False
    cancelled.remove(call.request_id)  # Some clients use a number again.
    return True


_answer_every_call_once()
_note_every_cancellation()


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
                raise ValueError(unknown_names(unknown, known, model))
            fields = tool.fn_metadata.arg_model.model_fields
            refuse_flags_as_numbers({field.alias or key: field.annotation for key, field in fields.items()}, given)
            # A request model checks its fields itself, and accepts more spellings than their types, such as side=long.
            if model is None:
                given = checked_values(tool.fn_metadata.arg_model, given)
        except ValueError as exc:
            as_json = parse_bool_like(arguments.get("json")) is True
            return mcp_result({**refusal(exc, operation=name), **details}, as_json=as_json)
        if _was_cancelled():
            raise ToolError("The client cancelled the call before it began. Nothing was done.")
        return await tool.fn(**given)


def refuse_flags_as_numbers(annotations: Mapping[str, Any], given: Mapping[str, Any]) -> None:
    """Refuse true and false where a number belongs. Python and pydantic count with them as 1 and 0."""
    wrong = [name for name, value in given.items() if isinstance(value, bool) and _takes_numbers(annotations.get(name))]
    if wrong:
        raise ValueError(f"{', '.join(wrong)}: expected a number, not a boolean.")


def _takes_numbers(annotation: Any) -> bool:
    kinds = _kinds(annotation)
    return not kinds.isdisjoint((int, float)) and bool not in kinds


def _kinds(annotation: Any) -> set[Any]:
    """All types that an annotation allows."""
    if get_origin(annotation) is Annotated:
        return _kinds(get_args(annotation)[0])
    if get_origin(annotation) in (Union, UnionType):
        return set().union(*map(_kinds, get_args(annotation)))
    return {annotation}


def checked_values(declared: type[BaseModel], given: Mapping[str, Any]) -> dict[str, Any]:
    """Check values against the parameters of a tool that has no request model, and convert them."""
    checked = declared.model_validate(given)
    names = {key: field.alias or key for key, field in declared.model_fields.items()}
    # Of an object, pydantic drops the keys that it does not know. The tool reads or refuses them.
    return {
        name: given[name] if isinstance(given[name], dict) else getattr(checked, key)
        for key, name in names.items() if name in given
    }


def unknown_names(unknown: Collection[str], known: Collection[str], model: Optional[type[BaseModel]]) -> str:
    """Say which names a tool does not have, and what was probably meant."""
    advice = {name: advice_on_name(name, known, model) for name in unknown}
    named = ", ".join(f"{name} ({text})" if text else name for name, text in advice.items())
    return f"Unknown argument{'s' if len(advice) > 1 else ''}: {named}."


def advice_on_name(name: str, known: Collection[str], model: Optional[type[BaseModel]]) -> str:
    """What to write instead of a name that the tool does not have, if there is a good guess."""
    if model is not None:
        try:
            model.model_validate({name: None})
        except ValidationError as exc:
            # Request models explain the names that they had before.
            for error in exc.errors():
                text = error["msg"].removeprefix("Value error, ")
                if text.startswith(f"{name} "):
                    return text.removeprefix(f"{name} ")
    for meant in _KNOWN_AS.get(name.lower(), ()):
        if meant.partition("=")[0] in known:
            return f"use {meant}"
    similar = difflib.get_close_matches(name.lower(), known, n=2)
    return f"did you mean {' or '.join(similar)}?" if similar else ""
