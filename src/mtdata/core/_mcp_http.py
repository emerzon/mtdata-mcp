"""The MCP server over HTTP: its addresses, and who may ask."""

from __future__ import annotations

import logging
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import StreamableHTTPASGIApp
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..bootstrap.runtime import (
    McpRuntimeSettings,
    came_through_a_proxy,
    easy_to_guess,
    token_matches,
)

_LOGGER = logging.getLogger(__name__)

# Clients that vanish never close their session. The timeout is longer than a weekend, because some clients that come
# back do not connect anew, and longer than a wait for the close of a W1 bar, because it also ends calls that still run.
_SESSION_IDLE_SECONDS = 8 * 24 * 3600


def http_app(server: FastMCP, runtime: McpRuntimeSettings) -> ASGIApp:
    """Build all that the server answers over HTTP."""
    settings = server.settings
    settings.transport_security = TransportSecuritySettings(
        allowed_hosts=list(runtime.allowed_hosts), allowed_origins=list(runtime.allowed_origins),
    )
    if runtime.transport == "sse":
        settings.sse_path, settings.message_path = runtime.path, runtime.message_path
        app = server.sse_app("/")
    else:
        settings.streamable_http_path = runtime.path
        server._session_manager = StreamableHTTPSessionManager(
            server._mcp_server,
            security_settings=settings.transport_security,
            session_idle_timeout=_SESSION_IDLE_SECONDS,
        )
        app = server.streamable_http_app()
        if runtime.path == "/mcp":  # Clients that were set up for earlier versions use the root.
            app.routes.append(Route("/", StreamableHTTPASGIApp(server.session_manager)))
    return _guarded(app, runtime.auth_token)


def _guarded(app: ASGIApp, token: Optional[str]) -> ASGIApp:
    """Let only requests with the token pass, if there is one, and tell the operator how to let a refused address in.

    This is no Starlette middleware, because that fails when a client leaves an event stream.
    """
    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await app(scope, receive, send)
        headers = Headers(scope=scope)
        problem = None
        if token and not _has_token(headers, token):
            problem = "Send the token of MCP_AUTH_TOKEN as Authorization: Bearer <token> or as X-API-Key."
        elif easy_to_guess(token) and came_through_a_proxy(headers):
            problem = "Through a proxy, the server only answers if MCP_AUTH_TOKEN is a secret of at least 24 characters."
        if problem and scope["path"] not in {"/live", "/ready"}:
            refusal = JSONResponse(
                {"error": "Unauthorized", "error_code": "mcp_auth_required", "message": problem},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            return await refusal(scope, receive, send)

        async def answer(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] in _REFUSED_BY:
                header, setting = _REFUSED_BY[message["status"]]
                _LOGGER.warning("Refused a request with %s: %r. %s lets it in.", header, headers.get(header), setting)
            await send(message)

        await app(scope, receive, answer)

    return guarded


# How the MCP library answers requests from addresses that it does not know.
_REFUSED_BY = {421: ("Host", "MCP_ALLOWED_HOSTS"), 403: ("Origin", "MCP_ALLOWED_ORIGINS")}


def _has_token(headers: Headers, token: str) -> bool:
    scheme, _, bearer = headers.get("authorization", "").partition(" ")
    supplied = (headers.get("x-api-key", ""), bearer.strip() if scheme.lower() == "bearer" else "")
    return any(token_matches(text, token) for text in supplied)
