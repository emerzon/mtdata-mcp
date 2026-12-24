"""An MCP client that reaches the server over HTTP, in this process and without a socket."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

import anyio
import httpx
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from mtdata.bootstrap.runtime import McpRuntimeSettings
from mtdata.core._mcp_http import http_app
from mtdata.core._mcp_instance import mcp


class _Answer(httpx.AsyncByteStream):
    def __init__(self, server: asyncio.Task, incoming: asyncio.Queue, outgoing: asyncio.Queue) -> None:
        self._server, self._incoming, self._outgoing = server, incoming, outgoing

    async def __aiter__(self) -> AsyncIterator[bytes]:
        more = True
        while more and (message := await self._outgoing.get()):
            yield message.get("body", b"")
            more = message.get("more_body", False)

    async def aclose(self) -> None:
        """Leave, and fail if the server does not take that well."""
        self._incoming.put_nowait({"type": "http.disconnect"})
        with anyio.CancelScope(shield=True):
            await asyncio.wait_for(self._server, 10)


class InProcess(httpx.AsyncBaseTransport):
    """Hands requests to an ASGI app. The one of httpx waits for the end of an answer, which event streams do not have."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": await request.aread()})
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": request.method, "root_path": "",
            "scheme": request.url.scheme, "path": request.url.path, "query_string": request.url.query,
            "headers": [(name.lower(), value) for name, value in request.headers.raw], "client": ("127.0.0.1", 50000),
        }
        server = asyncio.create_task(self._app(scope, incoming.get, outgoing.put))
        server.add_done_callback(lambda _: outgoing.put_nowait({}))
        start = await outgoing.get() or await server
        return httpx.Response(start["status"], headers=start["headers"], stream=_Answer(server, incoming, outgoing))


@asynccontextmanager
async def running(app: Any) -> AsyncIterator[None]:
    """Start and stop the app as uvicorn does."""
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    incoming.put_nowait({"type": "lifespan.startup"})
    server = asyncio.create_task(app({"type": "lifespan", "asgi": {"version": "3.0"}}, incoming.get, outgoing.put))
    assert (await outgoing.get())["type"] == "lifespan.startup.complete"
    yield
    incoming.put_nowait({"type": "lifespan.shutdown"})
    await server


@asynccontextmanager
async def http_session(
    app: Any, transport: str, path: str, token: Optional[str] = None, *, says_goodbye: bool = True,
) -> AsyncIterator[ClientSession]:
    """Connect a client that does not follow redirects, as some do not for the requests that carry messages."""
    def new_client(**options: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=InProcess(app), **options)

    url, headers = f"http://127.0.0.1:8000{path}", {"Authorization": f"Bearer {token}"} if token else {}
    connection = (
        sse_client(url, headers, httpx_client_factory=new_client) if transport == "sse"
        else streamable_http_client(url, http_client=new_client(headers=headers), terminate_on_close=says_goodbye)
    )
    async with connection as (read, write, *_), ClientSession(read, write) as client:
        await client.initialize()
        yield client


def call_over_http(runtime: McpRuntimeSettings, path: str, name: str, /, **arguments: Any) -> CallToolResult:
    """Start the server, connect to the path, and call one tool."""
    async def _call() -> CallToolResult:
        app = http_app(mcp, runtime)
        async with running(app), http_session(app, runtime.transport, path, runtime.auth_token) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(asyncio.wait_for(_call(), 30))
