"""An MCP client in this process, connected to the server with all public tools."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import (
    CallToolResult,
    CancelledNotification,
    CancelledNotificationParams,
    ClientNotification,
)

from mtdata.core._mcp_instance import mcp


def session():
    """Open a session, as an async context manager."""
    return create_connected_server_and_client_session(mcp)


def call(name: str, /, **arguments: Any) -> CallToolResult:
    """Call one tool in a session of its own."""
    async def _call() -> CallToolResult:
        async with session() as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(_call())


async def cancel_last_request(client: ClientSession) -> None:
    """Tell the server to stop the call that was started last, as a client does when the user presses stop."""
    await cancel_request(client, client._request_id - 1)


async def cancel_request(client: ClientSession, number: int) -> None:
    await client.send_notification(ClientNotification(CancelledNotification(
        method="notifications/cancelled", params=CancelledNotificationParams(requestId=number),
    )))


def text_of(result: CallToolResult) -> str:
    return "".join(block.text for block in result.content)
