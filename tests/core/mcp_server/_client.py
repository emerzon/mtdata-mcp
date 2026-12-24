"""An MCP client in this process, connected to the server with all public tools."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult

from mtdata.core._mcp_instance import mcp


def call(name: str, **arguments: Any) -> CallToolResult:
    """Call one tool in a session of its own."""
    async def _call() -> CallToolResult:
        async with create_connected_server_and_client_session(mcp) as session:
            return await session.call_tool(name, arguments)

    return asyncio.run(_call())


def text_of(result: CallToolResult) -> str:
    return "".join(block.text for block in result.content)
