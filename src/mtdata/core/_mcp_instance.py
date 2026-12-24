"""Leaf module that owns the FastMCP singleton."""

from __future__ import annotations

from mcp.server.fastmcp.server import Settings

from ..shared.constants import SERVICE_NAME
from ._mcp_server import ToolServer
from ._mcp_tools import install_tool_registry

# The supported MCP release leaves the generic lifespan annotation as a
# forward reference until Pydantic rebuilds the settings model.  Rebuild it
# before FastMCP creates Settings so warning-strict startup remains clean.
Settings.model_rebuild()
# The library would read the .env of the working folder as well, and stop with a traceback if it cannot.
Settings.model_config["env_file"] = None
mcp = ToolServer(SERVICE_NAME)
install_tool_registry(mcp)
