"""Main entry point for the MCP server."""

import atexit
import logging
import os
import sys
from contextlib import suppress
from typing import Any, TextIO

import anyio
from mcp.server.stdio import stdio_server

from ..bootstrap.env import find_env_file, get_csv_env
from ..bootstrap.runtime import (
    McpRuntimeSettings,
    TransportLiteral,
    crowd_warning,
    easy_to_guess,
    load_mcp_runtime_settings,
    server_loop,
    start_log,
)
from ..bootstrap.settings import load_environment
from ..bootstrap.tools import bootstrap_tools
from ..shared.constants import SERVICE_NAME
from ..shared.feature_flags import (
    MARKET_DEPTH_FETCH_ENV,
    MARKET_DEPTH_FETCH_FEATURE,
    feature_enabled,
)
from ..shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category
from ..utils.mt5 import mt5_connection
from ._mcp_instance import mcp
from ._mcp_tools import TOOLS_LEFT_OUT, TOOLS_SETTING
from .mt5_gateway import mt5_connection_error

logger = logging.getLogger(__name__)


def _mcp_readiness_payload() -> tuple[dict[str, Any], int]:
    """Return MCP readiness without invoking a user-facing tool."""
    connection_error = mt5_connection_error(needs_broker=True, may_start_terminal=False)
    if connection_error is None:
        return (
            {
                "service": "mtdata-mcp",
                "status": "ok",
                "ready": True,
                "components": {"mt5_connection": {"status": "ok"}},
            },
            200,
        )
    return (
        {
            "service": "mtdata-mcp",
            "status": "degraded",
            "ready": False,
            "components": {
                "mt5_connection": {
                    "status": "error",
                    "error_code": connection_error["error_code"],
                }
            },
        },
        503,
    )


@mcp.custom_route("/live", methods=["GET"], include_in_schema=False)
async def _mcp_live(_request: Any):
    """Report whether the MCP HTTP process can serve requests."""
    from starlette.responses import JSONResponse

    return JSONResponse({"service": "mtdata-mcp", "status": "ok"})


@mcp.custom_route("/ready", methods=["GET"], include_in_schema=False)
async def _mcp_ready(_request: Any):
    """Report whether the MCP process reaches a terminal that runs and has its broker."""
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse

    payload, status_code = await run_in_threadpool(_mcp_readiness_payload)
    return JSONResponse(payload, status_code=status_code)


def _offer_tools() -> None:
    """Offer the tools and categories that MTDATA_MCP_TOOLS names, by default all, and none that is switched off.

    A shorter list leaves an assistant more room for the conversation. It is no protection: the registry of mtdata
    keeps all tools, and tools_list says which ones are left out.
    """
    names = {tool.name for tool in mcp._tool_manager.list_tools()}
    wanted = {word.lower() for word in get_csv_env(TOOLS_SETTING, ("all",))}
    if unknown := wanted - names - {"all", *TOOL_CATEGORY_IDS}:
        raise ValueError(
            f"{TOOLS_SETTING} names no tool or category: {', '.join(sorted(unknown))}. "
            f"Categories are: {', '.join(TOOL_CATEGORY_IDS)}."
        )
    for name in names:
        if name == "market_depth_fetch" and not feature_enabled(MARKET_DEPTH_FETCH_FEATURE):
            TOOLS_LEFT_OUT[name] = MARKET_DEPTH_FETCH_ENV
        elif not {"all", name, tool_catalog_category(name)} & wanted and name != "tools_list":
            TOOLS_LEFT_OUT[name] = TOOLS_SETTING
        else:
            continue
        mcp.remove_tool(name)
    logger.info("Tools offered: %d of %d", len(names) - len(TOOLS_LEFT_OUT), len(names))


def _serve_http(runtime: McpRuntimeSettings) -> None:
    import uvicorn

    from ._mcp_http import http_app

    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(runtime.host, runtime.host)  # Nobody can connect to a wildcard.
    address = f"http://{f'[{host}]' if ':' in host else host}:{runtime.port}"
    logger.info("Address for clients: %s%s", address, runtime.path)
    logger.info("Address for monitors: %s/live and %s/ready", address, address)
    logger.info("Accepted host names: %s. MCP_ALLOWED_HOSTS adds others.", ", ".join(runtime.allowed_hosts))
    if easy_to_guess(runtime.auth_token):
        logger.warning(
            "MCP_AUTH_TOKEN is missing or easy to guess. Every program on this computer, and everybody whom a proxy "
            "lets in, can use all tools, also for live orders."
        )
    if warning := crowd_warning(runtime.host):
        logger.warning(warning)
    try:
        uvicorn.run(
            http_app(mcp, runtime), host=runtime.host, port=runtime.port, log_level=runtime.log_level.lower(),
            loop=server_loop(),
        )
    except SystemExit:
        logger.error(
            "The server could not start. If port %s is in use, for example by mtdata-webapi, set FASTMCP_PORT to "
            "another one.", runtime.port,
        )
        raise


def _take_protocol_streams() -> tuple[TextIO, TextIO]:
    """Keep standard input and output for the protocol alone.

    What libraries and new processes print goes to standard error from now on, because clients take every line
    of the output for a message. New processes get an empty input: on Windows they would hang at their start
    for as long as this program waits for input on a pipe that they have inherited.
    """
    streams = open(os.dup(0), encoding="utf-8", errors="replace"), open(os.dup(1), "w", encoding="utf-8")
    with open(os.devnull, "r+") as nothing:
        os.dup2(nothing.fileno(), 0)
        os.dup2(2 if sys.stderr else nothing.fileno(), 1)
    sys.stdout = sys.stderr
    return streams


async def _serve_stdio(requests: TextIO, answers: TextIO) -> None:
    """Like ``mcp.run_stdio_async``, which only knows the standard streams."""
    async with stdio_server(anyio.wrap_file(requests), anyio.wrap_file(answers)) as streams:
        await mcp._mcp_server.run(*streams, mcp._mcp_server.create_initialization_options())


@atexit.register
def _disconnect_mt5():
    mt5_connection.disconnect()


def _warm_windows_joblib_cpu_cache() -> None:
    """Tell joblib the number of cores before MCP tools enter worker threads.

    By itself it starts a PowerShell to find out, which took 5 s here. psutil knows the same number at once.
    """
    if os.name != "nt":
        return

    try:
        import joblib
        import psutil

        with suppress(ImportError):  # A later joblib may keep it elsewhere, and then looks for itself as before.
            from joblib.externals.loky.backend import context

            context.physical_cores_cache = psutil.cpu_count(logical=False)
        joblib.cpu_count(only_physical_cores=True)
    except Exception:
        logger.warning("Could not warm joblib CPU topology cache.", exc_info=True)


def main(transport: TransportLiteral = "streamable-http") -> None:
    """Run the MCP server until it is stopped."""
    try:
        load_environment()
        runtime = load_mcp_runtime_settings(transport)
    except ValueError as exc:
        raise SystemExit(f"{SERVICE_NAME} cannot start. {exc}") from None
    protocol = _take_protocol_streams() if transport == "stdio" else None
    start_log(runtime.log_level)
    logger.info("Starting %s with transport %s", SERVICE_NAME, transport)
    logger.info("Settings file: %s", find_env_file() or "none found, only process variables count")
    # sklearn asks joblib for the physical CPU count before every first
    # KMeans fit. On Windows, resolving that count from an asyncio worker can
    # leave joblib waiting indefinitely on its PowerShell topology probe.
    _warm_windows_joblib_cpu_cache()
    bootstrap_tools()
    try:
        _offer_tools()
    except ValueError as exc:
        raise SystemExit(f"{SERVICE_NAME} cannot start. {exc}") from None
    if protocol is not None:
        anyio.run(_serve_stdio, *protocol)
    else:
        _serve_http(runtime)


def main_stdio():
    """Entry point for stdio mode (forced)"""
    main(transport="stdio")


def main_sse():
    """Entry point for SSE mode (forced)"""
    main(transport="sse")


def main_streamable_http():
    """Entry point for streamable HTTP mode (forced)."""
    main(transport="streamable-http")


if __name__ == "__main__":
    main()
