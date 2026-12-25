from __future__ import annotations

import asyncio
import hmac
import logging
import os
import platform
import sys
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Literal, Mapping, Optional
from urllib.parse import urlsplit

from .env import get_bool_env, get_csv_env, get_int_env

TransportLiteral = Literal["stdio", "sse", "streamable-http"]

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _python_that_keeps_listening() -> Optional[str]:
    """Name the version to which this Python must be updated because of CPython issue 93821.

    Without the update, the usual event loop on Windows closes its listening socket when a client drops a connection that
    the server has not accepted yet. The process goes on, but refuses every new connection.
    """
    version = sys.version_info[:3]
    corrected = (3, 14, 11) if version < (3, 15) else (3, 15, 3)
    return ".".join(map(str, corrected)) if sys.platform == "win32" and version < corrected else None


def start_log(level: str = "INFO") -> None:
    """Write a line with a time for each event. This replaces the handler of the MCP library, which breaks long lines."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)


def server_loop() -> str:
    """Name an event loop for uvicorn that keeps listening."""
    return "asyncio:SelectorEventLoop" if _python_that_keeps_listening() else "auto"


def server_loop_warning(loop: asyncio.AbstractEventLoop) -> Optional[str]:
    """Say so if a server uses the loop with the fault, because somebody has started it with the uvicorn command."""
    update = _python_that_keeps_listening()
    if update is None or isinstance(loop, asyncio.SelectorEventLoop):
        return None
    return (
        f"With Python {platform.python_version()} on Windows, this server can stop taking connections for good after a client "
        "has dropped one. Start it with mtdata-webapi, add --loop asyncio:SelectorEventLoop to the uvicorn command, or "
        f"update Python to {update}."
    )


def crowd_warning(host: str) -> Optional[str]:
    """Say so if others can end a server that listens to the network, which stops with the loop of ``server_loop``.

    That loop takes 512 to 2,048 connections, depending on who has built Python, and the next one ends the program.
    """
    update = _python_that_keeps_listening()
    if update is None or is_loopback_host(host):
        return None
    return f"Everybody in the network can end this server with many open connections. Update Python to {update}."


def is_loopback_host(value: Optional[str]) -> bool:
    host = str(value or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _require_explicit_remote_bind(host: str, *, allow_remote: bool, host_env: str, allow_remote_env: str) -> str:
    normalized = str(host or "").strip() or "127.0.0.1"
    if is_loopback_host(normalized) or allow_remote:
        return normalized
    raise ValueError(
        f"{host_env}={normalized!r} is a non-loopback bind and requires "
        f"{allow_remote_env}=1. For local-only startup, set "
        f"{host_env}=127.0.0.1."
    )


def easy_to_guess(token: Optional[str]) -> bool:
    """Tell whether there is no token, a short one, or an example from the documentation."""
    return not token or len(token) < 24 or token.startswith("replace-with-")


def came_through_a_proxy(headers: Mapping[str, str]) -> bool:
    """Whether a proxy has passed the request on, so that it can come from anywhere. Not every proxy says so."""
    return any(headers.get(name) for name in ("x-forwarded-for", "forwarded", "x-real-ip"))


def _token_from_env(name: str, *, host: str) -> Optional[str]:
    token = str(os.getenv(name) or "").strip()
    if not token.isascii():
        raise ValueError(
            f"{name} may only have ASCII letters, digits and signs. HTTP headers do not carry others reliably."
        )
    if easy_to_guess(token) and not is_loopback_host(host):
        raise ValueError(
            f"{name} must be a secret of at least 24 characters, because other computers can connect to {host}. "
            'Create one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    return token or None


def token_matches(supplied: str, expected: str) -> bool:
    """Compare in constant time. hmac refuses text beyond ASCII, which a wrong token may have."""
    return hmac.compare_digest(supplied.encode(), expected.encode())


def _validate_cors_origins(origins: tuple[str, ...]) -> tuple[str, ...]:
    if any(str(origin).strip() == "*" for origin in origins):
        raise ValueError(
            "CORS_ORIGINS cannot include '*' while credentialed requests are enabled; specify explicit origins."
        )
    return origins


@dataclass(frozen=True)
class McpRuntimeSettings:
    transport: TransportLiteral
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000
    path: str = "/mcp"  # The address that a client is given, after host and port.
    message_path: str = "/message/"  # Only for SSE. The server tells it to the client.
    auth_token: Optional[str] = None
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()


@dataclass(frozen=True)
class WebApiRuntimeSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:5173", "http://localhost:5173")
    webui_directory: str = "webui/dist"
    auth_token: Optional[str] = None
    allow_remote: bool = False


def _path_from_env(name: str, default: str) -> str:
    """Read a path, which may be written without the slash at its start or with one at its end."""
    return "/" + (os.getenv(name, "").strip() or default).strip("/")


def load_mcp_runtime_settings(transport: TransportLiteral = "streamable-http") -> McpRuntimeSettings:
    log_level = os.getenv("FASTMCP_LOG_LEVEL", "").strip().upper() or "INFO"
    if log_level not in _LOG_LEVELS:
        raise ValueError(f"Invalid FASTMCP_LOG_LEVEL={log_level!r}. Accepted values are: {', '.join(_LOG_LEVELS)}.")
    if transport == "stdio":  # Nobody connects to it, so wrong settings for HTTP do not stop it.
        return McpRuntimeSettings(transport, log_level)
    host = _require_explicit_remote_bind(
        os.getenv("FASTMCP_HOST", ""),
        allow_remote=get_bool_env("FASTMCP_ALLOW_REMOTE", False),
        host_env="FASTMCP_HOST",
        allow_remote_env="FASTMCP_ALLOW_REMOTE",
    )
    names = ["127.0.0.1", "localhost", "[::1]"]
    allowed_hosts = get_csv_env("MCP_ALLOWED_HOSTS", ())
    # The name of a proxy on this computer lets others in as well.
    elsewhere = [name for name in allowed_hosts if not is_loopback_host(urlsplit(f"//{name}").hostname)]
    auth_token = _token_from_env("MCP_AUTH_TOKEN", host=elsewhere[0].removesuffix(":*") if elsewhere else host)
    if host not in {"0.0.0.0", "::"}:
        names.append(f"[{host}]" if ":" in host else host)
    elif not allowed_hosts:
        raise ValueError(
            f"MCP_ALLOWED_HOSTS must name the hosts or IP addresses that clients use, because FASTMCP_HOST={host} "
            "does not tell them."
        )
    prefix = _path_from_env("FASTMCP_MOUNT_PATH", "/").rstrip("/")
    sse = transport == "sse"
    return McpRuntimeSettings(
        transport,
        log_level,
        host=host,
        port=get_int_env("FASTMCP_PORT", 8000),
        path=prefix + _path_from_env("FASTMCP_SSE_PATH", "/sse") if sse else prefix or "/mcp",
        message_path=(prefix + _path_from_env("FASTMCP_MESSAGE_PATH", "/message")).rstrip("/") + "/",
        auth_token=auth_token,
        allowed_hosts=_with_any_port(*(f"{name}:*" for name in names), *allowed_hosts),
        allowed_origins=_with_any_port(
            *(f"{scheme}://{name}:*" for name in names for scheme in ("http", "https")),
            *get_csv_env("MCP_ALLOWED_ORIGINS", ()),
        ),
    )


def _with_any_port(*names: str) -> tuple[str, ...]:
    """Let ``name:*`` stand for the name without a port as well. Clients leave out the usual ports, 80 and 443."""
    return tuple(dict.fromkeys([*names, *(name.removesuffix(":*") for name in names)]))


def load_web_api_runtime_settings() -> WebApiRuntimeSettings:
    allow_remote = get_bool_env("WEBAPI_ALLOW_REMOTE", False)
    host = _require_explicit_remote_bind(
        (os.getenv("WEBAPI_HOST", "127.0.0.1").strip() or "127.0.0.1"),
        allow_remote=allow_remote,
        host_env="WEBAPI_HOST",
        allow_remote_env="WEBAPI_ALLOW_REMOTE",
    )
    auth_token = _token_from_env("WEBAPI_AUTH_TOKEN", host=host)
    cors_origins = _validate_cors_origins(
        get_csv_env(
            "CORS_ORIGINS",
            ("http://127.0.0.1:5173", "http://localhost:5173"),
        )
    )
    return WebApiRuntimeSettings(
        host=host,
        port=get_int_env("WEBAPI_PORT", 8000),
        cors_origins=cors_origins,
        webui_directory=(os.getenv("WEBUI_DIST_DIR", "webui/dist").strip() or "webui/dist"),
        auth_token=auth_token,
        allow_remote=allow_remote,
    )
