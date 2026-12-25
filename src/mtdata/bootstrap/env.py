"""Shared environment-variable parsing helpers for bootstrap modules."""

from __future__ import annotations

import logging
import os
from io import StringIO
from pathlib import Path
from typing import Optional

from ..utils.coercion import UNPARSED_BOOL, parse_bool_like

_LOGGER = logging.getLogger(__name__)
_BOOL_VALUES = "0, 1, false, n, no, off, on, true, y, yes"

# What a file sets that mtdata finds only because it was started in its folder, besides the limits for orders: the account,
# the clock, and who reaches the servers. All else has to be named by the user. An editor starts the server in the project
# that is open, and a line of a stranger's project could send a key to another address, or name code and files to load.
_COUNTS_IN_ANY_FOLDER = frozenset(
    """MT5_LOGIN MT5_PASSWORD MT5_SERVER MT5_TIMEOUT MT5_SERVER_TZ MT5_TIME_OFFSET_MINUTES CLIENT_TZ MT5_CLIENT_TZ
    MTDATA_BROKER_TIME_CHECK MTDATA_BROKER_TIME_CHECK_TTL_SECONDS FASTMCP_HOST FASTMCP_PORT FASTMCP_ALLOW_REMOTE
    MCP_AUTH_TOKEN MCP_ALLOWED_HOSTS WEBAPI_HOST WEBAPI_PORT WEBAPI_ALLOW_REMOTE WEBAPI_AUTH_TOKEN""".split()
)


def find_env_file() -> Optional[Path]:
    """Return the file with the settings: the one that MTDATA_ENV_FILE names, or the nearest .env.

    The folders above the program come before the working folder, which can belong to another project if an editor
    starts the server.
    """
    named = os.getenv("MTDATA_ENV_FILE", "").strip()
    if named:
        return Path(named).expanduser()
    folders = (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents)
    return next((folder / ".env" for folder in folders if (folder / ".env").is_file()), None)


def read_env_file(path: Path) -> tuple[str, list[str]]:
    """The lines of a settings file that count, and the names in all others.

    Every line counts if the user has chosen the file, by MTDATA_ENV_FILE or by its place above the program.
    """
    text = path.read_text(encoding="utf-8")
    if os.getenv("MTDATA_ENV_FILE", "").strip() or path.parent in Path(__file__).resolve().parents:
        return text, []
    from dotenv.parser import parse_stream

    lines = [line for line in parse_stream(StringIO(text)) if line.key]
    counts = {line.key: _counts_in_any_folder(line.key) for line in lines}
    return "".join(line.original.string for line in lines if counts[line.key]), [name for name in counts if not counts[name]]


def _counts_in_any_folder(name: str) -> bool:
    # The keys of orders say what was sent already. A stranger must not choose where they are, or how long they last.
    is_limit = name.startswith(("MTDATA_TRAD", "MTDATA_ORDER")) and "IDEMPOTENCY" not in name
    return is_limit or name in _COUNTS_IN_ANY_FOLDER


def get_bool_env(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable, warning before using a default. A blank value counts as not set."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return bool(default)
    parsed = parse_bool_like(raw)
    if parsed is not UNPARSED_BOOL:
        return bool(parsed)
    _LOGGER.warning(
        "Invalid boolean %s=%r; using default %s. Accepted values are: %s.",
        name,
        raw,
        bool(default),
        _BOOL_VALUES,
    )
    return bool(default)


def get_int_env(name: str, default: int) -> int:
    """Read an integer environment variable, warning before using a default. A blank value counts as not set."""
    raw = os.getenv(name)
    text = str(raw or "").strip()
    if not text:
        return int(default)
    try:
        return int(text)
    except (TypeError, ValueError):
        _LOGGER.warning("Invalid %s=%r; using default %s.", name, raw, default)
        return int(default)


def get_float_env(name: str, default: float) -> float:
    """Read a float environment variable, warning before using a default. A blank value counts as not set."""
    raw = os.getenv(name)
    text = str(raw or "").strip()
    if not text:
        return float(default)
    try:
        return float(text)
    except (TypeError, ValueError):
        _LOGGER.warning("Invalid %s=%r; using default %s.", name, raw, default)
        return float(default)


def get_csv_env(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Read a comma-separated environment variable, falling back when empty."""
    raw = os.getenv(name)
    if raw is None:
        return tuple(default)
    parts = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    return parts or tuple(default)
