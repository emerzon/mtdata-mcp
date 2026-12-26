"""Shared environment-variable parsing helpers for bootstrap modules."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

from ..utils.coercion import UNPARSED_BOOL, parse_bool_like

_LOGGER = logging.getLogger(__name__)
_BOOL_VALUES = "0, 1, false, n, no, off, on, true, y, yes"
# The name of a setting with its sign. Inside a value it shows that a line break is missing in the settings file:
# FINVIZ_HTTP_TIMEOUT=15.0MTDATA_TRADING_ENABLED=0 is one valid line, and the switch in it would be lost.
SETTING_WITH_SIGN = re.compile(r"(?:MT5|MTDATA|FASTMCP|MCP|WEBAPI|WEBUI|FINVIZ|CLIENT|CORS|HF|TRADIER)_[A-Z0-9_]+(?=\s*=)")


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
