"""Answers as compact text in the style of TOON: one line per field, lists of records as tables."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .formatting import format_number

_INDENT = "  "
_NEEDS_QUOTES = re.compile(r'^\s|\s$|[,:"|\x00-\x1f]')
_NEEDS_QUOTES_WITHIN_A_CELL = re.compile(r'^\s|\s$|[;=|{}\[\]"]')
# Texts that a reader would take for a number, a flag, or a missing or empty value.
_LOOKS_LIKE_A_VALUE = re.compile(r"|true|false|null|\[\]|\{\}|[-+]?\d+(\.\d+)?([eE][-+]?\d+)?")
_P_VALUE = re.compile(r"(^|[._])[pq]_value")


def format_result_minimal(result: Any, *, precision: Optional[str] = None) -> str:
    """Write an answer as text, with the same fields and names as in JSON.

    Fields without content are left out. ``precision="full"`` writes every digit of every number.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    try:
        return "\n".join(_lines(None, result, precision == "full"))
    except Exception:  # The answer to an order that was sent must not get lost.
        return str(result)


def _lines(name: Optional[str], value: Any, full: bool) -> list[str]:
    """One field, or all fields of an answer that has no name."""
    if isinstance(value, dict):
        shown = {str(key): item for key, item in value.items() if not _is_blank(item)}
        if name is not None and len(shown) == 1:
            (key, item), = shown.items()
            return _lines(f"{name}.{key}", item, full)
        inner = [line for key, item in shown.items() for line in _lines(key, item, full)]
        if name is None:
            return inner or ["{}"]
        return [f"{_quoted(name)}:", *(_INDENT + line for line in inner)]
    if isinstance(value, (list, tuple)):
        return _list_lines(_quoted(name or "items"), value, full)
    text = _scalar(value, name, full)
    return [text if name is None else f"{_quoted(name)}: {text}"]


def _list_lines(name: str, items: Any, full: bool) -> list[str]:
    head = f"{name}[{len(items)}]"
    if items and all(isinstance(item, dict) and item for item in items):
        columns = _columns(items)
        rows = (",".join(_cell(item.get(column), column, full) for column in columns) for item in items)
        return [f"{head}{{{','.join(map(_quoted, columns))}}}:", *(_INDENT + row for row in rows)]
    if not any(isinstance(item, (dict, list, tuple)) for item in items):
        return [f"{head}: {','.join(_scalar(item, name, full) for item in items)}".rstrip()]
    lines = [f"{head}:"]
    for item in items:
        first, *rest = _lines(None, item, full)
        lines += [f"{_INDENT}- {first}", *(f"{_INDENT}  {line}" for line in rest)]
    return lines


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    """The columns that all rows have in the order of the first one, then the others by name."""
    common = [key for key in rows[0] if all(key in row for row in rows)]
    return common + sorted({key for row in rows for key in row}.difference(common))


def _cell(value: Any, column: str, full: bool) -> str:
    if isinstance(value, (dict, list, tuple)):
        text = _nested(value, column, full)
        return json.dumps(text, ensure_ascii=False) if _NEEDS_QUOTES.search(text) else text
    return _scalar(value, column, full)


def _nested(value: Any, name: str, full: bool, *, inside: str = "") -> str:
    """A dict or list within a table: name=value; name=value and a|b, with brackets where they are nested again."""
    if isinstance(value, dict):
        text = "; ".join(
            f"{key}={_nested(item, key, full, inside='{')}" for key, item in value.items() if not _is_blank(item)
        )
        return f"{{{text}}}" if inside or not text else text
    if isinstance(value, (list, tuple)):
        text = "|".join(_nested(item, name, full, inside="[") for item in value)
        return f"[{text}]" if inside == "[" or not value else text
    return _scalar(value, name, full, _NEEDS_QUOTES_WITHIN_A_CELL)


def _scalar(value: Any, name: Optional[str], full: bool, needs_quotes: re.Pattern[str] = _NEEDS_QUOTES) -> str:
    if isinstance(value, str):
        if needs_quotes.search(value) or _LOOKS_LIKE_A_VALUE.fullmatch(value):
            return json.dumps(value, ensure_ascii=False)
        return value
    if value == 0 and value is not False and name and not full and _P_VALUE.search(name):
        return "<1e-6"  # Tests round p-values, but none is really zero.
    return format_number(value, full=full)


def _quoted(name: str) -> str:
    return json.dumps(name, ensure_ascii=False) if _NEEDS_QUOTES.search(name) else name


def _is_blank(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_is_blank(item) for item in value.values())
    return value is None or (isinstance(value, str) and not value.strip())
