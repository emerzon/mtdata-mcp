"""Reads text answers back, so that tests can compare them with JSON."""

from __future__ import annotations

import json
import math
import re
from typing import Any

_FIELD = re.compile(
    r'(?P<name>"(?:[^"\\]|\\.)*"|[^"\[{:]+)(?:\[(?P<count>\d+)\])?(?:\{(?P<columns>.*)\})?:(?: (?P<value>.*))?'
)
_CELL = re.compile(r'("(?:[^"\\]|\\.)*"|[^",]*)(?:,|$)')


def fields_of_text(text: str) -> dict[str, str]:
    """What a text answer shows at each place, such as ``meta.time.timezone`` or ``data[2].bid``."""
    return dict(_read(text.splitlines(), ""))


def _read(lines: list[str], place: str):
    while lines:
        field = _FIELD.fullmatch(lines.pop(0))
        inner = []
        while lines and lines[0].startswith("  "):
            inner.append(lines.pop(0)[2:])
        here = f"{place}.{_plain(field['name'])}" if place else _plain(field["name"])
        if field["columns"] is not None:
            columns = [_plain(name) for name in _cells(field["columns"])]
            assert len(inner) == int(field["count"]), here
            for number, row in enumerate(inner):
                yield from zip((f"{here}[{number}].{name}" for name in columns), _cells(row), strict=True)
        elif field["count"] is None:
            yield from _read(inner, here) if field["value"] is None else [(here, field["value"])]
        elif inner:
            starts = [number for number, line in enumerate(inner) if line.startswith("- ")]
            assert len(starts) == int(field["count"]), here
            for number, (start, end) in enumerate(zip(starts, [*starts[1:], len(inner)], strict=True)):
                item = [line[2:] for line in inner[start:end]]
                is_record = _FIELD.fullmatch(item[0])
                yield from _read(item, f"{here}[{number}]") if is_record else [(f"{here}[{number}]", item[0])]
        else:
            items = _cells(field["value"] or "")
            assert len(items) == int(field["count"]), here
            yield from ((f"{here}[{number}]", item) for number, item in enumerate(items))


def _cells(row: str) -> list[str]:
    return [cell[1] for cell in _CELL.finditer(row) if cell[0]] + [""] * row.endswith(",")


def _plain(text: str) -> str:
    return json.loads(text) if text.startswith('"') else text


def fields_of_json(value: Any, place: str = "", *, in_table: bool = False):
    """The same places in JSON. What stands in one cell of a table stays together."""
    if isinstance(value, dict) and not in_table:
        for name, item in value.items():
            yield from fields_of_json(item, f"{place}.{name}" if place else name)
    elif isinstance(value, list) and not in_table:
        table = bool(value) and all(isinstance(item, dict) and item for item in value)
        for number, item in enumerate(value):
            if table:
                for name, cell in item.items():
                    yield from fields_of_json(cell, f"{place}[{number}].{name}", in_table=True)
            else:
                yield from fields_of_json(item, f"{place}[{number}]" + ".items" * isinstance(item, list))
    elif not _is_blank(value):
        yield place, value


def _is_blank(value: Any) -> bool:
    if isinstance(value, (dict, list)):
        return all(map(_is_blank, value.values() if isinstance(value, dict) else value))
    return value is None or (isinstance(value, str) and not value.strip())


def shows(text: str, value: Any, *, within: bool = False) -> bool:
    """Whether a text, or some part ``within`` it, says what the JSON value says, with numbers to seven digits."""
    if isinstance(value, (dict, list)):
        text = text if within else _plain(text)
        names = value if isinstance(value, dict) else ()
        items = value.values() if isinstance(value, dict) else value
        return all(name in text for name in names if not _is_blank(value[name])) and all(
            _is_blank(item) or shows(text, item, within=True) for item in items
        )
    if isinstance(value, str):
        if within:
            return value in text or json.dumps(value, ensure_ascii=False) in text
        return value == _plain(text)
    words = re.split(r"[;|={}\[\]\s]+", text) if within else [text]
    if isinstance(value, bool):
        return str(value).lower() in words
    numbers = [float(word) for word in words if re.fullmatch(r"-?\d+(\.\d+)?(e[+-]?\d+)?", word)]
    return any(math.isclose(number, value, rel_tol=5e-7) for number in numbers) or (value == 0 and "<1e-6" in words)
