"""Compares what a public tool answers at the levels of detail."""

from __future__ import annotations

from typing import Any

from tests.core._terminal import json_answer


def places(answer: Any, place: str = "") -> set[str]:
    """Every place of an answer, and how long its lists are. The values change from call to call."""
    if isinstance(answer, dict):
        named = {f"{place}.{name}": value for name, value in answer.items() if name != "detail"}
        return named.keys() | set().union(*(places(value, name) for name, value in named.items()))
    if isinstance(answer, list):
        return {f"{place}[{len(answer)}]"}.union(*(places(item, place) for item in answer))
    return set()


def levels_that_count(tool: str, levels: Any = ("standard", "summary", "full"), /, **arguments: Any) -> set[str]:
    """The levels with which a tool says something else than in its short answer."""
    short = json_answer(tool, **arguments, detail="compact")
    assert "error" not in short, short
    return {level for level in levels if places(json_answer(tool, **arguments, detail=level)) != places(short)}
