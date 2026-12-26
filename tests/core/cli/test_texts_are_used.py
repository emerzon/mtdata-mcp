"""Texts about parameters that nobody can read get wrong without anybody noticing, so each has to be visible."""

from __future__ import annotations

import re
from typing import Any, Iterator

import pytest

from mtdata.core._mcp_instance import mcp
from mtdata.core.cli.api import discover_tools
from mtdata.core.param_help import COMMAND_LINE_FORMS, COMMAND_PARAM_HELP_OVERRIDES
from mtdata.core.schema_attach import get_public_tool_schemas
from mtdata.core.tool_texts import as_arguments
from mtdata.shared.schema import PARAM_HINTS
from tests.core.cli._program import run


def _without_spaces(text: str) -> str:
    """Help pages break their lines, also after a hyphen."""
    return re.sub(r"\s+", "", text)


def _descriptions(schema: Any) -> Iterator[str]:
    parts = schema.values() if isinstance(schema, dict) else schema if isinstance(schema, list) else ()
    if isinstance(schema, dict) and isinstance(schema.get("description"), str):
        yield schema["description"]
    for part in parts:
        yield from _descriptions(part)


@pytest.fixture(scope="module")
def published() -> dict[str, str]:
    """What a user of the CLI and an MCP client can read about each tool."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MTDATA_ENABLE_MARKET_DEPTH_FETCH", "1")
        pages = {name: run(name, "--help").out for name in discover_tools()}
    schemas = {name: " ".join(_descriptions(tool.parameters)) for name, tool in mcp._tool_manager._tools.items()}
    return {name: _without_spaces(page + schemas.get(name, "")) for name, page in pages.items()}


def test_every_text_is_visible(published) -> None:
    everything = "".join(published.values())
    hidden = [key for key, text in COMMAND_LINE_FORMS.items() if _without_spaces(text) not in everything]
    hidden += [
        (tool, name) for (tool, name), text in COMMAND_PARAM_HELP_OVERRIDES.items()
        if _without_spaces(text) not in published.get(tool, "")
    ]

    assert hidden == []


def test_every_hint_is_the_text_of_some_parameter(published) -> None:
    """Five were not, because each tool with such a parameter has a text of its own."""
    shown = {
        (name, part.get("description")) for schema in get_public_tool_schemas().values()
        for name, part in schema["properties"].items()
    }
    assert [name for name, text in PARAM_HINTS.items() if (name, as_arguments(text)) not in shown] == []
