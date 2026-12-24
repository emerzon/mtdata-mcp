"""The prompts of agents that trade live."""

from __future__ import annotations

import re
from pathlib import Path

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.schema_attach import get_public_tool_schemas

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


def test_calls_in_prompts_name_arguments_that_the_tools_have():
    """Two agents asked for a position size with names that the tool did not have, and got none without a word."""
    bootstrap_tools()
    schemas, calls, wrong = get_public_tool_schemas(), 0, []
    for prompt in PROMPTS.glob("*.md"):
        text = re.sub(r'"[^"\n]*"', '""', prompt.read_text(encoding="utf-8"))
        for tool, arguments in re.findall(r"\b(\w+)\(([^()]*)\)", text):
            if tool in schemas:
                calls += 1
                names = re.findall(r"(\w+)\s*=", arguments)
                wrong += [(prompt.name, tool, name) for name in names if name not in schemas[tool]["properties"]]
    assert wrong == []
    assert calls > 30
