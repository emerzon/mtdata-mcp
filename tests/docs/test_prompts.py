"""The prompts of agents that trade live."""

from __future__ import annotations

import re
from pathlib import Path

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.schema_attach import get_public_tool_schemas

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"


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


def test_names_in_prompts_are_tools_parameters_or_fields_of_answers():
    """Everything that begins like the name of a tool, and everything that is set to a value."""
    bootstrap_tools()
    schemas = get_public_tool_schemas()
    known = schemas.keys() | {name for schema in schemas.values() for name in schema["properties"]}
    source = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").rglob("*.py"))
    like_tools = "|".join(sorted({name.split("_")[0] for name in schemas}))
    wrong, found = [], 0
    for prompt in PROMPTS.glob("*.md"):
        text = prompt.read_text(encoding="utf-8")
        names = {*re.findall(rf"\b(?:{like_tools})_[a-z0-9_]+\b", text), *re.findall(r"`([a-z]\w*)=", text)}
        found += len(names)
        wrong += [(prompt.name, name) for name in names if name not in known and f'"{name}"' not in source]
    assert wrong == []
    assert found > 100
