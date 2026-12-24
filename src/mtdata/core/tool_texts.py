"""Texts about tools, written for callers that pass arguments by name instead of command line flags."""

from __future__ import annotations

import itertools
import re
from typing import Any, Mapping

MOST_CHARACTERS = 400  # Of one published text. Longer ones are refused by the schema check, not cut.

# A flag, and the word after it: its value, or the next word of a sentence.
_FLAG = re.compile(r"(?<![\w-])--([a-z][a-z_-]*[a-z])(?:([ =])(?!--)(<[^>]*>|[\w.*%|+-]*\w%?)(?![=\w]))?")
_COMMAND = re.compile(r'mtdata-cli [^\n,"]*')
_END_OF_SENTENCE = re.compile(r"(?<!e\.g)(?<!i\.e)[.!?](?= |$)")
# Lists and tables of parameters that follow the prose of a docstring, or the line that announces them.
_NO_PROSE = re.compile(r"[-*] |-{3,}|.*:$|(?:Parameters|Args|Returns)\b")

_words_of: dict[str, set[str]] = {}


def learn_parameters(schema: Mapping[str, Any]) -> None:
    """Remember the parameters of a tool, and the words that they take."""
    for name, parameter in schema.get("properties", {}).items():
        _words_of.setdefault(name, set()).update(_words(parameter, schema.get("$defs", {})))


def words_of_other_tools(name: str, parameter: Mapping[str, Any], definitions: Mapping[str, Any]) -> list[str]:
    """Return the words in the text of a parameter that only other tools accept for a parameter of this name."""
    own = _words(parameter, definitions)
    named = re.findall(r"[\w.-]+", parameter["description"]) if own else ()
    return [word for word in dict.fromkeys(named) if word in _words_of[name] - own]


def _words(node: Any, definitions: Mapping[str, Any]) -> set[str]:
    if "$ref" in node:
        node = definitions.get(node["$ref"].rpartition("/")[2], {})
    words = {"true", "false"} if node.get("type") == "boolean" else set(map(str, node.get("enum", ())))
    return words.union(*(_words(part, definitions) for part in (*node.get("anyOf", ()), *node.get("oneOf", ()))))


def as_arguments(text: str) -> str:
    """Write the flags of a text as arguments: --as-of as as_of, and --detail full as detail=full."""
    def argument(match: re.Match[str], in_command: bool = False) -> str:
        flag, sign, value = match.groups()
        name = flag.replace("-", "_")
        if name not in _words_of:
            return match.group()
        if value is None:
            return name
        is_value = (
            in_command or sign == "=" or value in _words_of[name] or not value[0].isalpha() or "|" in value
            or value.isupper()  # as in --ticket TICKET
        )
        return f"{name}={value}" if is_value else f"{name} {value}"

    text = _COMMAND.sub(lambda command: _FLAG.sub(lambda flag: argument(flag, in_command=True), command[0]), text)
    return _FLAG.sub(argument, text.replace("mtdata-cli ", ""))


def summary(docstring: str) -> str:
    """Return the first sentences of a docstring in one line, as many as fit into a published text."""
    prose = itertools.takewhile(lambda line: not _NO_PROSE.match(line), map(str.strip, docstring.splitlines()))
    text = " ".join(" ".join(prose).split())
    ends = [match.end() for match in _END_OF_SENTENCE.finditer(text) if match.end() <= MOST_CHARACTERS]
    return text[:ends[-1]] if ends else text
