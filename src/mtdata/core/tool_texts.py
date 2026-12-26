"""Texts about tools, written for callers that pass arguments by name instead of command line flags, and the reverse."""

from __future__ import annotations

import itertools
import re
from functools import lru_cache
from typing import Any, Container, Mapping

MOST_CHARACTERS = 400  # Of one published text. Longer ones are refused by the schema check, not cut.

# A flag, and the word after it: its value, or the next word of a sentence.
_FLAG = re.compile(r"(?<![\w-])--([a-z][a-z_-]*[a-z])(?:([ =])(?!--)(<[^>]*>|[\w.*%|+-]*\w%?)(?![=\w]))?")
_COMMAND = re.compile(r'mtdata-cli [^\n,"]*')
_QUOTED = re.compile(r"((?<!\w)'[^'\n]*'(?!\w))")  # It can repeat what the user wrote, such as the comment of an order.
# An argument in a sentence. In type=price_touch_level,symbol=EURUSD the names are keys of one value.
_ARGUMENT = re.compile(r"(?<![\w,=-])([a-z][a-z0-9_]*)=([\w.*%|+-]*[\w%])")
# The fields of an answer in which mtdata gives advice. All others hold data.
_ADVICE = re.compile(
    r"error|message|remediation|required_confirmation|warnings?|usage|example|(?:[a-z_]+_)?(?:hint|note|guidance)"
)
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


def refused_values(text: str, schema: Mapping[str, Any]) -> list[str]:
    """Return what a text assigns to parameters of its tool although the tool refuses it, such as source="mt5"."""
    found = []
    for name, value in _ARGUMENT.findall(re.sub("[\"'`]", "", text)):
        accepted = _words(schema["properties"].get(name, {}), schema.get("$defs", {}))
        if accepted and not accepted.issuperset(value.split("|")):
            found.append(f"{name}={value}")
    return found


def _words(node: Any, definitions: Mapping[str, Any]) -> set[str]:
    if "$ref" in node:
        node = definitions.get(node["$ref"].rpartition("/")[2], {})
    words = {"true", "false"} if node.get("type") == "boolean" else set(map(str, node.get("enum", ())))
    return words.union(*(_words(part, definitions) for part in (*node.get("anyOf", ()), *node.get("oneOf", ()))))


def as_arguments(text: str) -> str:
    """Write the flags of a text as arguments: --as-of as as_of, and --detail full as detail=full. What is quoted stays."""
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

    pieces = _QUOTED.split(text)
    for position in range(0, len(pieces), 2):  # The others are quoted.
        piece = _COMMAND.sub(
            lambda command: _FLAG.sub(lambda flag: argument(flag, in_command=True), command[0]), pieces[position],
        )
        pieces[position] = _FLAG.sub(argument, piece.replace("mtdata-cli ", ""))
    return "".join(pieces)


def advice_as_arguments(answer: Any, *, is_advice: bool = False) -> Any:
    """Write the flags in the advice of an answer as arguments, for clients that have no command line."""
    if isinstance(answer, dict):
        return {
            name: advice_as_arguments(value, is_advice=is_advice or _gives_advice(name))
            if isinstance(value, (str, dict, list)) else value
            for name, value in answer.items()
        }
    if isinstance(answer, list):
        return [advice_as_arguments(value, is_advice=is_advice) for value in answer]
    return as_arguments(answer) if is_advice and isinstance(answer, str) else answer


@lru_cache(maxsize=4096)
def _gives_advice(name: Any) -> bool:
    return _ADVICE.fullmatch(str(name)) is not None


def as_flags(text: str, names: Container[str]) -> str:
    """Write the arguments of a text as flags for the command line: detail=full as --detail full, if it knows the name."""
    def flag(match: re.Match[str]) -> str:
        name, value = match.groups()
        return f"--{name.replace('_', '-')} {value}" if name in names else match.group()

    return _ARGUMENT.sub(flag, text)


def summary(docstring: str) -> str:
    """Return the first sentences of a docstring in one line, as many as fit into a published text."""
    prose = itertools.takewhile(lambda line: not _NO_PROSE.match(line), map(str.strip, docstring.splitlines()))
    text = " ".join(" ".join(prose).split())
    ends = [match.end() for match in _END_OF_SENTENCE.finditer(text) if match.end() <= MOST_CHARACTERS]
    return text[:ends[-1]] if ends else text
