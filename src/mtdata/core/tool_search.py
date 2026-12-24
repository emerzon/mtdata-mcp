"""Find tools by category, or with a question in plain words."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Mapping

from ..shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category
from ._mcp_tools import get_tool_functions
from .schema_attach import get_public_tool_schema

_SKIPPED = {"a", "an", "and", "between", "by", "for", "in", "is", "of", "or", "the", "to"}


def find_tools(*, category: str = "", search: str = "") -> list[str]:
    """Return the names of the tools in a category, or of all, and with a question only those that fit, best first."""
    tools = get_tool_functions()
    names = sorted(tools, key=lambda name: (TOOL_CATEGORY_IDS.index(tool_catalog_category(name)), name))
    if search.strip():
        names = _ranked(search, {name: tools[name] for name in names})
    return [name for name in names if category in ("", tool_catalog_category(name))]


def _ranked(question: str, tools: Mapping[str, Callable[..., Any]]) -> list[str]:
    """Rank tools by the words that they share with a question. Words of the name count most, then the first line."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if (name := question.strip().lower()) in tools:
        return [name]
    # Without norm, a long description does not count against a tool.
    vectorizer = TfidfVectorizer(tokenizer=_words, token_pattern=None, lowercase=False, sublinear_tf=True, norm=None)
    texts = vectorizer.fit_transform([_text_about(name, tool) for name, tool in tools.items()])
    known = vectorizer.vocabulary_
    # Half a word, such as "vola", stands for all that begin with it.
    asked = " ".join(
        word if word in known else " ".join(other for other in known if other.startswith(word))
        for word in _words(question)
    )
    fit = dict(zip(tools, (texts @ vectorizer.transform([asked]).T).toarray().ravel()))
    return sorted((name for name in tools if fit[name] > 0), key=lambda name: -fit[name])


def _words(text: str) -> list[str]:
    """Split a text into words without plural endings: candles and candle, or strategies and strategy, are the same."""
    words = (word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in _SKIPPED)
    return [re.sub(r"ies$", "y", word) if word.endswith("ies") else re.sub(r"(?<=[a-z]{3})s$", "", word) for word in words]


def _text_about(name: str, tool: Callable[..., Any]) -> str:
    docstring = inspect.getdoc(inspect.unwrap(tool)) or ""
    parameters = [
        f"{parameter.replace('_', ' ')} {schema.get('description', '')}"
        for parameter, schema in get_public_tool_schema(name).get("properties", {}).items()
        if parameter not in ("json", "output_fields")
    ]
    title = name.replace("_", " ")
    return " ".join([*[title] * 8, *[docstring.partition("\n")[0]] * 4, docstring, *parameters])
