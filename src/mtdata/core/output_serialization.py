"""Answers as plain JSON values, the same for every transport."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

# JavaScript and most JSON readers round whole numbers beyond this one.
_LAST_EXACT_INTEGER = 2**53 - 1
# Half of a character, as a broker's text can end in one. Neither UTF-8 nor JSON can hold it.
_HALF_CHARACTER = re.compile(r"[\ud800-\udfff]")


def dumps_json(
    value: Any,
    *,
    indent: int | None = 2,
    separators: tuple[str, str] | None = None,
) -> str:
    """Write an answer as strict JSON, with every finite number unchanged."""
    return json.dumps(
        sanitize_json(value),
        ensure_ascii=False,
        indent=indent,
        allow_nan=False,
        separators=separators,
    )


def sanitize_json(value: Any) -> Any:
    """Return a copy that holds only dicts, lists, texts, finite numbers, true, false and null.

    Whole numbers that are too large for JavaScript get a copy of their digits as text, whatever they are called.
    """
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return _HALF_CHARACTER.sub("\ufffd", value)
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        value = value._asdict()
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            out[name] = plain = sanitize_json(item)
            digits = _digits_of_large_numbers(plain)
            if digits is not None:
                out[f"{name}_exact"] = digits
                out["identifier_encoding"] = "decimal_string_in_exact_fields"
        return out
    if isinstance(value, (list, tuple, set, frozenset, range)):
        return [sanitize_json(item) for item in value]
    return _plain_leaf(value)


def _digits_of_large_numbers(value: Any) -> Any:
    if isinstance(value, int) and abs(value) > _LAST_EXACT_INTEGER:
        return str(value)
    if isinstance(value, list) and any(isinstance(item, int) and abs(item) > _LAST_EXACT_INTEGER for item in value):
        return [str(item) if isinstance(item, int) else item for item in value]
    return None


def _plain_leaf(value: Any) -> Any:
    """Convert what JSON does not know: numpy and pandas values, dates, decimals, models."""
    from pydantic_core import to_jsonable_python

    text = str(value)
    if text in {"NaT", "<NA>"}:
        return None
    module = type(value).__module__
    try:
        if module == "numpy" and value.dtype.str[1:] in ("M8[ns]", "m8[ns]"):
            value = value.astype(f"{value.dtype.kind}8[us]")  # tolist() turns nanoseconds into bare numbers
        if module.startswith(("numpy", "pandas")) and hasattr(value, "tolist"):
            return sanitize_json(value.tolist())
        return sanitize_json(to_jsonable_python(value, inf_nan_mode="null", fallback=str))
    except Exception:  # A strange value must not cost the whole answer.
        return text
