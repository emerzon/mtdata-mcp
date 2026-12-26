from __future__ import annotations

import difflib
from typing import Any, Iterable, Mapping, Optional

from pydantic import ValidationError

# Pydantic adds the kind of value to the place if a field takes several kinds.
_KINDS = frozenset({"str", "int", "float", "bool"})
_IN_PLAIN_WORDS = {
    "missing": "is required",
    "extra_forbidden": "is not a known name",
    "union_tag_not_found": "needs {discriminator}",
    "union_tag_invalid": "has a wrong {discriminator}; use {expected_tags}",
    "too_short": "has too few values; it takes at least {min_length}",
    "too_long": "has too many values; it takes at most {max_length}",
}


def validation_problems(exc: ValidationError) -> str:
    """Say in a sentence for each argument what is wrong with it, without the jargon and the links of pydantic."""
    problems = []
    for error in exc.errors():
        place = ".".join(str(part) for part in error["loc"] if part not in _KINDS and "[" not in str(part))
        if place and error["type"] in _IN_PLAIN_WORDS:
            problems.append(f"{place} {_IN_PLAIN_WORDS[error['type']].format(**error.get('ctx', {}))}.")
        else:
            text = error["msg"].removeprefix("Value error, ").rstrip(".")
            problems.append(f"{place}: {text}." if place else f"{text}.")
    return " ".join(dict.fromkeys(problems))


def invalid_timeframe_error(
    timeframe: Any,
    timeframe_map: Mapping[str, Any],
) -> str:
    return f"Invalid timeframe: {timeframe}. Valid options: {list(timeframe_map)}"


def unsupported_timeframe_seconds_error(timeframe: Any) -> str:
    return f"Unsupported timeframe seconds for {timeframe}"


def unknown_mapping_keys_error(
    values: Mapping[str, Any],
    allowed_keys: Iterable[str],
    *,
    subject: str,
    error_code: str = "unknown_parameter",
) -> Optional[dict[str, Any]]:
    """Build a structured error for keys a free-form public mapping cannot consume."""
    valid = sorted({str(key) for key in allowed_keys})
    unknown = sorted(str(key) for key in values if str(key) not in valid)
    if not unknown:
        return None
    suggestions = {
        key: matches
        for key in unknown
        if (
            matches := difflib.get_close_matches(
                key,
                valid,
                n=3,
                cutoff=0.6,
            )
        )
    }
    suggestion_text = ""
    if suggestions:
        rendered = "; ".join(
            f"{key}: {', '.join(matches)}"
            for key, matches in suggestions.items()
        )
        suggestion_text = f" Close matches: {rendered}."
    return {
        "success": False,
        "error": (
            f"Unknown {subject} key(s): {', '.join(unknown)}. "
            f"Valid keys: {', '.join(valid) if valid else '(none)'}."
            f"{suggestion_text}"
        ),
        "error_code": error_code,
        "unknown_keys": unknown,
        "valid_keys": valid,
        **({"suggestions": suggestions} if suggestions else {}),
        "remediation": (
            "Correct or remove the unknown key(s); use only keys listed in valid_keys."
        ),
    }
