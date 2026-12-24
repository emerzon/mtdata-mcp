"""Answers as compact text for people and assistants."""

from __future__ import annotations

from typing import Any, Optional

from ..shared.output_precision import resolve_output_precision
from .minimal_output_toon import _format_to_toon

# Their text shows all digits of a price, so it need not name how many there are.
_LEVEL_TOOLS = frozenset({"confluence_levels", "pivot_compute_points", "volume_profile_levels"})


def format_result_minimal(result: Any, *, tool_name: Optional[str] = None, precision: Any = None) -> str:
    """Write an answer as text, with the same fields and names as in JSON."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    policy = resolve_output_precision(None, tool_name=tool_name, precision=precision)
    digits = None
    if tool_name in _LEVEL_TOOLS and isinstance(result, dict):
        digits = result.get("price_precision")
        result = {key: value for key, value in result.items() if key != "price_precision"}
    try:
        return _format_to_toon(
            result, simplify_numbers=policy.simplify_numbers, price_precision=digits,
        ).strip()
    except Exception:  # The answer to an order that was sent must not get lost.
        return str(result)
