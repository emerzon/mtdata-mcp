"""Checks of what callers give to the options tools."""

from __future__ import annotations

from typing import Any, List, Optional

from ..utils.coercion import exact_integer, finite_real

# Yearly. At 4% a call at the money costs 4% more if it lives for a month, and 11% more if it lives for a year.
DEFAULT_RATE = 0.02


class Refused(ValueError):
    """What keeps a tool from answering. ``answer`` is the error that the caller gets."""

    def __init__(self, message: str, code: str, **fields: Any) -> None:
        super().__init__(message)
        self.answer = {"success": False, "error": message, "error_code": code, **fields}


def wrong(parameter: str, value: Any, message: str, *, code: str = "invalid_input", **fields: Any) -> Refused:
    shown = value if value is None or isinstance(value, (int, str)) or finite_real(value) is not None else str(value)
    return Refused(message, code, parameter=parameter, value=shown, **fields)


def number(name: str, value: Any, *, above: Optional[float] = None, minimum: Optional[float] = None) -> float:
    found = finite_real(value)
    if found is None or (above is not None and found <= above) or (minimum is not None and found < minimum):
        limit = f" above {above:g}" if above is not None else f" of at least {minimum:g}" if minimum is not None else ""
        raise wrong(name, value, f"{name} must be a number{limit}.")
    return found


def whole_number(name: str, value: Any, *, minimum: int) -> int:
    try:
        found = exact_integer(value)
    except ValueError:
        found = minimum - 1
    if found < minimum:
        raise wrong(name, value, f"{name} must be a whole number of at least {minimum}.")
    return found


def choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    text = str(value).strip().lower()
    if text not in choices:
        raise wrong(name, value, f"Invalid {name}: {value}. Use {'|'.join(choices)}.", valid_values=list(choices))
    return text


def percent_warnings(**rates: Optional[float]) -> List[str]:
    """Point out yearly rates that look like percent. They are not refused, because a few countries had such rates."""
    return [
        f"{name}={rate:g} means {rate:.0%} a year. Rates are decimal fractions: write 0.05 for 5%."
        for name, rate in rates.items() if rate is not None and rate >= 1.0
    ]
