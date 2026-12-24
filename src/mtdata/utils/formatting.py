"""Numbers as text."""

import math
from typing import Any


def format_number(value: Any, *, full: bool = False) -> str:
    """Write a number with seven significant digits, but at least two decimals, or with all its digits.

    Seven digits keep all 1,322,281 different prices in the stored bars of 15 symbols; six change 54,033 of them.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, float):
        return str(value)
    number = float(value)
    if not math.isfinite(number):
        return "null"
    if full:
        return repr(number)
    if number == 0:
        return "0"
    if not 1e-6 <= abs(number) < 1e15:
        return f"{number:.7g}"
    decimals = max(2, 6 - math.floor(math.log10(abs(number))))
    return f"{number:.{decimals}f}".rstrip("0").rstrip(".")
