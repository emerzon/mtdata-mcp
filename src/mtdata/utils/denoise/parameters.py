"""Validate filter controls before fetching or transforming observations."""

from typing import Any

from ..coercion import exact_integer, finite_real
from .base import DenoiseParameterError

_INTEGER_MINIMUMS = {
    "span": 1, "window": 1, "period": 2, "order": 1, "polyorder": 0, "padlen": 0,
    "fast": 1, "slow": 1, "level": 1, "it": 0, "n_iter": 1, "trials": 1,
    "seasonal": 3, "trend": 3, "low_pass": 3, "max_imfs": 1, "random_state": 0,
    "k": 1, "init": 0, "dc": 0, "components": 1,
}
_WINDOW_MINIMUMS = {"preaverage": 2, "ssa": 2, "savgol": 3, "hampel": 3, "beta": 3}
_NULLABLE_COUNTS = {"padlen", "level", "seasonal", "trend", "low_pass", "random_state", "components"}


def validate_counts(method: str, params: dict[str, Any]) -> None:
    """Canonicalize exact counts on the private, alias-resolved parameter copy."""
    for name, raw in params.items():
        if name not in _INTEGER_MINIMUMS:
            continue
        if raw is None and (name in _NULLABLE_COUNTS or (name == "period" and method == "stl")):
            continue
        if name == "max_imfs" and isinstance(raw, str) and raw == "auto":
            continue
        if name == "components":
            # SSA distinguishes an energy fraction (including float 1.0)
            # from a positive integer rank.
            fraction = finite_real(raw)
            if fraction is not None and (0 < fraction < 1 or (isinstance(raw, float) and fraction == 1)):
                params[name] = fraction
                continue
        minimum = _INTEGER_MINIMUMS[name]
        if name == "window":
            minimum = _WINDOW_MINIMUMS.get(method, minimum)
        maximum = {"init": 2, "dc": 1, "random_state": 2**32 - 1}.get(name, 2**31 - 1)
        try:
            value = exact_integer(raw)
        except ValueError:
            value = minimum - 1
        if not minimum <= value <= maximum:
            raise DenoiseParameterError(method, name, raw, f"an integer between {minimum} and {maximum}")
        params[name] = value

    if method == "kama" and params.get("fast", 2) > params.get("slow", 30):
        raise DenoiseParameterError(method, "fast", params.get("fast", 2), "fast <= slow")
    if method == "savgol" and params.get("polyorder", 2) >= params.get("window", 11):
        raise DenoiseParameterError(method, "polyorder", params.get("polyorder", 2), "polyorder < window")
    if method == "stl":
        for name in ("seasonal", "trend", "low_pass"):
            value = params.get(name)
            if value is None:
                continue
            if value % 2 == 0:
                raise DenoiseParameterError(method, name, value, "an odd integer")
            if name != "seasonal" and value <= (params.get("period") or 0):
                raise DenoiseParameterError(method, name, value, f"{name} > period")
