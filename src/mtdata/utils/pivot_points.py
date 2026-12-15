"""Pure pivot point formulas shared by pivot-related tools."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

from ..shared.schema import _PIVOT_METHODS
from .coercion import finite_real, round_finite
from .time import bar_close_epoch


def latest_completed_pivot_bar(rates: Iterable[Any], timeframe: str, cutoff: float) -> Any:
    """Select by open time, keeping the last revision at a duplicate timestamp."""
    selected = None
    latest = 0.0
    for row in rates:
        try:
            opened = finite_real(row["time"])
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        if opened is None or not latest <= opened <= cutoff:
            continue
        if bar_close_epoch(opened, timeframe) <= cutoff:
            selected = row
            latest = opened
    return selected


def _round_price(value: float, digits: Optional[int]) -> float:
    if digits is None or digits < 0:
        return float(value)
    rounded = round_finite(value, digits, on_invalid="passthrough")
    return float(rounded) if isinstance(rounded, (int, float)) and not isinstance(rounded, bool) else float(value)


def compute_pivot_method_levels(
    method_name: str,
    *,
    open_price: Optional[float],
    high_price: float,
    low_price: float,
    close_price: float,
    digits: Optional[int] = 6,
    round_levels: bool = True,
) -> Optional[Dict[str, Any]]:
    """Compute one supported pivot method from a completed OHLC bar."""
    name = str(method_name).lower().strip()
    high = finite_real(high_price)
    low = finite_real(low_price)
    close = finite_real(close_price)
    if high is None or low is None or close is None:
        raise ValueError("Pivot calculation requires high, low, and close prices")
    if not low <= close <= high:
        raise ValueError("Pivot calculation requires low <= close <= high")

    range_value = high - low
    if name == "classic":
        pivot = (high + low + close) / 3.0
        levels_raw = {
            "PP": pivot,
            "R1": 2 * pivot - low,
            "S1": 2 * pivot - high,
            "R2": pivot + range_value,
            "S2": pivot - range_value,
            "R3": high + 2 * (pivot - low),
            "S3": low - 2 * (high - pivot),
        }
    elif name == "fibonacci":
        pivot = (high + low + close) / 3.0
        levels_raw = {
            "PP": pivot,
            "R1": pivot + 0.382 * range_value,
            "S1": pivot - 0.382 * range_value,
            "R2": pivot + 0.618 * range_value,
            "S2": pivot - 0.618 * range_value,
            "R3": pivot + range_value,
            "S3": pivot - range_value,
        }
    elif name == "camarilla":
        k = 1.1
        levels_raw = {
            "PP": close,
            "R1": close + (k * range_value) / 12.0,
            "S1": close - (k * range_value) / 12.0,
            "R2": close + (k * range_value) / 6.0,
            "S2": close - (k * range_value) / 6.0,
            "R3": close + (k * range_value) / 4.0,
            "S3": close - (k * range_value) / 4.0,
            "R4": close + (k * range_value) / 2.0,
            "S4": close - (k * range_value) / 2.0,
        }
        pivot = levels_raw["PP"]
    elif name == "woodie":
        pivot = (high + low + 2 * close) / 4.0
        levels_raw = {
            "PP": pivot,
            "R1": 2 * pivot - low,
            "S1": 2 * pivot - high,
            "R2": pivot + range_value,
            "S2": pivot - range_value,
        }
    elif name == "demark":
        open_ = finite_real(open_price)
        if open_ is None:
            raise ValueError("DeMark pivot calculation requires a finite open price")
        if not low <= open_ <= high:
            raise ValueError("DeMark pivot calculation requires low <= open <= high")
        # MT5 price inputs are quantized to the symbol's point. Treat values
        # within half a point as a doji so binary floating-point residue does
        # not select a directional DeMark branch.
        point_tolerance = 0.5 * 10.0 ** (-digits) if digits is not None and digits >= 0 else 0.0
        if math.isclose(close, open_, rel_tol=0.0, abs_tol=point_tolerance):
            x_value = high + low + 2 * close
        elif close < open_:
            x_value = high + 2 * low + close
        else:
            x_value = 2 * high + low + close
        pivot = x_value / 4.0
        levels_raw = {
            "PP": pivot,
            "R1": x_value / 2.0 - low,
            "S1": x_value / 2.0 - high,
        }
    else:
        return None

    if not all(math.isfinite(value) for value in levels_raw.values()):
        raise ValueError("Pivot calculation produced non-finite levels")
    display_digits = digits if round_levels else None
    levels = {key: _round_price(value, display_digits) for key, value in levels_raw.items()}
    return {
        "method": name,
        "pivot": levels["PP"],
        "levels": levels,
        "level_set": list(levels.keys()),
        **(
            {"pivot_convention": "retail_x_over_4_extension"}
            if name == "demark"
            else {"pivot_convention": "prior_close_reference"}
            if name == "camarilla"
            else {}
        ),
    }


def compute_pivot_methods(
    *,
    open_price: Optional[float],
    high_price: float,
    low_price: float,
    close_price: float,
    digits: Optional[int] = 6,
    methods: Optional[Iterable[str]] = None,
    round_levels: bool = True,
) -> list[Dict[str, Any]]:
    """Compute all requested supported pivot methods."""
    out: list[Dict[str, Any]] = []
    for method_name in methods or _PIVOT_METHODS:
        method_info = compute_pivot_method_levels(
            str(method_name),
            open_price=open_price,
            high_price=high_price,
            low_price=low_price,
            close_price=close_price,
            digits=digits,
            round_levels=round_levels,
        )
        if method_info:
            out.append(method_info)
    return out
