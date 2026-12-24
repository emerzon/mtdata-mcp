"""Zones in which levels of different kinds lie close together.

Closeness says little. On 14 markets 12.4 zones of two or more kinds lay around the price, and still
12.0 after turning points and Fibonacci levels had been moved at random: 82% of all prices within a
daily ATR have a pivot within 0.15%. In 45,667 first touches price moved a quarter of a daily ATR back
before as far beyond at 50.0% of the zones, and at 49.6% to 49.9% of other prices (95% intervals of the
difference: -0.7 to +1.0 points). Zones of three kinds were no reliable exception (+0.5 and +1.3 points,
both intervals include zero). So zones have no score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .support_resistance import distance_pct, group_prices, percent_tolerance
from .volume_profile import profile_level_rows

_DEFAULT_TOLERANCE_PCT = 0.15
_ROLE_BY_SIDE = {"support": "below", "below": "below", "resistance": "above", "above": "above"}


def zone_tolerance(
    price: float, tolerance_pct: Optional[float], tolerance_points: Optional[float], point: Optional[float],
) -> Dict[str, Any]:
    """The largest width of a zone as a price, and what it is based on. Points count before percent."""
    if tolerance_points is not None:
        return {"price": tolerance_points * (point or 0.0), "basis": f"{tolerance_points:g} points"}
    return percent_tolerance(_DEFAULT_TOLERANCE_PCT if tolerance_pct is None else tolerance_pct, price)


def collect_levels(
    *,
    pivot_methods: Sequence[Mapping[str, Any]],
    turning_points: Sequence[Mapping[str, Any]],
    fibonacci: Optional[Mapping[str, Any]],
    volume_profile: Optional[Mapping[str, Any]],
    price: float,
) -> List[Dict[str, Any]]:
    """List every level with its family, a label and its price, from the lowest to the highest."""
    levels: List[Dict[str, Any]] = []
    formula_prices: set[float] = set()
    for method in pivot_methods:
        for name, value in method["levels"].items():
            # Camarilla calls the last close PP. Without a live quote that is the price itself.
            if value in formula_prices or (method["method"] == "camarilla" and name == "PP" and value == price):
                continue
            formula_prices.add(value)
            levels.append({"family": "pivot_formula", "label": f"{method['method'].title()} {name}", "price": value})
    for row in turning_points:
        levels.append({
            "family": "touch_derived", "label": row["type"].title(), "price": row["value"], "touches": row["touches"],
        })
    for row in (fibonacci or {}).get("levels", ()):
        levels.append({
            "family": "swing_fibonacci", "label": f"Fibonacci {row['label']} {row['kind']}", "price": row["value"],
        })
    for row in profile_level_rows(dict(volume_profile or {})):
        levels.append({"family": "volume_profile", "label": f"Volume profile {row['level']}", "price": row["price"]})
    return sorted(levels, key=lambda level: level["price"])


def find_zones(
    levels: Sequence[Mapping[str, Any]],
    *,
    price: float,
    tolerance: float,
    min_source_families: int = 2,
    max_distance_pct: Optional[float] = None,
    side: str = "both",
) -> List[Dict[str, Any]]:
    """Group levels so that no zone is wider than the tolerance. Zones with enough families, nearest first."""
    zones = []
    for group in group_prices([level["price"] for level in levels], tolerance):
        members = [levels[at] for at in group]
        families = sorted({member["family"] for member in members})
        prices = [member["price"] for member in members]
        low, high, middle = min(prices), max(prices), float(np.median(prices))
        away = distance_pct(middle, price)
        role = "inside" if low <= price <= high else "above" if low > price else "below"
        if (
            len(families) < min_source_families
            or (max_distance_pct is not None and abs(away) > max_distance_pct + 1e-9)
            or role != _ROLE_BY_SIDE.get(side, role)
        ):
            continue
        zones.append({
            "price": middle,
            "range": {"low": low, "high": high, "width": high - low},
            "role": role,
            "distance_pct": round(away, 3),
            "source_families": families,
            "record_count": len(members),
            "sources": members,
        })
    return sorted(zones, key=lambda zone: abs(zone["price"] - price))


def coverage_note(zones: Sequence[Mapping[str, Any]], shown: Sequence[Mapping[str, Any]], side: str) -> Optional[str]:
    """Explain an answer without zones, or without zones on one side of the price."""
    if not zones:
        return "No levels of enough kinds lie together. A wider tolerance or min_source_families=1 shows more."
    if side in _ROLE_BY_SIDE:
        return None
    for role in ("above", "below"):
        if any(zone["role"] == role for zone in shown):
            continue
        if any(zone["role"] == role for zone in zones):
            return f"No zone {role} the price is among the nearest; a larger max_levels shows more."
        return f"No zone {role} the price."
    return None
