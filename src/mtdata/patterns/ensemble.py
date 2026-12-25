"""Chart patterns that several searches found: other engines, or the same search with other swing sizes."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components

from ..utils.coercion import (
    UNPARSED_BOOL,
    coerce_finite_float,
    exact_integer,
    parse_bool_like,
)
from .common import interval_containment_ratio, interval_overlap_ratio

# A shape that broke says more than one that still forms, and that says more than one that never broke
_STATE_ORDER = {"forming": 1, "expired": 2}


def classic_engine_config_error(config: Mapping[str, Any]) -> str | None:
    """Check settings owned by engine adapters rather than ClassicDetectorConfig."""
    if "native_multiscale" in config:
        flag = config["native_multiscale"]
        if parse_bool_like(flag) is UNPARSED_BOOL or (not isinstance(flag, str) and flag not in (0, 1)):
            return "native_multiscale must be a boolean."
    if "native_scales" in config and "native_scale_factors" in config:
        return "Supply only one of native_scale_factors and native_scales."
    for key in ("native_scales", "native_scale_factors"):
        if key not in config:
            continue
        factors = config[key]
        if isinstance(factors, str):
            factors = factors.replace(";", ",").split(",")
        if not isinstance(factors, (list, tuple)) or not factors or any(
            isinstance(value, bool) or not .3 <= (coerce_finite_float(value) or 0.) <= 3. for value in factors
        ):
            return f"{key} must contain numbers from 0.3 to 3."
    for key in ("stock_bars_left", "stock_bars_right"):
        if key in config:
            try:
                if exact_integer(config[key]) > 0:
                    continue
            except ValueError:
                pass
            return f"{key} must be a positive integer."
    return None


def _related(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Whether two rows show the same shape: they share most turning points, or most bars if one of them names none."""
    if "points" in left and "points" in right:
        turns, others = ({(point["date"], point["price"]) for point in row["points"]} for row in (left, right))
        return 2 * len(turns & others) > min(len(turns), len(others))
    # Some engines include the bars up to the break, others only those between the peaks
    span = left["start_index"], left["end_index"], right["start_index"], right["end_index"]
    return interval_overlap_ratio(*span) >= .5 or interval_containment_ratio(*span) >= .9


def _consensus(found: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The most advanced version of a shape and who found the shape. Everything comes from one version, so that no
    completed row lacks its break. Of several in the same state ours comes first, because the others name no prices,
    then the latest."""
    def rank(item: tuple[str, dict[str, Any]]) -> tuple[int, bool, int, int, str]:
        engine, row = item
        return _STATE_ORDER.get(row["status"], 0), "points" not in row, -row["end_index"], row["start_index"], engine

    _, row = min(found, key=rank)
    return {**row, "source_engines": sorted({engine for engine, _ in found})}


def merge_classic_ensemble(engine_patterns: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One row per shape, latest first. Rows with the same name are joined directly or through others, whatever the
    order of the engines."""
    named: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for engine, patterns in engine_patterns.items():
        for row in patterns:
            named.setdefault(row["name"], []).append((engine, row))
    merged = []
    for found in named.values():
        related = np.array([[_related(left, right) for _, right in found] for _, left in found])
        count, labels = connected_components(related, directed=False)
        merged += [_consensus([item for item, own in zip(found, labels) if own == label]) for label in range(count)]
    return sorted(merged, key=lambda row: (-row["end_index"], row["start_index"], row["name"]))
