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
    if "native_multiscale_overlap" in config:
        overlap = config["native_multiscale_overlap"]
        if isinstance(overlap, bool) or not .2 <= (coerce_finite_float(overlap) or 0.) <= .9:
            return "native_multiscale_overlap must be between 0.2 and 0.9."
    if "native_scales" in config and "native_scale_factors" in config:
        return "Supply only one of native_scale_factors and native_scales."
    for key in ("native_scales", "native_scale_factors"):
        if key not in config:
            continue
        factors = config[key]
        if isinstance(factors, str):
            factors = factors.replace(";", ",").split(",")
        if not isinstance(factors, (list, tuple)) or not factors or any(
            isinstance(value, bool) or (coerce_finite_float(value) or 0.) <= 0 for value in factors
        ):
            return f"{key} must contain positive finite numbers."
    for key in ("stock_bars_left", "stock_bars_right"):
        if key in config:
            try:
                if exact_integer(config[key]) > 0:
                    continue
            except ValueError:
                pass
            return f"{key} must be a positive integer."
    return None


def _related(left: Mapping[str, Any], right: Mapping[str, Any], threshold: float) -> bool:
    # Some detectors include the breakout, others only the peaks. Accept a
    # near-contained interval even when its intersection/union is small.
    span = left["start_index"], left["end_index"], right["start_index"], right["end_index"]
    return interval_overlap_ratio(*span) >= threshold or interval_containment_ratio(*span) >= .9


def _consensus(found: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The most advanced version of a shape, the latest if there are several, and who found the shape. Everything
    comes from one version, so that no completed row lacks its break."""
    def rank(item: tuple[str, dict[str, Any]]) -> tuple[int, int, int, str]:
        engine, row = item
        return _STATE_ORDER.get(row["status"], 0), -row["end_index"], row["start_index"], engine

    _, row = min(found, key=rank)
    return {**row, "source_engines": sorted({engine for engine, _ in found})}


def merge_classic_ensemble(
    engine_patterns: Mapping[str, list[dict[str, Any]]], overlap_threshold: float = .5
) -> list[dict[str, Any]]:
    """One row per shape, latest first. Patterns with the same name are one shape if their bars overlap, directly or
    through others, whatever the order of the engines."""
    named: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for engine, patterns in engine_patterns.items():
        for row in patterns:
            named.setdefault(row["name"], []).append((engine, row))
    merged = []
    for found in named.values():
        related = np.array([[_related(left, right, overlap_threshold) for _, right in found] for _, left in found])
        count, labels = connected_components(related, directed=False)
        merged += [_consensus([item for item, own in zip(found, labels) if own == label]) for label in range(count)]
    return sorted(merged, key=lambda row: (-row["end_index"], row["start_index"], row["name"]))
