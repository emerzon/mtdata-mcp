"""Shared calculations for combining classic detectors and native scales."""

import math
import sys
from collections.abc import Iterable, Mapping
from typing import Any

from ..utils.coercion import (
    UNPARSED_BOOL,
    coerce_finite_float,
    exact_integer,
    parse_bool_like,
)
from .common import interval_containment_ratio, interval_overlap_ratio
from .enrichment import observed_confidence

_Detection = tuple[str, dict[str, Any]]


def classic_engine_config_error(config: Mapping[str, Any]) -> str | None:
    """Check settings owned by engine adapters rather than ClassicDetectorConfig."""
    if "native_multiscale" in config:
        flag = config["native_multiscale"]
        if parse_bool_like(flag) is UNPARSED_BOOL or (not isinstance(flag, str) and flag not in (0, 1)):
            return "native_multiscale must be a boolean."
    if "native_multiscale_overlap" in config:
        overlap = observed_confidence(config["native_multiscale_overlap"])
        if overlap is None or not .2 <= overlap <= .9:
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


def normalized_weights(engines: Iterable[str], weights: Mapping[str, float]) -> dict[str, float]:
    """Normalize within the participating engines without overflowing the sum."""
    participating = {engine: weights.get(engine, 1.0) for engine in engines}
    peak = max(participating.values(), default=0.0)
    if peak <= 0:
        return {}
    scaled = {engine: value / peak for engine, value in participating.items()}
    total = math.fsum(scaled.values())
    return {engine: value / total for engine, value in scaled.items()}


def classic_observation(row: Any) -> dict[str, Any] | None:
    """Only measured confidence and an ordered bar span can support a consensus."""
    if not isinstance(row, dict) or not str(row.get("name") or "").strip():
        return None
    try:
        start = exact_integer(row.get("start_index"))
        end = exact_integer(row.get("end_index"))
    except ValueError:
        return None
    confidence = observed_confidence(row.get("confidence"))
    if not 0 <= start <= end <= sys.maxsize or confidence is None:
        return None
    return {**row, "start_index": start, "end_index": end, "confidence": confidence}


def _related(left: dict[str, Any], right: dict[str, Any], threshold: float) -> bool:
    # Some detectors include the breakout, others only the peaks. Accept a
    # near-contained interval even when its intersection/union is small.
    span = left["start_index"], left["end_index"], right["start_index"], right["end_index"]
    return interval_overlap_ratio(*span) >= threshold or interval_containment_ratio(*span) >= .9


def _components(rows: list[_Detection], threshold: float) -> list[list[_Detection]]:
    groups: list[list[_Detection]] = []
    for engine, row in rows:
        # A late bridge joins *all* matching components. Compare individual
        # spans, never the growing hull, which could cover an unrelated gap.
        component = [(engine, row)]
        separate = []
        for group in groups:
            if any(_related(row, member, threshold) for _, member in group):
                component.extend(group)
            else:
                separate.append(group)
        separate.append(component)
        groups = separate
    return groups


def _consensus(group: list[_Detection], weights: Mapping[str, float]) -> dict[str, Any]:
    # Each engine votes once, with its strongest (then latest) detection.
    by_engine = {}
    for engine, row in sorted(
        group, key=lambda item: (
            -item[1]["confidence"], -item[1]["end_index"], item[1]["start_index"], item[0],
        ),
    ):
        by_engine.setdefault(engine, row)
    anchor = dict(next(iter(by_engine.values())))
    engines = sorted(by_engine)
    effective = normalized_weights(engines, weights)
    confidences = {engine: by_engine[engine]["confidence"] for engine in engines}
    score = math.fsum(confidences[engine] * effective[engine] for engine in engines)
    statuses = {str(row.get("status") or "").strip().lower() for row in by_engine.values()}
    if statuses & {"completed", "confirmed"}:
        anchor["status"] = "completed"
    elif statuses & {"forming", "developing", "fallback"}:
        anchor["status"] = "forming"
    else:
        anchor["status"] = "detected"
    anchor["confidence"] = min(1., score)
    anchor["support_count"] = len(engines)
    anchor["source_engines"] = engines
    details = anchor.get("details")
    anchor["details"] = {
        **(details if isinstance(details, dict) else {}),
        "engine_confidences": confidences, "consensus_support": len(engines),
    }
    return anchor


def merge_classic_ensemble(
    engine_patterns: Mapping[str, list[dict[str, Any]]],
    weights: Mapping[str, float],
    overlap_threshold: float = .5,
) -> list[dict[str, Any]]:
    """Group overlapping structures by name independently of detector order."""
    named: dict[str, list[_Detection]] = {}
    for engine, patterns in engine_patterns.items():
        weight = weights.get(engine, 1.0)
        if not math.isfinite(weight) or weight <= 0 or isinstance(weight, bool):
            continue
        for pattern in patterns:
            if row := classic_observation(pattern):
                key = str(row["name"]).strip().casefold()
                named.setdefault(key, []).append((engine, row))
    merged = [
        _consensus(group, weights)
        for name in sorted(named)
        for group in _components(named[name], overlap_threshold)
    ]
    return sorted(merged, key=lambda row: (
        -row["support_count"], -row["confidence"], -row["end_index"], row["start_index"],
    ))
