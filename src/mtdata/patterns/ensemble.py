"""Shared calculations for combining classic detectors and native scales."""

import math
from collections.abc import Iterable, Mapping


def normalized_weights(engines: Iterable[str], weights: Mapping[str, float]) -> dict[str, float]:
    """Normalize within the participating engines without overflowing the sum."""
    participating = {engine: weights.get(engine, 1.0) for engine in engines}
    peak = max(participating.values(), default=0.0)
    if peak <= 0:
        return {}
    scaled = {engine: value / peak for engine, value in participating.items()}
    total = math.fsum(scaled.values())
    return {engine: value / total for engine, value in scaled.items()}
