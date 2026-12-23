"""First exit of a Brownian bridge conditional on both sampled endpoints."""

import math
from typing import Any

import numpy as np


def bridge_mode(params: dict[str, Any]) -> str:
    """Requested bridge; adaptive by default.

    Drawing the two barriers independently misstates first-hit odds by up to 0.14
    when both lie within about one bar's volatility. ``adaptive`` uses the exact
    joint law wherever that matters and the cheaper draw where it does not.
    """
    mode = params.get("bridge_mode", "adaptive")
    if mode not in ("independent", "adaptive", "joint"):
        raise ValueError("bridge_mode must be independent, adaptive or joint.")
    return mode


def uses_joint(mode: str, tp: float, sl: float, sigma: float) -> bool:
    return mode == "joint" or (mode == "adaptive" and abs(math.log(tp / sl)) <= 6 * sigma)


def _first_edge(x: np.ndarray, y: np.ndarray, width: float) -> np.ndarray:
    """Distances from the edge in sigma units, with 0 < x < width.

    Convolving each image's first-exit flux with free propagation from
    that edge to y gives a Gaussian of distance |x+2kw|+|y|. Divide by
    the endpoint density to condition on y. Drift cancels in this ratio.
    """
    direct = np.abs(y - x)
    remainder = np.abs(y)
    # k=0 reduces to the familiar one-sided crossing probability.
    p = np.exp(-2 * x * np.maximum(y, 0))
    radius = 1 + math.ceil(5 / width)
    if radius > 2048:
        raise ValueError("Barriers too close for joint bridge precision; use a finer timeframe.")
    for k in range(1, radius + 1):
        for sign in (-1, 1):
            distance = 2 * k * width + sign * x + remainder
            p += sign * np.exp(-0.5 * (distance - direct) * (distance + direct))
    return np.clip(p, 0, 1)


def joint_hits(
    logs: np.ndarray, tp: float, sl: float, sigma: float, uniform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one of lower first, upper first or survive, including gap endpoints."""
    low, high = sorted((math.log(tp), math.log(sl)))
    width = (high - low) / sigma
    starts, ends = logs[:, :-1], logs[:, 1:]
    inside = (starts > low) & (starts < high)
    x, y = (starts[inside] - low) / sigma, (ends[inside] - low) / sigma
    lower = _first_edge(x, y, width)
    upper = _first_edge(width - x, width - y, width)
    # Endpoints outside force *an* exit, not necessarily the nearer one first.
    total = np.where((y <= 0) | (y >= width), 1.0, lower + upper)
    u = uniform[inside]
    low_hit = np.zeros_like(inside)
    high_hit = np.zeros_like(inside)
    low_hit[inside] = u < lower
    high_hit[inside] = (u >= lower) & (u < total)
    return (high_hit, low_hit) if tp > sl else (low_hit, high_hit)
