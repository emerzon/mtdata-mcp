"""Diagnostics for finite barrier searches."""

import math
from typing import Any


def boundary_check(
    best: dict[str, Any], grid: list[tuple[float, float]], expansion: float,
) -> tuple[dict[str, Any], list[tuple[float, float]]]:
    """Probe one step beyond a winning edge, without changing requested limits."""
    flags: dict[str, Any] = {}
    axes = []
    for index, key in enumerate(("tp", "sl")):
        low, high = min(x[index] for x in grid), max(x[index] for x in grid)
        value = float(best[key])
        axis = [value]
        for label, edge, sign in (("lower", low, -1), ("upper", high, 1)):
            hit = low < high and math.isclose(value, edge, abs_tol=1e-8)
            flags[f"{key}_at_{label}_bound"] = hit
            if hit and expansion:
                axis.append(value * (1 + sign * expansion))
        axes.append(axis)
    flags["at_boundary"] = any(flags.values())
    probes = [(t, s) for t in axes[0] for s in axes[1]][1:]
    return flags, probes
