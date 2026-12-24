"""How a finite search of TP/SL pairs depends on its assumptions and its limits."""

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import KDTree


def add_scenario_scores(scored: pd.DataFrame, scenarios: pd.DataFrame, *, penalty: float) -> pd.DataFrame:
    """Compare identical pairs in several scenarios; never drop a losing scenario from a mean.

    Without a trend every pair loses exactly its costs. That scenario counts in the average,
    but a minimum over it could only be positive by mistake.
    """
    average, scatter = scenarios.mean(axis=1), scenarios.std(axis=1, ddof=0)
    return scored.assign(
        robust_ev=average - penalty * scatter,
        worst_case_ev=scenarios.drop(columns="zero_drift", errors="ignore").min(axis=1),
        ev_lower_bound=scored["ev"] - 1.96 * scored["ev_se"],
        scenario_ev=scenarios.to_dict("records"),
    )


def add_neighborhood_score(scored: pd.DataFrame, *, penalty: float) -> pd.DataFrame:
    """Mark down pairs whose neighbors do worse. It takes all pairs at once, or some would lack their neighbors."""
    # Relative distance keeps the neighborhood invariant to tick/percent units.
    points = np.log(scored[["tp", "sl"]].to_numpy())
    _, nearest = KDTree(points).query(points, k=min(5, len(points)))
    local = scored["robust_ev"].to_numpy()[np.reshape(nearest, (len(points), -1))]
    return scored.assign(
        stability_adjusted_ev=np.minimum(scored["robust_ev"], local.mean(axis=1)) - penalty * local.std(axis=1),
    )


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
            hit = low < high and math.isclose(value, edge, rel_tol=1e-3)
            flags[f"{key}_at_{label}_bound"] = hit
            if hit and expansion:
                axis.append(value * (1 + sign * expansion))
        axes.append(axis)
    flags["at_boundary"] = any(flags.values())
    probes = [(t, s) for t in axes[0] for s in axes[1]][1:]
    return flags, probes
