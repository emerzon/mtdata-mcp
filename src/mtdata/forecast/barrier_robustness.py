"""Diagnostics for finite barrier searches."""

import math
from typing import Any

import numpy as np

ROBUST_OBJECTIVES = frozenset({"robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev"})


def score_scenarios(
    rows: list[dict[str, Any]], scenarios: dict[str, list[dict[str, Any]]], *,
    penalty: float, extra_cost: float, objective: str,
) -> None:
    """Compare identical geometries; never drop a losing scenario from a mean."""
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("robust_penalty must be finite and nonnegative.")
    lookup = {
        name: {(r["tp"], r["sl"]): r["ev"] for r in sample}
        for name, sample in scenarios.items()
    }
    for row in rows:
        key = row["tp"], row["sl"]
        estimates = {"base": row["ev"], "double_cost": row["ev"] - extra_cost}
        estimates.update({name: values[key] for name, values in lookup.items()})
        values = np.array(list(estimates.values()))
        row.update(
            scenario_ev=estimates, robust_ev=float(values.mean() - penalty * values.std()),
            worst_case_ev=float(values.min()), ev_lower_bound=row["ev"] - 1.96 * row["ev_se"],
        )
    if objective == "stability_adjusted_ev":
        score_neighborhood(rows, penalty)
    for row in rows:
        row["robust_viable"] = row[objective] > 0


def score_neighborhood(rows: list[dict[str, Any]], penalty: float) -> None:
    """Use a common neighborhood across the original and refined grids."""
    if len(rows) > 4096:
        raise ValueError("Use at most 4096 candidates for neighborhood ranking.")
    # Relative distance keeps the neighborhood invariant to tick/percent units.
    rows = sorted(rows, key=lambda row: (row["tp"], row["sl"]))
    coords = np.log([[r["tp"], r["sl"]] for r in rows])
    scores = np.array([r["robust_ev"] for r in rows])
    for point, row in zip(coords, rows):
        distance = np.sum((coords - point) ** 2, axis=1)
        local = scores[np.argsort(distance, kind="stable")[:5]]
        row["stability_adjusted_ev"] = float(min(row["robust_ev"], local.mean()) - penalty * local.std())
        row["robust_viable"] = row["stability_adjusted_ev"] > 0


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
