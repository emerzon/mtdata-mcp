"""A shared evidence summary; never changes candidate ranking or execution gates."""

from typing import Any


def with_quality(out: dict[str, Any]) -> dict[str, Any]:
    """Summarize before detail filtering discards supporting diagnostics."""
    grid = "best" in out
    row = (out.get("best") or {}) if grid else out
    stability = out.get("stability") or {}
    boundary = out.get("boundary_analysis") or {}
    selection = out.get("model_selection") or {}
    robustness = out.get("statistical_robustness") or {}
    walk = robustness.get("walk_forward_oos") or {}
    seed = robustness.get("cross_seed_stability") or {}
    drift = robustness.get("drift_stress") or {}
    costs = out.get("trading_costs") or {}
    benchmark = out.get("analytic_reference") or {}
    widths = []
    for key in ("prob_tp_first", "prob_sl_first", "prob_win", "prob_loss", "prob_no_hit"):
        interval = row.get(f"{key}_ci95")
        if isinstance(interval, dict) and None not in (interval.get("low"), interval.get("high")):
            widths.append(interval["high"] - interval["low"])
    width = max(widths, default=None)
    quality = {
        "history_bars": out.get("history_bars_used"),
        "paths_scored": row.get("n_sims", out.get("paths_filled")),
        "max_probability_ci95_width": width,
        "window_stability": stability.get("classification", "not_tested"),
        "direction_consistent": stability.get("direction_consistent"),
        "seed_stable": seed.get("stable"),
        "drift_worst_ev": drift.get("worst_ev"),
        "scenario_worst_ev": row.get("worst_case_ev"),
        "at_boundary": boundary.get("at_boundary"),
        "boundary_sensitive": boundary.get("boundary_sensitive"),
        "model_selection": selection.get("status", "not_tested"),
        "selection_samples": selection.get("steps"),
        "walk_forward_folds": walk.get("folds_completed"),
        "walk_forward_ev": walk.get("mean_realized_ev"),
        "analytic_max_difference": benchmark.get("max_absolute_difference"),
        "costs_complete": costs.get("complete"),
    }
    flags = []
    if out.get("status") == "no_fills":
        flags.append("no_fills")
    elif grid and not row:
        flags.append("no_candidate")
    if width is not None and width > 0.10:
        flags.append("wide_sampling_interval")
    if stability.get("direction_consistent") is False:
        flags.append("direction_reversal")
    if stability.get("classification") in ("unstable", "highly_unstable"):
        flags.append("window_sensitive")
    if seed.get("stable") is False:
        flags.append("seed_test_incomplete" if seed.get("error") else "seed_sensitive")
    if boundary.get("at_boundary"):
        flags.append("boundary_sensitive" if boundary.get("boundary_sensitive") else "grid_boundary")
    if selection.get("status") == "fallback":
        flags.append("selection_fallback")
    if walk.get("error"):
        flags.append("holdout_incomplete")
    if row.get("prob_no_hit", 0) > 0.5:
        flags.append("mostly_timeouts")
    if costs.get("complete") is False:
        flags.append("costs_incomplete")
    if any((v is not None and v < 0) for v in (drift.get("worst_ev"), row.get("worst_case_ev"))):
        flags.append("stress_loss")
    if (out.get("ensemble") or {}).get("degraded"):
        flags.append("ensemble_degraded")
    for name in ("ev_timeout_dominated", "phantom_profit_risk", "post_selection_ev_negative",
                 "walk_forward_ev_negative", "simulation_precision_unresolved"):
        if row.get(name) or out.get(name):
            flags.append(name)
    if grid and row and out.get("mathematically_viable") is False:
        flags.append("non_viable")
    status = "unavailable" if out.get("status") == "no_fills" or (grid and not row) else (
        "caution" if flags else "no_flags"
    )
    out["quality"] = {key: value for key, value in quality.items() if value is not None}
    out["assessment"] = {
        "status": status, "flags": flags,
        "scope": out.get("analysis_mode") or ("selected_pair" if grid else "barrier_probability"),
        "execution_blockers": list(dict.fromkeys([
            *(out.get("execution_blockers") or []), *(out.get("trade_gate_reasons") or []),
        ])),
    }
    return out
