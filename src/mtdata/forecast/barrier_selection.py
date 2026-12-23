"""Compare barrier models on a common, chronological calibration experiment."""

from typing import Any

import numpy as np
import pandas as pd

from .barrier_backtest import volatility_regime, walk_forward
from .barrier_constants import (
    AUTO_BARRIER_CANDIDATES,
    AUTO_BARRIER_METHOD,
    AUTO_BARRIER_REASON,
    BARRIER_METHOD_SIM_PARAM_KEYS,
)
from .barrier_metrics import probability_scores
from .requests import ForecastBarrierBacktestRequest


def model_scores(rows: list[dict[str, Any]], regime: str, *, neutral: bool) -> dict[str, Any]:
    """Penalize miscalibration and variation between chronological halves."""
    scores = probability_scores(rows, neutral=neutral)
    classes = tuple(scores["frequencies"])
    losses = np.array([
        sum((row["probabilities"][key] - int(row["outcome"] == key)) ** 2 for key in classes)
        for row in rows
    ])
    early, late = np.array_split(losses, 2)
    stability = float(abs(early.mean() - late.mean()))
    local = losses[[row["regime"] == regime for row in rows]]
    local_loss = float(local.mean()) if len(local) >= 15 else None
    brier = scores["brier_score"]
    blended = brier if local_loss is None else 0.75 * brier + 0.25 * local_loss
    return {
        **{key: scores[key] for key in ("brier_score", "brier_skill", "log_loss", "ece", "brier_se")},
        "regime_samples": len(local), "regime_brier": local_loss, "half_brier_gap": stability,
        "penalized_loss": blended + 0.25 * (scores["ece"] + stability) + 0.05 * scores["log_loss"],
    }


def compare_models(
    frame: pd.DataFrame, *, symbol: str, timeframe: str, direction: str, horizon: int,
    barrier: dict[str, Any], same_bar_policy: str, params: dict[str, Any], methods: list[str],
) -> dict[str, Any]:
    """Compute evidence locally; never accept user-supplied accuracy claims."""
    lookback = 250
    steps = min(60, max(0, (len(frame) - lookback) // horizon))
    report: dict[str, Any] = {
        "basis": "non_overlapping_walk_forward", "lookback": lookback, "steps": steps,
        "horizon": horizon, "barrier": barrier, "status": "fallback", "scores": {},
    }
    if steps < 50 or not {"open", "high", "low", "close"}.issubset(frame):
        return {**report, "reason": "insufficient_completed_ohlc"}
    if len(methods) < 2 or any(m not in BARRIER_METHOD_SIM_PARAM_KEYS for m in methods):
        return {**report, "reason": "need_two_or_more_explicit_models"}
    regime = volatility_regime(frame["close"].to_numpy(dtype=float)[-lookback:])
    report["regime"] = regime
    scores = report["scores"]
    for method in methods:
        try:
            request = ForecastBarrierBacktestRequest(
                symbol=symbol, timeframe=timeframe, direction=direction, method=method,
                horizon=horizon, steps=steps, lookback=lookback, n_sims=500,
                same_bar_policy=same_bar_policy, barrier=barrier,
                params={k: params[k] for k in BARRIER_METHOD_SIM_PARAM_KEYS[method] if k in params},
            )
            rows = walk_forward(request, frame)
            scores[method] = model_scores(rows, regime, neutral=same_bar_policy == "neutral")
        except (ValueError, RuntimeError, ImportError, np.linalg.LinAlgError) as exc:
            report.setdefault("errors", {})[method] = str(exc)
    if len(scores) != len(methods):
        return {**report, "reason": "incomplete_comparison"}
    winner = min(scores, key=lambda name: scores[name]["penalized_loss"])
    if scores[winner]["brier_skill"] <= 0:
        return {**report, "reason": "no_skill_over_base_rate"}
    return {**report, "status": "validated", "selected": winner}


def select_auto(
    frame: pd.DataFrame, *, params: dict[str, Any], **experiment: Any,
) -> tuple[str, str, dict[str, Any] | None]:
    """Model for ``method=auto``, the reason for it, and any walk-forward evidence."""
    mode = params.get("selection_mode", "heuristic")
    if mode == "heuristic":
        return AUTO_BARRIER_METHOD, AUTO_BARRIER_REASON, None
    if mode != "walk_forward":
        raise ValueError("selection_mode must be heuristic or walk_forward.")
    evidence = compare_models(
        frame, params=params, methods=list(AUTO_BARRIER_CANDIDATES), **experiment,
    )
    if evidence.get("selected"):
        return evidence["selected"], "auto: lowest penalized walk-forward loss", evidence
    return AUTO_BARRIER_METHOD, AUTO_BARRIER_REASON, evidence


def performance_weights(evidence: dict[str, Any]) -> dict[str, float]:
    """Soft minimum, shrunk 20% toward equal weighting for a short sample."""
    if evidence.get("status") != "validated":
        return {}
    scores = evidence["scores"]
    losses = np.array([s["penalized_loss"] for s in scores.values()])
    scaled = np.exp(-(losses - losses.min()) / 0.1)
    weights = 0.8 * scaled / scaled.sum() + 0.2 / len(losses)
    return dict(zip(scores, weights.tolist()))
