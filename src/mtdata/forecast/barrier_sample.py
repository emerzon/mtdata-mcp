"""Training-slice-only barrier scoring. No terminal or live quote access."""

from typing import Any

import numpy as np

from ..utils.barriers import resolve_same_bar_probabilities
from .barrier_bridge import bridge_mode, joint_hits, uses_joint
from .barrier_calibration import path_inputs
from .barrier_outcomes import (
    barrier_path_payoffs,
    classify_hit_masks,
    evaluate_barrier_path_outcomes,
)
from .barriers_shared import (
    _brownian_bridge_hits,
    _prepare_brownian_bridge_draws,
    run_barrier_method_simulations,
)
from .common import annualization_context


def score_sample(
    prices: np.ndarray, *, method: str, params: dict[str, Any], symbol: str, timeframe: str,
    anchor: float, tp: float, sl: float, horizon: int, seed: int, n_sims: int,
    same_bar_policy: str, times: Any = None, seed_count: int = 1, antithetic: bool | None = None,
) -> dict[str, float]:
    """Estimate first-hit probabilities for one fixed geometry and historical prefix."""
    long = tp > anchor
    if not min(tp, sl) < anchor < max(tp, sl) or min(tp, sl) <= 0:
        raise ValueError("Sample anchor must be between positive barriers.")
    calibration = path_inputs(method, params, prices, symbol, timeframe, times, horizon=horizon)
    bars_per_year = None
    if method == "heston":
        bars_per_year, _ = annualization_context(timeframe, symbol, observed_times=times, observed_timeframe=timeframe)
    sims = run_barrier_method_simulations(
        method, prices, horizon=horizon, n_sims=n_sims, seed=seed, params=params,
        path_inputs=calibration, heston_bars_per_year=bars_per_year, seed_count=seed_count, antithetic=antithetic,
    )
    if not sims:
        raise ValueError(f"Unsupported sample method: {method}")
    paths, enabled, sigma, log_paths, u_tp, u_sl = _prepare_brownian_bridge_draws(
        np.vstack([sim["price_paths"] for sim in sims]) if len(sims) > 1 else sims[0]["price_paths"],
        calibration_prices=prices, last_price_close=prices[-1],
        reference_price=anchor, bb_enabled=method == "mc_gbm_bb", seed_base=seed,
        simulation_sigma=calibration.get("sigma"),
    )
    if enabled and uses_joint(bridge_mode(params), tp, sl, sigma):
        outcomes = classify_hit_masks(*joint_hits(log_paths, tp, sl, sigma, u_tp))
    else:
        tp_hits = sl_hits = None
        if enabled:
            tp_hits = _brownian_bridge_hits(log_paths, np.log(tp), sigma, direction="up" if long else "down", uniform=u_tp)
            sl_hits = _brownian_bridge_hits(log_paths, np.log(sl), sigma, direction="down" if long else "up", uniform=u_sl)
        outcomes = evaluate_barrier_path_outcomes(
            paths, tp_trigger=tp, sl_trigger=sl, direction="long" if long else "short",
            extra_tp_hits=tp_hits, extra_sl_hits=sl_hits,
        )
    probs = resolve_same_bar_probabilities(
        tp_strict=float(outcomes.wins.mean()), sl_strict=float(outcomes.losses.mean()),
        same_bar=float(outcomes.ties.mean()), no_hit=float(outcomes.unresolved.mean()),
        policy=same_bar_policy,
    )
    values = {k: probs[k] for k in ("prob_tp_first", "prob_sl_first", "prob_no_hit", "prob_same_bar")}
    payoffs = barrier_path_payoffs(
        paths, outcomes, entry_price=anchor, direction="long" if long else "short", mode="pct",
        reward=100 * abs(tp / anchor - 1), risk=100 * abs(sl / anchor - 1), tick_size=None,
        cost_per_trade=0.0, same_bar_policy=same_bar_policy, fill_at_close=not enabled,
    )
    values["gross_ev_pct"] = float(payoffs.gross.mean())
    return values
