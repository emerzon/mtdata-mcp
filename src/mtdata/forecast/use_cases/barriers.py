"""Run the barrier tools for a request and shorten their answers."""

from __future__ import annotations

from typing import Any, Dict

from mtdata.forecast.barriers_shared import resolve_barrier_prob_method
from mtdata.forecast.requests import (
    ForecastBarrierOptimizeRequest,
    ForecastBarrierProbRequest,
)
from mtdata.forecast.use_cases.barrier_answers import pair_answer, search_answer
from mtdata.forecast.use_cases.compact import (
    _analysis_time_kwargs,
    _annotate_price_currency,
    _attach_analysis_time_window,
    _normalize_trader_detail,
)


def _shared_arguments(request: Any) -> Dict[str, Any]:
    names = ("symbol", "timeframe", "horizon", "direction")
    return {**{name: getattr(request, name) for name in names}, **_analysis_time_kwargs(request)}


def _round_trip_costs(request: Any) -> Dict[str, float]:
    """The costs in a request. Slippage and commission are per fill there, but for the round trip in ``params``."""
    each = {"slippage_bps": request.slippage_bps, "commission_bps": request.commission_bps_per_side}
    return {name: 2 * value for name, value in each.items() if value is not None}


def run_forecast_barrier_prob(
    request: ForecastBarrierProbRequest,
    *,
    barrier_hit_probabilities_impl: Any,
    barrier_closed_form_impl: Any,
) -> Dict[str, Any]:
    method, method_requested, auto_reason = resolve_barrier_prob_method(request.method, request.barrier.kind)
    params = dict(request.params or {})
    annual = {name: getattr(request, name) for name in ("mu", "sigma") if getattr(request, name) is not None}
    if annual.keys() & params.keys():
        return {"error": "Supply mu and sigma only once.", "error_code": "invalid_input"}
    arguments = {**_shared_arguments(request), "params": {**params, **annual}}
    if method == "closed_form":
        result = barrier_closed_form_impl(**arguments, barrier=request.barrier_level)
        unit = "price"
    else:
        result = barrier_hit_probabilities_impl(
            **arguments, method=method, same_bar_policy=request.same_bar_policy, **request.barrier_kwargs(),
            entry=request.entry.model_dump(exclude_unset=True, exclude_none=True) if request.entry else None,
            **_round_trip_costs(request),
        )
        unit = request.barrier.unit
    if result.get("error"):
        return result
    # Prices of the levels are in the answer anyway.
    distances = {} if unit == "price" else request.barrier_kwargs()
    result = {**result, "barrier_unit": unit, **distances}
    if auto_reason:
        result = {**result, "method_requested": method_requested, "auto_reason": auto_reason}
    result = _attach_analysis_time_window(_annotate_price_currency(result, request.symbol), request)
    return pair_answer(result, _normalize_trader_detail(request.detail))


def run_forecast_barrier_optimize(
    request: ForecastBarrierOptimizeRequest,
    *,
    parse_kv_or_json: Any,
    barrier_optimize_impl: Any,
) -> Dict[str, Any]:
    params = dict(parse_kv_or_json(request.params) or {})
    given = _round_trip_costs(request) | ({} if request.spread_bps is None else {"spread_bps": request.spread_bps})
    for name, round_trip in given.items():
        if params.setdefault(name, round_trip) != round_trip:
            option = "commission_bps_per_side" if name == "commission_bps" else name
            return {
                "error": (
                    f"Conflicting {option}: {getattr(request, option):g} means {round_trip:g} for a round trip, but "
                    f"params.{name} is {params[name]}. Use only one of them."
                ),
                "error_code": "invalid_input",
            }
    result = barrier_optimize_impl(
        **_shared_arguments(request), method=request.method, mode=request.mode, objective=request.objective,
        params=params, top_k=request.top_k,
        entry=request.entry.model_dump(exclude_unset=True, exclude_none=True) if request.entry else None,
        same_bar_policy=request.same_bar_policy, viable_only=request.viable_only, grid_style=request.grid_style,
        preset=request.preset, search_profile=request.search_profile, min_ev=request.min_ev,
        min_edge=request.min_edge, min_kelly=request.min_kelly,
    )
    if result.get("error"):
        return result
    result = _attach_analysis_time_window(_annotate_price_currency(result, request.symbol), request)
    return search_answer(
        result, _normalize_trader_detail(request.detail), alternatives=request.top_k is not None,
    )
