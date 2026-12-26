"""What the barrier tools show at each level of detail."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable

from mtdata.utils.coercion import round_significant

_PRICES = frozenset({
    "reference_price", "simulation_reference_price", "tp_price", "sl_price", "barrier", "entry_quote", "reference_bid",
    "reference_ask", "price", "invalidation_price",
})
_SIGNIFICANT_DIGITS = 4
_ODDS = ("prob_tp_first", "prob_sl_first", "prob_no_hit")
# A short answer starts with what was asked and what came out. The rest follows in this order.
_QUESTION = ("success", "symbol", "symbol_requested", "timeframe", "horizon", "direction")
_ORIGIN = (
    "method", "method_requested", "auto_reason", "calculation", "n_sims", "seed", "history_bars_used", "data_as_of",
    "warnings", "execution_blockers",
)
_FILLS = (
    "entry", "spread_source", "conditioning_note", "prob_fill", "prob_cancelled", "prob_expired", "median_fill_bars",
    "unconditional",
)
_DISTANCES = ("tp_pct", "sl_pct", "tp_ticks", "sl_ticks", "tp_pips", "sl_pips")
_SHORT_PAIR = (
    *_QUESTION, "status", "recommendation", "note", "verdict", "ev_pct", "ev_pct_se", "ev_without_trend_pct", "ev_basis", *_ODDS, "prob_se", "barrier_unit",
    *_DISTANCES, "tp_price", "sl_price", "reference_price", "reference_price_source", "trend", *_FILLS, "stability",
    "model_selection", *_ORIGIN,
)
_SHORT_LEVEL = (
    *_QUESTION, "barrier", "barrier_side", "prob_hit", "already_hit", "reference_price", "reference_price_source",
    "simulation_reference_price", "trend_pct_per_bar", "volatility_pct_per_bar", *_ORIGIN,
)
_SHORT_SEARCH = (
    *_QUESTION, "status", "status_reason", "recommendation", "note", "best", "distance_unit", "reference_price",
    "reference_price_source", "trend", "trading_costs", *_FILLS, "ev_per_order", "checks", "stability", "boundary_analysis",
    "ensemble", "model_selection", "objective", "candidates_evaluated", "candidates_viable", "constraints_applied",
    "ranked_candidates", "pareto_front", *_ORIGIN,
)
_SHORT_BEST = (
    "viable", "tp", "sl", "tp_price", "sl_price", *_ODDS, "ev", "ev_se", "ev_without_trend",
)
_SHORT_TREND = ("used_pct_per_bar", "needed_pct_per_bar", "past_pct_per_bar", "past_t_value")
_SHORT_COSTS = ("cost_per_trade", "spread_source", "assumed", "missing_assumptions")
_KEY_COLUMNS = ("tp", "sl", "rr", "tp_price", "sl_price", *_ODDS, "ev", "ev_se", "kelly", "mean_bars_in_trade")
_STANDARD_ROWS = 10
# With standard detail: series, notes on the age of the data and other forms of the same numbers are left out.
_FULL_ONLY = frozenset({
    "tp_hit_prob_by_t", "sl_hit_prob_by_t", "model_summary", "model_parameters", "history_window",
    "history_last_bar_open", "history_last_bar_open_epoch", "last_bar_open", "last_observation_close_time",
    "last_observation_close_epoch", "data_as_of_epoch", "stale_after_seconds", "freshness_basis",
    "freshness_age_metric", "bar_timestamp_basis", "input_bar_policy", "reference_price_time_epoch",
    "reference_live_max_age_seconds", "reference_symbol_info_tick_time_epoch", "reference_stream_tick_time_epoch",
    "reference_quote_source", "reference_quote_source_state", "reference_freshness_state", "history_policy_ok",
})
_COLUMN_NOTE = (
    "kelly is the position value per unit of equity that grows an account fastest under this model, not a share of "
    "equity at risk. ev_cond, kelly_cond, profit_factor and edge_vs_breakeven only count trades that reach a level. "
    "They leave out the trades that are closed at the horizon, which lose most when the target is nearer than the stop."
)


def rounded(answer: Dict[str, Any]) -> Dict[str, Any]:
    """Prices with the digits of the symbol, odds with four decimals, other numbers with four significant digits."""
    digits = answer.get("price_precision")

    def value_of(key: str, value: Any) -> Any:
        if isinstance(value, dict):
            return row_of(value)
        if isinstance(value, (list, tuple)):
            return [value_of(key, item) for item in value]
        if not isinstance(value, float) or key.endswith("_epoch"):
            return value
        if not math.isfinite(value):
            return None
        if key in _PRICES:
            return round(value, 8 if digits is None else digits)
        if key.startswith("prob_"):
            return round(value, 4)
        # What remains of a zero after a calculation, such as 3e-15, is a zero. Adding one turns -0.0 into it.
        return round_significant(round(value, 12), _SIGNIFICANT_DIGITS) + 0.0

    def row_of(row: Dict[str, Any]) -> Dict[str, Any]:
        out = {str(key): value_of(str(key), value) for key, value in row.items()}
        if all(isinstance(out.get(name), float) for name in _ODDS):
            # Rounded shares have to add up to one.
            out["prob_no_hit"] = round(max(0.0, 1 - out["prob_tp_first"] - out["prob_sl_first"]), 4)
        return out

    return row_of(answer)


def _picked(answer: Dict[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    return {name: answer[name] for name in names if answer.get(name) not in (None, "", [], {})}


def _short(answer: Dict[str, Any], names: Iterable[str], *, best: Iterable[str] = _SHORT_BEST) -> Dict[str, Any]:
    parts = {"best": best, "trend": _SHORT_TREND, "trading_costs": _SHORT_COSTS}
    return {
        name: _picked(value, parts[name]) if name in parts else value for name, value in _picked(answer, names).items()
    }


def pair_answer(answer: Dict[str, Any], detail: str) -> Dict[str, Any]:
    """Odds of a TP/SL pair or of one level."""
    answer = rounded(answer)
    if detail == "full":
        return {**answer, "detail": detail}
    if detail == "standard":
        return {**{key: value for key, value in answer.items() if key not in _FULL_ONLY}, "detail": detail}
    return _short(answer, _SHORT_LEVEL if "prob_hit" in answer else _SHORT_PAIR)


def search_answer(answer: Dict[str, Any], detail: str, *, alternatives: bool) -> Dict[str, Any]:
    """The best pair of a search. ``alternatives`` keeps the other pairs in a short answer as well."""
    answer = rounded(answer)
    if detail == "full":
        return {**answer, "column_note": _COLUMN_NOTE, "detail": detail}
    objective = answer.get("objective", "ev")
    # Whatever the pairs were ranked by belongs to them.
    ranked_by = (objective, *(answer.get("optuna") or {}).get("pareto_objectives", ()))
    for name, count in (("ranked_candidates", None if alternatives else _STANDARD_ROWS), ("pareto_front", None)):
        rows = (answer.get(name) or [])[:count]
        answer[name] = [_picked(row, dict.fromkeys((*_KEY_COLUMNS, *ranked_by))) for row in rows]
    if detail == "standard":
        shown = {key: value for key, value in answer.items() if key not in _FULL_ONLY and value not in (None, [], {})}
        return {**shown, "column_note": _COLUMN_NOTE, "detail": detail}
    if not alternatives:
        del answer["ranked_candidates"]
    if objective == "ev":  # what the text of the answer talks about anyway
        answer.pop("objective", None)
    if "better_beyond" not in answer.get("boundary_analysis", {}):
        answer.pop("boundary_analysis", None)
    return _short(answer, _SHORT_SEARCH, best=dict.fromkeys((*_SHORT_BEST, *ranked_by)))
