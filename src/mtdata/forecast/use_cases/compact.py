from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mtdata.forecast.forecast_methods import get_forecast_methods_snapshot
from mtdata.forecast.forecast_validation import (
    forecast_calibration_blocked,
    forecast_history_blocked,
    matches_forecast_horizon,
)
from mtdata.forecast.observations import (
    FORECAST_PATH_FIELDS,
    FORECAST_ROW_KEYS,
    VOLATILITY_ESTIMATES,
    aligned_forecast_steps,
    forecast_observation_bounds,
    forecast_observation_path,
    forecast_price_interval,
    forecast_timestamp,
    scalar_volatility_row,
)
from mtdata.forecast.requests import ForecastBarrierProbRequest, ForecastGenerateRequest
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import attach_collection_contract
from mtdata.utils.coercion import coerce_finite_float as _finite_float
from mtdata.utils.coercion import finite_real
from mtdata.utils.freshness import format_age_seconds as _format_age_seconds
from mtdata.utils.freshness import format_freshness_label
from mtdata.utils.mt5 import price_digits_optional
from mtdata.utils.quote import positive_quote_value
from mtdata.utils.time import format_datetime_utc, parse_iso_utc

_FORECAST_DIRECTION_MIN_THRESHOLD_PCT = 0.05
_FORECAST_PARALLEL_SERIES_KEYS = (
    "forecast_epoch",
    "forecast_time",
    "forecast_price",
    "forecast_return",
    "forecast_target",
    "forecast_volatility",
    "forecast_bar_states",
    "forecast_market_status",
    "lower_price",
    "upper_price",
    "lower_return",
    "upper_return",
    "lower_target",
    "upper_target",
    "lower_volatility",
    "upper_volatility",
    "lower",
    "upper",
)
_BARRIER_LIVE_QUOTE_FRESHNESS_KEYS = (
    "reference_price_time",
    "reference_price_age_seconds",
    "reference_price_stale",
    "reference_usable_for_live",
)


def _format_forecast_time_utc(value: Any) -> Any:
    if value in (None, "") or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            parsed = datetime.fromtimestamp(float(value), timezone.utc)
        except Exception:
            return value
        precision = "seconds"
    else:
        text = str(value).strip()
        if "T" not in text and " " not in text:
            return value
        try:
            parsed = parse_iso_utc(text)
        except (ValueError, OverflowError):
            return value
        precision = "seconds" if parsed.second else "minutes"
    if parsed.microsecond:
        precision = "microseconds" if parsed.microsecond % 1000 else "milliseconds"
    return format_datetime_utc(parsed, timespec=precision)


def _normalize_forecast_time_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize every serialized forecast datetime to one UTC representation."""

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            normalized = {key: normalize(item) for key, item in value.items()}
            if "timezone" in normalized:
                normalized["timezone"] = "UTC"
            return normalized
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, tuple):
            return tuple(normalize(item) for item in value)
        if isinstance(value, str):
            return _format_forecast_time_utc(value)
        return value

    out = normalize(payload)
    if any(key in out for key in ("last_observation_time", "forecast_time")):
        out["timezone"] = "UTC"
    return out


def _normalize_trader_detail(value: Any, *, default: str = "compact") -> str:
    normalized = str(default if value is None else value).strip().lower()
    if normalized in {"summary"}:
        return "compact"
    if normalized == "full":
        return "full"
    if normalized == "standard":
        return "standard"
    return "compact"


def _requested_detail_label(value: Any, *, default: str = "compact") -> str:
    normalized = str(default if value is None else value).strip().lower()
    if normalized in {"compact", "standard", "summary", "full"}:
        return normalized
    return str(default)


def _symbol_price_currency(symbol: Any) -> Optional[str]:
    from mtdata.utils.mt5 import symbol_price_currency_for

    return symbol_price_currency_for(symbol)


def _output_symbol(payload: Dict[str, Any], request: Any) -> Any:
    return payload.get("symbol") or getattr(request, "symbol", None)


def _annotate_price_currency(payload: Dict[str, Any], symbol: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("error") or payload.get("price_currency"):
        return payload
    if str((payload.get("target") or {}).get("mode") or "") == "custom":
        return payload
    currency = _symbol_price_currency(payload.get("symbol") or symbol)
    if not currency:
        return payload
    out = dict(payload)
    out["price_currency"] = currency
    return out


def _forecast_display_points(payload: Dict[str, Any], quantity: str) -> List[float]:
    # Legacy providers can supply opaque step labels. Keep those for display;
    # directional evidence still requires verified timestamps.
    times = payload.get("forecast_time")
    if isinstance(times, list) and times and all(
        isinstance(t, str) and t.strip() and forecast_timestamp(t) is None for t in times
    ):
        if len(set(times)) != len(times):
            return []
        return forecast_observation_path(
            {k: v for k, v in payload.items() if k != "forecast_time"}, quantity=quantity, horizon=len(times),
        )
    return forecast_observation_path(payload, quantity=quantity)


def _forecast_display_bands(
    payload: Dict[str, Any],
) -> Optional[Tuple[List[float], List[float]]]:
    if (
        payload.get("ci_available", True) is not True
        or payload.get("ci_status") not in (None, "", "available")
        or forecast_calibration_blocked(payload)
    ):
        return None
    quantity = str(payload.get("quantity") or "price")
    points = _forecast_display_points(payload, quantity)
    if not points:
        return None
    try:
        return forecast_observation_bounds(payload, points, quantity=quantity)
    except ValueError:
        return None


def _verify_forecast_intervals(payload: Dict[str, Any]) -> None:
    """Check raw bands before display precision can conceal an invalid endpoint."""
    status = str(payload.get("ci_status") or "").strip().lower()
    if status:
        payload["ci_status"] = status
    bounds_to_remove = {key for key in _FORECAST_PARALLEL_SERIES_KEYS if key.startswith(("lower", "upper"))}
    if status == "available" and _forecast_display_bands(payload) is not None:
        if payload.get("quantity") != "return":
            return
        prices = payload.get("forecast_price")
        try:
            forecast_price_interval(payload, prices if isinstance(prices, list) else [])
            return
        except (TypeError, ValueError):
            bounds_to_remove = {"lower_price", "upper_price"}
    elif status == "available":
        payload["ci_status"] = "unavailable"
        payload["ci_available"] = False
        payload["ci_unavailable_reason"] = "Intervals could not be verified for the requested forecast path."
    if any(key in payload for key in (*FORECAST_ROW_KEYS, "forecast_price", "forecast_return", "forecast_target", "forecast_volatility")):
        for key in bounds_to_remove:
            payload.pop(key, None)
        for key in FORECAST_ROW_KEYS:
            rows = payload.get(key)
            if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
                payload[key] = [
                    {k: v for k, v in row.items() if k not in bounds_to_remove} if isinstance(row, dict) else row
                    for row in rows
                ]


def _forecast_price_digits(payload: Dict[str, Any]) -> Optional[int]:
    for key in ("digits", "price_precision"):
        digits = price_digits_optional(payload.get(key))
        if digits is not None:
            return digits
    return None


def _round_forecast_number(value: Any, *, digits: int) -> Any:
    number = finite_real(value)
    if number is None:
        return value
    # Never turn a verified price into an invalid zero at display precision.
    return round(number, digits) or number


# Returns and custom targets have no number of digits of their own.
_SIGNIFICANT_DIGITS = 8


def _round_forecast_generate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Prices with the digits of the symbol, everything else with eight significant ones."""
    out = dict(payload)
    quantity = str(payload.get("quantity") or "price").strip().lower()
    prices = {"forecast_price", "lower_price", "upper_price", "last_price", "last_price_close"}
    others = {"forecast_return", "lower_return", "upper_return", "forecast_target", "lower_target", "upper_target", "last_target"}
    # Generic bounds have the unit of the forecast.
    (prices if quantity == "price" else others).update(("lower", "upper"))
    digits = _forecast_price_digits(payload)

    def rounded(value: Any, *, price: bool) -> Any:
        if isinstance(value, list):
            return [rounded(item, price=price) for item in value]
        if price:
            return value if digits is None else _round_forecast_number(value, digits=digits)
        number = finite_real(value)
        return value if number is None else float(f"{number:.{_SIGNIFICANT_DIGITS}g}")

    for key in (prices | others) & set(out):
        out[key] = rounded(out[key], price=key in prices)
    if isinstance(out.get("ensemble"), dict):
        members = out["ensemble"].get("components")
        if isinstance(members, dict):
            shown = {name: rounded(path, price=quantity == "price") for name, path in members.items()}
            out["ensemble"] = {**out["ensemble"], "components": shown}
    if isinstance(out.get("diagnostic_bounds"), dict):
        out["diagnostic_bounds"] = {
            key: rounded(value, price=True) if key in prices else value for key, value in out["diagnostic_bounds"].items()
        }
    return out


def _round_forecast_volatility_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    for name in VOLATILITY_ESTIMATES:
        for key, digits in ((name, 6), (f"{name}_pct", 4)):
            if key in out:
                out[key] = round(out[key], digits) or out[key]
    return out


def _round_barrier_value(value: Any, *, digits: int) -> Any:
    numeric = _finite_float(value)
    if numeric is None:
        return value
    precision = max(0, int(digits))
    return float(f"{numeric:.{precision}f}")


def _round_barrier_ci(value: Any, *, digits: int) -> Any:
    if not isinstance(value, dict):
        return value
    return {
        key: _round_barrier_value(item, digits=digits)
        for key, item in value.items()
    }


def _round_barrier_prob_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    price_digits = _forecast_price_digits(payload)
    if price_digits is None:
        price_digits = 8
    out = dict(payload)
    for key in ("last_price", "last_price_close", "reference_price", "tp_price", "sl_price", "barrier"):
        if key in out:
            out[key] = _round_barrier_value(out.get(key), digits=price_digits)
    for key in (
        "prob_hit",
        "prob_tp_first",
        "prob_sl_first",
        "prob_tp_strict_first",
        "prob_sl_strict_first",
        "prob_same_bar",
        "prob_no_hit",
        "prob_resolve",
        "prob_unresolved",
        "probability_edge",
        "prob_tp_first_se",
        "prob_sl_first_se",
        "prob_same_bar_se",
        "prob_no_hit_se",
    ):
        if key in out:
            out[key] = _round_barrier_value(out.get(key), digits=6)
    for key in (
        "prob_tp_first_ci95",
        "prob_sl_first_ci95",
        "prob_same_bar_ci95",
        "prob_no_hit_ci95",
    ):
        if key in out:
            out[key] = _round_barrier_ci(out.get(key), digits=6)
    return out


_BARRIER_OPTIMIZE_PRICE_KEYS = {
    "last_price",
    "last_price_close",
    "reference_price",
    "tp_price",
    "sl_price",
    "barrier",
    "entry_price",
}
_BARRIER_OPTIMIZE_METRIC_DIGITS = {
    "tp": 6,
    "sl": 6,
    "rr": 4,
    "prob_win": 6,
    "prob_loss": 6,
    "prob_tp_first": 6,
    "prob_sl_first": 6,
    "prob_no_hit": 6,
    "prob_same_bar": 6,
    "prob_tp_strict_first": 6,
    "prob_sl_strict_first": 6,
    "prob_unresolved": 6,
    "prob_resolve": 6,
    "ev": 6,
    "ev_gross": 6,
    "ev_net": 6,
    "ev_unresolved": 6,
    "ev_cond": 6,
    "edge": 6,
    "edge_vs_breakeven": 6,
    "breakeven_win_rate": 6,
    "profit_factor": 6,
    "kelly": 6,
    "kelly_cond": 6,
    "ev_per_bar": 6,
    "utility": 6,
}


def _round_barrier_optimize_value(value: Any, *, key: str, price_digits: int) -> Any:
    if key in _BARRIER_OPTIMIZE_PRICE_KEYS:
        return _round_barrier_value(value, digits=price_digits)
    digits = _BARRIER_OPTIMIZE_METRIC_DIGITS.get(key)
    if digits is not None:
        return _round_barrier_value(value, digits=digits)
    return value


def _round_barrier_optimize_payload_value(value: Any, *, key: str, price_digits: int) -> Any:
    if isinstance(value, dict):
        return {
            item_key: _round_barrier_optimize_payload_value(
                item_value,
                key=str(item_key),
                price_digits=price_digits,
            )
            for item_key, item_value in value.items()
        }
    if isinstance(value, list):
        return [
            _round_barrier_optimize_payload_value(item, key=key, price_digits=price_digits)
            for item in value
        ]
    return _round_barrier_optimize_value(value, key=key, price_digits=price_digits)


def _round_barrier_optimize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    price_digits = _forecast_price_digits(payload)
    if price_digits is None:
        price_digits = 6
    return {
        key: _round_barrier_optimize_payload_value(
            value,
            key=str(key),
            price_digits=price_digits,
        )
        for key, value in payload.items()
    }


def _with_reference_price_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    reference_price = out.get("reference_price", out.get("last_price"))
    if reference_price not in (None, "", [], {}):
        out.setdefault("reference_price", reference_price)
    reference_source = out.get("reference_price_source", out.get("last_price_source"))
    if reference_source not in (None, "", [], {}):
        out.setdefault("reference_price_source", reference_source)
    return out


_BARRIER_OPTIMIZE_COMPACT_OMIT_KEYS = frozenset(
    {
        "actionability",
        "actionability_flags",
        "actionability_reason",
        "concise",
        "no_action",
        "no_action_reason",
        "no_candidates",
        "output_mode",
        "results",
        "trade_gate_passed",
        "tradable",
        "viable",
        "viable_only",
        "warning",
    }
)

_BARRIER_RANKED_CANDIDATE_KEYS = (
    "robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev", "robust_viable",
    "tp",
    "sl",
    "prob_tp_first",
    "ev",
    "edge",
)


def _compact_barrier_ranked_candidates(results: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(results, list) or not results:
        return None
    ranked: List[Dict[str, Any]] = []
    for index, row in enumerate(results, start=1):
        if not isinstance(row, dict):
            continue
        compact_row: Dict[str, Any] = {"rank": index}
        for key in _BARRIER_RANKED_CANDIDATE_KEYS:
            value = row.get(key)
            if value not in (None, "", [], {}):
                compact_row[key] = value
        ci = row.get("ev_ci95") or row.get("edge_ci95") or row.get("prob_win_ci95")
        if ci not in (None, "", [], {}):
            compact_row["ci"] = ci
        viable = row.get("viable")
        if viable is None:
            viable = row.get("mathematically_viable")
        if isinstance(viable, bool):
            compact_row["viable"] = viable
        ranked.append(compact_row)
    return ranked or None


def _compact_barrier_optimize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        key: value
        for key, value in payload.items()
        if key not in _BARRIER_OPTIMIZE_COMPACT_OMIT_KEYS
    }
    reason = (
        payload.get("status_reason")
        or payload.get("actionability_reason")
        or payload.get("no_action_reason")
        or payload.get("warning")
    )
    if reason not in (None, "", [], {}):
        out["status_reason"] = reason
    trade_gate = payload.get("trade_gate_passed", payload.get("tradable"))
    if trade_gate not in (None, "", [], {}):
        out["tradable"] = bool(trade_gate)
    ranked = _compact_barrier_ranked_candidates(payload.get("results"))
    if ranked:
        out["ranked_candidates"] = ranked
    return out


def _gate_barrier_optimize_live_readiness(payload: Dict[str, Any]) -> None:
    """Require both live inputs and a viable optimizer result for live readiness."""
    if "usable_for_live_trading" not in payload:
        return
    quote_live_ready = payload.get("usable_for_live_trading") is True
    has_best = isinstance(payload.get("best"), dict)
    mathematically_viable = bool(
        has_best
        and payload.get(
            "mathematically_viable",
            payload.get("viable"),
        )
        is True
    )
    viable_result = bool(payload.get("tradable") is True and mathematically_viable)
    # Combined execution gate; quote liveness stays in freshness_state/data_stale.
    payload["usable_for_live_trading"] = bool(quote_live_ready and viable_result)
    payload["usable_for_live_trading_basis"] = (
        "model_viability_and_reference_quote"
    )
    if viable_result:
        return
    blockers = list(payload.get("execution_blockers") or [])
    blocker = (
        "risk_actionability_gate_failed"
        if mathematically_viable
        else "optimizer_non_viable"
    )
    if blocker not in blockers:
        blockers.append(blocker)
    if mathematically_viable:
        for flag in payload.get("actionability_flags") or []:
            normalized = str(flag).strip()
            if normalized and normalized not in blockers:
                blockers.append(normalized)
    payload["execution_blockers"] = blockers
    if isinstance(payload.get("assessment"), dict):
        payload["assessment"]["execution_blockers"] = list(dict.fromkeys([
            *payload["assessment"].get("execution_blockers", []), *blockers,
        ]))


def _forecast_vs_last_price(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Compare the end of the forecast with the last price, and say if it has a direction."""
    last_price = positive_quote_value(payload.get("last_price"))
    prices = payload.get("forecast_price")
    if last_price is None or not isinstance(prices, list) or not prices:
        return None
    if (
        payload.get("success", True) is not True or payload.get("error") or payload.get("truncated")
        or not matches_forecast_horizon(payload, len(prices))
        or not aligned_forecast_steps(payload, len(prices), payload.get("forecast"))
    ):
        return None
    if payload.get("quantity") == "return":
        if not forecast_observation_path(payload, quantity="return", horizon=len(prices)):
            return None
        path = [positive_quote_value(value) for value in prices]
    elif payload.get("quantity") in (None, "price"):
        path = forecast_observation_path(payload, quantity="price")
    else:
        return None
    if not path or None in path:
        return None

    # Decimal price boundaries are inclusive: 10 -> 10.005 is exactly 0.05%.
    anchor = Decimal(str(last_price))
    first_pct, end_pct = (finite_real((Decimal(str(price)) - anchor) * 100 / anchor) for price in (path[0], path[-1]))
    usual_pct = finite_real(payload.get("direction_threshold_pct", _FORECAST_DIRECTION_MIN_THRESHOLD_PCT))
    if first_pct is None or end_pct is None or usual_pct is None or usual_pct < 0:
        return None
    usual_pct = max(usual_pct, _FORECAST_DIRECTION_MIN_THRESHOLD_PCT)
    digits = _forecast_price_digits(payload)
    delta_digits = 6 if digits is None else digits
    out: Dict[str, Any] = {
        "horizon_delta": round(path[-1] - last_price, delta_digits),
        "horizon_delta_pct": round(end_pct, 4),
        "first_step_delta": round(path[0] - last_price, delta_digits),
        "first_step_delta_pct": round(first_pct, 4),
        "direction_threshold_pct": round(usual_pct, 6),
    }
    if abs(end_pct) <= usual_pct:
        verdict = {"direction": "neutral", "direction_status": "neutral", "direction_actionable": False}
    else:
        direction = "bullish" if end_pct > 0 else "bearish"
        doubt = _direction_doubt(payload, path, last_price)
        verdict = {"direction": direction, "direction_status": "interval_confirmed", "direction_actionable": True}
        if doubt:
            verdict = {
                "point_estimate_direction": direction, "direction_status": "unconfirmed",
                "direction_actionable": False, "direction_suppressed_reason": doubt,
            }
    if (abs(out["horizon_delta_pct"]) > out["direction_threshold_pct"]) != (abs(end_pct) > usual_pct):
        # Readers may compare the two published percentages again.
        out.update(horizon_delta_pct=end_pct, direction_threshold_pct=usual_pct)
    return {**verdict, **out}


def _direction_doubt(payload: Dict[str, Any], path: List[float], last_price: float) -> Optional[str]:
    """Why a forecast that leaves the last price behind still does not settle the direction."""
    if forecast_history_blocked(payload):
        return "forecast_history_policy_not_met"
    bounds = None
    if payload.get("ci_status") == "available" and not forecast_calibration_blocked(payload):
        try:
            bounds = forecast_price_interval(payload, path)
        except ValueError:
            pass
    if bounds is None:
        return "forecast_uncertainty_not_available"
    return "horizon_interval_contains_last_price" if bounds[0] <= last_price <= bounds[1] else None


def _append_forecast_warning(payload: Dict[str, Any], warning: str) -> None:
    warnings_out = payload.get("warnings")
    if not isinstance(warnings_out, list):
        warnings_out = []
    if warning not in warnings_out:
        warnings_out.append(warning)
    payload["warnings"] = warnings_out


def _annotate_forecast_generate_quality(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add the direction of the forecast, and what speaks against trusting it."""
    out = dict(payload)
    out["ci_status"] = str(out.get("ci_status") or "not_requested").strip().lower()
    context = _forecast_vs_last_price(out)
    for key in ("forecast_vs_last_price", "direction_threshold_pct", "direction_threshold_basis"):
        out.pop(key, None)
    if context:
        out["forecast_vs_last_price"] = context
    short_history = str(out.get("forecast_reliability") or "").strip().lower() == "low"
    blockers = [name for name, blocked in (
        ("insufficient_history_sample", short_history),
        ("history_freshness_policy_not_met", forecast_history_blocked(out)),
        ("forecast_uncertainty_not_available", out["ci_status"] == "unavailable"),
        ("insufficient_interval_calibration", out["ci_status"] == "insufficient_calibration"),
        ("incomplete_interval_anchor_coverage", out["ci_status"] == "incomplete_anchor_coverage"),
    ) if blocked]
    out["trust_level"] = "low" if short_history else "degraded" if blockers else "adequate"
    if blockers:
        out["trust_blockers"] = blockers
    return out


def _attach_invalid_method_guidance(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return payload
    error = str(payload.get("error") or "").strip()
    if not error.lower().startswith("invalid method:"):
        return payload
    methods = get_forecast_methods_snapshot().get("methods", [])
    available = sorted(
        {
            str(row.get("method"))
            for row in methods
            if isinstance(row, dict)
            and row.get("method")
            and row.get("available") is not False
        }
    )
    out = dict(payload)
    display_limit = 20
    out["valid_values"] = {"method": available[:display_limit]}
    if len(available) > display_limit:
        out["valid_values_truncated"] = len(available) - display_limit
    out["related_tools"] = ["forecast_list_methods"]
    return out


def _forecast_anchor_freshness(payload: Dict[str, Any]) -> Optional[str]:
    policy_relaxed = payload.get("freshness_policy_relaxed") is not False
    label = format_freshness_label(
        data_stale=payload.get("last_price_stale"),
        market_status=payload.get("market_status") if policy_relaxed else None,
        market_status_reason=(
            payload.get("market_status_reason") if policy_relaxed else None
        ),
        age_seconds=payload.get("last_price_age_seconds"),
        age_text=payload.get("last_price_age"),
        item="anchor",
    )
    if not label:
        return None
    policy = _format_age_seconds(payload.get("stale_after_seconds"))
    if policy and label.startswith("stale"):
        return f"{label} (policy: {policy})"
    return label


def _forecast_generate_data_window(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    last_observation = payload.get("last_observation_time")
    if last_observation in (None, "", [], {}):
        return None
    last_bar_complete = bool(payload.get("last_bar_complete", True))
    out: Dict[str, Any] = {
        "last_observation": last_observation,
        "last_bar_complete": last_bar_complete,
        "input_bar_policy": (
            "closed_bars_only"
            if last_bar_complete
            else "includes_forming_bar"
        ),
    }
    last_bar_open = payload.get("last_bar_open")
    if last_bar_open not in (None, "", [], {}):
        out["last_bar_open"] = last_bar_open
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, dict):
        for source_key, target_key in (
            ("history_start_time", "history_start"),
            ("history_end_time", "history_end"),
            ("history_bars_used", "history_bars_used"),
            ("lookback_bars_requested", "lookback_bars_requested"),
            ("history_fetch_bars_requested", "history_fetch_bars_requested"),
            ("minimum_history_bars_requested", "minimum_history_bars_requested"),
        ):
            value = diagnostics.get(source_key)
            if value not in (None, "", [], {}):
                out[target_key] = value
        if diagnostics.get("lookback_bars_requested") in (None, "", [], {}):
            out["lookback_source"] = "method_default"
        else:
            out["lookback_source"] = "requested"
    for source_key, target_key in (
        ("forecast_start_time", "forecast_start"),
        ("forecast_start_gap_bars", "forecast_start_gap_bars"),
        ("forecast_time_semantics", "forecast_time_semantics"),
        ("forecast_value_semantics", "forecast_value_semantics"),
    ):
        value = payload.get(source_key)
        if value not in (None, "", [], {}):
            out[target_key] = value
    bar_states = payload.get("forecast_bar_states")
    if isinstance(bar_states, list) and bar_states:
        out["first_forecast_bar_state"] = bar_states[0]
        out["horizon_includes_forming_bar"] = "forming" in bar_states
    age_seconds = payload.get("last_price_age_seconds")
    if age_seconds not in (None, "", [], {}):
        out["last_observation_age_seconds"] = age_seconds
    age_metric = payload.get("freshness_age_metric")
    if age_metric not in (None, "", [], {}):
        out["last_observation_age_metric"] = age_metric
    stale = payload.get("last_price_stale")
    if isinstance(stale, bool):
        out["last_observation_stale"] = stale
    return out


def _prepare_forecast_path(payload: Dict[str, Any], horizon: int) -> bool:
    """Reconcile input copies once, before rebuilding rows at display precision."""
    quantity = str(payload.get("quantity") or "price")
    if quantity == "volatility" and "forecast_volatility" not in payload:
        return True
    if not any(
        key in payload for key in (*FORECAST_ROW_KEYS, "forecast_price", "forecast_target", "forecast_return", "forecast_volatility")
    ):
        return True
    points = _forecast_display_points(payload, quantity)
    if len(points) != horizon:
        return False
    primary, _ = FORECAST_PATH_FIELDS[quantity]
    payload[primary] = points
    payload.setdefault("horizon", horizon)
    for key in FORECAST_ROW_KEYS:
        rows = payload.pop(key, None)
        if not rows or not isinstance(rows[0], dict):
            continue
        if quantity == "return":
            for price_key in ("price", "forecast_price"):
                if any(price_key in row for row in rows):
                    prices = [positive_quote_value(row.get(price_key)) for row in rows]
                    if None in prices or payload.setdefault("forecast_price", prices) != prices:
                        return False
        for source, target in (
            ("time", "forecast_time"), ("time_epoch", "forecast_epoch"),
            ("bar_state", "forecast_bar_states"), ("market_status", "forecast_market_status"),
        ):
            if any(source in row for row in rows):
                payload.setdefault(target, [row.get(source) for row in rows])
        for field in _FORECAST_PARALLEL_SERIES_KEYS:
            if field.startswith(("lower", "upper")) and any(field in row for row in rows):
                payload.setdefault(field, [row.get(field) for row in rows])
    if quantity == "return" and "forecast_price" in payload:
        prices = payload["forecast_price"]
        if not isinstance(prices, list) or len(prices) != horizon or any(positive_quote_value(p) is None for p in prices):
            return False
    return True


def _forecast_generate_compact_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    quantity = str(payload.get("quantity") or "").strip().lower()
    times = payload.get("forecast_time", payload.get("forecast_epoch"))
    forecast_values = _forecast_display_points(payload, quantity or "price")
    if not forecast_values or (times is None and not quantity):
        return []

    bounds = _forecast_display_bands(payload)
    if quantity == "return":
        lower_field = "lower_return"
        upper_field = "upper_return"
    elif quantity == "price":
        lower_field = "lower_price"
        upper_field = "upper_price"
    else:
        lower_field = "lower"
        upper_field = "upper"
    market_status = payload.get("forecast_market_status")
    bar_states = payload.get("forecast_bar_states")

    price_values = payload.get("forecast_price")
    rows: List[Dict[str, Any]] = []
    for idx, point in enumerate(forecast_values):
        row: Dict[str, Any] = {"time": _format_forecast_time_utc(times[idx])} if times else {"step": idx + 1}
        if isinstance(bar_states, list) and idx < len(bar_states):
            row["bar_state"] = bar_states[idx]
        if quantity == "return":
            row["return"] = point
            if isinstance(price_values, list) and len(price_values) == len(forecast_values):
                row["price"] = price_values[idx]
                if bounds is not None and "lower_price" in payload and "upper_price" in payload:
                    row["lower_price"] = payload["lower_price"][idx]
                    row["upper_price"] = payload["upper_price"][idx]
        else:
            row["value"] = point
        if isinstance(market_status, list) and idx < len(market_status):
            row["market_status"] = market_status[idx]
        if bounds is not None:
            row[lower_field] = bounds[0][idx]
            row[upper_field] = bounds[1][idx]
        rows.append(row)
    return rows


def _forecast_generate_volatility_rows(
    payload: Dict[str, Any],
    *,
    horizon: Any,
) -> List[Dict[str, Any]]:
    row = scalar_volatility_row(payload, horizon=horizon, allow_labels=True)
    if row is None:
        return []
    for key in ("start_time", "end_time"):
        if key in row:
            row[key] = _format_forecast_time_utc(row[key])
    return [_round_forecast_volatility_payload(row)]


# What the answer starts with.
_FORECAST_FIRST = (
    "success", "symbol", "symbol_requested", "timeframe", "method", "horizon", "quantity",
    "last_observation_time", "last_price", "last_target", "forecast", "forecast_vs_last_price",
    "ci_status", "ci_alpha", "interval_method",
)
# Shown only with full detail: other forms of the rows, and fixed texts about the format.
_FORECAST_FULL_ONLY = frozenset({
    *_FORECAST_PARALLEL_SERIES_KEYS,
    "base_col", "bar_timestamp_basis", "ci", "ci_available", "data_as_of", "diagnostics", "fit_diagnostics",
    "forecast_anchor", "forecast_from", "forecast_start_epoch", "forecast_start_gap_bars", "forecast_start_gap_note",
    "forecast_start_time", "forecast_step_seconds", "forecast_time_semantics", "forecast_value_semantics",
    "freshness_age_metric", "freshness_basis", "input_evidence", "last_bar_open_epoch", "last_observation_close_epoch",
    "last_observation_epoch", "last_price_age", "last_price_age_seconds", "last_price_close", "last_price_stale",
    "params_explained", "stale_after_seconds", "stale_warning", "volatility_interpretation",
})
# Not in the short answer: how the forecast was made.
_FORECAST_DETAILS = frozenset({
    "annualization_basis", "annualization_formula", "bar_state_reference", "bar_state_reference_time", "bars_per_year",
    "calendar_treatment", "closed_market_forecast_bars", "data_window", "forecast_calendar_gaps", "forecast_window",
    "history_recommendation_basis", "history_sample_ok", "horizon_includes_forming_bar", "last_bar_complete",
    "last_bar_open", "last_price_source", "market_hours_note", "method_history_satisfied",
    "method_history_shortfall_bars", "method_minimum_history_bars", "model_info", "open_market_forecast_bars",
    "params_used", "price_basis", "price_currency", "recommended_history_bars", "target_quantity", "target_units",
    "timezone", "volatility_annualized_pct",
    "volatility_horizon_annualized_pct", "volatility_horizon_pct", "volatility_measure", "volatility_per_bar_pct",
    "volatility_unit_note",
})
_SHORT_DIRECTION = (
    "direction", "point_estimate_direction", "direction_actionable", "direction_suppressed_reason", "horizon_delta_pct",
)
_NOTHING_TO_REPORT = {
    "denoise_applied": False, "forecast_reliability": "adequate", "library": "native", "trust_level": "adequate",
}


def _short_forecast(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The forecast and what matters for using it."""
    out = {
        key: value for key, value in answer.items()
        if key not in _FORECAST_DETAILS and _NOTHING_TO_REPORT.get(key, ...) != value
    }
    if isinstance(out.get("forecast_vs_last_price"), dict):
        context = out["forecast_vs_last_price"]
        out["forecast_vs_last_price"] = {key: context[key] for key in _SHORT_DIRECTION if key in context}
    if isinstance(out.get("target"), dict):
        out["target"] = {key: out["target"][key] for key in ("base", "transform", "units") if key in out["target"]}
    bars = (answer.get("data_window") or {}).get("history_bars_used")
    if bars:
        out["history_bars_used"] = bars
    return out


def _forecast_endpoints(rows: Any) -> Dict[str, Any]:
    """First and last row of a forecast, for the summary."""
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict) or not isinstance(rows[-1], dict):
        return {}
    return {
        f"{side}_{key}": row[key]
        for side, row in (("start", rows[0]), ("end", rows[-1]))
        for key in ("time", "value", "price", "return", "lower_price", "upper_price")
        if row.get(key) not in (None, "")
    }


def _apply_forecast_generate_detail(
    payload: Dict[str, Any],
    request: ForecastGenerateRequest,
) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("error"):
        return payload
    payload = dict(payload)
    payload.setdefault("quantity", request.quantity)
    if str(payload.get("quantity") or "").strip().lower() == "return":
        payload["return_unit"] = "log_return"
        payload["quantity_note"] = (
            "Per-bar log returns; simple_return = expm1(return), "
            "cumulative_simple_return = expm1(sum(returns))."
        )
        if isinstance(payload.get("forecast_price"), list):
            payload["quantity_note"] += " Price is the reconstructed price path."
    _verify_forecast_intervals(payload)
    if not _prepare_forecast_path(payload, request.horizon):
        return build_error_payload(
            f"Expected one consistent {payload['quantity']} forecast for all {request.horizon} steps.",
            code="invalid_forecast_path", operation="forecast_generate",
        )
    payload = _normalize_forecast_time_fields(payload)
    volatility_rows = []
    if payload.get("quantity") == "volatility" and "forecast_volatility" not in payload:
        volatility_rows = _forecast_generate_volatility_rows(payload, horizon=request.horizon)
        if not volatility_rows:
            return build_error_payload(
                f"Expected a consistent finite volatility estimate for {request.horizon} steps.",
                code="invalid_forecast_path", operation="forecast_generate",
            )
        for key in FORECAST_ROW_KEYS:
            payload.pop(key, None)
        payload.update({k: v for k, v in volatility_rows[0].items() if k.startswith("volatility_")})
        payload["horizon"] = request.horizon
        payload["forecast_summary_mode"] = "scalar_volatility_estimate"
        payload["quantity_note"] = "One estimate for the whole horizon, not a value for each bar."
    payload = _round_forecast_generate_payload(_annotate_forecast_generate_quality(payload))
    payload["symbol"] = _output_symbol(payload, request)
    payload["timeframe"] = request.timeframe
    forecast_rows = _forecast_generate_compact_rows(payload)
    if forecast_rows or volatility_rows:
        payload["forecast"] = forecast_rows or volatility_rows
    freshness, window = _forecast_anchor_freshness(payload), _forecast_generate_data_window(payload)
    if freshness:
        payload["freshness"] = freshness
    if window:
        payload["data_window"] = window
    payload.setdefault("success", True)

    order = [key for key in _FORECAST_FIRST if key in payload]
    order += [key for key in payload if key not in _FORECAST_FIRST and key != "warnings"]
    answer = {key: payload[key] for key in [*order, "warnings"] if payload.get(key) not in (None, "", [], {})}
    detail = _requested_detail_label(getattr(request, "detail", "compact"))
    if detail == "full":
        return attach_collection_contract(
            {**answer, "detail": detail},
            collection_kind="time_series",
            series=_forecast_generate_series_rows(payload, forecast_rows) or answer.get("forecast", []),
            include_contract_meta=True,
        )
    answer = {key: value for key, value in answer.items() if key not in _FORECAST_FULL_ONLY}
    if detail == "standard":
        return {**answer, "detail": detail}
    answer = _short_forecast(answer)
    if detail == "summary":
        endpoints = _forecast_endpoints(answer.pop("forecast", None))
        return {**answer, "detail": detail, **({"forecast_endpoints": endpoints} if endpoints else {})}
    return answer


def _forecast_generate_series_rows(
    payload: Dict[str, Any], rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Project the same observations under the full series field names."""
    quantity = str(payload.get("quantity") or "price")
    if quantity not in FORECAST_PATH_FIELDS:
        return []
    primary, field = FORECAST_PATH_FIELDS[quantity]
    names = {
        "price": "forecast_price", "return": "forecast_return", "value": primary,
        "lower": f"lower_{field}", "upper": f"upper_{field}",
    }
    if rows is None:
        rows = _forecast_generate_compact_rows(payload)
    return [{names.get(k, k): v for k, v in row.items()} for row in rows]


def _conformal_summary(conformal: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(conformal, dict):
        return None
    out = {
        key: conformal.get(key)
        for key in (
            "interval_method",
            "ci_alpha",
            "calibration_steps",
            "training_lookback_bars",
            "calibration_spacing",
            "calibration_anchor_tests_planned",
            "calibration_anchor_tests_succeeded",
            "calibration_anchor_tests_failed",
            "calibration_complete",
            "empirical_coverage",
            "coverage_gap",
            "coverage_target",
            "coverage_evaluation",
            "coverage_note",
            "min_calibration_points",
            "required_calibration_points",
            "calibration_sufficient",
            "interval_usage",
        )
        if conformal.get(key) not in (None, "", [], {})
    }
    return out or None


def _specific_forecast_method_name(
    *,
    requested_method: str,
    resolved_method: str,
    resolved_library: str,
    params: Dict[str, Any],
) -> str:
    requested = str(requested_method or "").strip()
    if ":" in requested:
        requested = requested.split(":", 1)[1].strip()
    if requested and requested.lower() != str(resolved_method or "").strip().lower():
        return requested

    selector_key_by_library = {
        "statsforecast": "model_name",
        "sktime": "estimator",
        "mlforecast": "model",
    }
    selector_key = selector_key_by_library.get(resolved_library)
    if selector_key:
        selector_value = params.get(selector_key)
        if selector_value not in (None, "", [], {}):
            return str(selector_value)
    return str(resolved_method or requested or "").strip()


def _library_method_error(
    *,
    library: str,
    method: str,
    valid_methods: Iterable[str],
) -> str:
    valid = ", ".join(str(item) for item in valid_methods)
    return f"method '{method}' is not available in library '{library}'. Valid methods: {valid}."


def _annotate_forecast_generate_method(
    payload: Dict[str, Any],
    *,
    requested_method: str,
    resolved_method: str,
    resolved_library: str,
    params: Dict[str, Any],
) -> None:
    if not isinstance(payload, dict) or payload.get("error"):
        return
    library_name = str(resolved_library or "native").strip().lower() or "native"
    payload["library"] = library_name
    if library_name in {"", "native"}:
        return
    adapter_method = str(resolved_method or "").strip().lower()
    output_method = str(payload.get("method") or "").strip().lower()
    if output_method in {"", adapter_method}:
        payload["method"] = _specific_forecast_method_name(
            requested_method=requested_method,
            resolved_method=resolved_method,
            resolved_library=library_name,
            params=params,
        )


def _apply_barrier_prob_detail(
    payload: Dict[str, Any],
    request: ForecastBarrierProbRequest,
) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("error"):
        return payload
    payload = _round_barrier_prob_payload(payload)
    payload = _with_reference_price_context(_annotate_barrier_prob_context(payload, request))
    payload.pop("usable_for_live_trading", None)
    payload.pop("usable_for_live_trading_basis", None)

    def _set_if_present(target: Dict[str, Any], key: str, value: Any) -> None:
        if value not in (None, "", [], {}):
            target[key] = value

    detail_value = _normalize_trader_detail(getattr(request, "detail", "compact"))
    if detail_value == "full":
        out = dict(payload)
        out["detail"] = "full"
        out.setdefault("interpretation", _barrier_prob_interpretation(out))
        return out

    if "prob_hit" in payload:
        closed_form: Dict[str, Any] = {
            "success": bool(payload.get("success", True)),
            "detail": detail_value,
        }
        for key in (
            "symbol",
            "symbol_requested",
            "timeframe",
            "method",
            "method_source",
            "method_requested",
            "method_used",
            "auto_reason",
            "direction",
            "barrier_side",
            "quality",
            "assessment",
            "horizon",
            "barrier",
            "reference_price",
            "reference_price_source",
            *_BARRIER_LIVE_QUOTE_FRESHNESS_KEYS,
            "last_price_close",
            "analysis_mode",
            "conditioning_note",
            "prob_hit",
            "mu_annual",
            "log_drift_annual",
            "sigma_annual",
            "bars_per_year",
            "annualization_basis",
            "override_units",
            "already_hit",
            "warnings",
            "denoise_applied",
            "denoise_status",
            "denoise_error",
            "execution_blockers",
            "remediation",
            "data_as_of",
            "data_stale",
            "freshness",
            "timezone",
        ):
            _set_if_present(closed_form, key, payload.get(key))
        if detail_value == "standard":
            for key in ("already_hit", "mu_annual", "log_drift_annual", "sigma_annual"):
                value = payload.get(key)
                if value not in (None, "", [], {}):
                    closed_form[key] = value
        if set(closed_form) == {"success", "detail"}:
            return dict(payload)
        return closed_form

    if detail_value == "standard":
        out = dict(payload)
        out.pop("last_price", None)
        out.pop("last_price_close", None)
        out.pop("last_price_source", None)
        out.pop("tp_hit_prob_by_t", None)
        out.pop("sl_hit_prob_by_t", None)
        out.pop("sim_meta", None)
        out.pop("model_summary", None)
        out["detail"] = "standard"
        return out

    compact: Dict[str, Any] = {
        "success": bool(payload.get("success", True)),
        "detail": "compact",
    }
    for key in (
        "symbol",
        "symbol_requested",
        "timeframe",
        "method",
        "method_source",
        "method_requested",
        "method_used",
        "auto_reason",
        "kind",
        "direction",
        "horizon",
        "reference_price",
        "reference_price_source",
        *_BARRIER_LIVE_QUOTE_FRESHNESS_KEYS,
        "tp_price",
        "sl_price",
        "calibration",
        "analytic_reference",
        "model_selection",
        "quality",
        "assessment",
        "stability",
        "entry",
        "analysis_mode",
        "status", "entry_detection", "entry_quote", "entry_quote_side", "median_fill_bars",
        "prob_fill", "prob_cancelled", "prob_expired", "paths_requested", "paths_filled",
        "conditional_on_fill", "unconditional",
        "prob_tp_first",
        "prob_sl_first",
        "prob_no_hit",
        "prob_same_bar",
        "prob_unresolved",
        "prob_resolve",
        "probability_edge",
        "probability_unit",
        "probability_edge_definition",
        "intra_bar_hit_detection",
        "bridge_correction",
        "bridge_mode",
        "bridge_dual_barrier_model",
        "bridge_joint_first_passage",
        "same_bar_policy",
        "same_bar_policy_applied",
        "same_bar_policy_reason",
        "n_sims",
        "seed",
        "seed_source",
        "prob_tp_first_se",
        "prob_sl_first_se",
        "prob_same_bar_se",
        "prob_no_hit_se",
        "prob_tp_first_ci95",
        "prob_sl_first_ci95",
        "prob_same_bar_ci95",
        "prob_no_hit_ci95",
        "history_bars_used",
        "as_of",
        "data_as_of",
        "last_bar_open",
        "timezone",
        "execution_blockers",
        "remediation",
        "verdict",
        "status",
        "status_reason",
        "barrier_unit",
        "tp_pct",
        "sl_pct",
        "tp_ticks",
        "sl_ticks",
    ):
        _set_if_present(compact, key, payload.get(key))
    history_window = payload.get("history_window")
    if isinstance(history_window, dict):
        concise_window = {
            key: history_window.get(key)
            for key in ("start", "end", "bars_used", "timezone")
            if history_window.get(key) not in (None, "", [], {})
        }
        if concise_window:
            compact["history_window"] = concise_window
    if payload.get("warnings") not in (None, "", [], {}):
        compact["warnings"] = payload.get("warnings")
    if set(compact) == {"success", "detail"}:
        return dict(payload)
    return compact


def _annotate_barrier_prob_context(
    payload: Dict[str, Any],
    request: ForecastBarrierProbRequest,
) -> Dict[str, Any]:
    out = dict(payload)
    out.setdefault("symbol", request.symbol)
    out.setdefault("timeframe", request.timeframe)
    out.setdefault("horizon", request.horizon)
    out.setdefault("direction", request.direction)
    if request.tp_pct is not None:
        out.setdefault("tp_pct", request.tp_pct)
    if request.sl_pct is not None:
        out.setdefault("sl_pct", request.sl_pct)
    if request.tp_abs is not None:
        out.setdefault("tp_abs", request.tp_abs)
    if request.sl_abs is not None:
        out.setdefault("sl_abs", request.sl_abs)
    if request.tp_ticks is not None:
        out.setdefault("tp_ticks", request.tp_ticks)
    if request.sl_ticks is not None:
        out.setdefault("sl_ticks", request.sl_ticks)

    if out.get("tp_pct") is not None or out.get("sl_pct") is not None:
        out.setdefault("barrier_unit", "percent")
        out.setdefault("barrier_mode", "pct")
    elif out.get("tp_ticks") is not None or out.get("sl_ticks") is not None:
        out.setdefault("barrier_unit", "ticks")
        out.setdefault("barrier_mode", "ticks")
    elif out.get("tp_abs") is not None or out.get("sl_abs") is not None or out.get("barrier") is not None:
        out.setdefault("barrier_unit", "price")
        out.setdefault("barrier_mode", "price")
    out.setdefault("probability_unit", "fraction")
    if out.get("probability_edge") is None:
        tp_prob = _finite_float(out.get("prob_tp_first"))
        sl_prob = _finite_float(out.get("prob_sl_first"))
        if tp_prob is not None and sl_prob is not None:
            out["probability_edge"] = round(tp_prob - sl_prob, 6)
    out.setdefault(
        "probability_edge_definition",
        "prob_tp_first - prob_sl_first",
    )
    units = _barrier_prob_units(out)
    if units:
        out.setdefault("units", units)
    verdict = _barrier_prob_verdict(out)
    if verdict:
        if out.get("usable_for_live_trading") is False:
            out.setdefault("verdict", f"Research only — {verdict}")
        else:
            out.setdefault("verdict", verdict)
    if out.get("usable_for_live_trading") is False:
        out.setdefault("signal_status", "not_actionable")
    return out


def _barrier_prob_units(payload: Dict[str, Any]) -> Dict[str, str]:
    units: Dict[str, str] = {}
    for key in ("horizon", "time_to_tp_bars", "time_to_sl_bars"):
        if payload.get(key) not in (None, "", [], {}):
            units[key] = "bars"
    price_keys = (
        "reference_price",
        "tp_price",
        "sl_price",
        "tp_abs",
        "sl_abs",
        "barrier",
    )
    for key in price_keys:
        if payload.get(key) not in (None, "", [], {}):
            units[key] = "price"
    for key in ("tp_pct", "sl_pct"):
        if payload.get(key) not in (None, "", [], {}):
            units[key] = "percent"
    for key in ("tp_ticks", "sl_ticks"):
        if payload.get(key) not in (None, "", [], {}):
            units[key] = "ticks"
    for key in ("prob_tp_first", "prob_sl_first", "prob_no_hit", "prob_hit"):
        if payload.get(key) not in (None, "", [], {}):
            units[key] = "probability_fraction"
    if payload.get("probability_edge") not in (None, "", [], {}):
        units["probability_edge"] = "probability_difference"
    return units


def _barrier_ci_interval(value: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(value, dict):
        return None
    low = _finite_float(value.get("low"))
    high = _finite_float(value.get("high"))
    if low is None or high is None:
        return None
    if low > high:
        low, high = high, low
    return low, high


def _first_hit_edge_is_indeterminate(
    payload: Dict[str, Any],
    edge_value: float,
) -> bool:
    tp_ci = _barrier_ci_interval(payload.get("prob_tp_first_ci95"))
    sl_ci = _barrier_ci_interval(payload.get("prob_sl_first_ci95"))
    if tp_ci is not None and sl_ci is not None:
        tp_low, tp_high = tp_ci
        sl_low, sl_high = sl_ci
        if tp_low <= sl_high and sl_low <= tp_high:
            return True
    se_tp = _finite_float(payload.get("prob_tp_first_se"))
    se_sl = _finite_float(payload.get("prob_sl_first_se"))
    if se_tp is not None and se_sl is not None:
        se_edge = (se_tp * se_tp + se_sl * se_sl) ** 0.5
        if se_edge >= 0.0 and abs(edge_value) < 1.96 * se_edge:
            return True
    return False


def _barrier_prob_verdict(payload: Dict[str, Any]) -> Optional[str]:
    unresolved = _finite_float(
        payload.get("prob_unresolved", payload.get("prob_no_hit"))
    )
    resolved = _finite_float(payload.get("prob_resolve"))
    if resolved is None and unresolved is not None:
        resolved = max(0.0, 1.0 - unresolved)
    if resolved is not None and resolved < 0.20:
        return "Mostly unresolved; barriers unlikely to be hit"
    edge_value = _finite_float(payload.get("probability_edge"))
    if edge_value is None:
        tp_prob = _finite_float(payload.get("prob_tp_first"))
        sl_prob = _finite_float(payload.get("prob_sl_first"))
        if tp_prob is not None and sl_prob is not None:
            edge_value = tp_prob - sl_prob
    if edge_value is not None:
        if _first_hit_edge_is_indeterminate(payload, edge_value):
            return "Neutral first-hit probabilities"
        if edge_value > 0:
            return "TP-first probability bias"
        if edge_value < 0:
            return "SL-first probability bias"
        return "Neutral first-hit probabilities"
    if payload.get("prob_hit") not in (None, "", [], {}):
        return "Barrier-hit probability estimated"
    return None


def _barrier_prob_interpretation(payload: Dict[str, Any]) -> Dict[str, str]:
    interpretation: Dict[str, str] = {}
    if payload.get("prob_tp_first") not in (None, "", [], {}):
        interpretation["prob_tp_first"] = (
            "Probability the take-profit barrier is reached before stop-loss."
        )
    if payload.get("prob_sl_first") not in (None, "", [], {}):
        interpretation["prob_sl_first"] = (
            "Probability the stop-loss barrier is reached before take-profit."
        )
    if payload.get("prob_no_hit") not in (None, "", [], {}):
        interpretation["prob_no_hit"] = (
            "Probability neither barrier is reached before the forecast horizon."
        )
    if payload.get("probability_edge") not in (None, "", [], {}):
        interpretation["probability_edge"] = (
            "Take-profit-first probability minus stop-loss-first probability; "
            "this is not expected value."
        )
    if payload.get("prob_hit") not in (None, "", [], {}):
        interpretation["prob_hit"] = (
            "Closed-form probability the requested barrier is touched by horizon."
        )
    if any(str(key).endswith("_ci95") for key in payload):
        interpretation["ci95"] = (
            "Approximate 95% confidence intervals for Monte Carlo probabilities."
        )
    return interpretation


def _barrier_optimize_unit_context(payload: Dict[str, Any]) -> Tuple[str, str]:
    mode = str(
        payload.get("distance_unit")
        or payload.get("mode")
        or payload.get("barrier_mode")
        or ""
    ).strip().lower()
    if mode in {"ticks", "tick"}:
        return "ticks", "ticks"
    if mode in {"pct", "percent", "percentage", "percentage_points"}:
        return "percent", "pct"
    if mode in {"price", "abs", "absolute"}:
        return "price", "price"
    return "percent", "pct"


def _closed_form_barrier_input_error(request: ForecastBarrierProbRequest) -> Optional[str]:
    supplied_tp_sl_fields = [
        field_name
        for field_name in (
            "tp_abs",
            "sl_abs",
            "tp_pct",
            "sl_pct",
            "tp_ticks",
            "sl_ticks",
        )
        if getattr(request, field_name, None) is not None
    ]
    try:
        barrier_value = float(request.barrier_level)
    except (TypeError, ValueError):
        barrier_value = 0.0
    if barrier_value > 0.0:
        if supplied_tp_sl_fields:
            return (
                "The closed_form method uses the absolute barrier parameter only "
                "and does not consume TP/SL inputs. Remove "
                f"{', '.join(supplied_tp_sl_fields)} or use a Monte Carlo method "
                "such as mc_gbm for TP/SL barrier inputs."
            )
        return None
    if supplied_tp_sl_fields:
        return (
            "The closed_form method uses the absolute barrier parameter and "
            "does not consume TP/SL inputs such as tp_pct/sl_pct, tp_abs/sl_abs, "
            "or tick-based barriers. Provide barrier as a positive price, or use "
            "a Monte Carlo method such as mc_gbm for TP/SL barrier inputs."
        )
    return None


def _analysis_time_kwargs(request: Any) -> Dict[str, Any]:
    return {
        key: value
        for key, value in {
            "as_of": getattr(request, "as_of", None),
            "start": getattr(request, "start", None),
            "end": getattr(request, "end", None),
            "lookback": getattr(request, "lookback", None),
        }.items()
        if value not in (None, "")
    }


def _attach_analysis_time_window(
    result: Dict[str, Any],
    request: Any,
) -> Dict[str, Any]:
    """Disclose the historical cutoff/range used by replayable analytics."""
    values = {
        "as_of": getattr(request, "as_of", None),
        "start": getattr(request, "start", None),
        "end": getattr(request, "end", None),
    }
    lookback = getattr(request, "lookback", None)
    existing_window = result.get("analysis_time_window")
    if (
        not any(value not in (None, "") for value in values.values())
        and lookback is None
        and not isinstance(existing_window, dict)
    ):
        return result
    out = dict(result)
    out["analysis_time_window"] = (
        dict(existing_window) if isinstance(existing_window, dict) else {}
    )
    window = out["analysis_time_window"]
    window.update(
        {key: value for key, value in values.items() if value not in (None, "")}
    )
    if lookback is not None:
        window["lookback"] = int(lookback)
    data_window = out.get("data_window")
    if not isinstance(data_window, dict):
        data_window = out.get("history_window")
    if isinstance(data_window, dict):
        if data_window.get("start") is not None:
            window["effective_start"] = data_window.get("start")
        if data_window.get("end") is not None:
            window["effective_end"] = data_window.get("end")
    elif out.get("data_as_of") is not None:
        window["effective_end"] = out.get("data_as_of")
    window["timezone"] = "UTC"
    window["input_bar_policy"] = "closed_bars_only"
    window["reference_policy"] = "historical_candle_close"
    return out
