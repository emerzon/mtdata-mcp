from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mtdata.forecast.forecast_methods import get_forecast_methods_snapshot
from mtdata.forecast.forecast_validation import (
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
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.shared.error_envelope import build_error_payload
from mtdata.utils.coercion import finite_real, round_significant
from mtdata.utils.freshness import format_age_seconds as _format_age_seconds
from mtdata.utils.freshness import format_freshness_label
from mtdata.utils.mt5 import price_digits_optional
from mtdata.utils.quote import positive_quote_value
from mtdata.utils.time import format_datetime_utc, parse_iso_utc

_FORECAST_DIRECTION_MIN_THRESHOLD_PCT = 0.05
# Lists of the engine, one value per bar. The answer has them as rows instead.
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
    prices = {"forecast_price", "lower_price", "upper_price", "last_price", "last_price_close", "current_price"}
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
    return out


def _round_forecast_volatility_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Keep significant digits, because one-minute volatility starts at the fifth decimal."""
    names = {key for name in VOLATILITY_ESTIMATES for key in (name, f"{name}_pct")}
    return {key: round_significant(value) if key in names else value for key, value in payload.items()}


def _forecast_vs_last_price(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Compare the end of the forecast with the price that it starts from, and say if it has a direction."""
    last_price = positive_quote_value(payload.get("current_price") or payload.get("last_price"))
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


def _assumptions(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The trend and volatility that the request gave to a random walk, which then only shows what follows from them."""
    used = payload.get("params_used") if payload.get("method") == "mc_gbm" else None
    return {name: used[name] for name in ("mu", "sigma") if used.get(name)} if isinstance(used, dict) else {}


def _direction_doubt(payload: Dict[str, Any], path: List[float], last_price: float) -> Optional[str]:
    """Why a forecast that leaves the last price behind still does not settle the direction."""
    if _assumptions(payload):
        return "assumed_by_request"
    if forecast_history_blocked(payload):
        return "forecast_history_policy_not_met"
    bounds = None
    if payload.get("ci_status") == "available":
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


_SHORT_HISTORY = "insufficient_history_sample"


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
    # A filter that looks ahead spoils new data, too, and a closed market has no newer ones.
    unusable = out.get("history_policy_reason") or (
        "market_closed" if out.get("market_status") == "closed" else "history_freshness_policy_not_met"
    )
    blockers = [name for name, blocked in (
        (_SHORT_HISTORY, short_history),
        (unusable, forecast_history_blocked(out)),
        ("forecast_uncertainty_not_available", out["ci_status"] == "unavailable"),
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
    "success", "symbol", "symbol_requested", "timeframe", "method", "horizon", "quantity", "expected_move",
    "last_observation_time", "last_price", "current_price", "last_target", "forecast", "forecast_vs_last_price",
    "ci_status", "ci_alpha", "interval_method",
)
# Shown only with full detail: technical details, and fixed texts about the format.
_FORECAST_FULL_ONLY = frozenset({
    "base_col", "bar_timestamp_basis", "ci", "ci_available", "data_as_of", "diagnostics", "fit_diagnostics",
    "forecast_anchor", "forecast_from", "forecast_start_epoch", "forecast_start_gap_bars", "forecast_start_gap_note",
    "forecast_start_time", "forecast_step_seconds", "forecast_time_semantics", "forecast_value_semantics",
    "freshness_age_metric", "freshness_basis", "input_evidence", "last_bar_open_epoch", "last_observation_close_epoch",
    "last_observation_epoch", "last_price_age", "last_price_age_seconds", "last_price_close", "last_price_stale",
    "params_explained", "stale_after_seconds", "stale_warning", "volatility_interpretation",
})
# Not in the short answer: how the forecast was made, and what a warning or the first row says already.
_FORECAST_DETAILS = frozenset({
    "annualization_basis", "annualization_formula", "assumed_closure_end", "assumed_closure_seconds",
    "assumed_closure_start", "bar_state_reference", "bar_state_reference_time", "bars_per_year",
    "calendar_treatment", "closed_market_forecast_bars", "data_window", "forecast_calendar_gaps",
    "forecast_nominal_step_seconds", "forecast_reliability", "forecast_reliability_reason", "forecast_window",
    "history_recommendation_basis", "history_sample_issues", "history_sample_ok", "history_shortfall_bars",
    "horizon_includes_forming_bar", "last_bar_complete", "last_bar_open", "last_price_source", "market_hours_note",
    "method_history_satisfied", "method_history_shortfall_bars", "method_minimum_history_bars", "model_info", "note",
    "open_market_forecast_bars", "params_used", "price_basis", "price_currency", "recommended_history_bars",
    "target_quantity", "target_units", "timezone",
})
# For a volatility forecast, the row says these.
_VOLATILITY_DETAILS = frozenset({
    *VOLATILITY_ESTIMATES, *(f"{name}_pct" for name in VOLATILITY_ESTIMATES), "ci_status", "forecast_summary_mode",
    "last_observation_close_time", "time_of_day_adjusted", "volatility_measure", "volatility_unit", "volatility_unit_note",
})
_SHORT_DIRECTION = (
    "direction", "point_estimate_direction", "direction_actionable", "direction_suppressed_reason", "horizon_delta_pct",
)
_NOTHING_TO_REPORT = {
    "denoise_applied": False, "library": "native", "lookback_satisfied": True, "lookback_shortfall_bars": 0,
    "trust_level": "adequate",
}


def _in_percent(row: Dict[str, Any]) -> Dict[str, Any]:
    """An estimate of volatility in percent only. The top of the answer has it in units of the price."""
    out = {key: value for key, value in row.items() if key.removesuffix("_pct") not in (*VOLATILITY_ESTIMATES, "horizon_steps")}
    for name in ("volatility_horizon", "volatility_per_bar", "volatility_annualized"):
        if name in row:
            out[f"{name}_pct"] = row.get(f"{name}_pct", round_significant(100 * row[name]))
    return out


def _short_forecast(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The forecast and what matters for using it."""
    out = {
        key: value for key, value in answer.items()
        if key not in _FORECAST_DETAILS and _NOTHING_TO_REPORT.get(key, ...) != value
    }
    if isinstance(out.get("forecast_vs_last_price"), dict):
        context = out["forecast_vs_last_price"]
        out["forecast_vs_last_price"] = {key: context[key] for key in _SHORT_DIRECTION if key in context}
    if isinstance(out.get("ensemble"), dict):
        out["ensemble"] = {key: value for key, value in out["ensemble"].items() if key != "components"}
    if out.get("trust_blockers") == [_SHORT_HISTORY]:
        del out["trust_blockers"]
    if answer.get("quantity") == "volatility" and "forecast_summary_mode" in answer:
        out = {key: value for key, value in out.items() if key not in _VOLATILITY_DETAILS}
        out.update((key, [_in_percent(row) for row in out[key]]) for key in ("forecast", "components") if key in out)
    if isinstance(out.get("target"), dict):
        out["target"] = {key: out["target"][key] for key in ("base", "transform", "units") if key in out["target"]}
    if assumed := _assumptions(answer):
        out["params_used"] = assumed
    bars = (answer.get("data_window") or {}).get("history_bars_used")
    if bars:
        out["history_bars_used"] = bars
    model = answer.get("model_info") or {}
    if model.get("source") == "model_store":
        out["model_info"] = {key: model[key] for key in ("model_id", "training_end", "training_bars")}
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
    order += [key for key in payload if key not in (*_FORECAST_FIRST, *_FORECAST_PARALLEL_SERIES_KEYS, "warnings")]
    answer = {key: payload[key] for key in [*order, "warnings"] if payload.get(key) not in (None, "", [], {})}
    detail = _requested_detail_label(getattr(request, "detail", "compact"))
    if detail == "full":
        return {**answer, "detail": detail, "row_key": "forecast"}
    answer = {key: value for key, value in answer.items() if key not in _FORECAST_FULL_ONLY}
    if detail == "standard":
        return {**answer, "detail": detail}
    answer = _short_forecast(answer)
    if detail == "summary":
        if endpoints := _forecast_endpoints(answer.get("forecast")):
            del answer["forecast"]
            answer["forecast_endpoints"] = endpoints
        return {**answer, "detail": detail}
    return answer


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
