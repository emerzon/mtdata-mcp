"""Wait-event spec compile and watcher requirements."""

from __future__ import annotations

import math
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

from mtdata.core.data.requests import (
    WAIT_EVENT_MAX_TICKS,
    OrderCancelledEventSpec,
    OrderCreatedEventSpec,
    OrderFilledEventSpec,
    PendingNearFillEventSpec,
    PositionClosedEventSpec,
    PositionOpenedEventSpec,
    PositionReducedEventSpec,
    PriceBreakLevelEventSpec,
    PriceChangeEventSpec,
    PriceEnterZoneEventSpec,
    PriceTouchLevelEventSpec,
    RangeExpansionEventSpec,
    SlHitEventSpec,
    SpreadSpikeEventSpec,
    StopThreatEventSpec,
    TickCountDroughtEventSpec,
    TickCountSpikeEventSpec,
    TpHitEventSpec,
    VolumeSpikeEventSpec,
    WaitEventRequest,
    WaitEventWindow,
)
from mtdata.core.data.wait_events.ticks import (
    _MARKET_BOOTSTRAP_MIN_SECONDS,
    _window_payload,
)


def compile_watchers(request: WaitEventRequest) -> List[Dict[str, Any]]:
    """Return what to watch for, each with its symbol. In a basket, a watcher without a symbol watches all."""
    basket = {symbol.upper(): symbol for symbol in request.symbols or ()}
    watchers = []
    for spec in request.watch_for:
        symbols = [spec.symbol] if spec.symbol or not basket else request.symbols
        for symbol in symbols:
            name = basket.get(str(symbol).upper(), symbol)
            compiled = _compile_watch_event(spec.model_copy(update={"symbol": name}), request=request)
            if "error" in compiled:
                raise ValueError(compiled["error"])
            watchers.append(compiled)
    return watchers

def _compile_watch_event(spec: Any, *, request: WaitEventRequest) -> Dict[str, Any]:
    if isinstance(spec, (
        OrderCreatedEventSpec,
        OrderFilledEventSpec,
        OrderCancelledEventSpec,
        PositionOpenedEventSpec,
        PositionClosedEventSpec,
        PositionReducedEventSpec,
        TpHitEventSpec,
        SlHitEventSpec,
    )):
        return _compile_account_event(spec, request=request)
    if isinstance(spec, (PendingNearFillEventSpec, StopThreatEventSpec)):
        compiled = _compile_account_market_event(spec, request=request)
        if "error" in compiled:
            return compiled
        compiled.update(
            {
                "distance": float(spec.distance),
                "price_source": str(spec.price_source),
                "required_tick_count": 1,
                "required_history_seconds": _MARKET_BOOTSTRAP_MIN_SECONDS,
            }
        )
        return compiled
    if isinstance(spec, PriceChangeEventSpec):
        return _compile_window_metric_event(
            spec,
            request=request,
            required_tick_count=_required_tick_count_for_price_change(spec),
        )
    if isinstance(spec, (VolumeSpikeEventSpec, TickCountSpikeEventSpec, TickCountDroughtEventSpec)):
        extra = {
            "source": str(spec.source) if isinstance(spec, VolumeSpikeEventSpec) else "tick_count",
        }
        compiled = _compile_window_metric_event(
            spec,
            request=request,
            required_tick_count=_required_tick_count_for_volume_spike(spec),
            extra=extra,
        )
        if (
            "error" not in compiled
            and compiled.get("source") == "tick_count"
            and str(spec.window.kind) == "ticks"
        ):
            return {
                "error": (
                    f"{spec.type} with source='tick_count' requires a minutes window. "
                    "A tick-count metric over a fixed tick window is constant."
                )
            }
        return compiled
    if isinstance(spec, (SpreadSpikeEventSpec, RangeExpansionEventSpec)):
        extra: Dict[str, Any] = {}
        if hasattr(spec, "price_source"):
            extra["price_source"] = str(spec.price_source)
        return _compile_window_metric_event(
            spec,
            request=request,
            required_tick_count=_required_tick_count_for_volume_spike(spec),
            extra=extra,
        )
    if isinstance(spec, (PriceTouchLevelEventSpec, PriceBreakLevelEventSpec, PriceEnterZoneEventSpec)):
        return _compile_price_level_event(spec, request=request)
    return {"error": f"Unsupported wait event type: {getattr(spec, 'type', type(spec).__name__)}"}

def _compile_account_event(spec: Any, *, request: WaitEventRequest) -> Dict[str, Any]:
    symbol = _resolved_value(spec, request, "symbol")
    side = _normalize_side(_resolved_value(spec, request, "side"))
    return {
        "type": str(spec.type),
        "symbol": symbol,
        "order_ticket": _resolved_value(spec, request, "order_ticket"),
        "position_ticket": _resolved_value(spec, request, "position_ticket"),
        "magic": _resolved_value(spec, request, "magic"),
        "side": side,
    }

def _compile_account_market_event(spec: Any, *, request: WaitEventRequest) -> Dict[str, Any]:
    compiled = _compile_account_event(spec, request=request)
    if "error" in compiled:
        return compiled
    if not compiled.get("symbol"):
        return {"error": f"{spec.type} events require symbol at the event or request level."}
    return compiled

def _compile_window_metric_event(
    spec: Any,
    *,
    request: WaitEventRequest,
    required_tick_count: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    symbol = _resolved_value(spec, request, "symbol")
    event_type = str(spec.type)
    if not symbol:
        return {"error": f"{event_type} events require symbol at the event or request level."}
    if required_tick_count > WAIT_EVENT_MAX_TICKS:
        return {"error": f"{event_type} windows exceed the {WAIT_EVENT_MAX_TICKS}-tick retention limit."}
    if (
        spec.threshold_mode in {"ratio_to_baseline", "zscore"}
        and str(spec.baseline_window.kind) != str(spec.window.kind)
    ):
        return {
            "error": (
                f"{event_type} baseline_window.kind must match window.kind when "
                "threshold_mode is ratio_to_baseline or zscore."
            )
        }
    if spec.threshold_mode in {"ratio_to_baseline", "zscore"} and float(spec.baseline_window.value) <= float(spec.window.value):
        return {
            "error": (
                f"{event_type} baseline_window must be larger than window when "
                "threshold_mode is ratio_to_baseline or zscore."
            )
        }
    if spec.threshold_mode != "fixed_pct" and spec.window.kind == "minutes":
        bins = spec.baseline_window.value / spec.window.value
        if bins > WAIT_EVENT_MAX_TICKS:
            return {"error": f"{event_type} baseline exceeds {WAIT_EVENT_MAX_TICKS} comparison windows."}
        if spec.threshold_mode == "zscore" and bins < 2:
            return {"error": f"{event_type} zscore requires at least two complete baseline windows."}
    payload: Dict[str, Any] = {
        "type": event_type,
        "symbol": symbol,
        "threshold_mode": spec.threshold_mode,
        "threshold_value": float(spec.threshold_value),
        "window": _window_payload(spec.window),
        "baseline_window": _window_payload(spec.baseline_window),
        "required_tick_count": int(required_tick_count),
        "required_history_seconds": _required_history_seconds(
            window=spec.window,
            baseline_window=spec.baseline_window,
            adaptive=spec.threshold_mode in {"ratio_to_baseline", "zscore"},
        ),
    }
    if hasattr(spec, "direction"):
        payload["direction"] = str(spec.direction)
    if hasattr(spec, "price_source"):
        payload["price_source"] = str(spec.price_source)
    if extra:
        payload.update(extra)
    return payload

def _compile_price_level_event(spec: Any, *, request: WaitEventRequest) -> Dict[str, Any]:
    symbol = _resolved_value(spec, request, "symbol")
    event_type = str(spec.type)
    if not symbol:
        return {"error": f"{event_type} events require symbol at the event or request level."}
    payload: Dict[str, Any] = {
        "type": event_type,
        "symbol": symbol,
        "price_source": str(spec.price_source),
        "required_tick_count": 2,
        "required_history_seconds": _MARKET_BOOTSTRAP_MIN_SECONDS,
    }
    if hasattr(spec, "direction"):
        payload["direction"] = str(spec.direction)
    if hasattr(spec, "tolerance"):
        payload["tolerance"] = float(spec.tolerance)
    if hasattr(spec, "level"):
        payload["level"] = float(spec.level)
    if hasattr(spec, "lower"):
        payload["lower"] = float(spec.lower)
    if hasattr(spec, "upper"):
        payload["upper"] = float(spec.upper)
    if hasattr(spec, "confirm_ticks"):
        payload["confirm_ticks"] = int(spec.confirm_ticks)
        payload["required_tick_count"] = max(2, int(spec.confirm_ticks) + 1)
    return payload

def _required_tick_count_for_price_change(spec: PriceChangeEventSpec) -> int:
    if str(spec.window.kind) != "ticks":
        return 0
    current_points = max(2, int(math.ceil(float(spec.window.value))) + 1)
    if spec.threshold_mode not in {"ratio_to_baseline", "zscore"}:
        return current_points
    baseline_points = max(0, int(math.ceil(float(spec.baseline_window.value))))
    return current_points + baseline_points

def _required_tick_count_for_volume_spike(
    spec: VolumeSpikeEventSpec
    | TickCountSpikeEventSpec
    | SpreadSpikeEventSpec
    | TickCountDroughtEventSpec
    | RangeExpansionEventSpec
) -> int:
    if str(spec.window.kind) != "ticks":
        return 0
    current_points = max(1, int(math.ceil(float(spec.window.value))))
    if spec.threshold_mode not in {"ratio_to_baseline", "zscore"}:
        return current_points
    baseline_points = max(0, int(math.ceil(float(spec.baseline_window.value))))
    return current_points + baseline_points

def _required_history_seconds(
    *,
    window: WaitEventWindow,
    baseline_window: WaitEventWindow,
    adaptive: bool,
) -> float:
    total = 0.0
    if str(window.kind) == "minutes":
        total += float(window.value) * 60.0
    if adaptive and str(baseline_window.kind) == "minutes":
        total += float(baseline_window.value) * 60.0
    # Tick count estimates size the bootstrap query, not the retained history.
    return total

def _resolved_value(spec: Any, request: WaitEventRequest, field_name: str, default: Any = None) -> Any:
    value = getattr(spec, field_name, None)
    if value is not None:
        return value
    request_value = getattr(request, field_name, None)
    if request_value is not None:
        return request_value
    return default

def _normalize_side(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"buy", "sell"}:
        return text
    return None
