
import logging
import math
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import attach_completed_bar_input_policy
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..bootstrap.settings import mt5_config
from ..forecast.common import fetch_history as _fetch_history
from ..services.data_service import NoHistory
from ..shared.constants import CALENDAR_TIMEFRAMES, TIMEFRAME_MAP, TIMEFRAME_SECONDS
from ..shared.schema import (
    _PIVOT_METHODS,
    AutoTimeframeLiteral,
    DetailLiteral,
    PivotMethodLiteral,
    TimeframeLiteral,
)
from ..shared.validators import (
    invalid_timeframe_error,
    unsupported_timeframe_seconds_error,
)
from ..utils.coercion import exact_integer, finite_real, round_finite
from ..utils.level_confluence import build_level_confluence_payload
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import (
    MT5ConnectionError,
    ensure_mt5_connection_or_raise,
    resolve_public_symbol,
    symbol_candle_price_basis,
    symbol_price_digits_optional,
    symbol_price_point,
)
from ..utils.mt5 import symbol_history_guard as _symbol_ready_guard
from ..utils.pivot_points import compute_pivot_methods
from ..utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    positive_quote_value,
    resolve_quote_tick,
    tick_value,
)
from ..utils.quote import (
    tick_epoch as quote_tick_epoch,
)
from ..utils.support_resistance import (
    compact_support_resistance_payload,
    compute_support_resistance_levels,
    full_support_resistance_payload,
    get_auto_support_resistance_timeframes,
    merge_support_resistance_results,
    standard_support_resistance_payload,
)
from ..utils.time import (
    _format_time_minimal,
    _format_time_minimal_local,
    _resolve_client_tz,
    _use_client_tz,
    bar_close_epoch,
    display_timezone_label,
    format_epoch_utc,
    format_observation_utc,
    parse_iso_utc,
)
from ..utils.time import (
    timezone_label as _timezone_object_label,
)
from ..utils.utils import _positive_float_attr, validate_historical_range
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway
from .volume_profile import (
    _MAX_M1_BARS,
    _MAX_TICK_WINDOW_DAYS,
    _MAX_TICKS,
    compute_volume_profile_payload,
)

logger = logging.getLogger(__name__)


def _as_warning_object(item: Any, *, default_code: str = "warning") -> Dict[str, Any]:
    """Normalize a warning list item to ``{code, message}``."""
    if isinstance(item, dict):
        message = item.get("message")
        if message in (None, ""):
            message = item.get("warning")
        if message in (None, ""):
            message = str(item)
        out = dict(item)
        out["code"] = str(item.get("code") or default_code)
        out["message"] = str(message)
        return out
    return {"code": default_code, "message": str(item)}


def _normalize_warning_list(warnings: Any) -> List[Dict[str, Any]]:
    if not isinstance(warnings, list):
        return []
    return [_as_warning_object(item) for item in warnings]


_LEVEL_PRICE_FIELD_NAMES = frozenset(
    {
        "value",
        "price",
        "reference_price",
        "current_price",
        "nearest_support",
        "nearest_resistance",
        "low",
        "high",
        "width",
        "distance",
        "range",
    }
)


def _round_level_price(value: Any, *, digits: int) -> Any:
    return round_finite(value, digits, on_invalid="passthrough")


def _round_level_payload_prices(value: Any, *, digits: Optional[int], key: Optional[str] = None) -> Any:
    if digits is None:
        return value
    if key in {"level_counts", "tolerance"}:
        return value
    if isinstance(value, dict):
        return {
            item_key: _round_level_payload_prices(
                item_value,
                digits=digits,
                key=str(item_key),
            )
            for item_key, item_value in value.items()
        }
    if isinstance(value, list):
        return [
            _round_level_payload_prices(item, digits=digits, key=key)
            for item in value
        ]
    if key in _LEVEL_PRICE_FIELD_NAMES or (isinstance(key, str) and key.endswith("_price")):
        return _round_level_price(value, digits=digits)
    return value


def _as_of_epoch(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, datetime):
        resolved = (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
        return resolved.timestamp()
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str) and value.strip():
        try:
            return parse_iso_utc(value).timestamp()
        except (TypeError, ValueError):
            return None
    return None


def _support_resistance_close_epochs(sr_payload: Dict[str, Any]) -> List[float]:
    epochs: List[float] = []
    structure_epoch = _as_of_epoch(sr_payload.get("structure_as_of"))
    if structure_epoch is not None:
        epochs.append(structure_epoch)
    per_timeframe = sr_payload.get("per_timeframe")
    if isinstance(per_timeframe, list):
        for item in per_timeframe:
            if not isinstance(item, dict):
                continue
            item_as_of = _as_of_epoch(item.get("structure_as_of"))
            if item_as_of is not None:
                epochs.append(item_as_of)
                continue
            window = item.get("window")
            if not isinstance(window, dict):
                continue
            open_epoch = _as_of_epoch(window.get("end"))
            if open_epoch is None:
                continue
            tf = str(item.get("timeframe") or "").strip()
            try:
                epochs.append(bar_close_epoch(open_epoch, tf) if tf else open_epoch)
            except (OverflowError, TypeError, ValueError):
                epochs.append(open_epoch)
    if epochs:
        return epochs
    for key in ("window", "scan_window"):
        window = sr_payload.get(key)
        if not isinstance(window, dict):
            continue
        open_epoch = _as_of_epoch(window.get("end"))
        if open_epoch is None:
            continue
        tf = str(sr_payload.get("timeframe") or "").strip().upper()
        if tf and tf != "AUTO":
            try:
                return [bar_close_epoch(open_epoch, tf)]
            except (OverflowError, TypeError, ValueError):
                return [open_epoch]
        return [open_epoch]
    return epochs


def _confluence_volume_profile_window(
    sr_timeframe: str,
    lookback: int,
) -> tuple[str, int]:
    timeframe = str(sr_timeframe or "H1").strip().upper()
    if timeframe == "AUTO":
        timeframe = max(
            get_auto_support_resistance_timeframes(),
            key=lambda value: int(TIMEFRAME_SECONDS.get(value, 0) or 0),
        )
    seconds = int(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    minutes_per_bar = max(1, int(math.ceil(seconds / 60.0)))
    return timeframe, max(1, int(lookback) * minutes_per_bar)


_PIVOT_METHOD_INFO: Dict[str, Dict[str, str]] = {
    "classic": {
        "method_description": "PP=(H+L+C)/3; R/S levels extend arithmetically from the prior bar range.",
        "intended_use": (
            "Timeframe-matched classic pivot context from the last completed source bar; "
            "use D1 for conventional daily floor-trader pivots."
        ),
    },
    "fibonacci": {
        "method_description": "PP=(H+L+C)/3; R/S levels use 0.382, 0.618, and 1.000 range multiples.",
        "intended_use": "Traders who align pivot levels with Fibonacci retracement/extension zones.",
    },
    "camarilla": {
        "method_description": "PP is the prior close; R/S levels use 1.1 * prior range fractions around that reference.",
        "intended_use": "Intraday mean-reversion/breakout context; R3/S3 and R4/S4 are commonly watched.",
    },
    "woodie": {
        "method_description": "PP=(H+L+2*C)/4, weighting the close more heavily than classic pivots.",
        "intended_use": "Close-sensitive intraday pivot context.",
    },
    "demark": {
        "method_description": (
            "Uses the open/close relationship to choose X; R1/S1 are canonical "
            "DeMark levels and PP=X/4 is a common retail-platform extension."
        ),
        "intended_use": "Directional single-level pivot context from the prior bar.",
    },
}


def _resolve_reference_quote(
    gateway: Any,
    symbol: str,
    *,
    now_epoch: float,
) -> tuple[Any, Optional[float], Dict[str, Any]]:
    """Resolve one canonical, positive-spread quote for level geometry."""
    resolved_tick, source = resolve_quote_tick(
        gateway,
        symbol,
        now_epoch=now_epoch,
    )
    freshness = build_tick_freshness_context(
        symbol,
        tick_epoch=quote_tick_epoch(resolved_tick),
        now_epoch=now_epoch,
        item="reference quote",
    )
    spread = compute_spread_metrics(
        tick_value(resolved_tick, "bid"),
        tick_value(resolved_tick, "ask"),
    )
    context: Dict[str, Any] = {**freshness, **source}
    enforce_quote_execution_readiness(
        context,
        bid=tick_value(resolved_tick, "bid"),
        ask=tick_value(resolved_tick, "ask"),
        quote_source_conflict=source.get("quote_source_conflict"),
    )
    blockers: List[str] = []
    if context.get("spread_valid") is not True:
        blockers.append("invalid_spread")
    if (
        context.get("usable_for_live_trading") is not True
        and isinstance(source.get("quote_source_conflict"), dict)
    ):
        blockers.append("quote_source_conflict")
    if blockers:
        context["execution_blockers"] = blockers
    reference = (
        spread.get("mid")
        if context.get("usable_for_live_trading") is True
        else None
    )
    return resolved_tick, reference, context


_UNUSABLE_QUOTE = {
    "future_timestamp": "its time lies in the future",
    "market_closed": "the market is closed",
    "stale_age": "it is too old",
    "quote_age_exceeds_live_threshold": "it is a few seconds too old",
}


def _live_price(gateway: Any, symbol: str, info: Any) -> Dict[str, Any]:
    """Read the live price on the side that the bars show, or say why it cannot be used.

    MetaTrader draws bars from bid prices, or from trades for some symbols, so levels
    found in these bars are prices of the same kind.
    """
    now_epoch = datetime.now(timezone.utc).timestamp()
    tick, source = resolve_quote_tick(gateway, symbol, now_epoch=now_epoch)
    epoch = quote_tick_epoch(tick)
    bid, ask = tick_value(tick, "bid"), tick_value(tick, "ask")
    context = {
        **build_tick_freshness_context(symbol, tick_epoch=epoch, now_epoch=now_epoch, item="reference quote"),
        **source,
    }
    enforce_quote_execution_readiness(
        context, bid=bid, ask=ask, quote_source_conflict=source.get("quote_source_conflict"),
        point=symbol_price_point(info),
    )
    side = "last" if symbol_candle_price_basis(info) == "last_trade" else "bid"
    price = positive_quote_value(tick_value(tick, side))
    if price is None or context.get("usable_for_live_trading") is not True:
        reason = _UNUSABLE_QUOTE.get(str(context.get("freshness_reason"))) or context.get("warning")
        return {"rejected": str(reason).rstrip(".") if epoch is not None and reason else "there is none"}
    return {
        "price": price,
        "source": f"live_tick_{side}",
        "as_of": format_observation_utc(epoch),
        "spread": compute_spread_metrics(bid, ask)["spread"],
    }


def _reference_price(
    live: Dict[str, Any], close: float, closed_epoch: float,
) -> tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Choose the price that distances start from: the live one, or else the last close."""
    if live.get("price") is not None:
        return live["price"], {
            "current_price": live["price"],
            "current_price_source": live["source"],
            "current_price_as_of": live["as_of"],
            "spread": live["spread"],
        }, []
    warnings = [{
        "code": "reference_price_fallback_last_close",
        "message": f"Distances start from the last bar's close, because the live quote was not used: {live['rejected']}.",
    }] if "rejected" in live else []
    return close, {
        "current_price": close,
        "current_price_source": "last_completed_bar_close",
        "current_price_as_of": format_epoch_utc(closed_epoch),
    }, warnings


def _load_pivot_bar(symbol: str, timeframe: str, end: Optional[str]) -> tuple[Any, List[Dict[str, Any]]]:
    """Return the last complete bar (before ``end``, if given) and what the loader warns about."""
    frame = _fetch_history(symbol, timeframe, 3, end=end)
    return frame.iloc[-1], _history_warnings(frame, timeframe)


def _history_warnings(frame: Any, timeframe: str) -> List[Dict[str, Any]]:
    return [
        {"code": "history_quality", "timeframe": timeframe, "message": text}
        for text in frame.attrs.get("warnings", [])
    ]


def _level_error(operation: str, exc: Exception) -> Dict[str, Any]:
    """Say what failed and what to do about it."""
    if isinstance(exc, NoHistory):
        code, remediation = "no_data", "Choose a period in which the symbol was traded, or leave out start and end."
    elif isinstance(exc, MT5ConnectionError):
        code, remediation = "mt5_connection_error", None
    elif isinstance(exc, RuntimeError):
        code = "history_unavailable"
        remediation = "Fix the cause named in the error. If MetaTrader is still loading bars, try again in a few seconds."
    else:
        code, remediation = "tool_error", None
    return build_error_payload(str(exc), code=code, operation=operation, remediation=remediation)


def _resolve_support_resistance_timeframes(timeframe: Optional[str]) -> tuple[str, List[str]]:
    raw = str(timeframe or "auto").strip()
    if not raw or raw.lower() == "auto":
        return "auto", list(get_auto_support_resistance_timeframes())
    normalized = raw.upper()
    if normalized not in TIMEFRAME_MAP:
        raise RuntimeError(invalid_timeframe_error(normalized, TIMEFRAME_MAP))
    return normalized, [normalized]


def _level_controls(operation: str, **values: Any) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Normalize shared level-tool controls before any broker or history access."""
    ceilings = {
        "lookback": 20_000,
        "volume_profile_max_tick_window_days": _MAX_TICK_WINDOW_DAYS,
        "volume_profile_max_ticks": _MAX_TICKS,
        "volume_profile_max_m1_bars": _MAX_M1_BARS,
    }
    for name, raw in values.items():
        if raw is None and name in {"decay_half_life_bars", "tolerance_points", "max_distance_pct"}:
            continue
        if name in {"tolerance_pct", "tolerance_points", "max_distance_pct"}:
            number = finite_real(raw)
            if number is not None and number >= 0:
                values[name] = number
                continue
            requirement = "finite and non-negative"
        else:
            minimum = {"lookback": 3, "adx_period": 2}.get(name, 1)
            maximum = ceilings.get(name)
            try:
                count = exact_integer(raw)
            except ValueError:
                count = None
            if count is not None and name == "lookback" and count < 3:
                return {}, build_error_payload(
                    "Need at least 3 bars to compute support/resistance levels.",
                    code="insufficient_data", operation=operation,
                    details={"parameter": name, "received": count, "required_minimum": 3},
                    remediation="Increase lookback to at least 3 bars.", example="--lookback 200",
                )
            if count is not None and count >= minimum and (maximum is None or count <= maximum):
                values[name] = count
                continue
            requirement = f"an integer >= {minimum}"
            if maximum is not None:
                requirement += f" and <= {maximum}"
        return {}, build_error_payload(
            f"{name} must be {requirement}.", code="invalid_parameter", operation=operation,
            details={"parameter": name},
        )
    return values, None


def compute_support_resistance_payload(
    *,
    fetch_history_impl,
    symbol: str,
    timeframe: Optional[str],
    limit: int,
    tolerance_pct: float,
    min_touches: int,
    max_levels: int,
    reaction_bars: int,
    adx_period: int,
    decay_half_life_bars: Optional[int],
    max_distance_pct: Optional[float],
    volume_weighting: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    reference_price: Optional[float] = None,
    reference_price_source: Optional[str] = None,
) -> Dict[str, Any]:
    tolerance_fraction = float(tolerance_pct) / 100.0
    requested_timeframe, timeframes = _resolve_support_resistance_timeframes(timeframe)
    multi_timeframe = len(timeframes) > 1
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    history_warnings: List[Dict[str, Any]] = []
    per_timeframe_min_touches = 1 if multi_timeframe else int(min_touches)
    per_timeframe_max_levels = max(int(max_levels), 1) if not multi_timeframe else max(int(max_levels) * 2, 6)

    for tf in timeframes:
        try:
            history_kwargs: Dict[str, Any] = {
                "symbol": symbol,
                "timeframe": tf,
                "need": int(limit),
            }
            if start or end:
                history_kwargs.update({"start": start, "end": end, "range_selection": "last_n"})
            frame = fetch_history_impl(**history_kwargs)
            if frame is None:
                raise RuntimeError("No history available")
            history_warnings.extend(_history_warnings(frame, tf))
            if len(frame) > int(limit):
                frame = frame.iloc[-int(limit):].copy()
            result = compute_support_resistance_levels(
                frame,
                symbol=symbol,
                timeframe=tf,
                limit=int(limit),
                tolerance_fraction=tolerance_fraction,
                min_touches=int(per_timeframe_min_touches),
                max_levels=int(per_timeframe_max_levels),
                reaction_bars=int(reaction_bars),
                adx_period=int(adx_period),
                decay_half_life_bars=None if decay_half_life_bars is None else int(decay_half_life_bars),
                max_distance_pct=None if max_distance_pct is None else float(max_distance_pct),
                volume_weighting=str(volume_weighting),
                reference_price=reference_price,
                reference_price_source=reference_price_source,
            )
            # A scan without retests still contributes a close and potentially a swing grid.
            results.append(result)
        except Exception as exc:
            error_text = f"{tf}: {exc}"
            errors.append(error_text)
            history_warnings.append(
                {
                    "code": "timeframe_failed",
                    "timeframe": tf,
                    "message": error_text,
                }
            )
            if not multi_timeframe:
                raise

    if not results:
        if errors:
            raise RuntimeError("; ".join(errors))
        raise RuntimeError("No history available")

    if not multi_timeframe:
        results[0]["warnings"] = history_warnings + list(results[0].get("warnings") or [])
        return results[0]

    merged = merge_support_resistance_results(
        results,
        symbol=symbol,
        timeframe=requested_timeframe,
        limit=int(limit),
        tolerance_fraction=tolerance_fraction,
        min_touches=int(min_touches),
        max_levels=int(max_levels),
        reaction_bars=int(reaction_bars),
        adx_period=int(adx_period),
        decay_half_life_bars=None if decay_half_life_bars is None else int(decay_half_life_bars),
        max_distance_pct=None if max_distance_pct is None else float(max_distance_pct),
        volume_weighting=str(volume_weighting),
    )
    merged["warnings"] = history_warnings + list(merged.get("warnings") or [])
    return merged


def _pivot_table(methods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per level from the highest resistance to the lowest support, one column per method."""
    def rank(name: str) -> int:
        return 0 if name == "PP" else int(name[1:]) * (1 if name[0] == "R" else -1)

    names = {name for method in methods for name in method["levels"]}
    return [
        {"level": name, **{method["method"]: method["levels"][name] for method in methods if name in method["levels"]}}
        for name in sorted(names, key=rank, reverse=True)
    ]


def _price_position(rows: List[Dict[str, Any]], price: float) -> str:
    """Name the levels around the price. ``rows`` run from the highest level to the lowest."""
    above = [row["level"] for row in rows if row["price"] > price]
    below = [row["level"] for row in rows if row["price"] <= price]
    if not above:
        return f"above {below[0]}"
    return f"between {below[0]} and {above[-1]}" if below else f"below {above[-1]}"


def _merged_levels_warning(levels: Dict[str, float], bar_range: float, price_step: Optional[float]) -> List[Dict[str, Any]]:
    """Say so if the source bar was so quiet that levels fall on the same price."""
    distinct = len(set(levels.values()))
    if distinct >= min(3, len(levels)) and (price_step is None or bar_range >= 2 * price_step):
        return []
    return [{
        "code": "levels_degenerate",
        "message": (
            f"The source bar has a range of only {bar_range:.6g}"
            + (f" with price steps of {price_step:.6g}" if price_step else "")
            + ", so several levels can be the same price."
        ),
    }]


@mcp.tool()
def pivot_compute_points(
    symbol: str,
    timeframe: TimeframeLiteral = "D1",
    method: Optional[PivotMethodLiteral] = None,
    end: Optional[str] = None,
    as_of: Optional[str] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Compute pivot point levels from the last completed bar on `timeframe`.
    Parameters: symbol, timeframe, method, end, as_of, detail

    Defaults to D1 because daily pivots are the common floor-trader convention.
    Compact detail returns classic pivots with the distance from the live price,
    while standard/full include every supported method. Set `method` to return
    only one pivot method.
    Pass `end` or `as_of` for a historical cutoff so the source bar is the last
    completed bar at or before that instant (no look-ahead).
    Use `support_resistance_levels` for past turning points of the price.
    """
    def _run() -> Dict[str, Any]:
        try:
            method_filter = str(method).strip().lower() if method is not None else None
            if method_filter and method_filter not in _PIVOT_METHODS:
                return {
                    "error": (
                        f"Invalid pivot method: {method_filter}. "
                        f"Valid methods: {', '.join(_PIVOT_METHODS)}"
                    )
                }
            if timeframe not in TIMEFRAME_MAP:
                return {"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)}
            if not TIMEFRAME_SECONDS.get(timeframe):
                return {"error": unsupported_timeframe_seconds_error(timeframe)}
            if end not in (None, "") and as_of not in (None, ""):
                return build_error_payload(
                    "end and as_of are aliases and cannot be combined.",
                    code="incompatible_parameters",
                    operation="pivot_compute_points",
                    details={"conflicting_parameters": ["end", "as_of"]},
                    remediation="Pass either end or as_of as the historical cutoff.",
                )
            cutoff = end or as_of or None
            range_error = validate_historical_range(None, cutoff)
            if range_error is not None:
                return range_error

            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (symbol_error, info):
                if symbol_error:
                    return {"error": symbol_error}
                live = {} if cutoff else _live_price(gateway, resolved_symbol, info)
            # The loader takes the same lock, so it can only run after the guard.
            bar, warnings = _load_pivot_bar(resolved_symbol, timeframe, cutoff)
            detail_value = str(detail).strip().lower()
            if detail_value not in {"standard", "full"}:
                detail_value = "compact"
            selected = method_filter or ("classic" if detail_value == "compact" else None)
            methods = [
                {**levels, **_PIVOT_METHOD_INFO.get(levels["method"], {})}
                for levels in compute_pivot_methods(
                    open_price=bar["open"], high_price=bar["high"], low_price=bar["low"], close_price=bar["close"],
                    digits=symbol_price_digits_optional(info), methods=[selected] if selected else None,
                )
            ]
            opened, closed = float(bar["time"]), bar_close_epoch(float(bar["time"]), timeframe)
            local_time = _use_client_tz()
            show_time = _format_time_minimal_local if local_time else _format_time_minimal
            period = {"start": show_time(opened), "end": show_time(closed)}
            broker_tz = mt5_config.get_server_tz() if timeframe == "D1" else None
            if broker_tz is not None:
                period["broker_trading_day"] = datetime.fromtimestamp(opened, tz=broker_tz).date().isoformat()
                period["broker_timezone"] = _timezone_object_label(broker_tz)
            price, price_fields, price_warnings = _reference_price(live, float(bar["close"]), closed)
            warnings = price_warnings + warnings
            payload: Dict[str, Any] = {
                "success": True,
                "symbol": resolved_symbol,
                **({"symbol_input": symbol_input} if symbol_input is not None else {}),
                "timeframe": timeframe,
                **price_fields,
                "price_basis": symbol_candle_price_basis(info),
            }
            timezone_label = display_timezone_label(
                use_client_tz=local_time, fallback="UTC", resolve_client_tz=_resolve_client_tz,
            )
            if detail_value == "compact":
                (chosen,) = methods
                rows = [
                    {"level": name, "price": level, "distance_pct": round((level / price - 1) * 100, 3)}
                    for name, level in sorted(chosen["levels"].items(), key=lambda item: -item[1])
                ]
                payload.update(position=_price_position(rows, price), method=chosen["method"], levels=rows)
                if chosen.get("pivot_convention"):
                    payload["pivot_convention"] = chosen["pivot_convention"]
                price_step = _positive_float_attr(info, "trade_tick_size", "point")
                warnings += _merged_levels_warning(chosen["levels"], float(bar["high"] - bar["low"]), price_step)
            else:
                payload.update(
                    levels=_pivot_table(methods),
                    levels_note=(
                        "null cells mean that pivot method does not define that level. "
                        "Each method's PP follows that method's documented reference convention."
                    ),
                    method_descriptions={
                        levels["method"]: dict(_PIVOT_METHOD_INFO.get(levels["method"], {})) for levels in methods
                    },
                    calculation_basis={
                        "source_bar": f"last completed {timeframe} bar" + (f" at or before {cutoff}" if cutoff else ""),
                        "session_boundary": "MT5 broker/session calendar",
                        "display_timezone": timezone_label,
                    },
                    detail=detail_value,
                )
                if timeframe in CALENDAR_TIMEFRAMES:
                    payload["period_note"] = (
                        "MT5 daily/weekly/monthly bar periods follow broker/server "
                        "session boundaries; UTC timestamps may not align to UTC "
                        "calendar midnight."
                    )
                if detail_value == "full":
                    payload["methods"] = methods
            payload.update(period=period, timezone=timezone_label)
            if warnings:
                payload["warnings"] = warnings
            return payload
        except Exception as exc:
            return _level_error("pivot_compute_points", exc)

    return run_mt5_logged_operation(
        logger,
        operation="pivot_compute_points",
        symbol=symbol,
        timeframe=timeframe,
        method=method,
        end=end,
        as_of=as_of,
        detail=detail,
        func=_run,
    )


@mcp.tool()
def confluence_levels(  # noqa: C901
    symbol: str,
    pivot_timeframe: TimeframeLiteral = "D1",
    sr_timeframe: AutoTimeframeLiteral = "auto",
    lookback: Annotated[int, Field(ge=3, le=20_000)] = 200,
    start: Optional[str] = None,
    end: Optional[str] = None,
    tolerance_pct: Annotated[float, Field(ge=0.0)] = 0.15,
    tolerance_points: Annotated[Optional[float], Field(ge=0.0)] = None,
    min_touches: Annotated[int, Field(ge=1)] = 2,
    max_levels: Annotated[int, Field(ge=1)] = 5,
    side: Literal["both", "above", "below", "support", "resistance"] = "both",
    max_distance_pct: Annotated[Optional[float], Field(ge=0.0)] = 5.0,
    min_source_families: Annotated[int, Field(ge=1)] = 2,
    pivot_method: Optional[PivotMethodLiteral] = None,
    volume_weighting: Literal["off", "auto"] = "off",
    reaction_bars: Annotated[int, Field(ge=1)] = 6,
    adx_period: Annotated[int, Field(ge=2)] = 14,
    decay_half_life_bars: Annotated[Optional[int], Field(gt=0)] = None,
    volume_profile_source: Literal["off", "auto", "ticks", "m1_bars"] = "off",
    volume_profile_max_tick_window_days: Annotated[int, Field(ge=1)] = 1,
    volume_profile_max_ticks: Annotated[int, Field(ge=1)] = 50_000,
    volume_profile_max_m1_bars: Annotated[int, Field(ge=1)] = 20_000,
    detail: Literal["compact", "standard", "full"] = "compact",
) -> Dict[str, Any]:
    """Find nearby high-confluence price zones where pivots, support/resistance, and Fibonacci agree.

    Combines formula pivot levels, touch-derived support/resistance, and
    Fibonacci swing levels. Defaults use daily pivots, auto-timeframe S/R, and
    `min_source_families=2` so a zone needs independent agreement. Pass
    `min_source_families=1` to include single-family clusters.
    Use `support_resistance_levels` for structural levels alone; this tool is
    multi-source consensus of those levels with pivots and Fibonacci.
    """

    def _run() -> Dict[str, Any]:  # noqa: C901
        try:
            range_error = validate_historical_range(start, end)
            if range_error is not None:
                return range_error
            pivot_tf = str(pivot_timeframe or "D1").strip().upper()
            sr_tf = str(sr_timeframe or "auto").strip()
            method_filter = str(pivot_method).strip().lower() if pivot_method is not None else None
            if method_filter and method_filter not in _PIVOT_METHODS:
                return {
                    "error": (
                        f"Invalid pivot method: {method_filter}. "
                        f"Valid methods: {', '.join(_PIVOT_METHODS)}"
                    )
                }
            if pivot_tf not in TIMEFRAME_MAP:
                return {"error": invalid_timeframe_error(pivot_tf, TIMEFRAME_MAP)}
            if not TIMEFRAME_SECONDS.get(pivot_tf):
                return {"error": unsupported_timeframe_seconds_error(pivot_tf)}
            controls, error = _level_controls(
                "confluence_levels", lookback=lookback, min_touches=min_touches, max_levels=max_levels,
                reaction_bars=reaction_bars, adx_period=adx_period, decay_half_life_bars=decay_half_life_bars,
                tolerance_pct=tolerance_pct, max_distance_pct=max_distance_pct, tolerance_points=tolerance_points,
                min_source_families=min_source_families, volume_profile_max_ticks=volume_profile_max_ticks,
                volume_profile_max_tick_window_days=volume_profile_max_tick_window_days,
                volume_profile_max_m1_bars=volume_profile_max_m1_bars,
            )
            if error:
                return error
            historical_window = bool(end)

            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (err, info_before):
                if err:
                    return {"error": err}
                price_increment = symbol_price_point(info_before)
                if controls["tolerance_points"] and price_increment is None:
                    return build_error_payload(
                        "tolerance_points requires a positive broker point size.", code="invalid_parameter",
                        operation="confluence_levels", details={"parameter": "tolerance_points"},
                        remediation="Use tolerance_pct when the broker point size is unavailable.",
                    )
                tick = None
                live_reference_price = None
                reference_quote_context: Dict[str, Any] = {}
                if not historical_window:
                    tick, live_reference_price, reference_quote_context = _resolve_reference_quote(
                        gateway, resolved_symbol, now_epoch=datetime.now(timezone.utc).timestamp(),
                    )
            # The loader takes the same lock, so it can only run after the guard.
            source_bar, pivot_warnings = _load_pivot_bar(resolved_symbol, pivot_tf, end)
            open_, high, low, close = (float(source_bar[name]) for name in ("open", "high", "low", "close"))
            digits_value = symbol_price_digits_optional(info_before)

            requested_methods = [method_filter] if method_filter else list(_PIVOT_METHODS)
            pivot_methods = compute_pivot_methods(
                open_price=open_,
                high_price=high,
                low_price=low,
                close_price=close,
                digits=digits_value,
                methods=requested_methods,
                round_levels=False,
            )
            for method_info in pivot_methods:
                method_name = str(method_info.get("method") or "")
                method_info.update(_PIVOT_METHOD_INFO.get(method_name, {}))

            sr_payload = compute_support_resistance_payload(
                fetch_history_impl=_fetch_history,
                symbol=resolved_symbol,
                timeframe=sr_tf,
                limit=controls["lookback"],
                start=start,
                end=end,
                tolerance_pct=controls["tolerance_pct"],
                min_touches=controls["min_touches"],
                max_levels=controls["max_levels"],
                max_distance_pct=controls["max_distance_pct"],
                volume_weighting=str(volume_weighting),
                reaction_bars=controls["reaction_bars"],
                adx_period=controls["adx_period"],
                decay_half_life_bars=controls["decay_half_life_bars"],
                reference_price=live_reference_price,
                reference_price_source="live_tick_mid" if live_reference_price is not None else None,
            )

            period_start = float(source_bar["time"])
            pivot_close_epoch = bar_close_epoch(period_start, pivot_tf)
            sr_close_epochs = _support_resistance_close_epochs(sr_payload)
            sr_current = finite_real(sr_payload.get("current_price"))
            if live_reference_price is not None:
                reference_price = live_reference_price
                reference_price_source = "live_tick_mid"
                reference_as_of = quote_tick_epoch(tick)
                reference_basis = "resolved live tick midpoint"
            elif sr_current is not None and sr_current > 0:
                reference_price = sr_current
                reference_price_source = (
                    "historical_window_close" if historical_window
                    else "last_completed_bar_close"
                )
                reference_as_of = _as_of_epoch(sr_payload.get("current_price_as_of"))
                if reference_as_of is None:
                    reference_as_of = max(sr_close_epochs, default=None)
                reference_basis = "historical S/R window close" if historical_window else "S/R window close"
            else:
                reference_price = close
                reference_price_source = "last_completed_bar_close"
                reference_as_of = pivot_close_epoch
                reference_basis = "pivot source bar close"

            detail_value = str(detail).strip().lower()
            if detail_value in {"summary"}:
                detail_value = "compact"
            volume_profile_payload: Optional[Dict[str, Any]]
            vp_timeframe, derived_max_m1_bars = _confluence_volume_profile_window(
                sr_tf,
                controls["lookback"],
            )
            effective_max_m1_bars = min(
                int(derived_max_m1_bars),
                controls["volume_profile_max_m1_bars"],
            )
            if str(volume_profile_source).lower() == "off":
                volume_profile_payload = None
            else:
                volume_window = (
                    {"start": start, "end": end}
                    if start is not None
                    else {
                        "end": end,
                        "timeframe": vp_timeframe,
                        "lookback": controls["lookback"],
                    }
                )
                try:
                    volume_profile_payload = compute_volume_profile_payload(
                        symbol=resolved_symbol,
                        **volume_window,
                        source=volume_profile_source,
                        price_source="mid",
                        volume_source="auto",
                        bucket_count=80,
                        reference_price=float(reference_price),
                        max_tick_window_days=controls["volume_profile_max_tick_window_days"],
                        max_ticks=controls["volume_profile_max_ticks"],
                        max_m1_bars=effective_max_m1_bars,
                        detail="compact",
                        round_prices=False,
                    )
                except Exception as exc:
                    volume_profile_payload = build_error_payload(
                        str(exc) or "Volume profile unavailable.", code="volume_profile_unavailable",
                        operation="confluence_levels",
                    )
                if not isinstance(volume_profile_payload, dict):
                    volume_profile_payload = {"error": "Missing volume profile result."}

            payload = build_level_confluence_payload(
                symbol=resolved_symbol,
                pivot_timeframe=pivot_tf,
                sr_timeframe=str(sr_payload.get("timeframe") or sr_tf),
                pivot_methods=pivot_methods,
                support_resistance_payload=sr_payload,
                reference_price=float(reference_price),
                tolerance_pct=controls["tolerance_pct"],
                tolerance_points=controls["tolerance_points"],
                price_increment=price_increment,
                max_levels=controls["max_levels"],
                side=str(side),
                max_distance_pct=controls["max_distance_pct"],
                min_source_families=controls["min_source_families"],
                detail=detail_value,
                volume_profile_payload=volume_profile_payload,
            )
            if symbol_input is not None:
                payload["symbol_input"] = symbol_input
            payload["reference_price_source"] = reference_price_source
            if not historical_window:
                payload["reference_quote_usable_for_live_trading"] = bool(
                    reference_quote_context.get("usable_for_live_trading")
                )
                for source_key, target_key in (
                    ("freshness_state", "reference_quote_freshness_state"),
                    ("freshness_reason", "reference_quote_freshness_reason"),
                ):
                    value = reference_quote_context.get(source_key)
                    if value not in (None, ""):
                        payload[target_key] = value
                for key in (
                    "quote_source",
                    "quote_source_state",
                    "spread_quality",
                    "execution_blockers",
                    "quote_source_conflict",
                ):
                    if reference_quote_context.get(key) not in (None, [], {}):
                        payload[key] = reference_quote_context[key]
            profile = volume_profile_payload or {}
            profile_available = profile.get("success") is True and not profile.get("error")
            profile_source = profile.get("profile_source") or profile.get("source")
            if not isinstance(profile_source, str):
                profile_source = None
            payload["volume_profile_status"] = {
                "enabled": str(volume_profile_source).lower() != "off",
                "requested_source": str(volume_profile_source).lower(),
                "max_m1_bars": controls["volume_profile_max_m1_bars"],
                "effective_max_m1_bars": int(effective_max_m1_bars),
                "status": "disabled" if volume_profile_payload is None else (
                    "available" if profile_available else "unavailable"
                ),
            }
            if profile_available and profile_source:
                payload["volume_profile_status"]["selected_source"] = profile_source
            if profile.get("error"):
                payload["volume_profile_status"]["error"] = str(profile["error"])
            payload["reference_price_as_of"] = (
                format_observation_utc(reference_as_of) if reference_as_of is not None else None
            )
            if reference_price_source == "live_tick_mid":
                payload["reference_quote_as_of"] = payload["reference_price_as_of"]
            elif historical_window:
                payload["analysis_as_of"] = format_epoch_utc(max([pivot_close_epoch, *sr_close_epochs]))
            else:
                quote_source = str(
                    reference_quote_context.get("quote_source") or ""
                ).strip()
                freshness_state = str(
                    reference_quote_context.get("freshness_state") or ""
                ).strip()
                freshness_reason = str(
                    reference_quote_context.get("freshness_reason") or ""
                ).strip()
                blockers = [
                    str(value)
                    for value in (reference_quote_context.get("execution_blockers") or [])
                    if str(value or "").strip()
                ]
                rejection = " / ".join(
                    value for value in (freshness_state, freshness_reason) if value
                ) or ", ".join(blockers) or "quote readiness checks failed"
                fallback_reason = (
                    f"live quote rejected: {rejection}"
                    if quote_source
                    else "no live quote available"
                )
                payload.setdefault("warnings", []).append(
                    {
                        "code": "reference_price_fallback_last_close",
                        "message": (
                            "reference_price is the latest completed bar close because the "
                            f"{fallback_reason}; "
                            "the proximity of price to support/resistance reflects the "
                            "analysis window, not a live quote."
                        ),
                    }
                )
            _use_ctz = _use_client_tz()
            show_time = _format_time_minimal_local if _use_ctz else _format_time_minimal
            payload["pivot_period"] = {"start": show_time(period_start), "end": show_time(pivot_close_epoch)}
            payload["timezone"] = display_timezone_label(
                use_client_tz=_use_ctz,
                fallback="UTC",
                resolve_client_tz=_resolve_client_tz,
            )
            if detail_value != "compact":
                payload["calculation_basis"] = {
                    "pivot_source_bar": f"last completed {pivot_tf} bar",
                    "support_resistance_timeframe": str(sr_payload.get("timeframe") or sr_tf),
                    "reference_price": reference_basis,
                    "volume_profile": (
                        f"{profile_source} source"
                        if profile_available and profile_source
                        else "unavailable"
                    ),
                }
            warnings = pivot_warnings + _normalize_warning_list(sr_payload.get("warnings"))
            if warnings:
                payload.setdefault("warnings", []).extend(warnings)
            if digits_value is not None:
                payload["price_precision"] = digits_value
                payload = _round_level_payload_prices(payload, digits=digits_value)
            return attach_completed_bar_input_policy(payload)
        except MT5ConnectionError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"Error computing confluence levels: {str(exc)}"}

    return run_mt5_logged_operation(
        logger,
        operation="confluence_levels",
        symbol=symbol,
        pivot_timeframe=pivot_timeframe,
        sr_timeframe=sr_timeframe,
        lookback=lookback,
        start=start,
        end=end,
        tolerance_pct=tolerance_pct,
        tolerance_points=tolerance_points,
        min_touches=min_touches,
        max_levels=max_levels,
        max_distance_pct=max_distance_pct,
        min_source_families=min_source_families,
        pivot_method=pivot_method,
        volume_weighting=volume_weighting,
        reaction_bars=reaction_bars,
        adx_period=adx_period,
        decay_half_life_bars=decay_half_life_bars,
        volume_profile_source=volume_profile_source,
        volume_profile_max_tick_window_days=volume_profile_max_tick_window_days,
        volume_profile_max_ticks=volume_profile_max_ticks,
        volume_profile_max_m1_bars=volume_profile_max_m1_bars,
        detail=detail,
        func=_run,
    )


@mcp.tool()
def support_resistance_levels(  # noqa: C901
    symbol: str,
    timeframe: AutoTimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=3, le=20_000)] = 200,
    start: Optional[str] = None,
    end: Optional[str] = None,
    tolerance_pct: Annotated[float, Field(ge=0.0)] = 0.15,
    min_touches: Annotated[int, Field(ge=1)] = 2,
    max_levels: Annotated[int, Field(ge=1)] = 4,
    max_distance_pct: Annotated[Optional[float], Field(ge=0.0)] = 5.0,
    volume_weighting: Literal["off", "auto"] = "off",
    reaction_bars: Annotated[int, Field(ge=1)] = 6,
    adx_period: Annotated[int, Field(ge=2)] = 14,
    decay_half_life_bars: Annotated[Optional[int], Field(gt=0)] = None,
    detail: Literal["compact", "standard", "full"] = "compact",
) -> Dict[str, Any]:
    """Detect support/resistance levels around the current price from historical structure.

    Set `timeframe="auto"` to merge levels from M15, H1, H4, and D1.
    `lookback` caps the historical bars used to detect levels after applying
    any optional `start`/`end` time window.
    Use `detail="compact"` for the nearest-level summary, `detail="standard"`
    for compact actionable supports/resistances/levels plus Fibonacci swing
    levels, and `detail="full"` for the raw diagnostic payload. The default
    `max_distance_pct=5.0` keeps returned levels near current price.
    Level `type` reflects current price geometry; `dominant_source` reflects
    whether historical tests mostly behaved as support or resistance.
    Use `pivot_compute_points` for complementary formula-based PP/R/S levels
    from the last completed OHLC bar.
    Use `confluence_levels` to cluster these levels with pivots and Fibonacci
    into scored consensus zones.

    Score combines:
    - repeated tests of a level
    - bounce strength after each test (normalized by ATR)
    - pre-test ADX trend strength
    - exponential time decay so recent tests matter more
    - ATR-filtered Fibonacci retracement/extension levels from the most relevant completed swing
    """

    def _run() -> Dict[str, Any]:
        try:
            controls, error = _level_controls(
                "support_resistance_levels", lookback=lookback, min_touches=min_touches, max_levels=max_levels,
                reaction_bars=reaction_bars, adx_period=adx_period, decay_half_life_bars=decay_half_life_bars,
                tolerance_pct=tolerance_pct, max_distance_pct=max_distance_pct,
            )
            if error:
                return error
            range_error = validate_historical_range(start, end)
            if range_error is not None:
                return range_error
            gateway = create_mt5_gateway(
                ensure_connection_impl=ensure_mt5_connection_or_raise,
            )
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(
                symbol,
                gateway=gateway,
            )
            symbol_info = gateway.symbol_info(resolved_symbol)
            digits_value = symbol_price_digits_optional(symbol_info)
            reference_price = None
            reference_price_source = None
            reference_quote_as_of = None
            reference_quote_context: Dict[str, Any] = {}
            if not end:
                tick, tick_price, reference_quote_context = _resolve_reference_quote(
                    gateway,
                    resolved_symbol,
                    now_epoch=datetime.now(timezone.utc).timestamp(),
                )
                resolved_epoch = quote_tick_epoch(tick)
                if resolved_epoch is not None:
                    reference_quote_as_of = format_observation_utc(resolved_epoch)
                if (
                    tick_price is not None
                    and reference_quote_context.get("usable_for_live_trading") is True
                ):
                    reference_price = tick_price
                    reference_price_source = "live_tick_mid"
            limit = controls.pop("lookback")
            result = compute_support_resistance_payload(
                fetch_history_impl=_fetch_history,
                symbol=resolved_symbol,
                timeframe=timeframe,
                limit=limit,
                start=start,
                end=end,
                volume_weighting=str(volume_weighting),
                reference_price=reference_price,
                reference_price_source=reference_price_source,
                **controls,
            )
            current_price_source = str(
                result.get("current_price_source")
                or "last_completed_bar_close"
            )
            if current_price_source == "live_tick_mid":
                result["current_price_as_of"] = reference_quote_as_of
                result["current_price_time_basis"] = "quote_time"
            else:
                result.setdefault("current_price_as_of", result.get("structure_as_of"))
                result["current_price_time_basis"] = "completed_bar_close_time"
            if reference_quote_as_of is not None:
                result["reference_quote_as_of"] = reference_quote_as_of
            if reference_quote_context:
                result["reference_quote_usable_for_live_trading"] = bool(
                    reference_quote_context.get("usable_for_live_trading")
                )
                for source_key, target_key in (
                    ("freshness_state", "reference_quote_freshness_state"),
                    ("freshness_reason", "reference_quote_freshness_reason"),
                ):
                    value = reference_quote_context.get(source_key)
                    if value is not None:
                        result[target_key] = value
                for key in (
                    "quote_source",
                    "quote_source_state",
                    "spread_quality",
                    "execution_blockers",
                    "quote_source_conflict",
                ):
                    if reference_quote_context.get(key) not in (None, [], {}):
                        result[f"reference_{key}"] = reference_quote_context[key]
                if (
                    reference_price is None
                    and result.get("current_price_source")
                    == "last_completed_bar_close"
                ):
                    result["reference_price_warning_code"] = (
                        "reference_price_fallback_last_close"
                    )
                    result.setdefault("warnings", []).append(
                        {
                            "code": "reference_price_fallback_last_close",
                            "message": (
                                "The latest quote was not usable for live trading, so "
                                "distances and nearest-level ordering use the latest "
                                "completed bar close."
                            ),
                        }
                    )
            result["lookback_bars"] = limit
            if isinstance(result.get("warnings"), list):
                result["warnings"] = _normalize_warning_list(result["warnings"])
            detail_value = str(detail).strip().lower()
            if detail_value in {"summary"}:
                detail_value = "compact"
            if detail_value == "compact":
                payload = compact_support_resistance_payload(result)
            elif detail_value == "standard":
                payload = standard_support_resistance_payload(result)
            else:
                detail_value = "full"
                payload = full_support_resistance_payload(result)
            if reference_quote_context:
                for key in (
                    "quote_source",
                    "quote_source_state",
                    "spread_quality",
                    "execution_blockers",
                    "quote_source_conflict",
                ):
                    if reference_quote_context.get(key) not in (None, [], {}):
                        payload[f"reference_{key}"] = reference_quote_context[key]
            payload["detail"] = detail_value
            payload["symbol"] = resolved_symbol
            if symbol_input is not None:
                payload["symbol_input"] = symbol_input
            payload.setdefault("timezone", "UTC")
            if digits_value is not None:
                payload["price_precision"] = digits_value
                payload = _round_level_payload_prices(payload, digits=digits_value)
            return attach_completed_bar_input_policy(payload)
        except MT5ConnectionError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"Error computing support/resistance levels: {str(exc)}"}

    return run_mt5_logged_operation(
        logger,
        operation="support_resistance_levels",
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        start=start,
        end=end,
        tolerance_pct=tolerance_pct,
        min_touches=min_touches,
        max_levels=max_levels,
        max_distance_pct=max_distance_pct,
        volume_weighting=volume_weighting,
        reaction_bars=reaction_bars,
        adx_period=adx_period,
        decay_half_life_bars=decay_half_life_bars,
        detail=detail,
        func=_run,
    )
