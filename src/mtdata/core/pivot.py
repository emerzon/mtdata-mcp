
import logging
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
from ..utils.level_confluence import (
    collect_levels,
    coverage_note,
    find_zones,
    zone_tolerance,
)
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
    AUTO_TIMEFRAMES,
    find_levels,
    shape_levels,
    show_tolerance,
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


_LEVEL_PRICE_FIELD_NAMES = frozenset(
    {
        "value",
        "price",
        "reference_price",
        "current_price",
        "zone_low",
        "zone_high",
        "low",
        "high",
        "width",
    }
)


def _round_level_price(value: Any, *, digits: int) -> Any:
    return round_finite(value, digits, on_invalid="passthrough")


def _round_level_payload_prices(value: Any, *, digits: Optional[int], key: Optional[str] = None) -> Any:
    if digits is None:
        return value
    if key == "tolerance":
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
    spread, digits = compute_spread_metrics(bid, ask)["spread"], symbol_price_digits_optional(info)
    return {
        "price": price,
        "source": f"live_tick_{side}",
        "as_of": format_observation_utc(epoch),
        "spread": spread if digits is None else _round_level_price(spread, digits=digits),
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
        "message": (
            f"Distances start from the last bar's close, because the live quote was not used: {live['rejected']}."
        ),
    }] if "rejected" in live else []
    return close, {
        "current_price": close,
        "current_price_source": "last_completed_bar_close",
        "current_price_as_of": format_epoch_utc(closed_epoch),
    }, warnings


def _load_bars(symbol: str, timeframe: str, count: int, **window: Any) -> tuple[Any, List[Dict[str, Any]]]:
    """Return the newest complete bars of the window and what the loader warns about."""
    bars = _fetch_history(symbol, timeframe, count, **window)
    if bars.empty:
        raise NoHistory(f"{symbol} has no complete {timeframe} bar in this period.")
    return bars, [
        {"code": "history_quality", "timeframe": timeframe, "message": text}
        for text in bars.attrs.get("warnings", [])
    ]


def _load_pivot_bar(symbol: str, timeframe: str, end: Optional[str]) -> tuple[Any, List[Dict[str, Any]]]:
    """Return the last complete bar (before ``end``, if given), and warnings about it."""
    bars, warnings = _load_bars(symbol, timeframe, 3, end=end)
    return bars.iloc[-1], warnings


def _level_error(operation: str, exc: Exception) -> Dict[str, Any]:
    """Say what failed and what to do about it."""
    if isinstance(exc, NoHistory):
        code = "no_data"
        remediation = "Choose a longer period in which the symbol was traded, or leave out start and end."
    elif isinstance(exc, MT5ConnectionError):
        code, remediation = "mt5_connection_error", None
    elif isinstance(exc, RuntimeError):
        code = "history_unavailable"
        remediation = (
            "Fix the cause named in the error. If MetaTrader is still loading bars, try again in a few seconds."
        )
    else:
        code, remediation = "tool_error", None
    return build_error_payload(str(exc), code=code, operation=operation, remediation=remediation)


_LEVELS_NOTE = (
    "Past turning points for orientation. In tests on 14 markets price turned back here "
    "as often as at any other price at the same distance."
)


_CONFLUENCE_NOTE = (
    "Zones for orientation. Nearly as many appear by chance, and in tests on 14 markets price "
    "turned back here as often as at any other price."
)


def _auto_or_timeframe(timeframe: Optional[str]) -> str:
    name = str(timeframe or "auto").strip().upper()
    if name == "AUTO":
        return "auto"
    if name not in TIMEFRAME_MAP:
        raise ValueError(invalid_timeframe_error(name, TIMEFRAME_MAP))
    return name


def _level_controls(operation: str, **values: Any) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Normalize shared level-tool controls before any broker or history access."""
    ceilings = {
        "lookback": 20_000,
        "volume_profile_max_tick_window_days": _MAX_TICK_WINDOW_DAYS,
        "volume_profile_max_ticks": _MAX_TICKS,
        "volume_profile_max_m1_bars": _MAX_M1_BARS,
    }
    for name, raw in values.items():
        if raw is None and name in {"tolerance_pct", "tolerance_points", "max_distance_pct"}:
            continue
        if name in {"tolerance_pct", "tolerance_points", "max_distance_pct"}:
            number = finite_real(raw)
            if number is not None and number >= 0:
                values[name] = number
                continue
            requirement = "finite and non-negative"
        else:
            minimum = 3 if name == "lookback" else 1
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
                    remediation="Increase lookback to at least 3 bars.", example="--lookback 500",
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


def _zone_filter_error(side: str, min_source_families: int, families: List[str]) -> Optional[Dict[str, Any]]:
    """Refuse filters that no zone can pass."""
    if side not in ("both", "above", "below", "support", "resistance"):
        return build_error_payload(
            f"Invalid side {side!r}.", code="invalid_parameter", operation="confluence_levels",
            details={"parameter": "side"}, remediation="Pass both, above, below, support, or resistance.",
        )
    if min_source_families > len(families):
        more = "" if "volume_profile" in families else ", or add a volume profile with volume_profile_source=auto"
        return build_error_payload(
            f"min_source_families={min_source_families}, but this request has only {len(families)} kinds of levels.",
            code="invalid_parameter", operation="confluence_levels",
            details={"parameter": "min_source_families", "enabled_source_families": families},
            remediation=f"Set min_source_families to {len(families)} or less{more}.",
        )
    return None


def _find_symbol_levels(
    symbol: str,
    timeframe: str,
    *,
    lookback: int,
    start: Optional[str],
    end: Optional[str],
    live: Dict[str, Any],
    **settings: Any,
) -> Dict[str, Any]:
    """Load the bars of one timeframe, or of M15 to D1 for ``auto``, and find the levels around the price."""
    names = AUTO_TIMEFRAMES if timeframe == "auto" else (timeframe,)
    history: Dict[str, Any] = {}
    warnings: List[Dict[str, Any]] = []
    for name in names:
        try:
            history[name], notes = _load_bars(
                symbol, name, lookback, start=start, end=end, range_selection="last_n",
            )
        except Exception as exc:
            if name == names[-1] and not history:
                raise
            notes = [{"code": "timeframe_failed", "timeframe": name, "message": f"{name}: {exc}"}]
        warnings += notes
    finest, bars = next(iter(history.items()))
    closed = bar_close_epoch(float(bars["time"].iloc[-1]), finest)
    price, price_fields, price_warnings = _reference_price(live, float(bars["close"].iloc[-1]), closed)
    levels = find_levels(history, price=price, **settings)
    levels["warnings"] = price_warnings + warnings + levels["warnings"]
    return {**price_fields, **levels}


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


def _merged_levels_warning(
    levels: Dict[str, float], bar_range: float, price_step: Optional[float],
) -> List[Dict[str, Any]]:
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
            digits = symbol_price_digits_optional(info)
            methods = [
                {**levels, **_PIVOT_METHOD_INFO.get(levels["method"], {})}
                for levels in compute_pivot_methods(
                    open_price=bar["open"], high_price=bar["high"], low_price=bar["low"], close_price=bar["close"],
                    digits=digits, methods=[selected] if selected else None,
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
            if digits is not None:
                payload["price_precision"] = digits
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
    lookback: Annotated[int, Field(ge=3, le=20_000)] = 500,
    start: Optional[str] = None,
    end: Optional[str] = None,
    tolerance_pct: Annotated[float, Field(ge=0.0)] = 0.15,
    tolerance_points: Annotated[Optional[float], Field(ge=0.0)] = None,
    min_touches: Annotated[int, Field(ge=1)] = 2,
    max_levels: Annotated[int, Field(ge=1)] = 5,
    side: Literal["both", "above", "below", "support", "resistance"] = "both",
    max_distance_pct: Annotated[Optional[float], Field(ge=0.0)] = None,
    min_source_families: Annotated[int, Field(ge=1)] = 2,
    pivot_method: Optional[PivotMethodLiteral] = None,
    volume_profile_source: Literal["off", "auto", "ticks", "m1_bars"] = "off",
    volume_profile_max_tick_window_days: Annotated[int, Field(ge=1)] = 1,
    volume_profile_max_ticks: Annotated[int, Field(ge=1)] = 50_000,
    volume_profile_max_m1_bars: Annotated[int, Field(ge=1)] = 20_000,
    detail: Literal["compact", "standard", "full"] = "compact",
) -> Dict[str, Any]:
    """Show where levels of different kinds lie close together near the price.

    Groups pivots, past turning points and Fibonacci levels, and with `volume_profile_source`
    also a volume profile, that are no further apart than the tolerance. A zone needs levels of
    `min_source_families` kinds. Zones are listed by distance.

    A map for orientation, not a signal: pivots are so dense that 12.0 of 12.4 zones also appear
    when the other levels are moved at random, and in 45,000 cases on 14 markets price turned back
    at 50% of the zones and at 50% of other prices, however many kinds of levels agreed.

    `price` is the middle level of a zone and `range` runs from its lowest to its highest level.
    By default pivots come from the last complete day, and turning points from M15, H1, H4 and D1.
    Prices are bid prices. `detail="standard"` lists the levels of each zone.
    Use `support_resistance_levels` for the turning points alone.
    """

    def _run() -> Dict[str, Any]:
        try:
            range_error = validate_historical_range(start, end)
            if range_error is not None:
                return range_error
            pivot_tf = str(pivot_timeframe or "D1").strip().upper()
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
            sr_tf = _auto_or_timeframe(sr_timeframe)
            controls, error = _level_controls(
                "confluence_levels", lookback=lookback, min_touches=min_touches, max_levels=max_levels,
                tolerance_pct=tolerance_pct, max_distance_pct=max_distance_pct, tolerance_points=tolerance_points,
                min_source_families=min_source_families, volume_profile_max_ticks=volume_profile_max_ticks,
                volume_profile_max_tick_window_days=volume_profile_max_tick_window_days,
                volume_profile_max_m1_bars=volume_profile_max_m1_bars,
            )
            families = ["pivot_formula", "touch_derived", "swing_fibonacci"]
            if volume_profile_source != "off":
                families.append("volume_profile")
            error = error or _zone_filter_error(side, controls["min_source_families"], families)
            if error:
                return error

            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (symbol_error, info):
                if symbol_error:
                    return {"error": symbol_error}
                point = symbol_price_point(info)
                if controls["tolerance_points"] and point is None:
                    return build_error_payload(
                        "tolerance_points requires a positive broker point size.", code="invalid_parameter",
                        operation="confluence_levels", details={"parameter": "tolerance_points"},
                        remediation="Use tolerance_pct when the broker point size is unavailable.",
                    )
                live = {} if end else _live_price(gateway, resolved_symbol, info)
            # The loader takes the same lock, so it can only run after the guard.
            bar, warnings = _load_pivot_bar(resolved_symbol, pivot_tf, end)
            # Every level takes part, whatever max_levels says about the zones to return.
            found = _find_symbol_levels(
                resolved_symbol, sr_tf, lookback=controls["lookback"], start=start, end=end, live=live,
                min_touches=controls["min_touches"], max_levels=None,
            )
            # What is said about one side of the turning points does not hold for the zones.
            level_warnings = [item for item in found["warnings"] if "side" not in item]
            warnings = level_warnings + [item for item in warnings if item not in level_warnings]
            profile = None
            if volume_profile_source != "off":
                try:
                    profile = compute_volume_profile_payload(
                        symbol=resolved_symbol, start=start or found["scan_window"]["start"], end=end,
                        source=volume_profile_source, bucket_count=80, round_prices=False,
                        max_tick_window_days=controls["volume_profile_max_tick_window_days"],
                        max_ticks=controls["volume_profile_max_ticks"],
                        max_m1_bars=controls["volume_profile_max_m1_bars"],
                    )
                except Exception as exc:
                    profile = {"error": str(exc)}
                if profile.get("error"):
                    warnings.append({"code": "volume_profile_unavailable", "message": str(profile["error"])})
                    profile = None

            price = found["current_price"]
            levels = collect_levels(
                pivot_methods=compute_pivot_methods(
                    open_price=bar["open"], high_price=bar["high"], low_price=bar["low"], close_price=bar["close"],
                    methods=[method_filter] if method_filter else None, round_levels=False,
                ),
                turning_points=[
                    row for name in ("supports", "resistances", "ranges") for row in found[name]
                    if row["touches"] >= controls["min_touches"]
                ],
                fibonacci=found["fibonacci"],
                volume_profile=profile,
                price=price,
            )
            tolerance = zone_tolerance(price, controls["tolerance_pct"], controls["tolerance_points"], point)
            zones = find_zones(
                levels, price=price, tolerance=tolerance["price"], side=side,
                min_source_families=controls["min_source_families"], max_distance_pct=controls["max_distance_pct"],
            )
            shown = zones[: controls["max_levels"]]
            note = coverage_note(zones, shown, side)
            detail_value = detail if detail in {"standard", "full"} else "compact"
            opened = float(bar["time"])
            local_time = _use_client_tz()
            show_time = _format_time_minimal_local if local_time else _format_time_minimal
            digits = symbol_price_digits_optional(info)
            payload: Dict[str, Any] = {
                "success": True,
                "symbol": resolved_symbol,
                **({"symbol_input": symbol_input} if symbol_input is not None else {}),
                "reference_price": price,
                "reference_price_source": found["current_price_source"],
                "reference_price_as_of": found["current_price_as_of"],
                **({"spread": found["spread"]} if found.get("spread") is not None else {}),
                "price_basis": symbol_candle_price_basis(info),
                "levels": shown,
                **({"coverage_note": note} if note else {}),
                **({"volume_profile": {key: profile[key] for key in ("profile_source", "window")}} if profile else {}),
                "pivot_period": {"start": show_time(opened), "end": show_time(bar_close_epoch(opened, pivot_tf))},
                "timezone": display_timezone_label(
                    use_client_tz=local_time, fallback="UTC", resolve_client_tz=_resolve_client_tz,
                ),
                **({"price_precision": digits} if digits is not None else {}),
            }
            if detail_value == "compact":
                payload["levels"] = [
                    {key: value for key, value in zone.items() if key != "sources"} for zone in shown
                ]
            else:
                payload.update(
                    detail=detail_value, note=_CONFLUENCE_NOTE, pivot_timeframe=pivot_tf, sr_timeframe=sr_tf,
                    tolerance=show_tolerance(tolerance), min_source_families=controls["min_source_families"],
                    enabled_source_families=families, level_counts={"levels": len(levels), "zones": len(zones)},
                )
            if detail_value == "full":
                payload["candidates"] = levels
            if warnings:
                payload["warnings"] = warnings
            return attach_completed_bar_input_policy(_round_level_payload_prices(payload, digits=digits))
        except Exception as exc:
            return _level_error("confluence_levels", exc)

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
        volume_profile_source=volume_profile_source,
        volume_profile_max_tick_window_days=volume_profile_max_tick_window_days,
        volume_profile_max_ticks=volume_profile_max_ticks,
        volume_profile_max_m1_bars=volume_profile_max_m1_bars,
        detail=detail,
        func=_run,
    )


@mcp.tool()
def support_resistance_levels(
    symbol: str,
    timeframe: AutoTimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=3, le=20_000)] = 500,
    start: Optional[str] = None,
    end: Optional[str] = None,
    tolerance_pct: Annotated[Optional[float], Field(ge=0.0)] = None,
    min_touches: Annotated[int, Field(ge=1)] = 2,
    max_levels: Annotated[int, Field(ge=1)] = 4,
    max_distance_pct: Annotated[Optional[float], Field(ge=0.0)] = None,
    detail: Literal["compact", "standard", "full"] = "compact",
) -> Dict[str, Any]:
    """Map the prices nearest to the current one at which price turned before.

    A map for orientation, not a signal: in 94,000 cases on 14 markets from M5 to D1 price
    turned back at 47.5% of such levels and at 47.5% of other prices at the same distance,
    however often a level had been touched. Levels that were never broken held less often (44%).

    Each side lists its nearest levels: `supports` below the price, `resistances` above it,
    and `ranges` that contain it. A level is the median of its touches and reaches from
    `zone_low` to `zone_high`. `status` is intact (no close beyond it since the first touch),
    broken, or role_reversal (broken, then touched from the other side); `crossings` counts
    how often closes went through.
    Prices are bid prices: the stop of a short trade is triggered by the ask, one `spread` higher.
    `timeframe="auto"` merges levels from M15, H1, H4 and D1, and `lookback` is the number of
    bars per timeframe. By default touches within half an ATR(14) form one level.
    `detail="standard"` adds when each level was first touched and the settings of each
    timeframe, `detail="full"` adds Fibonacci levels.
    Use `pivot_compute_points` for formula levels of the last bar and `confluence_levels` to
    see which kinds of levels lie together.
    """

    def _run() -> Dict[str, Any]:
        try:
            controls, error = _level_controls(
                "support_resistance_levels", lookback=lookback, min_touches=min_touches, max_levels=max_levels,
                tolerance_pct=tolerance_pct, max_distance_pct=max_distance_pct,
            )
            if error:
                return error
            range_error = validate_historical_range(start, end)
            if range_error is not None:
                return range_error
            timeframe_value = _auto_or_timeframe(timeframe)
            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (symbol_error, info):
                if symbol_error:
                    return {"error": symbol_error}
                live = {} if end else _live_price(gateway, resolved_symbol, info)
            detail_value = detail if detail in {"standard", "full"} else "compact"
            levels = shape_levels(
                _find_symbol_levels(resolved_symbol, timeframe_value, start=start, end=end, live=live, **controls),
                detail_value,
            )
            warnings = levels.pop("warnings")
            digits = symbol_price_digits_optional(info)
            payload = {
                "success": True,
                "symbol": resolved_symbol,
                **({"symbol_input": symbol_input} if symbol_input is not None else {}),
                "timeframe": timeframe_value,
                "price_basis": symbol_candle_price_basis(info),
                **_round_level_payload_prices(levels, digits=digits),
                "timezone": "UTC",
                **({"price_precision": digits} if digits is not None else {}),
                "detail": detail_value,
                **({"note": _LEVELS_NOTE} if detail_value != "compact" else {}),
                **({"warnings": warnings} if warnings else {}),
            }
            return attach_completed_bar_input_policy(payload)
        except Exception as exc:
            return _level_error("support_resistance_levels", exc)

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
        detail=detail,
        func=_run,
    )
