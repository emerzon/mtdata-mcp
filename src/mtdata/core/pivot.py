
import logging
from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import attach_completed_bar_input_policy
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..bootstrap.settings import mt5_config
from ..shared.constants import CALENDAR_TIMEFRAMES
from ..shared.schema import (
    _PIVOT_METHODS,
    AutoTimeframeLiteral,
    DetailLiteral,
    PivotMethodLiteral,
    TimeframeLiteral,
)
from ..utils.coercion import round_finite
from ..utils.level_confluence import (
    collect_levels,
    coverage_note,
    find_zones,
    zone_tolerance,
)
from ..utils.mt5 import (
    ensure_mt5_connection_or_raise,
    resolve_public_symbol,
    symbol_candle_price_basis,
    symbol_price_digits_optional,
    symbol_price_point,
)
from ..utils.mt5 import symbol_history_guard as _symbol_ready_guard
from ..utils.pivot_points import compute_pivot_methods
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
)
from ..utils.time import (
    timezone_label as _timezone_object_label,
)
from ..utils.utils import _positive_float_attr, validate_historical_range
from ._mcp_instance import mcp
from .level_inputs import (
    WrongSetting,
    known_timeframe,
    level_error,
    live_price,
    load_bars,
    non_negative,
    reference_price,
    whole_number,
)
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


def _load_pivot_bar(symbol: str, timeframe: str, end: Optional[str]) -> tuple[Any, List[Dict[str, Any]]]:
    """Return the last complete bar (before ``end``, if given), and warnings about it."""
    bars, warnings = load_bars(symbol, timeframe, 3, end=end)
    return bars.iloc[-1], warnings


_MAX_LOOKBACK = 20_000
_LEVELS_NOTE = (
    "Past turning points for orientation. In tests on 14 markets price turned back here "
    "as often as at any other price at the same distance."
)


_CONFLUENCE_NOTE = (
    "Zones for orientation. Nearly as many appear by chance, and in tests on 14 markets price "
    "turned back here as often as at any other price."
)


def _auto_or_timeframe(name: str, timeframe: Optional[str]) -> str:
    return "auto" if str(timeframe or "auto").strip().lower() == "auto" else known_timeframe(name, timeframe)


def _pivot_method(name: str, method: Optional[str]) -> Optional[str]:
    chosen = None if method is None else str(method).strip().lower()
    if chosen and chosen not in _PIVOT_METHODS:
        raise WrongSetting(name, f"Invalid pivot method: {chosen}. Valid methods: {', '.join(_PIVOT_METHODS)}")
    return chosen or None


def _check_zone_filters(side: str, min_source_families: int, families: List[str]) -> None:
    """Refuse filters that no zone can pass."""
    if side not in ("both", "above", "below", "support", "resistance"):
        raise WrongSetting("side", f"Invalid side {side!r}.", "Pass both, above, below, support, or resistance.")
    if min_source_families > len(families):
        more = "" if "volume_profile" in families else ", or add a volume profile with volume_profile_source=auto"
        raise WrongSetting(
            "min_source_families",
            f"min_source_families={min_source_families}, but this request has only {len(families)} kinds of levels: "
            f"{', '.join(families)}.",
            f"Set min_source_families to {len(families)} or less{more}.",
        )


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
            history[name], notes = load_bars(
                symbol, name, lookback, start=start, end=end, range_selection="last_n",
            )
        except Exception as exc:
            if name == names[-1] and not history:
                raise
            notes = [{"code": "timeframe_failed", "timeframe": name, "message": f"{name}: {exc}"}]
        warnings += notes
    finest, bars = next(iter(history.items()))
    closed = bar_close_epoch(float(bars["time"].iloc[-1]), finest)
    price, price_fields, price_warnings = reference_price(live, float(bars["close"].iloc[-1]), closed)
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
            method_filter = _pivot_method("method", method)
            known_timeframe("timeframe", timeframe)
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
                live = {} if cutoff else live_price(gateway, resolved_symbol, info)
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
            price, price_fields, price_warnings = reference_price(live, float(bar["close"]), closed)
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
            return level_error("pivot_compute_points", exc)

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
            method_filter = _pivot_method("pivot_method", pivot_method)
            pivot_tf = known_timeframe("pivot_timeframe", pivot_timeframe or "D1")
            sr_tf = _auto_or_timeframe("sr_timeframe", sr_timeframe)
            lookback_bars = whole_number("lookback", lookback, 3, _MAX_LOOKBACK)
            touches, count = whole_number("min_touches", min_touches), whole_number("max_levels", max_levels)
            width_pct = non_negative("tolerance_pct", tolerance_pct)
            width_points = non_negative("tolerance_points", tolerance_points)
            reach = non_negative("max_distance_pct", max_distance_pct)
            kinds = whole_number("min_source_families", min_source_families)
            profile_limits = {
                "max_tick_window_days": whole_number(
                    "volume_profile_max_tick_window_days", volume_profile_max_tick_window_days, 1, _MAX_TICK_WINDOW_DAYS,
                ),
                "max_ticks": whole_number("volume_profile_max_ticks", volume_profile_max_ticks, 1, _MAX_TICKS),
                "max_m1_bars": whole_number("volume_profile_max_m1_bars", volume_profile_max_m1_bars, 1, _MAX_M1_BARS),
            }
            families = ["pivot_formula", "touch_derived", "swing_fibonacci"]
            if volume_profile_source != "off":
                families.append("volume_profile")
            _check_zone_filters(side, kinds, families)

            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (symbol_error, info):
                if symbol_error:
                    return {"error": symbol_error}
                point = symbol_price_point(info)
                if width_points and point is None:
                    raise WrongSetting(
                        "tolerance_points", f"{resolved_symbol} has no known point size.", "Use tolerance_pct instead.",
                    )
                live = {} if end else live_price(gateway, resolved_symbol, info)
            # The loader takes the same lock, so it can only run after the guard.
            bar, warnings = _load_pivot_bar(resolved_symbol, pivot_tf, end)
            # Every level takes part, whatever max_levels says about the zones to return.
            found = _find_symbol_levels(
                resolved_symbol, sr_tf, lookback=lookback_bars, start=start, end=end, live=live,
                min_touches=touches, max_levels=None,
            )
            # What is said about one side of the turning points does not hold for the zones.
            level_warnings = [item for item in found["warnings"] if "side" not in item]
            warnings = level_warnings + [item for item in warnings if item not in level_warnings]
            profile = None
            if volume_profile_source != "off":
                try:
                    profile = compute_volume_profile_payload(
                        symbol=resolved_symbol, start=start or found["scan_window"]["start"], end=end,
                        source=volume_profile_source, bucket_count=80, round_prices=False, **profile_limits,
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
                    if row["touches"] >= touches
                ],
                fibonacci=found["fibonacci"],
                volume_profile=profile,
                price=price,
            )
            tolerance = zone_tolerance(price, width_pct, width_points, point)
            zones = find_zones(
                levels, price=price, tolerance=tolerance["price"], side=side, min_source_families=kinds,
                max_distance_pct=reach,
            )
            shown = zones[:count]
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
                    tolerance=show_tolerance(tolerance), min_source_families=kinds,
                    enabled_source_families=families, level_counts={"levels": len(levels), "zones": len(zones)},
                )
            if detail_value == "full":
                payload["candidates"] = levels
            if warnings:
                payload["warnings"] = warnings
            return attach_completed_bar_input_policy(_round_level_payload_prices(payload, digits=digits))
        except Exception as exc:
            return level_error("confluence_levels", exc)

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
            settings = {
                "lookback": whole_number("lookback", lookback, 3, _MAX_LOOKBACK),
                "min_touches": whole_number("min_touches", min_touches),
                "max_levels": whole_number("max_levels", max_levels),
                "tolerance_pct": non_negative("tolerance_pct", tolerance_pct),
                "max_distance_pct": non_negative("max_distance_pct", max_distance_pct),
            }
            range_error = validate_historical_range(start, end)
            if range_error is not None:
                return range_error
            timeframe_value = _auto_or_timeframe("timeframe", timeframe)
            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            gateway.ensure_connection()
            resolved_symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
            with _symbol_ready_guard(resolved_symbol) as (symbol_error, info):
                if symbol_error:
                    return {"error": symbol_error}
                live = {} if end else live_price(gateway, resolved_symbol, info)
            detail_value = detail if detail in {"standard", "full"} else "compact"
            levels = shape_levels(
                _find_symbol_levels(resolved_symbol, timeframe_value, start=start, end=end, live=live, **settings),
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
            return level_error("support_resistance_levels", exc)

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
