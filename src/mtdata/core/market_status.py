"""Market status and trading hours MCP tool."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from zoneinfo import ZoneInfo

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import normalize_output_verbosity_detail
from mtdata.shared.runtime_metadata import (
    attach_mt5_source,
    build_runtime_timezone_meta,
)

from ..bootstrap.settings import load_timezone
from ..shared.market_sessions import (
    MARKET_SESSIONS,
    exchange_state,
    holiday_name,
    next_session,
    session_on,
)
from ..shared.market_status_output import normalize_market_status_output
from ..shared.schema import DetailLiteral
from ..shared.symbols import is_probably_crypto_symbol, is_probably_forex_symbol
from ..utils.coercion import (
    UNPARSED_BOOL,
    coerce_optional_bool,
    parse_bool_like,
)
from ..utils.freshness import closed_session_context
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import (
    MT5ConnectionError,
    _normalize_times_in_struct,
    broker_now,
    ensure_mt5_connection_or_raise,
    resolve_broker_symbol_name,
)
from ..utils.mt5_enums import decode_mt5_enum_label, symbol_trade_mode_name
from ..utils.quote import (
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.time import format_datetime_utc, format_epoch_utc, format_observation_utc
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway

logger = logging.getLogger(__name__)

_SYMBOL_SCHEDULE_LOOKBACK_DAYS = 7
_M1_TIMEFRAME_FALLBACK = 1
_WEEKDAY_NAMES = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


VenueLiteral = Literal[
    "NYSE",
    "NASDAQ",
    "LSE",
    "XETRA",
    "EURONEXT",
    "TSE",
    "HKEX",
    "SSE",
    "ASX",
]
_VENUE_REGIONS = {
    "NYSE": "us",
    "NASDAQ": "us",
    "LSE": "europe",
    "XETRA": "europe",
    "EURONEXT": "europe",
    "TSE": "asia",
    "HKEX": "asia",
    "SSE": "asia",
    "ASX": "asia",
}


def _get_local_time(tz_name: str) -> datetime:
    """Get current time in specified timezone."""
    return datetime.now(ZoneInfo(tz_name))


def _normalize_time(dt: datetime) -> datetime:
    """Normalize datetime for comparison."""
    return dt.replace(second=0, microsecond=0)


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = parse_bool_like(value, allow_none=True)
        if parsed is UNPARSED_BOOL or parsed is None:
            return None
        return bool(parsed)
    numeric = coerce_optional_bool(value)
    if numeric is not None:
        return numeric
    try:
        return bool(value)
    except Exception:
        return None


def _format_local_iso(dt: datetime) -> str:
    return dt.replace(second=0, microsecond=0).isoformat()


def _format_duration(minutes: int) -> str:
    """Format minutes into human-readable duration."""
    if minutes < 60:
        return f"{minutes}min{'s' if minutes != 1 else ''}"
    hours = minutes // 60
    mins = minutes % 60
    if mins == 0:
        return f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{hours}h {mins}min{'s' if mins != 1 else ''}"


def _normalize_timezone_display(
    value: Optional[str],
    *,
    symbol_mode: bool = False,
) -> Optional[str]:
    normalized = str(value or "auto").strip().lower()
    if normalized in {"", "auto"}:
        return "server" if symbol_mode else "local"
    if normalized in {"local", "utc", "server"}:
        return normalized
    return None


def _apply_market_timezone_display(
    status: Dict[str, Any],
    *,
    now_local: datetime,
    display: str,
    server_tzinfo: Any = None,
    server_label: Optional[str] = None,
    exchange_timezone: Optional[str] = None,
) -> Dict[str, Any]:
    out = dict(status)
    exchange_local_time = out.get("local_time")
    out["local_time"] = exchange_local_time
    if display == "local":
        out["display_time"] = exchange_local_time
        out["display_timezone"] = exchange_timezone or "exchange_local"
        return out
    target_tz = timezone.utc if display == "utc" else server_tzinfo
    if target_tz is None:
        target_tz = timezone.utc
    display_time = (
        format_datetime_utc(now_local)
        if display == "utc"
        else now_local.astimezone(target_tz).replace(microsecond=0).isoformat()
    )
    out["exchange_local_time"] = exchange_local_time
    out["display_time"] = display_time
    out["display_timezone"] = (
        "UTC" if display == "utc" else server_label or "UTC"
    )
    for key in ("next_open", "next_close"):
        value = out.get(key)
        if not isinstance(value, str) or not value:
            continue
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            continue
        if parsed.tzinfo is not None:
            out[key] = (
                format_datetime_utc(parsed)
                if display == "utc"
                else parsed.astimezone(target_tz).replace(microsecond=0).isoformat()
            )
    return out


def _runtime_meta_tzinfo(
    meta: Dict[str, Any],
    *,
    allow_offset: bool = False,
) -> tuple[Optional[Any], Optional[str]]:
    tz_name = meta.get("tz")
    if isinstance(tz_name, str) and tz_name.strip():
        try:
            return load_timezone(tz_name.strip()), tz_name.strip()
        except Exception:
            pass
    if allow_offset:
        offset_seconds = meta.get("offset_seconds")
        if offset_seconds is not None:
            try:
                tzinfo = timezone(timedelta(seconds=int(offset_seconds)))
                return tzinfo, tzinfo.tzname(None) or "server"
            except Exception:
                pass
    return None, None


def _check_market_status(market_id: str, now_local: datetime) -> Dict[str, Any]:
    """Check status for a single market."""
    market = MARKET_SESSIONS[market_id]
    calendar = market["exchange_calendar"]
    now = _normalize_time(now_local)
    session = session_on(calendar, now.date())
    state, reason = exchange_state(market_id, now)
    out: Dict[str, Any] = {
        "venue": market_id,
        "name": market["name"],
        "status": state,
        "local_time": _format_local_iso(now_local),
    }
    if reason:
        out["reason"] = reason
    holiday = holiday_name(calendar, now.date())
    if holiday:
        out["holiday"] = holiday
    if session is not None and session.closes_early:
        out.update(early_close=True, early_close_time=f"{session.closes:%H:%M}")

    def _minutes_until(moment: datetime) -> int:
        return int((moment.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds() // 60)

    if state in {"open", "after_hours"}:
        closes = session.closes + (market["after_hours"] if state == "after_hours" else timedelta(0))
        minutes = _minutes_until(closes)
        out.update(next_close=closes.isoformat(), minutes_until_close=minutes)
        if state == "open":
            out["message"] = f"{market_id}: Open (closing in {_format_duration(minutes)})"
        else:
            out.update(next_after_hours_close=closes.isoformat(), minutes_until_after_hours_close=minutes)
            out["message"] = (
                f"{market_id}: After-hours; electronic session ends {closes:%H:%M} "
                f"({_format_duration(minutes)} remaining)"
            )
        return out
    opens = session.lunch[1] if state == "lunch_break" else next_session(calendar, now).opens
    minutes = _minutes_until(opens)
    out.update(next_open=opens.isoformat(), minutes_until_open=minutes)
    label = {
        "lunch_break": "Lunch break (resuming",
        "pre_market": "Pre-market (opening",
    }.get(state, f"Closed - Holiday ({holiday}, opening" if holiday else "Closed (opening")
    out["message"] = f"{market_id}: {label} in {_format_duration(minutes)})"
    return out


def _get_upcoming_holidays(
    market_ids: List[str],
    days_ahead: int = 14,
    *,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """List the days on which exchanges stay closed or close early, one row per date."""
    rows: Dict[str, Dict[str, Any]] = {}
    current_utc = now_utc or datetime.now(timezone.utc)
    for market_id in sorted(market_ids):
        market = MARKET_SESSIONS[market_id]
        calendar = market["exchange_calendar"]
        today = current_utc.astimezone(ZoneInfo(market["timezone"])).date()
        for offset in range(days_ahead + 1):
            day = today + timedelta(days=offset)
            session = session_on(calendar, day)
            holiday = holiday_name(calendar, day)
            if holiday or session is not None and session.closes_early:
                row = rows.setdefault(day.isoformat(), {"date": day.isoformat()})
                if holiday:
                    row.setdefault("closed", {})[market_id] = holiday
                else:
                    row.setdefault("early_close", {})[market_id] = f"{session.closes:%H:%M}"
    return [rows[key] for key in sorted(rows)]


def _symbol_trade_mode_status(gateway: Any, trade_mode: Any) -> Dict[str, Any]:
    modes = {
        "DISABLED": ("disabled", False, False),
        "CLOSEONLY": ("close_only", False, True),
        "LONGONLY": ("long_only", True, True),
        "SHORTONLY": ("short_only", True, True),
        "FULL": ("tradable", True, True),
    }
    name = symbol_trade_mode_name(gateway, trade_mode)
    label = decode_mt5_enum_label(gateway, trade_mode, prefix="SYMBOL_TRADE_MODE_")
    status, can_open, is_tradable = modes.get(name, ("unknown", None, None))

    return {
        "trade_mode": trade_mode,
        "trade_mode_label": label,
        "status": status,
        "can_open_new_positions": can_open,
        "is_tradable": is_tradable,
    }


def _symbol_tick_snapshot(
    symbol: str,
    tick: Any,
    *,
    now_utc: datetime,
    source_metadata: Optional[Dict[str, Any]] = None,
    symbol_info: Any = None,
) -> Dict[str, Any]:
    if tick is None:
        return {
            "tick_available": False,
            "tick_freshness": "missing",
        }

    out: Dict[str, Any] = {
        "tick_available": True,
    }
    if source_metadata:
        out.update(source_metadata)
    quote_epoch = tick_epoch(tick)
    if quote_epoch is not None:
        try:
            quote_as_of = format_observation_utc(quote_epoch)
            out["quote_as_of"] = quote_as_of
            out["last_tick_time"] = quote_as_of
            freshness = build_tick_freshness_context(
                symbol,
                tick_epoch=quote_epoch,
                now_epoch=now_utc.timestamp(),
                item="tick",
                symbol_info=symbol_info,
            )
            if freshness:
                out["data_age_seconds"] = freshness["data_age_seconds"]
                out["last_tick_age_seconds"] = freshness["data_age_seconds"]
                out["tick_freshness"] = freshness.get("freshness_state", "unknown")
                for key in (
                    "data_stale",
                    "usable_for_live_trading",
                    "usable_for_live_trading_basis",
                    "freshness_reason",
                    "timestamp_ahead_of_wall_clock",
                    "timestamp_in_future",
                    "timestamp_skew_seconds",
                    "timestamp_skew_tolerance_seconds",
                    "timestamp_warning",
                    "market_status",
                    "market_status_reason",
                    "market_status_source",
                    "freshness_policy_relaxed",
                    "note",
                ):
                    if freshness.get(key) is not None:
                        out[key] = freshness.get(key)
            else:
                out["tick_freshness"] = "unknown"
        except (OSError, OverflowError, TypeError, ValueError):
            out["tick_freshness"] = "unknown"
    else:
        out["tick_freshness"] = "unknown"

    for field in ("bid", "ask", "last", "volume"):
        value = tick_value(tick, field)
        if value is not None:
            out[field] = value
    enforce_quote_execution_readiness(
        out,
        bid=tick_value(tick, "bid"),
        ask=tick_value(tick, "ask"),
        quote_source_conflict=out.get("quote_source_conflict"),
    )
    return out


def _rate_epoch_seconds(row: Any) -> Optional[float]:
    value = None
    if isinstance(row, dict):
        value = row.get("time")
    else:
        try:
            value = row["time"]
        except (IndexError, KeyError, TypeError, ValueError):
            value = getattr(row, "time", None)

    if isinstance(value, bool):
        return None
    try:
        epoch = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(epoch):
        return None
    return epoch


def _minute_bounds(minutes: List[int], *, max_missing_minutes: int = 1) -> List[Tuple[int, int]]:
    """Return inferred half-open intervals while bridging small tick gaps."""
    normalized = sorted(
        {int(minute) for minute in minutes if 0 <= int(minute) < 24 * 60}
    )
    if not normalized:
        return []

    bounds: List[Tuple[int, int]] = []
    start = normalized[0]
    previous = normalized[0]
    for minute in normalized[1:]:
        if minute <= previous + int(max_missing_minutes) + 1:
            previous = minute
            continue
        bounds.append((start, previous + 1))
        start = previous = minute
    bounds.append((start, previous + 1))
    return bounds


def _minute_ranges(minutes: List[int]) -> List[str]:
    """Format inferred UTC minute-of-day intervals."""

    def _label(minute: int) -> str:
        hour, minute_of_hour = divmod(minute, 60)
        return f"{hour:02d}:{minute_of_hour:02d}"

    return [
        f"{_label(start)}-{_label(end)}"
        for start, end in _minute_bounds(minutes)
    ]


def _infer_symbol_schedule_from_recent_candles(
    symbol: str,
    gateway: Any,
    *,
    now_utc: datetime,
) -> Dict[str, Any]:
    lookback_days = _SYMBOL_SCHEDULE_LOOKBACK_DAYS
    base: Dict[str, Any] = {
        "source": "recent_m1_candles",
        "lookback_days": lookback_days,
        "timeframe": "M1",
    }
    timeframe = getattr(gateway, "TIMEFRAME_M1", _M1_TIMEFRAME_FALLBACK)
    # Include the full matching weekday from the prior week. An exact rolling
    # timestamp would discard later session minutes just when today reaches
    # them, leaving no complete prior-day schedule to compare against.
    start_utc = (now_utc - timedelta(days=lookback_days)).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    try:
        rates = gateway.copy_rates_range(symbol, timeframe, start_utc, now_utc)
    except Exception as exc:
        logger.warning("Failed to infer market schedule for %s from candles: %s", symbol, exc)
        return {
            **base,
            "confidence": "unavailable",
            "candles_analyzed": 0,
            "error": str(exc),
        }

    if rates is None or len(rates) == 0:
        return {
            **base,
            "confidence": "unavailable",
            "candles_analyzed": 0,
        }
    rates = _normalize_times_in_struct(rates)

    slots: set[Tuple[int, int]] = set()
    active_weekdays: set[int] = set()
    weekend_candles = 0
    saturday_candles = 0
    sunday_candles = 0
    observed_minutes: set[int] = set()
    start_epoch, end_epoch = start_utc.timestamp(), now_utc.timestamp()
    for row in rates:
        epoch = _rate_epoch_seconds(row)
        if epoch is None or not start_epoch <= epoch <= end_epoch:
            continue
        minute_key = int(epoch // 60)
        if minute_key in observed_minutes:
            continue
        observed_minutes.add(minute_key)
        candle_time = datetime.fromtimestamp(epoch, tz=timezone.utc)
        weekday = candle_time.weekday()
        minute_of_day = candle_time.hour * 60 + candle_time.minute
        slots.add((weekday, minute_of_day))
        active_weekdays.add(weekday)
        if weekday >= 5:
            weekend_candles += 1
        if weekday == 5:
            saturday_candles += 1
        elif weekday == 6:
            sunday_candles += 1

    candle_count = len(observed_minutes)
    if candle_count == 0:
        return {
            **base,
            "confidence": "unavailable",
            "candles_analyzed": 0,
        }

    current_weekday = now_utc.weekday()
    current_minute = now_utc.hour * 60 + now_utc.minute
    active_intervals_by_day: Dict[str, List[str]] = {}
    current_time_in_active_session = False
    for weekday in sorted(active_weekdays):
        minutes = [minute for day, minute in slots if day == weekday]
        active_intervals_by_day[_WEEKDAY_NAMES[weekday]] = _minute_ranges(minutes)
        if weekday == current_weekday:
            current_time_in_active_session = any(
                start <= current_minute < end
                for start, end in _minute_bounds(minutes)
            )

    active_slot_count = len(slots)
    active_minute_coverage = active_slot_count / (7 * 24 * 60)
    inferred_24_7 = active_minute_coverage >= 0.90 and all(
        weekday in active_weekdays for weekday in range(7)
    )
    confidence = "medium" if candle_count >= 20 and active_slot_count >= 2 else "low"
    if inferred_24_7 and candle_count >= 100:
        confidence = "high"

    return {
        **base,
        "confidence": confidence,
        "candles_analyzed": candle_count,
        "active_weekdays": [_WEEKDAY_NAMES[weekday] for weekday in sorted(active_weekdays)],
        "active_intervals_utc": active_intervals_by_day,
        "active_minute_coverage": round(active_minute_coverage, 6),
        # Sunday evening bars are the normal FX weekly reopen. Saturday
        # activity is the reliable discriminator for true weekend trading.
        "trades_on_weekends": saturday_candles > 0,
        "weekend_candles": weekend_candles,
        "saturday_candles": saturday_candles,
        "sunday_candles": sunday_candles,
        "current_time_in_active_session": current_time_in_active_session,
        "inferred_24_7": inferred_24_7,
    }


def _symbol_market_now(
    now_utc: datetime,
    *,
    display: str,
    server: Dict[str, Any],
    client: Dict[str, Any],
) -> tuple[str, str, str]:
    display_mode = str(display or "server").strip().lower()
    if display_mode == "utc":
        return "utc", "UTC", format_datetime_utc(now_utc)
    if display_mode == "local":
        client_tzinfo, client_label = _runtime_meta_tzinfo(client)
        if client_tzinfo is not None:
            market_now = now_utc.astimezone(client_tzinfo).replace(microsecond=0).isoformat()
            return "client", client_label or "local", market_now
        return "utc", "UTC", format_datetime_utc(now_utc)
    server_tzinfo, server_label = _runtime_meta_tzinfo(server, allow_offset=True)
    if server_tzinfo is not None:
        market_now = now_utc.astimezone(server_tzinfo).replace(microsecond=0).isoformat()
        return "server", server_label or "server", market_now
    return "utc", "UTC", format_datetime_utc(now_utc)


def _status_symbol_info(gateway: Any, requested: str) -> Tuple[str, Any]:
    name = resolve_broker_symbol_name(requested, gateway=gateway)
    info = gateway.symbol_info(name)
    if info is None and name == requested and requested.islower():
        # Plain lowercase shorthand when broker discovery is unavailable.
        name = requested.upper()
        info = gateway.symbol_info(name)
    broker_name = getattr(info, "name", None)
    if isinstance(broker_name, str) and broker_name.casefold() == name.casefold():
        name = broker_name
    return name, info


def _check_symbol_market_status(
    symbol: str,
    *,
    detail: str,
    timezone_display: str = "server",
    gateway: Any = None,
) -> Dict[str, Any]:
    symbol_input = str(symbol or "").strip()
    if not symbol_input:
        return {"error": "symbol cannot be empty."}

    mt5_gateway = gateway if gateway is not None else create_mt5_gateway(
        ensure_connection_impl=ensure_mt5_connection_or_raise,
    )
    try:
        mt5_gateway.ensure_connection()
    except MT5ConnectionError as exc:
        return {"error": str(exc)}

    symbol_name, info = _status_symbol_info(mt5_gateway, symbol_input)
    if info is None:
        return {"error": f"Symbol {symbol_name} not found"}

    query_started_utc = broker_now()
    trade_mode = getattr(info, "trade_mode", None)
    mode_status = _symbol_trade_mode_status(mt5_gateway, trade_mode)
    raw_tick = mt5_gateway.symbol_info_tick(symbol_name)
    tick, quote_source = resolve_quote_tick(
        mt5_gateway,
        symbol_name,
        raw_tick,
        now_epoch=query_started_utc.timestamp(),
    )
    now_utc = broker_now()
    tick_status = _symbol_tick_snapshot(
        symbol_name,
        tick,
        now_utc=now_utc,
        source_metadata=quote_source,
        symbol_info=info,
    )
    schedule_status = _infer_symbol_schedule_from_recent_candles(
        symbol_name,
        mt5_gateway,
        now_utc=now_utc,
    )

    trade_mode_can_open = _coerce_optional_bool(mode_status["can_open_new_positions"])
    can_open = trade_mode_can_open
    live_ready = _coerce_optional_bool(tick_status.get("usable_for_live_trading"))
    tick_freshness = tick_status.get("tick_freshness")
    reason = None
    is_crypto_symbol = is_probably_crypto_symbol(symbol_name)
    recent_schedule_allows_now = (
        _coerce_optional_bool(schedule_status.get("current_time_in_active_session"))
        is True
    )
    schedule_match = _coerce_optional_bool(
        schedule_status.get("current_time_in_active_session")
    )
    if schedule_match is False or live_ready is False:
        local_session_open: Optional[bool] = False
    elif schedule_match is True and live_ready is True:
        local_session_open = True
    else:
        local_session_open = None
    # A quote that has just arrived proves that the market is open, whatever a calendar says.
    scheduled_closure = None if tick_freshness == "live" else closed_session_context(
        symbol_name,
        now_epoch=now_utc.timestamp(),
        item="tick",
        symbol_info=info,
    )
    if (
        can_open is True
        and scheduled_closure is not None
        and not is_crypto_symbol
        and (
            scheduled_closure.get("session_calendar") is not None
            or not recent_schedule_allows_now
        )
    ):
        reason = str(
            scheduled_closure.get("market_status_reason")
            or "scheduled_closure"
        )
        open_state = (
            "weekend_closed"
            if reason == "weekend"
            else "holiday_closed"
            if reason == "holiday"
            else "session_closed"
        )
        can_open = False
    elif can_open is True and live_ready is not True:
        can_open = False
        if schedule_match is False:
            open_state = "session_closed"
            reason = "not_in_recent_session"
        else:
            open_state = "quote_not_live_ready"
            reason = (
                "submission_tick_not_fresh"
                if tick_status.get("send_path_tick_fresh") is False and tick_freshness == "live"
                else "quote_source_conflict"
                if isinstance(tick_status.get("quote_source_conflict"), dict)
                else f"quote_{tick_status['spread_quality']}"
                if str(tick_status.get("spread_quality") or "") not in {"", "two_sided"}
                else str(tick_status.get("freshness_reason") or "quote_not_live_ready")
            )
    elif can_open is True and tick_freshness in {"live", "recent"}:
        open_state = "probably_open"
    elif can_open is True:
        open_state = "trade_mode_allows_opening"
    elif can_open is False:
        open_state = mode_status["status"]
    else:
        open_state = "unknown"

    if scheduled_closure is not None and reason:
        message = (
            f"{symbol_name}: closed for the scheduled {reason.replace('_', ' ')} "
            "window even though MT5 trade_mode allows opening."
        )
    else:
        message = (
            f"{symbol_name}: {open_state.replace('_', ' ')} "
            "(heuristic from MT5 trade_mode and tick freshness)."
        )

    observed_epoch = now_utc.timestamp()
    fetched_epoch = observed_epoch
    result: Dict[str, Any] = {
        "success": True,
        "mode": "symbol",
        "symbol": symbol_name,
        "status": open_state,
        "status_source": "trade_mode_and_tick_freshness",
        "status_confidence": "heuristic",
        "heuristic_note": _symbol_status_heuristic_note(symbol_name),
        "can_open_new_positions": can_open,
        "is_tradable": _coerce_optional_bool(mode_status["is_tradable"]),
        "is_tradable_confidence": "broker_trade_mode",
        "is_tradable_means": "broker_trade_mode",
        "tradable_now": can_open,
        "trade_mode_allows_opening": trade_mode_can_open,
        "trade_mode_label": mode_status.get("trade_mode_label"),
        "tick_freshness": tick_freshness,
        "schedule_source": schedule_status["source"],
        "schedule_confidence": schedule_status["confidence"],
        "current_time_in_recent_session": local_session_open,
        "trades_on_weekends": schedule_status.get("trades_on_weekends"),
        "inferred_24_7": schedule_status.get("inferred_24_7"),
        "session_context": {
            "source": "recent_m1_candles_and_quote_readiness",
            "schedule_source": schedule_status["source"],
            "confidence": schedule_status["confidence"],
            "schedule_match": schedule_match,
            "quote_live_ready": live_ready,
            "local_session_open": local_session_open,
            "trades_on_weekends": schedule_status.get("trades_on_weekends"),
            "inferred_24_7": schedule_status.get("inferred_24_7"),
        },
        "message": message,
        "data_fetched_at": format_epoch_utc(fetched_epoch),
        "wall_clock_observed_at": format_datetime_utc(now_utc),
        "data_fetched_at_basis": "wall_clock",
        "timezone": "UTC",
        "timezone_context": _symbol_market_status_timezone_context(
            timezone_display,
            now_utc=now_utc,
        ),
    }
    if symbol_name != symbol_input:
        result["symbol_input"] = symbol_input
    if reason:
        result["reason"] = reason
    if scheduled_closure:
        for key in (
            "market_status",
            "market_status_reason",
            "market_status_source",
            "market_venue",
            "session_calendar",
            "holiday",
            "assumed_closure_start",
            "assumed_closure_end",
        ):
            if scheduled_closure.get(key) is not None:
                result[key] = scheduled_closure[key]
    if detail == "full":
        result["trade_mode"] = trade_mode
        result["symbol_info"] = {
            key: getattr(info, key, None)
            for key in (
                "name",
                "description",
                "visible",
                "select",
                "session_deals",
                "session_buy_orders",
                "session_sell_orders",
                "start_time",
                "expiration_time",
            )
            if getattr(info, key, None) is not None
        }
        result["tick"] = tick_status
        result["inferred_schedule"] = schedule_status
    else:
        result.pop("message", None)
        timezone_context = result.pop("timezone_context", {})
        if isinstance(timezone_context, dict):
            market_now = timezone_context.get("market_now")
            if market_now is not None:
                result["market_clock"] = market_now
            status_timezone = timezone_context.get("status_timezone")
            if status_timezone is not None:
                result["market_clock_timezone"] = status_timezone
            authoritative_clock = timezone_context.get("authoritative_clock")
            if authoritative_clock is not None:
                result["authoritative_clock"] = authoritative_clock
        for key in (
            "tick_available",
            "quote_as_of",
            "last_tick_time",
            "data_age_seconds",
            "last_tick_age_seconds",
            "data_stale",
            "usable_for_live_trading",
            "usable_for_live_trading_basis",
            "spread_valid",
            "spread_quality",
            "warning",
            "freshness_reason",
            "timestamp_ahead_of_wall_clock",
            "timestamp_in_future",
            "timestamp_skew_seconds",
            "timestamp_skew_tolerance_seconds",
            "timestamp_warning",
            "quote_source",
            "quote_source_state",
            "quote_source_conflict",
            "send_path_tick_fresh",
            "send_path_freshness_error",
            "symbol_info_tick_time_epoch",
        ):
            if key in tick_status:
                result[key] = tick_status[key]
    return result


def _symbol_status_heuristic_note(symbol_name: str) -> str:
    note = (
        "Symbol status is inferred from MT5 trade_mode, tick freshness, "
        "and recent broker M1 candles; it is not an exchange-calendar guarantee."
    )
    if is_probably_forex_symbol(symbol_name):
        note += (
            " FX weekly sessions typically run Sun 17:00-Fri 17:00 "
            "America/New_York, "
            "subject to broker holidays and session gaps."
        )
    return note


def _symbol_market_status_timezone_context(
    timezone_display: Any,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    runtime = build_runtime_timezone_meta({}, include_now=True)
    server = runtime.get("server") if isinstance(runtime.get("server"), dict) else {}
    client = runtime.get("client") if isinstance(runtime.get("client"), dict) else {}
    clock_now = now_utc or datetime.now(timezone.utc)
    authoritative_clock, status_timezone, market_now = _symbol_market_now(
        clock_now,
        display=str(timezone_display or "server"),
        server=server,
        client=client,
    )
    return {
        "timezone_display": str(timezone_display or "server"),
        "authoritative_clock": authoritative_clock,
        "market_now": market_now,
        "status_timezone": status_timezone,
        "server_tz": server.get("tz"),
        "server_now": server.get("now"),
        "client_tz": client.get("tz"),
        "client_now": client.get("now"),
    }


def _split_market_status_symbols(symbols: str) -> List[str]:
    seen = set()
    out: List[str] = []
    for part in str(symbols or "").split(","):
        symbol = part.strip()
        if symbol and symbol.casefold() not in seen:
            out.append(symbol)
            seen.add(symbol.casefold())
    return out


_SYMBOL_STATUS_SHARED_COMPACT_KEYS = (
    "heuristic_note",
    "market_clock",
    "market_clock_timezone",
    "authoritative_clock",
)


def _compact_symbol_market_status(row: Dict[str, Any], *, detail: str) -> Dict[str, Any]:
    if detail == "full":
        return row
    keys = (
        "success",
        "mode",
        "symbol",
        "symbol_input",
        "source",
        "timezone",
        "quote_as_of",
        "data_age_seconds",
        "data_stale",
        "status",
        "status_source",
        "status_confidence",
        "heuristic_note",
        "usable_for_live_trading",
        "usable_for_live_trading_basis",
        "spread_valid",
        "spread_quality",
        "quote_source",
        "quote_source_state",
        "quote_source_conflict",
        "send_path_tick_fresh",
        "send_path_freshness_error",
        "symbol_info_tick_time_epoch",
        "warning",
        "tick_freshness",
        "freshness_reason",
        "tick_available",
        "data_fetched_at",
        "data_fetched_at_basis",
        "wall_clock_observed_at",
        "last_tick_time",
        "timestamp_in_future",
        "timestamp_ahead_of_wall_clock",
        "timestamp_skew_seconds",
        "timestamp_skew_tolerance_seconds",
        "timestamp_warning",
        "market_status",
        "market_status_reason",
        "market_status_source",
        "market_venue",
        "session_calendar",
        "holiday",
        "assumed_closure_start",
        "assumed_closure_end",
        "market_clock",
        "market_clock_timezone",
        "authoritative_clock",
        "reason",
        "message",
    )
    return {key: row.get(key) for key in keys if row.get(key) is not None}


def _hoist_shared_symbol_status_fields(
    rows: List[Dict[str, Any]],
    *,
    detail: str,
) -> Dict[str, Any]:
    """Move identical methodology/clock fields to the basket payload once."""
    shared: Dict[str, Any] = {}
    if detail == "full" or len(rows) < 2:
        return shared
    for key in _SYMBOL_STATUS_SHARED_COMPACT_KEYS:
        values = [row.get(key) for row in rows if isinstance(row, dict)]
        if len(values) != len(rows):
            continue
        first = values[0]
        if first is None or any(value != first for value in values[1:]):
            continue
        shared[key] = first
        for row in rows:
            row.pop(key, None)
    return shared


def _check_symbol_market_status_batch(
    symbols: List[str],
    *,
    detail: str,
    timezone_display: str,
    allow_partial: bool = True,
    gateway: Any = None,
) -> Dict[str, Any]:
    mt5_gateway = gateway or create_mt5_gateway(
        ensure_connection_impl=ensure_mt5_connection_or_raise
    )
    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    can_open_count = cannot_open_count = 0
    for symbol in symbols:
        try:
            result = _check_symbol_market_status(
                symbol,
                detail=detail,
                timezone_display=timezone_display,
                gateway=mt5_gateway,
            )
        except Exception as exc:
            result = build_error_payload(
                str(exc) or "Symbol lookup failed.", code="symbol_status_failed", operation="market_status",
            )
        if result.get("error") or result.get("success") is False:
            failure = {"symbol": symbol, "error": result.get("error") or "Symbol lookup failed."}
            if result.get("error_code") not in (None, ""):
                failure["error_code"] = result["error_code"]
            errors.append(failure)
            continue
        # Compact rows deliberately omit the broker permission fields.
        if result.get("can_open_new_positions") is True:
            can_open_count += 1
        elif result.get("can_open_new_positions") is False:
            cannot_open_count += 1
        rows.append(_compact_symbol_market_status(result, detail=detail))

    shared_fields = _hoist_shared_symbol_status_fields(rows, detail=detail)

    status_counts: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    total = len(symbols)
    failed_count = len(errors)
    succeeded_count = len(rows)
    unknown_permissions = succeeded_count - can_open_count - cannot_open_count
    partial_failure = bool(succeeded_count and failed_count)
    success = bool(succeeded_count) and (bool(allow_partial) or not failed_count)
    if succeeded_count:
        summary = (
            f"{can_open_count}/{succeeded_count} evaluated symbol(s) can open new positions."
        )
        if unknown_permissions:
            summary += f" Opening permission unknown for {unknown_permissions} evaluated symbol(s)."
        if failed_count:
            summary = (
                f"{summary} {failed_count} symbol(s) unavailable."
            )
    elif failed_count:
        summary = f"0 evaluated symbol(s) can open new positions. {failed_count} symbol(s) unavailable."
    else:
        summary = "0/0 evaluated symbol(s) can open new positions."
    payload: Dict[str, Any] = {
        "success": success,
        "mode": "symbols",
        "symbols": symbols,
        "data": rows,
        "count": succeeded_count,
        "errors": errors if errors else None,
        "failed_items": errors,
        "requested_count": total,
        "succeeded_count": succeeded_count,
        "failed_count": failed_count,
        "can_open_count": can_open_count,
        "cannot_open_count": cannot_open_count,
        "unknown_count": failed_count + unknown_permissions,
        "partial_failure": partial_failure,
        "allow_partial": bool(allow_partial),
        "summary": summary,
        "status_counts": status_counts,
        "timezone_context": _symbol_market_status_timezone_context(timezone_display),
        **shared_fields,
    }
    if failed_count == total:
        payload.update(
            {
                "error": "Market status failed for all requested symbols.",
                "error_code": "market_status_all_symbols_failed",
            }
        )
    elif partial_failure and not allow_partial:
        payload.update(
            {
                "error": (
                    "Market status was incomplete and allow_partial=false requires "
                    "every requested symbol to succeed."
                ),
                "error_code": "market_status_partial_failure",
            }
        )
    return payload


def _venue_failure_fields(succeeded: int, failed: int, *, allow_partial: bool) -> Dict[str, Any]:
    if not failed:
        return {}
    fields = {
        "partial_failure": bool(succeeded), "failed_count": failed,
        "succeeded_count": succeeded, "requested_count": succeeded + failed,
    }
    if not succeeded or not allow_partial:
        fields.update(build_error_payload(
            "Market status was incomplete." if succeeded else "Market status failed for all requested venues.",
            code="market_status_partial_failure" if succeeded else "market_status_all_venues_failed",
            operation="market_status",
        ))
    return fields


def _market_status_symbol_mode_warnings(
    *,
    region: Any,
) -> List[str]:
    warnings: List[str] = []
    region_value = str(region or "all").strip().lower()
    if region_value not in {"", "all"}:
        warnings.append("region is ignored when symbol is provided; symbol mode checks broker symbol tradability directly.")
    return warnings


@mcp.tool()
def market_status(  # noqa: C901
    symbol: Optional[str] = None,
    venue: Optional[VenueLiteral] = None,
    region: Literal["us", "europe", "asia", "all"] = "all",
    timezone_display: Literal["local", "utc", "server", "auto"] = "auto",
    detail: DetailLiteral = "compact",
    allow_partial: bool = True,
) -> Dict[str, Any]:
    """Get exchange-calendar status or MT5 symbol tradability.

    Returns the current status (open/closed/pre-market/after-hours/lunch break) for major
    markets including NYSE, NASDAQ, LSE, Xetra, Euronext, Tokyo, Hong Kong,
    Shanghai, and ASX. Handles weekends and holidays correctly.

    Parameters
    ----------
    symbol : str, optional
        Broker symbol to check via MT5 trade mode and tick freshness. When
        supplied, returns a heuristic symbol status instead of the exchange
        overview.
    venue : str, optional
        Exact major-equity venue ID for a single static calendar, such as ASX
        or NYSE. Mutually exclusive with symbol.
    region : str, optional
        Filter by region: "us", "europe", "asia", or "all" (default: "all")
    timezone_display : str, optional
        Time display format: "local" (market's local time), "utc", "server"
        for MT5 symbol mode, or "auto" (default). Auto uses local exchange
        time in global mode and broker/server time in symbol mode.
    detail : {"compact", "standard", "summary", "full"}, optional
        Response detail level. `compact`, `standard`, and `summary` use the
        concise view without per-market messages or upcoming holiday details;
        `full` preserves them.
    allow_partial : bool, optional
        For symbol or venue batches, keep usable rows when some lookups fail.
        Set false to return `success=false` unless every lookup succeeds.

    Returns
    -------
    dict
        Response containing:
        - `data_fetched_at`: Current UTC time (ISO 8601, `Z` suffix)
        - `day_of_week`: Current day name (e.g., "Tuesday")
        - `summary`: Human-readable summary of market statuses (e.g., "1 market open: NYSE; 3 pre-market: LSE, XETRA, EURONEXT; 5 closed")
        - `markets_open`: Count of markets currently open
        - `markets_pre_market`: Count of markets in pre-market
        - `markets_lunch_break`: Count of markets in lunch break
        - `markets_closed`: Count of markets currently closed
        - `upcoming_holidays`: One row per date of the next two weeks when `detail='full'`
            - `date`: Date at the exchange (ISO format)
            - `closed`: Holiday name for each venue that stays closed
            - `early_close`: Closing time (HH:MM, exchange time) for each venue that closes early
        - `markets`: List of market status objects with:
            - `venue`: Market code (e.g., "NYSE")
            - `name`: Full market name
            - `status`: "open", "closed", "pre_market", "after_hours", "lunch_break"
            - `reason`: Reason if closed ("weekend", "holiday", "post_close", "overnight", "before_open")
            - `local_time`: Current exchange-local time (stable across display modes)
            - `exchange_local_time`: Same as `local_time` when display conversion is used
            - `display_time`: Current time in the requested presentation timezone
            - `display_timezone`: IANA or UTC label for `display_time`
            - `message`: Human-readable status in `detail="full"`
            - `next_open` / `next_close`: ISO timestamp of next event
            - `minutes_until_open` / `minutes_until_close`: Minutes until the
              named next event.
            - `early_close`: True on a shortened session.
            - `early_close_time`: Effective local close time (HH:MM) on a
              shortened session.
    """

    detail_mode = normalize_output_verbosity_detail(detail)
    venue_id = str(venue or "").strip().upper()
    symbol_mode = symbol not in (None, "")
    venue_mode = venue_id != ""
    if symbol_mode and venue_mode:
        return {
            "error": "symbol and venue are mutually exclusive.",
            "error_code": "invalid_market_status_scope",
            "symbol": symbol,
            "venue": venue_id,
        }
    if symbol_mode and not venue_mode:
        positional = str(symbol).strip().upper()
        if positional in MARKET_SESSIONS and "," not in str(symbol):
            return {
                "error": (
                    f"'{positional}' is a venue ID, not an MT5 symbol. "
                    f"Use --venue {positional} for the equity session calendar."
                ),
                "error_code": "invalid_market_status_scope",
                "venue": positional,
                "remediation": (
                    f"Use --venue {positional} or pass a broker symbol such as EURUSD."
                ),
            }
    if venue_mode and venue_id not in MARKET_SESSIONS:
        return {
            "error": (
                f"Unknown venue '{venue}'. Valid venues: "
                + ", ".join(MARKET_SESSIONS)
                + "."
            ),
            "error_code": "invalid_venue",
            "venue": venue_id,
            "valid_venues": list(MARKET_SESSIONS),
        }
    region_value = str(region or "all").strip().lower()
    if venue_mode and region_value not in {"", "all"}:
        venue_region = _VENUE_REGIONS.get(venue_id)
        if venue_region is not None and venue_region != region_value:
            return build_error_payload(
                (
                    f"venue '{venue_id}' is in region '{venue_region}', not "
                    f"'{region_value}'."
                ),
                code="incompatible_parameters",
                operation="market_status",
                details={
                    "invalid": ["venue", "region"],
                    "venue": venue_id,
                    "requested_region": region_value,
                    "effective_region": venue_region,
                },
                valid_values={"region": ["all", venue_region]},
                remediation=(
                    f"Omit --region, pass --region {venue_region}, or drop --venue."
                ),
            )
    timezone_display_mode = _normalize_timezone_display(
        timezone_display,
        symbol_mode=symbol_mode,
    )
    if timezone_display_mode is None:
        return {"error": "Invalid timezone_display. Use 'local', 'utc', 'server', or 'auto'."}

    def _run() -> Dict[str, Any]:
        if symbol_mode:
            mt5_gateway = create_mt5_gateway(
                ensure_connection_impl=ensure_mt5_connection_or_raise
            )
            symbol_warnings = _market_status_symbol_mode_warnings(
                region=region,
            )
            symbol_list = _split_market_status_symbols(str(symbol))
            if not symbol_list:
                return build_error_payload(
                    "symbol cannot be empty.", code="invalid_market_status_scope", operation="market_status",
                )
            if len(symbol_list) > 1:
                batch_result = _check_symbol_market_status_batch(
                    symbol_list,
                    detail=detail_mode,
                    timezone_display=timezone_display_mode,
                    allow_partial=allow_partial,
                    gateway=mt5_gateway,
                )
                if symbol_warnings:
                    batch_result["warnings"] = symbol_warnings
                return attach_mt5_source(batch_result, gateway=mt5_gateway)
            result = _check_symbol_market_status(
                symbol_list[0],
                detail=detail_mode,
                timezone_display=timezone_display_mode,
                gateway=mt5_gateway,
            )
            if not result.get("error"):
                result = _compact_symbol_market_status(result, detail=detail_mode)
            if symbol_warnings and not result.get("error"):
                result["warnings"] = symbol_warnings
            return attach_mt5_source(result, gateway=mt5_gateway)

        # Map regions to markets
        region_map = {
            "us": ["NYSE", "NASDAQ"],
            "europe": ["LSE", "XETRA", "EURONEXT"],
            "asia": ["TSE", "HKEX", "SSE", "ASX"],
        }
        
        if venue_mode:
            markets_to_check = [venue_id]
        elif region == "all" or region is None:
            markets_to_check = list(MARKET_SESSIONS.keys())
        else:
            markets_to_check = region_map.get(region, list(MARKET_SESSIONS.keys()))
        
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        
        now_utc = datetime.now(timezone.utc)
        runtime_timezone = build_runtime_timezone_meta({}, include_now=False)
        server_timezone_meta = runtime_timezone.get("server", {})
        server_tzinfo, server_tz_label = _runtime_meta_tzinfo(
            server_timezone_meta,
            allow_offset=True,
        )

        for market_id in markets_to_check:
            if market_id not in MARKET_SESSIONS:
                continue
            
            market = MARKET_SESSIONS[market_id]
            try:
                local_now = _get_local_time(market["timezone"])
                status = _check_market_status(market_id, local_now)
                status["exchange_day_of_week"] = local_now.strftime("%A")
                status = _apply_market_timezone_display(
                    status,
                    now_local=local_now,
                    display=timezone_display_mode,
                    server_tzinfo=server_tzinfo,
                    server_label=server_tz_label,
                    exchange_timezone=str(market.get("timezone") or ""),
                )
                results.append(status)
            except Exception as exc:
                logger.warning(f"Failed to check status for {market_id}: {exc}")
                errors.append({
                    "venue": market_id,
                    "error": str(exc),
                })
        
        # Sort results: open first, then by region
        def _sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
            status_priority = {
                "open": 0,
                "pre_market": 1,
                "after_hours": 2,
                "lunch_break": 3,
                "closed": 4,
            }
            return (status_priority.get(item["status"], 4), item["venue"])
        
        results.sort(key=_sort_key)
        
        # Build summary messages with status breakdown
        status_counts = {
            "open": sum(1 for m in results if m["status"] == "open"),
            "pre_market": sum(1 for m in results if m["status"] == "pre_market"),
            "after_hours": sum(1 for m in results if m["status"] == "after_hours"),
            "lunch_break": sum(1 for m in results if m["status"] == "lunch_break"),
            "closed": sum(1 for m in results if m["status"] == "closed"),
        }
        
        summary_messages = []
        
        # Add open markets (always list them if any)
        if status_counts["open"] > 0:
            open_markets = [m["venue"] for m in results if m["status"] == "open"]
            summary_messages.append(f"{status_counts['open']} market{'s' if status_counts['open'] != 1 else ''} open: {', '.join(open_markets)}")
        
        # Add pre-market markets (always list if any)
        if status_counts["pre_market"] > 0:
            pre_markets = [m["venue"] for m in results if m["status"] == "pre_market"]
            summary_messages.append(f"{status_counts['pre_market']} pre-market: {', '.join(pre_markets)}")

        if status_counts["after_hours"] > 0:
            after_hours_markets = [
                m["venue"] for m in results if m["status"] == "after_hours"
            ]
            summary_messages.append(
                f"{status_counts['after_hours']} after-hours: "
                + ", ".join(after_hours_markets)
            )
        
        # Add lunch break markets (always list if any)
        if status_counts["lunch_break"] > 0:
            lunch_markets = [m["venue"] for m in results if m["status"] == "lunch_break"]
            summary_messages.append(f"{status_counts['lunch_break']} lunch break: {', '.join(lunch_markets)}")
        
        # Add closed markets (list if <= 3, otherwise just count)
        if status_counts["closed"] > 0:
            closed_markets = [m["venue"] for m in results if m["status"] == "closed"]
            if status_counts["closed"] <= 3:
                summary_messages.append(f"{status_counts['closed']} closed: {', '.join(closed_markets)}")
            else:
                summary_messages.append(f"{status_counts['closed']} closed")
        
        reason_counts: Dict[str, int] = {}
        for market in results:
            if market.get("status") == "closed" and market.get("reason"):
                reason = str(market.get("reason"))
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

        global_status = None
        if errors:
            summary_messages.append(f"{len(errors)} venue(s) unavailable")
        elif results and status_counts["closed"] == len(results) and reason_counts.get("weekend") == len(results):
            global_status = "weekend"

        # Get upcoming holidays impacting these markets
        upcoming_holidays = _get_upcoming_holidays(markets_to_check)

        exchange_days = {
            str(market.get("exchange_day_of_week"))
            for market in results
            if market.get("exchange_day_of_week")
        }
        payload = {
            "success": True,
            "source": {"provider": "exchange_calendars", "context_available": True},
            "mode": "equity_venue" if venue_mode else "equity_exchanges",
            "market_scope": (
                "single_equity_venue" if venue_mode else "major_equity_exchanges"
            ),
            "scope_note": (
                f"Explicit static exchange-calendar view for venue {venue_id}."
                if venue_mode
                else (
                    "This no-symbol view covers major equity exchanges only; pass a "
                    "broker symbol for MT5 tradability and quote-freshness status."
                )
            ),
            "requested_venue": venue_id if venue_mode else None,
            "data_fetched_at": format_datetime_utc(now_utc),
            "timezone": "UTC",
            "timezone_display": timezone_display_mode,
            "display_timezone": (
                server_tz_label
                if timezone_display_mode == "server" and server_tz_label
                else "UTC"
                if timezone_display_mode in {"utc", "server"}
                else "market_local"
            ),
            "day_of_week": next(iter(exchange_days)) if len(exchange_days) == 1 else "mixed",
            "day_of_week_basis": "exchange_local",
            "region": region or "all",
            "summary": "; ".join(summary_messages) if summary_messages else "No market data available",
            "markets_open": status_counts["open"],
            "markets_closed": status_counts["closed"],
            "markets_pre_market": status_counts["pre_market"],
            "markets_after_hours": status_counts["after_hours"],
            "markets_lunch_break": status_counts["lunch_break"],
            "markets": results,
            "upcoming_holidays": upcoming_holidays if upcoming_holidays else None,
            "errors": errors if errors else None,
        }
        payload.update(_venue_failure_fields(len(results), len(errors), allow_partial=allow_partial))
        if reason_counts:
            payload["closed_reason_counts"] = reason_counts
        if global_status:
            payload["global_status"] = global_status
        return normalize_market_status_output(
            payload,
            detail=detail_mode,
        )

    return run_logged_operation(
        logger,
        operation="market_status",
            symbol=symbol,
            venue=venue_id or None,
            region=region,
            timezone_display=timezone_display_mode,
            detail=detail_mode,
            func=_run,
        )
