"""Trading expiration and broker-time normalization helpers."""

from __future__ import annotations

import math
import re
import time
from contextlib import suppress
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

from ...bootstrap.settings import mt5_config
from ...shared.constants import TIMEFRAME_SECONDS
from ...shared.validators import unsupported_timeframe_seconds_error
from ...utils.freshness import closed_session_context
from ...utils.mt5 import broker_now, broker_now_epoch, mt5
from ...utils.quote import tick_epoch
from ...utils.time import (
    _broker_calendar_timezone,
    format_datetime_utc,
    format_epoch_utc,
    next_timeframe_bar_close_epoch,
)

ExpirationValue = Union[int, float, str, datetime]
_SIMPLE_RELATIVE_PATTERN = re.compile(r"^(?:in\s+)?(\d+(?:\.\d+)?)\s*([a-zA-Z]+)$", re.IGNORECASE)
_CLOCK_UNIT = re.compile(r"\d\s*(?:h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)\b", re.IGNORECASE)
_DURATIONS = {
    **dict.fromkeys(("s", "sec", "second"), 1), **dict.fromkeys(("m", "min", "minute"), 60),
    **dict.fromkeys(("h", "hr", "hour"), 3600), **dict.fromkeys(("d", "day"), 86_400),
    **dict.fromkeys(("w", "wk", "week"), 604_800),
}


class PendingExpirationValidationError(ValueError):
    """Stable validation failure for an explicit pending-order expiration."""

    error_code = "invalid_pending_expiration"

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        expiration: object,
        resolved_epoch: Optional[int] = None,
        observed_epoch: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.context = {
            "reason": reason,
            "expiration_received": str(expiration),
        }
        if resolved_epoch is not None:
            self.context["expiration_resolved_utc"] = _format_expiration_utc(
                resolved_epoch
            )
        if observed_epoch is not None:
            self.context["validation_observed_utc"] = _format_expiration_utc(
                observed_epoch
            )


def _format_expiration_utc(epoch_seconds: int) -> str:
    return format_epoch_utc(epoch_seconds) or ""


def expiration_preview(epoch_seconds: int) -> dict[str, str]:
    """Show the same instant in UTC and on the configured broker clock."""
    instant = datetime.fromtimestamp(epoch_seconds, tz=timezone.utc)
    offset = mt5_config.get_time_offset_seconds(instant)
    return {
        "expiration_resolved_utc": _format_expiration_utc(epoch_seconds),
        "expiration_broker_time": instant.astimezone(timezone(timedelta(seconds=offset))).isoformat(),
    }


def _validate_pending_expiration_timestamp(
    timestamp: int,
    *,
    expiration: object,
) -> int:
    observed_epoch = int(broker_now_epoch())
    if timestamp <= observed_epoch:
        resolved_utc = _format_expiration_utc(timestamp)
        observed_utc = _format_expiration_utc(observed_epoch)
        raise PendingExpirationValidationError(
            (
                "expiration must resolve to a future UTC instant; "
                f"resolved_utc={resolved_utc}, validation_observed_utc={observed_utc}"
            ),
            reason="not_in_future",
            expiration=expiration,
            resolved_epoch=timestamp,
            observed_epoch=observed_epoch,
        )
    return timestamp


def _invalid_pending_expiration(
    expiration: object,
    *,
    reason: str,
    message: str,
) -> PendingExpirationValidationError:
    return PendingExpirationValidationError(
        message,
        reason=reason,
        expiration=expiration,
    )


def _validate_expiration_local_time(
    value: datetime,
    *,
    expiration: object,
) -> None:
    """Reject naive client-local wall times that are ambiguous or nonexistent."""
    if value.tzinfo is not None and value.utcoffset() is not None:
        return
    try:
        client_tz = mt5_config.get_client_tz()
    except Exception:
        client_tz = None
    if client_tz is None:
        return

    candidates: set[datetime] = set()
    for fold in (0, 1):
        try:
            aware = value.replace(tzinfo=client_tz, fold=fold)
            utc_value = aware.astimezone(timezone.utc)
            roundtrip = utc_value.astimezone(client_tz)
        except Exception:
            continue
        if roundtrip.replace(tzinfo=None) == value:
            candidates.add(utc_value)

    timezone_name = str(client_tz)
    remediation = "Pass an ISO-8601 expiration with Z or an explicit numeric UTC offset."
    if not candidates:
        raise _invalid_pending_expiration(
            expiration,
            reason="nonexistent_local_time",
            message=(
                f"expiration {value.isoformat(sep=' ')} does not exist in client "
                f"timezone {timezone_name} because of a daylight-saving transition. "
                f"{remediation}"
            ),
        )
    if len(candidates) > 1:
        raise _invalid_pending_expiration(
            expiration,
            reason="ambiguous_local_time",
            message=(
                f"expiration {value.isoformat(sep=' ')} occurs twice in client "
                f"timezone {timezone_name} because of a daylight-saving transition. "
                f"{remediation}"
            ),
        )


def _epoch_of(value: datetime, *, expiration: object) -> int:
    """Read a time without a zone on the client's clock."""
    if value.tzinfo is None or value.utcoffset() is None:
        _validate_expiration_local_time(value, expiration=expiration)
        value = value.replace(tzinfo=_client_zone())
    return int(value.timestamp())


def _client_zone() -> tzinfo:
    try:
        return mt5_config.get_client_tz() or timezone.utc
    except Exception:
        return timezone.utc


def market_closure(symbol: Optional[str], now_utc: datetime) -> Dict[str, Any]:
    """Return the scheduled closure that a symbol is in, unless a quote of the last minute shows that it trades."""
    now_epoch = now_utc.timestamp()
    if closed_session_context(symbol, now_epoch=now_epoch) is None:
        return {}
    quoted = None
    with suppress(Exception):  # Waiting for the end of a candle works without a terminal, too.
        quoted = tick_epoch(mt5.symbol_info_tick(symbol))
    return closed_session_context(symbol, now_epoch=now_epoch, last_quote=quoted) or {}


def _next_candle_close_utc(
    timeframe: str,
    *,
    now_utc: Optional[datetime] = None,
) -> datetime:
    """Return the next real candle-close instant on the UTC timeline."""
    tf = str(timeframe or "").upper().strip()
    if tf not in TIMEFRAME_SECONDS:
        valid = ", ".join(sorted(TIMEFRAME_SECONDS.keys()))
        raise ValueError(f"Invalid timeframe '{timeframe}'. Valid options: {valid}")

    current_utc = now_utc or broker_now()
    if current_utc.tzinfo is None:
        current_utc = current_utc.replace(tzinfo=timezone.utc)
    else:
        current_utc = current_utc.astimezone(timezone.utc)

    interval_seconds = int(TIMEFRAME_SECONDS[tf])
    if interval_seconds <= 0:
        raise ValueError(unsupported_timeframe_seconds_error(tf))
    next_epoch = next_timeframe_bar_close_epoch(current_utc.timestamp(), tf)
    return datetime.fromtimestamp(next_epoch, tz=timezone.utc)


def _format_utc_offset(offset_seconds: int) -> str:
    sign = "+" if offset_seconds >= 0 else "-"
    total_seconds = abs(int(offset_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"{sign}{hours:02d}:{minutes:02d}"


def _next_candle_wait_payload(
    timeframe: str,
    *,
    buffer_seconds: float = 1.0,
    now_utc: Optional[datetime] = None,
    symbol: Optional[str] = None,
) -> dict:
    """Build timing metadata for the next candle close without sleeping."""
    current_utc = now_utc or broker_now()
    if current_utc.tzinfo is None:
        current_utc = current_utc.replace(tzinfo=timezone.utc)
    else:
        current_utc = current_utc.astimezone(timezone.utc)

    next_close_utc = _next_candle_close_utc(timeframe, now_utc=current_utc)
    closure = market_closure(symbol, current_utc)
    if closure:
        reopens = datetime.fromisoformat(closure["assumed_closure_end"])
        if next_close_utc <= reopens:
            next_close_utc = _next_candle_close_utc(timeframe, now_utc=reopens)
    server_close = next_close_utc.astimezone(_broker_calendar_timezone(next_close_utc))
    server_offset_seconds = int(server_close.utcoffset().total_seconds())
    # A fixed offset overrides the named zone.
    named_zone = None if mt5_config.time_offset_minutes else mt5_config.server_tz_name
    wait_seconds = max(
        0.0,
        float((next_close_utc - current_utc).total_seconds()) + max(0.0, float(buffer_seconds)),
    )

    payload = {
        "timeframe": str(timeframe).upper().strip(),
        "buffer_seconds": float(buffer_seconds),
        "sleep_seconds": float(wait_seconds),
        "started_at_utc": format_datetime_utc(current_utc, timespec="auto"),
        "next_candle_close_utc": format_datetime_utc(next_close_utc, timespec="auto"),
        "next_candle_close_server": server_close.isoformat(),
        "server_timezone": named_zone or f"UTC{server_offset_seconds / 3600:+g}",
        "server_utc_offset": _format_utc_offset(server_offset_seconds),
    }
    if closure:
        for key in ("market_status", "market_status_reason", "assumed_closure_start", "assumed_closure_end"):
            payload[key] = closure[key]
    return payload


def _sleep_until_next_candle(
    timeframe: str,
    *,
    buffer_seconds: float = 1.0,
    sleep_impl=time.sleep,
    now_utc: Optional[datetime] = None,
    symbol: Optional[str] = None,
) -> dict:
    """Sleep until the next candle closes and return timing metadata."""
    payload = _next_candle_wait_payload(
        timeframe,
        buffer_seconds=buffer_seconds,
        now_utc=now_utc,
        symbol=symbol,
    )
    sleep_seconds = float(payload.get("sleep_seconds", 0.0) or 0.0)
    sleep_impl(sleep_seconds)
    payload["status"] = "completed"
    payload["slept"] = True
    payload["slept_seconds"] = sleep_seconds
    payload["remaining_seconds"] = 0.0
    return payload


class PendingExpiration(NamedTuple):
    """When a pending order ends: never (gtc), with the trading day (day), at a time, or with a date."""

    kind: str
    ends: Optional[int] = None  # UTC


def read_expiration(expiration: Optional[ExpirationValue]) -> Optional[PendingExpiration]:
    """Understand an expiration as people write it. None if there is none.

    A date without a time of day means the end of that day on the client's clock, in every spelling.
    """
    if expiration is None:
        return None
    if isinstance(expiration, bool) or not isinstance(expiration, (int, float, str, datetime)):
        raise TypeError(f"Unsupported expiration type: {type(expiration).__name__}")
    if isinstance(expiration, datetime):
        return _ends_at(_epoch_of(expiration, expiration=expiration), expiration)
    text = str(expiration).strip().strip("\"'")
    if not text:
        return None
    if text.upper() in ("GTC", "DAY"):
        return PendingExpiration(text.lower())
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None:
        if not math.isfinite(number) or not 0 < number < 253_402_300_800:
            raise _invalid_pending_expiration(
                expiration, reason="nonpositive_or_nonfinite",
                message="expiration must be a time in the future, such as '2 hours', a date, UTC epoch seconds, GTC or DAY.",
            )
        return _ends_at(int(number), expiration)
    duration = _SIMPLE_RELATIVE_PATTERN.match(text)
    unit = _DURATIONS.get(duration.group(2).lower().rstrip("s") or "s") if duration else None
    if unit:
        return _ends_at(int(broker_now_epoch() + float(duration.group(1)) * unit), expiration)
    moment, has_time = _parse_moment(text)
    if moment is None:
        raise _invalid_pending_expiration(
            expiration, reason="unsupported_format",
            message=f"Unsupported expiration format: {expiration}. Use '2 hours', a date or time, GTC or DAY.",
        )
    if has_time:
        return _ends_at(_epoch_of(moment, expiration=expiration), expiration)
    moment = moment.replace(hour=23, minute=59, second=59, microsecond=0)
    return _ends_at(_epoch_of(moment, expiration=expiration), expiration, kind="date")


def end_of_broker_day(epoch: int) -> int:
    """The end of the same date on the broker's clock, for orders that a broker ends with a date and not at a time."""
    day = datetime.fromtimestamp(epoch, _client_zone())
    return int(day.replace(tzinfo=_broker_calendar_timezone(day)).timestamp())


def _ends_at(epoch: int, expiration: object, kind: str = "time") -> PendingExpiration:
    return PendingExpiration(kind, _validate_pending_expiration_timestamp(epoch, expiration=expiration))


def _parse_moment(text: str) -> tuple[Optional[datetime], bool]:
    """Return the moment, and whether the text names a time of day."""
    now = datetime.fromtimestamp(broker_now_epoch(), _client_zone()).replace(tzinfo=None)
    if text.lower() in ("eod", "end of day", "today"):
        return now, False
    with suppress(ValueError):
        return datetime.fromisoformat(text), len(text) > 10
    from dateparser.date import DateDataParser

    found = DateDataParser(settings={
        "PREFER_DATES_FROM": "future", "RELATIVE_BASE": now, "RETURN_TIME_AS_PERIOD": True,
    }).get_date_data(text)
    # "now" is no day, although dateparser calls it one.
    return found.date_obj, found.period == "time" or found.date_obj == now or bool(_CLOCK_UNIT.search(text))


def _normalize_pending_expiration(expiration: Optional[ExpirationValue]) -> Tuple[Optional[int], bool]:
    """The end of a changed order in UTC, and whether one is given at all. None with True means GTC."""
    wanted = read_expiration(expiration)
    if wanted is not None and wanted.kind == "day":
        raise _invalid_pending_expiration(
            expiration, reason="unsupported_format", message="DAY is only for new orders. Give a time, a date or GTC.",
        )
    return (None, False) if wanted is None else (wanted.ends, True)
