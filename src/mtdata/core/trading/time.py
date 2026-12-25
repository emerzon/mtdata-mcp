"""Trading expiration and broker-time normalization helpers."""

from __future__ import annotations

import math
import re
from contextlib import suppress
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

from ...bootstrap.settings import mt5_config
from ...utils.freshness import closed_session_context
from ...utils.mt5 import broker_now_epoch, mt5
from ...utils.quote import tick_epoch
from ...utils.time import (
    _broker_calendar_timezone,
    format_epoch_utc,
    next_timeframe_bar_close_epoch,
)
from ...utils.utils import _ask_dateparser

ExpirationValue = Union[int, float, str, datetime]
_SIMPLE_RELATIVE_PATTERN = re.compile(r"^(?:in\s+)?(\d+(?:\.\d+)?)\s*([a-zA-Z]+)$", re.IGNORECASE)
_CLOCK_UNIT = re.compile(r"\d\s*(?:h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)\b", re.IGNORECASE)
_DURATIONS = {
    **dict.fromkeys(("s", "sec", "second"), 1), **dict.fromkeys(("m", "min", "minute"), 60),
    **dict.fromkeys(("h", "hr", "hour"), 3600), **dict.fromkeys(("d", "day"), 86_400),
    **dict.fromkeys(("w", "wk", "week"), 604_800),
}
_MINUTE = 60
# Brokers cut the end of an order to the full minute, and want that to lie a minute ahead. On a demo account 60.5 s were
# accepted and 59.5 s refused. The request needs a moment to get there.
_LEAST_SECONDS_AHEAD = 61
ENDS_WITH_DAY = {1, 3}  # ORDER_TIME_DAY and ORDER_TIME_SPECIFIED_DAY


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


def real_end(kind: int, ends: int) -> int:
    """When an order ends, 0 for never. If it ends with a day, MetaTrader shows the start of that day, or nothing yet."""
    if kind in ENDS_WITH_DAY:
        return int(next_timeframe_bar_close_epoch(ends or broker_now_epoch(), "D1"))
    return ends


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
        return _ends_at(number, expiration)
    duration = _SIMPLE_RELATIVE_PATTERN.match(text)
    unit = _DURATIONS.get(duration.group(2).lower().rstrip("s") or "s") if duration else None
    if unit:
        seconds = float(duration.group(1)) * unit
        # "1 minute" has to work in every second of a minute, so it can last a little longer.
        return _ends_at(broker_now_epoch() + seconds, expiration, or_later=seconds >= _MINUTE)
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


def _ends_at(epoch: float, expiration: object, kind: str = "time", or_later: bool = False) -> PendingExpiration:
    """An end at the next full minute, which brokers can keep. What is over or too soon is refused."""
    now = broker_now_epoch()
    ends, earliest = (math.ceil(time / _MINUTE) * _MINUTE for time in (epoch, now + _LEAST_SECONDS_AHEAD))
    if epoch > now and (ends >= earliest or or_later):
        return PendingExpiration(kind, max(ends, earliest))
    too_soon = epoch > now
    meant, first = _format_expiration_utc(int(epoch)), _format_expiration_utc(earliest)
    raise PendingExpirationValidationError(
        f"Brokers end orders at full minutes, at least one minute ahead. The earliest is {first}." if too_soon
        else f"expiration has to lie in the future, but {expiration} means {meant}. The earliest is {first}.",
        reason="too_soon" if too_soon else "not_in_future", expiration=expiration, resolved_epoch=int(epoch),
        observed_epoch=int(now),
    )


def _parse_moment(text: str) -> tuple[Optional[datetime], bool]:
    """Return the moment, and whether the text names a time of day."""
    now = datetime.fromtimestamp(broker_now_epoch(), _client_zone()).replace(tzinfo=None)
    if text.lower() in ("eod", "end of day", "today"):
        return now, False
    with suppress(ValueError):
        return datetime.fromisoformat(text), len(text) > 10
    found = _ask_dateparser(
        text, now, PREFER_DATES_FROM="future", PREFER_DAY_OF_MONTH="last", RETURN_TIME_AS_PERIOD=True,
    )
    # "now" is no day, although dateparser calls it one.
    return found.date_obj, found.period == "time" or found.date_obj == now or bool(_CLOCK_UNIT.search(text))


def _normalize_pending_expiration(expiration: Optional[ExpirationValue]) -> Tuple[Optional[int], bool]:
    """The end of a changed order in UTC, and whether one is given at all. None with True means GTC or DAY."""
    wanted = read_expiration(expiration)
    return (None, False) if wanted is None else (wanted.ends, True)
