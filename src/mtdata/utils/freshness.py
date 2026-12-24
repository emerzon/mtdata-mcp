from __future__ import annotations

import math
import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from ..shared.constants import SANITY_BARS_TOLERANCE, TIMEFRAME_SECONDS
from ..shared.market_sessions import (
    MARKET_SESSIONS,
    exchange_holidays,
    is_early_close_session,
)
from ..shared.symbols import (
    EQUITY_BROKER_SUFFIXES,
    is_probably_crypto_symbol,
    is_probably_fx_session_symbol,
)
from .time import as_utc, bar_close_epoch, format_epoch_utc, pc_clock_warning

QUOTE_LIVE_SECONDS = 10
# The oldest quote that an order may use. A price that did not change for half a minute is still the
# current price: a limit of 10 s would refuse 5% of all orders in 15 open markets (24% for TSLA.NAS-24),
# 60 s refuse 0.4% (1.6%), with the same result in both halves of 99,000 M1 bars per symbol.
QUOTE_ORDER_MAX_AGE_SECONDS = 60
QUOTE_STALE_SECONDS = 300
TIMESTAMP_FUTURE_TOLERANCE_SECONDS = 10
_NEW_YORK = ZoneInfo("America/New_York")
_EQUITY_VENUE_SUFFIXES = {
    "AMEX": "NYSE",
    "ARCA": "NYSE",
    "ASE": "NYSE",
    "BATS": "NYSE",
    "L": "LSE",
    "NAS": "NASDAQ",
    "NASDAQ": "NASDAQ",
    "NQ": "NASDAQ",
    "NY": "NYSE",
    "NYSE": "NYSE",
    "NYS": "NYSE",
    "NYQ": "NYSE",
    "O": "NASDAQ",
    "US": "NYSE",
}
_VENUE_TEXT_HINTS = {
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "NEW YORK STOCK EXCHANGE": "NYSE",
    "LONDON STOCK EXCHANGE": "LSE",
    "LSE": "LSE",
    "XETRA": "XETRA",
    "EURONEXT": "EURONEXT",
    "TOKYO STOCK EXCHANGE": "TSE",
    "TSE": "TSE",
    "HONG KONG": "HKEX",
    "HKEX": "HKEX",
    "SHANGHAI": "SSE",
    "SSE": "SSE",
    "AUSTRALIAN SECURITIES": "ASX",
    "ASX": "ASX",
}

COMPLETED_BAR_FRESHNESS_KEYS = (
    "data_as_of",
    "data_as_of_epoch",
    "data_age_seconds",
    "data_stale",
    "stale_after_seconds",
    "freshness_basis",
    "freshness_age_metric",
    "history_policy_ok",
    "freshness",
    "timestamp_ahead_of_wall_clock",
    "timestamp_in_future",
    "timestamp_skew_seconds",
    "timestamp_skew_tolerance_seconds",
    "timestamp_skew_basis",
    "timestamp_warning",
    "market_status",
    "market_status_reason",
    "market_status_source",
    "market_venue",
    "session_calendar",
    "holiday",
    "freshness_policy_relaxed",
    "assumed_closure_start",
    "assumed_closure_end",
    "assumed_closure_seconds",
    "note",
    "stale_warning",
)


TradingHours = list[tuple[datetime, datetime]]
_FOREX_HOLIDAYS = {(1, 1): "New Year's Day", (12, 25): "Christmas Day"}


def _forex_day(moment: datetime) -> date:
    """Return the forex day of a moment. It starts at 17:00 in New York on the day before."""
    return (moment.astimezone(_NEW_YORK) + timedelta(hours=7)).date()


def _forex_trades_on(day: date) -> bool:
    return day.weekday() < 5 and (day.month, day.day) not in _FOREX_HOLIDAYS


def _forex_hours(first: date, last: date) -> TradingHours:
    """Return the trading hours of the forex days from ``first`` to ``last``."""
    hours = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        if _forex_trades_on(day):
            opened = datetime.combine(day - timedelta(days=1), time(17), tzinfo=_NEW_YORK)
            closed = datetime.combine(day, time(17), tzinfo=_NEW_YORK)
            hours.append((opened.astimezone(timezone.utc), closed.astimezone(timezone.utc)))
    return hours


def _closure_at(moment: datetime, hours: TradingHours) -> Optional[tuple[datetime, datetime]]:
    """Return the pause between two trading periods that contains ``moment``."""
    closes = [closed for _opened, closed in hours if closed <= moment]
    opens = [opened for opened, _closed in hours if opened > moment]
    if not closes or not opens or any(opened <= moment < closed for opened, closed in hours):
        return None
    return max(closes), min(opens)


def _closed_seconds(start: datetime, end: datetime, hours: TradingHours) -> float:
    """Return how many seconds between ``start`` and ``end`` lie outside the trading hours."""
    trading = sum(
        max(0.0, (min(end, closed) - max(start, opened)).total_seconds())
        for opened, closed in hours
    )
    return max(0.0, (end - start).total_seconds() - trading)


def forex_closure_window(now_utc: datetime) -> Optional[tuple[datetime, datetime]]:
    """Return the forex closure that contains ``now_utc``: a weekend, 25 December or 1 January.

    A holiday next to a weekend belongs to the same closure.
    """
    moment = as_utc(now_utc)
    day = _forex_day(moment)
    if _forex_trades_on(day):
        return None
    return _closure_at(moment, _forex_hours(day - timedelta(days=4), day + timedelta(days=4)))


def forex_holiday(now_utc: datetime) -> Optional[str]:
    """Return the name of the forex holiday at ``now_utc``, if there is one."""
    day = _forex_day(as_utc(now_utc))
    return _FOREX_HOLIDAYS.get((day.month, day.day))


def _symbol_info_text(symbol_info: Any, field: str) -> str:
    try:
        value = (
            symbol_info.get(field)
            if isinstance(symbol_info, dict)
            else getattr(symbol_info, field, None)
        )
    except Exception:
        value = None
    return str(value or "").strip()


def _equity_venue_for_symbol(
    symbol: Any,
    *,
    symbol_info: Any = None,
) -> Optional[str]:
    metadata_text = " ".join(
        (
            _symbol_info_text(symbol_info, "path"),
            _symbol_info_text(symbol_info, "description"),
            _symbol_info_text(symbol_info, "exchange"),
        )
    ).upper()
    for hint, venue in _VENUE_TEXT_HINTS.items():
        if hint in metadata_text:
            return venue

    normalized = str(symbol or "").strip().upper()
    suffix_match = re.fullmatch(r".+[._-]([A-Z0-9]+)", normalized)
    if suffix_match is not None:
        suffix = suffix_match.group(1)
        venue = _EQUITY_VENUE_SUFFIXES.get(suffix)
        if venue:
            return venue
        if suffix in EQUITY_BROKER_SUFFIXES:
            return "NYSE"

    explicit_equity = any(
        hint in metadata_text
        for hint in ("STOCK", "EQUITY", "SHARE", "ETF")
    )
    if explicit_equity or re.fullmatch(r"[A-Z]{1,5}(?:[./-][A-Z])?", normalized):
        # A bare ticker cannot identify its listing venue. XNYS supplies the
        # shared US cash-session and holiday calendar used by both US venues.
        return "NYSE"
    return None


def _symbol_session_profile(
    symbol: Any,
    *,
    symbol_info: Any = None,
) -> tuple[str, Optional[str], Optional[dict[str, Any]]]:
    path = _symbol_info_text(symbol_info, "path")
    description = _symbol_info_text(symbol_info, "description")
    metadata = f"{path} {description}".lower()
    if re.search(r"(?<!\d)24\s*[/_\\-]\s*7(?!\d)", f"{symbol} {metadata}"):
        return "continuous_24_7", None, None
    if is_probably_crypto_symbol(symbol) or "crypto" in metadata:
        return "continuous_24_7", None, None
    if re.search(r"[._-]24$", str(symbol or "").strip()):
        return "fx", None, None  # Extended weekday hours, exact breaks unknown.
    if is_probably_fx_session_symbol(symbol, path=path) or any(
        hint in metadata
        for hint in ("forex", "foreign exchange", "metal", "commodity", "index")
    ):
        return "fx", None, None
    venue = _equity_venue_for_symbol(symbol, symbol_info=symbol_info)
    if venue and venue in MARKET_SESSIONS:
        return "equity", venue, MARKET_SESSIONS[venue]
    # Preserve the established near-24/5 fallback for unclassified broker CFDs.
    return "fx", None, None


def _exchange_holiday(
    market: dict[str, Any],
    session_value: Any,
) -> tuple[bool, Optional[str]]:
    exchange = str(market.get("exchange_calendar") or "").strip()
    if not exchange:
        return False, None
    session_date = (
        session_value.date()
        if isinstance(session_value, datetime)
        else session_value
    )
    try:
        calendar = exchange_holidays(exchange, int(session_date.year))
        if session_date in calendar:
            return True, str(calendar[session_date])
    except Exception:
        return False, None
    return False, None


def _market_active_intervals(
    market: dict[str, Any],
    session_date: Any,
) -> list[tuple[datetime, datetime]]:
    if session_date.weekday() >= 5:
        return []
    is_holiday, _ = _exchange_holiday(market, session_date)
    if is_holiday:
        return []

    market_tz = ZoneInfo(str(market["timezone"]))
    session_dt = datetime.combine(session_date, time(12), tzinfo=market_tz)
    early_close = is_early_close_session(
        market,
        str(market.get("country") or ""),
        session_dt,
        holiday_resolver=lambda _country, value, _exchange=None: (
            _exchange_holiday(market, value)
        ),
    )
    open_hour, open_minute = market["open"]
    close_value = (
        market.get("early_close")
        if early_close and market.get("early_close")
        else market["close"]
    )
    close_hour, close_minute = close_value
    opened = datetime.combine(
        session_date,
        time(int(open_hour), int(open_minute)),
        tzinfo=market_tz,
    )
    closed = datetime.combine(
        session_date,
        time(int(close_hour), int(close_minute)),
        tzinfo=market_tz,
    )
    if closed <= opened:
        return []

    lunch_start = market.get("lunch_start")
    lunch_end = market.get("lunch_end")
    if lunch_start and lunch_end:
        pause = datetime.combine(
            session_date,
            time(int(lunch_start[0]), int(lunch_start[1])),
            tzinfo=market_tz,
        )
        resume = datetime.combine(
            session_date,
            time(int(lunch_end[0]), int(lunch_end[1])),
            tzinfo=market_tz,
        )
        if opened < pause < resume < closed:
            return [(opened, pause), (resume, closed)]
    return [(opened, closed)]


def _equity_hours(market: dict[str, Any], first: date, last: date) -> TradingHours:
    return [
        (opened.astimezone(timezone.utc), closed.astimezone(timezone.utc))
        for offset in range((last - first).days + 1)
        for opened, closed in _market_active_intervals(market, first + timedelta(days=offset))
    ]


def _equity_closure_window(
    market: dict[str, Any],
    now_utc: datetime,
) -> Optional[tuple[datetime, datetime, str, Optional[str]]]:
    now_local = now_utc.astimezone(ZoneInfo(str(market["timezone"])))
    today = now_local.date()
    closure = _closure_at(
        now_utc,
        _equity_hours(market, today - timedelta(days=14), today + timedelta(days=14)),
    )
    if closure is None:
        return None
    holiday, holiday_name = _exchange_holiday(market, now_local)
    if holiday:
        reason = "holiday"
    elif now_local.weekday() >= 5:
        reason = "weekend"
    elif closure[0].astimezone(now_local.tzinfo).date() == closure[1].astimezone(now_local.tzinfo).date():
        reason = "midday_break"
    else:
        reason = "outside_regular_session"
    return (*closure, reason, holiday_name)


def freshness_hole_explained_by_session(
    symbol: Any,
    *,
    last_completed_epoch: float,
    cutoff_epoch: float,
    bar_seconds: float,
    symbol_info: Any = None,
) -> bool:
    """True when scheduled closed time explains a latest-bar freshness hole."""
    try:
        last_epoch = float(last_completed_epoch)
        cutoff = float(cutoff_epoch)
        seconds_per_bar = float(bar_seconds)
    except (TypeError, ValueError):
        return False
    if not (
        math.isfinite(last_epoch)
        and math.isfinite(cutoff)
        and math.isfinite(seconds_per_bar)
        and seconds_per_bar > 0
        and cutoff > last_epoch
    ):
        return False

    session_kind, _venue, market = _symbol_session_profile(
        symbol,
        symbol_info=symbol_info,
    )
    if session_kind == "continuous_24_7":
        return False
    start = datetime.fromtimestamp(last_epoch, tz=timezone.utc)
    end = datetime.fromtimestamp(cutoff, tz=timezone.utc)
    if end - start > timedelta(days=62):
        return False
    first, last = start.date() - timedelta(days=1), end.date() + timedelta(days=1)
    if session_kind == "equity" and market is not None:
        hours = _equity_hours(market, first, last)
    else:
        hours = _forex_hours(first, last)
    overlap = _closed_seconds(start, end, hours)
    if overlap <= 0:
        return False
    unexplained = cutoff - last_epoch - overlap
    slack = min(3600.0, max(1.0, seconds_per_bar * 0.25))
    return unexplained <= slack


def closed_session_context(
    symbol: Any,
    *,
    now_epoch: Any,
    item: str = "tick",
    data_age_seconds: Any = None,
    symbol_info: Any = None,
) -> Optional[dict[str, Any]]:
    if not str(symbol or "").strip():
        return None
    try:
        now_utc = datetime.fromtimestamp(float(now_epoch), tz=timezone.utc)
    except Exception:
        return None

    session_kind, venue, market = _symbol_session_profile(
        symbol,
        symbol_info=symbol_info,
    )
    if session_kind == "continuous_24_7":
        return None
    holiday_name: Optional[str] = None
    if session_kind == "equity" and market is not None:
        equity_closure = _equity_closure_window(market, now_utc)
        if equity_closure is None:
            return None
        close_utc, open_utc, reason, holiday_name = equity_closure
        source = "exchange_calendar"
    else:
        closure_window = forex_closure_window(now_utc)
        if closure_window is None:
            return None
        close_utc, open_utc = closure_window
        holiday_name = forex_holiday(now_utc)
        reason = "holiday" if holiday_name else "weekend"
        source = "standard_forex_holidays" if holiday_name else "standard_weekend_hours"

    item_label = str(item or "data").strip() or "data"
    out = {
        "market_status": "closed",
        "market_status_reason": reason,
        "market_status_source": source,
        "note": f"Market is closed; showing the latest completed session {item_label}.",
        "assumed_closure_start": close_utc.isoformat().replace("+00:00", "Z"),
        "assumed_closure_end": open_utc.isoformat().replace("+00:00", "Z"),
        "assumed_closure_seconds": round_age_seconds(
            (open_utc - close_utc).total_seconds()
        ),
    }
    if venue and market is not None:
        out["market_venue"] = venue
        out["session_calendar"] = market.get("exchange_calendar") or venue
    if holiday_name:
        out["holiday"] = holiday_name
    if data_age_seconds is not None:
        try:
            raw_age_seconds = float(data_age_seconds)
            age_seconds = max(0.0, raw_age_seconds)
        except (TypeError, ValueError):
            raw_age_seconds = float("inf")
            age_seconds = float("inf")
        data_epoch = now_utc.timestamp() - raw_age_seconds
        rounded_age = round_age_seconds(age_seconds)
        out.update(
            {
                "data_age_seconds": rounded_age,
                "freshness_policy_relaxed": (
                    math.isfinite(data_epoch)
                    and raw_age_seconds >= 0
                    and data_epoch
                    >= close_utc.timestamp() - float(QUOTE_STALE_SECONDS)
                ),
            }
        )
    return out


def round_age_seconds(seconds: Any) -> Optional[float]:
    """Round a wall-clock age without IEEE-754 noise.

    Sub-second ages stay at millisecond resolution so live-tick gates can
    still distinguish a 250ms quote from a missing one. Older ages use
    integer seconds.
    """
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if abs(value) < 1.0:
        return round(value, 3)
    return max(0, int(round(value)))


def format_age_seconds(seconds: Any) -> Optional[str]:
    try:
        total = max(0, int(round(float(seconds))))
    except Exception:
        return None
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _clean_status(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", " ")


def _coerce_bool_flag(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, bytes, bytearray, list, tuple, dict, set)):
        return None
    if not hasattr(value, "__bool__"):
        return None
    try:
        return bool(value)
    except Exception:
        return None


def format_freshness_label(
    *,
    data_stale: Any = None,
    market_status: Any = None,
    market_status_reason: Any = None,
    age_seconds: Any = None,
    age_text: Any = None,
    item: str = "data",
    delayed: bool = False,
    delay_minutes: Any = None,
    timestamp_available: bool = True,
) -> Optional[str]:
    if delayed:
        delay = None
        try:
            numeric_delay = float(delay_minutes)
            if math.isfinite(numeric_delay) and numeric_delay > 0:
                delay = int(round(numeric_delay))
        except Exception:
            delay = None
        label = f"delayed {delay}m" if delay else "delayed"
        if not timestamp_available:
            return f"{label}, timestamp unavailable"
        return label

    status = _clean_status(market_status)
    reason = _clean_status(market_status_reason)
    if status == "closed":
        label = "closed"
        if reason:
            label = f"{label} {reason}"
    elif status and status not in {"open", "live"}:
        label = status
    else:
        stale_flag = _coerce_bool_flag(data_stale)
        if stale_flag is True:
            label = "stale"
        elif stale_flag is False:
            label = "fresh"
        else:
            return None

    age = str(age_text or "").strip() or format_age_seconds(age_seconds)
    if age:
        item_label = str(item or "data").strip() or "data"
        return f"{label}, {item_label} {age} ago"
    return label


def completed_bar_freshness_fields(
    symbol: Any,
    timeframe: Any,
    last_bar_epoch: Any,
    *,
    now_epoch: Any = None,
    item: str = "bar",
    tolerance_bars: Any = SANITY_BARS_TOLERANCE,
) -> dict[str, Any]:
    """Build the shared latest-completed-bar freshness contract."""
    from .mt5 import broker_now_epoch  # utils.mt5 needs this module

    timeframe_value = str(timeframe or "").strip().upper()
    try:
        opened_at = float(last_bar_epoch)
        step_seconds = int(TIMEFRAME_SECONDS[timeframe_value])
        observed_at = (
            broker_now_epoch()
            if now_epoch is None
            else float(now_epoch)
        )
        if not all(math.isfinite(value) for value in (opened_at, observed_at)):
            return {}
        completed_at = bar_close_epoch(opened_at, timeframe_value)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return {}

    signed_age_seconds = observed_at - completed_at
    age_seconds = max(0, int(round(signed_age_seconds)))
    future_skew_seconds = max(0.0, -signed_age_seconds)
    timestamp_ahead = future_skew_seconds > 0.0
    timestamp_in_future = (
        future_skew_seconds >= float(TIMESTAMP_FUTURE_TOLERANCE_SECONDS)
    )
    try:
        policy_bars = max(1, int(tolerance_bars))
    except (TypeError, ValueError, OverflowError):
        policy_bars = max(1, int(SANITY_BARS_TOLERANCE))
    stale_after = int(step_seconds * policy_bars)
    data_stale = age_seconds > stale_after or timestamp_in_future
    out: dict[str, Any] = {
        "data_as_of": format_epoch_utc(completed_at),
        "data_as_of_epoch": completed_at,
        "data_age_seconds": age_seconds,
        "data_stale": data_stale,
        "stale_after_seconds": stale_after,
        "freshness_basis": "last_completed_bar_close",
        "freshness_age_metric": "latest_completed_bar_close_age_seconds",
    }
    if timestamp_ahead:
        out["timestamp_ahead_of_wall_clock"] = True
        out["timestamp_skew_seconds"] = round(future_skew_seconds, 3)
        out["timestamp_skew_tolerance_seconds"] = int(
            TIMESTAMP_FUTURE_TOLERANCE_SECONDS
        )
        out["timestamp_skew_basis"] = "latest_completed_bar_close"
    if (clock_warning := pc_clock_warning()) is not None:
        out["timestamp_warning"] = clock_warning
    if timestamp_in_future:
        out["timestamp_in_future"] = True
        out["timestamp_warning"] = (
            f"The latest complete bar ends {future_skew_seconds:.0f} s ahead of the PC clock. "
            "Correct the PC clock before you rely on it."
        )
    closed_session = closed_session_context(
        symbol,
        now_epoch=observed_at,
        item=item,
        data_age_seconds=None if timestamp_in_future else age_seconds,
    )
    if closed_session:
        out.update(closed_session)
    out["history_policy_ok"] = not data_stale and not bool(closed_session)
    policy_relaxed = out.get("freshness_policy_relaxed") is not False
    if timestamp_in_future:
        label = (
            f"clock skew, {item} timestamp "
            f"{format_age_seconds(future_skew_seconds)} ahead of wall clock"
        )
    elif timestamp_ahead:
        label = (
            f"fresh with tolerated clock skew, {item} timestamp "
            f"{format_age_seconds(future_skew_seconds)} ahead of wall clock"
        )
    else:
        label = format_freshness_label(
            data_stale=data_stale,
            market_status=out.get("market_status") if policy_relaxed else None,
            market_status_reason=(
                out.get("market_status_reason") if policy_relaxed else None
            ),
            age_seconds=age_seconds,
            item=item,
        )
    if label:
        out["freshness"] = label
    if data_stale:
        out["stale_warning"] = (
            "Latest completed bar is outside the freshness policy window; "
            "market may be closed or broker data may be stale."
        )
    return out
