"""temporal_analyze: what a symbol does by hour, session, weekday or month."""

import logging
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import build_pagination_meta, normalize_output_detail
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..analytics.time_groups import (
    MIN_DAYS,
    MIN_YEARS,
    MONTHS,
    WEEKDAYS,
    best_group,
    compare_groups,
    describe_bars,
    detectable_average,
    summarize,
)
from ..bootstrap.settings import mt5_config
from ..services.data_service import (
    NoHistory,
    fetch_history_frame,
    history_with_warmup,
)
from ..services.data_service.query import (
    _parse_fetch_datetime_arg,
    bar_completion_cutoff,
)
from ..shared.constants import MAX_HISTORY_BARS, TIMEFRAME_MAP, TIMEFRAME_SECONDS
from ..shared.schema import DetailLiteral, TimeframeLiteral
from ..shared.symbols import (
    is_probably_crypto_symbol,
    is_probably_fx_session_symbol,
)
from ..shared.validators import invalid_timeframe_error
from ..utils.coercion import exact_integer, round_significant
from ..utils.mt5 import (
    broker_now,
    ensure_mt5_connection_or_raise,
    get_symbol_info_cached,
    mt5,
    resolve_public_symbol,
    symbol_price_point,
)
from ..utils.sessions import session_definition_for_clock
from ..utils.time import (
    _format_datetime_minute_explicit,
    _resolve_client_tz,
    format_datetime_utc,
    timezone_label,
)
from ..utils.utils import validate_historical_range
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway
from .output_metadata import bar_freshness

logger = logging.getLogger(__name__)

_DAY = 86_400
_CALENDARS = ("auto", "fx", "equity", "continuous_24_7")
_NOUNS = {"dow": "weekday", "hour": "hour", "session": "session", "month": "month"}
_BY_THE_CLOCK = ("hour", "session")
# Default windows in days, of 260 bars at least, which are 20 weeks of each month, and 20,000 at most.
_DEFAULT_DAYS = {"dow": 210, "hour": 60, "session": 60, "month": 730, "all": 365}
_FEWEST_BARS, _MOST_BARS = 260, 20_000
_ONLY_IN_LONGER_ANSWERS = ("median_return_pct", "p_value", "years")


def _refuse(message: str, code: str = "invalid_input") -> Dict[str, Any]:
    return build_error_payload(message, code=code, operation="temporal_analyze")


@dataclass(frozen=True)
class _Request:
    """The checked arguments, with defaults filled in."""

    timeframe: str
    seconds: int
    group_by: str
    lookback: int
    first_bars: bool  # Only so many bars after the start are wanted.
    weekday: Optional[int]
    month: Optional[int]
    minutes: Optional[Tuple[int, int]]
    zone: Any
    zone_source: str
    min_bars: Optional[int]
    limit: Optional[int]
    offset: int
    detail: str

    @property
    def dimensions(self) -> List[str]:
        if self.group_by != "all":
            return [self.group_by]
        return [name for name in _NOUNS if not _has_no_groups(name, self.seconds)]

    @property
    def counted(self) -> str:
        """What each group has one value for. A week or a month is no trading day."""
        return "trading days" if self.seconds <= _DAY else "bars"

    @property
    def parts_of_days(self) -> bool:
        return self.minutes is not None and self.seconds < _DAY


def _has_no_groups(by: str, seconds: int) -> bool:
    return seconds >= _DAY if by in _BY_THE_CLOCK else by == "dow" and seconds > _DAY


def _count(name: str, value: Any, least: int) -> Optional[int]:
    try:
        number = None if value is None else exact_integer(value)
    except ValueError:
        number = least - 1
    if number is not None and number < least:
        raise ValueError(f"{name} must be a whole number of at least {least}.")
    return number


def _number_of(name: str, value: Optional[str], names: Tuple[str, ...], first: int) -> Optional[int]:
    """Read a weekday or month: its number, or at least the first three letters of its name."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text.isdigit() and first <= int(text) < first + len(names):
        return int(text)
    for number, full in enumerate(names, first):
        if len(text) >= 3 and full.lower().startswith(text):
            return number
    raise ValueError(f"{name} must be {first} to {first + len(names) - 1} or a name such as {names[0][:3]}, not {value!r}.")


def _clock_range(value: Optional[str]) -> Optional[Tuple[int, int]]:
    """Minutes since midnight at which a range such as 08:00-16:00 begins and ends."""
    if not str(value or "").strip():
        return None
    try:
        first, last = (
            pd.Timestamp(f"2024-01-01 {part.strip()}{'' if ':' in part else ':00'}")
            for part in str(value).lower().replace("to", "-").split("-")
        )
    except ValueError:
        raise ValueError(f"time_range must look like 08:00-16:00, not {value!r}.") from None
    if first == last:
        raise ValueError("time_range must start and end at different times.")
    return first.hour * 60 + first.minute, last.hour * 60 + last.minute


def _time_zone(name: Optional[str]) -> Tuple[Any, str]:
    """The clock for hours and sessions, and where it comes from."""
    if name := str(name or "").strip():
        try:
            return ZoneInfo(name), "request"
        except Exception:
            raise ValueError(f"Unknown timezone {name!r}. Use an IANA name such as Europe/London.") from None
    zone = _resolve_client_tz()
    if zone is None:
        return ZoneInfo("UTC"), "default_utc"
    return zone, "client_config" if mt5_config.client_tz_name else "local_computer"


def _read_request(
    timeframe: str, group_by: Optional[str], *, lookback: Any, start: Any, end: Any, day_of_week: Any, month: Any,
    time_range: Any, timezone: Any, min_bars: Any, limit: Any, offset: Any, detail: Any,
) -> _Request:
    """Check the arguments. A ValueError says what is wrong."""
    seconds = TIMEFRAME_SECONDS.get(timeframe)
    if not seconds:
        raise ValueError(invalid_timeframe_error(timeframe, TIMEFRAME_MAP))
    by = str(group_by or ("hour" if seconds < _DAY else "dow" if seconds == _DAY else "month")).strip().lower()
    if by not in (*_NOUNS, "all"):
        raise ValueError("group_by must be dow, hour, session, month or all.")
    if _has_no_groups(by, seconds):
        raise ValueError(
            f"{timeframe} bars cannot be compared by {_NOUNS[by]}. Use "
            + ("M15 or H1, or group_by=month." if by in _BY_THE_CLOCK else "D1 or shorter bars, or group_by=month.")
        )
    # Months need two years, which is little to ask for of daily bars, and too much of shorter ones.
    days = _DEFAULT_DAYS["month" if by == "all" and seconds >= _DAY else by]
    bars = _count("lookback", lookback, 1)
    zone, zone_source = _time_zone(timezone)
    return _Request(
        timeframe=timeframe, seconds=seconds, group_by=by,
        lookback=bars or min(_MOST_BARS, max(_FEWEST_BARS, days * _DAY // seconds)),
        first_bars=bool(start and not end and bars),
        weekday=_number_of("day_of_week", day_of_week, WEEKDAYS, 0), month=_number_of("month", month, MONTHS, 1),
        minutes=_clock_range(time_range), zone=zone, zone_source=zone_source,
        min_bars=_count("min_bars", min_bars, 0), limit=_count("limit", limit, 1), offset=_count("offset", offset, 0) or 0,
        detail=normalize_output_detail(detail),
    )


def _calendar_of(symbol: str, requested: str, *, path: Any = None) -> str:
    if requested != "auto":
        return requested
    if is_probably_crypto_symbol(symbol):
        return "continuous_24_7"
    return "fx" if is_probably_fx_session_symbol(symbol, path=path) else "equity"


def _filtered(bars: pd.DataFrame, request: _Request) -> pd.DataFrame:
    if request.weekday is not None:
        bars = bars[bars["dow"] == request.weekday]
    if request.month is not None:
        bars = bars[bars["month"] == request.month]
    if request.minutes is not None:
        since, until = request.minutes
        after, before = bars["minute"] >= since, bars["minute"] < until
        bars = bars[after & before if since < until else after | before]
    return bars


def _shown(row: Dict[str, Any], request: _Request) -> Dict[str, Any]:
    hidden = {"days"} if request.counted == "bars" else {"bars"} if request.detail == "compact" else set()
    if request.detail == "compact":
        hidden.update(_ONLY_IN_LONGER_ANSWERS)
    out = {
        name: round_significant(value, 2 if name == "p_value" else 3) if isinstance(value, float) else value
        for name, value in row.items() if name not in hidden
    }
    if out.get("median_volume", 0) >= 100:
        out["median_volume"] = int(out["median_volume"])
    return out


def _verdict(rows: List[Dict[str, Any]], by: str, request: _Request) -> str:
    """Say whether a group rose by more than chance explains.

    In 466 windows of 14 markets, 28 groups passed this test. In the next window, they rose by a quarter as much.
    """
    noun, judged = _NOUNS[by], [row for row in rows if "p_value" in row]
    if not judged and all(row.get("wide_spread") for row in rows):
        return "Nothing can be said about returns: at these times, they only show how the spread widens and narrows."
    if not judged:
        years = f" from {MIN_YEARS} years" if by == "month" else ""
        enough = f"{MIN_DAYS} {request.counted}{years}"
        return f"Nothing can be said about returns: a judgement needs at least {enough} per {noun}."
    best = best_group(rows)
    if best is None:
        needed = detectable_average(rows)
        return f"No {noun} rose by more than chance explains." + (
            f" Only an average of about {round_significant(needed, 2):g}% would have stood out in this window."
            if needed else ""
        )
    return (
        f"{best['group']} rose by {round_significant(best['avg_return_pct'], 3):g}% on average, which chance hardly "
        f"explains (p = {round_significant(best['p_value'], 2):g}, allowing for {len(judged)} {noun}s). Usually, most of "
        "such an average is gone in the next window, so check it on an earlier one."
    )


def _findings(rows: List[Dict[str, Any]], by: str, request: _Request) -> Dict[str, Any]:
    best = best_group(rows)
    out = {"verdict": _verdict(rows, by, request), "best": best["group"] if best else None}
    ranged = sorted((row for row in rows if row.get("avg_range_pct")), key=lambda row: row["avg_range_pct"])
    if len(ranged) > 1:
        out.update(most_active=ranged[-1]["group"], quietest=ranged[0]["group"])
    return out


def _group_warnings(rows: List[Dict[str, Any]], by: str, left_out: List[str], request: _Request) -> List[str]:
    found = []
    if any(row.get("wide_spread") for row in rows):
        found.append(
            "In rows marked wide_spread, the spread is far wider than usual at that time, or right before or after it. "
            "The bid falls with that and returns, so these returns are nothing that anyone could earn or lose."
        )
    few = [f"{row['group']} ({row['days']})" for row in rows if not row.get("wide_spread") and "p_value" not in row]
    if few and any("p_value" in row for row in rows):
        years = f", or came up in fewer than {MIN_YEARS} years" if by == "month" else ""
        found.append(f"Not judged, because they have fewer than {MIN_DAYS} {request.counted}{years}: {', '.join(few)}.")
    if left_out:
        found.append(f"Left out, because they have too few bars: {', '.join(left_out)}. min_bars=0 shows them.")
    return found


def _window_warnings(
    request: _Request, timeframe: str, used: int, days: int, *, lookback: Any, start: Any, end: Any,
) -> List[str]:
    """Say when a default or a combination of arguments covers something else than one may expect."""
    if request.first_bars and used == request.lookback:
        return [
            f"Only the first {used:,} {timeframe} bars since start are used, because lookback is set. Omit it to go on until "
            "now."
        ]
    if lookback is not None and start and end:
        return ["lookback has no effect together with start and end: all bars between them are used."]
    if lookback is None and not start and request.lookback == _MOST_BARS:
        return [
            f"The default of {used:,} {timeframe} bars covers {days} trading days. Set a larger lookback for more, or use "
            "longer bars."
        ]
    return []


def _return_definition(request: _Request, dimensions: List[str], calendar: str, clock: str) -> str:
    """Say what the returns contain."""
    def each(names: List[str]) -> str:
        return f"For each {' and '.join(_NOUNS[name] for name in names)}:"

    if request.seconds >= _DAY:
        return (
            f"{each(dimensions)} the move of one {request.timeframe} bar from close to close. So it contains the move over "
            "the night or weekend before it."
        )
    by_the_clock = [name for name in dimensions if name in _BY_THE_CLOCK or request.parts_of_days]
    by_day = [name for name in dimensions if name not in by_the_clock]
    parts = []
    if by_the_clock:
        within = " within time_range" if request.parts_of_days else ""
        parts.append(
            f"{each(by_the_clock)} the move on one trading day{within}, without what happened over nights and weekends."
        )
    if by_day:
        days = {
            "fx": "ends at 17:00 in New York, and contains the move over the night or weekend before it",
            "equity": "is one of the broker's clock, and contains the move over the night or weekend before it",
        }
        parts.append(f"{each(by_day)} the move of one trading day, which {days.get(calendar, f'is one of {clock}')}.")
    return " ".join(parts)


@mcp.tool()
def temporal_analyze(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    lookback: Annotated[Optional[int], Field(ge=1, le=MAX_HISTORY_BARS)] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    group_by: Optional[Literal["dow", "hour", "month", "session", "all"]] = None,
    session_calendar: Literal["auto", "fx", "equity", "continuous_24_7"] = "auto",
    day_of_week: Optional[str] = None,
    month: Optional[str] = None,
    time_range: Optional[str] = None,
    timezone: Optional[str] = None,
    return_mode: Literal["pct", "log"] = "pct",
    min_bars: Optional[int] = None,
    limit: Annotated[Optional[int], Field(ge=1)] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Compare the hours, sessions, weekdays or months of a symbol: range, volume, spread and return of each.

    most_active and quietest go by the range. Ranges, volume and spreads repeat from week to week, but returns hardly do.
    So best names a group only if it rose by more than chance explains, and verdict says whether one did.

    A return is the move of a group on one trading day. That of an hour or session leaves out what happens over nights
    and weekends. That of a weekday or month contains it, and it counts for the day on which it ends.
    - group_by: by default, hours for bars below D1, weekdays for D1, and months for longer bars.
    - lookback together with start: only so many bars after it. A start alone means until now.
    - session_calendar: forex and index CFDs end their day at 17:00 in New York, stocks at the broker's midnight, and
      markets that never close at midnight of the time zone.
    - time_range: when bars open, with its start and without its end. It may cross midnight.
    - min_bars: leaves out groups with fewer bars. By default, only stray weekend bars among weekdays.
    """
    def _run() -> Dict[str, Any]:
        range_error = validate_historical_range(start, end)
        if range_error is not None:
            return {**range_error, "operation": "temporal_analyze"}
        window_end, problem = _parse_fetch_datetime_arg(end, end_bound=True, timeframe=timeframe) if end else (None, None)
        if problem:
            return _refuse(problem)
        try:
            if session_calendar not in _CALENDARS:
                raise ValueError(f"session_calendar must be one of: {', '.join(_CALENDARS)}.")
            if return_mode not in ("pct", "log"):
                raise ValueError("return_mode must be pct or log.")
            request = _read_request(
                timeframe, group_by, lookback=lookback, start=start, end=end, day_of_week=day_of_week, month=month,
                time_range=time_range, timezone=timezone, min_bars=min_bars, limit=limit, offset=offset, detail=detail,
            )
        except ValueError as exc:
            return _refuse(str(exc))

        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        name, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
        info = get_symbol_info_cached(name)
        calendar = _calendar_of(name, session_calendar, path=getattr(info, "path", None))
        try:
            # The first move is measured from the bar before the window.
            frame, first = history_with_warmup(
                partial(fetch_history_frame, name, timeframe), request.lookback, int(request.lookback < MAX_HISTORY_BARS),
                start=start, end=end, only_first=request.first_bars,
            )
        except NoHistory as exc:
            return _refuse(str(exc), "insufficient_data")
        except (RuntimeError, ValueError) as exc:
            return _refuse(str(exc), "temporal_fetch_failed")
        bars = describe_bars(
            frame, seconds=request.seconds, calendar=calendar, timezone=request.zone, point=symbol_price_point(info),
        ).iloc[first:]
        # A wide spread shows in the lowest one of an hour, but not in that of longer bars.
        spread_can_hide = calendar == "fx" and request.seconds <= 3_600 and not bars.get(
            "spread_pct", bars["near_wide_spread"],
        ).any()
        warnings = [
            *frame.attrs.get("warnings", ()),
            *_window_warnings(
                request, timeframe, len(bars), bars["day"].nunique(), lookback=lookback, start=start, end=end,
            ),
        ]
        bars = _filtered(bars, request)
        if bars.empty:
            return _refuse(
                f"{name} has no closed {timeframe} bars that match. Widen the window or the filters.", "insufficient_data",
            )

        dimensions = request.dimensions
        if len(dimensions) > 1 and bars.groupby("month")["year"].nunique().min() < MIN_YEARS:
            dimensions.remove("month")
            warnings.append(f"Months are left out, because the window does not hold each of them in {MIN_YEARS} years.")
        returns: Dict[str, bool] = {"log": return_mode == "log", "parts_of_days": request.parts_of_days}
        rows: List[Dict[str, Any]] = []
        findings: Dict[str, Any] = {}
        for by in dimensions:
            least = request.min_bars
            if least is None:
                least = int(0.25 * bars[by].value_counts().median()) if by == "dow" else 0
            table, left_out = compare_groups(bars, by, min_bars=least, **returns)
            if not table:
                return _refuse(
                    f"No {_NOUNS[by]} has {least} bars. Lower min_bars or use a longer lookback.", "insufficient_data",
                )
            findings[by] = _findings(table, by, request)
            warnings += _group_warnings(table, by, left_out, request)
            if spread_can_hide and findings[by]["best"] and (by in _BY_THE_CLOCK or request.parts_of_days):
                warnings.append(
                    f"{findings[by]['best']} may have risen only because the spread narrowed, which these bars do not hold. "
                    "Forex brokers widen it at 17:00 in New York: the bid falls, and returns an hour later."
                )
            rows += [{**({"dimension": by} if request.group_by == "all" else {}), **_shown(row, request)} for row in table]

        shown = rows[request.offset:][:request.limit]
        clock = timezone_label(request.zone)
        opened = pd.to_datetime(frame.loc[bars.index[[0, -1]], "time"], unit="s", utc=True).dt.tz_convert(request.zone)
        now = broker_now()
        reached = min(now, bar_completion_cutoff(end, window_end)) if end else now
        answer: Dict[str, Any] = {
            "success": True,
            "symbol": name,
            **({"symbol_input": symbol_input} if symbol_input is not None else {}),
            "timeframe": timeframe,
            "group_by": request.group_by,
            **(findings[request.group_by] if request.group_by != "all" else {"findings": findings}),
            **({"groups": shown} if request.detail != "summary" else {}),
            **({"pagination": build_pagination_meta(
                total=len(rows), returned=len(shown), offset=request.offset, limit=request.limit,
            )} if (request.limit or request.offset) and request.detail != "summary" else {}),
            **({"overall": _shown(summarize(bars, **returns), request)} if request.detail != "compact" else {}),
            "return_definition": _return_definition(request, dimensions, calendar, clock),
            "timezone": clock,
            "start": _format_datetime_minute_explicit(opened.iloc[0].to_pydatetime()),
            "end": _format_datetime_minute_explicit(opened.iloc[1].to_pydatetime()),
            "bars": len(bars),
            **({"session_definition": session_definition_for_clock(clock, calendar)} if "session" in dimensions else {}),
            "as_of": format_datetime_utc(reached),
        }
        if request.detail in ("standard", "full"):
            answer.update(
                return_mode=return_mode, timezone_source=request.zone_source, session_calendar=calendar,
                volume_source=bars.attrs.get("volume_source"),
            )
        if reached == now and not request.first_bars:
            answer.update(bar_freshness(name, timeframe, frame["time"].iloc[-1], now_epoch=now.timestamp()))
        if warnings:
            answer["warnings"] = warnings
        return answer

    return run_mt5_logged_operation(
        logger, operation="temporal_analyze", symbol=symbol, timeframe=timeframe, group_by=group_by, lookback=lookback,
        func=_run,
    )
