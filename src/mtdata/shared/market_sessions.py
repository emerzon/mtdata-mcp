"""Trading hours of stock exchanges. They come from the packages exchange_calendars and holidays."""

from __future__ import annotations

from contextlib import suppress
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Any, Dict, NamedTuple, Optional
from zoneinfo import ZoneInfo

# Trading before and after the regular hours is all that the packages do not know.
MARKET_SESSIONS: Dict[str, Dict[str, Any]] = {
    "NYSE": {
        "name": "New York Stock Exchange",
        "exchange_calendar": "XNYS",
        "timezone": "America/New_York",
        "pre_open": time(4),
        "after_hours": timedelta(hours=4),
    },
    "NASDAQ": {
        "name": "NASDAQ",
        "exchange_calendar": "XNYS",
        "timezone": "America/New_York",
        "pre_open": time(4),
        "after_hours": timedelta(hours=4),
    },
    "LSE": {"name": "London Stock Exchange", "exchange_calendar": "XLON", "timezone": "Europe/London"},
    "XETRA": {"name": "Xetra (Frankfurt)", "exchange_calendar": "XETR", "timezone": "Europe/Berlin"},
    "EURONEXT": {"name": "Euronext Paris", "exchange_calendar": "XPAR", "timezone": "Europe/Paris"},
    "TSE": {"name": "Tokyo Stock Exchange", "exchange_calendar": "XTKS", "timezone": "Asia/Tokyo"},
    "HKEX": {"name": "Hong Kong Stock Exchange", "exchange_calendar": "XHKG", "timezone": "Asia/Hong_Kong"},
    "SSE": {"name": "Shanghai Stock Exchange", "exchange_calendar": "XSHG", "timezone": "Asia/Shanghai"},
    "ASX": {
        "name": "Australian Securities Exchange",
        "exchange_calendar": "XASX",
        "timezone": "Australia/Sydney",
        "pre_open": time(7),
    },
}


class Session(NamedTuple):
    """Regular trading hours of an exchange on one day, in its own time."""

    opens: datetime
    closes: datetime
    lunch: Optional[tuple[datetime, datetime]] = None
    closes_early: bool = False

    def moved_to(self, day: date) -> "Session":
        """Return the same hours on another day."""
        def _move(moment: datetime) -> datetime:
            return datetime.combine(day, moment.time(), tzinfo=moment.tzinfo)

        lunch = None if self.lunch is None else (_move(self.lunch[0]), _move(self.lunch[1]))
        return Session(_move(self.opens), _move(self.closes), lunch)


@lru_cache(maxsize=None)
def _ten_years(calendar: str, first_year: int) -> tuple[Dict[date, Session], Dict[date, str]]:
    """Load the sessions and the names of the holidays. This takes 0.1 s, so it waits until they are needed.

    Shanghai announces its holidays only for the year ahead, and those of Tokyo are recorded since 1997. Other years
    get today's regular hours on every weekday that python-holidays does not name as a holiday.
    """
    import exchange_calendars
    import holidays

    start, end = f"{first_year}-01-01", f"{first_year + 9}-12-31"
    try:
        known, complete = exchange_calendars.get_calendar(calendar, start=start, end=end), True
    except ValueError:
        known, complete = exchange_calendars.get_calendar(calendar), False
    names = {day.date(): name for day, name in _regular_holidays(known, start, end)}
    with suppress(NotImplementedError):  # This package has better names, but only for five of the exchanges.
        names |= holidays.financial_holidays(
            {"XTKS": "XJPX"}.get(calendar, calendar), years=range(first_year, first_year + 10), language="en_US",
        )

    zone = ZoneInfo(str(known.tz))
    table = known.schedule
    columns = ([moment.to_pydatetime() for moment in table[name].dt.tz_convert(zone)] for name in table)
    early = set(known.early_closes)
    sessions = {
        day.date(): Session(
            opens, closes, (lunch_starts, lunch_ends) if lunch_starts < closes else None, day in early,
        )
        for day, opens, lunch_starts, lunch_ends, closes in zip(table.index, *columns)
    }
    if not complete:
        oldest, newest = min(sessions), max(sessions)
        regular = sessions[max(day for day, session in sessions.items() if not session.closes_early)]
        for offset in range(3653):
            day = date(first_year, 1, 1) + timedelta(days=offset)
            if day.weekday() < 5 and day not in names and not oldest <= day <= newest:
                sessions[day] = regular.moved_to(day)
    return sessions, names


def _regular_holidays(known: Any, start: str, end: str) -> Any:
    return () if known.regular_holidays is None else known.regular_holidays.holidays(start, end, return_name=True).items()


def session_on(calendar: str, day: date) -> Optional[Session]:
    """Return the trading hours of an exchange calendar such as XNYS, or None if it is closed on that day."""
    return _ten_years(calendar, day.year - day.year % 10)[0].get(day)


def holiday_name(calendar: str, day: date) -> Optional[str]:
    """Name the holiday that keeps an exchange closed. A weekend is none."""
    sessions, names = _ten_years(calendar, day.year - day.year % 10)
    return None if day.weekday() >= 5 or day in sessions else names.get(day) or "Exchange holiday"


def next_session(calendar: str, moment: datetime) -> Session:
    """Return the first session that opens after ``moment``."""
    day = moment.astimezone(session_zone(calendar)).date()
    while (session := session_on(calendar, day)) is None or session.opens <= moment:
        day += timedelta(days=1)
    return session


def last_session(calendar: str, moment: datetime) -> Session:
    """Return the latest session that has closed by ``moment``."""
    day = moment.astimezone(session_zone(calendar)).date()
    while (session := session_on(calendar, day)) is None or session.closes > moment:
        day -= timedelta(days=1)
    return session


def session_zone(calendar: str) -> ZoneInfo:
    return next(
        ZoneInfo(market["timezone"]) for market in MARKET_SESSIONS.values() if market["exchange_calendar"] == calendar
    )


def exchange_state(venue: str, moment: datetime) -> tuple[str, Optional[str]]:
    """Tell what an exchange does at ``moment``, and why if it is closed."""
    market = MARKET_SESSIONS[venue]
    local = moment.astimezone(ZoneInfo(market["timezone"]))
    session = session_on(market["exchange_calendar"], local.date())
    if session is None:
        return "closed", "weekend" if local.weekday() >= 5 else "holiday"
    pre_open, after_hours = market.get("pre_open"), market.get("after_hours")
    if local < session.opens:
        if pre_open and local.time() >= pre_open:
            return "pre_market", None
        return "closed", "overnight" if pre_open else "before_open"
    if local >= session.closes:
        if after_hours and local < session.closes + after_hours:
            return "after_hours", None
        return "closed", "overnight" if after_hours else "post_close"
    if session.lunch and session.lunch[0] <= local < session.lunch[1]:
        return "lunch_break", None
    return "open", None
