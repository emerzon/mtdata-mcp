"""How much price usually moves at each hour, after nights and weekends, and on weekends."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.return_scenarios import filter_history
from mtdata.bootstrap.settings import NEW_YORK_PLUS_7, load_timezone, mt5_config
from mtdata.forecast.barrier_calibration import BarHistory
from mtdata.forecast.price_range import expected_moves
from mtdata.utils import time_of_day
from mtdata.utils.time_of_day import (
    bar_slots,
    broker_clock,
    full_week,
    limit_extremes,
    next_openings,
    usual_sizes,
)

MINUTE, HOUR, DAY, WEEK = 60, 3_600, 86_400, 7 * 86_400
MONDAY = 1_788_134_400  # 2026-08-31, midnight UTC


def _bars(weeks, trades, seconds=HOUR, until=None):
    """Opening times of all bars at which a market trades. ``trades`` gets the day since the start and the hour."""
    times = MONDAY + seconds * np.arange(weeks * WEEK // seconds, dtype=float)
    times = times[trades((times - MONDAY) // DAY, times % DAY / HOUR)]
    return times if until is None else times[times < MONDAY + until]


def _index(day, hour):
    """Closed for an hour each night, and on weekends."""
    return (day % 7 < 5) & (hour >= 1)


def _stock(day, hour):
    return (day % 7 < 5) & (hour >= 14) & (hour < 21)


def _always(day, _hour):
    return day >= 0


def _sizes(times, night=2.0, weekend=10.0):
    """Moves of size one, and larger ones in the first bar after a pause."""
    pauses = np.diff(times)
    return np.select([pauses <= np.median(pauses), pauses <= DAY], [1.0, night], weekend)


def _expected(times, sizes, horizon=3, seconds=HOUR):
    """Size of the move that each coming bar is expected to make."""
    return usual_sizes(sizes, times[:-1], times[1:], horizon, seconds)[1] * sizes.mean()


TUESDAY_NIGHT, FRIDAY_NIGHT = 7 * WEEK + 2 * DAY, 7 * WEEK + 5 * DAY


@pytest.mark.parametrize("trades", [_index, _stock])
@pytest.mark.parametrize(("until", "first"), [(TUESDAY_NIGHT, 2.0), (FRIDAY_NIGHT, 10.0)])
def test_a_night_is_not_a_weekend(until, first, trades):
    times = _bars(8, trades, until=until)
    np.testing.assert_allclose(_expected(times, _sizes(times)), [first, 1, 1], rtol=0.25)


@pytest.mark.parametrize(("until", "first"), [(TUESDAY_NIGHT, 2.0), (FRIDAY_NIGHT, 10.0)])
def test_every_tool_tells_nights_from_weekends(until, first):
    times = _bars(16, _index, until=until + 8 * WEEK)
    moves = 1e-3 * _sizes(times) * np.where(np.arange(len(times) - 1) % 2, 1, -1)
    closes = np.exp(np.concatenate(([0.0], np.cumsum(moves))))
    bars = pd.MultiIndex.from_arrays([times[:-1], times[1:]], names=["start", "end"])
    price_range = expected_moves(closes, times, 1, HOUR)[0][0]
    barriers = BarHistory(closes, times, "US500", "H1").volatility(1)
    scenarios = filter_history(pd.DataFrame({"US500": moves}, index=bars), seconds=HOUR, half_life=30, horizon=1)
    # The last two measure absolute moves, and convert them as if they were normally distributed.
    found = [price_range, *(value / np.sqrt(np.pi / 2) for value in (barriers, scenarios.horizon_volatility(1)[0]))]
    np.testing.assert_allclose(found, first * 1e-3, rtol=0.2)


@pytest.mark.parametrize(("until", "first"), [(TUESDAY_NIGHT, 2.0), (FRIDAY_NIGHT, 10.0)])
def test_a_break_of_minutes_is_not_a_night(until, first):
    """Some brokers stop crypto for minutes at midnight, and for most of an hour on one day of the week."""
    times = _bars(8, lambda day, hour: hour >= np.where(day % 7 == 5, 50, 5) / 60, MINUTE, until)
    sizes = np.select([np.diff(times) <= MINUTE, np.diff(times) <= 1_800], [1.0, 2.0], 10.0)
    np.testing.assert_allclose(_expected(times, sizes, seconds=MINUTE), [first, 1, 1], rtol=0.2)


@pytest.mark.parametrize("weekends", [1, 4, 12])
def test_few_weekends_leave_doubt_about_the_next_one(monkeypatch, weekends):
    """After weekends, the 90% range held for only 80% of the first bars, because four of them hardly show how large they get."""
    times = _bars(weekends + 1, _index, until=weekends * WEEK + 5 * DAY)
    sizes = _sizes(times)

    def expected():
        plain = usual_sizes(sizes, times[:-1], times[1:], 3, HOUR)[1]
        return plain, usual_sizes(sizes**2, times[:-1], times[1:], 3, HOUR, squared=True)[1]

    cautious = expected()
    monkeypatch.setattr(time_of_day, "_DOUBT_ABOUT_WEEKENDS", 0)
    for power, wide, average in zip((0.5, 1), cautious, expected()):
        # Nights and all other hours have shown often enough what they do.
        np.testing.assert_allclose(wide / average, [(1 + 3 / (weekends + 1)) ** power, 1, 1])


def test_the_first_weekend_leans_on_the_nights():
    """One weekend is little evidence, and the nights at that hour say something about it, too."""
    times = _bars(2, _index, until=WEEK + 5 * DAY)
    first = _expected(times, _sizes(times))[0] / np.sqrt(2.5)  # What is added for the doubt about a single weekend.
    assert 3 < first < 7


def _forex(first, last):
    """Hourly bars of a pair in winter, from Sunday to Friday at 22:00 UTC. It rests on 25 December and 1 January."""
    times = np.arange(*(datetime.fromisoformat(text).timestamp() for text in (first, last)), HOUR)
    days = pd.to_datetime(times + 2 * HOUR, unit="s")
    return times[(days.dayofweek < 5) & ~days.strftime("%m-%d").isin(["12-25", "01-01"])]


@pytest.mark.parametrize(("now", "first"), [
    pytest.param("2026-12-24T22:00Z", 10.0, id="Christmas on a Friday"),
    pytest.param("2025-12-24T22:00Z", 9.0, id="Christmas on a Thursday"),  # Only weekends tell what a pause does here.
    pytest.param("2026-12-18T22:00Z", 10.0, id="an ordinary weekend"),
    pytest.param("2026-12-17T22:00Z", 1.0, id="an ordinary night"),
])
def test_the_first_bar_after_a_holiday_contains_its_gap(monkeypatch, now, first):
    """Last week had no holiday, so the first bar after Christmas once counted like any other hour."""
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    times = _forex(f"{now[:4]}-11-03T00:00Z", now)
    expected = _expected(times, _sizes(times), 5)
    assert expected[0] == pytest.approx(first, rel=0.25)
    np.testing.assert_allclose(expected[1:], 1, rtol=0.1)


def test_a_week_after_a_holiday_the_night_is_a_night_again():
    """The bar after a holiday stood for the one a week later, which then seemed to follow a weekend."""
    monday = _bars(8, _stock, until=7 * WEEK + DAY)
    monday = monday[(monday - MONDAY) // DAY != 6 * 7]
    assert _expected(monday, _sizes(monday))[0] == pytest.approx(2, rel=0.25)


def _opened(text):
    return datetime.fromisoformat(text).timestamp()


def _said(opens):
    return [datetime.fromtimestamp(moment, timezone.utc).strftime("%m-%d %H:%M") for moment in opens]


def _index_hours(until):
    """A forex market that also rests from 17:00 to 18:00 in New York, like an index or gold."""
    times = _forex("2026-11-03T00:00Z", until)
    return times[times % DAY != 22 * HOUR]


@pytest.mark.parametrize(("until", "said"), [
    ("2026-12-22T22:00Z", ["12-22 23:00", "12-23 00:00", "12-23 01:00"]),  # The rows of a forecast began at 22:00.
    ("2026-12-18T22:00Z", ["12-20 23:00", "12-21 00:00", "12-21 01:00"]),
    ("2026-12-24T21:00Z", ["12-24 21:00", "12-27 23:00", "12-28 00:00"]),  # Christmas is a Friday.
])
def test_the_coming_bars_open_when_the_market_does(monkeypatch, until, said):
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    assert _said(next_openings(_index_hours(until), 3, HOUR)) == said


def test_after_an_early_close_nothing_opens_before_the_market_does(monkeypatch):
    """On Christmas Day, a forecast of gold began with three hours of Christmas Eve in which nobody had traded."""
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    times, now = _index_hours("2026-12-24T19:00Z"), _opened("2026-12-25T14:00Z")
    assert _said(next_openings(times, 2, HOUR, now=now)) == ["12-27 23:00", "12-28 00:00"]
    assert _said(next_openings(times, 2, HOUR)) == ["12-24 19:00", "12-24 20:00"]
    # Indices rest on Good Friday, which is no holiday of forex.
    thursday = _index_hours("2026-12-17T22:00Z")
    assert _said(next_openings(thursday, 1, HOUR, now=_opened("2026-12-19T12:00Z"))) == ["12-20 23:00"]
    # Without a moment up to which the bars are known, some can be missing, and the next one is still the next one.
    assert _said(next_openings(times[times < _opened("2026-12-22T10:00Z")], 1, HOUR)) == ["12-22 10:00"]


def test_hours_without_a_bar_do_not_come_any_more(monkeypatch):
    """Forex opens an hour before an index on Sunday, and on a holiday of the exchange it trades all day."""
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    friday, sunday = _index_hours("2026-12-18T19:00Z"), _opened("2026-12-20T22:30Z")
    assert _said(next_openings(friday, 2, HOUR, now=sunday)) == ["12-20 23:00", "12-21 00:00"]
    assert _said(next_openings(friday, 1, HOUR, now=sunday - 2 * DAY + 2 * HOUR)) == ["12-20 23:00"]
    # The running bar has not come yet. After many weeks, bars are missing in any case.
    assert _said(next_openings(friday, 1, HOUR, now=_opened("2026-12-18T19:59Z"))) == ["12-18 19:00"]
    assert _said(next_openings(friday, 1, HOUR, now=sunday + 40 * DAY)) == ["12-18 19:00"]
    minutes = np.arange(_opened("2026-11-01T00:00Z"), _opened("2026-12-01T00:00Z"), 60)
    assert next_openings(minutes, 3, 60, now=minutes[-1] + 6 * DAY)[0] == minutes[-1] + 6 * DAY


def test_the_market_opens_at_the_same_time_after_the_clocks_have_changed(monkeypatch):
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    zone = load_timezone(NEW_YORK_PLUS_7)
    days = [datetime(2026, 9, 28) + timedelta(days=day) for day in range(33)]
    times = [
        (day + timedelta(hours=hour)).replace(tzinfo=zone).timestamp()
        for day in days if day.weekday() < 5 for hour in range(1, 24)
    ]
    assert _said(times[-1:]) == ["10-30 20:00"]
    assert _said(next_openings(times, 2, HOUR)) == ["11-01 23:00", "11-02 00:00"]


@pytest.mark.parametrize("seconds", [300, HOUR])
def test_the_hour_that_clocks_skip_in_spring_has_no_rows(monkeypatch, seconds):
    """New York went from 02:00 to 03:00, at 07:00 UTC. The rows of a coin went back to 06:00, or began with the last bar."""
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    times = np.arange(_opened("2026-02-01T00:00Z"), _opened("2026-03-08T07:00Z"), seconds)
    for last in (times[-1], times[-1] - HOUR):
        np.testing.assert_array_equal(next_openings(times[times <= last], 30, seconds), last + seconds * np.arange(1, 31))


@pytest.mark.parametrize(("clock", "seconds", "friday", "said"), [
    ("UTC", 4 * HOUR, "12-18 20:00", ["12-20 20:00", "12-21 00:00"]), ("UTC", DAY, "12-18 00:00", ["12-20 00:00", "12-21 00:00"]),
    ("Europe/London", 6 * HOUR, "12-18 18:00", ["12-20 18:00", "12-21 00:00"]),
    ("Europe/Athens", 4 * HOUR, "12-18 18:00", ["12-20 22:00", "12-21 02:00"]),
])
def test_a_bar_can_begin_before_the_market_opens(monkeypatch, clock, seconds, friday, said):
    """With a broker that keeps UTC, the first H4 bar of a week begins on Sunday at 20:00, two hours before forex opens."""
    monkeypatch.setattr(mt5_config, "server_tz_name", clock)

    def bars(until):
        hours = _forex("2026-11-02T00:00Z", until)
        return np.unique(hours - broker_clock(hours) % seconds)

    times = bars("2026-12-18T22:00Z")
    assert _said(times[-1:]) == [friday]
    for now in (None, _opened("2026-12-19T12:00Z")):
        assert _said(next_openings(times, 2, seconds, now=now)) == said
    # Christmas is a Friday, so the next bar is that of the next Sunday, too.
    first, = next_openings(bars("2026-12-24T22:00Z"), 1, seconds, now=_opened("2026-12-25T14:00Z"))
    assert first == _opened(f"2026-{said[0].replace(' ', 'T')}Z") + WEEK


def test_long_horizons_get_all_their_rows(monkeypatch):
    """In Athens, the week from 25 October began on a Sunday. For four weeks, 60 days had only 52 rows after that."""
    monkeypatch.setattr(mt5_config, "server_tz_name", "Europe/Athens")
    zone = load_timezone("Europe/Athens")
    days = pd.date_range("2026-09-28", "2026-11-18", tz=zone)
    times = days[(days.weekday < 5) | (days == pd.Timestamp("2026-10-25", tz=zone))].as_unit("s").asi8.astype(float)
    for known in (times, times[:-1]):  # The last one can be the bar that runs.
        opens = pd.to_datetime(next_openings(known, 60, DAY, last=times[-1]), unit="s", utc=True).tz_convert(zone)
        assert len(opens) == 60 and opens.weekday.max() == 4


def test_a_minute_without_a_quote_is_no_pause():
    """Quiet symbols have no bar for some minutes. Brokers that stop trading do so for longer."""
    minutes = MONDAY + MINUTE * np.arange(3 * WEEK // MINUTE, dtype=float)
    of_day = minutes % DAY // MINUTE
    times = minutes[~np.isin(of_day, [3, 4]) & ~((of_day >= 10) & (of_day < 20))]
    opens = next_openings(times, 15, MINUTE)
    assert (opens % DAY // MINUTE).tolist() == [*range(10), *range(20, 25)]


def test_shorter_bars_show_the_hours_of_longer_ones(monkeypatch):
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    hours = _index_hours("2026-12-22T22:00Z")
    quarters = np.sort(np.concatenate([hours + part for part in (0, 900, 1_800, 2_700)]))
    np.testing.assert_array_equal(next_openings(quarters, 9, HOUR, last=hours[-1]), next_openings(hours, 9, HOUR))


def test_openings_need_a_week_of_history():
    hours = MONDAY + HOUR * np.arange(24.0 * 21)
    assert next_openings(hours[-24 * 7:], 3, HOUR) is None and next_openings(hours[-24 * 8:], 3, HOUR) is not None
    assert next_openings(hours, 3, HOUR, last=hours[-1] + 2 * WEEK) is None
    assert next_openings(MONDAY + WEEK * np.arange(100.0), 3, WEEK) is None


def test_coins_know_no_holiday():
    times = np.arange(*(datetime.fromisoformat(text).timestamp() for text in ("2026-11-03T00:00Z", "2026-12-24T22:00Z")), HOUR)
    np.testing.assert_allclose(_expected(times, np.ones(len(times) - 1), 5), 1, rtol=0.01)
    np.testing.assert_array_equal(next_openings(times, 5, HOUR, now=times[-1] + 1.9 * HOUR), times[-1] + HOUR * np.arange(1, 6))


THURSDAY = 11 * WEEK + 3 * DAY


@pytest.mark.parametrize(("now", "missing"), [
    pytest.param(THURSDAY + 16 * HOUR, (THURSDAY - WEEK, THURSDAY - WEEK + DAY), id="holiday"),
    pytest.param(THURSDAY + DAY + 18 * HOUR, (THURSDAY - 6 * DAY + 17 * HOUR, THURSDAY - 5 * DAY), id="early close"),
    pytest.param(THURSDAY + 16 * HOUR, (THURSDAY - 9 * DAY, THURSDAY - 2 * DAY), id="hole in the history"),
    pytest.param(THURSDAY + 16 * HOUR, (THURSDAY - 2 * WEEK, THURSDAY - WEEK + DAY), id="two weeks"),
    pytest.param(THURSDAY + 16 * HOUR, (THURSDAY - 6 * WEEK, THURSDAY - DAY), id="longer than a month"),
])
def test_after_a_week_with_missing_bars_an_older_one_is_repeated(now, missing):
    """The bar after a holiday contains its gap. It once stood for an ordinary bar one week later."""
    def _with_a_hole(day, hour):
        since = day * DAY + hour * HOUR
        return _stock(day, hour) & ~((since >= missing[0]) & (since < missing[1]))

    times = _bars(12, _with_a_hole, until=now)
    assert (_expected(times, _sizes(times, 10.0), 2) < 2).all()


def test_the_newest_full_week_counts():
    times = _bars(6, _stock)
    until = times[-1] + 1
    assert full_week(times, until) == slice(len(times) - 35, len(times))
    # A few missing minutes do not make a week incomplete.
    minutes = _bars(3, _always, MINUTE)
    minutes = np.delete(minutes, np.arange(1, 90) - 5_000)
    assert full_week(minutes, minutes[-1] + 1).stop == len(minutes)
    assert full_week(times[-34:], until) is None
    # Holidays in three weeks in a row.
    shortened = times[~np.isin((times - MONDAY) // DAY, [3 * 7 + 2, 4 * 7 + 2, 5 * 7 + 2])]
    assert full_week(shortened, until) == slice(2 * 35, 3 * 35)


@pytest.mark.parametrize(("weeks", "seconds", "hours"), [(12, HOUR, 12), (100, DAY, 0)])
@pytest.mark.parametrize("coming_day", ["Saturday", "Monday"])
def test_a_market_that_never_closes_expects_a_calm_weekend(coming_day, weeks, seconds, hours):
    """Forecasts on a Friday evening once expected the weekend to move like the week."""
    times = _bars(weeks, _always, seconds, (weeks - 1) * WEEK + (5 * DAY if coming_day == "Saturday" else 0))
    weekend = (times[1:] - MONDAY) // DAY % 7 >= 5
    busy = times[1:] % DAY >= hours * HOUR
    sizes = np.where(weekend, 0.5, 1.0) * np.where(busy, 2.0, 1.0)
    expected = _expected(times, sizes, DAY // seconds, seconds)
    calm = 0.5 if coming_day == "Saturday" else 1.0
    np.testing.assert_allclose(expected[:hours], calm, rtol=0.12)
    np.testing.assert_allclose(expected[hours:], 2 * calm, rtol=0.12)


@pytest.mark.parametrize(("weeks", "seconds", "trades"), [
    pytest.param(12, DAY, _index, id="daily bars of a market that rests on weekends"),
    pytest.param(300, WEEK, _always, id="weekly bars"),
    pytest.param(600, 30 * DAY, _always, id="monthly bars"),
    pytest.param(0.9, HOUR, _always, id="less than a week"),
])
def test_nothing_is_adjusted_without_evidence(weeks, seconds, trades):
    times = _bars(weeks, lambda day, _hour: trades(day, 12), seconds)
    assert usual_sizes(np.ones(len(times) - 1), times[:-1], times[1:], 3, seconds) is None


@pytest.mark.parametrize("seconds", [WEEK, 30 * DAY])
def test_weeks_and_months_that_open_on_a_weekend_are_like_all_others(seconds):
    times = MONDAY + seconds * np.arange(50.0)
    assert len(set(bar_slots(times[:-1], times[1:], seconds))) == 1


# On the clock of most brokers, New York + 7, US stocks always trade from 16:00 to 23:00.
@pytest.mark.parametrize(("change", "last_hour", "gap_next"), [("2026-03-08", 22, True), ("2026-11-01", 21, False)])
def test_sessions_stay_where_they_are_when_clocks_change(monkeypatch, change, last_hour, gap_next):
    zone, changed = load_timezone(NEW_YORK_PLUS_7), datetime.fromisoformat(change)
    opened = [
        changed + timedelta(days=day, hours=hour)
        for day in range(-55, 3) if (changed + timedelta(days=day)).weekday() < 5 for hour in range(16, 23)
        if (day, hour) <= (2, last_hour)
    ]
    times = np.array([moment.replace(tzinfo=zone).timestamp() for moment in opened])
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    assert (_expected(times, _sizes(times, 10.0), 1)[0] > 5) == gap_next
    # In UTC, the same moment a week ago was one hour off. In spring, the gap of the night came as a surprise.
    monkeypatch.setattr(mt5_config, "server_tz_name", None)
    assert (_expected(times, _sizes(times, 10.0), 1)[0] > 5) != gap_next


def test_the_brokers_clock(monkeypatch):
    winter, summer = (datetime.fromisoformat(text).timestamp() for text in ("2026-01-15T22:00Z", "2026-07-15T21:00Z"))
    assert broker_clock([winter, summer]).tolist() == [winter, summer]
    monkeypatch.setattr(mt5_config, "server_tz_name", NEW_YORK_PLUS_7)
    assert (broker_clock([winter, summer]) % DAY).tolist() == [0, 0]


def _limited(times, squares, seconds=HOUR):
    return limit_extremes(squares, times[:-1], times[1:], seconds)


def test_a_split_is_cut_even_if_it_came_over_a_weekend():
    times = _bars(12, _index)
    squares = np.random.default_rng(3).standard_t(6, len(times) - 1) ** 2 * _sizes(times) ** 2
    np.testing.assert_array_equal(_limited(times, squares), squares)
    # The gap of a weekend is no extreme, although it is 100 times the average of all bars.
    monday, tuesday = (np.flatnonzero(np.diff(times) > pause)[-1] for pause in (DAY, HOUR))
    for bar in (monday, tuesday, tuesday + 5):
        split = squares.copy()
        split[bar] = 1e6
        limited = _limited(times, split)
        assert limited[bar] < 1e5 and (np.delete(limited, bar) == np.delete(squares, bar)).all()


def test_news_inside_a_session_count_more_than_a_gap_of_that_size():
    """After news, prices really move more for a while. Forecasts were too low when such moves were cut like a split."""
    times = _bars(12, _index)
    squares = np.ones(len(times) - 1)
    night = np.flatnonzero(np.diff(times) > HOUR)[-1]
    squares[[night, night + 5]] = 15**2
    limited = _limited(times, squares)
    assert limited[night + 5] == 15**2 and limited[night] == 80
    # Every bar of a day contains a night, and so may contain a split.
    days = _bars(60, lambda day, _hour: day % 7 < 5, DAY)
    squares = np.ones(len(days) - 1)
    squares[-4] = 15**2  # a Tuesday
    assert _limited(days, squares, DAY)[-4] == 80
    # Markets that never close have no gap on weekends either.
    sunday = _bars(12, _always)
    squares = np.ones(len(sunday) - 1)
    squares[-5] = 15**2
    assert _limited(sunday, squares)[-5] == 15**2


def test_rare_moves_are_not_extremes():
    """In a market whose price hardly ever moves, each move is large compared with the average."""
    times = _bars(8, _always)
    squares = np.where(np.arange(len(times) - 1) % 80 == 0, 1.0, 0.0)
    np.testing.assert_array_equal(_limited(times, squares), squares)
    # Two weekends say little about the third one.
    times = _bars(4, _index, until=3 * WEEK + DAY)
    squares = _sizes(times) ** 2
    squares[np.flatnonzero(np.diff(times) > DAY)] = (0.01, 0.01, 100)
    np.testing.assert_array_equal(_limited(times, squares), squares)


def test_the_average_bar_has_the_average_size():
    times = _bars(4, _always)
    sizes = np.abs(np.random.default_rng(1).normal(size=len(times) - 1))
    past, _ = usual_sizes(sizes, times[:-1], times[1:], 1, HOUR)
    assert past.mean() == pytest.approx(1, abs=0.02)


def test_prices_that_never_moved_have_no_pattern():
    times = _bars(4, _always)
    for usual in usual_sizes(np.zeros(len(times) - 1), times[:-1], times[1:], 5, HOUR):
        assert (usual == 1).all()
