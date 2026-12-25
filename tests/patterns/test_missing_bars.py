"""Which pauses between bars are holes in the history, and which are just a closed market."""

from __future__ import annotations

import pandas as pd
import pytest

from mtdata.patterns.common import data_quality_warnings

SECONDS = {"M5": 300, "M15": 900, "H1": 3600, "D1": 86400, "W1": 604800}


def warnings_for(symbol, timeframe, times, first=0):
    epochs = pd.DatetimeIndex(times).astype("datetime64[s]").astype("int64")
    close = pd.Series([100.0 + n % 5 for n in range(len(epochs))])
    frame = pd.DataFrame({"time": epochs.astype(float), "high": close + 1, "low": close - 1, "close": close})
    return data_quality_warnings(frame, symbol=symbol, timeframe_seconds=SECONDS[timeframe], first=first)


def bars_between(*spans, timeframe):
    """Opening times of all bars in these spans, the last time excluded."""
    step = pd.Timedelta(seconds=SECONDS[timeframe])
    return pd.DatetimeIndex([time for start, end in spans for time in pd.date_range(start, end, freq=step, inclusive="left")])


def every_day(opens, closes, *, timeframe, days=("2026-05-18", "2026-05-22")):
    """Bars from ``opens`` to ``closes`` on every weekday."""
    return bars_between(*[(day + pd.Timedelta(opens), day + pd.Timedelta(closes)) for day in pd.bdate_range(*days)], timeframe=timeframe)


@pytest.mark.parametrize("timeframe, opens", [("M5", "13:30:00"), ("M15", "13:30:00"), ("H1", "13:00:00")])
def test_the_night_of_a_stock_is_no_hole(timeframe, opens):
    """Nearly every answer for stocks and indices was once called degraded."""
    times = every_day(opens, "20:00:00", timeframe=timeframe)

    assert warnings_for("TSLA.NAS", timeframe, times) == []
    assert warnings_for("TSLA.NAS", timeframe, times[: 8 * 3600 // SECONDS[timeframe]]) == []  # one night only


def test_a_holiday_of_the_exchange_is_no_hole():
    """Thanksgiving, with a short session on the day after."""
    times = every_day("14:00:00", "21:00:00", timeframe="H1", days=("2026-11-23", "2026-11-25"))
    friday = bars_between(("2026-11-27 14:00", "2026-11-27 18:00"), timeframe="H1")

    assert warnings_for("TSLA.NAS", "H1", times.append(friday)) == []
    assert len(warnings_for("EURUSD", "H1", times.append(friday))) == 1


def test_a_broker_may_open_a_stock_some_minutes_later_than_the_exchange():
    times = every_day("13:35:00", "19:55:00", timeframe="M5", days=("2026-05-18", "2026-05-19"))

    assert warnings_for("TSLA.NAS", "M5", times) == []


def test_the_daily_break_of_an_index_is_no_hole():
    times = bars_between(("2026-05-19 12:00", "2026-05-19 21:00"), ("2026-05-19 22:00", "2026-05-20 12:00"), timeframe="M5")

    assert warnings_for("US500", "M5", times) == []


def test_a_pause_at_the_same_time_every_day_is_no_hole_until_it_gets_longer():
    times = bars_between(
        *[(f"2026-05-{day} 05:00", f"2026-05-{day + 1} 04:00") for day in range(18, 22)], timeframe="M15"
    )
    warning, = warnings_for("HK50", "M15", times[(times < "2026-05-20 05:00") | (times >= "2026-05-20 11:00")])

    assert warnings_for("HK50", "M15", times) == []
    assert "bars are missing from 2026-05-20T04:00Z to 2026-05-20T11:00Z. Patterns" in warning


@pytest.mark.parametrize(
    "timeframe, hole", [("M5", ("2026-05-19 11:00", "2026-05-19 12:40")), ("H1", ("2026-05-20 03:00", "2026-05-20 23:00"))]
)
def test_a_hole_in_the_session_is_named_with_its_start_and_end(timeframe, hole):
    times = bars_between(("2026-05-18 00:00", hole[0]), (hole[1], "2026-05-22 20:00"), timeframe=timeframe)
    warning, = warnings_for("EURUSD", timeframe, times)
    start, end = (pd.Timestamp(time).strftime("%Y-%m-%dT%H:%MZ") for time in hole)

    assert f"bars are missing from {start} to {end}." in warning


def test_of_several_holes_the_longest_is_named_and_the_others_are_counted():
    times = bars_between(
        ("2026-05-18 00:00", "2026-05-18 05:00"), ("2026-05-18 08:00", "2026-05-19 03:00"),
        ("2026-05-19 12:00", "2026-05-20 06:00"), ("2026-05-20 10:00", "2026-05-20 23:00"), timeframe="H1",
    )
    warning, = warnings_for("EURUSD", "H1", times)

    assert "missing from 2026-05-19T03:00Z to 2026-05-19T12:00Z and in 2 other place(s)." in warning


def test_a_hole_before_the_searched_bars_is_no_matter():
    """The detectors see 300 bars more, so that every hole would stay in the warnings for weeks."""
    times = bars_between(("2026-05-18 00:00", "2026-05-19 11:00"), ("2026-05-20 03:00", "2026-05-22 20:00"), timeframe="H1")

    assert len(warnings_for("EURUSD", "H1", times, first=34)) == 1
    assert warnings_for("EURUSD", "H1", times, first=35) == []


def test_a_price_that_hardly_ever_moves_is_named():
    for repeats, warned in ((7, True), (5, False)):
        close = [1.0] * (repeats + 1) + [1.1, 1.2, 1.3, 1.4, 1.5][: 10 - repeats]
        frame = pd.DataFrame({"time": [3600.0 * n for n in range(len(close))], "close": close})
        warnings = data_quality_warnings(frame, symbol="BTCUSD", timeframe_seconds=3600)
        assert any("repeated close prices" in warning for warning in warnings) is warned


def test_one_missing_bar_in_a_hundred_is_not_worth_a_warning():
    times = bars_between(("2026-05-18 00:00", "2026-05-22 20:00"), timeframe="H1")

    assert len(times) == 116
    assert warnings_for("EURUSD", "H1", times.delete(50)) == []
    assert len(warnings_for("EURUSD", "H1", times.delete([50, 51]))) == 1


@pytest.mark.parametrize(
    "monday, holes", [("2026-05-17 21:00", 0), ("2026-05-18 08:00", 0), ("2026-05-20 08:00", 1)]
)
def test_a_weekend_is_accepted_up_to_its_usual_length(monday, holes):
    times = bars_between(("2026-05-11 00:00", "2026-05-15 21:00"), (monday, "2026-05-22 20:00"), timeframe="H1")

    assert len(warnings_for("EURUSD", "H1", times)) == holes
    assert len(warnings_for("BTCUSD", "H1", times)) == 1  # crypto trades on weekends


def test_a_holiday_on_daily_bars_is_no_hole():
    days = pd.bdate_range("2026-01-01", "2026-05-29")
    without = lambda *missing: days[~days.isin(pd.DatetimeIndex(missing))]  # noqa: E731

    assert warnings_for("EURUSD", "D1", without("2026-04-03", "2026-04-22", "2026-05-13", "2026-05-20")) == []
    warning, = warnings_for("EURUSD", "D1", days[(days < "2026-04-07") | (days > "2026-04-10")])
    assert "missing from 2026-04-07T00:00Z to 2026-04-13T00:00Z" in warning


def test_missing_weeks_are_found():
    weeks = pd.date_range("2024-01-07", periods=60, freq="7D")

    assert warnings_for("EURUSD", "W1", weeks) == []
    assert len(warnings_for("EURUSD", "W1", weeks.delete([20, 21, 22]))) == 1
