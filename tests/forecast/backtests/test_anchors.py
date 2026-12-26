"""Which past bars a backtest forecasts from."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.backtest_anchors import (
    MOST_EXTRA_SPACING,
    automatic_spacing,
    bars_of_a_day,
    find_explicit_anchors,
    read_explicit_anchors,
    rolling_anchors,
)
from mtdata.forecast.exceptions import BacktestRefused
from mtdata.shared.constants import TIMEFRAME_SECONDS

from ._market import HOUR, MONDAY, at

HOURS = MONDAY + HOUR * np.arange(120, dtype=float)


def _rolling(first, last, *, horizon=12, steps=None, spacing=None, default_steps=50, fill=False, **settings):
    return rolling_anchors(
        first, last, horizon=horizon, steps=steps, spacing=spacing, default_steps=default_steps, fill=fill, **settings,
    )


def _opens(timeframe, first, last, days=100):
    """Opening times of bars between two hours of every weekday."""
    seconds = TIMEFRAME_SECONDS[timeframe]
    of_a_day = np.arange(first * HOUR, last * HOUR, seconds)
    return np.concatenate([MONDAY + day * 24 * HOUR + of_a_day for day in range(days) if day % 7 < 5])


@pytest.mark.parametrize("timeframe, first, last, per_day, expected", [
    ("M15", 0, 24, 96, 13), ("H1", 0, 24, 24, 13), ("H4", 0, 24, 6, 13),
    ("M15", 14.5, 21, 26, 15),  # A US stock. 13 bars are half of its day.
    ("M30", 14.5, 21, 13, 12), ("H1", 14, 21, 7, 12), ("H1", 0, 23, 23, 12),
    ("D1", 0, 24, 1, 12),
])
def test_automatic_test_points_move_through_the_day(timeframe, first, last, per_day, expected):
    times = _opens(timeframe, first, last, days=100 if timeframe != "D1" else 1_000)
    assert bars_of_a_day(times, timeframe) == per_day
    anchors, spacing = _rolling(99, len(times) - 14, bars_per_day=per_day)
    assert spacing == expected
    if timeframe != "D1" and len(anchors) == 50:
        assert len({time % (24 * HOUR) for time in times[anchors]}) >= min(per_day, 24)


@pytest.mark.parametrize("day", [7, 13, 23, 24, 26, 78, 96, 210, 276, 288, 390, 1_380, 1_440])
def test_the_distance_exceeds_the_horizon_by_a_few_bars_at_most(day):
    assert max(automatic_spacing(horizon, day) - horizon for horizon in range(1, 501)) <= MOST_EXTRA_SPACING


def test_the_hours_never_cost_a_part_of_the_period():
    # 20 bars apart, 50 tests would begin at six hours. One bar less leaves room for some more of them.
    anchors, spacing = _rolling(0, 988, fill=True, bars_per_day=24)
    assert (spacing, len(anchors)) == (19, 53)
    # Whoever sets the number of tests for a period has set their distance.
    assert _rolling(0, 1_188, steps=100, fill=True, bars_per_day=24) == (list(range(0, 1_189, 12)), 12)


@pytest.mark.parametrize("day", [6, 7, 24, 78, 96, 1_440])
def test_a_period_never_takes_twice_as_many_tests_as_usual(day):
    """One bar ahead, a distance of four bars became one, so ten days of hourly bars had 241 tests instead of 50."""
    for horizon in (1, 2, 8, 14):
        for bars in range(49 * (horizon + 1), 1_500):
            anchors, spacing = _rolling(0, bars, horizon=horizon, fill=True, bars_per_day=day)
            assert 50 <= len(anchors) < 100
            assert anchors[0] < spacing and spacing >= horizon
            # Tests that lie close together begin at many hours, whatever the number is.
            assert day // np.gcd(spacing, day) >= min(day, 24) / 3


def test_automatic_test_points_end_at_the_newest_bar_and_never_overlap():
    anchors, spacing = _rolling(99, 987)
    assert spacing == 12
    assert len(anchors) == 50
    assert anchors[-1] == 987
    assert set(np.diff(anchors)) == {12}


@pytest.mark.parametrize("room, count", [(0, 1), (11, 1), (12, 2), (35, 3), (587, 49), (588, 50), (5_000, 50)])
def test_a_short_history_gets_as_many_test_points_as_fit(room, count):
    anchors, _ = _rolling(100, 100 + room)
    assert len(anchors) == count
    assert anchors[0] >= 100


def test_test_points_are_spread_over_a_given_period():
    anchors, spacing = _rolling(200, 5_200, fill=True)
    assert len(anchors) == 50
    assert spacing == 5_000 // 49
    # Every part of the period is tested, not only its end.
    assert anchors[0] - 200 < spacing
    # A period without room for all of them keeps the forecasts apart.
    assert _rolling(200, 320, fill=True)[1] == 12


def test_given_numbers_are_kept():
    assert _rolling(0, 1_000, steps=3, spacing=100) == ([800, 900, 1_000], 100)
    assert _rolling(0, 1_000, steps=1) == ([1_000], 12)
    assert _rolling(0, 1_000, steps=2, fill=True) == ([0, 1_000], 1_000)
    # Within a long period, a given distance does not add tests. A slow method would take hours for them.
    assert _rolling(0, 10_000, spacing=100, fill=True) == (list(range(5_100, 10_001, 100)), 100)


@pytest.mark.parametrize("settings, missing", [
    ({"steps": 5, "spacing": 100}, 300),
    ({"steps": 60}, 608),
    ({"steps": 2, "spacing": 101}, 1),
])
def test_numbers_that_do_not_fit_are_refused_with_the_missing_bars(settings, missing):
    with pytest.raises(BacktestRefused) as refused:
        _rolling(0, 100, **settings)
    payload = refused.value.payload
    assert payload["error_code"] == "forecast_backtest_insufficient_history"
    assert payload["history_shortfall_bars"] == missing
    assert payload["steps_requested"] == settings["steps"]
    assert f"{missing} more are needed" in payload["error"]
    # With that much more history, the same request works.
    assert len(_rolling(0, 100 + missing, **settings)[0]) == settings["steps"]


def test_a_history_without_any_room_is_refused():
    with pytest.raises(BacktestRefused) as refused:
        _rolling(49, 40)
    assert refused.value.payload["history_shortfall_bars"] == 9
    assert refused.value.payload["steps_possible"] == 0


def _issues(refused):
    payload = refused.value.payload
    assert payload["error_code"] == "forecast_backtest_anchor_resolution_failed"
    return payload["anchor_resolution_issues"]


def test_wanted_times_are_read_as_utc_with_whole_seconds():
    labels, epochs = read_explicit_anchors(["2024-01-03T06:00:00-06:00", "2024-01-03T13:00:00.7Z"])
    assert labels == ["2024-01-03T12:00:00Z", "2024-01-03T13:00:00Z"]
    assert epochs == [MONDAY + 60 * HOUR, MONDAY + 61 * HOUR]


def test_unreadable_and_repeated_times_are_refused():
    with pytest.raises(BacktestRefused) as refused:
        read_explicit_anchors(["soon", at(60), "2024-01-03T06:00:00-06:00"])
    assert _issues(refused) == [
        {"position": 0, "requested_anchor": "soon", "reason": "invalid_timestamp"},
        {"position": 2, "requested_anchor": at(60), "reason": "duplicate_resolution", "duplicates_position": 1},
    ]
    assert refused.value.payload["requested_anchors"] == ["soon", at(60), at(60)]


def _find(wanted, times=HOURS, *, horizon=3, fewest_bars=50):
    return find_explicit_anchors(*read_explicit_anchors(wanted), times, horizon=horizon, fewest_bars=fewest_bars)


def test_wanted_bars_are_found_oldest_first():
    assert _find([at(70), at(60), at(65)]) == [60, 65, 70]
    # A forecast may start where the one before it ended.
    assert _find([at(60), at(63)]) == [60, 63]


@pytest.mark.parametrize("wanted, reason", [
    ([at(60), "2024-01-03T13:01:00Z"], "missing_bar_open"),
    ([at(48)], "insufficient_lookback"),
    ([at(118)], "incomplete_horizon"),
    ([at(60), at(62)], "validation_window_overlap"),
])
def test_wanted_bars_that_cannot_be_tested_are_refused(wanted, reason):
    with pytest.raises(BacktestRefused) as refused:
        _find(wanted)
    assert [issue["reason"] for issue in _issues(refused)] == [reason]


def test_a_missing_bar_does_not_move_the_test_point():
    with pytest.raises(BacktestRefused) as refused:
        _find([at(60), "2024-01-03T13:01:00Z"])
    assert refused.value.payload["resolved_anchors"] == [at(60)]
    assert refused.value.payload["requested_anchors"] == [at(60), "2024-01-03T13:01:00Z"]


def test_a_bar_that_occurs_twice_is_refused():
    with pytest.raises(BacktestRefused) as refused:
        _find([at(60)], np.insert(HOURS, 60, HOURS[60]))
    assert _issues(refused)[0]["matching_bar_indices"] == [60, 61]


def test_a_forecast_window_can_contain_a_pause():
    week = pd.date_range("2024-01-03T00:00Z", "2024-01-05T21:00Z", freq="h")
    sunday = pd.date_range("2024-01-07T22:00Z", periods=3, freq="h")
    times = np.array([bar.timestamp() for bar in (*week, *sunday)])
    assert _find(["2024-01-05T21:00:00Z"], times) == [len(week) - 1]
