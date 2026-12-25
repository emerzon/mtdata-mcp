"""Whether a history wanders, and whether it repeats itself."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.common import pd_freq_from_timeframe
from mtdata.forecast.series_traits import (
    default_seasonality,
    season_in_use,
    shows_season,
    wanders,
)


def _prices(bars: int = 1_000, seed: int = 1) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 1e-3, bars)))


def _dips(period: int = 24, bars: int = 1_000) -> np.ndarray:
    """Prices that are a little lower for two bars of every season, as when spreads widen at night."""
    return _prices(bars) * (1 - 0.002 * np.isin(np.arange(bars) % period, (period - 2, period - 3)))


def test_prices_wander_and_returns_do_not():
    assert wanders(_prices())
    assert not wanders(np.diff(np.log(_prices())))
    assert not wanders(np.array([1.0]))
    assert not wanders(np.full(50, 1.5))


def test_an_average_wanders_only_for_some_bars():
    average = pd.Series(np.random.default_rng(3).lognormal(0, 0.5, 1_000)).ewm(alpha=1 / 14).mean().to_numpy()
    assert wanders(average) and wanders(average, 3) and not wanders(average, 40)
    # A tenth of the history is the longest distance that it can tell something about.
    assert wanders(_prices(), 500)


@pytest.mark.parametrize(("timeframe", "season"), [
    ("M1", 1_440), ("M5", 288), ("M15", 96), ("M30", 48), ("H1", 24), ("H4", 6), ("D1", 5), ("W1", 52), ("MN1", 12), ("NOPE", 0),
])
def test_the_usual_season_is_a_day_a_week_or_a_year(timeframe, season):
    assert default_seasonality(timeframe) == season


@pytest.mark.parametrize(
    ("timeframe", "opens", "hours", "bars", "season"),
    [
        ("M5", "2026-01-05", 24, 300, 288),  # one day and an hour
        ("M5", "2026-01-05 09:00", 24, 1000, 288),  # both ends cut a day
        ("M15", "2026-01-05 23:00", 24, 100, 96),
        ("M5", "2026-01-05 14:30", 6.5, 200, 78),  # a stock market
        ("H1", "2026-01-05 14:30", 7, 21, 7),
        ("H1", "2026-01-05 01:00", 23, 100, 23),  # closed for an hour
        ("M5", "2026-01-05", 24, 200, 288),  # less than a day: assume an open market
    ],
)
def test_the_season_of_a_history_that_starts_and_ends_within_a_day(timeframe, opens, hours, bars, season):
    minutes = pd.Timedelta(pd_freq_from_timeframe(timeframe))
    days = [pd.date_range(start, periods=round(pd.Timedelta(hours=hours) / minutes), freq=minutes, tz="UTC")
            for start in pd.date_range(opens, periods=30)]
    times = days[0].append(days[1:])[:bars]

    assert default_seasonality(timeframe, times) == season
    assert default_seasonality(timeframe, [time.timestamp() for time in times]) == season


@pytest.mark.parametrize(("opens", "days_a_week", "season"), [
    ("2026-01-05", 7, 7),  # crypto
    ("2026-01-05", 5, 5),
    ("2026-01-04 22:00", 5, 5),  # days that begin at 17:00 in New York
])
def test_the_season_of_daily_bars_is_a_week_of_that_market(opens, days_a_week, season):
    times = [pd.Timestamp(opens, tz="UTC") + pd.Timedelta(days=7 * week + day) for week in range(9) for day in range(days_a_week)]
    del times[20]  # a holiday
    assert default_seasonality("D1", times) == season
    assert default_seasonality("D1", times[:3]) == 5


def test_a_weekend_does_not_change_the_season():
    week = pd.date_range("2026-01-08 22:00", "2026-01-13 09:00", freq="5min", tz="UTC")
    day = week.day_of_week
    open_bars = week[~((day == 5) | ((day == 4) & (week.hour >= 21)) | ((day == 6) & (week.hour < 21)))]

    assert default_seasonality("M5", open_bars) == 288


def test_a_pattern_is_found_in_prices_and_in_returns():
    assert shows_season(_dips(), 24)
    assert shows_season(np.diff(np.log(_dips())), 24)
    assert not shows_season(_dips(), 23)


def test_chance_is_not_taken_for_a_pattern():
    found = [shows_season(_prices(seed=seed), 24) for seed in range(300)]
    assert np.mean(found) < 0.02


def test_busy_hours_are_not_taken_for_a_pattern():
    # Prices move ten times as much for some hours of the day, but up as often as down.
    rng = np.random.default_rng(5)
    busy = np.where(np.isin(np.arange(1_000) % 24, (13, 14, 15)), 1e-2, 1e-3)
    found = [shows_season(100 * np.exp(np.cumsum(rng.normal(0, busy))), 24) for _ in range(300)]
    assert np.mean(found) < 0.08


def test_a_pattern_too_weak_to_help_is_left_out():
    # Real, but it explains only one percent of the moves.
    assert not shows_season(_prices(20_000) * (1 - 0.0004 * (np.arange(20_000) % 24 == 21)), 24)


def test_a_pattern_in_volume_is_found():
    volume = 1_000 * (2 + np.sin(2 * np.pi * np.arange(300) / 24)) * np.exp(np.random.default_rng(6).normal(0, 0.3, 300))
    assert shows_season(volume, 24)


@pytest.mark.parametrize(("values", "period", "found"), [
    (np.sin(2 * np.pi * np.arange(240) / 24), 24, True),  # nothing but a pattern
    (np.full(240, 5.0), 24, False),
    (_dips()[:71], 24, False),  # less than three seasons
    (_dips(), 1, False), (_dips(), 0, False),
])
def test_unusual_histories_get_an_answer(values, period, found):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert shows_season(values, period) is found


@pytest.mark.parametrize(("params", "values", "period", "season"), [
    ({}, _dips(), 24, 24), ({}, _prices(), 24, 1), ({"seasonality": None}, _prices(), 24, 1),
    ({"seasonality": 24}, _prices(), 24, 24), ({"seasonality": 0}, _dips(), 0, 1), ({}, _prices(), None, 1),
])
def test_a_season_is_used_if_it_was_asked_for_or_shows(params, values, period, season):
    assert season_in_use(params, values, period) == season
