"""Volume and other sizes know the hour, also in markets with pauses, short days and missing bars."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.daily_pattern import usual_by_hour
from mtdata.forecast.forecast_registry import (
    PRETRAINED_METHODS,
    get_available_forecast_methods,
)
from tests.forecast.methods._bars import DAY, HOUR, MONDAY, random_walk

REPEAT_A_SEASON = {"seasonal_naive", "sf_seasonalnaive"}
METHODS = sorted(set(get_available_forecast_methods()) - set(PRETRAINED_METHODS) - REPEAT_A_SEASON)
VOLUME = {"target_spec": {"column": "tick_volume"}}


def _index_hours(count: int = 1_000, seconds: int = HOUR) -> np.ndarray:
    """Opening times of an index before a Wednesday at noon: closed from 21 to 22 o'clock and on weekends.

    One Friday ended four hours early, and here and there a bar is missing.
    """
    end = MONDAY + 2 * DAY + 12 * HOUR
    times = np.arange(end - 70 * DAY, end, seconds)
    since_friday_evening = (times - MONDAY + 2 * DAY + 3 * HOUR) % (7 * DAY)
    is_open = (times % DAY // HOUR != 21) & (since_friday_evening >= 2 * DAY + HOUR)
    is_open &= ~((times >= MONDAY - 3 * DAY + 17 * HOUR) & (times < MONDAY))
    is_open &= np.random.default_rng(3).random(len(times)) > 0.02
    return times[is_open][-count:].astype(float)


def _usual(times) -> np.ndarray:
    """Eleven times as busy at 15 o'clock as at 3."""
    return 600 + 500 * np.cos(2 * np.pi * (np.asarray(times) % DAY / HOUR - 15) / 24)


def _bars(times, volume) -> pd.DataFrame:
    closes = random_walk(len(times), price=6_000)
    bars = pd.DataFrame({"time": times, "open": closes, "high": closes * 1.001, "low": closes, "close": closes, "tick_volume": volume})
    bars.attrs["volume_source"] = "tick_volume"
    return bars


def _noisy(usual: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Some days are busier than others, and every bar is a little different."""
    rng = np.random.default_rng(1)
    days = np.exp(rng.normal(0, 0.1, 2_000))[((times - times[0]) // DAY).astype(int)]
    return np.round(usual * days * np.exp(rng.normal(0, 0.1, len(times))))


@pytest.fixture(scope="module")
def index() -> pd.DataFrame:
    times = _index_hours()
    return _bars(times, _noisy(_usual(times), times))


# The next day of that index, without its pause.
AHEAD = MONDAY + 2 * DAY + 12 * HOUR + HOUR * np.array([hour for hour in range(24) if hour != 9])


def _error(path) -> float:
    return float(np.abs(np.log(np.asarray(path) / _usual(AHEAD))).mean())


def test_a_counted_season_mixes_up_the_hours_of_a_market_with_pauses(ask, index):
    by_hour = ask(index, method="theta", horizon=len(AHEAD), **VOLUME)
    counted = ask(index, method="theta", horizon=len(AHEAD), params={"seasonality": 23}, **VOLUME)
    assert (by_hour["params_used"]["time_of_day"], by_hour["params_used"]["seasonality"]) == (True, 0)
    assert "time_of_day" not in counted["params_used"]
    # 23 bars are a day, but only if none is missing. The counted pattern is as wrong as none.
    errors = [_error([row["value"] for row in answer["forecast"]]) for answer in (by_hour, counted)]
    assert errors[0] < 0.15 and errors[1] > 0.5


@pytest.mark.parametrize("method", METHODS)
def test_every_method_knows_the_busy_hours(forecast, index, method):
    path = forecast(index, method, horizon=len(AHEAD), **VOLUME)
    assert np.corrcoef(np.log(path), np.log(_usual(AHEAD)))[0, 1] > 0.95
    assert _error(path) < 0.25


def test_the_methods_of_an_ensemble_know_them_too(ask, forecast, index):
    params = {"methods": "ses,seasonal_naive,naive", "mode": "rmse_weighted"}
    answer = ask(index, method="ensemble", horizon=12, params=params, **VOLUME)["ensemble"]
    for name, path in answer["components"].items():
        np.testing.assert_allclose(path, forecast(index, name, horizon=12, **VOLUME))
    # Their past errors are those of a volume, too.
    assert 30 < answer["cv_rmse"]["ses"] < answer["cv_rmse"]["seasonal_naive"]


@pytest.mark.parametrize("method", ["arima", "sf_arima", "skt_theta"])
def test_a_range_has_the_size_of_its_hour(ask, index, method):
    rows = ask(index, method=method, horizon=len(AHEAD), ci_alpha=0.1, **VOLUME)["forecast"]
    values, lower, upper = (np.array([row[key] for row in rows]) for key in ("value", "lower", "upper"))
    assert (lower < values).all() and (values < upper).all()
    for bound in (lower, upper):
        assert np.corrcoef(bound, _usual(AHEAD))[0, 1] > 0.95


@pytest.mark.parametrize("method, settings", [
    ("theta", {}), ("ses", {"quantity": "return"}), ("ses", {"target_spec": {"column": "close"}}),
    ("ses", {"target_spec": {"column": "tick_volume", "transform": "diff"}}),
    ("theta", {"params": {"seasonality": 0}, **VOLUME}), ("sf_theta", {"params": {"season_length": 1}, **VOLUME}),
    ("seasonal_naive", VOLUME), ("sf_seasonalnaive", VOLUME),
])
def test_prices_changes_and_given_seasons_stay_as_they_are(ask, index, method, settings):
    assert not {"time_of_day", "weekday"} & set(ask(index, method=method, **settings)["params_used"])


def test_values_without_a_usual_size_stay_as_they_are(ask, index):
    # Like the spread of many currencies: zero, except for the first hour after the pause.
    spread = np.where(index["time"] % DAY // HOUR == 22, index["tick_volume"], 0.0)
    answer = ask(_bars(index["time"], spread), method="theta", horizon=len(AHEAD), **VOLUME)
    assert "time_of_day" not in answer["params_used"]


def test_hours_that_differ_by_chance_are_left_alone(index):
    times = index["time"].to_numpy()

    def found(values) -> bool:
        return usual_by_hour(np.asarray(values, dtype=float), times, AHEAD, season=23, seconds=HOUR) is not None

    def one_busy_week(seed):
        return np.random.default_rng(seed).integers(400, 600, len(times)) * np.where(times > MONDAY - 7 * DAY, 3, 1)

    assert not any(found(one_busy_week(seed)) for seed in range(100))
    # Averages of prices, such as an EMA, drift too far to say much about an hour.
    assert np.mean([found(random_walk(len(times), size=5e-3, seed=seed)) for seed in range(200)]) < 0.04


def test_less_than_a_week_of_short_bars_is_enough(ask):
    times = _index_hours(900, 300)
    assert times[-1] - times[0] < 7 * DAY
    rows = ask(_bars(times, _noisy(_usual(times), times)), timeframe="M5", method="theta", horizon=60, **VOLUME)["forecast"]
    # Five hours until 17 o'clock, with the busiest one in the middle.
    ahead = times[-1] + 300 * np.arange(1, 61)
    assert np.abs(np.log(np.array([row["value"] for row in rows]) / _usual(ahead))).mean() < 0.15


def test_a_day_of_minutes_says_nothing_about_the_hours(ask):
    times = _index_hours(1_000, 60)
    answer = ask(_bars(times, _noisy(_usual(times), times)), timeframe="M1", method="theta", **VOLUME)
    assert "time_of_day" not in answer["params_used"]


@pytest.mark.parametrize("weekend, season", [(True, 7), (False, 5)])
def test_daily_bars_know_the_weekday(ask, forecast, weekend, season):
    times = MONDAY - DAY * np.arange(700, 0, -1.0)
    weekday = (times // DAY + 3) % 7
    times, weekday = (part[weekend | (weekday < 5)] for part in (times, weekday))
    # Every day of the week is busier than the one before.
    bars = _bars(times, _noisy(300.0 * (weekday + 1), times))
    answer = ask(bars, timeframe="D1", method="theta", horizon=season, **VOLUME)
    assert answer["params_used"]["weekday"] is True
    np.testing.assert_allclose([row["value"] for row in answer["forecast"]], 300 * np.arange(1, season + 1), rtol=0.25)
    # seasonal_naive gave a Thursday of Bitcoin the volume of a Saturday, because it counted five days a week.
    np.testing.assert_array_equal(
        forecast(bars, "seasonal_naive", timeframe="D1", horizon=season, **VOLUME), bars["tick_volume"].iloc[-season:],
    )
