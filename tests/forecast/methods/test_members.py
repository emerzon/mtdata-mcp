"""An ensemble treats each of its methods like a forecast with that method alone."""

import numpy as np
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from tests.forecast.methods._bars import MINUTE, bars_every, hourly, random_walk

BARS = hourly(random_walk(6_000))
MINUTES = bars_every(MINUTE, random_walk(6_000))


def _parts(answer) -> dict:
    return answer["ensemble"]["components"]


@pytest.mark.parametrize("bars, settings, methods", [
    # Alone, analog searches 5,000 bars and theta learns from 1,000. In an ensemble, both got 1,000.
    (BARS, {"timeframe": "H1"}, ["analog", "theta", "ses"]),
    # seasonal_naive failed, because it found less than a day of minutes.
    (MINUTES, {"timeframe": "M1"}, ["seasonal_naive", "theta"]),
    (BARS, {"timeframe": "H1", "lookback": 700}, ["analog", "theta"]),
])
def test_every_method_learns_from_the_history_that_it_uses_alone(ask, forecast, bars, settings, methods):
    combined = ask(bars, method="ensemble", params={"methods": methods}, **settings)
    for name in methods:
        np.testing.assert_allclose(_parts(combined)[name], forecast(bars, name, **settings), rtol=1e-12)


def test_a_period_that_was_asked_for_is_not_cut(ask):
    path = _parts(ask(BARS, method="ensemble", start="2026-01-01", params={"methods": "drift"}))["drift"]
    np.testing.assert_allclose(np.diff(path), (BARS["close"].iloc[-1] - BARS["close"].iloc[0]) / 5_999)


def test_weights_come_from_tests_with_the_same_history(ask):
    answer = ask(BARS, method="ensemble", params={"methods": "naive,ses", "mode": "rmse_weighted"})
    assert answer["data_window"]["history_bars_used"] == 1_000 + 3 + 6 - 1


def test_a_season_of_the_ensemble_reaches_all_methods_that_know_seasons(ask, forecast):
    # The default method refused seasonality, although the guide recommends it.
    answer = ask(BARS, params={"seasonality": 24})
    assert answer["params_used"]["method_params"] == {"theta": {"seasonality": 24}, "fourier_ols": {"seasonality": 24}}
    for name in ("theta", "fourier_ols"):
        np.testing.assert_allclose(_parts(answer)[name], forecast(BARS, name, params={"seasonality": 24}))
    assert not np.allclose(_parts(answer)["theta"], forecast(BARS, "theta"), rtol=1e-9)


def test_a_method_can_have_another_season_than_the_ensemble(ask):
    params = {"methods": "theta,sf_seasonalnaive,ses", "seasonality": 24, "method_params": {"theta": {"seasonality": 5}}}
    used = ask(BARS, method="ensemble", params=params)["params_used"]["method_params"]
    # StatsForecast has another name for it.
    assert used == {"theta": {"seasonality": 5}, "sf_seasonalnaive": {"season_length": 24}}


@pytest.mark.parametrize("settings", [
    {"method": "sf_seasonalnaive"}, {"library": "statsforecast", "method": "SeasonalNaive"},
])
def test_models_that_repeat_a_season_load_enough_minutes(ask, settings):
    rows = ask(MINUTES, timeframe="M1", **settings)["forecast"]
    np.testing.assert_allclose([row["value"] for row in rows], MINUTES["close"].iloc[-1_440:-1_437])


def test_a_model_without_a_full_season_says_how_much_it_needs(ask):
    # "prediction columns not found. Available columns: ['unique_id', 'ds', 'SeasonalNaive']"
    message = r"SeasonalNaive needs 1,440 bars, because it repeats a pattern of 1,440; 1,000 are available"
    with pytest.raises(ForecastResultError, match=message):
        ask(MINUTES, timeframe="M1", method="sf_seasonalnaive", lookback=1_000)
    with pytest.raises(ForecastResultError, match="SeasonalWindowAverage needs 48 bars"):
        ask(BARS, library="statsforecast", method="SeasonalWindowAverage", params={"window_size": 2}, lookback=40)
