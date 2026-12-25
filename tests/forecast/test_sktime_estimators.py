"""The sktime methods with the real library."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sktime")

from mtdata.forecast.forecast_registry import ForecastRegistry  # noqa: E402

THETA = "sktime.forecasting.theta.ThetaForecaster"
AUTO_ETS = "sktime.forecasting.ets.AutoETS"


def walk(bars=200):
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 1e-3, bars))))


def daily(bars=200, day=24):
    """Prices that are higher in the first half of every day."""
    return walk(bars) * (1 + 0.01 * (np.arange(bars) % day < day / 2))


def estimator(method="sktime", season=1, **params):
    return ForecastRegistry.get(method)._get_estimator(season, params)


def test_estimator_settings_reach_the_estimator():
    assert estimator(estimator=THETA, estimator_params={"deseasonalize": False}).deseasonalize is False
    assert estimator(season=24, estimator_params={"sp": 12}).sp == 12
    assert estimator(season=24).sp == 24


@pytest.mark.parametrize(("settings", "message"), [
    ({"thta": 1}, "ThetaForecaster has no setting thta. It has deseasonalize, .*sp"),
    ([1], "estimator_params"),
])
def test_wrong_estimator_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        estimator(estimator=THETA, estimator_params=settings)


def test_auto_ets_really_chooses_its_parts():
    # Without auto, the library only smooths.
    assert estimator("skt_autoets").auto is True
    assert estimator(estimator=AUTO_ETS, estimator_params={"auto": False}).auto is False


def test_auto_ets_tries_only_errors_that_cannot_explode():
    # Those that grow with the value led to volumes of minus 100 million, which the answer showed as zero.
    assert estimator("skt_autoets").additive_only is True
    assert estimator(estimator=AUTO_ETS, estimator_params={"additive_only": False}).additive_only is False


def test_the_naive_method_repeats_the_last_price():
    prices = daily()
    answer = ForecastRegistry.get("skt_naive").forecast(prices, 5, 24, {})
    assert answer.forecast == pytest.approx([prices.iloc[-1]] * 5)
    assert answer.params_used == {"seasonality": 0}


@pytest.mark.parametrize(("prices", "period", "given", "season"), [
    (walk(), 24, {}, 0), (daily(), 24, {}, 24), (walk(), 12, {"seasonality": 12}, 12), (daily(), 1, {"seasonality": 1}, 0),
])
def test_a_season_is_used_if_it_was_asked_for_or_shows(prices, period, given, season):
    answer = ForecastRegistry.get("skt_theta").forecast(prices, 5, period, given)
    assert answer.params_used["seasonality"] == season
    assert np.isfinite(answer.forecast).all()


def test_auto_ets_fits_a_long_season_only_if_asked():
    # With a day of 15-minute bars, one forecast took up to 53 seconds.
    prices = daily(200, day=48)
    assert ForecastRegistry.get("skt_theta").forecast(prices, 5, 48, {}).params_used["seasonality"] == 48
    assert ForecastRegistry.get("skt_autoets").forecast(prices, 5, 48, {}).params_used["seasonality"] == 0
    assert ForecastRegistry.get("skt_autoets").forecast(daily(), 5, 24, {}).params_used["seasonality"] == 24
    # It leaves out a season that explains nothing, also one that was asked for.
    assert ForecastRegistry.get("skt_autoets").forecast(walk(), 5, 4, {"seasonality": 4}).params_used["seasonality"] == 0
