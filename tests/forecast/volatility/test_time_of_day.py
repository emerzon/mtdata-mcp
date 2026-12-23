"""Forecasts know which hours are usually quiet or lively."""

import math

import numpy as np
import pytest

from ._helpers import DAY, DIRECT_METHODS, PriceHistory

HOUR = 3_600


def _busy_afternoons(times):
    """Moves twice as large from 12:00 to 18:00."""
    hour = times // HOUR % 24
    return np.where((hour >= 12) & (hour < 18), 2e-3, 1e-3)


# Standard deviation of an average five-minute bar and of a whole day.
AVERAGE = math.sqrt((18 * 1e-6 + 6 * 4e-6) / 24)
WHOLE_DAY = math.sqrt(288) * AVERAGE


@pytest.fixture(scope="module")
def market():
    return PriceHistory(100, size=_busy_afternoons)


@pytest.mark.parametrize("method", [*DIRECT_METHODS, "garch", "arima", "ets", "theta", "ensemble"])
@pytest.mark.parametrize(("hour", "size"), [(2, 1e-3), (12, 2e-3)])
def test_the_coming_hours_decide(market, method, hour, size):
    if method in ("garch", "ensemble"):
        pytest.importorskip("arch")
    forecasts = 3 if method in ("arima", "ets", "theta") else 8
    found = market.usual_volatility("H1", 4, method, hour=hour, forecasts=forecasts)
    assert found == pytest.approx(size * math.sqrt(12), rel=0.15)


def test_the_adjustment_can_be_turned_off(market):
    # Without it, the forecast repeats the hours that have just passed instead of the coming ones.
    noon, evening = (market.usual_volatility("H1", 4, hour=hour, params={"time_of_day": "no"}) for hour in (12, 18))
    assert noon < 0.9 * evening
    noon, evening = (market.usual_volatility("H1", 4, hour=hour) for hour in (12, 18))
    assert noon > 1.6 * evening
    assert market.forecast(params={"time_of_day": "no"})["time_of_day_adjusted"] is False
    assert market.forecast()["time_of_day_adjusted"] is True


def test_a_whole_day_is_the_same_from_any_hour(market):
    for hour in (2, 12):
        assert market.usual_volatility("H1", 24, hour=hour, key="volatility_horizon") == pytest.approx(WHOLE_DAY, rel=0.1)


def test_annual_volatility_does_not_depend_on_the_hour(market):
    for hour in (2, 12):
        found = market.usual_volatility("H1", 4, hour=hour, key="volatility_annualized")
        assert found == pytest.approx(WHOLE_DAY * math.sqrt(365), rel=0.1)
    formula = "volatility_of_an_average_bar * sqrt(bars_per_year)"
    assert market.forecast(horizon=4)["annualization_formula"] == formula


def test_daily_bars_need_no_adjustment(market):
    result = market.forecast("D1", 5)
    assert result["time_of_day_adjusted"] is False
    assert not any("time of day" in text for text in result["warnings"])
    assert result["annualization_formula"] == "volatility_per_bar * sqrt(bars_per_year)"


def test_less_than_a_week_is_too_little_to_know_the_hours():
    result = PriceHistory(6, size=_busy_afternoons).forecast()
    assert result["time_of_day_adjusted"] is False
    assert any("less than a week" in text for text in result["warnings"])


@pytest.mark.parametrize("method", ["adaptive", "har_rv"])
def test_the_jump_over_a_weekend_belongs_to_the_first_bar_after_it(method):
    history = PriceHistory(140, weekends=False)
    history.jump(history.frame["time"].diff() > DAY, 0.03)
    # 2024-05-10 is a Friday, whose last hour ends at midnight.
    friday, reopening = (
        history.forecast(method=method, symbol="EURUSD", as_of=as_of) for as_of in ("2024-05-10T20:00Z", "2024-05-11")
    )
    assert friday["volatility_per_bar"] == pytest.approx(1e-3 * math.sqrt(12), rel=0.25)
    assert reopening["volatility_per_bar"] == pytest.approx(0.03, rel=0.4)


@pytest.mark.parametrize("method", ["adaptive", "har_rv", "rolling_std"])
def test_stocks_move_overnight_and_not_only_while_they_trade(method):
    history = PriceHistory(200, session=(14, 21))
    history.jump(history.frame["time"].diff() > HOUR, 0.01)
    # Three hours in the middle of a session, and a night with the whole session after it.
    for horizon, hour, variance in ((3, 17, 36e-6), (7, 21, 0.01**2 + 84e-6)):
        found = history.usual_volatility("H1", horizon, method, hour=hour, forecasts=15, key="volatility_horizon")
        assert found == pytest.approx(math.sqrt(variance), rel=0.15)


@pytest.mark.parametrize("method", ["adaptive", "har_rv"])
def test_years_of_stocks_have_as_many_bars_as_their_sessions(method):
    history = PriceHistory(200, weekends=False, session=(14, 21))
    result = history.forecast(method=method, symbol="TSLA.NAS")
    assert (result["bars_per_year"], result["annualization_basis"]) == (7 * 252, "252_trading_days_observed_session")
    assert result["volatility_annualized"] == pytest.approx(1e-3 * math.sqrt(12 * 7 * 252), rel=0.15)
