"""Every volatility method on a market whose true volatility is known."""

import math

import numpy as np
import pytest

from ._helpers import (
    DAY,
    DIRECT_METHODS,
    GARCH_METHODS,
    GENERAL_METHODS,
    PriceHistory,
    waves,
)

PER_HOUR = math.sqrt(12)  # five-minute bars in an hour


@pytest.fixture(scope="module")
def steady():
    return PriceHistory(100)


@pytest.mark.parametrize("method", [*DIRECT_METHODS, *GENERAL_METHODS, "ensemble"])
@pytest.mark.parametrize(("timeframe", "horizon", "short_bars"), [("H1", 1, 12), ("H1", 24, 288), ("D1", 3, 864)])
def test_methods_find_the_volatility_of_a_steady_market(steady, method, timeframe, horizon, short_bars):
    forecasts = 5 if method in ("arima", "sarima") else 12
    found = steady.usual_volatility(timeframe, horizon, method, forecasts=forecasts, key="volatility_horizon")
    # A hundred daily bars tell less than two thousand hourly ones.
    assert found == pytest.approx(1e-3 * math.sqrt(short_bars), rel=0.2 if timeframe == "D1" else 0.1)


@pytest.fixture(scope="module")
def years():
    return PriceHistory(1_500, seconds=3_600)


@pytest.mark.parametrize(("timeframe", "hours"), [("H1", 1), ("H4", 4), ("D1", 24), ("W1", 168), ("MN1", 730.5)])
@pytest.mark.parametrize(("method", "params"), [
    ("adaptive", {}), ("rolling_std", {}), ("har_rv", {"rv_timeframe": "H1", "days": 1_400}),
])
def test_long_timeframes_work_as_well_as_short_ones(years, method, params, timeframe, hours):
    result = years.forecast(timeframe, 2, method, params=params)
    assert result["success"] is True, result
    assert result["volatility_per_bar"] == pytest.approx(1e-3 * math.sqrt(hours), rel=0.35)
    assert result["forecast_window"]["bars"] == 2
    assert result["last_bar_open"] < result["forecast_window"]["start"] < result["forecast_window"]["end"]


@pytest.mark.parametrize("method", [*DIRECT_METHODS, "theta", "ensemble"])
def test_the_volatility_of_a_horizon_grows_with_its_square_root(steady, method):
    result = steady.forecast(horizon=9, method=method)
    assert result["volatility_horizon"] == pytest.approx(3 * result["volatility_per_bar"])
    result = steady.forecast(horizon=1, method=method)
    assert result["volatility_horizon"] == result["volatility_per_bar"]


@pytest.mark.parametrize("method", [*DIRECT_METHODS, *GARCH_METHODS, *GENERAL_METHODS])
@pytest.mark.parametrize("size", [1e-2, 1e-5])
def test_forecasts_scale_with_the_size_of_the_moves(method, size):
    # One-minute forex returns are around 1e-5, at which general optimizers used to give up.
    if method in GARCH_METHODS:
        pytest.importorskip("arch")
    normal = PriceHistory(40, size=waves).forecast(horizon=3, method=method)
    other = PriceHistory(40, size=lambda times: size * 1e3 * waves(times)).forecast(horizon=3, method=method)
    assert normal["success"] is other["success"] is True, (normal, other)
    assert other["volatility_horizon"] == pytest.approx(size * 1e3 * normal["volatility_horizon"], rel=1e-3)


@pytest.mark.parametrize(("method", "reaction"), [("adaptive", 2.0), ("ewma", 2.0), ("har_rv", 1.5), ("rolling_std", 1.2)])
def test_forecasts_follow_a_lasting_rise(method, reaction):
    calm = PriceHistory(100)
    risen = PriceHistory(100, size=lambda times: np.where(times >= times[-1] - 2 * DAY, 3e-3, 1e-3))
    before, after = (history.forecast(horizon=4, method=method)["volatility_per_bar"] for history in (calm, risen))
    assert reaction < after / before < 3.2


def test_adaptive_expects_long_horizons_to_be_closer_to_normal():
    history = PriceHistory(100, size=lambda times: np.where(times >= times[-1] - DAY, 3e-3, 1e-3))
    near, far = (history.forecast(horizon=horizon)["volatility_per_bar"] for horizon in (1, 200))
    assert 1e-3 * PER_HOUR < far < near < 3e-3 * PER_HOUR


@pytest.mark.parametrize("method", ["parkinson", "gk", "rs", "yang_zhang", "rolling_std", "realized_kernel"])
def test_windows_use_the_latest_bars_only(method):
    history = PriceHistory(40, size=lambda times: np.where(times >= times[-1] - 5 * DAY, 2e-3, 1e-3))
    result = history.forecast(method=method, params={"window": 100, "time_of_day": False})
    assert result["volatility_per_bar"] == pytest.approx(2e-3 * PER_HOUR, rel=0.2)
    assert result["params_used"]["window"] == 100


@pytest.mark.parametrize("method", ["parkinson", "rolling_std", "yang_zhang"])
def test_default_windows_shrink_with_the_history_but_requested_ones_do_not(method):
    history = PriceHistory(60)
    assert history.forecast("D1", method=method)["params_used"]["window"] == 59
    refused = history.forecast("D1", method=method, params={"window": 100})
    assert refused["error_code"] == "insufficient_history"
    assert refused["details"]["required_minimum_returns"] == 100
    assert refused["details"]["returns_used"] == 59
    assert PriceHistory(15).forecast("D1", method=method)["details"]["required_minimum_returns"] == 20


def test_ewma_does_not_understate_the_volatility_of_short_histories():
    history = PriceHistory(6)
    result = history.forecast(method="ewma", params={"lambda_": 0.99})
    assert result["volatility_per_bar"] == pytest.approx(1e-3 * PER_HOUR, rel=0.15)


def test_ewma_halflife_replaces_the_decay():
    used = PriceHistory(30).forecast(method="ewma", params={"halflife": 30})["params_used"]
    assert used["lambda_"] == pytest.approx(0.5 ** (1 / 30))
    assert (used["halflife"], used["lambda_source"]) == (30, "halflife")


def test_range_methods_include_opening_gaps():
    history = PriceHistory(100)
    jumps = np.repeat(np.random.default_rng(8).normal(0, 0.05, 100), 288)
    history.frame.loc[:, "open":] = history.frame.loc[:, "open":].mul(np.exp(jumps), axis=0)
    closes = history.forecast("D1", method="rolling_std")["volatility_per_bar"]
    for method in ("parkinson", "gk", "rs", "yang_zhang"):
        assert history.forecast("D1", method=method)["volatility_per_bar"] == pytest.approx(closes, rel=0.15)


def test_annual_volatility_uses_the_market_calendar():
    for symbol, per_year, basis in (
        ("BTCUSD", 8_760, "365_calendar_days_24h"), ("PEPEUSD", 8_760, "365_calendar_days_24h"),
        ("EURUSD", 6_240, "260_fx_weekdays_24h"),
    ):
        result = PriceHistory(100, weekends=symbol != "EURUSD").forecast(horizon=4, symbol=symbol)
        assert (result["bars_per_year"], result["annualization_basis"]) == (per_year, basis)
        assert result["volatility_annualized"] == pytest.approx(1e-3 * PER_HOUR * math.sqrt(per_year), rel=0.2)
        assert result["volatility_horizon_annualized"] == pytest.approx(result["volatility_per_bar"] * math.sqrt(per_year))


def test_compact_answers_keep_enough_digits_for_one_minute_bars():
    # Rounding to six decimals left one or two digits of a one-minute forex volatility.
    history = PriceHistory(10, seconds=60, size=1.23456e-5)
    full = history.forecast("M1", symbol="EURUSD", detail="full")
    compact = history.forecast("M1", symbol="EURUSD", detail="compact")
    assert compact["volatility_per_bar"] == pytest.approx(full["volatility_per_bar"], rel=1e-5)
    assert compact["volatility_per_bar"] == float(f"{full['volatility_per_bar']:.6g}")
    assert not {"params_used", "input_evidence", "volatility_horizon_annualized"} & set(compact)
