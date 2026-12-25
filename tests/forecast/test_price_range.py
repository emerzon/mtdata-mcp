"""The range around price and return forecasts, built from recent volatility."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as engine
from mtdata.forecast.forecast_registry import ForecastRegistry
from mtdata.forecast.interface import ForecastMethod, ForecastResult
from mtdata.forecast.price_range import FEWEST_BARS, expected_moves, half_width
from mtdata.services.data_service import fetch_history_frame
from mtdata.utils.time import format_epoch_utc
from tests.analytics.strategies._broker import Broker, bars_from

HOUR = 3600
START = 1788220800  # a Tuesday, midnight


def _frame(moves, seconds=HOUR) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(moves))
    return pd.DataFrame({"time": START + np.arange(len(close)) * float(seconds), "close": close})


def _noise(count, size=0.001, seed=3) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, size, count)


def _forecast(frame, method="naive", horizon=4, **settings):
    # Bitcoin trades around the clock, so no bar is skipped.
    return engine.forecast_engine(
        "BTCUSD", "H1", method, horizon, prefetched_df=frame, model_cache="ephemeral",
        **{"ci_alpha": 0.1, **settings},
    )


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.5])
def test_the_price_ends_inside_the_range_as_often_as_promised(alpha):
    rng = np.random.default_rng(8)
    count, bars = 4_000, 12
    # Volatility drifts, as in real markets.
    size = 0.001 * np.exp(np.cumsum(rng.normal(0, 0.02, 600 + bars * count)) % 1)
    moves = size * rng.standard_t(6, len(size)) * np.sqrt(4 / 6)
    price = np.exp(np.cumsum(moves))
    inside = []
    for end in range(600, len(price) - bars, bars * 8):
        times = START + np.arange(end - 600, end) * 86_400.0
        until, _, _ = expected_moves(price[end - 600:end], times, bars, 86_400)
        inside.append(np.abs(np.log(price[end:end + bars] / price[end - 1])) <= half_width(until, np.zeros(bars), alpha))
    assert np.mean(inside) == pytest.approx(1 - alpha, abs=0.04)


@pytest.mark.parametrize("method", ["naive", "drift", "theta", "ses", "fourier_ols", "arima", "ensemble", "mc_gbm"])
def test_every_method_gets_the_same_kind_of_range(method):
    answer = _forecast(_frame(_noise(300)), method)
    lower, price, upper = (np.array(answer[key]) for key in ("lower_price", "forecast_price", "upper_price"))
    assert (answer["ci_status"], answer["ci_alpha"], answer["interval_method"]) == ("available", 0.1, "recent_volatility")
    assert (lower < price).all() and (price < upper).all()
    assert (np.diff(np.log(upper / lower)) > 0).all()
    # Four bars of 0.1% each make 0.2%, and 90% of the prices stay within about 1.6 times that.
    assert np.log(upper / price)[-1] == pytest.approx(0.0032, rel=0.35)


def test_recent_moves_count_most():
    calm, wild = _noise(300), _noise(300)
    wild[-30:] *= 5
    width = [np.ptp([answer["lower_price"][0], answer["upper_price"][0]]) for answer in map(_forecast, map(_frame, (calm, wild)))]
    assert 2.5 < width[1] / width[0] < 5


def test_a_stock_split_does_not_widen_the_range():
    frame = _frame(_noise(300))
    usual = _forecast(frame)
    frame.loc[:270, "close"] *= 4
    split = _forecast(frame)
    assert split["upper_price"][0] - split["lower_price"][0] < 2 * (usual["upper_price"][0] - usual["lower_price"][0])
    # A later start would not help, because the range looks at four weeks of bars all the same.
    assert [text for text in split["warnings"] if "moved by -75" in text and text.endswith("would dominate the result.")]
    assert "far more than usual" not in str(usual.get("warnings"))


def test_the_range_knows_the_quiet_and_busy_hours():
    moves = _noise(24 * 30)
    hour = np.arange(len(moves)) % 24
    moves[(hour >= 8) & (hour < 16)] *= 4
    frame = _frame(moves)
    night = _forecast(frame.iloc[:24 * 29 + 1].reset_index(drop=True), quantity="return", horizon=20)
    width = np.array(night["upper_return"]) - np.array(night["lower_return"])
    assert width[8:14].min() > 2 * width[:6].max()


FIVE_MINUTES, DAY = 300, 24 * HOUR
MONDAY = START - DAY


@pytest.fixture
def ask(monkeypatch):
    """Five weeks of M5 bars that move five times as much from 14:00 to 16:00, and jump over each weekend."""
    opened = MONDAY + np.arange(5 * 7 * 288) * float(FIVE_MINUTES)
    opened = opened[(opened - MONDAY) // DAY % 7 < 5]
    moves = _noise(len(opened), 0.0001) * np.where(opened // HOUR % 24 // 2 == 7, 5, 1)
    moves[np.flatnonzero(np.diff(opened) > FIVE_MINUTES) + 1] = 0.004 * np.array([1, -1, 1, -1])
    bars = bars_from(100 * np.exp(np.cumsum(moves)), step=FIVE_MINUTES).assign(time=opened)
    monkeypatch.setattr(engine, "_fetch_history", partial(fetch_history_frame, gateway=Broker(bars, digits=5)))

    def forecast_from(day, hour, **settings):
        """Forecast from this hour of the last week."""
        now = format_epoch_utc(MONDAY + (28 + day) * DAY + hour * HOUR)
        return engine.forecast_engine("TEST", "M5", "naive", 12, end=now, **{"ci_alpha": 0.1, **settings})

    return forecast_from


def _first_half_width(answer):
    return np.log(answer["upper_price"][0] / answer["forecast_price"][0])


@pytest.mark.parametrize("window, learned", [
    ({}, 1_000), ({"lookback": 50}, 50), ({"start": format_epoch_utc(MONDAY + 32 * DAY)}, 120),
])
def test_the_range_knows_hours_and_weekends_that_the_method_has_not_seen(ask, window, learned):
    friday = ask(4, 10, **window)
    assert friday["diagnostics"]["history_bars_used"] == learned
    assert "week" not in str(friday.get("warnings"))
    # About 1.6 times the usual move of a bar.
    quiet = _first_half_width(friday)
    assert quiet == pytest.approx(1.6 * 0.0001, rel=0.35)
    assert _first_half_width(ask(4, 14, **window)) == pytest.approx(5 * quiet, rel=0.35)
    assert _first_half_width(ask(5, 0, **window)) > 0.004


def test_old_prices_that_the_loader_adjusts_do_not_widen_the_range(ask, monkeypatch):
    """After a stock split, prices before it fit to later ones only if both were loaded together."""
    usual, load = ask(4, 10), engine._fetch_history

    def load_adjusted(*args, **kwargs):
        bars = load(*args, **kwargs)
        return bars.assign(close=bars["close"] * 5) if bars["time"].iloc[-1] < MONDAY + 31 * DAY else bars

    monkeypatch.setattr(engine, "_fetch_history", load_adjusted)
    answer = ask(4, 10)
    assert answer["upper_price"] == usual["upper_price"]
    assert "far more than usual" not in str(answer.get("warnings"))


def test_a_history_of_less_than_a_week_is_named(ask):
    assert ask(-22, 0)["warnings"] == ["With less than a week of history, the range ignores the time of day."]
    assert "warnings" not in ask(-22, 0, target_spec={"column": "tick_volume"}, ci_alpha=None)


def test_a_forecast_far_from_the_last_price_is_less_certain():
    moves, bars = np.full(4, 0.002), np.arange(1, 5)
    near, far = half_width(moves, 0 * bars, 0.1), half_width(moves, 0.001 * bars, 0.1)
    assert (far > near).all()
    # However far away the forecast is, the last price stays inside. So this range never confirms a direction.
    for distance in (0.01, 0.05, 1.0):
        assert (half_width(moves, np.full(4, distance), 0.1) > 1.5 * distance).all()


def test_returns_have_a_range_for_each_bar_and_for_the_price():
    frame = _frame(_noise(300))
    answer, prices = _forecast(frame, quantity="return"), _forecast(frame)
    width = np.array(answer["upper_return"]) - np.array(answer["lower_return"])
    # Every bar has its own range, which depends on the hour but does not grow.
    np.testing.assert_allclose(width, width[0], rtol=0.25)
    np.testing.assert_allclose(answer["forecast_price"], prices["forecast_price"], rtol=0.01)
    assert answer["lower_price"][-1] < frame["close"].iloc[-1] < answer["upper_price"][-1]
    assert np.log(answer["upper_price"][-1] / answer["forecast_price"][-1]) == pytest.approx(2 * width[0] / 2, rel=0.2)
    assert answer["interval_method"] == "recent_volatility"


@pytest.mark.parametrize("quantity", ["price", "return"])
@pytest.mark.parametrize("method, params", [("analog", {}), ("hmm_mc", {}), ("mc_gbm", {"sigma": 0.01})])
def test_methods_made_for_their_spread_keep_it(method, params, quantity):
    frame = _frame(_noise(600))
    answer = _forecast(frame, method, params=params, quantity=quantity)
    assert answer["interval_method"] == "method"
    own = ForecastRegistry.get(method).forecast(
        frame["close"] if quantity == "price" else np.log(frame["close"]).diff().dropna(), 4, 24, params,
        quantity=quantity, ci_alpha=0.1,
    )
    np.testing.assert_allclose(answer[f"upper_{quantity}"], own.ci_values[1])
    assert answer["lower_price"][-1] < answer["forecast_price"][-1] < answer["upper_price"][-1]


def test_an_assumed_volatility_gives_the_same_prices_from_returns_and_from_prices():
    frame = _frame(_noise(300))
    price, change = (_forecast(frame, "mc_gbm", params={"sigma": 0.01}, quantity=name) for name in ("price", "return"))
    np.testing.assert_allclose(change["upper_price"], price["upper_price"])
    np.testing.assert_allclose(change["lower_price"], price["lower_price"])


def test_too_few_paths_for_a_range_are_reported_and_replaced():
    answer = _forecast(_frame(_noise(600)), "hmm_mc", params={"n_sims": 10})
    assert answer["interval_method"] == "recent_volatility"
    assert answer["warnings"] == ["A 90% range needs at least 20 paths; there are 10. Recent volatility is used instead."]


@pytest.mark.parametrize("frame, reason", [
    (_frame(_noise(FEWEST_BARS - 1)), "A range needs at least 20 bars of history; there are 19."),
    (_frame(np.zeros(50)), "The price did not move in the last 50 bars, so its usual moves are unknown."),
])
def test_a_missing_range_is_explained(frame, reason):
    answer = _forecast(frame)
    assert (answer["ci_status"], answer["ci_available"]) == ("unavailable", False)
    assert reason in answer["warnings"]
    assert "lower_price" not in answer and "interval_method" not in answer


def test_no_range_without_a_request():
    answer = _forecast(_frame(_noise(100)), ci_alpha=None)
    assert not {"ci_status", "lower_price", "interval_method"} & set(answer)


class _Recorder(ForecastMethod):
    name, asked = "recorder", None

    def forecast(self, series, horizon, seasonality, params, exog_future=None, *, ci_alpha=None, **kwargs):
        type(self).asked = ci_alpha
        point = np.full(horizon, float(series.iloc[-1]))
        return ForecastResult(point, ci_values=(point - 1, point + 1))


def test_a_method_estimates_a_range_only_if_it_is_used(monkeypatch):
    monkeypatch.setitem(ForecastRegistry._methods, "naive", _Recorder)
    frame = _frame(_noise(100))
    assert _forecast(frame)["interval_method"] == "recent_volatility"
    assert _Recorder.asked is None
    # Nothing is known about the volatility of volume and other custom targets.
    answer = _forecast(frame, target_spec={"base": "close", "transform": "log"})
    assert _Recorder.asked == 0.1
    assert answer["interval_method"] == "method"
    np.testing.assert_allclose(np.array(answer["upper_target"]) - answer["forecast_target"], 1)


def test_a_custom_target_without_a_range_is_explained():
    answer = _forecast(_frame(_noise(100)), target_spec={"base": "close", "transform": "log"})
    assert answer["ci_status"] == "unavailable"
    assert "'naive' has no range for this target" in answer["warnings"][0]
    assert "supports_ci=true" in answer["warnings"][0]


def _after_a_rise() -> pd.DataFrame:
    """The price has just risen by 2%, so a smoothed one lags behind."""
    moves = _noise(600)
    moves[-10:] = 0.002
    return _frame(moves)


@pytest.mark.parametrize("quantity", ["price", "return"])
@pytest.mark.parametrize("keep_original", [True, False])
def test_a_smoothed_forecast_starts_at_the_real_price(quantity, keep_original):
    frame = _after_a_rise()
    denoise = {"method": "ema", "params": {"span": 30}, "keep_original": keep_original}
    plain, smoothed = (_forecast(frame, "ensemble", quantity=quantity, denoise=spec) for spec in (None, denoise))
    last = frame["close"].iloc[-1]
    assert smoothed["last_price"] == last
    # The trend that a smoothed series shows goes on, but nothing jumps back to the filter line.
    assert last * 0.999 < smoothed["forecast_price"][0] < last * 1.003
    members = np.array([path[0] for path in smoothed["ensemble"]["components"].values()])
    assert members.mean() == pytest.approx(smoothed[f"forecast_{quantity}"][0], rel=1e-4)
    # The filter makes the forecast no surer: the range comes from the real prices.
    width, usual = (np.log(np.array(answer["upper_price"]) / answer["lower_price"]) for answer in (smoothed, plain))
    np.testing.assert_allclose(width, usual, rtol=0.2)


@pytest.mark.parametrize("quantity", ["price", "return"])
@pytest.mark.parametrize("method, params, source", [
    ("analog", {}, "recent_volatility"), ("hmm_mc", {}, "recent_volatility"), ("mc_gbm", {"sigma": 0.002}, "method"),
])
def test_a_spread_learned_from_smoothed_prices_is_not_shown_as_a_range(method, params, source, quantity):
    frame = _after_a_rise()
    answer = _forecast(frame, method, params=params, quantity=quantity, denoise={"method": "ema"})
    assert answer["interval_method"] == source
    lower, upper = answer["lower_price"][0], answer["upper_price"][0]
    # Before, analog and hmm_mc gave a range that ended below the last price.
    assert lower < frame["close"].iloc[-1] < upper
    assert np.log(upper / lower) > 2 * 1.5 * 0.001
    replaced = f"The range of {method} would describe smoothed prices. Recent volatility is used instead."
    assert (replaced in answer.get("warnings", ())) == (source == "recent_volatility")
