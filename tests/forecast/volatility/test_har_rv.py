"""HAR-RV: a forecast for longer bars from the realized variance of short ones."""

import math
from datetime import datetime

import numpy as np
import pytest

from mtdata.forecast import volatility as vol
from mtdata.shared.constants import MAX_HISTORY_BARS

from ._helpers import DAY, PriceHistory


@pytest.fixture(scope="module")
def market():
    return PriceHistory(100)


@pytest.mark.parametrize(("timeframe", "short"), [("H1", "M5"), ("D1", "M15"), ("W1", "M15"), ("M5", "M5")])
def test_short_bars_are_chosen_to_fit_the_timeframe(market, timeframe, short):
    market.calls.clear()
    result = market.forecast(timeframe, 2, "har_rv")
    assert result["params_used"]["rv_timeframe"] == short
    assert result["timeframe"] == timeframe
    # The forecast needs the short bars, and the last bar of the requested timeframe.
    assert {call["timeframe"] for call in market.calls} == {short, timeframe}
    seconds = {"M5": 300, "M15": 900, "H1": 3_600, "D1": DAY, "W1": 7 * DAY}
    assert result["params_used"]["short_bars_ahead"] == pytest.approx(2 * seconds[timeframe] / seconds[short], rel=1e-3)


@pytest.fixture(scope="module")
def minutes():
    return PriceHistory(72, seconds=60, size=1e-4)


@pytest.mark.parametrize("method", ["har_rv", "ensemble"])
def test_one_minute_forecasts_stay_below_the_limit_of_bars(minutes, method):
    """Half a year of minutes is more than the terminal should be asked for. The default once was."""
    minutes.calls.clear()
    result = minutes.forecast("M1", 5, method, detail="standard")
    assert result["success"] is True and "warnings" not in result
    assert result["data_window"]["bars_used"] > 90_000 or method == "ensemble"
    assert max(call["need"] for call in minutes.calls) == MAX_HISTORY_BARS


def test_a_history_that_is_too_short_for_the_days_is_disclosed(minutes, market):
    asked = minutes.forecast("M1", 5, "har_rv", params={"days": 100})
    assert asked["params_used"]["rv_timeframe"] == "M1"
    assert asked["warnings"] == [
        "har_rv learned from only 69 of 100 days of M1 bars, because one forecast loads at most 100,000. "
        "A longer rv_timeframe reaches further back.",
    ]
    for days in (180, 3_650):
        assert market.forecast(horizon=2, method="har_rv", params={"days": days})["warnings"] == [
            f"har_rv learned from only 100 of {days} days of M5 bars, because no older ones are available.",
        ]
    assert max(call["need"] for call in market.calls) == MAX_HISTORY_BARS
    # A few missing days make no difference, and those before a start are not missing.
    assert "warnings" not in market.forecast(horizon=2, method="har_rv", params={"days": 105})
    assert "warnings" not in market.forecast(horizon=2, method="har_rv", start="2024-02-01")


@pytest.mark.parametrize("asked", [{}, {"as_of": "2024-09-02T10:00Z"}, {"end": "2024-09-02T10:00Z"}])
def test_a_stock_is_asked_for_the_days_and_not_for_so_many_bars(asked):
    """Half a year of a market that never closes has as many five-minute bars as 2.7 years of a stock."""
    history = PriceHistory(250, session=(14, 21), weekends=False)
    result = history.forecast(horizon=3, method="har_rv", symbol="TSLA.NAS", **asked)
    assert result["success"] is True, result
    longest = history.calls[1]
    assert longest["timeframe"] == "M5"
    newest = datetime.fromisoformat(result["data_window"]["end"])
    assert (newest - datetime.fromisoformat(longest["start"])).days == 180


def test_a_start_and_the_days_both_limit_what_is_loaded(market):
    for start, first in (("2024-03-10", "2024-03-10T00:00:00Z"), ("2024-01-02", "2024-02-29T23:55:00Z")):
        market.calls.clear()
        market.forecast(horizon=2, method="har_rv", start=start, params={"days": 40})
        assert market.calls[1]["start"] == first


def test_answer_describes_the_short_bars_and_the_mix(market):
    result = market.forecast("H1", 6, "har_rv")
    used = result["params_used"]
    assert (used["bars_per_day"], used["short_bars_ahead"]) == (288, 72)
    assert list(used["average_weights"]) == [
        "latest_12_bars", "latest_288_bars", "latest_1440_bars", "latest_6336_bars", "all_bars",
    ]
    assert sum(used["average_weights"].values()) == pytest.approx(1)
    assert min(used["average_weights"].values()) >= 0
    assert result["data_window"]["observed_timeframe"] == "M5"
    assert result["forecast_window"]["timeframe"] == "H1"
    assert result["forecast_window"]["bars"] == 6
    evidence = result["input_evidence"]
    assert evidence["timeframe"] == "M5"
    assert evidence["returns"]["count"] == result["data_window"]["returns_used"]
    assert evidence["transformed_input"]["shape"][1] == 6


def test_days_limit_the_history(market):
    for start in (None, "2024-01-05"):
        result = market.forecast(horizon=2, method="har_rv", start=start, params={"days": 40})
        assert result["data_window"]["returns_used"] == 40 * 288
    # A wild start of the history must not matter once it is older than the window.
    wild = PriceHistory(100, size=lambda times: np.where(times < times[-1] - 41 * DAY, 1e-2, 1e-3))
    found = wild.forecast(horizon=2, method="har_rv", params={"days": 40})["volatility_per_bar"]
    assert found == pytest.approx(1e-3 * math.sqrt(12), rel=0.2)


@pytest.mark.parametrize(("short", "spans"), [("M5", (12, 84, 420, 1_848)), ("M15", (4, 28, 140, 616)), ("H1", (3, 7, 35, 154))])
def test_the_last_hour_of_a_stock_is_an_hour(short, spans):
    """It was a 24th of the bars of a day, which are 15 minutes of a stock."""
    history = PriceHistory(140, session=(14, 21), weekends=False)
    used = history.forecast(horizon=3, method="har_rv", symbol="TSLA.NAS", params={"rv_timeframe": short})["params_used"]
    assert list(used["average_weights"])[:4] == [f"latest_{span}_bars" for span in spans]


def test_a_split_does_not_hide_the_bounce_between_bid_and_ask():
    """HAR-RV compares moves over an hour with those of short bars. One extreme move once made both look alike."""
    history = PriceHistory(100)
    history.frame.loc[::2, "close"] *= 1.002
    before = history.forecast(horizon=2, method="har_rv")
    history.frame.loc[:20_000, "open":] *= 5
    after = history.forecast(horizon=2, method="har_rv")
    assert after["volatility_horizon"] == pytest.approx(before["volatility_horizon"], rel=0.1)


def test_a_later_start_shortens_the_history(market):
    result = market.forecast(horizon=2, method="har_rv", start="2024-02-15", params={"days": 90})
    assert result["data_window"]["start"] == "2024-02-15T00:00Z"


def test_bid_ask_bounce_does_not_inflate_the_forecast():
    history = PriceHistory(100)
    noise = np.random.default_rng(9).normal(0, 1e-3, len(history.frame))
    history.frame["close"] *= np.exp(noise)
    # Five-minute returns have three times the variance of the real moves, hourly ones 1.17 times.
    found = history.usual_volatility("H1", 1, "har_rv", forecasts=6)
    assert found == pytest.approx(math.sqrt(14e-6), rel=0.1)


def test_too_few_days_are_explained():
    result = PriceHistory(20).forecast(horizon=2, method="har_rv")
    assert result["error_code"] == "insufficient_history"
    assert result["details"]["returns_used"] < result["details"]["required_minimum_returns"]
    assert "Use more days" in result["remediation"]
    assert result["details"]["parameter"] == "days"
    assert result["data_window"]["observed_timeframe"] == "M5"
    assert not {"forecast_window", "last_bar_open", "last_observation_close_time"} & set(result)
    compact = PriceHistory(20).forecast(horizon=2, method="har_rv", detail="compact")
    assert "input_evidence" not in compact


def test_the_forecast_starts_at_the_next_bar_even_if_the_last_minutes_had_no_trades(market):
    history = PriceHistory(100)
    history.frame = history.frame.iloc[:-5]  # the last hour ends with 25 minutes without a bar
    window = history.forecast(horizon=2, method="har_rv")["forecast_window"]
    assert window == {
        **market.forecast(horizon=2, method="har_rv")["forecast_window"], "input_data_as_of": "2024-04-09T23:30Z",
    }
    assert (window["start"], window["forecast_start_gap_bars"]) == ("2024-04-10T00:00Z", 1.0)


@pytest.mark.parametrize(("timeframe", "opened", "targets"), [
    ("H1", "2024-04-09T23:00", ("2024-04-10T00:00Z", "2024-04-10T02:00Z")),
    ("H4", "2024-04-09T21:00", ("2024-04-10T01:00Z", "2024-04-10T09:00Z")),
])
def test_the_forecast_follows_the_brokers_candle_grid(market, monkeypatch, timeframe, opened, targets):
    # Many brokers start their days at 21:00 or 22:00 UTC, so four-hour bars don't start at midnight.
    epoch = datetime.fromisoformat(opened + "+00:00").timestamp()
    monkeypatch.setattr(vol, "_requested_timeframe_grid_anchor", lambda *_args, **_kwargs: (epoch, None))
    window = market.forecast(timeframe, 3, "har_rv")["forecast_window"]
    assert (window["start"], window["end"]) == targets
    assert window["anchor"] == opened + "Z"
    assert window["alignment_basis"] == "mt5_requested_timeframe_candle_grid"


@pytest.mark.parametrize(("timeframe", "as_of"), [
    ("H1", "2024-05-07T21:00Z"), ("H1", "2024-05-08T16:00Z"), ("H1", "2024-05-10T21:30Z"), ("H4", "2024-05-08T17:00Z"),
])
def test_all_methods_forecast_the_same_bars_of_a_stock(timeframe, as_of):
    """The window of HAR-RV once began while its last bars were still trading, because it did not know the session."""
    history = PriceHistory(140, session=(14, 21), weekends=False)
    windows = [
        history.forecast(timeframe, 3, method, symbol="TSLA.NAS", as_of=as_of)["forecast_window"]
        for method in ("adaptive", "har_rv")
    ]
    for key in ("start", "end", "bars", "calendar_treatment"):
        assert windows[0][key] == windows[1][key]
    assert "observed" in windows[0]["calendar_treatment"]


def test_the_last_bar_of_the_requested_timeframe_is_the_newest_closed_one():
    history = PriceHistory(10)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vol, "fetch_history_frame", history.fetch)
        opened, problem = vol._requested_timeframe_grid_anchor(
            "BTCUSD", vol.TIMEFRAME_MAP["H4"], timeframe="H4", as_of="2024-01-05T10:00Z",
        )
        assert (opened, problem) == (datetime.fromisoformat("2024-01-05T04:00+00:00").timestamp(), None)
        assert vol._requested_timeframe_grid_anchor(
            "BTCUSD", vol.TIMEFRAME_MAP["H4"], timeframe="H4", as_of="2023-01-05",
        ) == (None, "MT5 returned no usable H4 bars.")


def test_missing_bars_of_the_requested_timeframe_are_explained(market, monkeypatch):
    monkeypatch.setattr(vol, "_requested_timeframe_grid_anchor", lambda *_args, **_kwargs: (None, "no H1 bars"))
    result = market.forecast(horizon=2, method="har_rv")
    assert result["error_code"] == "forecast_grid_unavailable"
    assert "no H1 bars" in result["error"]


def test_short_bars_that_end_long_ago_are_not_used(market, monkeypatch):
    late = float(market.frame["time"].iloc[-1]) + 9 * DAY
    monkeypatch.setattr(vol, "_requested_timeframe_grid_anchor", lambda *_args, **_kwargs: (late, None))
    result = market.forecast(horizon=2, method="har_rv")
    assert result["error_code"] == "insufficient_history"
    assert "ends too early" in result["error"]
