"""Which bars a volatility forecast is made from."""

import re
from datetime import datetime, timezone
from functools import partial

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import volatility as vol
from mtdata.forecast.volatility_models import recency_weights
from mtdata.services.data_service import fetch_history_frame
from tests.analytics.strategies._broker import Broker

from ._helpers import (
    DAY,
    DIRECT_METHODS,
    GARCH_METHODS,
    GENERAL_METHODS,
    PriceHistory,
    frame_forecast,
    waves,
)


@pytest.mark.parametrize(("timeframe", "bars"), [("M5", 8_064), ("H1", 2_000), ("D1", 2_000)])
def test_default_history_covers_four_weeks_and_enough_bars(timeframe, bars):
    history = PriceHistory(40)
    history.forecast(timeframe)
    assert history.calls[0]["need"] == bars


@pytest.mark.parametrize(("method", "params", "bars"), [
    ("rolling_std", {"window": 3_000}, 3_001), ("garch", {"fit_bars": 2_500}, 2_501), ("ewma", {"lookback": 150}, 150),
])
def test_history_grows_with_the_requested_window(method, params, bars):
    history = PriceHistory(130)
    if method == "garch":
        pytest.importorskip("arch")
    assert history.forecast(method=method, params=params)["success"] is True
    assert history.calls[0]["need"] == bars


def test_an_early_start_changes_nothing_and_loads_no_more(monkeypatch):
    """Only the latest bars are used, so the years before them stay in the terminal."""
    broker = Broker(PriceHistory(200, size=waves).bars("H1").assign(tick_volume=1, spread=0, real_volume=0))
    loaded = []
    monkeypatch.setattr(broker, "_rows", lambda bars: loaded.append(len(bars)) or Broker._rows(bars))
    monkeypatch.setattr(vol, "fetch_history_frame", partial(fetch_history_frame, gateway=broker))
    alone, early, late = (vol.forecast_volatility("TEST", start=start) for start in (None, "2024-01-02", "2024-07-01"))
    for key in ("volatility_horizon", "data_window", "forecast_window", "input_evidence"):
        assert early[key] == alone[key]
    assert max(loaded) <= 2_002
    assert late["data_window"]["start"] == "2024-07-01T00:00Z"


@pytest.mark.parametrize("bound", ["as_of", "end"])
@pytest.mark.parametrize("method", [*DIRECT_METHODS, *GARCH_METHODS, *GENERAL_METHODS, "ensemble"])
def test_no_method_looks_into_the_future(method, bound):
    if method in GARCH_METHODS:
        pytest.importorskip("arch")
    history = PriceHistory(70, size=waves)
    before = history.forecast("H4", 3, method, **{bound: "2024-02-28T10:00Z"})
    later = history.frame["time"] >= pd.Timestamp("2024-02-28T10:00Z").timestamp()
    history.frame.loc[later, ["open", "high", "low", "close"]] *= 7
    after = history.forecast("H4", 3, method, **{bound: "2024-02-28T10:00Z"})
    assert before["success"] is True, before
    assert before["volatility_horizon"] == after["volatility_horizon"]
    assert before["data_as_of"] <= "2024-02-28T10:00Z"


def test_warnings_of_the_loader_reach_the_user():
    result = PriceHistory(30, warnings=["The newest bar is still missing."]).forecast(detail="compact")
    assert "The newest bar is still missing." in result["warnings"]


def test_too_little_history_is_explained():
    result = PriceHistory(1).forecast("H4")  # one day has six bars
    assert result["success"] is True
    assert any("rough estimate" in text for text in result["warnings"])
    result = PriceHistory(1).forecast("D1")
    assert result["error_code"] == "insufficient_history"
    assert (result["observed_bars"], result["minimum_bars"]) == (1, 6)


def test_a_range_without_trading_is_explained():
    result = PriceHistory(30, weekends=False).forecast(start="2024-01-13", end="2024-01-14")
    assert result["error_code"] == "no_data_for_range"
    assert result["requested_range"] == {"start": "2024-01-13", "end": "2024-01-14"}
    assert "timezone" in result["remediation"]


@pytest.mark.parametrize(("start", "end", "error"), [
    ("2099-01-01", None, "start must not be in the future."),
    (None, "2099-01-02", "end must not be in the future."),
    ("2024-01-01", "2099-01-02", "end must not be in the future."),
])
def test_future_ranges_are_refused_before_prices_are_read(start, end, error):
    history = PriceHistory(10)
    result = history.forecast(start=start, end=end)
    assert (result["error_code"], result["error"]) == ("forecast_range_in_future", error)
    assert history.calls == []


@pytest.mark.parametrize(("start", "end", "error"), [
    ("not-a-time", "2024-03-01", "Invalid start time."),
    ("2024-01-01", "not-a-time", "Invalid end time."),
    ("2024-03-02", "2024-03-01", "start must be before or equal to end."),
])
def test_impossible_ranges_are_refused_before_prices_are_read(start, end, error):
    history = PriceHistory(10)
    assert history.forecast(start=start, end=end)["error"] == error
    assert history.calls == []


def test_as_of_excludes_a_range():
    assert "as_of cannot be combined" in PriceHistory(10).forecast(as_of="2024-01-05", start="2024-01-02")["error"]


def test_errors_of_the_loader_are_passed_on(monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("Symbol 'X' was not found in MT5.")

    monkeypatch.setattr(vol, "fetch_history_frame", fail)
    assert vol.forecast_volatility("X")["error"] == "Symbol 'X' was not found in MT5."
    ensemble = vol.forecast_volatility("X", method="ensemble")
    assert ensemble["error"] == "Ensemble failed: Symbol 'X' was not found in MT5."


def test_bars_without_usable_prices_are_left_out():
    frame = PriceHistory(30).bars("H1")
    expected = frame_forecast(frame.drop(index=[100, 200, 300]))
    frame["close"] = frame["close"].astype(object)
    frame.loc[100, "close"] = np.nan
    frame.loc[200, "close"] = 0.0
    frame.loc[300, "close"] = "n/a"
    result = frame_forecast(frame)
    assert result["success"] is True
    assert result["volatility_per_bar"] == expected["volatility_per_bar"]
    assert result["data_window"]["bars_used"] == len(frame) - 3


@pytest.mark.parametrize("method", ["adaptive", "rolling_std", "parkinson", "garch", "theta"])
def test_a_price_that_never_moves_is_an_error_instead_of_zero_risk(method):
    if method == "garch":
        pytest.importorskip("arch")
    result = PriceHistory(30, size=0.0).forecast(method=method)
    assert result["error_code"] == "no_price_movement"
    assert "volatility_per_bar" not in result


@pytest.mark.parametrize("method", ["garch", "theta"])
def test_a_price_that_stopped_moving_is_an_error_for_fitted_models(method):
    if method == "garch":
        pytest.importorskip("arch")
    history = PriceHistory(130, size=lambda times: np.where(times < times[0] + 20 * DAY, 1e-3, 0.0))
    assert history.forecast(method=method)["error_code"] == "no_price_movement"


def test_missing_price_columns_are_named():
    frame = PriceHistory(30).bars("H1").drop(columns=["high", "low"])
    assert frame_forecast(frame)["success"] is True
    assert "no high, low prices" in frame_forecast(frame, method="gk")["error"]


def test_a_missing_bar_does_not_hide_the_move_across_it():
    frame = PriceHistory(4).bars("H1")
    frame.loc[60:, ["open", "high", "low", "close"]] *= 1.02
    complete = frame_forecast(frame)
    without = frame_forecast(frame.drop(index=60))
    assert without["volatility_per_bar"] == pytest.approx(complete["volatility_per_bar"], rel=0.05)
    assert without["data_window"]["returns_used"] == len(frame) - 2


@pytest.mark.parametrize("method", [
    "adaptive", "ewma", "rolling_std", "realized_kernel", "parkinson", "yang_zhang", "har_rv", "garch", "theta",
])
@pytest.mark.parametrize(("timeframe", "bars_ago"), [("D1", 20), ("H1", 100)])
def test_a_stock_split_does_not_count_as_a_real_move(method, timeframe, bars_ago):
    """The day after a split of five for one, the forecast was nine times too high, and still twice after months."""
    if method == "garch":
        pytest.importorskip("arch")
    history = PriceHistory(300, session=(14, 21), weekends=False)
    before = history.forecast(timeframe, 5, method, symbol="TSLA.NAS")
    opened = history.bars(timeframe)["time"]
    split = opened[opened % DAY == opened.iloc[0] % DAY].iloc[-bars_ago // (1 if timeframe == "D1" else 7)]
    history.frame.loc[history.frame["time"] < split, "open":] *= 5
    after = history.forecast(timeframe, 5, method, symbol="TSLA.NAS")
    assert after["volatility_horizon"] < 2 * before["volatility_horizon"]
    (warning,) = after["warnings"]
    size, day = re.search(r"moved by (\S+)% at (\S+)T", warning).groups()
    assert float(size) == pytest.approx(-80, abs=2)
    assert day == f"{datetime.fromtimestamp(split, timezone.utc):%Y-%m-%d}"
    assert "leave it out with a later start or a smaller lookback" in warning
    assert "warnings" not in before


@pytest.mark.parametrize("method", ["adaptive", "har_rv"])
def test_a_stock_split_is_not_expected_again_one_week_later(method):
    """HAR-RV expects of each hour what is usual for it. The split of last week once passed for that."""
    history = PriceHistory(300, session=(14, 21), weekends=False)
    before = history.forecast("H1", 35, method, symbol="TSLA.NAS")
    opened = history.frame["time"]
    split = opened[opened.diff() > 300].iloc[-3]  # the start of the third last session
    history.frame.loc[opened < split, "open":] *= 5
    after = history.forecast("H1", 35, method, symbol="TSLA.NAS")
    assert after["volatility_horizon"] < 1.5 * before["volatility_horizon"]


def test_a_large_move_that_markets_really_make_counts_fully():
    """Seven times the usual size, as after a central bank decision."""
    frame = PriceHistory(400, weekends=False).bars("D1")
    size = np.log(frame["close"]).diff().std()
    frame.loc[frame.index[-5]:, "open":] *= np.exp(7 * size)
    result = frame_forecast(frame, "D1")
    squares = np.log(frame["close"]).diff().dropna().to_numpy() ** 2
    assert result["volatility_per_bar"] == pytest.approx(np.sqrt(recency_weights(len(squares), 1) @ squares), rel=0.02)
    assert "warnings" not in result


def test_an_extreme_move_that_hardly_counts_any_more_is_not_worth_a_warning():
    frame = PriceHistory(400, weekends=False).bars("D1")
    size = np.log(frame["close"]).diff().std()
    frame.loc[frame.index[-200]:, "open":] *= np.exp(15 * size)
    assert "warnings" not in frame_forecast(frame, "D1")


def test_denoised_prices_are_disclosed():
    result = PriceHistory(30).forecast(denoise={"method": "ema", "params": {"span": 5}})
    assert any("understates the real volatility" in text for text in result["warnings"])
    assert result["denoise_application"]["status"] == "applied"
    assert result["volatility_per_bar"] < 0.8 * PriceHistory(30).forecast()["volatility_per_bar"]


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
@pytest.mark.parametrize("method, params", [("adaptive", {}), ("ensemble", {"methods": ["adaptive", "rolling_std"]})])
def test_a_filter_that_looks_ahead_has_the_same_note_as_in_other_forecasts(method, params, detail):
    def ask(**settings):
        denoise = {"method": "savgol", **settings}
        return PriceHistory(30).forecast(method=method, params=params, denoise=denoise, detail=detail)

    assert "its newest values still change when more bars arrive" in ask(causality="zero_phase")["denoise_note"]
    assert "denoise_note" not in ask()


@pytest.mark.parametrize("method", ["adaptive", "har_rv", "gk"])
def test_failed_denoising_is_an_error_instead_of_a_silent_fallback(method, monkeypatch):
    def fail(*_args, **_kwargs):
        raise ValueError("bad filter")

    monkeypatch.setattr(vol, "apply_denoise", fail)
    result = PriceHistory(60).forecast(method=method, denoise={"method": "ema"})
    assert result["error_code"] == "volatility_denoise_failed"
    assert "bad filter" in result["error"]
    assert result["denoise_used"]["method"] == "ema"
    assert result["denoise_application"]["status"] == "not_attested"
