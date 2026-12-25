"""Smoothing decides which shapes are found. Every price in the answer is one at which the market traded."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from mtdata.patterns.common import (
    SMOOTHED,
    Swing,
    find_swings,
    ohlc_arrays,
)
from mtdata.utils.swings import _real_turns
from tests._terminal import HOUR
from tests.patterns._bars import bars_through

MODES = ("candlestick", "classic", "harmonic", "elliott", "fractal")
NOW = "2026-12-22 15:30:20"
FILTERS = [
    None, {"method": "ema", "params": {"span": 8}}, "median", {"method": "savgol", "causality": "zero_phase"},
]


@pytest.fixture
def hourly(market):
    return market(NOW, ("H1", 90))


@pytest.mark.parametrize("denoise", FILTERS, ids=str)
@pytest.mark.parametrize("mode", MODES)
def test_every_price_is_one_of_the_real_bar_at_its_date(hourly, mode, denoise):
    """Prices came from the smoothed bars, a third of an average range away from the real ones, and nothing said so."""
    answer = hourly.detect(mode=mode, timeframe="H1", denoise=denoise, detail="full", include_completed=True, lookback=600)
    bars = {row["time"]: row for row in hourly.bars["EURUSD", hourly.TIMEFRAME_H1]}

    def at(date):
        return bars[hourly.raw(datetime.fromisoformat(date).timestamp())]

    assert answer["last_close"] == at(answer["last_bar"])["close"]
    assert answer["patterns"]
    for row in answer["patterns"]:
        if mode == "candlestick":
            assert row["end_price"] == at(row["end_date"])["close"]
        if mode == "fractal":
            assert row["level_price"] == at(row["end_date"])["high" if row["name"] == "resistance" else "low"]
        for point in row.get("points", []):
            assert point["price"] in (at(point["date"])["high"], at(point["date"])["low"])


@pytest.mark.parametrize("mode", ["classic", "harmonic", "elliott", "fractal"])
def test_smoothing_leaves_fewer_shapes(hourly, mode):
    raw, smooth = (
        hourly.detect(mode=mode, timeframe="H1", lookback=600, include_completed=True, denoise=denoise)["n_patterns"]
        for denoise in (None, {"method": "sma", "params": {"window": 15}})
    )

    assert smooth < raw


def test_smoothed_candles_have_other_names(hourly):
    raw, smooth = (
        {(row["name"], row["end_date"]) for row in hourly.detect(denoise=denoise, detail="full")["patterns"]}
        for denoise in (None, "ema")
    )

    assert len(raw & smooth) < len(raw) / 2


def test_a_level_breaks_at_the_first_real_close_beyond_it(hourly):
    answer = hourly.detect(mode="fractal", timeframe="H1", denoise="ema", detail="full", include_completed=True, lookback=600)
    bars = hourly.bars["EURUSD", hourly.TIMEFRAME_H1]
    broken = [row for row in answer["patterns"] if row["breakout_date"]]

    def closed_at(date):
        return hourly.raw(datetime.fromisoformat(date).timestamp()) - HOUR

    assert len(broken) > 20
    for row in broken:
        sign = 1 if row["name"] == "resistance" else -1
        known, broke = closed_at(row["confirmation_date"]), closed_at(row["breakout_date"])
        beyond = sign * (bars["close"] - row["level_price"]) > 0
        assert bars["time"][beyond & (bars["time"] > known)][0] == broke


def test_a_smoothed_swing_is_the_real_extreme_of_its_leg():
    """The filter turns some bars after the price."""
    frame = bars_through([(0, 100.0), (20, 90.0), (50, 120.0), (80, 95.0), (99, 110.0)])
    for name in ("open", "high", "low", "close"):
        frame[name + SMOOTHED] = frame[name].ewm(span=9).mean()
    plain = find_swings(*ohlc_arrays(frame), 0.05)
    lagging = find_swings(*ohlc_arrays(frame, SMOOTHED), 0.05)
    moved = find_swings(*ohlc_arrays(frame), 0.05, ohlc_arrays(frame, SMOOTHED))

    assert [(swing.index, swing.price) for swing in moved] == [(swing.index, swing.price) for swing in plain]
    assert all(late.index > swing.index for late, swing in zip(lagging[:-1], moved))
    assert [swing.confirmed_at for swing in moved] == [swing.confirmed_at for swing in lagging]


def test_two_highs_never_fall_on_the_same_bar():
    """A filter that lags behind sees a second high where the real price still has its first one."""
    kinds = ["high", "low", "high"]
    lagging = [Swing(index, kind, 1.0, index + 1) for index, kind in zip((3, 5, 7), kinds)]
    high = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 1.0, 1.0])
    low = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0])

    assert [(swing.index, swing.kind, swing.price) for swing in _real_turns(lagging, high, low)] == [
        (5, "high", 9.0), (5, "low", 0.5), (7, "high", 5.0),
    ]
    assert len(_real_turns(lagging, high[:6], low[:6])) == 2


@pytest.mark.parametrize("columns", [["close"], "close", "price", ["open", "high"]])
def test_smoothing_some_prices_of_a_bar_is_refused_before_anything_is_loaded(hourly, columns):
    """The guide said so, but the tool searched raw prices and called the smoothing applied or failed."""
    answer = hourly.detect(denoise={"method": "ema", "columns": columns})

    assert (answer["success"], answer["error_code"]) == (False, "invalid_input")
    assert answer["error"].startswith("denoise.columns must be ohlc or left out")
    assert hourly.reads == []


@pytest.mark.parametrize("mode", MODES)
def test_a_filter_that_fails_is_an_error(hourly, monkeypatch, mode):
    """Raw prices once took the place of the smoothed ones."""
    def fail(*_args):
        raise RuntimeError("no result")

    monkeypatch.setattr("mtdata.utils.denoise.api._run_denoise_handler", fail)
    answer = hourly.detect(mode=mode, timeframe="H1", denoise="ema")

    assert answer["success"] is False and "Denoise method 'ema' failed on column 'open': no result" in answer["error"]


def test_the_answer_names_the_filter(hourly):
    causal = hourly.detect(denoise="ema")
    looking_ahead = hourly.detect(denoise={"method": "savgol", "causality": "zero_phase"})

    assert causal["effective_denoise"] == {"method": "ema", "params": {"span": 10, "alpha": None}, "causality": "causal"}
    assert "warnings" not in causal
    assert looking_ahead["warnings"] == [
        "Zero-phase smoothing uses later bars, too, so older patterns can change or disappear with every new bar."
    ]
    assert "effective_denoise" not in hourly.detect(denoise="none")


def test_a_filter_that_changes_nothing_is_named(hourly):
    warnings = hourly.detect(denoise={"method": "ema", "params": {"span": 1}})["warnings"]

    assert len(warnings) == 4 and all("returned output identical to input" in warning for warning in warnings)
