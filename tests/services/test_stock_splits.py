"""Brokers leave the jumps of stock splits in their history. The loader of all analyses takes them out."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from mtdata.services.data_service import fetch_history_frame, history_with_warmup
from mtdata.utils.ohlcv import undo_splits
from tests._terminal import DAY, HOUR, Terminal, utc

H1, D1 = 16385, 16408


@pytest.fixture
def market(monkeypatch):
    """A stock, and other symbols, whose price falls at the open of 16 November to a part of what it was."""

    def market(name, path, falls_to, timeframe=D1):
        terminal = Terminal("2026-12-22 15:30").add("EURUSD").add(name, path=path, price=100.0)
        hours = np.arange(utc("2026-09-01 00:00"), utc("2026-12-23 00:00"), HOUR)
        new_york = (hours - 5 * HOUR) % DAY / HOUR
        weekday = (hours // DAY + 3) % 7
        terminal.add_bars(name, timeframe, list(hours[(weekday < 5) & (new_york >= 9.5) & (new_york < 16)]))
        rows = terminal.bars[name, timeframe]
        before = rows["time"] < utc("2026-11-16 00:00")
        for column in ("open", "high", "low", "close"):
            rows[column][before] /= falls_to
        rows["real_volume"] = 1_000
        return terminal.install(monkeypatch, server_tz="America/New_York+7")

    return market


def _largest_gap(frame) -> float:
    return float(np.abs(np.log(frame["open"].to_numpy()[1:] / frame["close"].to_numpy()[:-1])).max())


@pytest.mark.parametrize(("timeframe", "code"), [("D1", D1), ("H1", H1)])
@pytest.mark.parametrize(("falls_to", "change", "size"), [(1 / 5.05, "divided", 5), (0.33, "divided", 3), (10.1, "multiplied", 10)])
def test_prices_before_a_split_are_put_on_the_level_of_those_after_it(market, timeframe, code, falls_to, change, size):
    """VaR of TSLA once counted the split of 2020 as a loss of 80% in a day."""
    market("TSLA.NAS", "Stock CFD's\\US", falls_to, code)
    frame = fetch_history_frame("TSLA.NAS", timeframe, 60 if code == D1 else 300)
    assert _largest_gap(frame) < 0.03
    assert frame["close"].iloc[-1] == pytest.approx(100, rel=0.001)
    note, = frame.attrs["warnings"]
    assert note.startswith("On 2026-11-16, the price ") and f"Older prices are {change} by {size} here." in note
    assert note.endswith(f"If there was no split, that hides a real {'fall' if falls_to < 1 else 'rise'}.")
    shares = frame["real_volume"].iloc[[0, -1]].tolist()
    assert shares == [pytest.approx(5_000 if size == 5 else 3_000 if size == 3 else 100), 1_000]


@pytest.mark.parametrize(("falls_to", "warned"), [(0.5, True), (0.667, True), (2.0, True), (0.6, False), (0.27, False), (0.9, False)])
def test_other_jumps_stay_as_they_are(market, falls_to, warned):
    """Stocks do lose half of their value on bad news, so that is only named."""
    market("TSLA.NAS", "Stocks", falls_to)
    frame = fetch_history_frame("TSLA.NAS", "D1", 60)
    assert _largest_gap(frame) == pytest.approx(abs(np.log(falls_to)), rel=0.02)
    assert any("If that was a stock split" in note for note in frame.attrs["warnings"]) is warned


@pytest.mark.parametrize(("name", "path"), [("LUNAUSD", "Crypto"), ("US500", "Indices"), ("GBPUSD", "Forex")])
def test_only_stocks_are_split(market, name, path):
    """A coin can really lose 80% of its value."""
    market(name, path, 0.2)
    frame = fetch_history_frame(name, "D1", 60)
    assert _largest_gap(frame) > 1.5
    assert frame.attrs["warnings"] == []


def test_a_jump_inside_a_session_is_no_split():
    times = utc("2026-11-16 14:00") + HOUR * np.arange(7.0)
    closes = np.array([100.0, 100, 100, 20, 20, 20, 20])
    bars = pd.DataFrame({"time": times, "open": closes, "high": closes, "low": closes, "close": closes})
    same, factor, notes = undo_splits(bars)
    assert (same is bars, factor, notes) == (True, 1.0, [])


@pytest.mark.parametrize("start", ["2026-10-20", "2026-11-16", "2026-11-20"])
def test_a_period_and_the_bars_before_it_have_the_same_level(market, start):
    """The two parts are loaded one after the other, and the split can lie in either of them or between them."""
    market("TSLA.NAS", "Stocks", 0.2)
    frame, first = history_with_warmup(partial(fetch_history_frame, "TSLA.NAS", "D1"), 1, 30, start=start)
    assert first == 30
    assert _largest_gap(frame) < 0.03
    assert len([note for note in frame.attrs["warnings"] if "divided by 5" in note]) == 1


def test_on_the_day_of_the_split_older_prices_fit_the_quote(market):
    """The daily bar with the jump is not complete yet, and forecasts would have started from five times the price."""
    market("TSLA.NAS", "Stocks", 0.2).now = utc("2026-11-16 15:30")
    frame = fetch_history_frame("TSLA.NAS", "D1", 20)
    assert frame["close"].iloc[-1] == pytest.approx(100, rel=0.001)
    assert frame.attrs["running_bar"].price == pytest.approx(100, rel=0.001)
    assert frame["time"].iloc[-1] < utc("2026-11-15 00:00")
    note, = frame.attrs["warnings"]
    assert note.startswith("On 2026-11-16, ") and "Older prices are divided by 5 here." in note


def test_a_moment_before_the_split_does_not_know_it(market):
    market("TSLA.NAS", "Stocks", 0.2)
    frame = fetch_history_frame("TSLA.NAS", "D1", 20, as_of="2026-11-10")
    assert frame["close"].iloc[-1] == pytest.approx(500, rel=0.001)
    assert frame.attrs["warnings"] == []
