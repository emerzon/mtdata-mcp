"""One small request must not make the terminal load years of minute data."""

import numpy as np
import pytest

import mtdata.services.data_service as data_service
from mtdata.core.data import data_fetch_candles
from mtdata.core.diagnostics import (
    outliers_detect,
    seasonality_detect,
    stationarity_test,
    volatility_term_structure,
)
from mtdata.core.labels import labels_triple_barrier
from mtdata.core.temporal import temporal_analyze
from mtdata.shared.constants import MAX_BARS_PER_READ, MAX_HISTORY_BARS
from mtdata.utils import mt5
from tests._terminal import DAY, RATES, Terminal, _epoch, utc

M1 = 1
NOW = "2026-12-08 13:20"


@pytest.fixture
def terminal(monkeypatch):
    """120 days of minute bars, and a record of how many bars each read could return."""
    terminal = Terminal(NOW).add("BTCUSD", path="Crypto").install(monkeypatch, server_tz="America/New_York+7")
    rows = np.zeros(120 * 1440, RATES)
    rows["time"] = terminal.raw(terminal.now) // 60 * 60 - 60 * np.arange(len(rows))[::-1]
    for field in ("open", "high", "low", "close"):
        rows[field] = 100 + np.sin(np.arange(len(rows)) / 500)
    rows["tick_volume"], rows["spread"] = 100, 2
    terminal.bars["BTCUSD", M1] = rows
    terminal.asked = []
    for name, spans in (("copy_rates_from", False), ("copy_rates_from_pos", False), ("copy_rates_range", True)):
        read = getattr(terminal, name)

        def reading(symbol, timeframe, first, second, read=read, spans=spans):
            bars = (_epoch(second) - _epoch(first)) / 60 if spans else second
            terminal.asked.append(bars)
            return read(symbol, timeframe, first, second)

        monkeypatch.setattr(terminal, name, reading)
    return terminal


@pytest.mark.parametrize("read", [
    lambda adapter, bars: adapter.copy_rates_from("BTCUSD", M1, utc(NOW), bars),
    lambda adapter, bars: adapter.copy_rates_from_pos("BTCUSD", M1, 10, bars - 10),
    lambda adapter, bars: adapter.copy_rates_range("BTCUSD", M1, utc(NOW) - bars * 60, utc(NOW)),
])
def test_the_adapter_refuses_before_it_asks_the_terminal(terminal, read):
    assert len(read(mt5.MT5Adapter(), MAX_BARS_PER_READ)) > 100_000
    asked = len(terminal.asked)
    with pytest.raises(mt5.HistoryRequestTooLargeError, match="loads at most 150,000 at once"):
        read(mt5.MT5Adapter(), MAX_BARS_PER_READ + 1)
    assert len(terminal.asked) == asked


@pytest.mark.parametrize("request_", [
    lambda: data_fetch_candles(symbol="BTCUSD", timeframe="M1", limit=10, indicators="ema(500000)", json=True),
    lambda: stationarity_test(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: outliers_detect(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: temporal_analyze(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: seasonality_detect(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: volatility_term_structure(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: labels_triple_barrier(symbol="BTCUSD", timeframe="M1", lookback=5_000_000, json=True),
    lambda: labels_triple_barrier(symbol="BTCUSD", timeframe="M1", start="2024-01-01", json=True),
    lambda: temporal_analyze(symbol="BTCUSD", timeframe="M1", start="2024-01-01", json=True),
])
def test_tools_say_that_a_request_is_too_large(terminal, request_):
    answer = request_()
    assert answer["error_code"] == "history_request_too_large"
    assert "shorter period" in answer["error"]
    # On the broker's clock a period can be an hour longer.
    assert max(terminal.asked, default=0) <= MAX_BARS_PER_READ + 60


def test_analyses_of_a_long_period_are_refused(terminal):
    with pytest.raises(RuntimeError, match="The period has more than 100,000 bars. mtdata loads at most"):
        data_service.fetch_history_frame("BTCUSD", "M1", 500, start="2024-01-01", end="2026-12-01")
    assert max(terminal.asked) <= MAX_HISTORY_BARS + 2


def test_the_largest_allowed_page_still_works(terminal):
    start = f"{np.datetime64(int(terminal.now - 110 * DAY), 's')}Z"
    answer = data_fetch_candles(symbol="BTCUSD", timeframe="M1", limit=MAX_HISTORY_BARS, start=start, json=True)
    assert len(answer["data"]) == MAX_HISTORY_BARS
    assert max(terminal.asked) <= MAX_BARS_PER_READ + 60
