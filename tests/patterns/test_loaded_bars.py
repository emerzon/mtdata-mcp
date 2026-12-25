"""Which bars a request loads and searches, on a made-up terminal behind the shared loader."""

from __future__ import annotations

import pytest

MODES = ("candlestick", "classic", "harmonic", "elliott", "fractal")
SCANNED = (("M30", 30), ("H1", 60), ("H4", 200), ("D1", 900), ("W1", 4500))


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_waits_for_bars_that_the_terminal_is_still_loading(market, mode):
    """Only candlestick mode did. The others called bars fresh although the newest one was missing."""
    market = market("2026-12-22 15:30:20", ("H1", 60))
    market.lag(2, "2026-12-22 14:00")

    assert market.detect(mode=mode, timeframe="H1")["last_bar"] == "2026-12-22T14:00Z"


@pytest.mark.parametrize("mode", MODES)
def test_bars_that_stay_missing_are_named(market, mode):
    market = market("2026-12-22 15:30:20", ("H1", 60))
    market.lag(1000, "2026-12-22 08:00")
    answer = market.detect(mode=mode, timeframe="H1")

    assert answer["last_bar"] == "2026-12-22T07:00Z" and answer["data_stale"] is True
    assert "latest H1 bar opened at 2026-12-22T07:00:00Z" in " ".join(answer["warnings"])


def test_a_scan_loads_every_timeframe_once(market):
    """Every timeframe was once loaded twice, so that two sections could describe different bars."""
    market = market("2026-12-22 15:30:20", *SCANNED)
    market.detect(mode="all")

    assert len(market.reads) == len(SCANNED)


@pytest.mark.parametrize("mode", MODES)
def test_a_start_some_years_back_does_not_load_all_bars_since_then(market, mode):
    """The terminal is shared with programs that trade, and answers nobody while it loads."""
    market = market("2026-12-22 15:30:20", ("H1", 900))
    market.detect(mode=mode, timeframe="H1", start="2024-07-01", lookback=150)

    assert max(rows for _, rows in market.reads) < 500


@pytest.mark.parametrize("mode", MODES)
def test_the_bars_of_another_timeframe_are_refused(market, mode):
    """Daily bars in place of hourly ones were once searched, with a note about their age."""
    market = market("2026-12-22 15:30:20", ("D1", 900))
    market.bars["EURUSD", market.TIMEFRAME_H1] = market.bars["EURUSD", market.TIMEFRAME_D1]
    answer = market.detect(mode=mode, timeframe="H1")

    assert answer["success"] is False
    assert "cadence does not match the requested timeframe" in answer["error"]


@pytest.mark.parametrize("mode", MODES)
def test_removed_rows_are_named_in_every_mode(market, mode):
    """Candlestick mode and the scan of all modes hid what the loader had to say."""
    market = market("2026-12-22 15:30:20", ("H1", 60))
    rows = market.bars["EURUSD", market.TIMEFRAME_H1]
    rows["low"][-40] = rows["high"][-40] * 1.01
    removed = "Removed 1 candle row(s) with inconsistent OHLC ranges."

    assert removed in market.detect(mode=mode, timeframe="H1")["warnings"]
    assert f"H1: {removed}" in market.detect(mode="all", timeframe="H1")["warnings"]


@pytest.mark.parametrize("mode", [*MODES, "all"])
def test_a_weekly_chart_is_not_called_old(market, mode):
    """The last complete week began at least seven days ago, and this was the limit."""
    answer = market("2026-12-22 15:30:20", ("W1", 4500)).detect(mode=mode, timeframe="W1")
    bars, = answer.get("timeframes", [answer])

    assert bars["last_bar"] == "2026-12-12T22:00Z" and answer["data_stale"] is False
    assert "warnings" not in answer


@pytest.mark.parametrize("mode", MODES)
def test_only_closed_bars_are_searched(market, mode):
    market = market("2026-12-22 15:30:20", ("H1", 60))

    assert market.detect(mode=mode, timeframe="H1")["last_bar"] == "2026-12-22T14:00Z"
    for end, last in (("2026-12-15T12:30Z", "2026-12-15T11:00Z"), ("2026-12-15T13:00Z", "2026-12-15T12:00Z")):
        assert market.detect(mode=mode, timeframe="H1", end=end)["last_bar"] == last


@pytest.mark.parametrize("mode", MODES)
def test_an_unknown_symbol_is_an_error(market, mode):
    answer = market("2026-12-22 15:30:20").detect(symbol="NOPE", mode=mode, timeframe="H1")

    assert answer["success"] is False and answer["error_code"] == "symbol_not_found"
