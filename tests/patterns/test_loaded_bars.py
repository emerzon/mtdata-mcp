"""Which bars a request loads and searches, on a made-up terminal behind the shared loader."""

from __future__ import annotations

import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.core._mcp_tools import shape_public_tool_output
from tests._terminal import HOUR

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


def test_a_scan_names_the_timeframe_whose_bars_are_missing(market):
    market = market("2026-12-22 15:30:20", *SCANNED)
    hourly = "EURUSD", market.TIMEFRAME_H1
    market.bars[hourly] = market.bars[hourly][:-40]
    answer = market.detect(mode="all")

    assert answer["data_stale"] is True and answer["stale_warning"].startswith("H1: ")
    assert len(answer["warnings"]) == 1 and answer["warnings"][0].startswith("H1: MT5 has quotes for EURUSD up to ")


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


@pytest.mark.parametrize("symbol", ["US500", "TSLA.NAS", "BTCUSD"])
@pytest.mark.parametrize("mode", ["candlestick", "all"])
@pytest.mark.parametrize("now", ["2026-12-22 19:35:20", "2026-12-22 15:35:20"])
def test_nights_weekends_and_daily_breaks_are_no_missing_bars(market, symbol, mode, now):
    """Every answer about a stock or an index once warned of gaps and called its data degraded. In the first hours of a
    session, the newest H4 bar of a stock is from the day before."""
    answer = market(now, *SCANNED, symbol=symbol).detect(mode=mode)

    assert "warnings" not in answer and answer["data_stale"] is False


def test_on_a_weekend_the_answer_names_the_closed_market_and_keeps_its_own_note(market):
    """The note about the weekend once took the place of the one about missing or hidden patterns."""
    market = market("2026-12-19 11:20:00", ("H1", 60))
    raw = market.detect(mode="harmonic", timeframe="H1", config={"pattern_types": ["crab"]})
    answer = shape_public_tool_output(raw, tool_name="patterns_detect", detail="compact")

    assert answer["note"] == "No harmonic patterns in the searched bars."
    assert answer["last_bar"] == "2026-12-18T21:00Z"
    assert [warning["code"] for warning in answer["warnings"]] == ["market_closed"]


@pytest.mark.parametrize("mode, age", [("candlestick", 0), ("fractal", 2)])
def test_a_new_bar_changes_nothing_about_the_earlier_ones(market, mode, age):
    """Candlestick patterns of the newest bar vanished with the next bars and came back later."""
    market = market("2026-12-21 12:00:20", ("H1", 60))

    def found():
        answer = market.detect(mode=mode, timeframe="H1", start="2026-12-17", detail="full", include_completed=True)
        rows = [row for row in answer["patterns"] if row["end_date"] >= answer["first_bar"]]
        facts = ("name", "direction", "end_date", "end_price", "level_price", "confirmation_date")
        return {tuple(row.get(fact) for fact in facts): row["age_bars"] for row in rows}

    known = found()
    for _ in range(24):
        market.wait(HOUR)
        now = found()
        assert known.keys() <= now.keys()
        assert {now[row] for row in now.keys() - known.keys()} <= {age}
        known = now


@pytest.mark.parametrize("mode", MODES)
def test_only_closed_bars_are_searched(market, mode):
    market = market("2026-12-22 15:30:20", ("H1", 60))

    assert market.detect(mode=mode, timeframe="H1")["last_bar"] == "2026-12-22T14:00Z"
    for end, last in (("2026-12-15T12:30Z", "2026-12-15T11:00Z"), ("2026-12-15T13:00Z", "2026-12-15T12:00Z")):
        assert market.detect(mode=mode, timeframe="H1", end=end)["last_bar"] == last


@pytest.mark.parametrize("period", [
    {"start": "2026-11-02"}, {"start": "2026-11-02", "lookback": 5}, {"end": "2026-11-20"}, {"end": "2026-11-20", "start": "2026-11-02"},
])
def test_a_date_on_daily_bars_needs_the_clock_of_the_broker(market, monkeypatch, period):
    """The days of the broker begin at other times. Some of these errors advised to write the date as it was written."""
    market = market("2026-12-22 15:30:20", ("D1", 900))
    monkeypatch.setattr(mt5_config, "server_tz_name", None)
    answer = market.detect(timeframe="D1", **period)

    assert "Set MT5_SERVER_TZ" in answer["error"] and answer["error_code"] == "history_unavailable"
    assert answer["remediation"].startswith("Fix the cause named in the error.")


def test_a_symbol_may_be_written_as_in_the_newspaper(market):
    answer = market("2026-12-22 15:30:20", ("H1", 60)).detect(symbol="EUR/USD")

    assert (answer["symbol"], answer["symbol_input"]) == ("EURUSD", "EUR/USD")


@pytest.mark.parametrize("mode", MODES)
def test_an_unknown_symbol_is_an_error(market, mode):
    answer = market("2026-12-22 15:30:20").detect(symbol="NOPE", mode=mode, timeframe="H1")

    assert answer["success"] is False and answer["error_code"] == "symbol_not_found"
