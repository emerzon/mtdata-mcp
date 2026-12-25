"""Indicators and filters see the same bars before a candle, whether or not the request names a start."""

import numpy as np
import pytest

from ._market import codes, texts, times

# The forex week opens on Sunday at 22:00 UTC, the stock on Tuesday at 14:30 UTC. Before that, nothing trades.
SUNDAY = {"symbol": "EURUSD", "start": "2026-12-20T22:00Z", "end": "2026-12-21T02:00Z"}
TUESDAY = {"symbol": "TSLA.NAS", "start": "2026-12-22T14:30Z", "end": "2026-12-22T21:00Z"}


def _new_columns(answer):
    return [name for name in answer["data"][0] if name not in {"time", "open", "high", "low", "close", "tick_volume"}]


@pytest.mark.parametrize("extra", [
    {"indicators": "sma(20)"},
    {"indicators": "rsi(14),ema(20),atr(14)"},
    {"indicators": "sma(200),ichimoku"},
    {"indicators": "ha"},
    {"denoise": {"method": "median", "params": {"window": 21}}},
    {"denoise": {"method": "ema", "params": {"span": 20}}, "indicators": "macd(12,26,9)"},
], ids=str)
@pytest.mark.parametrize("period", [SUNDAY, TUESDAY], ids=["weekend", "night"])
@pytest.mark.parametrize("timeframe", ["M1", "M5", "M15"])
def test_a_start_after_a_closure_changes_no_value(market, timeframe, period, extra):
    market = market("2026-12-22 21:30")
    market.load(period["symbol"], timeframe, {"M1": 12, "M5": 40, "M15": 60}[timeframe])

    answer = market.ask(timeframe=timeframe, limit=1000, **period, **extra)
    without_start = market.ask(
        period["symbol"], timeframe, end=period["end"], limit=len(answer["data"]) + 5, **extra,
    )

    assert times(answer) == times(market.ask(timeframe=timeframe, limit=1000, **period))
    assert answer["range_complete"] is True
    assert "indicator_values_missing" not in codes(answer)
    wanted = {row["time"]: row for row in without_start["data"]}
    one_point = 1.01 * market.symbols[period["symbol"]].point  # An average can lie right between two prices.
    for row in answer["data"]:
        for name in _new_columns(answer):
            assert row[name] == pytest.approx(wanted[row["time"]][name], rel=1e-9, abs=one_point), (row["time"], name)


@pytest.mark.parametrize("request_", [
    {"start": SUNDAY["start"]},
    {"start": SUNDAY["start"], "end": "2026-12-20T23:40Z", "selection": "last_n"},
    {"start": SUNDAY["start"], "selection": "last_n"},
])
def test_a_page_with_a_start_is_full(market, request_):
    market = market("2026-12-22 21:30")
    market.load("EURUSD", "M5", 40)

    answer = market.ask(timeframe="M5", limit=20, indicators="sma(20)", **request_)

    assert times(answer) == times(market.ask(timeframe="M5", limit=20, **request_))
    assert len(answer["data"]) == 20
    assert all(row["sma_20"] is not None for row in answer["data"])


@pytest.mark.parametrize("request_", [{}, {"start": "2026-12-01"}, {"end": "2026-12-22T14:00Z"}])
def test_candles_without_a_value_are_kept(market, request_):
    """The history of this symbol is as short as the page."""
    market = market()
    market.load("EURUSD", "H1", 2)

    answer = market.ask(limit=100, indicators="sma(20),rsi(14)", **request_)

    assert times(answer) == times(market.ask(limit=100, **request_))
    assert [row["sma_20"] is None for row in answer["data"]] == [True] * 19 + [False] * (len(answer["data"]) - 19)
    assert "sma_20 on 19" in texts(answer)
    assert "The newest candle has no" not in texts(answer)


def test_an_undefined_newest_value_is_named(market):
    """HiLo changes sides when a close leaves the average high or low. Here none does, so it never takes one."""
    market = market()
    bars = market.load("EURUSD", "H1", 10)
    for field in ("open", "high", "low", "close"):
        bars[field] = 1.07

    answer = market.ask(limit=5, indicators="hilo(3,3)")

    assert len(answer["data"]) == 5
    assert {row["hilo_3_3"] for row in answer["data"]} == {None}
    assert "indicator_values_missing" in codes(answer)
    assert "The newest candle has no hilo_3_3" in texts(answer)


def test_only_one_short_read_goes_back_before_the_start(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    market.ask(start="2026-12-21", limit=20, indicators="sma(20)")
    kinds = [kind for kind, _rows in market.reads]
    assert kinds.count("from") == 1
    assert max(rows for _kind, rows in market.reads) <= 80


@pytest.mark.parametrize("selection", ["first_n", "last_n"])
def test_a_period_without_bars_is_empty_although_bars_come_before_it(market, selection):
    market = market()
    market.load("EURUSD", "H1", 10)
    answer = market.ask(
        start="2026-12-19T01:00Z", end="2026-12-20T20:00Z", selection=selection, indicators="sma(20)",
    )
    assert answer["data"] == []
    assert answer["empty_reason"] == "market_closed_weekend"


@pytest.mark.parametrize("old_bars", [1, 60])
def test_old_bars_with_traded_volume_do_not_decide_for_the_new_ones(market, old_bars):
    """The newest candles used to vanish, or mfi was 0 or 100, as soon as one old bar with traded volume was loaded."""
    market = market()
    bars = market.load("BTCUSD", "D1", 400)
    without = market.ask("BTCUSD", "D1", limit=350, indicators="mfi(14),obv,cmf(20),vwma(20)")
    bars["real_volume"][:old_bars] = 5000

    answer = market.ask("BTCUSD", "D1", limit=350, indicators="mfi(14),obv,cmf(20),vwma(20)")

    assert answer["data"] == without["data"]
    assert answer["indicator_volume_source"] == "tick_volume"
    bars["real_volume"] = 5000
    assert market.ask("BTCUSD", "D1", limit=5, indicators="mfi(14)")["indicator_volume_source"] == "real_volume"
    assert "indicator_volume_source" not in market.ask("BTCUSD", "D1", limit=5, indicators="rsi(14)")


@pytest.mark.parametrize("keep", [True, False])
def test_a_smoothed_volume_does_not_revive_what_has_ended(market, keep):
    """A smoothed traded volume is never zero again, so it seemed to go on, and obv stood still."""
    market = market()
    bars = market.load("BTCUSD", "D1", 400)
    request = {"limit": 350, "indicators": "obv", "denoise": {"method": "ema", "columns": "all", "keep_original": keep}}
    bars["real_volume"][:60] = 5000
    assert market.ask("BTCUSD", "D1", **request)["indicator_volume_source"] == "volume"  # the smoothed tick volume
    bars["real_volume"] = 5000
    assert market.ask("BTCUSD", "D1", **request)["indicator_volume_source"] == "real_volume"


def test_running_totals_say_that_their_level_depends_on_the_request(market):
    """The newest obv was 12479 with limit=5 and -124022 with limit=1000, without a word about it."""
    market = market()
    market.load("BTCUSD", "H1", 120)
    few, many = (market.ask("BTCUSD", limit=limit, indicators="rsi(14),obv") for limit in (5, 1000))

    assert few["data"][-1]["obv"] != many["data"][-1]["obv"]
    assert np.diff([row["obv"] for row in few["data"]]) == pytest.approx(np.diff([row["obv"] for row in many["data"][-5:]]))
    for answer in (few, many):
        assert codes(answer) == ["indicator_running_total"]
        assert texts(answer).startswith("obv: counted from the first bar that was loaded")
    assert codes(market.ask("BTCUSD", limit=5, indicators="rsi(14)")) == []
