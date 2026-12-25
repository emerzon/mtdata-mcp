"""Requests that end now: they wait for bars that the terminal is still loading, and can include the forming bar."""

import numpy as np
import pytest

from mtdata.core.diagnostics import (
    outliers_detect,
    seasonality_detect,
    stationarity_test,
    volatility_term_structure,
)
from mtdata.services.data_service import fetch_history_frame
from tests._terminal import utc

from ._market import codes, texts, times

TODAY = "2026-12-22"


@pytest.mark.parametrize("request_", [
    {"start": TODAY},
    {"start": TODAY, "end": "now"},
    {"start": TODAY, "end": "today"},
    {"start": "today", "end": TODAY},
    {"start": "1 day ago", "end": "now", "selection": "last_n"},
    {"end": "now"},
    {},
])
def test_a_request_until_now_waits_for_the_newest_bars(market, request_):
    """The terminal answers from its own files first and then downloads what is missing."""
    market = market()
    market.load("EURUSD", "H1", 10)
    market.lag(2, "2026-12-22 08:00")

    answer = market.ask(limit=50, **request_)

    assert times(answer)[-1] == "2026-12-22T14:00Z"


def test_bars_that_stay_missing_are_named(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    market.lag(1000, "2026-12-22 08:00")

    answer = market.ask(start=TODAY, end="now", limit=50)

    assert times(answer)[-1] == "2026-12-22T07:00Z"
    assert (answer["range_complete"], answer["range_incomplete_reason"]) == (False, "newest_bars_missing")
    assert "data_stale" in codes(answer)
    assert "latest H1 bar opened at 2026-12-22T07:00:00Z" in texts(answer)


def test_a_closed_market_does_not_make_a_range_stale(market):
    market = market("2026-12-19 12:00")
    market.symbols["EURUSD"].last_quote = market.now - 14 * 3600 - 60
    market.load("EURUSD", "H1", 10)

    answer = market.ask(start="2026-12-18", limit=50)

    assert times(answer)[-1] == "2026-12-18T21:00Z"
    assert codes(answer) == codes(market.ask(limit=22)) == ["market_closed"]
    assert "older than it should be" not in texts(answer)


def test_a_stock_that_stops_before_the_exchange_does_is_closed_and_not_stale(market):
    """Its last bar ended exactly at the limit of five minutes, so half of all answers called the candles old."""
    market = market("2026-12-22 12:00")
    bars = market.load("TSLA.NAS", "M5", 10)
    ends_early = bars["time"] % 86_400 < 23 * 3600 - 300  # 16:00 in New York is 23:00 at the broker.
    market.bars["TSLA.NAS", 5] = bars[ends_early]
    market.symbols["TSLA.NAS"].last_quote -= 300
    for _ in range(10):
        answer = market.ask("TSLA.NAS", "M5", start="2026-12-21")
        assert times(answer)[-1] == "2026-12-21T20:50Z"
        assert codes(answer) == ["market_closed"], texts(answer)


def test_a_later_page_does_not_wait_for_bars_after_the_first_page(market):
    market = market()
    market.load("EURUSD", "M1", 3)
    first = market.ask(timeframe="M1", start="2026-12-22T15:00Z", end="now", limit=20)
    market.wait(600)
    asked_at = market.now

    second = market.ask(
        timeframe="M1", start="2026-12-22T15:00Z", end="now", limit=20, cursor=first["pagination"]["next_cursor"],
    )

    assert times(second)[-1] == "2026-12-22T15:29Z"
    assert market.now - asked_at < 0.5


@pytest.mark.parametrize("request_", [
    {"start": "today", "end": "now"}, {"end": "now"}, {"start": "today", "end": "today"}, {"start": "today"}, {},
])
def test_the_forming_bar_is_included_on_request(market, request_):
    market = market()
    market.load("EURUSD", "H1", 10)

    without = market.ask(limit=30, **request_)
    assert times(without)[-1] == "2026-12-22T14:00Z"
    assert without["forming_candle_status"] == "skipped"
    assert "include_incomplete=true" in without["hint"]

    answer = market.ask(limit=30, include_incomplete=True, **request_)
    assert times(answer)[-1] == "2026-12-22T15:00Z"
    assert answer["forming_candle_status"] == "included"
    assert "hint" not in answer


def test_an_end_in_the_past_has_no_forming_bar(market):
    """At 14:30 the bar of 14:00 was forming. Its values at that moment are gone."""
    market = market()
    market.load("EURUSD", "H1", 10)

    answer = market.ask(end="2026-12-22T14:30Z", limit=3, include_incomplete=True)

    assert times(answer)[-1] == "2026-12-22T13:00Z"
    assert answer["forming_candle_status"] == "none"
    assert "cannot be recovered" in texts(answer)
    assert "hint" not in market.ask(end="2026-12-22T14:30Z", limit=3)


@pytest.mark.parametrize(("timeframe", "end", "last"), [
    ("H1", "2026-12-22T15:20Z", "2026-12-22T14:00Z"), ("D1", "2026-12-22T10:00Z", "2026-12-20T22:00Z"),
])
def test_the_bar_that_was_forming_at_a_past_end_is_no_missing_bar(market, timeframe, end, last):
    """It still is forming. The answer advised to include it, and then said that this has no effect."""
    market = market()
    market.load("EURUSD", timeframe, 30)

    answer = market.ask(timeframe=timeframe, start="2026-12-15", end=end, limit=500)

    assert times(answer)[-1] == last
    assert (answer["range_complete"], answer["forming_candle_status"]) == (True, "none")
    assert "hint" not in answer
    included = market.ask(timeframe=timeframe, start="2026-12-15", end=end, limit=500, include_incomplete=True)
    assert included["data"] == answer["data"]


@pytest.mark.parametrize(("now", "later", "start", "last", "said"), [
    ("2026-12-22 15:30:20", 200, "2026-12-22T15:00Z", "2026-12-22T15:29Z", []),
    ("2026-12-22 15:30:20", 3600, "2026-12-22T15:00Z", "2026-12-22T15:29Z", []),
    # On Monday, the market is open again.
    ("2026-12-19 12:00", 2 * 86_400, "2026-12-18T21:30Z", "2026-12-18T21:59Z", ["market_closed"]),
])
def test_later_pages_are_rated_by_the_time_of_the_first_one(market, now, later, start, last, said):
    """The last page said that nothing newer had arrived and that the market was probably closed."""
    market = market(now)
    market.load("EURUSD", "M1", 4)
    period = {"timeframe": "M1", "start": start, "limit": 20}
    first = market.ask(**period)
    market.symbols["EURUSD"].last_quote = None
    market.wait(later)
    asked_at = market.now

    second = market.ask(**period, cursor=first["pagination"]["next_cursor"])

    assert times(second)[-1] == last
    assert codes(second) == said
    assert second.get("range_incomplete_reason") in (None, "forming_bar_excluded")
    assert market.now - asked_at < 0.5


def test_a_page_that_ends_before_the_forming_bar_does_not_advise_to_include_it(market):
    market = market()
    market.load("EURUSD", "H1", 10)

    answer = market.ask(start="today", limit=12)

    assert times(answer)[-1] == "2026-12-22T11:00Z"
    assert answer["forming_candle_status"] == "none"
    assert "hint" not in answer


def test_a_period_that_ends_when_the_forming_bar_opens_is_complete(market):
    market = market("2026-12-22 15:00:30")
    market.load("EURUSD", "H1", 10)

    answer = market.ask(start="today", end="2026-12-22T15:00Z", limit=30)

    assert times(answer)[-1] == "2026-12-22T14:00Z"
    assert answer["range_complete"] is True
    assert answer["forming_candle_status"] == "none"
    assert "hint" not in answer


def test_a_period_with_only_a_forming_bar_is_empty_for_that_reason(market):
    market = market()
    market.load("EURUSD", "D1", 30)

    answer = market.ask(timeframe="D1", start=TODAY, end=TODAY)

    assert answer["data"] == []
    assert answer["empty_reason"] == "forming_bar_excluded"
    assert "include_incomplete=true" in answer["hint"]
    assert len(market.ask(timeframe="D1", start=TODAY, end=TODAY, include_incomplete=True)["data"]) == 1


ANALYSES = [stationarity_test, seasonality_detect, outliers_detect, volatility_term_structure]


@pytest.mark.parametrize("tool", ANALYSES)
def test_an_analysis_until_now_waits_too(market, tool):
    """Otherwise the first volatility after a pause would be that of an earlier day."""
    market = market()
    market.load("EURUSD", "H1", 90)
    market.lag(2, "2026-12-18 08:00")

    answer = tool(symbol="EURUSD", json=True, detail="full")

    assert answer["last_bar_open"] == "2026-12-22T14:00:00Z"
    assert "data_stale" not in codes(answer)


@pytest.mark.parametrize("tool", ANALYSES)
def test_an_analysis_says_that_the_newest_bars_stay_missing(market, tool):
    market = market()
    market.load("EURUSD", "H1", 90)
    market.lag(1000, "2026-12-18 08:00")

    answer = tool(symbol="EURUSD", json=True)

    assert "data_stale" in codes(answer)
    assert "latest H1 bar opened at 2026-12-18T07:00:00Z" in texts(answer)


@pytest.mark.parametrize("tool", [stationarity_test, seasonality_detect])
def test_a_rejected_bar_is_a_gap_in_a_series(market, tool):
    market = market()
    bars = market.load("EURUSD", "H1", 90)
    bars["high"][bars["time"] == market.raw(utc("2026-12-17 10:00"))] = 0
    answer = tool(symbol="EURUSD", json=True)
    assert answer["error_code"] == "invalid_series"
    assert "The bar of 2026-12-17T10:00:00Z has unusable prices" in answer["error"]


def test_a_move_across_a_rejected_bar_counts_as_no_move(market):
    """Otherwise the move of two hours looks like an outlier of one, and raises the volatility."""
    market = market()
    bars = market.load("EURUSD", "H1", 90)
    rejected = np.flatnonzero(bars["time"] == market.raw(utc(f"{TODAY} 11:00")))[0]
    for field in ("open", "high", "low", "close"):
        bars[field][rejected + 1:] *= 1.05
    bars["high"][rejected] = 0
    volatility = volatility_term_structure(symbol="EURUSD", horizons="2,5", annualize=False, json=True)
    assert volatility["unavailable_horizons"] == [5]
    assert volatility["items"][0]["current_volatility"] < 0.01
    outliers = outliers_detect(symbol="EURUSD", score_fields="return", json=True, detail="full")
    assert f"{TODAY}T12:00:00Z" not in [row["time"] for row in outliers["items"]]


@pytest.mark.parametrize("now, request_, opened", [
    ("2026-12-22 15:30:20", {}, "2026-12-22 15:00"),
    ("2026-12-22 15:30:20", {"start": "2026-12-21"}, "2026-12-22 15:00"),
    ("2026-12-22 15:30:20", {"end": "2026-12-22T14:30Z"}, None),
    ("2026-12-22 15:30:20", {"as_of": "2026-12-22T14:30Z"}, None),
    ("2026-12-19 12:00", {}, None),  # a Saturday
])
def test_the_loader_knows_the_price_of_the_bar_that_still_runs(market, now, request_, opened):
    market = market(now)
    rows = market.load("EURUSD", "H1", 10)

    frame = fetch_history_frame("EURUSD", "H1", 20, **request_)

    if opened is None:
        assert frame.attrs["running_bar"] is None
    else:
        close = rows["close"][rows["time"] == market.raw(utc(opened))][0]
        assert frame.attrs["running_bar"] == (utc(opened), close)
        assert frame["time"].iloc[-1] == utc(opened) - 3600
