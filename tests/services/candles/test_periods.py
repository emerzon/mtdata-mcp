"""Candles and ticks of days, weeks and months that are written in different ways or are not over yet."""

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core.data import data_fetch_ticks

from ._market import times

NOW = "2026-12-22T15:30:20Z"


@pytest.mark.parametrize("timeframe", ["H1", "H4", "D1"])
@pytest.mark.parametrize("text", ["Dec 4", "12/04/2026", "2026/12/04", "2026.12.04", "04.12.2026"])
def test_a_day_is_the_same_however_it_is_written(market, timeframe, text):
    market = market()
    market.load("EURUSD", timeframe, 40)

    written = market.ask(timeframe=timeframe, start=text, end=text)

    assert times(written) == times(market.ask(timeframe=timeframe, start="2026-12-04", end="2026-12-04"))
    assert len(times(written)) == {"H1": 22, "H4": 5, "D1": 1}[timeframe]


@pytest.mark.parametrize(("start", "end", "first", "last"), [
    ("thursday", "friday", "2026-12-17T00:00Z", "2026-12-18T21:00Z"),
    ("November 2026", "November 2026", "2026-11-01T22:00Z", "2026-11-30T23:00Z"),
    ("2026", "2026", "2026-11-01T22:00Z", "2026-12-22T14:00Z"),
])
def test_a_period_ends_with_the_last_day_that_it_names(market, start, end, first, last):
    market = market()
    market.load("EURUSD", "H1", 51)
    answer = market.ask(start=start, end=end, limit=2000)
    assert (times(answer)[0], times(answer)[-1]) == (first, last)


def test_a_form_that_sends_the_defaults_of_the_schema_gets_the_whole_period(market):
    """The Tools page fills its form with them. The schema said 20, which is right only without a start."""
    bootstrap_tools()
    fields = mcp._tool_manager.get_tool("data_fetch_candles").parameters["properties"]
    defaults = {name: field["default"] for name, field in fields.items() if "default" in field and name != "json"}
    market = market()
    market.load("EURUSD", "H1", 10)

    assert len(market.ask(**defaults, start="yesterday", end="yesterday")["data"]) == 24
    assert len(market.ask(**defaults)["data"]) == 20


@pytest.mark.parametrize("timeframe", ["H1", "D1"])
@pytest.mark.parametrize("period", [
    ("today", "today"), ("this week", "this week"), ("this month", "this month"), ("2026-12-01", "2026-12-31"),
    ("2026-12-21", "2026-12-23"), ("this week", "2026-12-22T15:45Z"), ("this week", "2026-12-22T16:00Z"), (None, "next year"),
])
def test_a_period_that_is_not_over_is_read_until_now(market, timeframe, period):
    """Only today worked. All others were refused on every day but their last one."""
    market = market()
    market.load("EURUSD", timeframe, 60)
    request = {"timeframe": timeframe, "limit": 500, **({"start": period[0]} if period[0] else {})}

    for extra in ({}, {"include_incomplete": True}):
        until_now = market.ask(**request, end="now", **extra)
        answer = market.ask(**request, end=period[1], **extra)

        assert answer["data"] == until_now["data"]
        assert (times(answer) or [None])[-1] == {
            "H1": "2026-12-22T15:00Z" if extra else "2026-12-22T14:00Z",
            "D1": "2026-12-21T22:00Z" if extra else "2026-12-20T22:00Z" if period[0] != "today" else None,
        }[timeframe]
        for field in ("range_complete", "range_incomplete_reason", "forming_candle_status", "query_end_gap"):
            assert answer.get(field) == until_now.get(field)
        assert answer["query_applied"]["effective_end"] == NOW
        assert answer["query_applied"]["end_clamped_to"] == "now"


def test_the_pages_of_a_period_stay_the_same_when_time_goes_on(market):
    market = market()
    market.load("EURUSD", "H1", 30)
    first = market.ask(start="this week", end="this week", limit=30)
    whole = times(market.ask(start="this week", end="this week", limit=100))
    market.wait(6 * 86_400)

    second = market.ask(start="this week", end="this week", limit=30, cursor=first["pagination"]["next_cursor"])

    assert times(first) + times(second) == whole


@pytest.mark.parametrize("end", ["today", "this month", "2026-12-22T16:00Z", "2099-01-01"])
def test_ticks_of_a_period_that_is_not_over_are_read_until_now(market, end):
    market()
    answer = data_fetch_ticks(symbol="EURUSD", start="2026-12-22T15:30:10Z", end=end, limit=50, json=True)
    assert answer["success"], answer
    assert [row["time"][17:19] for row in answer["data"]] == [str(second) for second in range(10, 21)]
    assert answer["query_applied"]["resolved_end"].startswith("2026-12-22T15:30:20.")


@pytest.mark.parametrize("fetch", ["candles", "ticks"])
def test_a_period_that_has_not_begun_is_an_error(market, fetch):
    market = market()
    market.load("EURUSD", "H1", 10)
    period = {"start": "next month", "end": "next month"}
    answer = market.ask(**period) if fetch == "candles" else data_fetch_ticks(symbol="EURUSD", json=True, **period)
    assert answer["error_code"] == "future_date_range"
    assert "start datetime 2027-01-01" in answer["error"]
