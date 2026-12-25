"""Which missing bars does an answer mention? Weekends, nights and daily pauses are no news."""

import pytest

from tests._terminal import utc

from ._market import CODES, codes, texts, times

DAYS = {"M5": 20, "M15": 25, "H1": 70, "H4": 260, "D1": 700}


def _remove(market, symbol, timeframe, first, last):
    """Take away the bars that opened from one time to another."""
    bars = market.bars[symbol, CODES[timeframe]]
    lost = (bars["time"] >= market.raw(utc(first))) & (bars["time"] <= market.raw(utc(last)))
    market.bars[symbol, CODES[timeframe]] = bars[~lost]


@pytest.mark.parametrize("timeframe", list(DAYS))
@pytest.mark.parametrize("symbol", ["EURUSD", "US500", "TSLA.NAS", "BTCUSD"])
def test_usual_pauses_are_not_mentioned(market, symbol, timeframe):
    """Nearly every answer had a warning about a gap, so nobody could see a real one."""
    market = market()
    market.load(symbol, timeframe, DAYS[timeframe])
    for limit in (2, 20, 100, 300):
        answer = market.ask(symbol, timeframe, limit=limit)
        assert len(answer["data"]) == limit
        assert codes(answer) == [], texts(answer)


@pytest.mark.parametrize(("symbol", "timeframe", "request_"), [
    ("EURUSD", "D1", {"limit": 2}), ("EURUSD", "D1", {"start": "2026-12-18", "end": "2026-12-21"}),
    ("TSLA.NAS", "H1", {"limit": 2, "end": "2026-12-21T15:00Z"}),
])
def test_two_bars_around_a_closure_are_no_coarser_data(market, symbol, timeframe, request_):
    """The distance over a weekend was taken for the wrong timeframe, and the period for incomplete."""
    market = market()
    market.load(symbol, timeframe, 60)
    answer = market.ask(symbol, timeframe, **request_)
    assert len(answer["data"]) == 2
    assert codes(answer) == [] and texts(answer) == ""
    assert answer.get("range_complete", True) is True


@pytest.mark.parametrize("limit", [100, 250, 500])
def test_a_hole_on_an_ordinary_day_is_named(market, limit):
    market = market()
    market.load("EURUSD", "H1", 40)
    _remove(market, "EURUSD", "H1", "2026-12-16 10:00", "2026-12-16 15:00")

    answer = market.ask(limit=limit)

    assert codes(answer) == ["missing_bars"]
    assert texts(answer) == (
        "6 bars are missing from 2026-12-16T10:00Z to 2026-12-16T16:00Z. The usual trading hours do not explain this. "
        "It can be a holiday or a hole in the data."
    )


def test_several_holes_are_counted_and_the_longest_is_named(market):
    market = market()
    market.load("BTCUSD", "H1", 40)
    _remove(market, "BTCUSD", "H1", "2026-12-12 09:00", "2026-12-12 09:00")
    _remove(market, "BTCUSD", "H1", "2026-12-19 02:00", "2026-12-19 10:00")
    assert texts(market.ask("BTCUSD", limit=500)).startswith(
        "10 bars are missing in 2 places. The longest gap is from 2026-12-19T02:00Z to 2026-12-19T11:00Z."
    )


@pytest.mark.parametrize(("bars", "named"), [(1, False), (3, False), (4, True)])
def test_quiet_minutes_are_no_hole(market, bars, named):
    """MT5 makes no bar in a minute without a quote."""
    market = market()
    market.load("BTCUSD", "M1", 2)
    _remove(market, "BTCUSD", "M1", "2026-12-22 11:00", f"2026-12-22 11:0{bars - 1}")
    assert codes(market.ask("BTCUSD", "M1", limit=500)) == ["missing_bars"] * named


@pytest.mark.parametrize("timestamp_format", ["iso_utc", "epoch"])
def test_the_full_answer_lists_every_pause(market, timestamp_format):
    market = market()
    market.load("EURUSD", "H1", 40)
    _remove(market, "EURUSD", "H1", "2026-12-16 10:00", "2026-12-16 15:00")

    answer = market.ask(limit=150, detail="full", timestamp_format=timestamp_format)

    pauses = answer["meta"]["quality"]["session_gaps"]
    assert [(gap["to"], gap["missing_bars_est"], gap["explained_by_trading_hours"]) for gap in pauses] == [
        ("2026-12-16T16:00Z", 6, False), ("2026-12-20T22:00Z", 48, True),
    ]
    after = [row["gap_before"] for row in answer["data"] if "gap_before" in row]
    assert [gap["explained_by_trading_hours"] for gap in after] == [False, True]
    assert answer["meta"]["quality"]["bar_spacing"]["session_gap_count"] == 2


@pytest.mark.usefixtures("before_history")
@pytest.mark.parametrize(("start", "first"), [
    ("2005-01-01", "2026-11-01T22:00Z"), ("2026-10-05T12:00Z", "2026-11-01T22:00Z"),
])
def test_a_history_that_starts_later_is_not_the_whole_period(market, start, first):
    """A statistic since 2005 would rest on the last months, and the answer called itself complete."""
    market = market()
    market.load("EURUSD", "H1", 51)

    answer = market.ask(start=start, end="2026-11-10", limit=500)

    assert times(answer)[0] == first
    assert (answer["range_complete"], answer["range_incomplete_reason"]) == (False, "history_starts_later")
    assert codes(answer) == ["history_starts_later"]
    assert f"MT5 has no bars before {first}. The history of your broker may begin there." in texts(answer)
    assert "duplicate" not in texts(answer)  # The terminal had returned its oldest bar for every part before it.


@pytest.mark.parametrize("limit", [500, 24])
def test_a_period_that_begins_in_a_hole_is_no_late_history(market, limit):
    """After an outage or on a holiday, the answer claimed that MT5 had no older bars at all."""
    market = market()
    market.load("EURUSD", "H1", 40)
    _remove(market, "EURUSD", "H1", "2026-12-16 10:00", "2026-12-16 15:00")

    answer = market.ask(start="2026-12-16T12:00Z", end="2026-12-18", limit=limit)

    assert times(answer)[0] == "2026-12-16T16:00Z"
    assert answer.get("range_incomplete_reason") == (None if limit == 500 else "limit")
    assert codes(answer) == ["missing_bars"]
    assert "4 bars are missing from 2026-12-16T12:00Z to 2026-12-16T16:00Z." in texts(answer)


def test_a_hole_between_two_pages_is_named(market):
    market = market()
    market.load("EURUSD", "H1", 40)
    _remove(market, "EURUSD", "H1", "2026-12-16 10:00", "2026-12-16 15:00")
    period = {"start": "2026-12-16", "end": "2026-12-16", "limit": 10}

    first = market.ask(**period)
    second = market.ask(**period, cursor=first["pagination"]["next_cursor"])

    assert (times(first)[-1], times(second)[0]) == ("2026-12-16T09:00Z", "2026-12-16T16:00Z")
    assert codes(first) == []
    assert codes(second) == ["missing_bars"]
    assert "6 bars are missing from 2026-12-16T10:00Z to 2026-12-16T16:00Z." in texts(second)
    assert second["range_complete"] is True


@pytest.mark.parametrize(("symbol", "timeframe", "start", "end"), [
    ("EURUSD", "H1", "2026-12-19", "2026-12-21"), ("EURUSD", "M5", "2026-12-18T23:10Z", "2026-12-21"),
    ("EURUSD", "H1", "2026-12-15T12:20Z", "2026-12-21"), ("US500", "M15", "2026-12-21T22:00Z", "2026-12-22T14:00Z"),
    ("TSLA.NAS", "M5", "2026-12-14", "2026-12-21"), ("TSLA.NAS", "M5", "2026-12-18T22:00Z", "2026-12-21"),
    ("EURUSD", "D1", "2026-12-19", "2026-12-21"), ("EURUSD", "W1", "2026-12-02", "2026-12-18"),
])
def test_a_start_in_closed_hours_is_no_late_history(market, symbol, timeframe, start, end):
    market = market()
    market.load(symbol, timeframe, 60)
    answer = market.ask(symbol, timeframe, start=start, end=end, limit=5000)
    assert answer["range_complete"] is True
    assert codes(answer) == []


@pytest.mark.usefixtures("before_history")
@pytest.mark.parametrize("selection", ["first_n", "last_n"])
def test_the_page_with_the_first_candle_says_that_the_history_starts_later(market, selection):
    market = market()
    market.load("EURUSD", "H1", 51)
    period = {"start": "2026-10-01", "end": "2026-11-06", "limit": 60, "selection": selection}
    said, answer = [], market.ask(**period)
    while True:
        said.append("history_starts_later" in codes(answer))
        cursor = answer.get("pagination", {}).get("next_cursor")
        if not cursor:
            break
        answer = market.ask(**period, cursor=cursor)
    assert said == ([True, False] if selection == "first_n" else [False, True])
