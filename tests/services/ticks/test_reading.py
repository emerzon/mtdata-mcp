"""Which ticks a request gets, and how much the terminal has to read for them."""

from datetime import datetime, timezone

import numpy as np
import pytest

from mtdata.services.data_service import fetch_tick_frame
from tests.services.wait_event._broker import Broker

DAY = 86_400.0
MARCH_18 = "2026-03-18T12:00:00Z"


def seconds(broker: Broker, answer: dict) -> list[float]:
    """The times of the rows, in seconds after the start of the test."""
    return [
        round(datetime.fromisoformat(row["time"]).timestamp() - broker.start, 3) for row in answer["data"]
    ]


def slow_without_ticks(broker: Broker, wait: float) -> None:
    """Let the terminal search for a while before it says that there are no ticks."""
    for name in ("copy_ticks_range", "copy_ticks_from"):
        read = getattr(broker, name)

        def searching(*args, read=read):
            rows = read(*args)
            broker.wait(0.0 if len(rows) else wait)
            return rows

        setattr(broker, name, searching)


def rows_read(broker: Broker) -> list[int]:
    """Note how many ticks each answer of the terminal has."""
    sizes: list[int] = []
    for name in ("copy_ticks_range", "copy_ticks_from"):
        read = getattr(broker, name)

        def noted(*args, read=read):
            rows = read(*args)
            sizes.append(len(rows))
            return rows

        setattr(broker, name, noted)
    return sizes


@pytest.mark.parametrize("request_", [
    {"end": "2023-03-18"}, {"start": "2023-03-01", "end": "2023-03-18"},
    {"start": "2023-03-01", "end": "2023-03-18", "selection": "first_n"},
])
def test_a_time_without_ticks_costs_one_search(broker, request_):
    """The terminal searches for many seconds where the broker has none, and answers no other program meanwhile."""
    broker.path("EURUSD", {0: 1.1})
    slow_without_ticks(broker, 10.0)

    answer = broker.ticks(**request_)

    assert (answer["data"], answer["empty_reason"]) == ([], "no_ticks_in_range")
    assert "may not keep them that far back" in answer["note"]
    assert broker.reads["copy_ticks_range"] + broker.reads["copy_ticks_from"] == 1
    assert broker.passed <= 10.0


def test_a_search_ends_after_some_seconds(broker):
    broker.path("EURUSD", {0: 1.1})
    slow_without_ticks(broker, 1.5)

    broker.ticks(end="2023-03-18")

    assert 8.0 <= broker.passed <= 10.0


def test_a_page_is_told_to_be_incomplete_if_the_search_gave_up(broker):
    broker.path("EURUSD", {0: 1.1}, first=-200)
    slow_without_ticks(broker, 5.0)

    answer = broker.ticks(start="2026-03-10", end="now", limit=1_000)

    assert (len(answer["data"]), answer["pagination"]["has_more"]) == (201, True)


@pytest.mark.parametrize("request_, reads", [({}, "copy_ticks_range"), ({"start": "2026-03-18"}, "copy_ticks_from")])
def test_a_terminal_that_fails_is_asked_three_times(broker, request_, reads):
    """Two loops repeated each other: nine requests."""
    broker.path("EURUSD", {0: 1.1})
    broker.fail(reads, 1_000)

    answer = broker.ticks(**request_)

    assert answer["error_code"] == "data_fetch_ticks_provider_failure"
    assert broker.passed == pytest.approx(0.6)


def test_a_part_that_cannot_be_read_makes_no_shorter_page(broker):
    broker.tape("EURUSD", np.arange(-3_600.0, 1.0), 1.1)
    read, asked = broker.copy_ticks_range, []
    broker.copy_ticks_range = lambda *args: asked.append(1) or (read(*args) if len(asked) == 1 else None)

    answer = broker.ticks(limit=500)

    assert answer["error_code"] == "data_fetch_ticks_provider_failure" and "data" not in answer


def test_a_failure_that_passes_is_not_told(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.fail("copy_ticks_range", 2)
    assert len(broker.ticks(limit=3)["data"]) == 3


def test_the_newest_ticks_are_not_cut_out_of_a_whole_day(broker):
    """For 20 ticks of BTCUSD, two million were copied out of the terminal."""
    broker.tape("EURUSD", np.arange(-DAY, 1, 0.5), 1.1)
    sizes = rows_read(broker)

    answer = broker.ticks(limit=20)

    assert seconds(broker, answer) == [number / 2 for number in range(-19, 1)]
    assert len(sizes) == 1 and sizes[0] <= 125


@pytest.mark.parametrize("limit, most", [(300, 1_300), (5_000, 25_000)])
def test_more_ticks_are_read_from_a_longer_time(broker, limit, most):
    broker.tape("EURUSD", np.arange(-DAY, 1.0), 1.1)
    sizes = rows_read(broker)

    answer = broker.ticks(limit=limit)

    assert seconds(broker, answer) == list(range(1 - limit, 1))
    assert sum(sizes) <= most


@pytest.mark.parametrize("pc_error", [-40.0, -5.0, 0.0, 5.0, 40.0])
@pytest.mark.parametrize("quiet", [0.0, 2 * DAY + 5])
def test_the_newest_ticks_do_not_depend_on_the_pc_clock(monkeypatch, pc_error, quiet):
    """Also if the market has been closed for days: the last quote tells where the newest ticks are."""
    broker = Broker(pc_error=pc_error).install(monkeypatch)
    broker.tape("EURUSD", np.arange(-3 * DAY - quiet, 60.0 if not quiet else -quiet, 10.0), 1.1)
    broker.tape("BTCUSD", np.arange(-60.0, 60.0), 60_000.0)

    answer = broker.ticks(limit=3)

    assert seconds(broker, answer) == ([-20.0, -10.0, 0.0] if not quiet else [-quiet - 30, -quiet - 20, -quiet - 10])
    assert broker.reads["copy_ticks_range"] <= 2  # The clock can need the last second of BTCUSD.


@pytest.mark.parametrize("request_, expected", [
    ({}, [-20, -10, 0]), ({"start": "10 minutes ago"}, [-600, -590, -580]),
    ({"start": "10 minutes ago", "selection": "last_n"}, [-20, -10, 0]),
])
@pytest.mark.parametrize("age", [0.0, 30.0, 3_600.0, 6 * DAY])
def test_an_old_quote_hides_no_newer_ticks(broker, request_, expected, age):
    """MetaTrader can go on to show the last quote that it got before a symbol was hidden."""
    broker.tape("EURUSD", np.arange(-7 * DAY, 60.0, 10.0), 1.1)
    broker.tape("BTCUSD", np.arange(-60.0, 60.0), 60_000.0)
    read = broker.symbol_info_tick

    def quote(name):
        now, broker.now = broker.now, broker.now - (age if name == "EURUSD" else 0.0)
        try:
            return read(name)
        finally:
            broker.now = now

    broker.symbol_info_tick = quote

    assert seconds(broker, broker.ticks(**request_, limit=3)) == expected
    assert broker.reads["copy_ticks_range"] + broker.reads["copy_ticks_from"] <= 2


def test_a_terminal_that_is_still_loading_is_asked_again(broker):
    broker.path("EURUSD", {0: 1.1})
    read, answers = broker.copy_ticks_range, iter([0, 0])
    broker.copy_ticks_range = lambda *args: read(*args)[:next(answers, None)]

    assert len(broker.ticks(limit=3)["data"]) == 3
    assert broker.passed == pytest.approx(0.6)


@pytest.mark.parametrize("days", [1, 60, 400])
def test_a_start_alone_gives_the_first_ticks_from_there_on(broker, days):
    """A start of more than 30 days ago was moved, so that the answer began in another month."""
    broker.tape("EURUSD", np.arange(-500 * DAY, 1.0, 3_600.0) + 0.123, 1.1)
    start = datetime.fromtimestamp(broker.start - days * DAY, timezone.utc)

    answer = broker.ticks(start=start.isoformat(), limit=3)

    assert seconds(broker, answer) == [pytest.approx(-days * DAY + hour * 3_600 + 0.123) for hour in range(3)]
    assert "warnings" not in answer and "effective_start" not in answer
    assert broker.reads["copy_ticks_from"] == 1 and not broker.reads["copy_ticks_range"]


def test_the_first_ticks_after_a_pause_are_found_at_once(broker):
    broker.tape("EURUSD", [*np.arange(-90 * DAY, -80 * DAY, 3_600.0), -100.0, -50.0], 1.1)
    answer = broker.ticks(start="2026-01-05", end="now", selection="first_n", limit=5)
    assert seconds(broker, answer) == [-100.0, -50.0]


def test_only_a_month_before_the_end_can_be_searched_backwards(broker):
    """The answer claimed that the search had stopped before the start, although the limit was reached long before."""
    broker.tape("EURUSD", np.arange(-60 * DAY, 1.0, 3_600.0), 1.1)

    answer = broker.ticks(start="2026-01-20", end=MARCH_18, limit=3)

    assert seconds(broker, answer) == [-7_200.0, -3_600.0, 0.0]
    [warning] = answer["warnings"]
    assert warning["message"] == "Only the 30 days before the end can be read, so back to 2026-02-16T12:00:00.000000Z."


@pytest.mark.parametrize("bounds, expected", [
    ({"end": "2026-03-18T11:59:59.4995Z"}, 0.499), ({"start": "2026-03-18T11:59:59.4985Z"}, 0.499),
    ({"start": "2026-03-18T11:59:59.499Z", "end": "2026-03-18T11:59:59.499Z"}, 0.499),
])
def test_bounds_count_to_the_millisecond(broker, bounds, expected):
    """MetaTrader takes whole seconds only."""
    broker.tape("EURUSD", [-0.503, -0.502, -0.501, -0.5, -0.499], [1.1, 1.2, 1.3, 1.4, 1.5])
    answer = broker.ticks(**bounds, limit=1)
    assert [row["time"] for row in answer["data"]] == [f"2026-03-18T11:59:59.{round(expected * 1000)}Z"]


@pytest.mark.parametrize("bounds, count", [
    ({"end": "9999-12-31"}, 5), ({"start": "0001-01-01", "end": "9999-12-31"}, 5), ({"start": "0001-01-01"}, 5),
    ({"end": "0001-01-01"}, 0), ({"start": "1969-12-31", "end": "1970-01-02"}, 0),
    ({"start": "today"}, 5), ({"start": "yesterday", "end": "yesterday"}, 0), ({"start": "March 2026"}, 5),
])
def test_any_date_can_be_asked_for(broker, bounds, count):
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)
    answer = broker.ticks(**bounds, limit=5)
    assert len(answer["data"]) == count


@pytest.mark.parametrize("request_, anchor, scope", [
    ({}, "latest", "latest_sample"), ({"start": "2026-03-18"}, "start", "historical_sample"),
    ({"start": "2026-03-18", "end": "now"}, "end", "historical_sample"), ({"end": "now"}, "end", "historical_sample"),
    ({"start": "2026-03-18", "selection": "last_n"}, "end", "historical_sample"),
])
def test_the_full_answer_says_what_was_read(broker, request_, anchor, scope):
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)
    full = broker.ticks(**request_, limit=3, detail="full")
    assert full["meta"]["request"]["query_applied"]["limit_anchor"] == anchor
    assert full["last_quote"]["quote_scope"] == scope
    answer = broker.ticks(**request_, limit=3)
    assert seconds(broker, answer) == ([-100.0, -99.0, -98.0] if anchor == "start" else [-2.0, -1.0, 0.0])


def test_equal_trades_are_kept_for_analyses_and_repeated_quotes_are_not(broker):
    broker.tape("EURUSD", [-9.0, -9.0, *[-5.0] * 10, -1.0], 1.1, volume=100, flags=[6, 6, *[24] * 10, 6])

    ticks, truncated = fetch_tick_frame("EURUSD", *(
        datetime.fromtimestamp(broker.start + second, timezone.utc) for second in (-60, 0)
    ), 1_000)

    assert (len(ticks), ticks.loc[ticks["flags"] == 24, "volume"].sum(), truncated) == (12, 1_000, False)
    assert len(broker.ticks(limit=20)["data"]) == 13  # This tool shows what MetaTrader has recorded.


def test_the_first_ticks_need_a_start(broker):
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)
    assert broker.ticks(end="now", selection="first_n")["error_code"] == "selection_unsupported_for_end_only"
    assert seconds(broker, broker.ticks(selection="first_n", limit=2)) == [-1.0, 0.0]
