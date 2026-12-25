"""When a candle ends: on the clock of the broker, also when that clock is changed."""

import pytest

from tests.services.wait_event._broker import Broker


@pytest.mark.parametrize("now, zone, timeframe, closes, on_the_brokers_clock", [
    ("2026-03-13 10:02:10", None, "M5", "2026-03-13T10:05:00Z", "2026-03-13T10:05:00+00:00"),
    ("2026-01-05 22:30:00", "Europe/Moscow", "H4", "2026-01-06T01:00:00Z", "2026-01-06T04:00:00+03:00"),
    # Weeks end on Saturday at midnight.
    ("2026-03-13 10:02:10", None, "W1", "2026-03-15T00:00:00Z", "2026-03-15T00:00:00+00:00"),
    ("2026-03-15 10:02:10", None, "W1", "2026-03-22T00:00:00Z", "2026-03-22T00:00:00+00:00"),
    # In the night of 29 March there is no hour from 3 to 4, and in that of 25 October there are two.
    ("2026-03-29 00:54:00", "Europe/Nicosia", "M15", "2026-03-29T01:00:00Z", "2026-03-29T04:00:00+03:00"),
    ("2026-10-25 00:54:00", "Europe/Nicosia", "M15", "2026-10-25T01:00:00Z", "2026-10-25T03:00:00+02:00"),
    ("2026-03-29 00:30:00", "Europe/Nicosia", "H4", "2026-03-29T01:00:00Z", "2026-03-29T04:00:00+03:00"),
    ("2026-10-25 00:30:00", "Europe/Nicosia", "H4", "2026-10-25T02:00:00Z", "2026-10-25T04:00:00+02:00"),
])
def test_a_candle_ends_on_the_grid_of_the_broker(monkeypatch, now, zone, timeframe, closes, on_the_brokers_clock):
    broker = Broker(now).install(monkeypatch, server_tz=zone)

    answer = broker.ask(None, timeframe=timeframe, detail="full")

    assert (answer["boundary_utc"], answer["boundary_broker_time"]) == (closes, on_the_brokers_clock)
    assert broker.time(broker.passed - 1) == closes


def test_a_fixed_offset_counts_more_than_the_named_zone(monkeypatch):
    broker = Broker("2026-01-06 12:30").install(monkeypatch, server_tz="Europe/Nicosia", offset_minutes=180)
    assert broker.ask(None, timeframe="H1", detail="full")["boundary_broker_time"] == "2026-01-06T16:00:00+03:00"


@pytest.mark.parametrize("now, last_quote, status", [
    ("2026-12-19 12:05", None, "boundary_reached"),  # Saturday, and quotes arrive
    ("2026-12-19 12:05", "2026-12-19 12:04:30", "boundary_reached"),
    ("2026-12-19 12:05", "2026-12-18 21:59:59", "market_closed"),
    ("2026-12-18 22:00:05", "2026-12-18 21:59:59", "market_closed"),  # the last quote before the close
])
def test_a_quote_from_inside_a_closure_shows_that_the_market_is_open(monkeypatch, now, last_quote, status):
    broker = Broker(now).add("TONUSD", path="Other", last_quote=last_quote).install(monkeypatch)
    assert broker.ask("TONUSD", timeframe="H1")["status"] == status


def test_a_clock_wait_goes_by_the_pc_and_asks_no_terminal(monkeypatch):
    broker = Broker("2026-08-29 02:30:00").install(monkeypatch)
    broker.answers = False

    assert broker.ask(None, timeframe="M1")["status"] == "boundary_reached"
    assert (broker.passed, broker.calls) == (61.0, [])
