"""The end of a pending order that names no time zone: on whose clock it counts, and who has to name one."""

import shlex
from zoneinfo import ZoneInfo

import pytest

from mtdata.bootstrap import settings
from tests.core._terminal import json_answer
from tests.core.cli._program import run
from tests.trading._broker import Broker, codes, messages, modify, place, preview

WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}


@pytest.fixture
def clocks(broker, monkeypatch):
    """Sets the clock of this computer, and CLIENT_TZ. It is 14:00 UTC."""
    def _set(computer="America/Chicago", client=None):
        monkeypatch.setattr(settings, "_detect_local_client_tz", lambda: ZoneInfo(computer))
        monkeypatch.setattr(settings.mt5_config, "client_tz_name", client)
    _set()
    return _set


@pytest.mark.parametrize("end, written", [
    ("2026-12-23 15:00", "2026-12-23T15:00"), ("2026-12-31", "2026-12-31T23:59"), ("today", "2026-12-22T23:59"),
    ("tomorrow 17:00", "2026-12-23T17:00"), ("in 1 month", "2027-01-22T23:59"),
])
def test_an_agent_has_to_say_on_which_clock_its_order_ends(broker, clocks, end, written):
    """It counted on the clock of this computer. For an agent that thinks in UTC, the order waited six hours longer."""
    ticket = place(**WAITING)["ticket"]
    broker.sent.clear()
    for answer in (
        preview(**WAITING, expiration=end), place(**WAITING, expiration=end), modify(ticket, expiration=end),
        json_answer("trade_place", symbol="EURUSD", volume=0.1, dry_run=False, **WAITING, expiration=end),
    ):
        assert (answer["success"], answer["error_code"]) == (False, "invalid_pending_expiration")
        assert f"Write {written}Z for UTC, or {written}-06:00 for the clock of this computer." in answer["error"]
    assert not broker.sent
    for zone in ("Z", "-06:00"):
        assert place(**WAITING, expiration=written + zone)["success"] is modify(ticket, expiration=written + zone)["success"] is True


@pytest.mark.parametrize("client", [None, "Asia/Tokyo"])
@pytest.mark.parametrize("end, ends", [
    ("2 hours", "2026-12-22T16:00:00Z"), ("1 hour 30 minutes", "2026-12-22T15:30:00Z"), ("an hour from now", "2026-12-22T15:00:00Z"),
    ("DAY", "2026-12-22T22:00:00Z"), ("GTC", "GTC"), (1798459200, "2026-12-28T12:00:00Z"),
    ("2026-12-23T15:00Z", "2026-12-23T15:00:00Z"), ("23 Dec 2026 15:00 CET", "2026-12-23T14:00:00Z"),
])
def test_what_needs_no_zone_stays_as_it_is(clocks, client, end, ends):
    clocks(client=client)
    answer = place(**WAITING, expiration=end)
    assert (answer["success"], answer["expiration"]) == (True, ends) and "expiration_without_zone" not in codes(answer)


def test_client_tz_is_the_clock_and_the_answer_names_it(clocks):
    clocks(client="Asia/Tokyo")
    ticket = place(**WAITING)["ticket"]
    for answer, name in (
        (preview(**WAITING, expiration="2026-12-23 15:00"), "expiration"),
        (place(**WAITING, expiration="2026-12-23 15:00"), "expiration"),
        (modify(ticket, expiration="2026-12-23 15:00"), "new_expiration"),
    ):
        assert answer[name] == "2026-12-23T06:00:00Z"
        assert messages(answer, "expiration_without_zone") == [
            "The expiration has no time zone, so it counts on the clock of Asia/Tokyo: the order ends at 2026-12-23T06:00:00Z.",
        ]
    clocks(client="UTC")
    assert "expiration_without_zone" not in codes(place(**WAITING, expiration="2026-12-23 15:00"))


def test_the_command_line_keeps_the_clock_of_this_computer_and_says_so(broker, clocks, monkeypatch):
    """Whoever types there sees it."""
    monkeypatch.setenv("MT5_SERVER_TZ", settings.mt5_config.server_tz_name)  # It reads the settings when it starts.
    ticket = place(**WAITING)["ticket"]
    for command, name in (
        ("trade_place EURUSD --volume 0.1 --order-type BUY_LIMIT --price 1.09 --stop-loss 1.085", "expiration"),
        (f"trade_modify --ticket {ticket}", "new_expiration"),
    ):
        ended = run(*shlex.split(command), "--expiration", "2026-12-23 15:00", "--dry-run", "false", "--json")
        assert (ended.status, ended.answer[name]) == (0, "2026-12-23T21:00:00Z")
        assert "on the clock of America/Chicago" in messages(ended.answer, "expiration_without_zone")[0]
    assert {order.time_expiration for order in broker.orders} == {1798059600}
    assert place(**WAITING, expiration="2026-12-23 15:00")["success"] is False  # It counts for this command only.


def test_a_date_needs_no_zone_if_the_broker_has_days_of_its_own(monkeypatch, clocks):
    """With one, it is a time, which such a broker does not take."""
    Broker().add(expiration_mode=8).install(monkeypatch)
    clocks()
    for answer in (preview(**WAITING, expiration="2026-12-31"), place(**WAITING, expiration="2026-12-31")):
        assert (answer["success"], answer["expiration"]) == (True, "2026-12-31T22:00:00Z")
        assert "expiration_without_zone" not in codes(answer)


@pytest.mark.parametrize("computer", ["Asia/Tokyo", "America/Los_Angeles"])
@pytest.mark.parametrize("end, ends", [
    ("18:00 UTC", "2026-12-22T18:00:00Z"), ("17:00 +02:00", "2026-12-22T15:00:00Z"), ("15:00 +02:00", "2026-12-23T13:00:00Z"),
    ("23:30 UTC+9", "2026-12-22T14:30:00Z"), ("8:00 GMT+9", "2026-12-22T23:00:00Z"), ("tomorrow 17:00 UTC", "2026-12-23T17:00:00Z"),
    ("tomorrow 9:00 +12:00", "2026-12-23T21:00:00Z"),
])
def test_a_time_with_a_zone_counts_from_the_present_there(clocks, computer, end, ends):
    """In Tokyo it was the next day already, so an order ended 24 hours later. The same with offsets, on every computer."""
    clocks(computer=computer)
    assert place(**WAITING, expiration=end)["expiration"] == ends


@pytest.mark.parametrize("end, ends", [
    ("2026-12-23 UTC", "2026-12-24T00:00:00Z"), ("friday UTC", "2026-12-26T00:00:00Z"), ("today UTC", "2026-12-23T00:00:00Z"),
    ("23 Dec 2026 CET", "2026-12-23T23:00:00Z"),
])
def test_a_date_with_a_zone_means_its_end_there(clocks, end, ends):
    assert place(**WAITING, expiration=end)["expiration"] == ends
