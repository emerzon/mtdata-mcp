"""Paging through the ticks of a period: every tick comes once, whatever happens between two pages."""

import base64
import json

import numpy as np
import pytest

from tests.services.wait_event._broker import Broker

HOUR = {"start": "2026-03-18T11:00:00Z", "end": "now"}


def pages(broker: Broker, *, pause: float = 0.0, **request) -> list[dict]:
    """Follow the cursors to the end, and wait between two pages."""
    found = [broker.ticks(**request)]
    while "next_cursor" in found[-1]["pagination"]:
        broker.wait(pause)
        found.append(broker.ticks(**request, cursor=found[-1]["pagination"]["next_cursor"]))
        assert len(found) < 200
    return found


def bids(found: list[dict], selection: str) -> list[float]:
    """All bids in the order of time."""
    in_order = found if selection == "first_n" else found[::-1]
    return [row["bid"] for page in in_order for row in page["data"]]


@pytest.mark.parametrize("selection", ["first_n", "last_n"])
@pytest.mark.parametrize("limit", [1, 7, 100, 5_000])
def test_the_pages_add_up_to_the_period(broker, selection, limit):
    """Many ticks share a millisecond, also across the end of a page."""
    draw = np.random.default_rng(4)
    count = 90 if limit == 1 else 900
    seconds = np.sort(np.round(draw.uniform(-3_600, 0, count), 1))
    broker.tape("EURUSD", seconds, 1 + np.arange(count) / 100_000)

    found = pages(broker, **HOUR, selection=selection, limit=limit)

    assert bids(found, selection) == [round(1 + number / 100_000, 5) for number in range(count)]
    assert [page["pagination"]["offset"] for page in found] == list(range(0, count, limit))
    assert found[-1]["pagination"]["total"] == count


@pytest.mark.parametrize("selection", ["first_n", "last_n"])
@pytest.mark.parametrize("pc_error", [0.0, 1.0, 3.0])
def test_new_ticks_between_two_pages_shift_nothing(monkeypatch, selection, pc_error):
    """A cursor held a number of ticks. With a fast clock, up to 77 of 1,000 rows came twice."""
    broker = Broker(pc_error=pc_error).install(monkeypatch)
    broker.tape("EURUSD", np.arange(-60.0, 60.0, 0.05), 1 + np.arange(2_400) / 100_000)

    found = bids(pages(broker, **HOUR, selection=selection, limit=250, pause=0.5), selection)

    assert found == [round(1 + number / 100_000, 5) for number in range(len(found))]
    assert 1_201 <= len(found) <= 1_201 + 20 * (pc_error + 0.1)


@pytest.mark.parametrize("selection, most", [("first_n", 1.2), ("last_n", 3.0)])
def test_a_page_does_not_read_the_ones_before_again(broker, selection, most):
    """Twelve pages of 5,000 read 720,000 ticks."""
    broker.tape("EURUSD", np.linspace(-3_600, 0, 6_000), 1 + np.arange(6_000) / 100_000)
    sizes = []
    for name in ("copy_ticks_range", "copy_ticks_from"):
        read = getattr(broker, name)
        setattr(broker, name, lambda *args, read=read: (rows := read(*args), sizes.append(len(rows)))[0])

    found = pages(broker, **HOUR, selection=selection, limit=1_000)

    assert len(bids(found, selection)) == 6_000
    assert sum(sizes) <= 6_000 * most


def test_a_cursor_of_an_older_version_is_refused_with_advice(broker):
    broker.path("EURUSD", {0: 1.1})
    old = {"v": 2, "symbol": "EURUSD", **HOUR, "selection": "last_n", "offset": 20}
    cursor = base64.urlsafe_b64encode(json.dumps(old).encode()).decode().rstrip("=")

    answer = broker.ticks(**HOUR, cursor=cursor)

    assert answer["error_code"] == "data_fetch_ticks_invalid_cursor"
    assert "another version" in answer["error"] and "start again without a cursor" in answer["remediation"]


@pytest.mark.parametrize("change", [{"symbol": "GBPUSD"}, {"start": "2026-03-18T10:00:00Z"}, {"selection": "first_n"}])
def test_a_cursor_belongs_to_its_request(broker, change):
    broker.path("EURUSD", {0: 1.1})
    broker.path("GBPUSD", {0: 1.3})
    cursor = broker.ticks(**HOUR, limit=5)["pagination"]["next_cursor"]

    answer = broker.ticks(**{**HOUR, **change}, limit=5, cursor=cursor)

    assert answer["error_code"] == "data_fetch_ticks_invalid_cursor"


def test_the_period_stays_the_same_on_every_page(broker):
    """'10 minutes ago' would move with the clock."""
    broker.path("EURUSD", {0: 1.1}, first=-900)
    found = pages(broker, start="10 minutes ago", end="now", selection="first_n", limit=250, pause=30.0)
    assert sum(len(page["data"]) for page in found) == 601
