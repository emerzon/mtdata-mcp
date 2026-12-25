"""Which period trade_history and trade_journal_analyze read. The broker's present time is 22 December 2026, 14:00 UTC."""

import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.core.trading import trade_get_open
from mtdata.core.trading.requests import TradeGetOpenRequest
from tests.trading._broker import BUY, history, journal


@pytest.fixture
def broker(broker):
    broker.traded("2026-03-10 12:00", -100.0)
    broker.traded("2026-12-21 12:00", 50.0)
    broker.traded("2026-12-22 10:00", 50.0)
    return broker


def _exits(answer):
    return len([row for row in answer["items"] if row["deal_effect"] == "close"])


@pytest.mark.parametrize("bounds", [
    {"start": "2026-02-30"}, {"start": "2026-01-01", "end": "2026-06-31"}, {"start": "last quarter"}, {"start": "YTD"},
    {"start": "last 90 days"}, {"end": "2026-06-31"},
])
def test_a_date_that_cannot_be_read_is_refused_by_both_tools(broker, bounds):
    """The journal used to analyse the last week instead, without a word."""
    for answer in (history(**bounds), journal(**bounds)):
        assert (answer["success"], answer["error_code"]) == (False, "invalid_datetime")
        assert "summary" not in answer


@pytest.mark.parametrize("end", ["2026-12-22", "today", "this week", "this month", "2026-12-31", "now", None])
@pytest.mark.parametrize("start", [{"start": "2026-12-21"}, {"minutes_back": 3 * 1440}])
def test_a_period_that_is_not_over_ends_now(broker, start, end):
    past, analysed = history(**start, end=end), journal(**start, end=end)

    assert _exits(past) == analysed["summary"]["closed_deals"] == 2
    assert past["period_end"] == analysed["period_end"] == "2026-12-22T14:00:00Z"


def test_a_start_in_the_future_is_refused_by_both_tools(broker):
    for answer in (history(start="2026-12-24"), journal(start="2026-12-24")):
        assert answer["error_code"] == "future_date_range"


def test_both_tools_name_the_same_period(broker):
    for bounds in ({"start": "2026-03-01", "end": "2026-03-31"}, {"start": "Q3 2026"}, {"minutes_back": 60}, {}):
        past, analysed = history(**bounds), journal(**bounds)

        assert past["period_end"] == analysed["period_end"]
        if bounds:  # Without any, each tool has its own default.
            assert past["period_start"] == analysed["period_start"]


def test_all_views_of_a_trade_show_the_same_time(broker, monkeypatch):
    """The history followed the time zone of the PC, so the same trade had two times, and the rows of 21 December
    could be dated 20 December."""
    monkeypatch.setattr(mt5_config, "client_tz_name", "America/Chicago")
    broker.traded("2026-12-21 01:30", 5.0, opened="2026-12-21 00:30")
    ticket = broker.open(BUY, 0.1)
    broker._record_deal(ticket, 9, 0, 0, ticket, 0.1, 1.1, 0, "EURUSD", "")

    day = history(start="2026-12-21", end="2026-12-21", order="asc", detail="full")
    assert (day["period_start"], day["period_end"]) == ("2026-12-21T00:00:00Z", "2026-12-21T23:59:59Z")
    assert [row["fill_time"][:10] for row in day["items"]] == ["2026-12-21"] * 4
    held = trade_get_open(request=TradeGetOpenRequest(), __cli_raw=True)["items"][0]
    assert history(position_ticket=ticket)["items"][0]["fill_time"] == held["open_time"] == "2026-12-22T14:00:00Z"
    assert history(history_kind="orders")["timezone"] == "UTC"
