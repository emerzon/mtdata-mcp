"""Which bars temporal_analyze looks at: until now, up to an end, since a start, and through filters."""

import numpy as np
import pytest

from mtdata.core.temporal import temporal_analyze
from tests._terminal import DAY
from tests.services.candles._market import codes, texts

from ._market import groups


def _ask(symbol="EURUSD", **request):
    return temporal_analyze(symbol=symbol, **{"timezone": "UTC", "json": True, **request})


@pytest.fixture
def pair(market):
    """Hourly and daily bars of half a year, on Tuesday, 22 December 2026, at 15:30 UTC."""
    market = market()
    market.trade("EURUSD", "H1", "D1", days=200)
    return market


def test_it_waits_for_bars_that_the_terminal_is_still_loading(pair):
    pair.lag(2, "2026-12-18 08:00")
    answer = _ask()
    assert answer["end"] == "2026-12-22T14:00Z"
    assert "data_stale" not in codes(answer)


def test_it_says_that_the_newest_bars_are_missing(pair):
    pair.lag(1000, "2026-12-18 08:00")
    answer = _ask()
    assert answer["end"] == "2026-12-18T07:00Z"
    assert "data_stale" in codes(answer)


def test_a_filter_does_not_make_the_data_look_old(pair):
    """The newest bar is of today, although the last Monday that is over ended a day ago."""
    answer = _ask(day_of_week="Mon", group_by="hour")
    assert answer["end"] == "2026-12-21T21:00Z"
    assert "data_stale" not in codes(answer)


def test_every_bar_of_the_window_has_a_return(pair):
    """The bar before the window is loaded, too, because the first move is measured from it."""
    answer = _ask(timeframe="D1", lookback=5, detail="full")
    assert answer["bars"] == 5
    assert set(groups(answer, "days").values()) == {1}


@pytest.mark.parametrize(("timeframe", "group_by", "days", "bars"), [
    ("H1", None, 220, 1440), ("H1", "dow", 220, 5040), ("D1", None, 900, 260), ("D1", "all", 900, 730), ("W1", None, 2_600, 260),
])
def test_the_default_window_depends_on_the_groups(market, timeframe, group_by, days, bars):
    market = market()
    market.trade("BTCUSD", timeframe, days=days)
    assert _ask("BTCUSD", timeframe=timeframe, group_by=group_by)["bars"] == bars


def test_a_default_that_was_cut_says_how_many_days_it_covers(market):
    market = market()
    market.load("BTCUSD", "M1", 20)
    answer = _ask("BTCUSD", timeframe="M1")
    assert answer["bars"] == 20_000
    assert "The default of 20,000 M1 bars covers 15 trading days." in texts(answer)
    assert "covers 15 trading days." in texts(_ask("BTCUSD", timeframe="M1", day_of_week="Mon"))  # Two of them are Mondays.


def test_a_start_alone_means_until_now(pair):
    answer = _ask(start="2026-10-01")
    assert (answer["start"], answer["end"]) == ("2026-10-01T00:00Z", "2026-12-22T14:00Z")
    assert "warnings" not in answer or "lookback" not in texts(answer)


def test_a_start_with_a_lookback_takes_the_first_bars(pair):
    pair.reads.clear()
    answer = _ask(start="2026-10-02T12:00Z", lookback=40)
    assert (answer["start"], answer["end"], answer["bars"]) == ("2026-10-02T12:00Z", "2026-10-06T03:00Z", 40)  # Over a weekend.
    assert "Only the first 40 H1 bars since start" in texts(answer)
    assert "data_stale" not in codes(answer)
    assert max(rows for _kind, rows in pair.reads) < 200


def test_a_period_is_used_in_full(pair):
    answer = _ask(start="2026-10-05", end="2026-10-09", lookback=10)
    assert answer["bars"] == 117  # Five days until the end of the week, at 21:00 UTC.
    assert "lookback has no effect" in texts(answer)
    assert "data_stale" not in codes(answer)


def test_only_bars_that_closed_by_the_end_count(pair):
    assert _ask(end="2026-10-07T12:30Z", lookback=50)["end"] == "2026-10-07T11:00Z"
    assert _ask(end="2026-10-07T13:00Z", lookback=50)["end"] == "2026-10-07T12:00Z"
    assert _ask(end="2026-10-07", lookback=50)["end"] == "2026-10-07T23:00Z"


def test_more_bars_than_one_request_may_load_are_refused(pair, monkeypatch):
    monkeypatch.setattr("mtdata.services.data_service.candles.MAX_HISTORY_BARS", 500)
    answer = _ask(start="2026-07-01")
    assert answer["error_code"] == "history_request_too_large"


def test_an_empty_window_is_an_error(pair):
    assert _ask(start="2026-12-19", end="2026-12-19")["error_code"] == "insufficient_data"  # A Saturday.
    assert _ask(month="Jan")["error_code"] == "insufficient_data"


def test_filters_keep_the_bars_that_open_in_a_range_of_the_clock(pair):
    london = {"timezone": "Europe/London", "group_by": "hour"}
    assert list(groups(_ask(time_range="09:00-12:00", **london))) == ["09:00", "10:00", "11:00"]
    assert list(groups(_ask(time_range="22:00 to 2", **london))) == ["00:00", "01:00", "22:00", "23:00"]
    monday = _ask(day_of_week="monday", group_by="dow")
    assert list(groups(monday)) == ["Mon"] and "most_active" not in monday
    assert list(groups(_ask(month="oct", group_by="month", lookback=3_000))) == ["Oct"]


def test_sunday_evening_is_the_monday_of_forex(pair):
    answer = _ask(group_by="dow", start="2026-12-20", end="2026-12-22T12:00Z", min_bars=0, detail="full")
    assert groups(answer, "bars") == {"Mon": 24, "Tue": 14}


@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Tokyo", "Australia/Sydney"])
def test_the_weekdays_of_a_stock_do_not_depend_on_the_clock_of_the_reader(market, zone):
    """A session of New York runs over midnight in Asia. In Tokyo, its Friday was a Saturday, and Monday was missing."""
    market = market()
    market.trade("TSLA.NAS", "H1", days=120)
    answer = _ask("TSLA.NAS", group_by="dow", timezone=zone)
    assert list(groups(answer)) == ["Mon", "Tue", "Wed", "Thu", "Fri"]
    assert "warnings" not in answer or "Left out" not in texts(answer)


def test_a_coin_has_the_days_of_the_reader(market):
    market = market()
    market.trade("BTCUSD", "H1", days=30)
    in_utc = _ask("BTCUSD", group_by="dow", start="2026-12-13", end="2026-12-14", min_bars=0, detail="full")
    in_tokyo = _ask("BTCUSD", group_by="dow", start="2026-12-13", end="2026-12-14", min_bars=0, detail="full", timezone="Asia/Tokyo")
    assert groups(in_utc, "bars") == {"Mon": 24, "Sun": 24}
    assert groups(in_tokyo, "bars") == {"Mon": 24, "Tue": 9, "Sun": 15}


def test_stray_bars_of_a_weekend_are_left_out_and_named(market):
    market = market()
    market.trade("TSLA.NAS", "H1", days=120)
    rows = market.bars["TSLA.NAS", 16385]
    last_of_friday = np.flatnonzero((rows["time"] // DAY + 3) % 7 == 4)[-1]
    rows["time"][last_of_friday] += DAY
    answer = _ask("TSLA.NAS", group_by="dow")
    assert "Sat" not in groups(answer)
    assert "Left out, because they have too few bars: Sat." in texts(answer)
    kept = _ask("TSLA.NAS", group_by="dow", min_bars=0)
    assert groups(kept, "days")["Sat"] == 1
    assert "Not judged, because they have fewer than 20 trading days: Sat (1)" in texts(kept) or kept["best"] is None
