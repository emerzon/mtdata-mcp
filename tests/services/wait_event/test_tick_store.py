"""The ticks that a wait keeps: which ones arrive, in which order, and for how long."""

from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.core.data.wait_events import ticks as store
from mtdata.services.data_service import tick_array
from tests._terminal import TICKS

NOW = 1_800_000_000.0


def rows(*ticks) -> np.ndarray:
    """Ticks of (seconds after NOW, bid), with a spread of one."""
    made = np.zeros(len(ticks), TICKS)
    for row, (seconds, bid) in zip(made, ticks):
        row["time_msc"] = round((NOW + seconds) * 1000)
        row["time"], row["bid"], row["ask"] = row["time_msc"] // 1000, bid, bid + 1
    return made


class Feed:
    """A terminal whose history can lag behind its quotes."""

    COPY_TICKS_ALL = -1

    def __init__(self, *ticks) -> None:
        self.history = self.quote = rows(*ticks)

    def add(self, *ticks, history: bool = True) -> None:
        self.quote = rows(*ticks)
        if history:
            self.history = np.concatenate([self.history, self.quote])

    def symbol_info_tick(self, _symbol):
        fields = self.quote[-1].tolist() if len(self.quote) else np.zeros(1, TICKS)[0].tolist()
        return SimpleNamespace(**dict(zip(TICKS.names, fields)))

    def copy_ticks_range(self, _symbol, start, end, _flags):
        times = self.history["time_msc"]
        return self.history[(times >= start.timestamp() * 1000) & (times <= end.timestamp() * 1000)]

    def follow(self, *, seconds: float = 60.0, count: int = 2) -> store.SymbolTicks:
        return store.SymbolTicks(self, "TEST", seconds=seconds, count=count, started=NOW, now=NOW)


def bids(ticks: np.ndarray) -> list[float]:
    return ticks["bid"].tolist()


def test_the_last_quote_stands_in_until_the_history_has_it():
    feed = Feed((-1, 10))
    ticks = feed.follow()
    ticks.news()

    feed.add((2.5, 12), history=False)
    ticks.read(NOW + 3)
    fresh, live = ticks.news()
    assert (bids(fresh), bids(live), bids(ticks.last())) == ([], [12], [12])

    feed.add((1.2, 11), (2.5, 12))
    ticks.read(NOW + 4)
    fresh, live = ticks.news()
    assert (bids(fresh), bids(live)) == ([11, 12], [])
    assert bids(ticks.rows) == [10, 11, 12]


@pytest.mark.parametrize("seconds", [-5, 30])
def test_a_quote_that_is_older_than_the_history_or_from_the_future_does_not_count(seconds):
    feed = Feed((-1, 10))
    ticks = feed.follow()
    feed.add((seconds, 99), history=False)
    ticks.read(NOW + 1)
    assert bids(ticks.last()) == [10]


def test_ticks_that_come_after_the_last_look_are_news_once():
    feed = Feed((-1, 10), (-0.2, 11))
    ticks = feed.follow()
    assert bids(ticks.before()) == [10, 11]
    feed.add((0.1, 12), (0.1, 13))
    ticks.read(NOW + 0.5)
    assert bids(ticks.news()[0]) == [12, 13]
    feed.add((0.1, 14), (0.7, 15))  # still in the second that was read before
    ticks.read(NOW + 1)
    assert bids(ticks.news()[0]) == [14, 15]


@pytest.mark.parametrize("seconds, count, kept", [(60, 2, 62), (10, 2, 61), (60, 100, 100), (300, 2, 302)])
def test_only_what_the_windows_need_is_kept(seconds, count, kept):
    """That is the time or the number of ticks, a minute at least, and the price in force at the beginning."""
    feed = Feed(*((second, second) for second in range(-600, 1)))
    ticks = feed.follow(seconds=seconds, count=count)
    assert len(ticks.rows) == max(kept, 62)

    feed.add(*((second, second) for second in range(1, 101)))
    ticks.read(NOW + 100)
    ticks.trim(NOW + 100)

    assert (len(ticks.rows), bids(ticks.last())) == (max(kept, 62), [100])


def test_the_price_in_force_can_be_days_old():
    feed = Feed((-300_000, 7), (-250_000, 8))
    assert bids(feed.follow().rows) == [7, 8]
    assert bids(Feed((-300_000, 7), (-10, 8), (-5, 9)).follow().rows) == [7, 8, 9]


def test_a_symbol_without_any_quote_has_no_ticks():
    ticks = Feed().follow()
    ticks.read(NOW + 1)
    assert not len(ticks.rows) and not len(ticks.last())


def test_ticks_are_put_into_the_order_of_time():
    """Those of the same millisecond keep their order, and without a time they are of no use."""
    given = rows((3, 30), (1, 10), (3, 31), (2, 20))
    records = [dict(zip(TICKS.names, row.tolist())) for row in given]
    seconds_only = [{"time": record["time"], "bid": record["bid"], "time_msc": 0} for record in records]
    for ticks in (given, records, seconds_only, [SimpleNamespace(**record) for record in records]):
        assert bids(tick_array(ticks)) == [10, 20, 30, 31]
    assert not len(tick_array([{"bid": 5.0, "ask": 6.0}, {"time": float("nan"), "bid": 5.0}]))


@pytest.mark.parametrize("bid, ask, last, expected", [
    (1, 2, 0, {"mid": 1.5, "bid": 1, "ask": 2, "last": None, "auto": 1.5}),
    (2, 2, 0, {"mid": 2, "bid": 2, "ask": 2, "auto": 2}),  # no spread
    (3, 2, 5, {"mid": None, "bid": None, "ask": None, "last": 5, "auto": 5}),
    (0, 0, 5, {"mid": None, "bid": None, "last": 5, "auto": 5}),
    (0, 2, 0, {"mid": None, "bid": None, "ask": 2, "auto": 2}),
    (float("nan"), 2, -1, {"mid": None, "last": None, "auto": 2}),
])
def test_a_price_is_only_what_a_quote_can_say(bid, ask, last, expected):
    ticks = tick_array([{"time": 1, "bid": bid, "ask": ask, "last": last}])
    for source, price in expected.items():
        np.testing.assert_equal(store.prices(ticks, source).tolist(), [np.nan if price is None else price], source)
