"""Bars to evaluate, and the bars before them that a method learns from."""

from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest

from mtdata.services.data_service import (
    NoHistory,
    candles,
    fetch_history_frame,
    history_with_warmup,
    too_many_bars,
)
from tests.analytics.strategies._broker import (
    HOUR,
    MONDAY,
    Broker,
    bars_from,
    random_walk,
)

BARS = bars_from(random_walk(500))


def at(hours):
    return pd.Timestamp(MONDAY + HOUR * hours, unit="s", tz="UTC").isoformat()


def _load(count, warmup, *, bars=BARS, requests=None, **period):
    fetch = partial(fetch_history_frame, "TEST", "H1", gateway=Broker(bars))

    def counted(count, **bounds):
        if requests is not None:
            requests.append(count)
        return fetch(count, **bounds)

    frame, first = history_with_warmup(counted, count, warmup, **period)
    return ((frame["time"] - MONDAY) / HOUR).tolist(), first


def test_without_a_start_the_newest_bars_are_loaded_in_one_request():
    requests = []
    hours, first = _load(100, 50, requests=requests)
    assert requests == [150]
    assert hours == list(range(350, 500))
    assert first == 50


def test_an_end_is_the_last_moment_that_counts():
    hours, first = _load(100, 50, end=at(300))
    assert hours == list(range(150, 300))
    assert first == 50


@pytest.mark.parametrize("end", [None, "now"])
def test_a_period_up_to_now_waits_for_the_newest_bars(end):
    class Behind(Broker):
        """Answers from its own files at first, which end nine hours before the latest quote."""

        answers = 0

        def _rows(self, bars):
            self.answers += 1
            return (bars.iloc[:-9] if self.answers == 1 else bars).to_records(index=False)

    broker = Behind(BARS)
    broker.tick = SimpleNamespace(time=MONDAY + 500 * HOUR - 60, bid=1.0, ask=1.0)
    fetch = partial(fetch_history_frame, "TEST", "H1", gateway=broker)
    frame, _ = history_with_warmup(fetch, 1, 0, start=at(300), end=end)
    assert ((frame["time"] - MONDAY) / HOUR).tolist() == list(range(300, 500))


def test_a_period_gets_its_warmup_from_the_bars_before_it():
    hours, first = _load(7, 50, start=at(200), end=at(260))
    # The number of bars follows from the period.
    assert hours == list(range(150, 260))
    assert hours[first] == 200


def test_a_start_alone_runs_to_the_newest_bar(monkeypatch):
    monkeypatch.setattr("time.time", lambda: MONDAY + 500 * HOUR + 60)
    hours, first = _load(7, 50, start=at(400))
    assert (hours[0], hours[first], hours[-1]) == (350, 400, 499)


def test_a_short_history_gives_less_warmup():
    hours, first = _load(100, 450, end=at(200))
    assert (len(hours), first) == (200, 100)
    assert _load(100, 50, start=at(20), end=at(60)) == ([float(hour) for hour in range(60)], 20)
    # The very first bar has nothing before it.
    assert _load(100, 50, start=at(0), end=at(60))[1] == 0


def test_a_period_without_bars_says_so():
    with pytest.raises(NoHistory, match="No data is available for TEST H1"):
        _load(10, 5, start="2010-01-04", end="2010-01-05")


def test_a_date_that_cannot_be_read_is_explained():
    with pytest.raises(RuntimeError, match="nonsense"):
        _load(10, 5, start="nonsense")


@pytest.fixture
def limit(monkeypatch):
    monkeypatch.setattr(candles, "MAX_HISTORY_BARS", 100)


def test_more_bars_than_one_test_may_load_are_refused(limit):
    requests = []
    with pytest.raises(RuntimeError, match="The test needs more than 100 bars"):
        _load(80, 30, requests=requests)
    assert requests == []
    with pytest.raises(RuntimeError, match="The period has more than 100 bars"):
        _load(1, 30, start=at(100), end=at(400))
    assert "shorter period" in str(too_many_bars("The test needs"))


def test_a_long_period_with_few_bars_is_loaded(limit):
    # A market that trades for four hours a day.
    bars = BARS[BARS["time"] % 86_400 < 4 * HOUR].reset_index(drop=True)
    hours, first = _load(1, 30, bars=bars, start=at(24 * 5), end=at(24 * 20))
    assert len(hours) - first == 15 * 4
    assert first == 5 * 4


def test_notes_about_all_bars_are_kept():
    """Rules and forecasts also learn from the bars before the period. What was removed there once was not named."""
    period, before = BARS.iloc[20:40].copy(), BARS.iloc[:20].copy()
    period.attrs = {"warnings": ["1 bar was removed", "late"], "invalid_candle_epochs": (30.0,), "history_quality": {}}
    before.attrs = {"warnings": ["1 bar was removed", "sorted"], "invalid_candle_epochs": (3.0,)}
    joined, first = history_with_warmup(
        lambda count, start=None, end=None: period if start else before, 10, 20, start=at(20), end=at(40),
    )
    assert first == 20
    assert joined.attrs == {
        "warnings": ["1 bar was removed", "sorted", "late"], "invalid_candle_epochs": (3.0, 30.0), "history_quality": {},
    }
