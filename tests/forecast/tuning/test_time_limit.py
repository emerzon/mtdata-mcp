"""A limit for the time of a search, on a clock that moves on by a second with each forecast of growth."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtdata.forecast import tune as tuning
from mtdata.forecast.requests import ForecastOptimizeHintsRequest
from tests.forecast.backtests._market import (
    HOUR,
    Market,
    bars_from,
    random_walk,
    rising,
)

from ._growth import Growth, registered, tune

# With 20 test points, the search needs ten seconds for each of them.
RATES = {"rate": [0.0001 * number for number in range(1, 21)]}


class Twin(Growth):
    name = "twin"


@pytest.fixture(autouse=True)
def growth(monkeypatch):
    clock, usual = SimpleNamespace(now=0.0), Growth.forecast

    def takes_a_second(self, *args, **kwargs):
        clock.now += 1.0
        return usual(self, *args, **kwargs)

    monkeypatch.setattr(Growth, "forecast", takes_a_second)
    monkeypatch.setattr(tuning, "time", SimpleNamespace(monotonic=lambda: clock.now))
    yield from registered()


@pytest.fixture
def twin():
    yield from registered(Twin)


def test_methods_get_the_same_time_however_long_the_checks_take(monkeypatch, twin):
    rising(monkeypatch)
    answer = tune(methods=["growth", "twin"], search_space=RATES, max_search_time_seconds=100)
    assert answer["tuning_plan"]["settings_tried"] == {"growth": 5, "twin": 5}


def test_methods_without_settings_take_no_time_from_the_others(monkeypatch):
    rising(monkeypatch)
    answer = tune(methods=["naive", "drift", "growth"], search_space={"growth": RATES}, max_search_time_seconds=100)
    assert answer["tuning_plan"]["settings_tried"] == {"naive": 0, "drift": 0, "growth": 10}


def test_time_that_a_search_does_not_need_goes_to_the_next_ones(monkeypatch, twin):
    rising(monkeypatch)
    answer = tune(
        methods=["growth", "twin"], search_space={"growth": {"rate": [0.001]}, "twin": RATES}, max_search_time_seconds=100,
    )
    assert answer["tuning_plan"]["settings_tried"] == {"growth": 1, "twin": 9}


def test_a_timeframe_without_prices_takes_no_time_from_the_others(monkeypatch):
    Market(monkeypatch, H1=bars_from(random_walk(1_500)), H4=bars_from(random_walk(1_500), step=4 * HOUR))
    answer = tune(
        request_type=ForecastOptimizeHintsRequest, methods=["growth"], search_space=RATES, n_trials=20,
        timeframes=["D1", "W1", "H4", "H1"], max_search_time_seconds=100,
    )
    ended = [text for text in answer["warnings"] if "time limit" in text]
    assert ended == [
        f"{timeframe}: The time limit ended the search for growth after 5 of at most 20 settings." for timeframe in ("H4", "H1")
    ]


def test_the_warning_counts_the_settings_that_there_are(monkeypatch):
    rising(monkeypatch)
    answer = tune(methods=["growth"], search_space={"rate": [0.001, 0.002, 0.003]}, max_search_time_seconds=15)
    assert "The time limit ended the search for growth after 1 of at most 3 settings." in answer["warnings"]


def test_the_time_limit_ends_the_search_but_not_the_check(monkeypatch):
    rising(monkeypatch)
    answer = tune(max_search_time_seconds=1e-6)
    assert "The time limit ended the search for growth after 0 of at most 20 settings." in answer["warnings"]
    assert answer["success"] is True
    assert (answer["recommendation"]["settings"], answer["tuning_plan"]["settings_tried"]) == ("default", {"growth": 0})
    assert "There was no time to try other settings of growth." in answer["recommendation"]["explanation"]
