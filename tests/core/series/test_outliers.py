"""outliers_detect on markets with a daily rhythm and bars that are known to stand out."""

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.bar_outliers import METHODS, deviations, follows_pause
from mtdata.core.diagnostics import outliers_detect
from tests._terminal import utc
from tests.services.candles._market import CODES, texts


def _ask(symbol="EURUSD", **request) -> dict:
    return outliers_detect(symbol=symbol, json=True, **request)


def _busy_mornings(local):
    return np.where((local.hour >= 8) & (local.hour < 12), 6e-4, 1e-4)


def _move(market, symbol: str, timeframe: str, when: str, change: float) -> None:
    """Let the price jump within one bar and stay there."""
    bars = market.bars[symbol, CODES[timeframe]]
    at = int(np.flatnonzero(bars["time"] == market.raw(utc(when)))[0])
    bars["close"][at] *= 1 + change
    for field in ("open", "high", "low", "close"):
        bars[field][at + 1:] *= 1 + change
    bars["high"][at], bars["low"][at] = max(bars["high"][at], bars["close"][at]), min(bars["low"][at], bars["close"][at])


@pytest.fixture
def pair(market):
    market = market()
    market.trade("EURUSD", "M15", "H1", days=60, size=_busy_mornings)
    return market


@pytest.mark.parametrize("timeframe", ["M15", "H1"])
def test_the_busy_hours_of_every_day_are_nothing_special(pair, timeframe):
    """Half of the flagged bars of real markets opened from 8 to 11 in New York."""
    answer = _ask(timeframe=timeframe, score_fields="return,range", limit=500)
    hours = pd.to_datetime([row["time"] for row in answer["items"]], utc=True).tz_convert("America/New_York").hour
    assert answer["time_of_day_adjusted"] is True
    assert answer["samples"] == 500  # The four weeks from which the usual sizes are learned do not count.
    assert np.sum((hours >= 8) & (hours < 12)) < 10  # of 84
    assert answer["outliers_pct"] == round(answer["outliers_total"] / 5, 1)


def test_a_quiet_hour_can_stand_out_with_a_move_that_is_usual_in_the_morning(pair):
    _move(pair, "EURUSD", "H1", "2026-12-17 02:00", -0.0035)  # That is 1.7 usual moves of a morning, and 10 of a night.
    row = _ask()["items"][0]
    assert (row["time"], row["fields"]) == ("2026-12-17T02:00:00Z", ["return", "range"])
    assert row["return_pct"] == pytest.approx(-0.35, abs=0.1)
    assert row["range_pct"] == pytest.approx(0.36, abs=0.1)


def test_every_checked_bar_has_a_move(market):
    """Each answer on daily bars told that 499 of 500 were scored, because the bar before them was not loaded."""
    market = market()
    market.trade("EURUSD", "D1", days=200)
    answer = _ask(timeframe="D1", lookback=20, detail="full")
    assert answer["samples"] == 20
    assert answer["scored_observations"] == {"return": 20, "volume": 20, "range": 20}
    assert "scored_observations" not in _ask(timeframe="D1", lookback=20)


def test_an_impossible_volume_does_not_hide_others(pair):
    """Brokers can have them: an index had 3.5e16 ticks on 138 days."""
    bars = pair.bars["EURUSD", 16385]
    bars["tick_volume"] = np.random.default_rng(1).lognormal(7, 0.3, len(bars))
    for when, volume in (("2026-12-03 14:00", 3.5e16), ("2026-12-17 14:00", 20_000)):
        bars["tick_volume"][bars["time"] == pair.raw(utc(when))] = volume
    found = [row["time"] for row in _ask(score_fields="volume")["items"][:2]]
    assert found == ["2026-12-03T14:00:00Z", "2026-12-17T14:00:00Z"]


def test_a_weekend_is_no_pause_on_daily_charts(market):
    """Most answers asked users to check for missing history because of ordinary Mondays."""
    market = market()
    market.trade("EURUSD", "D1", days=900)
    _move(market, "EURUSD", "D1", "2026-12-13 22:00", 0.05)  # Monday
    answer = _ask(timeframe="D1")
    assert answer["items"][0]["time"] == "2026-12-13T22:00:00Z"
    assert "session_gap" not in answer["items"][0]
    assert "warnings" not in answer
    assert "time_of_day_adjusted" not in answer

    bars = market.bars["EURUSD", CODES["D1"]]
    friday = bars["time"] == market.raw(utc("2026-12-10 22:00"))
    market.bars["EURUSD", CODES["D1"]] = bars[~friday]
    answer = _ask(timeframe="D1")
    assert answer["items"][0]["session_gap"] is True
    assert f"Of the {answer['outliers_total']} bars, 1 with session_gap contain" in texts(answer)


def test_minutes_without_a_quote_are_no_pause():
    opened = pd.Series([0.0, 60, 240, 300, 2_160, 2_220])  # Two minutes are missing, and later half an hour.
    assert follows_pause(opened, 60).tolist() == [False, False, False, False, True, False]


@pytest.mark.parametrize("method", METHODS)
def test_scores_are_standard_deviations_of_ordinary_values(method):
    values = pd.Series(np.random.default_rng(2).normal(5, 2, 20_000))
    values.iloc[-1] = 5 + 2 * 4.2
    scores = deviations(values, method)
    assert scores.iloc[-1] == pytest.approx(4.2, abs=0.1)
    assert (scores < 1).mean() == pytest.approx(0.683, abs=0.02)


@pytest.mark.parametrize("method", METHODS)
def test_missing_values_have_no_score(method):
    scores = deviations(pd.Series([1.0, 2, 3, np.nan, 5, 60]), method)
    assert scores.isna().tolist() == [False, False, False, True, False, False]


def test_one_value_among_equal_ones_is_infinitely_far_away():
    assert deviations(pd.Series([7.0] * 20 + [8.0])).tolist() == [0.0] * 20 + [np.inf]
    assert deviations(pd.Series([7.0] * 20)).tolist() == [0.0] * 20
