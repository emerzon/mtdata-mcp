"""seasonality_detect on markets with a known cycle, and on markets that only look as if they had one."""

import json

import numpy as np
import pytest
from scipy.signal import lfilter

from mtdata.analytics.cycles import calendar_periods, duration, find_cycles
from mtdata.core.diagnostics import seasonality_detect

from ._market import around_the_close


def _ask(symbol="EURUSD", **request) -> dict:
    return seasonality_detect(symbol=symbol, json=True, **request)


def _periods(answer: dict) -> list[tuple[int, str]]:
    return [(row["period_bars"], row["period_duration"]) for row in answer["items"]]


def _lively(*hours: int, calm: float = 2e-4, lively: float = 5e-4):
    """The size of a move in a market that wakes up at these hours of New York."""
    return lambda local: np.where(local.hour.isin(hours), lively, calm)


@pytest.mark.parametrize("target", ["volatility", "range"])
def test_a_daily_rhythm_of_volatility_is_found(market, target):
    market = market()
    market.trade("EURUSD", "H1", days=180, size=_lively(3, 4, 8, 9, 10, 11))
    answer = _ask(target=target)
    assert _periods(answer) == [(24, "1 day")]
    assert answer["dominant_period_bars"] == 24
    assert answer["items"][0]["p_value"] < 1e-4
    assert answer["verdict"].endswith("a cycle of 24 bars (1 day).")


def test_returns_without_a_cycle_name_that_of_volatility(market):
    market = market()
    market.trade("EURUSD", "H1", days=180, size=_lively(3, 4, 8, 9, 10, 11))
    answer = _ask()
    assert (answer["items"], answer["dominant_period_bars"]) == ([], None)
    assert answer["verdict"] == "Returns have no cycle beyond chance, but volatility has one of 24 bars (1 day)."
    # The verdict once stood alone, without a number to judge it by.
    cycle = answer["volatility_cycles"][0]
    assert cycle["period_bars"] == 24 and cycle["p_value"] < 1e-4


def test_a_day_is_as_long_as_its_trading_hours(market):
    market = market()
    for symbol in ("US500", "TSLA.NAS"):
        market.trade(symbol, "H1", days=180, size=_lively(9, 10))
    assert _periods(_ask("US500", target="range")) == [(23, "1 day")]
    assert _periods(_ask("TSLA.NAS", target="range")) == [(7, "1 day")]


def test_calm_weekends_make_a_week(market):
    market = market()
    market.trade("BTCUSD", "D1", days=700, size=lambda local: np.where(local.dayofweek >= 5, 2e-4, 5e-4))
    assert _periods(_ask("BTCUSD", timeframe="D1", target="range")) == [(7, "7 days")]


def test_volume_counts_as_well(market):
    market = market()
    market.trade("EURUSD", "H1", days=180)
    bars = market.bars["EURUSD", 16385]
    busy = np.isin(bars["time"] % 86_400 // 3_600, (10, 15, 16, 17))
    bars["tick_volume"] = np.random.default_rng(1).lognormal(7 + busy, 0.5)
    assert _periods(_ask(target="volume")) == [(24, "1 day")]
    bars["tick_volume"] = 0
    assert _ask(target="volume")["error_code"] == "invalid_series"


def test_a_weak_cycle_of_returns_is_found(market):
    """The old score called a cycle with a tenth of the variance not detected in 19 of 25 series."""
    market = market()
    # In an hour, twelve moves of this size add up to 7e-4 at random. The regular part is a third of that, up or down.
    market.trade("BTCUSD", "H1", days=130, drift=lambda local: 3e-5 * np.sin(2 * np.pi * local.hour / 24))
    answer = _ask("BTCUSD")
    assert _periods(answer) == [(24, "1 day")]
    assert answer["verdict"] == "Returns have a cycle of 24 bars (1 day)."


@pytest.mark.parametrize("target", ["log_return", "return", "diff", "close", "log_price"])
def test_a_spread_that_widens_every_evening_is_no_cycle_of_returns(market, target):
    """The bid falls at the end of the forex day and returns an hour later. On hourly bars, five of nine real pairs seemed to
    have a daily cycle because of that."""
    market = market()
    market.trade("EURUSD", "H1", days=180, size=1e-4, spread=around_the_close)
    answer = _ask(target=target)
    assert answer["items"] == []
    assert "no cycle beyond chance" in answer["verdict"]


def test_the_search_can_be_narrowed(market):
    market = market()
    market.trade("EURUSD", "H1", days=180, size=_lively(3, 4, 8, 9, 10, 11))
    assert _periods(_ask(target="range", min_period=20, max_period=30)) == [(24, "1 day")]
    answer = _ask(target="range", max_period=20)
    assert answer["search_range_bars"] == {"min": 2, "max": 20}
    assert 24 not in [row["period_bars"] for row in answer["items"]]
    assert _ask(target="range", min_cycles=200)["search_range_bars"]["max"] == 15  # 3,000 bars hold 200 times 15 bars.


@pytest.mark.parametrize(("request_", "text"), [
    ({"lookback": 30}, "at least 31"), ({"min_period": 1}, "min_period >= 2"), ({"min_period": 5, "max_period": 4}, "at least min_period"),
    ({"lookback": 40, "min_period": 14}, "too few to see 3 cycles of 14 bars"),
])
def test_requests_that_cannot_work_say_why(market, request_, text):
    market = market()
    market.trade("EURUSD", "H1", days=20)
    answer = seasonality_detect.__wrapped__("EURUSD", **request_)
    assert text in answer["error"]


def test_prices_that_never_change_have_no_cycle(market):
    market = market()
    market.trade("BTCUSD", "H1", days=20, size=0)
    assert "never change" in _ask("BTCUSD")["error"]


def test_the_answer_is_short(market):
    market = market()
    market.trade("EURUSD", "H1", days=180, size=_lively(3, 4, 8, 9, 10, 11))
    assert len(json.dumps(_ask(target="range"))) < 800
    assert "Fisher" in _ask(target="range", detail="full")["method"]


# --- the test for a cycle


def _found(values, **settings) -> list[int]:
    settings = {"shortest": 2, "longest": len(values) // 3, **settings}
    return [row["period_bars"] for row in find_cycles(values, **settings)]


@pytest.mark.parametrize("length", [40, 200, 999])
def test_noise_rarely_seems_to_have_a_cycle(length):
    rng = np.random.default_rng(3)
    assert np.mean([bool(_found(rng.standard_t(4, length))) for _ in range(300)]) <= 0.08


def test_volatility_that_drifts_rarely_seems_to_have_a_cycle():
    """Calm and wild weeks raise all long periods. Compared with all others, one of them stood out in 92 of these series."""
    rng = np.random.default_rng(8)
    sizes = [np.exp(lfilter([1.0], [1.0, -0.98], 0.2 * rng.standard_normal(1_500))[500:]) for _ in range(100)]
    assert np.mean([bool(_found(size * np.abs(rng.standard_normal(1_000)))) for size in sizes]) <= 0.08


def test_one_wild_bar_neither_hides_nor_makes_a_cycle():
    rng, bars = np.random.default_rng(4), np.arange(999)
    values = rng.standard_normal(999)
    values[500] = 1e6
    assert _found(values) == []
    assert _found(values + 0.6 * np.sin(2 * np.pi * bars / 24)) == [24]


def test_two_busy_times_a_day_are_one_cycle_of_a_day():
    """A wave of half a day is the strongest one then, but the two halves of the day differ."""
    part_of_day = np.arange(1_500) % 24 // 4
    values = np.random.default_rng(5).standard_normal(1_500) + np.array([0, 2.0, 0, 0, 0.7, 0])[part_of_day]
    assert _found(values) == [24]


def test_a_known_day_explains_its_short_waves():
    """A burst at one hour consists of many waves, and the shortest of them can be the strongest."""
    bars = np.arange(2_000)
    values = np.random.default_rng(6).standard_normal(2_000) + 1.2 * np.sin(2 * np.pi * bars / 4.8)
    assert 24 not in _found(values)
    assert _found(values, calendar=(24,)) == [24]


def test_missing_values_count_as_ordinary_ones():
    values = np.random.default_rng(7).standard_normal(999) + np.sin(2 * np.pi * np.arange(999) / 24)
    values[::10] = np.nan
    assert _found(values) == [24]


@pytest.mark.filterwarnings("error")
def test_values_that_never_change_have_no_cycle():
    """Bars of a single quote have no range."""
    assert _found(np.zeros(500)) == []


def test_days_and_weeks_are_counted_in_bars():
    hourly = np.arange(0, 60 * 86_400, 3_600.0)
    weekdays = hourly[(hourly // 86_400 % 7) < 5]
    assert calendar_periods(hourly) == [24, 168]
    assert calendar_periods(weekdays) == [24, 120]
    assert calendar_periods(weekdays[::24]) == [5]
    assert calendar_periods(hourly[:40]) == []
    assert [duration(weekdays, bars) for bars in (1, 23, 24, 36, 120)] == ["1 hour", "23 hours", "1 day", "1.5 days", "7 days"]
    assert duration(np.arange(100) * 300.0, 7) == "35 minutes"
