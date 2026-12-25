"""volatility_term_structure on markets whose volatility is known."""

import numpy as np
import pytest

from mtdata.core.diagnostics import volatility_term_structure
from mtdata.core.forecast import forecast_volatility_estimate


def _ask(symbol="EURUSD", **request) -> dict:
    return volatility_term_structure(symbol=symbol, json=True, **request)


def _rows(answer: dict) -> dict[int, dict]:
    return {row["horizon_bars"]: row for row in answer["items"]}


@pytest.fixture
def pair(market):
    """A pair that is wide awake from 3 to 11 in New York, and always as much so as on other days."""
    market = market()
    market.trade("EURUSD", "H1", "D1", days=400, size=lambda local: np.where((local.hour >= 3) & (local.hour < 11), 4e-4, 1e-4))
    return market


def test_every_default_horizon_has_a_cone(pair):
    """Sixty bars, one of the default horizons, never had one, because 1,000 bars hold only 16 windows of that length."""
    answer = _ask()
    assert [row["horizon_bars"] for row in answer["items"] if row["cone"]] == [5, 10, 20, 60]
    assert _rows(answer)[60]["effective_samples"] == 49
    assert "warnings" not in answer


def test_the_history_grows_with_the_longest_horizon(pair):
    assert _rows(_ask(horizons="5,100"))[100]["effective_samples"] == 49
    assert _rows(_ask(horizons="5"))[5]["effective_samples"] == 199
    assert _ask(horizons="100000")["error"] == "horizons must be shorter than 100,000 bars."


def test_an_explicit_lookback_holds(pair):
    answer = _ask(lookback=1_000)
    assert _rows(answer)[60]["cone"] is None
    assert "No percentile_rank and no cone for 60 bars" in answer["warnings"][0]["message"]


@pytest.mark.parametrize(("hour", "lively"), [("09:00", False), ("13:00", True)])
def test_the_rank_does_not_tell_the_time_of_day(pair, hour, lively):
    """In UTC, 04:00 to 09:00 is a quiet time of this pair, and 08:00 to 13:00 a lively one."""
    days = [str(day) for day in np.arange("2026-11-16", "2026-12-19", dtype="datetime64[D]") if np.is_busday(day)]
    ranks, volatility = zip(*(
        (row["percentile_rank"], row["current_volatility"])
        for day in days for row in _ask(horizons="5", as_of=f"{day}T{hour}Z")["items"]
    ))
    assert 30 < np.mean(ranks) < 70
    assert (np.mean(volatility) > 0.05) == lively


def test_the_cone_agrees_with_the_rank(pair):
    for hour in ("02:00", "09:00", "13:00", "18:00"):
        for row in _ask(as_of=f"2026-12-17T{hour}Z", percentiles="10,25,50,75,90")["items"]:
            below = [float(level[1:]) for level, value in row["cone"].items() if value < row["current_volatility"]]
            above = [float(level[1:]) for level, value in row["cone"].items() if value > row["current_volatility"]]
            assert max(below, default=0) - 1 <= row["percentile_rank"] <= min(above, default=100) + 1


def test_only_charts_below_a_day_are_adjusted(pair):
    hours, days = _ask(), _ask(timeframe="D1", horizons="5", lookback=200)
    assert hours["time_of_day_adjusted"] is True and hours["compared_with"] == "the last 3,000 bars"
    assert "time_of_day_adjusted" not in days and days["compared_with"] == "the last 200 bars"
    assert "time_of_day_adjusted" not in _ask(lookback=100, horizons="4")  # Less than a week shows no daily rhythm.


def test_the_recent_move_is_that_of_the_price(market):
    market = market()
    market.trade("BTCUSD", "H1", days=400, size=2e-4)  # 0.069% an hour
    answer = _ask("BTCUSD", horizons="60,240")
    for bars, row in _rows(answer).items():
        assert row["recent_move_pct"] == pytest.approx(0.0693 * bars**0.5, rel=0.2)
        assert row["recent_move_pct"] == pytest.approx(100 * row["per_bar_volatility"] * bars**0.5, rel=0.01)
    assert "per bar" in _ask("BTCUSD", annualize=False)["unit_note"]


def test_the_recent_move_is_no_distance_for_a_stop(pair):
    """It was called expected_move_pct and recommended for stops. Before the lively hours, the price goes much further."""
    before_the_open = {"as_of": "2026-12-17T08:00Z"}
    answer = _ask(horizons="5", **before_the_open)
    ahead = forecast_volatility_estimate(symbol="EURUSD", horizon=5, json=True, **before_the_open)["volatility_horizon_pct"]
    assert _rows(answer)[5]["recent_move_pct"] < 0.5 * ahead
    assert "for stops and targets, ask forecast_volatility_estimate" in answer["unit_note"]
    assert "expected_move from forecast_volatility_estimate" in " ".join(volatility_term_structure.__doc__.split())


def test_one_split_does_not_make_its_hour_a_wild_one(pair):
    bars = pair.bars["EURUSD", 16385]
    split = int(np.flatnonzero(bars["time"] == pair.raw(1_796_889_600))[0])  # 10 December 2026, 08:00 UTC
    before = _rows(_ask(horizons="5", as_of="2026-12-17T09:00Z"))[5]["percentile_rank"]
    for field in ("open", "high", "low", "close"):
        bars[field][split:] /= 10
    after = _rows(_ask(horizons="5", as_of="2026-12-17T09:00Z"))[5]["percentile_rank"]
    assert after == pytest.approx(before, abs=5)
