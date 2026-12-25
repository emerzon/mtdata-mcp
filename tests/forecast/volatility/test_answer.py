"""What the volatility tool answers, and in which order."""

import re
from pathlib import Path

import pytest

from ._helpers import PriceHistory, frame_forecast

SHORT = [
    "success", "symbol", "timeframe", "method", "horizon", "expected_move", "last_price", "volatility_horizon",
    "volatility_horizon_pct", "volatility_per_bar", "volatility_annualized", "forecast_window", "data_as_of",
]


@pytest.fixture(scope="module")
def market():
    return PriceHistory(130)


@pytest.mark.parametrize("detail", ["compact", "summary"])
@pytest.mark.parametrize(("method", "params"), [("adaptive", None), ("har_rv", {"days": 90})])
def test_the_short_answer_says_how_far_the_price_may_move_and_when(market, method, params, detail):
    """It had 32 lines, which named two moments three times each, but no distance in price."""
    answer = market.forecast(horizon=12, method=method, params=params, as_of="2024-05-01T10:00Z", detail=detail)
    assert [key for key in answer if key != "data_as_of_epoch"] == SHORT
    assert answer["forecast_window"] == {"start": "2024-05-01T10:00Z", "end": "2024-05-01T21:00Z"}
    price = market.frame.loc[market.frame["time"] < 1_714_557_600, "close"].iloc[-1]
    assert answer["last_price"] == pytest.approx(price)
    assert answer["expected_move"] == pytest.approx(price * answer["volatility_horizon"], rel=5e-3)
    assert answer["expected_move"] == float(f"{answer['expected_move']:.3g}")
    assert answer["volatility_horizon_pct"] == pytest.approx(100 * answer["volatility_horizon"], rel=1e-5)


def test_the_guide_shows_this_answer():
    guide = (Path(__file__).parents[3] / "docs/forecast/VOLATILITY.md").read_text(encoding="utf-8")
    example = guide.split("## Read the answer", 1)[1].split("```", 2)[1]
    assert re.findall(r"^(\w+):", example, re.MULTILINE) == SHORT


def test_longer_answers_begin_alike_and_explain_the_rest(market):
    standard, full = (market.forecast(horizon=12, detail=detail) for detail in ("standard", "full"))
    for answer in (standard, full):
        assert [key for key in answer if key in SHORT] == SHORT
        assert {"bars_per_year", "annualization_basis", "volatility_unit", "volatility_annualized_pct"} <= set(answer)
        assert {"anchor", "bars", "calendar_treatment"} <= set(answer["forecast_window"])
        assert answer["data_window"]["bars_used"] == 2_000
    assert "params_used" in full and "params_used" not in standard
    assert "last_price * volatility_horizon" in full["volatility_interpretation"]["expected_move"]


def test_the_short_answer_says_if_the_hours_were_ignored(market):
    ignored = market.forecast(params={"time_of_day": False}, detail="compact")
    assert ignored["time_of_day_adjusted"] is False
    # On daily bars of a market that rests on weekends, there is nothing to adjust.
    daily = PriceHistory(130, weekends=False).forecast("D1", symbol="EURUSD", detail="compact")
    assert "time_of_day_adjusted" not in daily


def test_an_ensemble_converts_its_own_result_into_a_distance(market):
    params = {"methods": ["adaptive", "rolling_std"]}
    answer = market.forecast(horizon=6, method="ensemble", params=params, detail="compact")
    assert list(answer)[:len(SHORT) - 2] == SHORT[:-2]
    assert answer["expected_move"] == pytest.approx(answer["last_price"] * answer["volatility_horizon"], rel=5e-3)
    parts = {"method", "volatility_per_bar", "volatility_annualized", "volatility_horizon"}
    assert [set(row) for row in answer["components"]] == [parts, parts]


def test_the_distance_starts_from_the_real_price():
    """Denoising replaces the prices that the estimate is made from, but nobody can trade at them."""
    frame = PriceHistory(60).bars("H1")
    frame.loc[frame.index[-1], "close"] = 101.06794000000001  # as MT5 may deliver 101.06794
    answer = frame_forecast(frame, denoise={"method": "ema", "params": {"span": 20}}, detail="compact")
    assert answer["last_price"] == 101.06794
