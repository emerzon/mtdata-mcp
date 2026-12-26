"""Odds of reaching one price level."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.barriers_probabilities import (
    forecast_barrier_closed_form,
    forecast_barrier_hit_probabilities,
)
from mtdata.forecast.monte_carlo import gbm_single_barrier_upcross_prob

from ._helpers import RESEARCH, SHARED, by_the_clock, walk


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("distance", [0.004, -0.004])
def test_it_agrees_with_a_pair_whose_other_level_is_far_away(market, direction, distance):
    """It started at the entry side of the quote and missed the way across the spread."""
    market(walk(1500, seed=1, growth=2e-4), bid=100, ask=100.05)
    entry = 100.05 if direction == "long" else 100
    level = round(entry * (1 + distance), 4)
    single = forecast_barrier_closed_form("EURUSD", horizon=12, direction=direction, barrier=level)
    target = (direction == "long") == (distance > 0)
    far = 1e4 if distance < 0 else 1e-2
    levels = {"tp_abs": level, "sl_abs": far} if target else {"tp_abs": far, "sl_abs": level}
    pair = forecast_barrier_hit_probabilities("EURUSD", horizon=12, direction=direction, **levels)
    assert single["prob_hit"] == pytest.approx(pair["prob_tp_first" if target else "prob_sl_first"])
    assert single["simulation_reference_price"] == pair["simulation_reference_price"] == (100 if direction == "long" else 100.05)
    assert single["reference_price"] == entry


def test_it_takes_the_same_settings_as_the_pair_tool(market):
    market(walk(1500, seed=1, growth=2e-4))
    levels = {"tp_abs": 101, "sl_abs": 1}
    for params in ({}, {"drift_mode": "zero"}, {"drift_shrinkage": 0}, {"volatility_mode": "historical"}, {"mu": 0.3, "sigma": 0.2}):
        single = forecast_barrier_closed_form("EURUSD", barrier=101, params=params, **RESEARCH)
        pair = forecast_barrier_hit_probabilities("EURUSD", params=params, **levels, **RESEARCH)
        assert single["prob_hit"] == pytest.approx(pair["prob_tp_first"])
        assert single["volatility_pct_per_bar"] == pytest.approx(pair["volatility_pct_per_bar"])
        assert single["trend_pct_per_bar"] == pytest.approx(pair["trend"]["used_pct_per_bar"])
    refused = forecast_barrier_closed_form("EURUSD", barrier=101, params={"n_sims": 100, "drift": "zero"}, **RESEARCH)
    assert refused["error_code"] == "unknown_parameter" and refused["unknown_keys"] == ["drift", "n_sims"]


def test_more_volatility_is_no_trend_of_its_own(market):
    market(walk(1000))
    calm, wild = (
        forecast_barrier_closed_form("BTCUSD", barrier=120, params=params, **RESEARCH) for params in ({}, {"sigma": 2.0})
    )
    assert wild["trend_pct_per_bar"] == pytest.approx(calm["trend_pct_per_bar"])
    assert wild["sigma_annual"] == pytest.approx(2.0) and wild["prob_hit"] > calm["prob_hit"]


@pytest.mark.parametrize(("last_hour", "level"), [(11, 101), (23, 100.2)])
def test_the_yearly_numbers_of_an_answer_give_the_same_odds_again(market, last_hour, level):
    """A given sigma stands for an average bar. The answer named the volatility of the coming hours: for US500 before New
    York opens, a level with odds of 30% had 52% with that number."""
    market(by_the_clock(last_hour))
    first = forecast_barrier_closed_form("BTCUSD", barrier=level, **RESEARCH)
    yearly = {"mu": first["mu_annual"], "sigma": first["sigma_annual"]}
    again = forecast_barrier_closed_form("BTCUSD", barrier=level, params=yearly, **RESEARCH)
    assert 0.01 < first["prob_hit"] < 0.99 and again["prob_hit"] == pytest.approx(first["prob_hit"])
    assert (again["mu_annual"], again["sigma_annual"]) == pytest.approx(tuple(yearly.values()))


@pytest.mark.parametrize(("factor", "side"), [(1.0, "at_spot"), (1.05, "upper"), (0.95, "lower")])
def test_the_side_of_the_level(market, factor, side):
    market(walk())
    result = forecast_barrier_closed_form("EURUSD", barrier=100 * factor, direction="short", **RESEARCH)
    assert result["barrier_side"] == side and result["direction"] == "short"
    if side == "at_spot":
        assert result["prob_hit"] == 1 and result["already_hit"] is True
    else:
        assert result["prob_hit"] < 0.1 and "already_hit" not in result


def test_a_year_has_the_hours_that_a_symbol_trades(market):
    history = walk()
    market(history[pd.to_datetime(history["time"], unit="s").dt.weekday < 5])
    result = forecast_barrier_closed_form("EURUSD", barrier=101, **RESEARCH)
    assert (result["bars_per_year"], result["annualization_basis"]) == (6240, "260_fx_weekdays_24h")
    times = [
        (day + pd.Timedelta(hours=13 + hour)).timestamp() for day in pd.date_range("2026-08-10", periods=5, freq="D") for hour in range(7)
    ]
    market(pd.DataFrame({"time": times, "close": np.linspace(340.0, 350.0, len(times))}))
    stock = forecast_barrier_closed_form("TSLA.NAS", barrier=360, params={"mu": 0, "sigma": 0.4}, as_of="2026-08-14T20:30:00Z")
    assert (stock["bars_per_year"], stock["annualization_basis"]) == (1764, "252_trading_days_observed_session")


def test_the_past_does_not_look_at_the_quote(market, monkeypatch):
    market(walk())
    monkeypatch.setattr(f"{SHARED}._live_reference_time_context", lambda symbol: pytest.fail("asked for a quote"))
    result = forecast_barrier_closed_form("EURUSD", barrier=101, **RESEARCH)
    assert result["reference_price"] == 100 and result["reference_price_source"] == "close"
    assert result["execution_blockers"] == ["live_reference_quote_not_used"]


@pytest.mark.parametrize(("changes", "words"), [
    ({"direction": "sideways"}, "Invalid direction"), ({"barrier": 0}, "positive barrier"), ({"timeframe": "H7"}, "Invalid timeframe"),
    ({"params": {"sigma": -1}}, "volatility must be"),
])
def test_nonsense_is_refused(market, changes, words):
    market(walk())
    assert words in forecast_barrier_closed_form("EURUSD", **{"barrier": 101, **changes})["error"]


def test_a_level_behind_the_price_is_already_reached():
    assert gbm_single_barrier_upcross_prob(s0=1.0, barrier=0.5, mu=0.0, sigma=0.2, T=1.0) == 1
