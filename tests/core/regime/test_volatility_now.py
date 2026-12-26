"""Methods that say how volatile a market is now: rule_based, with its trend, and garch."""

import numpy as np
import pytest

from mtdata.core.regime import answers

from ._market import Market, steps, warnings


@pytest.mark.parametrize(("size", "label"), [(3e-4, "calm"), (3e-3, "volatile")])
def test_the_default_says_how_volatile_the_market_is_now(size, label):
    """The answer was "ranging" in 92% of all windows, whatever the volatility was."""
    market = Market(steps((600, 1e-3), (20, size)))
    now = market.ask()["current_regime"]
    assert now["label"] == label
    assert now["volatility_pct"] == pytest.approx(100 * np.sqrt(np.mean(market.returns[-20:] ** 2)), rel=5e-3)
    assert now["percentile"] == (0 if label == "calm" else 100)


@pytest.mark.parametrize(("timeframe", "bars", "compared_with"), [
    ("H1", 900, "the 500 bars before, at any time of day"), ("D1", 900, "the 500 bars before"),
    ("D1", 300, "the 280 bars before"),
])
def test_the_answer_names_what_the_market_is_compared_with(timeframe, bars, compared_with):
    """volatility_term_structure ranks the same 20 bars otherwise, and neither answer said why."""
    now = Market(steps((bars, 1e-3)), timeframe=timeframe).ask()["current_regime"]
    assert now["compared_with"] == compared_with


def test_an_ordinary_stretch_is_normal():
    labels = [Market(steps((620, 1e-3)), seed=seed).ask()["current_regime"]["label"] for seed in range(30)]
    assert {labels.count(name) >= 4 for name in ("calm", "normal", "volatile")} == {True}


@pytest.mark.parametrize(("drift", "direction"), [(0.4, "up"), (-0.4, "down")])
def test_a_trend_has_to_go_beyond_chance(drift, direction):
    market = Market(steps((600, 1e-3)), drift=drift)
    trend = market.ask()["trend"]
    assert trend["direction"] == direction
    assert trend["move_pct"] == pytest.approx(100 * np.expm1(market.returns[-160:].sum()), rel=5e-3)
    assert abs(trend["score"]) > 2 and trend["by_chance_pct"] < 5


def test_a_random_walk_has_no_trend():
    trends = [Market(steps((600, 1e-3)), seed=seed).ask()["trend"] for seed in range(25)]
    assert sum(trend["direction"] != "none" for trend in trends) <= 4
    assert all((abs(trend["score"]) >= 2) == (trend["by_chance_pct"] < 4.55) for trend in trends if abs(trend["score"]) != 2)


@pytest.mark.parametrize(("size", "label"), [(1e-3, "calm"), (4e-3, "volatile")])
def test_garch_names_the_present_volatility(size, label):
    """The label was the tier that had lasted for four bars. It was "low_vol" in 20% of the cases with a volatility in the
    highest tier."""
    phases = [(60, 1e-3), (60, 4e-3)] * 4
    now = Market(steps(*phases, (30, size))).ask("garch", lookback=510)["current_regime"]
    assert now["label"] == label
    assert now["volatility_pct"] == pytest.approx(100 * size, rel=0.35)
    assert set(now) == {"label", "volatility_pct", "percentile"}


def test_garch_shows_its_volatility_for_every_bar_if_asked():
    market = Market(steps((300, 1e-3)))
    assert "series" not in market.ask("garch", lookback=300, detail="full")
    series = market.ask("garch", lookback=300, detail="full", include_series=True)["series"]
    assert (series["times"][0], series["times"][-1]) == (market.opened(0), market.opened(-1))
    assert len(series["times"]) == len(series["volatility_pct"]) == 300


def test_garch_mentions_a_fit_that_did_not_settle(monkeypatch):
    real = answers.garch_state
    monkeypatch.setattr(answers, "garch_state", lambda *given: real(*given)._replace(converged=False))
    assert "stopped before it had settled" in warnings(Market(steps((300, 1e-3))).ask("garch", lookback=300))


def test_garch_names_the_package_that_it_needs(monkeypatch):
    def fail(*_given):
        raise ImportError("No module named 'arch'")

    monkeypatch.setattr(answers, "garch_state", fail)
    answer = Market(steps((300, 1e-3))).ask("garch", lookback=300)
    assert answer["error_code"] == "missing_dependency"
    assert answer["error"] == "garch needs the package arch. Install it with pip install arch."
