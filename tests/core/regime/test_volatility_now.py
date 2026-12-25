"""Methods that say how volatile a market is now."""

import pytest

from ._market import Market, steps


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
    assert series["times"][-1] == market.opened(299)
    assert len(series["times"]) == len(series["volatility_pct"]) == 300


def test_garch_says_how_many_bars_it_needs():
    answer = Market(steps((300, 1e-3))).ask("garch", lookback=50)
    assert answer["error_code"] == "insufficient_data"
    assert answer["error"] == "garch needs at least 101 bars; there are 51."


def test_garch_mentions_a_fit_that_did_not_settle(monkeypatch):
    from mtdata.core.regime import answers

    real = answers.garch_state
    monkeypatch.setattr(answers, "garch_state", lambda *given: real(*given)._replace(converged=False))
    answer = Market(steps((300, 1e-3))).ask("garch", lookback=300)
    assert "stopped before it had settled" in answer["warnings"][0]["message"]


@pytest.mark.parametrize("params", [{"n_states": 3}, {"vol_threshold": 0.01}])
def test_garch_has_no_tiers_to_set(params):
    answer = Market(steps((300, 1e-3))).ask("garch", params=params)
    assert answer["error_code"] == "unknown_parameter"
    assert answer["valid_keys"][-2:] == ["p_order", "q_order"]
