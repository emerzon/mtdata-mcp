"""Calm and volatile phases: hmm, gmm, ms_ar and clustering."""

import numpy as np
import pytest

from mtdata.analytics import volatility_phases

from ._market import PHASED, Market, steps, warnings

PHASES = [(70, 1e-3), (50, 4e-3)] * 5


def switching(*last, seed=3):
    return Market(steps(*PHASES, *last), seed=seed)


@pytest.mark.parametrize("method", ["hmm", "ms_ar", "clustering"])
@pytest.mark.parametrize(("last", "label"), [([(60, 1e-3)], "calm"), ([(60, 1e-3), (60, 4e-3)], "volatile")])
def test_the_present_phase_has_a_name_and_a_beginning(method, last, label):
    market = switching(*last)
    now = market.ask(method, lookback=len(market.returns))["current_regime"]
    assert now["label"] == label
    assert now["bars"] == pytest.approx(60, abs=25)
    assert now["since"] == market.opened(-now["bars"])


def test_a_state_is_described_by_its_volatility():
    market = switching((60, 4e-3))
    answer = market.ask("hmm", lookback=660, detail="full")
    now, usual = answer["current_regime"], np.sqrt(np.mean(market.returns**2))
    assert now["volatility_pct"] == pytest.approx(0.4, rel=0.15)
    assert now["volatility_vs_window"] == pytest.approx(4e-3 / usual, rel=0.15)
    assert now["volatile_probability"] > 0.9
    calm, volatile = answer["states"]
    assert (calm["label"], volatile["label"]) == ("calm", "volatile")
    assert calm["volatility_pct"] == pytest.approx(0.1, rel=0.15)
    assert calm["share_pct"] + volatile["share_pct"] == pytest.approx(100, abs=0.2)
    assert calm["typical_bars"] > 25


@pytest.mark.parametrize("method", PHASED)
def test_no_state_is_called_bullish_or_bearish(method):
    """A state had a direction in 20% of the windows, and in 24% after the returns had been shuffled."""
    market = Market(steps(*PHASES), drift=0.2)
    text = str(market.ask(method, detail="full"))
    for word in ("bullish", "bearish", "trending", "interpretation", "reliability", "confidence"):
        assert word not in text


@pytest.mark.parametrize("method", ["hmm", "gmm"])
def test_the_number_of_states_is_a_maximum(method):
    """Two clearly different states were called "unidentifiable" in 98% of the windows, because three had been asked for."""
    answer = switching((40, 4e-3)).ask(method, lookback=640, params={"n_states": 4}, detail="full")
    labels = [state["label"] for state in answer["states"]]
    assert labels in (["calm", "volatile"], ["calm", "normal", "volatile"])
    assert answer["current_regime"]["label"] in labels


def test_only_a_single_state_is_no_regime():
    answer = Market(steps((500, 1e-3))).ask("hmm", params={"n_states": 3})
    assert answer["current_regime"] == {"label": "no_regimes_found", "volatility_pct": pytest.approx(0.1, rel=0.1)}
    assert "One state describes these 500 bars as well as several" in answer["note"]
    assert "states_last" not in answer and "previous_regimes" not in answer


def test_the_answer_says_whether_phases_last():
    market = switching((40, 1e-3))
    lasting = market.ask("hmm", lookback=640)
    assert lasting["states_last"] is True
    assert "Set end to a past time" in lasting["note"]
    shuffled = Market(np.random.default_rng(1).permutation(market.sizes)).ask("hmm", lookback=640)
    if shuffled["current_regime"]["label"] != "no_regimes_found":
        assert shuffled["states_last"] is False
        assert "form no phases that last" in shuffled["note"]


def test_few_bars_rarely_show_whether_phases_last():
    """Of monthly bars, a broker may have 200."""
    assert "200 bars are few to find phases that last" in warnings(switching().ask("hmm", lookback=200))
    assert "are few" not in warnings(switching().ask("hmm", lookback=500))


def test_a_phase_is_not_expected_to_outlast_the_window():
    """The chance that a state goes on can be nearly 1. Here, a phase would usually last 6.5 million bars."""
    market = Market(steps((300, 1e-3), (300, 5e-3)), seed=2)
    assert market.ask("hmm", lookback=600)["current_regime"]["typical_bars"] == 600


def test_the_earlier_phases_are_listed_up_to_the_present_one():
    market = switching((40, 1e-3))
    short, full = (market.ask("hmm", lookback=640, detail=detail) for detail in ("compact", "full"))
    assert len(short["previous_regimes"]) == 3
    assert short["previous_regimes"] == full["previous_regimes"][-3:]
    assert len(full["previous_regimes"]) == full["total_regimes"] - 1
    assert market.ask("hmm", lookback=640, max_regimes=5)["previous_regimes"] == full["previous_regimes"][-5:]
    bars = sum(row["bars"] for row in full["previous_regimes"]) + full["current_regime"]["bars"]
    assert bars == full["analysis_window"]["bars"] == short["bars_analyzed"] == 640


def test_a_new_phase_is_announced_before_it_counts():
    """The label was quiet with a confidence of 0.91 while the model was sure of the volatile state."""
    market = switching((60, 1e-3), (2, 2e-2))
    answer = market.ask("hmm", lookback=660, min_regime_bars=8)
    assert answer["current_regime"]["label"] == "calm"
    assert answer["current_regime"]["volatile_probability"] > 0.95
    text = "The newest bar looks volatile. The label changes after 8 bars in a row that do not look calm, so far"
    assert text in warnings(answer)
    assert market.ask("hmm", lookback=660, min_regime_bars=1)["current_regime"]["label"] == "volatile"


@pytest.mark.parametrize(("timeframe", "wait"), [("H1", 4), ("M5", 12)])
def test_gmm_recognizes_volatile_phases(timeframe, wait):
    """It waited for as many volatile bars in a row, which hardly ever come. So nearly every answer was calm."""
    market = Market(steps(*PHASES, (60, 4e-3)), timeframe=timeframe, seed=3)
    answer = market.ask("gmm", lookback=660, detail="full", include_series=True)
    assert answer["params_used"]["min_regime_bars"] == wait
    assert answer["current_regime"]["label"] == "volatile"
    assert answer["current_regime"]["volatile_probability"] > 0.9
    found = np.array(answer["series"]["state"]) == "volatile"
    assert np.mean(found == (market.sizes == 4e-3)) > 0.9


def test_one_more_bar_keeps_names_and_numbers():
    """States were numbered by their average return, so the number of the same bar changed with every ninth new bar."""
    market = switching((60, 1e-3))
    states = [market.until(bar).ask("hmm", lookback=500, detail="full")["states"] for bar in range(-12, 0)]
    assert {tuple(state["label"] for state in rows) for rows in states} == {("calm", "volatile")}
    assert all(calm["volatility_pct"] < volatile["volatility_pct"] for calm, volatile in states)


def test_m1_bars_of_a_calm_pair_have_a_state():
    """The features took the variance of such returns for zero. Half of the answers on M1 had no present regime."""
    market = Market(1e-2 * steps(*PHASES, (60, 4e-3)), timeframe="M1", seed=3)
    answer = market.ask("clustering", lookback=600)
    assert answer["current_regime"]["label"] == "volatile"
    assert answer["current_regime"]["volatility_pct"] < 0.01


def test_clustering_needs_some_complete_windows():
    """The error was "Item wrong length 660 instead of 0", which helps nobody."""
    answer = switching((60, 1e-3)).ask("clustering", lookback=660, params={"window_size": 700})
    assert (answer["error_code"], answer["error"]) == (
        "insufficient_data", "clustering needs at least 720 bars; there are 661.",
    )


def test_bars_without_features_leave_the_present_unknown():
    market = switching((40, 0.0))
    answer = market.ask("clustering", lookback=600)
    assert answer["current_regime"] == {"label": "unknown"}
    assert "their state is unknown" in warnings(answer)


@pytest.mark.parametrize("method", ["hmm", "ms_ar", "clustering"])
def test_every_bar_has_a_state_if_asked(method):
    market = switching((40, 1e-3))
    series = market.ask(method, lookback=600, detail="full", include_series=True)["series"]
    assert len(series["times"]) == len(series["state"]) == 600
    assert set(series["state"]) - {None} == {"calm", "volatile"}
    if method == "ms_ar":
        assert series["state"][0] is series["probabilities"][0] is None
    if method != "clustering":
        assert sum(series["probabilities"][-1]) == pytest.approx(1, abs=2e-4)


def test_a_fit_that_did_not_settle_is_mentioned():
    answer = switching((40, 1e-3)).ask("ms_ar", lookback=600, params={"maxiter": 1})
    assert "stopped before it had settled" in warnings(answer)


def test_smoothed_inference_knows_the_later_bars(monkeypatch):
    asked = []
    real = volatility_phases.hidden_markov
    monkeypatch.setattr(volatility_phases, "hidden_markov", lambda *given: asked.append(given[2]) or real(*given))
    switching().ask("hmm", params={"inference": "smoothed"})
    assert asked == ["smoothed"]
