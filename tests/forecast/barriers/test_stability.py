"""How much the answer depends on the stretch of history that a model learns from."""

import numpy as np
import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import RESEARCH, bars, walk


@pytest.mark.parametrize("method", ["mc_gbm_bb", "mc_gbm"])
def test_the_window_of_all_bars_repeats_the_answer(market, method):
    market(walk(500, seed=42, sigma=0.001))
    result = forecast_barrier_optimize(
        "BTCUSD", method=method, **RESEARCH,
        params={"calibration_windows": [100, 500], "n_sims": 150, "n_seeds": 3, "seed": 13, "tp_steps": 2, "sl_steps": 2},
    )
    windows = result["stability"]["windows"]
    assert [window["bars"] for window in windows] == [100, 500]
    best = [result["best"][f"prob_{name}"] for name in ("tp_first", "sl_first", "no_hit")]
    short, full = ([window[f"prob_{name}"] for name in ("tp_first", "sl_first", "no_hit")] for window in windows)
    assert full == pytest.approx(best) and short != pytest.approx(best)


def test_a_trend_that_turned_flips_the_odds(market):
    market(bars(np.exp(np.cumsum([0.003] * 400 + [-0.003] * 100))))
    result = forecast_barrier_hit_probabilities(
        "BTCUSD", tp_pct=1, sl_pct=1, params={"calibration_windows": [100, 500], "drift_mode": "historical"}, **RESEARCH,
    )
    stability = result["stability"]
    assert not stability["direction_consistent"] and stability["probability_range"] > 0.8
    assert stability["classification"] == "highly_unstable"
    assert stability["windows"][-1]["prob_tp_first"] == pytest.approx(result["prob_tp_first"])


@pytest.mark.parametrize(("params", "words"), [
    ({"calibration_windows": [100]}, "2–10 distinct integers"), ({"calibration_windows": [100, 5000]}, "needs 5000 bars"),
    ({"calibration_windows": [100, 200], "stability_thresholds": [0.2, 0.1, 0.3]}, "three increasing fractions"),
])
def test_impossible_windows_are_refused(market, params, words):
    market(walk())
    assert words in forecast_barrier_hit_probabilities("BTCUSD", tp_pct=1, sl_pct=1, params=params, **RESEARCH)["error"]


def test_enough_bars_are_loaded_for_the_longest_window(market):
    state = market(walk(6000))
    forecast_barrier_hit_probabilities("BTCUSD", tp_pct=1, sl_pct=1, params={"calibration_windows": [100, 5000]}, **RESEARCH)
    assert state.loads[0][0] == 5000
