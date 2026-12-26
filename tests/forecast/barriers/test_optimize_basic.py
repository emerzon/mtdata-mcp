"""What a search for TP/SL levels returns."""

import inspect
import time

import numpy as np
import pytest

from mtdata.forecast.barrier_settings import OBJECTIVES, ROBUST_OBJECTIVES
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import FREE, RESEARCH, SHARED, bars, pair_table, walk

RISING = {"seed": 1, "growth": 4e-4}


def _search(**request):
    params = {**FREE, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", params=params, **{**RESEARCH, **request})


def test_public_parameters():
    parameters = inspect.signature(forecast_barrier_optimize).parameters
    assert {"symbol", "method", "mode", "objective", "params", "top_k", "entry"} <= parameters.keys()
    assert not {"denoise", "return_grid", "output_mode", "concise"} & parameters.keys()


def test_the_seed_has_no_say_in_the_default_search(market):
    """One seed in three used to sell a losing pair as viable, and each chose another pair."""
    market(walk(1500))
    results = [_search(params={"seed": seed, "n_sims": count}) for seed, count in ((1, 100), (2, 10_000))]
    assert results[0]["best"] == results[1]["best"]
    assert results[0]["ranked_candidates"] == results[1]["ranked_candidates"]
    assert results[0]["calculation"] == "exact" and "seed" not in results[0]
    note = [text for text in results[0]["warnings"] if "had no effect" in text]
    assert note == ["n_sims and seed had no effect, because mc_gbm_bb is calculated exactly."]
    assert "warnings" not in _search()


def test_the_default_search_is_fast(market):
    market(walk(2000))
    started = time.perf_counter()
    _search(horizon=60, params={"search_profile": "long"})
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("objective", [name for name in OBJECTIVES if name not in ROBUST_OBJECTIVES])
def test_pairs_are_ranked_by_the_objective(market, objective):
    market(walk(1500, **RISING))
    result = _search(objective=objective, params={"viable_only": False})
    table = pair_table(result)
    metric = -table.prob_sl_first if objective == "min_loss_prob" else table[objective]
    assert (np.diff(metric) <= 1e-12).all()
    assert result["objective"] == objective


def test_equal_pairs_keep_the_order_of_their_distances(market):
    market(bars(np.full(200, 100.0)))
    table = pair_table(_search(objective="prob_resolve", params={"viable_only": False, "tp_min": 1, "tp_max": 2, "sl_min": 1, "sl_max": 2}))
    assert table[["tp", "sl"]].round(6).apply(tuple, axis=1).is_monotonic_increasing


def test_only_viable_pairs_are_listed_unless_all_are_asked_for(market):
    frame = walk(1500, **RISING)
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last)
    some, every = (
        _search(as_of=None, params={"viable_only": only, "spread_bps": 8, "min_barrier_multiplier": 0}) for only in (True, False)
    )
    assert 0 < some["candidates_viable"] < some["candidates_evaluated"] == 63
    assert len(some["ranked_candidates"]) == some["candidates_viable"]
    assert len(every["ranked_candidates"]) == 63
    assert some["best"] == every["best"] and some["best"]["viable"]
    assert some["status"] == "ok" and some["recommendation"] == "review"
    assert len(_search(top_k=2, params={"viable_only": False})["ranked_candidates"]) == 2


def test_the_best_viable_pair_wins_over_a_higher_ranked_one_that_loses(market):
    """By the chance to win, narrow targets rank first, although most of them do not pay the costs."""
    frame = walk(1500, **RISING)
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last)
    result = _search(as_of=None, objective="prob_tp_first", params={"spread_bps": 8, "min_barrier_multiplier": 0, "viable_only": False})
    assert result["best"]["viable"] and result["best"]["ev"] > 0
    assert result["ranked_candidates"][0]["ev"] < 0


def test_a_market_without_a_viable_pair_shows_the_least_bad_one(market):
    market(walk(1500))
    result = _search(params={"spread_bps": 5})
    assert (result["status"], result["recommendation"]) == ("non_viable", "avoid")
    best = result["best"]
    assert best["viable"] is False and best["tp_price"] > result["reference_price"] > best["sl_price"]
    assert best["ev"] == max(row["ev"] for row in _search(params={"spread_bps": 5, "viable_only": False})["ranked_candidates"])
    assert result["ranked_candidates"] == [] and result["candidates_viable"] == 0
    # The reason is that of this pair, not of the market as a whole.
    assert f"{abs(best['ev']):.2g}"[:4] in result["status_reason"]


def test_levels_and_results_start_from_the_side_of_the_quote_that_trades(market):
    frame = walk(400, last=1.2)
    market(frame, bid=1.2343, ask=1.2345)
    levels = {"tp_min": 0.5, "tp_max": 0.5, "sl_min": 0.5, "sl_max": 0.5, "spread_bps": None}
    long = _search(as_of=None, params=levels)
    assert (long["reference_price"], long["simulation_reference_price"]) == (1.2345, 1.2343)
    assert (long["best"]["tp_price"], long["best"]["sl_price"]) == pytest.approx((1.2407, 1.2283))
    assert long["reference_price_source"] == "live_tick_ask" and long["usable_for_live_trading"]
    short = _search(as_of=None, direction="short", params=levels)
    assert (short["reference_price"], short["simulation_reference_price"]) == (1.2343, 1.2345)
    assert (short["best"]["tp_price"], short["best"]["sl_price"]) == pytest.approx((1.2281, 1.2405))


def test_an_old_quote_blocks_the_recommendation(market):
    frame = walk(1500, **RISING)
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last, reference_usable_for_live=False, reference_price_stale=True)
    result = _search(as_of=None)
    assert result["status"] == "ok" and result["recommendation"] == "avoid"
    assert result["execution_blockers"] == ["reference_quote_not_live"]
    assert result["reference_price_source"] == "last_tick_ask"
    assert "reference_quote_not_live" in [warning.get("code") for warning in result["warnings"]]


def test_past_analysis_does_not_look_at_the_quote(market, monkeypatch):
    market(walk())
    monkeypatch.setattr(f"{SHARED}._live_reference_time_context", lambda symbol: pytest.fail("asked for a quote"))
    for request in (RESEARCH, {"as_of": None, "end": "2025-01-01"}, {"as_of": None, "params": {"live_price": False}}):
        result = _search(**request)
        assert result["reference_price_source"] == "close"
        assert result["execution_blockers"] == ["live_reference_quote_not_used"]


def test_a_simulated_method_reports_paths_seed_and_errors(market):
    market(walk(1500))
    result = _search(method="mc_gbm", params={"n_sims": 400, "seed": 2**32 + 9})
    assert (result["calculation"], result["n_sims"], result["seed"]) == ("simulated", 400, 9)
    assert result["best"]["ev_se"] > 0 and result["best"]["prob_se"] > 0
    assert any("only check simulated closes" in text for text in result["warnings"])
    # Without a seed, the same request repeats its paths even while the quote moves.
    seeds = []
    for quote in (100.0, 100.01):
        market(walk(1500), bid=quote, ask=quote)
        seeds.append(_search(as_of=None, method="mc_gbm", params={"n_sims": 50})["seed"])
    assert seeds[0] == seeds[1]


def test_finer_steps_never_make_the_best_pair_worse(market):
    market(walk(1500, **RISING))
    coarse, fine = (_search(params={"refine": refine, "viable_only": False}) for refine in (False, True))
    assert fine["candidates_evaluated"] > coarse["candidates_evaluated"]
    assert fine["best"]["ev"] >= coarse["best"]["ev"]
    config = coarse["search_config"]
    assert pair_table(fine).sl.between(config["sl_range"][0] * 0.99, config["sl_range"][1] * 1.01).all()


def test_the_history_is_loaded_once_and_long_enough(market):
    state = market(walk(3000))
    _search()
    _search(method="ensemble", params={"n_sims": 50})
    _search(timeframe="M1")
    assert [count for count, _ in state.loads] == [2000, 2000, 40_320]
    assert state.loads[0][1] == {"as_of": "2025-01-01", "start": None, "end": None}
