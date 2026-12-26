"""What the tools show at each level of detail."""

import json
import math

import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import (
    forecast_barrier_closed_form,
    forecast_barrier_hit_probabilities,
)
from mtdata.forecast.requests import (
    BarrierEntry,
    ForecastBarrierOptimizeRequest,
    ForecastBarrierProbRequest,
)
from mtdata.forecast.use_cases.barrier_answers import rounded
from mtdata.forecast.use_cases.barriers import (
    run_forecast_barrier_optimize,
    run_forecast_barrier_prob,
)
from mtdata.utils.minimal_output import format_result_minimal

from ._helpers import walk

PAIR = {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.4}


@pytest.fixture(autouse=True)
def quoted_market(market):
    frame = walk(1500, last=1.1)
    market(frame, bid=1.1, ask=1.1001, tick=0.00001)


def _pair(barrier=None, **request):
    return run_forecast_barrier_prob(
        ForecastBarrierProbRequest(symbol="EURUSD", barrier=barrier or PAIR, **request),
        barrier_hit_probabilities_impl=forecast_barrier_hit_probabilities,
        barrier_closed_form_impl=forecast_barrier_closed_form,
    )


def _search(**request):
    return run_forecast_barrier_optimize(
        ForecastBarrierOptimizeRequest(symbol="EURUSD", **request),
        parse_kv_or_json=lambda value: value or {}, barrier_optimize_impl=forecast_barrier_optimize,
    )


@pytest.mark.parametrize("tool", [_pair, _search])
def test_a_client_that_fills_in_all_fields_still_gets_the_present_spread(tool):
    """The published default was 0, which is a spread of its own: that of an order that costs nothing."""
    order = {"type": "buy_limit", "price": 1.099, "expiry_bars": 4}
    fields = {name: field.default for name, field in BarrierEntry.model_fields.items()}

    answer = tool(entry={**fields, **order})

    assert answer["entry"] == {**order, "spread": pytest.approx(0.0001)}


def _lines(answer):
    return len(json.dumps(answer, indent=1).splitlines())


def _numbers(value):
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, list):
        return [number for item in value for number in _numbers(item)]
    return [value] if isinstance(value, float) else []


def test_a_short_answer_says_what_matters_first():
    pair, search = _pair(), _search()
    assert list(pair)[5:9] == ["recommendation", "verdict", "ev_pct", "ev_without_trend_pct"]
    assert list(search)[5:9] == ["status", "status_reason", "recommendation", "best"]
    assert _lines(pair) <= 36 and _lines(search) <= 45
    assert list(search["best"])[:5] == ["viable", "tp", "sl", "tp_price", "sl_price"]
    assert set(search["trend"]) == {"used_pct_per_bar", "needed_pct_per_bar", "past_pct_per_bar", "past_t_value"}
    assert search["trading_costs"] == {
        "cost_per_trade": 0.01309, "spread_source": "live_quote", "assumed": ["commission", "slippage"],
    }
    assert pair["ev_basis"] == "after all costs; commission and slippage are assumed"


@pytest.mark.parametrize(("barrier", "shown"), [
    (PAIR, {"barrier_unit": "pct", "tp_pct": 0.5, "sl_pct": 0.4}),
    ({"unit": "pips", "take_profit": 50, "stop_loss": 40}, {"barrier_unit": "pips", "tp_pips": 50, "sl_pips": 40}),
    ({"unit": "ticks", "take_profit": 500, "stop_loss": 400}, {"barrier_unit": "ticks", "tp_ticks": 500, "sl_ticks": 400}),
    ({"unit": "price", "take_profit": 1.105, "stop_loss": 1.096}, {"barrier_unit": "price"}),
])
def test_the_pair_names_the_unit_of_its_distances(barrier, shown):
    """Pips were labelled as percent."""
    for detail in ("compact", "standard", "full"):
        answer = _pair(barrier, detail=detail)
        names = {name: value for name, value in answer.items() if name.startswith(("tp_", "sl_", "barrier_"))}
        given = {name: value for name, value in names.items() if name not in ("tp_price", "sl_price", "tp_hit_prob_by_t", "sl_hit_prob_by_t")}
        assert given == shown


@pytest.mark.parametrize("mode", ["pct", "ticks", "pips"])
def test_the_search_has_one_field_for_the_unit(mode):
    for detail in ("compact", "standard", "full"):
        answer = _search(mode=mode, detail=detail)
        assert answer["distance_unit"] == mode
        text = json.dumps(answer)
        for other in ("barrier_unit", "barrier_mode", "cost_unit", "probability_unit", '"mode"'):
            assert other not in text


def test_every_number_is_rounded():
    for answer in (_pair(detail="full"), _search(detail="full"), _pair({"level": 1.105}, method="closed_form", detail="full")):
        for number in _numbers(answer):
            assert number == round(number, 5) or number == float(f"{number:.4g}")


def test_rounded_odds_still_add_up():
    row = rounded({"prob_tp_first": 0.33335, "prob_sl_first": 0.33335, "prob_no_hit": 0.3333, "ev": math.nan, "rr": 1.23456})
    assert row["prob_tp_first"] + row["prob_sl_first"] + row["prob_no_hit"] == pytest.approx(1, abs=1e-12)
    assert row["ev"] is None and row["rr"] == 1.235
    # Without costs, "-0.0" and "3.4e-15" were given as the result of a trade.
    assert str(rounded({"ev": -0.0, "used_pct_per_bar": 3.4e-15, "kelly": -2e-7})) == str(
        {"ev": 0.0, "used_pct_per_bar": 0.0, "kelly": -2e-7}
    )


def test_prices_keep_the_digits_of_the_symbol():
    row = rounded({"price_precision": 3, "tp_price": 151.234567, "best": {"sl_price": 149.99951}, "data_as_of_epoch": 1.7e9 + 1})
    assert row == {"price_precision": 3, "tp_price": 151.235, "best": {"sl_price": 150.0}, "data_as_of_epoch": 1.7e9 + 1}
    assert rounded({"price_precision": 0, "tp_price": 100.9})["tp_price"] == 101


def test_more_detail_adds_and_never_changes():
    for tool in (_pair, _search):
        compact, standard, full = (tool(detail=detail) for detail in ("compact", "standard", "full"))
        assert compact.keys() - {"objective"} <= standard.keys() <= full.keys()
        for name in compact.keys() - {"best", "trend", "trading_costs", "ranked_candidates"}:
            assert compact[name] == standard[name] == full[name]
        assert (standard["detail"], full["detail"]) == ("standard", "full")
    assert "tp_hit_prob_by_t" not in _pair(detail="standard") and len(_pair(detail="full")["tp_hit_prob_by_t"]) == 12
    assert _pair(detail="standard")["time_to_tp_bars"].keys() == {"mean", "median"}


def test_other_pairs_are_listed_on_request():
    assert "ranked_candidates" not in _search(candidate_filter="all")
    listed = _search(candidate_filter="all", top_k=3)["ranked_candidates"]
    assert len(listed) == 3
    standard = _search(candidate_filter="all", detail="standard")["ranked_candidates"]
    full = _search(candidate_filter="all", detail="full")["ranked_candidates"]
    assert (len(standard), len(full)) == (10, 63)
    # A table for reading has the columns that matter, the full one has everything that pairs can be ranked by.
    assert set(standard[0]) < set(full[0]) and {"utility", "profit_factor", "kelly_cond"} <= set(full[0])
    assert "equity" in _search(detail="full")["column_note"]


def test_a_short_answer_contains_what_was_asked_for():
    """Settings whose only result was left out seemed to do nothing."""
    assert "kelly" in _search(objective="kelly")["best"] and "kelly" not in _search()["best"]
    robust = _search(objective="robust_ev", top_k=2, candidate_filter="all")
    assert robust["best"]["robust_ev"] == robust["ranked_candidates"][0]["robust_ev"]
    assert "boundary_analysis" not in _search()
    assert "better_beyond" in _search(params={"boundary_expansion": 0.2, "tp_max": 0.2})["boundary_analysis"]


@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_the_pairs_of_a_pareto_search_are_shown(detail):
    pytest.importorskip("optuna")
    goals = {"ev": "maximize", "t_hit_resolve_mean": "minimize"}
    params = {"optimizer": "optuna", "n_trials": 10, "optuna_pareto": True, "optuna_pareto_objectives": goals}
    front = _search(params=params, detail=detail)["pareto_front"]
    assert front and all({"tp_price", "sl_price", *goals} <= row.keys() for row in front)


def test_an_order_that_never_fills_has_a_short_answer():
    order = {"type": "sell_limit", "price": 2, "expiry_bars": 2}
    for tool in (_pair, _search):
        answer = tool(entry=order, direction="short")
        assert answer["status"] == "no_fills" and answer["prob_fill"] == 0 and _lines(answer) <= 36


def test_a_level_is_answered_by_the_closed_form():
    for method in (None, "auto", "closed_form"):
        answer = _pair({"kind": "single_price", "level": 1.105}, method=method)
        assert answer["method"] == "closed_form" and 0 < answer["prob_hit"] < 1
        assert ("auto_reason" in answer) == (method == "auto")
        assert _lines(answer) <= 25


def test_settings_reach_the_model_once():
    trend = _pair(mu=0.5)["trend"]["used_pct_per_bar"]
    # The made-up market trades on weekends, too, so a year has 8,760 hours.
    assert trend == pytest.approx(100 * (0.5 / 8760 + _pair(detail="full")["volatility_pct_per_bar"]**2 / 2e4), rel=1e-3)
    assert _pair({"kind": "single_price", "level": 1.105}, params={"drift_mode": "zero"})["trend_pct_per_bar"] == 0
    assert "only once" in _pair(mu=0.5, params={"mu": 0.2})["error"]
    assert _pair(method="heston", mu=0.5, params={"n_sims": 100})["trend"]["used_pct_per_bar"] > 0
    assert _pair(method="heston", sigma=0.5)["unknown_keys"] == ["sigma"]


def test_costs_are_charged_per_fill():
    """The odds of one pair knew only the spread, and refused every other cost."""
    given = {"commission_bps_per_side": 0.3, "slippage_bps": 0.5}
    pair, search = _pair(detail="standard", **given), _search(detail="standard", **given)
    # The numbers of a search are in its distance_unit, those of a pair always in percent.
    for costs, unit in ((pair["trading_costs"], "_pct"), (search["trading_costs"], "")):
        assert (costs[f"commission{unit}"], costs[f"slippage{unit}"]) == (0.006, 0.01) and "assumed" not in costs
    in_pips = _pair({"unit": "pips", "take_profit": 30, "stop_loss": 20}, detail="standard", **given)
    assert in_pips["barrier_unit"] == "pips" and in_pips["trading_costs"] == pair["trading_costs"]
    assert set(pair["trading_costs"]) == {
        "cost_per_trade_pct", "spread_pct", "commission_pct", "slippage_pct", "spread_source",
    }
    assert pair["ev_basis"] == "after all costs"
    for name, value in given.items():
        with pytest.raises(ValueError, match=f"{name} requires a TP/SL pair"):
            _pair({"kind": "single_price", "level": 1.105}, **{name: value})


def test_smoothed_prices_are_no_longer_offered():
    """Smoothing made levels look out of reach and the odds much worse."""
    for request, extra in ((ForecastBarrierProbRequest, {"barrier": PAIR}), (ForecastBarrierOptimizeRequest, {})):
        with pytest.raises(ValueError, match="denoise was removed; use real prices"):
            request(symbol="EURUSD", denoise="ema", **extra)


def test_the_text_output_shows_the_same_answer():
    for answer in (_pair(), _search(top_k=2)):
        text = format_result_minimal(answer)
        for field in answer:
            assert f"{field}:" in text or f"{field}[" in text
    failed = {"success": False, "error": "No.", "error_code": "invalid_input", "remediation": "Do this."}
    text = format_result_minimal(failed)
    assert "error_code: invalid_input" in text and "remediation: Do this." in text


def test_the_past_shows_the_window_with_more_detail():
    answer = _search(as_of="2025-01-01", detail="standard")
    assert answer["analysis_time_window"]["as_of"] == "2025-01-01"
    assert _search(as_of="2025-01-01")["data_as_of"]
