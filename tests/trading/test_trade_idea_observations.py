import pytest
from pydantic import ValidationError

from mtdata.core.trading.ideas import run_trade_idea_compose
from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest
from tests.trading.test_trade_idea_compose import (
    _barriers,
    _forecast,
    _preview,
    _session,
    _sizing,
    _volatility,
)


def _compose(**overrides):
    sections = {
        "session": _session(), "forecast": _forecast(), "volatility": _volatility(),
        "barriers": _barriers(), "sizing": _sizing(), "preview": _preview(), **overrides,
    }
    calls = []

    def call(name, kwargs):
        calls.append(name)
        return sections[name]

    result = run_trade_idea_compose(TradeIdeaComposeRequest(symbol="EURUSD"), call_section=call)
    return result, calls


@pytest.mark.parametrize("params", [
    {"risk_pct": True}, {"horizon": True}, {"horizon": "2.0000000000000001"},
    {"commission_bps_per_side": False}, {"slippage_bps": True},
    {"commission_bps_per_side": float("inf")}, {"slippage_bps": 1e308},
])
def test_trade_idea_rejects_ambiguous_or_unrepresentable_controls(params):
    with pytest.raises(ValidationError):
        TradeIdeaComposeRequest(symbol="EURUSD", **params)


@pytest.mark.parametrize("override", [
    {"bid": 1.1003}, {"bid": True}, {"spread_valid": False}, {"spread_quality": "inverted"},
    {"timestamp_in_future": True}, {"send_path_tick_fresh": False}, {"success": False},
])
def test_contradictory_session_quote_cannot_reach_sizing(override):
    session = _session()
    session["quote"].update(override)
    result, calls = _compose(session=session)
    assert result["quote"]["usable_for_live_trading"] is False
    assert result["gates"]["quote_fresh"]["status"] == "fail"
    assert result["direction"] == "stand_down"
    assert "sizing" not in calls and "preview" not in calls


@pytest.mark.parametrize("override", [
    {}, {"now_tradable": False}, {"can_open_new_positions": False}, {"can_open_new_positions": 1},
    {"now_tradable": True, "market_status": "session_closed"},
    {"now_tradable": True, "execution_preconditions_allow_open": False},
    {"now_tradable": True, "trade_ready": {"execution_preconditions_met": False}},
    {"now_tradable": True, "trade_ready": {"blockers": ["no_free_margin"]}},
])
def test_trade_idea_requires_current_permission_and_session_preconditions(override):
    session = _session()
    session.pop("can_open_new_positions")
    session.update(trade_mode_allows_opening=True, **override)
    result, calls = _compose(session=session)
    assert result["gates"]["session"]["status"] == "fail"
    assert not result["idea_eligible"]
    assert "sizing" not in calls and "preview" not in calls


@pytest.mark.parametrize("override", [
    {"success": False}, {"error": "account unavailable"}, {"candidate_valid": False},
    {"sizing_eligible": False}, {"geometry_valid": False},
    {"position_sizing": {"suggested_volume": True}},
    {"position_sizing": {"suggested_volume": 1, "recommendation_status": "blocked"}},
    {"position_sizing": {"suggested_volume": 1, "candidate_valid": False}},
])
def test_failed_or_contradictory_sizing_cannot_reach_preview(override):
    result, calls = _compose(sizing={**_sizing(), **override})
    assert "sizing" in calls and "preview" not in calls
    assert result["gates"]["sizing"]["status"] == "fail"
    assert result["sizing"]["suggested_volume"] == 0
    assert not result["idea_eligible"]


def test_sizing_requires_confirmed_candidate_even_with_positive_volume():
    sizing = {"position_sizing": {"suggested_volume": .1}}
    assert "preview" not in _compose(sizing=sizing)[1]
    result, calls = _compose(sizing={**sizing, "candidate_valid": True, "sizing_eligible": True})
    assert "preview" in calls and result["idea_eligible"]


@pytest.mark.parametrize("override", [
    {"success": False}, {"error": "unavailable"}, {"dry_run": None}, {"would_send_order": True},
    {"order_sent": True}, {"validation": {}}, {"validation": {"live_submission_eligible": False}},
    {"validation": {"live_submission_eligible": True, "blockers": ["quote_stale"]}},
    {"guardrails_preview": {"would_block_live": True}}, {"live_submission_eligible": False},
    {"blockers": ["quote_not_live_ready"]}, {"validation_passed": False},
])
def test_positive_preview_flag_does_not_override_failed_checks(override):
    result, calls = _compose(preview={**_preview(), **override})
    assert "preview" in calls and result["gates"]["preview"]["status"] == "fail"
    assert result["direction"] == "stand_down" and result["sizing"]["suggested_volume"] == 0
    assert result["preview"]["preview_ok"] is result["idea_eligible"] is False


@pytest.mark.parametrize("override", [
    {"prob_tp_first": True}, {"prob_sl_first": -0.1}, {"prob_no_hit": float("nan")},
    {"prob_tp_first": 1.1}, {"prob_tp_first": .9, "prob_sl_first": .2},
    {"prob_no_hit": .1}, {"prob_unresolved": .3}, {"prob_resolve": .9},
    {"success": False, "first_hit_contribution_pct": .01},
])
def test_unusable_first_hit_probabilities_cannot_support_an_idea(override):
    result, calls = _compose(barriers={**_barriers(), **override})
    assert result["gates"]["barriers"]["status"] == "fail"
    assert "first_hit_contribution_pct" not in result["barriers"]
    assert "Barrier sketch" not in result["narrative"]
    assert "sizing" not in calls


def test_first_hit_probabilities_allow_rounding_and_neutral_ties():
    barriers = {**_barriers(), "prob_no_hit": .149999, "prob_same_bar": .05,
                "same_bar_policy": "neutral", "prob_unresolved": .2}
    result, _ = _compose(barriers=barriers)
    assert result["idea_eligible"]


@pytest.mark.parametrize("override", [
    {"direction": "short"}, {"horizon": 11}, {"horizon": "12.0000000000000001"},
])
def test_payoff_requires_matching_barrier_direction_and_horizon(override):
    result, calls = _compose(barriers={**_barriers(), **override})
    assert result["gates"]["barriers"]["status"] == "fail"
    assert "prob_tp_first" not in result["barriers"]
    assert "sizing" not in calls


@pytest.mark.parametrize("override", [
    {"success": False}, {"horizon": 1}, {"volatility_unit": "percent"},
    {"volatility_horizon": True}, {"volatility_horizon": -0.1}, {"status": "failed"},
])
def test_unusable_volatility_uses_disclosed_default_exits(override):
    result, _ = _compose(volatility={**_volatility(), **override})
    assert "volatility" in result["failed_sections"]
    assert "volatility" not in result and "volatility" not in result["lineage"]
    assert result["barriers"]["barrier_source"] == "fixed_default"
    assert result["barriers"]["tp_pct"] == pytest.approx(.4)
    assert result["barriers"]["sl_pct"] == pytest.approx(.6)


@pytest.mark.parametrize("override", [
    {"forecast_price": [1.1] * 11}, {"forecast_price": [1.1] * 11 + [True]},
    {"forecast_price": [1.1] * 11 + [0]}, {"quantity": "return"}, {"truncated": True},
    {"forecast_time": [1] * 12}, {"forecast_time": list(range(12, 0, -1))},
    {"forecast_time": [1, 2]}, {"horizon": "12.0000000000000001"},
    {"forecast": [{"value": 1.1008}]}, {"forecast": [{"value": 1.1008}] * 12},
])
def test_trade_idea_requires_one_price_per_ordered_requested_step(override):
    result, calls = _compose(forecast={**_forecast(), **override})
    assert result["gates"]["forecast"]["status"] == "fail"
    assert "suggested_direction" not in result
    assert not {"barriers", "sizing", "preview"}.intersection(calls)


def test_consistent_compact_and_full_forecasts_produce_the_same_idea():
    full = _forecast()
    rows = [{"value": price, "time": time, "step": i}
            for i, (price, time) in enumerate(zip(full["forecast_price"], full["forecast_time"]), 1)]
    full["forecast"] = rows
    compact = {k: v for k, v in full.items() if k not in ("forecast_price", "forecast_time")}
    assert _compose(forecast=full)[0]["idea_eligible"]
    assert _compose(forecast=compact)[0]["idea_eligible"]
    rows[1]["step"] = 3
    assert not _compose(forecast=full)[0]["idea_eligible"]


@pytest.mark.parametrize("bad", [
    {"lower": True}, {"lower": 1.0998}, {"upper": 1.1002},
    {"lower_price": 1.0998, "upper_price": 1.1012}, {"lower_price": None},
])
def test_all_price_bands_must_agree_even_before_the_terminal_step(bad):
    forecast = _forecast()
    rows = [{"value": p, "lower": 1.0999, "upper": 1.1012} for p in forecast["forecast_price"]]
    rows[-1]["lower"] = 1.1003
    forecast.update(forecast=rows, interval_usage="calibrated",
                    lower_price=[r["lower"] for r in rows], upper_price=[r["upper"] for r in rows])
    assert _compose(forecast=forecast)[0]["idea_eligible"]
    rows[2].update(bad)
    result, calls = _compose(forecast=forecast)
    assert result["gates"]["forecast"]["status"] == "fail"
    assert "barriers" not in calls
