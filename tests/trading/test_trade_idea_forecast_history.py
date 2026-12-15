import pytest

from mtdata.core.trading.ideas import run_trade_idea_compose
from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest


@pytest.mark.parametrize("flag", [
    {"history_policy_ok": False},
    {"last_price_stale": True},
    {"data_window": {"last_observation_stale": True}},
    {"denoise_usage": "research_only"},
    {"point_forecast_mode": "flat_model_path"},
    {"forecast_status": "non_informative"},
    {"ci_status": "insufficient_calibration"},
    {"ci_available": False},
    {"interval_usage": "diagnostic_only"},
    {"calibration_sufficient": False},
    {"conformal": {"calibration_complete": False}},
    {"conformal": {"interval_usage": "diagnostic_only"}},
    {"signal_status": "not_actionable"},
    {"forecast_vs_last_price": {"direction_actionable": True, "direction_status": "suppressed"}},
    {"conformal": {"ci_available": False}},
    {"conformal": {"calibration_anchor_tests_failed": 1}},
    {"conformal": {"calibration_anchor_tests_succeeded": 31}, "calibration_anchor_tests_planned": 32},
    {"conformal": {"min_calibration_points": 29}, "required_calibration_points": 30},
    {"conformal": {"min_calibration_points": 40}, "min_calibration_points": 50},
    {"conformal": {"calibration_complete": 1}},
    {"lower_price": [108]},
    {"upper_price": [float("nan")]},
    {"forecast_price": [102, 105]},
    {"forecast_price": [105, float("inf")]},
    {"forecast": [{"value": 105, "lower": 103}]},
    {"forecast": [{"value": 105, "lower": 95, "upper": 97}]},
])
def test_live_quote_cannot_reactivate_a_blocked_forecast(flag):
    calls = []

    def section(name, kwargs):
        calls.append(name)
        if name == "session":
            return {
                "is_tradable": True, "can_open_new_positions": True,
                "quote": {"usable_for_live_trading": True, "bid": 100, "ask": 101, "mid": 100.5},
            }
        if name == "forecast":
            return {
                "forecast_price": [105], "lower_price": [103], "upper_price": [107],
                "interval_usage": "calibrated", "calibration_sufficient": True,
                "forecast_vs_last_price": {"direction_actionable": True, "direction": "bullish"},
                **flag,
            }
        return {"success": True}

    idea = run_trade_idea_compose(TradeIdeaComposeRequest(symbol="EURUSD", horizon=1), call_section=section)
    assert idea["direction"] == "stand_down"
    assert idea["gates"]["forecast"]["status"] == "fail"
    assert not {"barriers", "sizing", "preview"}.intersection(calls)
