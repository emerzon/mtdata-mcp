import inspect
from copy import deepcopy

import pytest

from mtdata.core import market_snapshot as snapshot
from mtdata.forecast.requests import ForecastGenerateRequest
from tests.core.test_market_snapshot import _raw_market_snapshot


def _compose(monkeypatch, sections, **kwargs):
    monkeypatch.setattr(snapshot, "_call_section", lambda name, *_: sections[name])
    return _raw_market_snapshot(symbol="TEST", sections=",".join(sections), **kwargs)


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_ticker_status_and_snapshot_share_subsecond_quote_key(monkeypatch, detail):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import patch

    from mtdata.core import market_depth, market_status

    tick = SimpleNamespace(bid=1.1, ask=1.2, time=1700000000, time_msc=1700000000123)
    with patch.object(market_depth, "create_mt5_gateway") as create:
        gateway = create.return_value
        gateway.symbol_info_tick.return_value = tick
        gateway.symbol_info.return_value = SimpleNamespace(visible=True, digits=5, point=1e-5)
        ticker = market_depth.market_ticker.__wrapped__("EURUSD", detail=detail)
    status = market_status._symbol_tick_snapshot(
        "EURUSD", tick, now_utc=datetime.fromtimestamp(1700000001, timezone.utc),
    )
    ticker["time"] = "2023-11-14T17:13:20-05:00"
    monkeypatch.setattr(snapshot, "call_tool_sync_structured", lambda *a, **kw: ticker)
    result = _raw_market_snapshot(symbol="EURUSD", sections="quote", detail=detail)
    assert ticker["quote_as_of"] == status["quote_as_of"] == result["quote_as_of"] == "2023-11-14T22:13:20.123Z"


def test_compact_snapshot_revalidates_canonical_clock_instead_of_client_display(monkeypatch):
    from datetime import datetime, timezone
    from unittest.mock import patch

    quote = {
        "quote_as_of": "2023-11-14T22:13:20.125Z", "time": "2023-11-14T17:13:20-05:00",
        "usable_for_live_trading": True, "data_age_seconds": 1, "bid": 1, "ask": 1.01,
    }
    monkeypatch.setattr(snapshot, "call_tool_sync_structured", lambda *a, **kw: quote)
    with patch.object(snapshot, "broker_now", return_value=datetime.fromtimestamp(1700000071.125, timezone.utc)):
        result = _raw_market_snapshot(symbol="EURUSD", sections="quote", detail="compact")
    assert result["usable_for_live_trading"] is False
    assert result["data_age_seconds"] == 71
    assert result["warnings"][0]["code"] == "quote_expired_during_snapshot_assembly"
    assert result["snapshot"]["execution"]["can_open_new_positions"] is False


@pytest.mark.parametrize("clock", [
    {}, {"time_epoch": True}, {"time_epoch": 1e30}, {"time_epoch": float("nan")},
    {"time_epoch": 0}, {"quote_as_of": "invalidZ"},
])
def test_unusable_snapshot_clock_does_not_override_valid_sections(monkeypatch, clock):
    result = _compose(monkeypatch, {
        "quote": {"bid": 1, "ask": 1.01, "usable_for_live_trading": True, **clock},
        "status": {"can_open_new_positions": True},
    })
    assert result["success"] and "quote_as_of" not in result
    assert result["usable_for_live_trading"] is False
    assert result["snapshot"]["execution"]["can_open_new_positions"] is False


@pytest.mark.parametrize("missing", [None, [], {}, "no data"])
def test_malformed_sections_do_not_report_success(monkeypatch, missing):
    result = _compose(monkeypatch, {"levels": missing})
    assert result["success"] is False
    assert result["failed_sections"] == ["levels"]
    assert result["failure_reason"] == "all_sections_failed"


def test_snapshot_does_not_promote_failed_sections(monkeypatch):
    sections = {
        "forecast": {"success": False, "forecast": [1, 2]},
        "quote": {"success": False, "mid": 999, "time_epoch": 123, "usable_for_live_trading": True},
        "patterns": {"error": "unavailable", "bias": "bullish"},
        "regime": {"current_regime": "ranging"},
    }
    result = _compose(monkeypatch, sections)
    assert result["success"] and result["partial_failure"]
    assert result["snapshot"] == {"regime": {"current_regime": "ranging"}}
    assert "usable_for_live_trading" not in result and "quote_as_of" not in result
    assert "forecast=" not in result["summary"] and "mid=" not in result["summary"]
    assert snapshot._compact_quote(sections["quote"])["success"] is False
    assert _compose(monkeypatch, sections, detail="full")["forecast"]["success"] is False


@pytest.mark.parametrize("sections, horizon, code", [
    ("all,typo", 1, "invalid_parameter"),
    ("forecast", 1.9, "market_snapshot_invalid_horizon"),
    ("forecast", "2.0000000000000001", "market_snapshot_invalid_horizon"),
    ("forecast", True, "market_snapshot_invalid_horizon"),
    ("forecast", float("inf"), "market_snapshot_invalid_horizon"),
])
def test_snapshot_validates_entire_request_before_broker_access(monkeypatch, sections, horizon, code):
    monkeypatch.setattr(snapshot, "_preflight_snapshot_symbol", lambda *_: pytest.fail("unexpected preflight"))
    result = snapshot.market_snapshot.__wrapped__(symbol="TEST", sections=sections, horizon=horizon)
    assert result["error_code"] == code


def test_snapshot_uses_confirmed_horizon_direction_even_when_path_slopes_down(monkeypatch):
    context = {"direction": "bullish", "direction_actionable": True, "direction_basis": "horizon_end"}
    forecast = {"forecast": [{"value": 105}, {"value": 103}], "forecast_vs_last_price": context}
    result = _compose(monkeypatch, {"forecast": forecast}, horizon=2)
    assert "forecast=up" in result["summary"]
    assert result["snapshot"]["forecast"]["forecast_vs_last_price"] == context


@pytest.mark.parametrize("overrides", [
    {"forecast": [100, float("nan"), 102]}, {"forecast": [100, 101]},
    {"forecast": [100, True, 101]}, {"forecast": [100, 101, 0]},
    {"forecast": [{"price": 100, "time": t} for t in (1, 3, 2)]},
    {"forecast_time": [1, 2, 2]}, {"forecast_price": [100, 104, 102]},
    {"horizon": "3.0000000000000001"}, {"quantity": "return"},
    {"lower_price": [90, 102, 100], "upper_price": [101, 103, 105]},
    {"data_window": {"last_observation_stale": True}},
    {"last_observation_stale": True},
    {"forecast_vs_last_price": {"direction_actionable": False, "point_estimate_direction": "bullish"}},
])
def test_snapshot_does_not_infer_direction_from_blocked_or_invalid_path(monkeypatch, overrides):
    forecast = {"forecast": [100, 101, 102], **overrides}
    result = _compose(monkeypatch, {"forecast": forecast}, horizon=3)
    assert "forecast=" not in result["summary"]


def test_snapshot_reports_an_aligned_parallel_array_forecast(monkeypatch):
    forecast = {"forecast_price": [3, 2, 1], "forecast_time": [1, 2, 3]}
    result = _compose(monkeypatch, {"forecast": forecast}, horizon=3)
    assert "forecast=down" in result["summary"]
    assert result["snapshot"]["forecast"] == forecast


def test_snapshot_looks_as_far_ahead_as_the_forecast_tool():
    """It took 8 bars, so its forecast could not be compared with the one of forecast_generate."""
    horizon = inspect.signature(snapshot.market_snapshot.__wrapped__).parameters["horizon"].default
    assert horizon == ForecastGenerateRequest.model_fields["horizon"].default


def test_snapshot_passes_the_warnings_of_its_sections_on(monkeypatch):
    """The short answer dropped them, for example that a wild price of last week makes the range of the forecast too wide."""
    sections = {
        "quote": {"quote_as_of": "2023-11-14T22:13:20Z", "usable_for_live_trading": True, "bid": 1, "ask": 1.01},
        "levels": {"supports": [], "warnings": [{"code": "fewer_touches", "side": "support", "message": "No support."}]},
        "regime": {"current_regime": {"label": "calm"}, "warnings": ["3 bars are missing."]},
        "forecast": {"forecast": [1.0], "warnings": ["A wild price.", {"message": "3 bars are missing."}]},
    }
    short = _compose(monkeypatch, deepcopy(sections))["warnings"]
    assert short[0]["code"] == "quote_expired_during_snapshot_assembly"
    assert short[1:] == [
        {"code": "fewer_touches", "side": "support", "message": "No support.", "scope": "levels"},
        {"message": "3 bars are missing.", "scope": "regime,forecast"},
        {"message": "A wild price.", "scope": "forecast"},
    ]
    standard = _compose(monkeypatch, sections, detail="standard")
    assert len(standard["warnings"]) == 1 and standard["regime"]["warnings"] == ["3 bars are missing."]


def test_a_warning_about_the_terminal_is_given_once(monkeypatch):
    """Every section measures the error of the PC clock again. A second more made another text of it, and so a second warning."""
    def slow(seconds):
        return {"code": "pc_clock_wrong", "message": f"The PC clock is {seconds} s slow."}

    monkeypatch.setattr("mtdata.utils.mt5.terminal_warnings", lambda: [slow(46)])
    sections = {
        "levels": {"supports": [], "warnings": [slow(45)]},
        "regime": {"current_regime": {"label": "calm"}, "warnings": [slow(46), "3 bars are missing."]},
    }
    assert _compose(monkeypatch, sections)["warnings"] == [
        slow(46), {"message": "3 bars are missing.", "scope": "regime"},
    ]


def test_nearest_levels_reconsider_all_prices_against_final_quote(monkeypatch):
    levels = {
        "current_price": 100,
        "supports": [{"value": 101}, {"value": 99}],
        "resistances": [{"value": 100.5}, {"value": 103}],
    }
    with_quote = _compose(monkeypatch, {"quote": {"bid": 102, "ask": 102.5}, "levels": levels})["snapshot"]
    assert with_quote["nearest_support"] == 101
    assert with_quote["nearest_resistance"] == 103
    alone = _compose(monkeypatch, {"levels": levels})["snapshot"]
    assert alone["nearest_support"] == 99
    assert alone["nearest_resistance"] == 100.5


def test_snapshot_rechecks_compact_zone_edges_after_quote_moves(monkeypatch):
    levels = {
        "current_price": 100,
        "ranges": [
            {"type": "range", "zone_low": 99, "zone_high": 100.99999999},
            {"type": "range", "zone_low": 98, "zone_high": 101},
        ],
    }
    at_edge = _compose(monkeypatch, {"quote": {"bid": 101, "ask": 101.2}, "levels": levels})
    assert at_edge["snapshot"]["containing_range"]["zone_low"] == 98
    outside = _compose(monkeypatch, {"quote": {"bid": 102, "ask": 102.2}, "levels": levels})
    assert "containing_range" not in outside["snapshot"]
    assert outside["snapshot"]["range_count"] == 2


def test_invalid_quote_geometry_does_not_displace_levels_reference(monkeypatch):
    levels = {"current_price": 100, "supports": [{"value": -1}, {"value": 99}, {"value": 106}]}
    result = _compose(monkeypatch, {"quote": {"mid": False, "bid": 111, "ask": 110}, "levels": levels})
    assert result["snapshot"]["nearest_support"] == 99


def test_snapshot_leaves_out_pattern_counts_that_are_none(monkeypatch):
    result = _compose(monkeypatch, {"patterns": {"n_patterns": 4, "searched_bars": 3.5}})["snapshot"]
    assert result == {"pattern_count": 4, "pattern_is_signal": False}


def test_snapshot_counts_the_levels_that_the_answer_lists(monkeypatch):
    levels = {"supports": [{"value": 95}, {"value": 90}], "resistances": [], "lookback_bars": 500}
    result = _compose(monkeypatch, {"levels": levels})["snapshot"]
    assert (result["support_count"], result["resistance_count"]) == (2, 0)
    assert "range_count" not in result
    assert result["levels_context"] == {"lookback_bars": 500}
