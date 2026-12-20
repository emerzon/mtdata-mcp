import pytest

from mtdata.core import market_snapshot as snapshot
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
    with patch.object(snapshot, "datetime") as clock:
        clock.now.return_value = datetime.fromtimestamp(1700000011.125, timezone.utc)
        result = _raw_market_snapshot(symbol="EURUSD", sections="quote", detail="compact")
    assert result["usable_for_live_trading"] is False
    assert result["data_age_seconds"] == 11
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
    {"last_observation_stale": True}, {"forecast_status": "non_informative"},
    {"signal_status": "not_actionable",
     "forecast_vs_last_price": {"direction": "bullish", "direction_actionable": True}},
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


def test_nearest_levels_reconsider_all_prices_against_final_quote(monkeypatch):
    levels = {
        "current_price": 100, "nearest_support": "invalid", "nearest_resistance": 115,
        "nearest": {"support": {"value": 98}, "resistance": float("inf")},
        "supports": [{"value": 101}, {"value": 99}],
        "resistances": [{"value": 100.5}, {"value": 103}],
    }
    with_quote = _compose(monkeypatch, {"quote": {"mid": 102}, "levels": levels})["snapshot"]
    assert with_quote["nearest_support"] == 101
    assert with_quote["nearest_resistance"] == 103
    alone = _compose(monkeypatch, {"levels": levels})["snapshot"]
    assert alone["nearest_support"] == 99
    assert alone["nearest_resistance"] == 100.5


def test_snapshot_rechecks_compact_zone_edges_after_quote_moves(monkeypatch):
    from mtdata.utils.support_resistance import compact_support_resistance_payload

    levels = compact_support_resistance_payload({
        "current_price": 100,
        "ranges": [
            {"type": "range", "zone_low": 99, "zone_high": 100.99999999, "contains_current_price": True},
            {"type": "range", "zone_low": 98, "zone_high": 101, "contains_current_price": True},
        ],
    })
    at_edge = _compose(monkeypatch, {"quote": {"bid": 100.9, "ask": 101.1}, "levels": levels})
    assert at_edge["snapshot"]["containing_range"]["zone_low"] == 98
    outside = _compose(monkeypatch, {"quote": {"mid": 102}, "levels": levels})
    assert "containing_range" not in outside["snapshot"]
    assert outside["snapshot"]["range_count"] == 2


def test_invalid_quote_geometry_does_not_displace_levels_reference(monkeypatch):
    levels = {"current_price": 100, "supports": [{"value": -1}, {"value": 99}, {"value": 106}]}
    result = _compose(monkeypatch, {"quote": {"mid": False, "bid": 111, "ask": 110}, "levels": levels})
    assert result["snapshot"]["nearest_support"] == 99


@pytest.mark.parametrize("flags", [
    {"bars_ago": False}, {"bars_ago": "0.00000000000000001"},
    {"bars_ago": 0, "is_latest_bar": False}, {"bars_ago": 1, "is_latest_bar": True},
])
def test_snapshot_requires_consistent_latest_candle_evidence(flags):
    assert not snapshot._latest_bar_has_pattern({"highlights": [flags]})
    assert not snapshot._latest_bar_has_pattern({"latest_bar_has_pattern": False, "data": [{"bars_ago": 0}]})
    assert not snapshot._latest_bar_has_pattern({"n_patterns": 0, "latest_bar_has_pattern": True})


@pytest.mark.parametrize("score", [True, "x", float("inf"), -0.1, 1.01])
def test_snapshot_rejects_invalid_pattern_confidence_and_window(monkeypatch, score):
    result = _compose(monkeypatch, {"patterns": {
        "pattern_confidence": score, "bias": "bullish", "n_patterns": 4, "is_signal": "false",
        "applied_last_n_bars": 3.5,
    }})["snapshot"]
    assert result["pattern_count"] == 4
    assert not {"latest_pattern_bias", "latest_match_score", "pattern_is_signal", "pattern_window_bars"} & result.keys()


def test_snapshot_does_not_recreate_suppressed_window_bias_from_highlights(monkeypatch):
    result = _compose(monkeypatch, {"patterns": {
        "pattern_status": "uncertain", "pattern_confidence": .5, "highlights": [{"direction": "bullish"}],
        "applied_last_n_bars": 3, "effective_window": {"pattern_filter_bars": 2},
    }})["snapshot"]
    assert "latest_pattern_bias" not in result
    assert result["pattern_window_bars"] == 2
    assert result["window_pattern_confidence"] == .5


@pytest.mark.parametrize("invalid", [True, -2, float("inf"), "2.00000000000000001", "unknown", {}])
def test_invalid_level_counts_cannot_break_an_independent_quote(monkeypatch, invalid):
    levels = {
        "lookback_bars": invalid, "level_counts": {"support": invalid, "range": invalid, "resistance": invalid},
        "supports": [95], "ranges": [{"low": 99, "high": 101}],
    }
    result = _compose(monkeypatch, {"quote": {"mid": 100}, "levels": levels})["snapshot"]
    assert result["mid"] == 100 and result["support_count"] == result["range_count"] == 1
    assert result["resistance_count"] is None
    assert result["containing_range"]["low"] == 99
    assert "levels_context" not in result


def test_level_counts_keep_reported_totals_and_observed_minima(monkeypatch):
    levels = {
        "level_counts": {"support": "4", "resistance": 0}, "supports": [95], "resistances": [110],
        "lookback_bars": False, "lookback": "200.0",
    }
    result = _compose(monkeypatch, {"levels": levels})["snapshot"]
    assert result["support_count"] == 4 and result["resistance_count"] == 1
    assert result["levels_context"]["lookback_bars"] == 200


def test_latest_match_visible_even_when_outside_ranked_preview():
    from mtdata.core.patterns_support import _compact_patterns_payload

    out = _compact_patterns_payload({
        "latest_bar_has_pattern": True, "index_frame_bars": 50, "mode": "candlestick",
        "data": [{"pattern": "Hammer", "confidence": .9, "end_index": 42},
                 {"pattern": "Doji", "confidence": .7, "end_index": 49}],
    }, preview_limit=1)
    assert out["latest_bar_pattern"]["match_score"] == .7
    assert out["top_patterns"][0]["match_score"] == .9
