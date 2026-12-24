from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from mtdata.core import pivot

START = 1704110400
BAR = {"time": START, "open": 100, "high": 102, "low": 98, "close": 100}


@pytest.fixture
def broker(monkeypatch):
    info = SimpleNamespace(digits=2, point=0.01, trade_tick_size=0.01)
    monkeypatch.setattr(pivot, "_symbol_ready_guard", lambda _: nullcontext((None, info)))
    monkeypatch.setattr(pivot, "compute_support_resistance_payload", lambda **kw: {
        "success": True, "symbol": kw["symbol"], "timeframe": "H1", "current_price": 100,
        "structure_as_of": "2024-01-01T13:00:00Z", "levels": [], "fibonacci": {"levels": []},
    })
    with (
        patch.object(pivot, "create_mt5_gateway") as gateway,
        patch.object(pivot, "_mt5_copy_rates_from", return_value=[BAR]) as rates,
        patch.object(pivot.mt5, "symbol_info_tick", return_value=None) as tick,
    ):
        yield SimpleNamespace(gateway=gateway.return_value, rates=rates, tick=tick, info=info)


@pytest.mark.parametrize("tool", ["pivot_compute_points", "confluence_levels"])
def test_latest_completed_pivot_uses_chronology_and_last_revision(broker, tool):
    broker.rates.return_value = [
        {**BAR, "close": 101}, {**BAR, "time": START + 3600},
        BAR, {**BAR, "time": START - 3600, "close": 99}, {**BAR, "time": float("nan")},
    ]
    if tool == "pivot_compute_points":
        result = pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1", end="2024-01-01T13:00Z")
        assert result["levels"]["PP"] == 100
    else:
        with patch.object(pivot, "compute_pivot_methods", wraps=pivot.compute_pivot_methods) as calculate:
            result = pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1", end="2024-01-01T13:00Z")
        assert calculate.call_args.kwargs["close_price"] == 100
    assert result["success"] is True


@pytest.mark.parametrize("start", [None, "2024-01-01T11:00Z"])
def test_historical_confluence_does_not_depend_on_live_quote_access(broker, start):
    broker.tick.side_effect = RuntimeError("offline")
    with patch.object(pivot, "_resolve_reference_quote") as resolve:
        result = pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", start=start, end="2024-01-01T13:00Z",
        )
    broker.tick.assert_not_called()
    resolve.assert_not_called()
    assert result["reference_price_source"] == "historical_window_close"
    assert result["analysis_as_of"] == "2024-01-01T13:00:00Z"
    assert "reference_quote_usable_for_live_trading" not in result
    assert "reference_quote_as_of" not in result


@pytest.mark.parametrize(("day", "requests"), [(5, 2), (6, 4)], ids=["friday", "saturday"])
def test_cached_quote_exceptions_do_not_prevent_completed_bar_fallback(broker, day, requests):
    broker.tick.side_effect = broker.gateway.symbol_info_tick.side_effect = RuntimeError("unavailable")
    broker.gateway.copy_ticks_range.return_value = []
    with (
        patch.object(pivot, "datetime", wraps=datetime) as clock,
        patch.object(pivot, "compute_support_resistance_payload", return_value={
            "success": True, "current_price": 100, "current_price_source": "last_completed_bar_close",
        }),
    ):
        clock.now.return_value = datetime(2024, 1, day, 12, tzinfo=timezone.utc)
        levels = pivot.support_resistance_levels.__wrapped__("TEST")
        combined = pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1")
    assert broker.gateway.symbol_info_tick.call_count == 2
    assert broker.gateway.copy_ticks_range.call_count == requests
    assert combined["reference_price_source"] == levels["current_price_source"] == "last_completed_bar_close"
    assert levels["reference_quote_usable_for_live_trading"] is False
    assert combined["reference_quote_usable_for_live_trading"] is False


def test_confluence_reports_resolved_quote_milliseconds(broker):
    broker.tick.return_value = {"time": START}
    quote = ({"time_msc": START * 1000 + 345}, 101, {"usable_for_live_trading": True})
    with (
        patch.object(pivot, "_resolve_reference_quote", return_value=quote),
        patch.object(pivot, "compute_support_resistance_payload", wraps=pivot.compute_support_resistance_payload) as sr,
    ):
        result = pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1")
    assert sr.call_args.kwargs["reference_price"] == 101
    assert sr.call_args.kwargs["reference_price_source"] == "live_tick_mid"
    assert result["reference_price"] == 101
    assert result["reference_price_as_of"] == result["reference_quote_as_of"] == "2024-01-01T12:00:00.345Z"


@pytest.mark.parametrize("bad_close", [float("nan"), 0, None, True])
def test_confluence_fallback_uses_pivot_close_time_even_with_newer_structure(broker, bad_close):
    sr = {"current_price": bad_close, "structure_as_of": "2024-01-01T14:00:00Z"}
    with patch.object(pivot, "compute_support_resistance_payload", return_value=sr):
        result = pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", end="2024-01-01T14:30Z", detail="full",
        )
    assert result["reference_price"] == 100
    assert result["calculation_basis"]["reference_price"] == "pivot source bar close"
    assert result["reference_price_as_of"] == "2024-01-01T13:00:00Z"
    assert result["analysis_as_of"] == "2024-01-01T14:00:00Z"


def test_partial_structure_warnings_do_not_hide_live_quote_fallback(broker):
    sr = {"current_price": 101, "warnings": [{"code": "timeframe_failed", "message": "D1 unavailable"}]}
    with (
        patch.object(pivot, "_resolve_reference_quote", return_value=(None, None, {})),
        patch.object(pivot, "compute_support_resistance_payload", return_value=sr),
    ):
        result = pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1")
    assert {item["code"] for item in result["warnings"]} == {
        "timeframe_failed", "reference_price_fallback_last_close",
    }


@pytest.mark.parametrize("points, width", [(0, 0), (5, 0.05), (0.1, 0.001)])
def test_confluence_uses_broker_points_even_when_tick_size_differs(broker, points, width):
    broker.info.trade_tick_size = 0.25
    result = pivot.confluence_levels.__wrapped__(
        "TEST", pivot_timeframe="H1", end="2024-01-01T13:00Z", tolerance_points=points,
    )
    assert result["tolerance"]["price"] == width


def test_point_tolerance_cannot_infer_point_units_from_digits_or_tick_size(broker):
    broker.info.point = None
    result = pivot.confluence_levels.__wrapped__("TEST", tolerance_points=2)
    assert result["details"]["parameter"] == "tolerance_points"
    broker.rates.assert_not_called()
    exact = pivot.confluence_levels.__wrapped__("TEST", tolerance_points=0, pivot_timeframe="H1")
    assert exact["tolerance"]["price"] == 0


@pytest.mark.parametrize("prices", [{"low": 102, "high": 98}, {"close": 103}, {"close": 97}])
def test_inconsistent_bar_ranges_cannot_generate_pivot_levels(broker, prices):
    broker.rates.return_value = [{**BAR, **prices}]
    for result in (
        pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1"),
        pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1", end="2024-01-01T13:00Z"),
    ):
        assert "low <= close <= high" in result["error"]
        assert "levels" not in result


@pytest.mark.parametrize("field", ["high", "low", "close", "open", "time"])
def test_boolean_observations_never_supply_pivot_inputs(broker, field):
    broker.rates.return_value = [{**BAR, "open": 1, "high": 1, "low": 1, "close": 1, field: True}]
    for result in (
        pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1", method="demark"),
        pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", pivot_method="demark", end="2024-01-01T13:00Z",
        ),
    ):
        assert result["error"]
        assert "levels" not in result


@pytest.mark.parametrize("update", [{}, {"open": "bad"}, {"open": 103}])
def test_demark_requires_observed_open_but_classic_uses_only_hlc(broker, update):
    bar = BAR.copy()
    bar.pop("open")
    broker.rates.return_value = [{**bar, **update}]
    classic = pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1")
    assert classic["levels"]["PP"] == 100
    for result in (
        pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1", method="demark"),
        pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", end="2024-01-01T13:00Z", pivot_method="demark",
        ),
    ):
        assert "DeMark" in result["error"]
        assert "open" in result["error"]


def test_auto_reference_time_is_independent_of_latest_structure_time(broker):
    merged = pivot.merge_support_resistance_results([
        {"timeframe": "M15", "current_price": None, "structure_as_of": "2024-01-01T13:45:00Z"},
        {"timeframe": "H1", "current_price": 101, "structure_as_of": "2024-01-01T13:00:00Z",
         "reference_price_structure": 101},
    ])
    with patch.object(pivot, "compute_support_resistance_payload", return_value=merged):
        result = pivot.confluence_levels.__wrapped__("TEST", pivot_timeframe="H1", end="2024-01-01T14:00Z")
    assert merged["reference_price_structure"] == result["reference_price"] == 101
    assert result["reference_price_as_of"] == "2024-01-01T13:00:00Z"
    assert result["analysis_as_of"] == "2024-01-01T13:45:00Z"


def test_auto_scan_without_retests_still_has_history_and_a_reference_price():
    frame = pd.DataFrame({
        "time": [START, START + 900, START + 1800],
        "high": [101, 102, 103], "low": [99, 100, 101], "close": [100, 101, 102],
    })
    result = pivot.compute_support_resistance_payload(
        symbol="TEST", timeframe="auto", limit=3, fetch_history_impl=lambda **_: frame,
        tolerance_pct=0, min_touches=2, max_levels=2, adx_period=2, reaction_bars=1,
        decay_half_life_bars=None, max_distance_pct=None, volume_weighting="off",
    )
    assert result["success"] is True
    assert result["levels"] == []
    assert result["current_price"] == 102
    assert result["timeframes_analyzed"] == ["M15", "H1", "H4", "D1"]


@pytest.mark.parametrize("digits", [None, False, 2.5, -1, 16])
def test_unknown_precision_does_not_create_integer_pivots_or_false_doji(broker, digits):
    broker.info.digits = digits
    broker.info.point = broker.info.trade_tick_size = None
    broker.rates.return_value = [{**BAR, "low": 99.8, "high": 100.4, "open": 100.1, "close": 100.2}]
    result = pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1", method="demark")
    assert result["pivot"] == pytest.approx((2 * 100.4 + 99.8 + 100.2) / 4)
    assert result.get("levels_degenerate") is not True
    combined = pivot.confluence_levels.__wrapped__(
        "TEST", pivot_timeframe="H1", end="2024-01-01T13:00Z", pivot_method="demark", detail="full",
    )
    assert "price_precision" not in combined
    assert any(row["price"] == pytest.approx(result["pivot"]) for row in combined["candidates"])


def test_zero_digit_symbols_still_round_pivots_to_whole_units(broker):
    broker.info.digits = 0
    broker.rates.return_value = [{**BAR, "close": 101}]
    result = pivot.pivot_compute_points.__wrapped__("TEST", timeframe="H1")
    assert result["pivot"] == 100


def test_display_rounding_cannot_create_or_remove_exact_pivot_confluence(broker):
    broker.rates.return_value = [{**BAR, "close": 100.01}]
    raw_pivot = (102 + 98 + 100.01) / 3
    for price, count in [(100, 0), (raw_pivot, 1)]:
        sr = {"current_price": 100, "levels": [{"value": price, "type": "resistance", "touches": 3}]}
        with patch.object(pivot, "compute_support_resistance_payload", return_value=sr):
            result = pivot.confluence_levels.__wrapped__(
                "TEST", pivot_method="classic", pivot_timeframe="H1", end="2024-01-01T13:00Z",
                tolerance_points=0, min_source_families=2,
            )
        assert result["count"] == count
        if count:
            assert result["levels"][0]["role"] == "above"
            assert result["levels"][0]["price"] == 100


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_pivot_and_confluence_resolve_one_broker_identity_for_every_source(broker, detail):
    broker.gateway.symbols_get.return_value = [SimpleNamespace(name="EurUSD")]
    args = {"end": "2024-01-01T13:00Z", "detail": detail}
    points = pivot.pivot_compute_points.__wrapped__("EUR/USD", timeframe="H1", **args)
    with (
        patch.object(pivot, "compute_support_resistance_payload", wraps=pivot.compute_support_resistance_payload) as sr,
        patch.object(pivot, "compute_volume_profile_payload", return_value={"success": False}) as vp,
    ):
        levels = pivot.confluence_levels.__wrapped__(
            "EUR/USD", pivot_timeframe="H1", volume_profile_source="auto", **args,
        )
    assert [call.args[0] for call in broker.rates.call_args_list] == ["EurUSD", "EurUSD"]
    assert vp.call_args.kwargs["symbol"] == sr.call_args.kwargs["symbol"] == "EurUSD"
    for result in (points, levels):
        assert result["symbol"] == "EurUSD" and result["symbol_input"] == "EUR/USD"


@pytest.mark.parametrize("name, value", [
    ("lookback", 3.1), ("lookback", 20_001), ("min_touches", True), ("max_levels", 0),
    ("reaction_bars", "1.1"), ("adx_period", 1), ("decay_half_life_bars", 0),
    ("tolerance_pct", float("nan")), ("max_distance_pct", float("inf")), ("tolerance_pct", False),
    ("tolerance_points", -1), ("min_source_families", 1.5), ("volume_profile_max_tick_window_days", 91),
    ("volume_profile_max_ticks", 200_001), ("volume_profile_max_m1_bars", 1.5),
])
def test_level_controls_fail_before_opening_a_gateway(name, value):
    tools = [pivot.confluence_levels]
    if name not in {"min_source_families", "tolerance_points"} and not name.startswith("volume_profile_"):
        tools.append(pivot.support_resistance_levels)
    with patch.object(pivot, "create_mt5_gateway") as gateway:
        for tool in tools:
            result = tool.__wrapped__("TEST", **{name: value})
            assert result["error_code"] == "invalid_parameter"
            assert result["details"]["parameter"] == name
        gateway.assert_not_called()


@pytest.mark.parametrize("tool", [pivot.confluence_levels, pivot.support_resistance_levels])
def test_integral_decimal_controls_reach_history_as_whole_counts(broker, tool):
    with patch.object(pivot, "compute_support_resistance_payload", wraps=pivot.compute_support_resistance_payload) as sr:
        result = tool.__wrapped__("TEST", lookback="3.0", min_touches="2e0", end="2024-01-03T00:00Z")
    assert result["success"] is True
    assert sr.call_args.kwargs["limit"] == 3
    assert sr.call_args.kwargs["min_touches"] == 2


def test_confluence_reports_profile_method_instead_of_provider_metadata(broker):
    profile = {"success": True, "profile_source": "m1_bars", "source": {"provider": "mt5"}}
    with patch.object(pivot, "compute_volume_profile_payload", return_value=profile):
        result = pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", volume_profile_source="auto", detail="standard",
        )
    assert result["calculation_basis"]["volume_profile"] == "m1_bars source"
    assert result["volume_profile_status"]["selected_source"] == "m1_bars"


def test_failed_optional_profile_does_not_erase_independent_levels(broker):
    with patch.object(pivot, "compute_volume_profile_payload", side_effect=RuntimeError("missing tick history")):
        result = pivot.confluence_levels.__wrapped__(
            "TEST", pivot_timeframe="H1", volume_profile_source="ticks", min_source_families=1,
        )
    assert result["success"] and result["levels"]
    assert result["volume_profile_status"]["status"] == "unavailable"
    assert result["volume_profile_status"]["error"] == "missing tick history"
