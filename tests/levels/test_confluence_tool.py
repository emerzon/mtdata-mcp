"""confluence_levels from the call to the answer: what it loads, compares and passes on."""

import inspect

import pandas as pd
import pytest

from mtdata.core import pivot
from mtdata.core.pivot import confluence_levels, support_resistance_levels
from mtdata.utils.time import format_epoch_utc

from ._terminal import Terminal, legs

PROFILE = {
    "success": True, "profile_source": "m1_bars", "volume_kind": "tick_volume",
    "window": {"start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z"},
    "poc": 1_050.0, "vah": 1_060.0, "val": 1_040.0,
}


@pytest.fixture
def waves(mt5_module, monkeypatch):
    """A price that swings between 1000 and 1100, with smaller waves on the way."""
    turns = [1_000, 1_060, 1_040, 1_100, 1_045, 1_065] * 8 + [1_050]
    return Terminal(legs(turns, bars=40), step=900).plug_in(mt5_module, monkeypatch)


@pytest.fixture
def profile(monkeypatch):
    """Takes the place of the volume profile and keeps what it was asked for."""
    calls = []

    def compute(**settings):
        calls.append(settings)
        return dict(PROFILE)

    monkeypatch.setattr(pivot, "compute_volume_profile_payload", compute)
    return calls


def _zones(symbol="BTCUSD", **settings):
    return confluence_levels.__wrapped__(symbol, **settings)


def _days_ago(terminal, days):
    return str(format_epoch_utc(terminal.path["time"].iloc[-1] - days * 86_400))


def test_zones_join_pivots_turning_points_and_fibonacci(waves):
    result = _zones(detail="standard", tolerance_pct=1)
    assert result["reference_price"] == waves.bid
    assert (result["reference_price_source"], result["price_basis"]) == ("live_tick_bid", "bid")
    assert result["spread"] == pytest.approx(0.02)
    families = {family for zone in result["levels"] for family in zone["source_families"]}
    assert families == {"pivot_formula", "touch_derived", "swing_fibonacci"}
    assert "score" not in str(result) and "as often as at any other price" in result["note"]
    for zone in result["levels"]:
        assert len(zone["source_families"]) >= 2
        for value in (zone["price"], *zone["range"].values()):
            assert value == round(value, 2)


@pytest.mark.parametrize("start_days_ago", [None, 20])
def test_window_with_an_end_never_reads_a_quote(waves, monkeypatch, start_days_ago):
    monkeypatch.setattr(pivot, "newest_quote", lambda *_args: pytest.fail("read a live quote"))
    start = None if start_days_ago is None else _days_ago(waves, start_days_ago)
    result = _zones(start=start, end=_days_ago(waves, 10))
    assert result["reference_price_source"] == "last_completed_bar_close"
    cutoff = pd.Timestamp(_days_ago(waves, 10))
    assert pd.Timestamp(result["reference_price_as_of"]) <= cutoff
    assert pd.Timestamp(result["pivot_period"]["end"]) <= cutoff
    assert "warnings" not in result


def test_rejected_quote_is_named_in_the_warning(waves):
    waves.ask = waves.bid - 1
    result = _zones()
    assert result["reference_price_source"] == "last_completed_bar_close"
    (warning,) = [item for item in result["warnings"] if item["code"] == "reference_price_fallback_last_close"]
    assert "live quote was not used" in warning["message"]


def test_public_answer_holds_no_more_than_the_zones_need(waves):
    answer = confluence_levels("BTCUSD", json=True)
    # Pivots depend on the time of day. From 13:00 to 14:00 UTC, no zone lies below the price, and coverage_note says so.
    assert set(answer) - {"timezone", "source", "meta", "coverage_note"} == {
        "success", "symbol", "reference_price", "reference_price_source", "reference_price_as_of", "spread",
        "price_basis", "levels", "pivot_period",
    }
    for zone in answer["levels"]:
        assert set(zone) == {"price", "range", "role", "distance_pct", "source_families", "record_count"}


def test_turning_points_of_one_side_do_not_warn_about_zones(waves):
    """The zones may still have levels on that side, such as pivots and Fibonacci levels."""
    waves.bid, waves.ask = 1_200.0, 1_200.02
    assert support_resistance_levels.__wrapped__("BTCUSD")["warnings"][0]["code"] == "no_resistance_levels"
    result = _zones()
    assert "warnings" not in result and result["coverage_note"].startswith("No zone above the price")


def test_description_says_that_zones_are_no_signal():
    text = " ".join(confluence_levels.__wrapped__.__doc__.split())
    assert "not a signal" in text and "12.0 of 12.4" in text


def test_smaller_answer_keeps_the_same_zones(waves):
    """max_levels used to limit the turning points, too, so asking for one zone gave another one."""
    every = _zones(max_levels=20)["levels"]
    assert _zones(max_levels=1)["levels"] == every[:1]
    assert _zones(max_levels=3)["levels"] == every[:3]


@pytest.mark.parametrize("tool", [confluence_levels, support_resistance_levels])
def test_future_range_is_refused_before_anything_is_loaded(monkeypatch, tool):
    monkeypatch.setattr(pivot, "create_mt5_gateway", lambda **_kwargs: pytest.fail("asked the terminal"))
    result = tool.__wrapped__("EURUSD", start="2100-01-01", end="2100-01-02")
    assert result["success"] is False and result["error_code"] == "future_date_range"


@pytest.mark.parametrize(("name", "value"), [
    ("lookback", 3.1), ("lookback", 20_001), ("min_touches", True), ("max_levels", 0),
    ("tolerance_pct", float("nan")), ("max_distance_pct", float("inf")), ("tolerance_pct", False),
    ("tolerance_points", -1), ("min_source_families", 1.5), ("volume_profile_max_tick_window_days", 91),
    ("volume_profile_max_ticks", 200_001), ("volume_profile_max_m1_bars", 1.5),
])
def test_wrong_settings_are_refused_before_anything_is_loaded(monkeypatch, name, value):
    monkeypatch.setattr(pivot, "create_mt5_gateway", lambda **_kwargs: pytest.fail("asked the terminal"))
    for tool in (confluence_levels, support_resistance_levels):
        if name in inspect.signature(tool.__wrapped__).parameters:
            result = tool.__wrapped__("BTCUSD", **{name: value})
            assert result["error_code"] == "invalid_parameter"
            assert result["details"]["parameter"] == name


@pytest.mark.parametrize(("settings", "parameter", "remediation"), [
    ({"min_source_families": 4}, "min_source_families", "volume_profile_source=auto"),
    ({"min_source_families": 5, "volume_profile_source": "auto"}, "min_source_families", "4 or less"),
    ({"side": "left"}, "side", "above, below"),
])
def test_filters_that_no_zone_can_pass_are_refused(monkeypatch, settings, parameter, remediation):
    monkeypatch.setattr(pivot, "create_mt5_gateway", lambda **_kwargs: pytest.fail("asked the terminal"))
    result = _zones(**settings)
    assert (result["error_code"], result["details"]["parameter"]) == ("invalid_parameter", parameter)
    assert remediation in result["remediation"]


def test_wrong_pivot_method_names_the_valid_ones(waves):
    assert _zones(pivot_method="quarterly")["error"] == (
        "Invalid pivot method: quarterly. Valid methods: classic, fibonacci, camarilla, woodie, demark"
    )


@pytest.mark.parametrize(("points", "width"), [(0, 0), (5, 0.05), (0.1, 0.001)])
def test_tolerance_in_points_uses_the_point_of_the_broker(waves, points, width):
    waves.info.trade_tick_size = 0.25
    tolerance = _zones(tolerance_points=points, detail="standard")["tolerance"]
    assert tolerance == {"price": width, "basis": f"{points:g} points"}


def test_points_need_a_point_size(waves):
    waves.info.point = None
    result = _zones(tolerance_points=2)
    assert result["details"]["parameter"] == "tolerance_points" and waves.requests == []
    assert _zones(tolerance_points=0, detail="standard")["tolerance"]["price"] == 0


def test_symbol_without_digits_keeps_exact_prices(waves):
    waves.info.digits = None
    waves.path[["open", "high", "low", "close"]] += 0.0001  # Else all levels can fall on whole cents.
    result = _zones(detail="full", min_source_families=1)
    assert "price_precision" not in result
    assert any(row["price"] != round(row["price"], 2) for row in result["candidates"])


def test_every_source_uses_the_same_symbol_of_the_broker(waves, profile):
    waves.info.name = "BTC/USD.x"
    result = _zones("btc/usd.x", volume_profile_source="auto")
    assert result["symbol"] == "BTC/USD.x" and result["symbol_input"] == "btc/usd.x"
    assert profile[0]["symbol"] == "BTC/USD.x"


class TestVolumeProfile:
    def test_is_off_by_default(self, waves, profile):
        _zones()
        assert profile == []
        parameters = inspect.signature(confluence_levels.__wrapped__).parameters
        defaults = {name: item.default for name, item in parameters.items()}
        assert defaults["volume_profile_source"] == "off" and defaults["min_source_families"] == 2
        assert defaults["volume_profile_max_tick_window_days"] == 1 and defaults["volume_profile_max_m1_bars"] == 20_000

    def test_covers_the_same_window(self, waves, profile):
        """A symbol with a short history has fewer bars than lookback; that is no reason to fail."""
        window = {"start": _days_ago(waves, 20), "end": _days_ago(waves, 10)}
        _zones(volume_profile_source="auto", **window)
        assert {name: profile[0][name] for name in window} == window
        _zones(volume_profile_source="ticks", sr_timeframe="H4", lookback=20_000, volume_profile_max_m1_bars=5_000)
        scanned = support_resistance_levels.__wrapped__("BTCUSD", timeframe="H4", lookback=20_000)["scan_window"]
        assert (profile[1]["start"], profile[1]["end"], profile[1]["max_m1_bars"]) == (scanned["start"], None, 5_000)

    def test_takes_part_in_the_zones(self, waves, profile):
        result = _zones(volume_profile_source="auto", min_source_families=4, detail="full")
        assert result["enabled_source_families"][-1] == "volume_profile"
        assert any(row["family"] == "volume_profile" for row in result["candidates"])
        assert result["volume_profile"] == {"profile_source": "m1_bars", "window": PROFILE["window"]}
        assert "volume_profile" not in _zones()

    def test_warnings_of_the_profile_are_passed_on(self, waves, monkeypatch):
        late = {"code": "history_quality", "timeframe": "M1", "message": "Recent bars may still be loading."}
        monkeypatch.setattr(pivot, "compute_volume_profile_payload", lambda **_settings: {**PROFILE, "warnings": [late]})
        assert _zones(volume_profile_source="m1_bars")["warnings"] == [late]

    def test_failure_keeps_the_other_levels(self, waves, monkeypatch):
        failure = {"error": "missing tick history"}
        monkeypatch.setattr(pivot, "compute_volume_profile_payload", lambda **_settings: failure)
        result = _zones(volume_profile_source="ticks")
        assert result["success"] and result["levels"]
        assert {"code": "volume_profile_unavailable", "message": "missing tick history"} in result["warnings"]
