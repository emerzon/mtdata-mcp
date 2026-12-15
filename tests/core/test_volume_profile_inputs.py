from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtdata.core import volume_profile as vp
from mtdata.services.data_service.candles import _build_candle_headers
from mtdata.utils.volume_profile import VolumeProfileConfig, compute_volume_profile


@pytest.mark.parametrize("options", [
    {"max_ticks": True}, {"max_m1_bars": 1.01}, {"max_tick_window_days": 0}, {"max_buckets": None},
    {"lookback": "2.1", "timeframe": "H1"}, {"value_area_pct": True}, {"bucket_count": 1.5},
    {"bucket_count": float("inf")}, {"bucket_points": False}, {"bucket_size": float("nan")},
    {"reference_price": -1}, {"source": "unknown"}, {"price_source": "bad", "source": "m1_bars"},
    {"volume_source": "bad"},
])
def test_invalid_volume_controls_fail_before_fetching_history(options):
    with patch.object(vp, "create_mt5_gateway") as gateway:
        result = vp.compute_volume_profile_payload(symbol="TEST", **options)
    gateway.assert_not_called()
    assert result["error_code"] in {"volume_profile_invalid_config", "volume_profile_invalid_value_area_pct"}


def test_profile_count_accepts_integral_decimal_strings_without_truncation():
    cfg = VolumeProfileConfig(bucket_count="20.0", max_buckets="1e1")
    profile = compute_volume_profile([{"mid": 1}, {"mid": 2}], cfg)
    assert profile["diagnostics"]["bucket_count_requested"] == 20
    assert profile["diagnostics"]["bucket_count"] <= 10


def test_explicit_bucket_points_require_the_broker_point_not_the_trade_tick():
    info = SimpleNamespace(trade_tick_size=0.25, digits=2)
    with (
        patch.object(vp, "create_mt5_gateway"),
        patch.object(vp, "_symbol_ready_guard", return_value=nullcontext((None, info))),
        patch.object(vp, "_select_profile_rows") as fetch,
    ):
        result = vp.compute_volume_profile_payload(symbol="TEST", bucket_points=2)
    fetch.assert_not_called()
    assert result["details"]["parameter"] == "bucket_points"
    cfg = VolumeProfileConfig(bucket_points=0.1, price_digits=2)
    assert compute_volume_profile([{"mid": 1}], cfg)["code"] == "volume_profile_invalid_config"
    cfg.price_point = 0.01
    assert compute_volume_profile([{"mid": 1}], cfg)["bucket_size"] == 0.001


@pytest.mark.parametrize("digits, expected", [(0, 0), (2.5, None), (False, None), (16, None)])
def test_successful_profile_exposes_verified_units_and_preserves_unknown_precision(digits, expected):
    info = SimpleNamespace(point=0.01, digits=digits)
    with (
        patch.object(vp, "create_mt5_gateway"),
        patch.object(vp, "_symbol_ready_guard", return_value=nullcontext((None, info))),
        patch.object(vp, "_select_profile_rows", return_value={
            "source": "ticks", "rows": [{"mid": 1.23, "time": "2026-01-05T12:00:00Z"}],
        }),
    ):
        result = vp.compute_volume_profile_payload(symbol="TEST", bucket_points=1)
    assert result["price_point"] == 0.01
    assert result["price_digits"] == expected
    assert result["poc"]["price"] == pytest.approx(1 if expected == 0 else 1.235)


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_profile_keeps_the_requested_alias_alongside_the_broker_symbol(detail):
    with (
        patch.object(vp, "create_mt5_gateway") as gateway,
        patch.object(vp, "_symbol_ready_guard", return_value=nullcontext((None, None))),
        patch.object(vp, "_select_profile_rows", return_value={
            "source": "ticks", "rows": [{"mid": 1.23, "time": "2026-01-05T12:00:00Z"}],
        }) as fetch,
    ):
        gateway.return_value.symbols_get.return_value = [SimpleNamespace(name="EurUSD")]
        result = vp.compute_volume_profile_payload(symbol="EUR/USD", detail=detail)
    assert result["symbol_input"] == "EUR/USD"
    assert result["symbol"] == fetch.call_args.kwargs["symbol"] == "EurUSD"


@pytest.mark.parametrize("source, kind, total, poc", [
    ("tick_volume", "tick_volume", 99, 100.5),
    ("real_volume", "real_volume", 360, 103.5),
    ("auto", "real_volume", 360, 103.5),
])
def test_m1_proxy_preserves_both_volume_units(source, kind, total, poc):
    candles = [
        {"time": "2026-01-05T12:00:00Z", "open": 100, "low": 100, "close": 100, "high": 100,
         "tick_volume": 90, "real_volume": 60},
        {"time": "2026-01-05T12:01:00Z", "open": 103, "low": 103, "close": 103, "high": 103,
         "tick_volume": 9, "real_volume": 300},
    ]

    def fetch(**kwargs):
        headers = _build_candle_headers(candles, kwargs.get("ohlcv"))
        return {"data": [{key: row[key] for key in headers} for row in candles]}

    with patch.object(vp, "fetch_candles", side_effect=fetch):
        selected = vp._fetch_m1_rows(symbol="TEST", start=None, end=None, max_m1_bars=100)
    profile = compute_volume_profile(selected["rows"], VolumeProfileConfig(volume_source=source, bucket_size=1))
    assert profile["volume_kind"] == kind
    assert profile["total_volume"] == total
    assert profile["poc"]["price"] == poc


def test_tick_coverage_and_profile_exclude_invalid_midpoints_consistently():
    rows = [
        {"bid": 100, "ask": 102}, {"bid": 101, "ask": 101},
        {"bid": 103, "ask": 101}, {"bid": 0, "ask": 102},
        {"bid": 103, "ask": 105, "mid": 104, "spread_valid": False},
    ]
    quality = vp._tick_price_quality(rows, "mid")
    profile = compute_volume_profile(rows, VolumeProfileConfig(volume_source="tick_count"))
    assert quality["valid_price_rows"] == profile["diagnostics"]["valid_price_rows"] == 1
    assert profile["total_volume"] == 1
    assert vp._should_fallback_from_tick_prices(quality)


def test_tick_source_decision_uses_counts_before_rounding():
    quality = vp._tick_price_quality([{"mid": 1}] * 5000 + [{}] * 5001, "mid")
    assert quality["valid_price_ratio"] == 0.5
    assert vp._should_fallback_from_tick_prices(quality)


def test_auto_weighting_cannot_count_proxy_prices_as_ticks():
    with patch.object(vp, "create_mt5_gateway"), patch.object(
        vp, "resolve_public_symbol", return_value=("TEST", None),
    ), patch.object(
        vp, "_symbol_ready_guard", return_value=nullcontext((None, SimpleNamespace(point=0.01, digits=2))),
    ), patch.object(vp, "fetch_candles", return_value={"data": [
        {"time": "2026-01-05T12:00:00Z", "low": 100, "close": 101, "high": 102, "tick_volume": 0},
    ]}):
        result = vp.compute_volume_profile_payload(
            symbol="TEST", source="m1_bars", start="2026-01-05", end="2026-01-05",
        )
    assert result["code"] == "volume_profile_no_positive_volume"
    assert "total_volume" not in result
