"""Bars, dates and settings of a pattern request."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

import mtdata.services.data_service.candles as data_service_mod
from mtdata.core import patterns as core_patterns
from mtdata.core.patterns import _apply_config_to_obj
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.patterns.classic import ClassicDetectorConfig
from mtdata.patterns.common import data_quality_warnings, should_drop_last_live_bar
from mtdata.utils.mt5 import MT5ConnectionError
from tests.patterns._bars import random_bars


def patterns_detect(**kwargs):
    raw_output = bool(kwargs.pop("__cli_raw", True))
    request = kwargs.pop("request", None)
    if request is None:
        request = PatternsDetectRequest(**kwargs)
    return core_patterns.patterns_detect(request=request, __cli_raw=raw_output)


@pytest.fixture(autouse=True)
def _mock_patterns_mt5_connection(monkeypatch):
    monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", lambda: None)


def test_patterns_request_rejects_future_end():
    with pytest.raises(ValidationError, match="end datetime.*is in the future"):
        PatternsDetectRequest(symbol="EURUSD", end="2030-01-01")


def test_bounded_pattern_fetch_drops_forming_tail(monkeypatch):
    rates = [
        {
            "time": 1_700_000_000 + index * 3600,
            "open": 1.0 + index * 0.01,
            "high": 1.1 + index * 0.01,
            "low": 0.9 + index * 0.01,
            "close": 1.05 + index * 0.01,
            "tick_volume": 100,
        }
        for index in range(6)
    ]
    gateway = SimpleNamespace(
        symbol_info=lambda _symbol: SimpleNamespace(visible=True),
        symbol_select=lambda *_args: True,
    )
    monkeypatch.setattr(core_patterns, "_mt5_copy_rates_from", lambda *_args: rates)
    monkeypatch.setattr(core_patterns, "_should_drop_last_pattern_bar", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        data_service_mod,
        "_resolve_live_bar_reference_epoch",
        lambda *_args: rates[-1]["time"] + 1800,
    )

    frame, error = core_patterns._fetch_pattern_data(
        "EURUSD",
        "H1",
        5,
        False,
        gateway=gateway,
        end="today",
    )

    assert error is None
    assert frame is not None
    assert frame["time"].tolist() == [row["time"] for row in rates[:-1]]


def test_should_drop_last_live_bar_uses_shared_forming_helper() -> None:
    open_epoch = 1_700_000_000.0
    frame = pd.DataFrame({"time": [open_epoch], "close": [1.1]})

    assert should_drop_last_live_bar(
        frame,
        "H1",
        current_time_epoch=open_epoch + 1800,
    )
    assert not should_drop_last_live_bar(
        frame,
        "H1",
        current_time_epoch=open_epoch + 3600,
    )


def test_bounded_historical_pattern_fetch_skips_wall_clock_staleness(monkeypatch):
    old_open = 1_720_000_000.0
    rates = [
        {
            "time": old_open + index * 3600,
            "open": 1.0 + index * 0.01,
            "high": 1.1 + index * 0.01,
            "low": 0.9 + index * 0.01,
            "close": 1.05 + index * 0.01,
            "tick_volume": 100,
        }
        for index in range(8)
    ]
    gateway = SimpleNamespace(
        symbol_info=lambda _symbol: SimpleNamespace(visible=True),
        symbol_select=lambda *_args: True,
    )
    monkeypatch.setattr(core_patterns, "_mt5_copy_rates_from", lambda *_args: rates)
    monkeypatch.setattr(
        core_patterns, "_should_drop_last_pattern_bar", lambda *_args, **_kwargs: False
    )
    monkeypatch.setattr(
        data_service_mod,
        "_resolve_live_bar_reference_epoch",
        lambda *_args: rates[-1]["time"] + 3600,
    )

    bounded, bounded_error = core_patterns._fetch_pattern_data(
        "EURUSD",
        "H1",
        5,
        False,
        gateway=gateway,
        end="2024-07-31",
    )
    live, live_error = core_patterns._fetch_pattern_data(
        "EURUSD",
        "H1",
        5,
        False,
        gateway=gateway,
    )

    assert bounded_error is None
    assert live_error is None
    assert not any(
        "Data may be stale" in str(warning)
        for warning in (bounded.attrs.get("warnings") or [])
    )
    assert any(
        "Data may be stale" in str(warning)
        for warning in (live.attrs.get("warnings") or [])
    )


@pytest.mark.parametrize(
    ("end", "expected_hour"),
    [
        ("2026-08-14T12:30:00Z", 11),
        ("2026-08-14T13:00:00Z", 12),
    ],
)
def test_historical_pattern_fetch_keeps_bars_closed_at_cutoff(
    monkeypatch, end, expected_hour
):
    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = datetime(2026, 8, 14, 15, 0, tzinfo=timezone.utc)
            return current if tz is not None else current.replace(tzinfo=None)

    opens = [
        datetime(2026, 8, 14, hour, 0, tzinfo=timezone.utc)
        for hour in range(8, 14)
    ]
    rates = [
        {
            "time": open_at.timestamp(),
            "open": 1.0 + index * 0.01,
            "high": 1.1 + index * 0.01,
            "low": 0.9 + index * 0.01,
            "close": 1.05 + index * 0.01,
            "tick_volume": 100,
        }
        for index, open_at in enumerate(opens)
    ]
    gateway = SimpleNamespace(
        symbol_info=lambda _symbol: SimpleNamespace(visible=True),
        symbol_select=lambda *_args: True,
    )
    monkeypatch.setattr(core_patterns, "datetime", _FrozenDateTime)
    monkeypatch.setattr(core_patterns, "_mt5_copy_rates_from", lambda *_args: rates)
    monkeypatch.setattr(
        data_service_mod,
        "_resolve_live_bar_reference_epoch",
        lambda *_args: datetime(2026, 8, 14, 15, 0, tzinfo=timezone.utc).timestamp(),
    )

    frame, error = core_patterns._fetch_pattern_data(
        "EURUSD",
        "H1",
        5,
        False,
        gateway=gateway,
        end=end,
    )

    assert error is None
    assert frame is not None
    expected_last = datetime(
        2026, 8, 14, expected_hour, 0, tzinfo=timezone.utc
    ).timestamp()
    assert float(frame["time"].iloc[-1]) == expected_last


@pytest.mark.parametrize("symbol", ["EURUSD", "XAUUSD", "US500"])
def test_data_quality_suppresses_expected_session_weekend_gap(symbol):
    friday = pd.Timestamp("2026-05-29 20:00:00", tz="UTC").timestamp()
    sunday = pd.Timestamp("2026-05-31 21:00:00", tz="UTC").timestamp()
    df = pd.DataFrame(
        {
            "time": [friday - 3600, friday, sunday, sunday + 3600],
            "open": [1.0, 1.1, 1.2, 1.3],
            "high": [1.1, 1.2, 1.3, 1.4],
            "low": [0.9, 1.0, 1.1, 1.2],
            "close": [1.05, 1.15, 1.25, 1.35],
            "tick_volume": [120, 135, 142, 128],
        }
    )

    warnings = data_quality_warnings(df, symbol=symbol, timeframe_seconds=3600)

    assert not any("bars are missing" in warning for warning in warnings)


def test_data_quality_keeps_crypto_weekend_and_metal_in_session_gaps():
    friday = pd.Timestamp("2026-05-29 20:00:00", tz="UTC").timestamp()
    sunday = pd.Timestamp("2026-05-31 21:00:00", tz="UTC").timestamp()
    weekend_frame = pd.DataFrame(
        {
            "time": [friday - 3600, friday, sunday, sunday + 3600],
            "close": [1.0, 1.1, 1.2, 1.3],
            "tick_volume": [100, 100, 100, 100],
        }
    )
    in_session_frame = pd.DataFrame(
        {
            "time": [friday - 9 * 3600, friday - 8 * 3600, friday - 3 * 3600, friday - 2 * 3600],
            "close": [1.0, 1.1, 1.2, 1.3],
            "tick_volume": [100, 100, 100, 100],
        }
    )

    crypto_warnings = data_quality_warnings(
        weekend_frame,
        symbol="BTCUSD",
        timeframe_seconds=3600,
    )
    metal_warnings = data_quality_warnings(
        in_session_frame,
        symbol="XAUUSD",
        timeframe_seconds=3600,
    )

    assert any("bars are missing" in warning for warning in crypto_warnings)
    assert any("bars are missing" in warning for warning in metal_warnings)


def test_patterns_detect_returns_connection_error_payload(monkeypatch):
    def fail_connection():
        raise MT5ConnectionError(
            "Failed to connect to MetaTrader5. Ensure MT5 terminal is running."
        )

    monkeypatch.setattr(
        core_patterns, "ensure_mt5_connection_or_raise", fail_connection
    )
    monkeypatch.setattr(
        core_patterns,
        "_fetch_pattern_data",
        lambda *args, **kwargs: pytest.fail("fetch should not run"),
    )

    out = patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")

    assert (
        out["error"]
        == "Failed to connect to MetaTrader5. Ensure MT5 terminal is running."
    )
    assert out["success"] is False
    assert out["error_code"] == "mt5_connection_error"
    assert out["operation"] == "mt5_ensure_connection"
    assert isinstance(out.get("request_id"), str)


AGE = {
    "data_as_of": "2024-01-07T06:00:00Z",
    "data_age_seconds": 14_400,
    "data_stale": True,
    "stale_after_seconds": 10_800,
    "freshness": "stale, bar 4h 0m ago",
    "history_policy_ok": False,
}


def test_an_answer_says_how_old_the_bars_are_and_that_it_is_no_signal(ask):
    out = ask({"H1": random_bars(150, 1)}, mode="classic", timeframe="H1", freshness=AGE)

    assert {key: out[key] for key in AGE} == AGE
    assert out["is_signal"] is False and out["usage"] == "information_only"
    assert out["input_bar_policy"] == "closed_bars_only" and out["latest_bar_complete"] is True
    assert out["forming_candle_status"] == "excluded"


def test_a_historical_request_names_its_window_and_no_age(ask):
    out = ask(
        {"H1": random_bars(150, 1)}, mode="classic", timeframe="H1", end="2024-01-08T00:00:00Z", freshness=AGE
    )

    assert out["requested_end"] == "2024-01-08T00:00:00Z"
    assert out["effective_start"] == "2024-01-01T00:00:00Z"
    assert out["effective_end"] == out["last_bar_open"] == "2024-01-07T05:00:00Z"
    assert out["data_as_of"] == AGE["data_as_of"]
    assert not (set(AGE) - {"data_as_of"}) & set(out)


def test_patterns_detect_candlestick_rejects_non_positive_last_n_bars():
    with pytest.raises(ValidationError, match="last_n_bars"):
        PatternsDetectRequest(
            symbol="EURUSD",
            timeframe="H1",
            mode="candlestick",
            detail="full",
            last_n_bars=0,
        )


def test_select_classic_engines_uses_registry(monkeypatch):
    monkeypatch.setitem(
        core_patterns._CLASSIC_ENGINE_REGISTRY,
        "unit_test",
        lambda symbol, df, cfg, config, price: ([{"name": "Unit Test"}], None),
    )

    engines, invalid = core_patterns._select_classic_engines(
        "unit_test", ensemble=False
    )

    assert engines == ["unit_test"]
    assert invalid == []


def test_apply_config_to_obj_coerces_bool_strings():
    cfg = ClassicDetectorConfig()

    for text, value in (("true", True), ("0", False), ("yes", True), ("false", False)):
        assert _apply_config_to_obj(cfg, {"scan_historical": text}) == []
        assert cfg.scan_historical is value


def test_apply_config_to_obj_rejects_invalid_bool_strings():
    cfg = ClassicDetectorConfig()

    invalid = _apply_config_to_obj(cfg, {"scan_historical": "maybe"})

    assert cfg.scan_historical is False
    assert invalid == ["scan_historical"]


def test_patterns_detect_all_mode_rejects_insufficient_history() -> None:
    with pytest.raises(ValueError, match="requires lookback >= 150"):
        PatternsDetectRequest(symbol="EURUSD", mode="all", lookback=1)
