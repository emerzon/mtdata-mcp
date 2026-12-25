"""Bars, dates and settings of a pattern request."""

import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.core import patterns as core_patterns
from mtdata.core import patterns_use_cases
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.patterns.common import data_quality_warnings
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

    monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", fail_connection)
    monkeypatch.setattr(patterns_use_cases, "load_bars", lambda *_: pytest.fail("no bars should be loaded"))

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
    out = ask({"H1": random_bars(150, 1)}, mode="classic", timeframe="H1", freshness={**AGE, "note": "closed"})

    assert {key: out[key] for key in AGE} == AGE and out.get("note") != "closed"
    assert out["is_signal"] is False
    assert out["input_bar_policy"] == "closed_bars_only" and out["latest_bar_complete"] is True
    assert out["forming_candle_status"] == "excluded"


def test_a_request_for_the_past_names_its_bars_and_no_age(ask):
    out = ask(
        {"H1": random_bars(150, 1)}, mode="classic", timeframe="H1", end="2024-01-08T00:00:00Z", freshness=AGE
    )

    assert (out["first_bar"], out["last_bar"]) == ("2024-01-01T00:00Z", "2024-01-07T05:00Z")
    assert not set(AGE) & set(out)


@pytest.mark.parametrize("lookback", [0, 20_001])
def test_a_lookback_out_of_range_is_refused(lookback):
    with pytest.raises(ValidationError, match="lookback"):
        PatternsDetectRequest(symbol="EURUSD", lookback=lookback)


@pytest.mark.parametrize("option, mode, works_with", [
    ({"whitelist": "doji"}, "all", "mode=candlestick"),
    ({"robust_only": True}, "harmonic", "mode=candlestick or mode=all"),
    ({"engine": "native"}, "candlestick", "mode=classic"),
    ({"ensemble": True}, "all", "mode=classic"),
])
def test_options_of_another_mode_are_refused(option, mode, works_with):
    with pytest.raises(ValidationError, match=f"{next(iter(option))} works only with {works_with}"):
        PatternsDetectRequest(symbol="EURUSD", mode=mode, **option)


def test_an_unknown_mode_names_the_valid_ones():
    with pytest.raises(ValidationError, match="'all'"):
        PatternsDetectRequest(symbol="EURUSD", mode="chart")


@pytest.mark.parametrize("alias", ["elliott_wave", "elliott-wave"])
def test_the_full_name_of_elliott_waves_is_accepted(alias):
    assert PatternsDetectRequest(symbol="EURUSD", mode=alias).mode == "elliott"


def test_smoothing_takes_the_name_of_a_filter_or_its_settings():
    denoise = PatternsDetectRequest.model_json_schema()["properties"]["denoise"]

    assert {"type": "string"} in denoise["anyOf"] and {"$ref": "#/$defs/DenoiseSpec"} in denoise["anyOf"]
