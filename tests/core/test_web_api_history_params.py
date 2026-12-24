from __future__ import annotations

import inspect
import os
from unittest.mock import MagicMock, patch

import pytest

from mtdata.core import web_api
from mtdata.utils.mt5 import mt5_connection

from .web_api._broker import local_client


def test_history_timestamp_format_defaults_to_iso_utc() -> None:
    parameter = inspect.signature(web_api.get_history).parameters["timestamp_format"]

    assert parameter.default == "iso_utc"


def test_wavelet_catalog_only_offers_discrete_denoising_families():
    pywt = pytest.importorskip("pywt")
    response = web_api.get_wavelets()
    assert response["available"]
    assert set(response["wavelets"]) == set(pywt.wavelist(kind="discrete"))
    assert set(response["families"]) == set(response["by_family"])
    assert all(response["by_family"].values())
    assert {name for names in response["by_family"].values() for name in names} == set(response["wavelets"])


@pytest.mark.parametrize("method,params", [
    ("sma", "window=3.5"), ("ema", '{"alpha":true}'), ("ema", "lenght=3"),
    ("kalman", '{"params":{"q":1,"process_var":2}}'), ("sma", "columns=close,window=-1"),
    ("kalman", '{"q":1,"params":{"process_var":2}}'), ("sma", '{"params":{},"unkown":5}'),
    ("sma", '{"params":{"window":2,"window":3}}'), ("sma", '{"when":"post_ti","when":"pre_ti"}'),
    ("stl", '{"causality":"zero_phase"}'), ("emaa", "span=3"),
])
def test_history_returns_filter_configuration_errors_before_connecting(method, params):
    with (
        patch.object(mt5_connection, "_ensure_connection") as connect,
        patch.object(web_api, "_fetch_candles_impl") as fetch,
    ):
        response = local_client().get("/api/history", params={
            "symbol": "TEST", "denoise_method": method, "denoise_params": params,
        })
    assert response.status_code == 422
    assert response.json()["error_code"] == "denoise_params_invalid"
    connect.assert_not_called()
    fetch.assert_not_called()


def test_history_merges_flat_and_nested_tuning_without_losing_pipeline_controls():
    with (
        patch.object(mt5_connection, "_ensure_connection", return_value=True),
        patch.object(web_api, "_fetch_candles_impl", return_value={"data": [{"time": 1.0}]}) as fetch,
    ):
        web_api.get_history(
            symbol="TEST", denoise_method=" KAMA ",
            denoise_params='{"window":7,"fast":3,"params":{"window":9},"suffix":"_ma","when":"pre_ti"}',
        )
    spec = fetch.call_args.kwargs["denoise"]
    assert spec["params"] == {"window": 9, "fast": 3, "slow": 30}
    assert spec["suffix"] == "_ma"
    assert spec["when"] == "pre_ti"


def test_history_uses_start_end_ohlcv_and_preserves_canonical_compact_shape() -> None:
    payload = {
        "success": True,
        "query_applied": {
            "mode": "range",
            "start": "2025-01-01T00:00:00.000000Z",
            "end": "2025-01-01T03:00:00.000000Z",
        },
        "data": [
            {"time": 1735689600.0, "close": 1.1},
            {"time": 1735693200.0, "close": 1.2},
            {"time": 1735696800.0, "close": 1.3},
        ],
        "has_forming_candle": True,
        "forming_candle_status": "included",
        "forming_candle_included": True,
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._fetch_candles_impl", return_value=payload
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="EURUSD",
            timeframe="H1",
            limit=3,
            start="2025-01-01 00:00",
            end="2025-01-01 03:00",
            ohlcv="close",
            include_incomplete=False,
        )

    # Web API preserves the canonical compact candles payload. The status is
    # retained when a forming bar exists, while redundant booleans are omitted.
    assert len(res["data"]) == 3
    assert res["count"] == 3
    assert "candles" not in res
    assert "has_forming_candle" not in res
    assert res["forming_candle_status"] == "included"
    assert "forming_candle_included" not in res
    assert "last_candle_open" not in res
    kwargs = mock_fetch.call_args.kwargs
    assert kwargs["start"] == "2025-01-01T00:00:00.000000Z"
    assert kwargs["end"] == "2025-01-01T03:00:00.000000Z"
    assert res["query_applied"]["start"] == "2025-01-01 00:00"
    assert res["query_applied"]["end"] == "2025-01-01 03:00"
    assert kwargs["ohlcv"] == "close"
    assert kwargs["include_incomplete"] is False
    assert kwargs["time_as_epoch"] is False
    assert all(isinstance(row["time"], (int, float)) for row in res["data"])


def test_history_forwards_indicators_and_keeps_compact_columns() -> None:
    payload = {
        "success": True,
        "data": [
            {
                "time": 1735689600.0,
                "open": 1.1,
                "high": 1.2,
                "low": 1.0,
                "close": 1.15,
                "ema_20": 1.14,
                "rsi_14": 55.0,
            }
        ],
        "indicator_columns": ["ema_20", "rsi_14"],
        "indicators_spec": "EMA(20), RSI(14)",
        "meta": {
            "diagnostics": {
                "indicators": {
                    "requested": True,
                    "spec": "EMA(20), RSI(14)",
                    "added_columns": ["ema_20", "rsi_14"],
                }
            }
        },
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._fetch_candles_impl", return_value=payload
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="EURUSD",
            timeframe="H1",
            limit=1,
            indicators="EMA(20), RSI(14)",
        )

    assert res["data"][0]["ema_20"] == 1.14
    assert res["data"][0]["rsi_14"] == 55.0
    assert res["indicator_columns"] == ["ema_20", "rsi_14"]
    assert res["indicators_spec"] == "EMA(20), RSI(14)"
    assert "meta" not in res
    forwarded = mock_fetch.call_args.kwargs["indicators"]
    names = [
        item.get("name") if isinstance(item, dict) else item
        for item in (forwarded if isinstance(forwarded, list) else [forwarded])
    ]
    assert [str(name).upper() for name in names] == ["EMA", "RSI"]


def test_chart_history_retains_filter_status_and_prefiltered_indicator_identity():
    payload = {
        "success": True,
        "data": [{"time": 1735689600.0, "close": 1.1, "close_ma": 1.2, "ema_20_ma": 1.15}],
        "indicator_input": "pre_ti_denoised_ohlcv",
        "indicator_column_suffix": "_ma",
        "indicator_columns": ["ema_20_ma"],
        "denoise_status": "applied",
        "denoise": {"applications": [{
            "method": "sma", "when": "pre_ti", "suffix": "_ma", "keep_original": True,
            "added_columns": ["close_ma"], "causality": "causal",
        }]},
    }
    with (
        patch.object(mt5_connection, "_ensure_connection", return_value=True),
        patch.object(web_api, "_fetch_candles_impl", return_value=payload),
    ):
        result = web_api.get_history(
            symbol="TEST", indicators="EMA(20)", denoise_method="sma",
            denoise_params='{"when":"pre_ti","suffix":"_ma"}',
        )
    assert result["denoise_status"] == "applied"
    assert result["denoise_columns"] == ["close"]
    assert result["indicator_column_suffix"] == "_ma"
    assert result["indicator_input"] == "pre_ti_denoised_ohlcv"
    assert result["data"][0]["ema_20_ma"] == 1.15


def test_history_passes_include_spread() -> None:
    payload = {
        "success": True,
        "data": [
            {"time": 1735689600.0, "close": 1.1, "spread": 12},
        ],
        "has_forming_candle": False,
        "forming_candle_status": "none",
        "forming_candle_included": False,
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._fetch_candles_impl", return_value=payload
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="EURUSD",
            timeframe="H1",
            limit=1,
            ohlcv="close",
            include_spread=True,
        )

    assert res["data"][0]["spread"] == 12
    kwargs = mock_fetch.call_args.kwargs
    assert kwargs["include_spread"] is True


def test_history_accepts_iso_timestamp_format() -> None:
    payload = {
        "success": True,
        "data": [
            {"time": "2025-01-01T00:00:00Z", "close": 1.1},
        ],
        "has_forming_candle": False,
        "forming_candle_status": "none",
        "forming_candle_included": False,
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._fetch_candles_impl", return_value=payload
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="EURUSD",
            timeframe="H1",
            limit=1,
            ohlcv="close",
            timestamp_format="iso",
        )

    assert res["data"][0]["time"] == "2025-01-01T00:00:00Z"
    kwargs = mock_fetch.call_args.kwargs
    assert kwargs["time_as_epoch"] is False


def test_history_labels_explicit_epoch_timestamps_as_utc_seconds() -> None:
    payload = {
        "success": True,
        "data": [{"time": 1735689600.0, "close": 1.1}],
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._fetch_candles_impl",
        return_value=payload,
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="EURUSD",
            timeframe="H1",
            limit=1,
            timestamp_format="epoch",
        )

    assert res["timestamp_format"] == "epoch_seconds"
    assert "timestamp_unit" not in res
    assert mock_fetch.call_args.kwargs["time_as_epoch"] is True


def test_history_non_causal_denoise_without_opt_in_returns_400() -> None:
    """l1_trend (and peers) must not 500 when causality opt-in is missing."""
    from fastapi import HTTPException

    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._get_denoise_methods",
        return_value={
            "methods": [
                {
                    "method": "l1_trend",
                    "available": True,
                    "requires": "",
                }
            ]
        },
    ), patch("mtdata.core.web_api._fetch_candles_impl") as mock_fetch:
        try:
            web_api.get_history(
                symbol="BTCUSD",
                timeframe="H1",
                limit=10,
                denoise_method="l1_trend",
                denoise_params='{"params":{}}',
            )
            raised = None
        except HTTPException as exc:
            raised = exc

    assert raised is not None
    assert raised.status_code == 400
    detail = raised.detail
    assert isinstance(detail, dict)
    assert detail.get("code") == "denoise_non_causal_requires_opt_in" or (
        isinstance(detail.get("error"), str)
        and "zero-phase" in detail["error"].lower()
    ) or (
        isinstance(detail, dict)
        and "zero-phase" in str(detail).lower()
    )
    mock_fetch.assert_not_called()


def test_history_non_causal_denoise_with_zero_phase_reaches_fetch() -> None:
    payload = {
        "success": True,
        "data": [{"time": 1735689600.0, "close": 1.1, "close_dn": 1.05}],
    }
    with patch.object(mt5_connection, "_ensure_connection", return_value=True), patch(
        "mtdata.core.web_api._get_denoise_methods",
        return_value={"methods": [{"method": "l1_trend", "available": True, "requires": ""}]},
    ), patch(
        "mtdata.core.web_api._fetch_candles_impl",
        return_value=payload,
    ) as mock_fetch:
        res = web_api.get_history(
            symbol="BTCUSD",
            timeframe="H1",
            limit=10,
            denoise_method="l1_trend",
            denoise_params='{"params":{},"causality":"zero_phase"}',
            timestamp_format="epoch",
        )

    assert res["data"][0]["close_dn"] == 1.05
    denoise = mock_fetch.call_args.kwargs.get("denoise") or mock_fetch.call_args.kwargs
    # denoise may be nested in request path via use case; assert fetch was invoked
    mock_fetch.assert_called_once()
