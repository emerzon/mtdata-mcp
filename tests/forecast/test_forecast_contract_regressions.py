from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.forecast import forecast_engine as fe
from mtdata.forecast import forecast_preprocessing as fp
from mtdata.forecast.interface import ForecastMethod
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.utils.time import _format_time_minimal, bar_close_epoch


def _history_frame(rows: int = 100) -> pd.DataFrame:
    close = np.linspace(100.0, 105.0, rows)
    return pd.DataFrame(
        {
            "time": np.arange(rows, dtype=float) * 3600.0 + 1_700_000_000.0,
            "open": close - 0.2,
            "high": close + 0.4,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1_000.0, 2_000.0, rows),
        }
    )


def test_feature_forecast_rejects_incompatible_method_before_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fe, "_get_available_methods", lambda: ("naive",))

    def unexpected_fetch(*args, **kwargs):
        raise AssertionError("history must not be fetched for unsupported features")

    monkeypatch.setattr(fe, "_fetch_history", unexpected_fetch)

    result = fe.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="naive",
        features={
            "include": ["volume"],
            "observed_future_policy": "carry_forward",
        },
    )

    assert result["error_code"] == "feature_consumption_unsupported"
    assert result["incompatible_methods"] == [
        {
            "method": "naive",
            "supports_historical_exog": False,
            "supports_future_exog": False,
        }
    ]


@pytest.mark.parametrize("attested", ["missing", "valid", "fractional", "flag", "wrong_sample"])
def test_feature_forecast_requires_matching_runtime_attestation(
    monkeypatch: pytest.MonkeyPatch,
    attested: str,
) -> None:
    class FeatureAdapter(ForecastMethod):
        name = "feature_model"
        supports_historical_exog = True
        supports_future_exog = True

    monkeypatch.setattr(fe, "_get_available_methods", lambda: ("feature_model",))
    monkeypatch.setattr(
        fe.ForecastRegistry,
        "get",
        staticmethod(lambda _name: FeatureAdapter()),
    )

    def fake_run(**kwargs):
        metadata = {}
        if attested != "missing":
            feature_count = int(kwargs["X"].shape[1])
            metadata = {
                "diagnostics": {
                    "feature_consumption": {
                        "status": "consumed",
                        "historical_consumed": True,
                        "future_consumed": True,
                        "historical_rows": int(len(kwargs["target_series"])),
                        "future_rows": int(len(kwargs["future_exog"])),
                        "n_features": feature_count,
                        "adapter_columns": [
                            f"x{index}" for index in range(feature_count)
                        ],
                    }
                }
            }
            diagnostics = metadata["diagnostics"]
            consumed = diagnostics["feature_consumption"]
            if attested == "fractional":
                consumed["future_rows"] = 2.5
            elif attested == "flag":
                consumed["n_features"] = True
            elif attested == "wrong_sample":
                diagnostics["target_points_used"] = consumed["historical_rows"] = 99
        return np.array([105.1, 105.2]), None, metadata

    monkeypatch.setattr(fe, "_run_registered_forecast_method", fake_run)
    result = fe.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="feature_model",
        horizon=2,
        ci_alpha=None,
        features={
            "include": ["volume"],
            "observed_future_policy": "carry_forward",
        },
        prefetched_df=_history_frame(),
    )

    if attested != "valid":
        assert result["error_code"] == "feature_consumption_unverified"
        if attested == "missing":
            assert "attestation is missing" in result["error"]
    else:
        assert result["success"] is True
        assert result["diagnostics"]["feature_consumption"]["status"] == "consumed"


def test_selectkbest_applies_fitted_columns_to_prediction_rows() -> None:
    frame = _history_frame(20)
    future_times = [float(frame["time"].iloc[-1]) + 3600.0 * step for step in (1, 2)]

    training, future, info = fp.prepare_features(
        frame,
        {
            "include": ["open", "high", "low", "volume"],
            "observed_future_policy": "carry_forward",
        },
        future_times,
        2,
        dimred_method="selectkbest",
        dimred_params={"k": 2},
    )

    assert training is not None and training.shape == (20, 2)
    assert future is not None and future.shape == (2, 2)
    assert info["dimred_method"] == "selectkbest"
    assert info["dimred_n_features"] == 2
    assert info["selected_columns"] == ["selectkbest_0", "selectkbest_1"]
    assert future[0].tolist() == future[1].tolist()


def test_tsne_is_rejected_as_forecast_preprocessing() -> None:
    with pytest.raises(ValidationError, match="cannot transform out-of-sample"):
        ForecastGenerateRequest(
            symbol="EURUSD",
            features={"include": ["volume"]},
            dimred={"method": "tsne"},
        )

    frame = _history_frame(20)
    with pytest.raises(ValueError, match="cannot transform out-of-sample"):
        fp.prepare_features(
            frame,
            {
                "include": ["volume"],
                "observed_future_policy": "carry_forward",
            },
            [float(frame["time"].iloc[-1]) + 3600.0],
            1,
            dimred_method="tsne",
        )


@pytest.mark.parametrize("override", [
    {"horizon": True}, {"horizon": 1.2}, {"horizon": "unknown"}, {"horizon": 501},
    {"lookback": "3.00000000000000001"}, {"lookback": False}, {"lookback": 0}, {"lookback": np.inf},
    {"params": {"seasonality": True}}, {"params": {"seasonality": 1.2}}, {"params": {"seasonality": -1}},
])
def test_engine_and_training_refuse_ambiguous_budgets_before_retrieval(monkeypatch, override):
    monkeypatch.setattr(fe, "_fetch_history", lambda *a, **kw: pytest.fail("unexpected history fetch"))
    with pytest.raises(ValueError, match="integer"):
        fe.build_training_spec(symbol="TEST", method="naive", **override)
    result = fe.forecast_engine(symbol="TEST", method="naive", **override)
    assert result["error_code"] == "invalid_forecast_window"


@pytest.mark.parametrize("prefetched", [True, False])
@pytest.mark.parametrize("as_of", [None, "2024-01-01T00:00:00Z"])
def test_lookback_caps_the_same_sample_for_training_and_inference(monkeypatch, prefetched, as_of):
    history = _history_frame()
    monkeypatch.setattr(fe, "_fetch_history", lambda symbol, timeframe, need, *a: history.tail(need).reset_index(drop=True))
    monkeypatch.setattr(fe, "get_symbol_info_cached", lambda symbol: None)
    args = dict(symbol="EURUSD", method="naive", horizon=2, lookback=10, as_of=as_of,
                prefetched_df=history if prefetched else None)
    training = fe.build_training_spec(**args)
    assert training.series.tolist() == history.close.tolist()[-10:]
    result = fe.forecast_engine(**args)
    assert result["diagnostics"]["history_bars_used"] == 10
    assert result["diagnostics"]["history_start_epoch"] == history.time.iloc[-10]
    assert result["diagnostics"]["target_points_used"] == 10


@pytest.mark.parametrize("quantity", ["price", "return"])
@pytest.mark.parametrize("column,position,bad", [
    ("close", 99, np.nan), ("close", 90, np.nan), ("close", 99, np.inf), ("close", 90, True),
    ("close", 90, 0), ("time", 99, np.nan), ("time", 90, 1_700_000_000),
])
def test_missing_or_disordered_history_cannot_be_retagged_at_the_latest_bar(monkeypatch, quantity, column, position, bad):
    history = _history_frame()
    history[column] = history[column].astype(object)
    history.loc[position, column] = bad
    monkeypatch.setattr(fe, "_run_registered_forecast_method", lambda **kw: pytest.fail("invalid inputs reached model"))
    args = dict(symbol="EURUSD", method="naive", horizon=2, prefetched_df=history, quantity=quantity)
    with pytest.raises(ValueError):
        fe.build_training_spec(**args)
    assert fe.forecast_engine(**args)["error_code"] == "invalid_forecast_history"


def test_custom_target_warmup_is_allowed_but_missing_final_observations_are_not():
    history = _history_frame()
    history["indicator"] = history.close.rolling(10).mean()
    args = dict(symbol="EURUSD", method="naive", prefetched_df=history, target_spec={"base": "indicator"})
    context = fe.build_training_spec(**args)
    assert context.series.index.tolist() == list(range(9, 100))
    history.loc[99, "indicator"] = np.nan
    with pytest.raises(ValueError, match="latest bar"):
        fe.build_training_spec(**args)


def test_explicit_lookback_shortfall_degrades_forecast_reliability() -> None:
    result = fe.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="naive",
        horizon=3,
        lookback=100,
        start="2026-08-20",
        end="2026-08-21",
        ci_alpha=None,
        prefetched_df=_history_frame(45),
    )

    assert result["success"] is True
    assert result["history_sample_ok"] is False
    assert result["forecast_reliability"] == "low"
    assert result["forecast_reliability_reason"] == (
        "below_method_minimum_and_requested_lookback"
    )
    assert result["method_minimum_history_bars"] == 100
    assert result["method_history_shortfall_bars"] == 55
    assert result["lookback_satisfied"] is False
    assert result["lookback_shortfall_bars"] == 55
    assert any("45 of 100 bars" in warning["message"] for warning in result["warnings"])


def test_thin_theta_history_reports_method_minimum_in_compact_fields() -> None:
    result = fe.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="theta",
        horizon=10,
        lookback=40,
        ci_alpha=None,
        prefetched_df=_history_frame(40),
    )

    assert result["success"] is True
    assert result["history_sample_ok"] is False
    assert result["forecast_reliability"] == "low"
    assert result["forecast_reliability_reason"] == "below_method_minimum_history"
    assert result["recommended_history_bars"] == 300
    assert result["method_minimum_history_bars"] == 300
    assert result["method_history_satisfied"] is False
    assert result["method_history_shortfall_bars"] == 260
    assert result["lookback_satisfied"] is True
    assert result["history_sample_issues"] == [
        {
            "code": "history_below_method_minimum",
            "method": "theta",
            "required_bars": 300,
            "received_bars": 40,
            "shortfall_bars": 260,
        }
    ]
    assert result["diagnostics"]["history_fetch_bars_requested"] == 40
    assert result["diagnostics"]["minimum_history_bars_requested"] == 300
    assert any("minimum history is 300 bars" in warning["message"] for warning in result["warnings"])


def test_historical_range_uses_information_cutoff_for_target_states() -> None:
    times = [
        datetime(2026, 8, 21, hour, tzinfo=timezone.utc).timestamp()
        for hour in (19, 20, 21)
    ]
    frame = pd.DataFrame(
        {
            "time": times,
            "open": [1.0, 1.1, 1.2],
            "high": [1.1, 1.2, 1.3],
            "low": [0.9, 1.0, 1.1],
            "close": [1.05, 1.15, 1.25],
        }
    )

    result = fe.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="naive",
        horizon=3,
        start="2026-08-21",
        end="2026-08-21",
        ci_alpha=None,
        prefetched_df=frame,
    )

    reference_epoch = bar_close_epoch(float(times[-1]), "H1")
    assert result["forecast_bar_states"] == ["future", "future", "future"]
    assert result["bar_state_reference"] == "historical_cutoff"
    assert result["bar_state_reference_time"] == _format_time_minimal(reference_epoch)
