from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf, 0])
def test_invalid_threshold_cannot_report_a_clean_window(threshold):
    with patch.object(diagnostics, "create_mt5_gateway") as gateway:
        result = diagnostics.outliers_detect.__wrapped__("TEST", threshold=threshold)
    gateway.assert_not_called()
    assert result["error_code"] == "invalid_parameter"
    assert "threshold" in result["error"]


def _detect(close, method="mad", fields="return"):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(len(close)) * 3600, "close": close})
    if "volume" in fields:
        frame["tick_volume"] = [10] * (len(close) - 1) + [100]
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        return diagnostics.outliers_detect.__wrapped__(
            "TEST", score_fields=fields, method=method, detail="full",
        )


@pytest.mark.parametrize("method", ["mad", "iqr", "zscore"])
def test_flat_bars_do_not_flag_first_or_missing_returns(method):
    result = _detect([100] * 20 + [np.nan, 100, np.inf, 100], method)
    assert result["outliers_total"] == 0
    assert result["items"] == []


def test_zero_scale_still_detects_real_spikes_with_partial_bar_data():
    result = _detect([100] * 20 + [110, np.nan], fields="return,volume")
    assert result["outliers_total"] == 2
    volume = next(item for item in result["items"] if "volume" in item["fields"])
    assert volume["fields"] == ["volume"]
    assert "return" not in volume["field_scores"]
    assert volume["open"] is None and volume["close"] is None


@pytest.mark.parametrize("method", ["zscore", "mad", "iqr"])
@pytest.mark.parametrize("exponent", [-1060, 1019])
def test_outlier_scores_are_unit_invariant_for_extreme_finite_samples(method, exponent):
    values = pd.Series([-30.0, -4, np.nan, -1, 0, 1, 2, 25, 30])
    with np.errstate(over="raise", invalid="raise"):
        actual = diagnostics._robust_scores(np.ldexp(values, exponent), method)
    expected = diagnostics._robust_scores(values, method)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert np.isfinite(actual.dropna()).all() and actual.isna().sum() == 1


@pytest.mark.parametrize("method", ["mad", "iqr"])
def test_zero_scale_spikes_do_not_borrow_the_requested_threshold(method):
    result = _detect([100] * 21, method, fields="return,volume")
    spike, = result["items"]
    assert spike["fields"] == spike["unbounded_fields"] == ["volume"]
    assert spike["score"] is None
    assert spike["field_scores"] == {"volume": None, "return": 0}


def test_gap_outlier_total_covers_the_whole_window_even_when_rows_are_limited():
    frame = pd.DataFrame({"time": 1704067200 + np.arange(40) * 3600, "close": 100, "tick_volume": 10})
    for index in (10, 20, 30):
        frame.loc[index:, "time"] += 2 * 86400
        frame.loc[index, "tick_volume"] = 200
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        result = diagnostics.outliers_detect.__wrapped__("TEST", score_fields="volume", limit=1)
    assert result["count"] == 1
    assert result["outliers_total"] == result["session_gap_outliers"] == 3


@pytest.mark.parametrize("bad", [np.inf, -1000, True, 3+1j])
def test_bad_volume_cannot_choose_the_source_or_count_as_a_spike(bad):
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(30) * 3600, "close": 100,
        "real_volume": [0] * 29 + [bad], "tick_volume": [10] * 28 + [100, -1],
    })
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        result = diagnostics.outliers_detect.__wrapped__("TEST", score_fields="volume", detail="full")
    assert result["volume_source"] == "tick_volume"
    assert [row["volume"] for row in result["items"]] == [100]
    assert result["items"][0]["close"] == 100


def test_inverted_ranges_cannot_create_spikes_or_certify_a_clean_sample():
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(30) * 3600, "close": 100,
        "high": [101] * 28 + [0, 109], "low": 99, "tick_volume": [10] * 28 + [100, 10],
    })
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        result = diagnostics.outliers_detect.__wrapped__("TEST", score_fields="range,volume")
        assert result["scored_observations"] == {"range": 29, "volume": 30}
        assert [row["fields"] for row in result["items"]] == [["volume"], ["range"]]
        frame["high"] = 0
        result = diagnostics.outliers_detect.__wrapped__("TEST", score_fields="range")
        assert result["error_code"] == "insufficient_data"
