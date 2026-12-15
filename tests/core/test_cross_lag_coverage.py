from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core.causal import cross


@pytest.mark.parametrize(("count", "overlap", "max_lag", "valid"), [(50, 50, 3, False), (52, 50, 10, False), (50, 40, 3, True), (53, 50, 3, True)])
def test_cross_correlation_requires_overlap_for_the_entire_search(count, overlap, max_lag, valid):
    index = pd.date_range("2024-01-01", periods=count, freq="h")
    rng = np.random.default_rng(42)
    left = pd.Series(rng.normal(size=count), index=index)
    right = pd.Series(rng.normal(size=count), index=index)
    raw = cross.cross_correlation
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    with patch.object(cross, "_causal_connection_error", return_value=None), patch.object(cross, "_fetch_series_for_window", side_effect=[(left, None), (right, None)]):
        result = raw("EURUSD,GBPUSD", window_bars=count, min_overlap=overlap, max_lag=max_lag, transform="level", bootstrap_samples=20, detail="full")
    if valid:
        assert result["success"] is True
        assert result["context"]["lag_tests"] == 2 * max_lag + 1
    else:
        assert result["error_code"] == "insufficient_overlap"
        assert "testing every lag" in result["error"]


def _correlate(values, max_lag):
    index = pd.date_range("2024-01-01", periods=len(values), freq="h")
    series = pd.Series(values, index=index)
    with patch.object(cross, "_causal_connection_error", return_value=None), patch.object(
        cross, "_fetch_series_for_window", return_value=(series, None),
    ):
        return cross.cross_correlation.__wrapped__(
            "EURUSD,GBPUSD", transform="level", max_lag=max_lag,
            min_overlap=20, bootstrap_samples=20, detail="full",
        )


def test_unrounded_correlations_select_the_true_peak():
    values = np.arange(100) + np.random.default_rng(5).normal(0, 0.005, 100)
    result = _correlate(values, 3)
    assert all(row["correlation"] == 1 for row in result["items"])
    assert result["best"]["lag"] == 0
    assert "tied_lags" not in result["best"]


def test_equal_lags_do_not_invent_a_leader():
    result = _correlate(np.arange(100), 2)
    assert result["best"]["lag"] == 0
    assert result["best"]["tied_lags"] == [-2, -1, 0, 1, 2]
    assert result["best_nonzero"]["selection"] == "tied_lags"
    assert result["best_nonzero"]["leader"] is None


def test_zero_lag_only_is_not_a_failed_boundary_search():
    result = _correlate(np.arange(100), 0)
    assert result["best"]["lag_search_boundary_hit"] is False
    assert not any("boundary" in warning for warning in result["warnings"])


@pytest.mark.parametrize("interval, leader", [((-0.1, 0.2), None), ((None, None), None), ((0.4, 1), "A")])
def test_selected_nonzero_peak_uses_one_inference_decision(interval, leader):
    index = pd.date_range("2024-01-01", periods=100, freq="h")
    left = pd.Series(np.random.default_rng(4).normal(size=100), index=index)
    right = left.shift(2, fill_value=0)
    with patch.object(cross, "_causal_connection_error", return_value=None), patch.object(
        cross, "_fetch_series_for_window", side_effect=[(left, None), (right, None)],
    ), patch.object(cross, "_block_bootstrap_correlation_ci", return_value=interval) as bootstrap:
        result = cross.cross_correlation.__wrapped__("A,B", transform="diff", max_lag=4)
    assert result["best"]["lag"] == 2
    assert result["best"] == result["best_nonzero"]
    assert result["best"]["leader"] == leader
    assert bootstrap.call_count == 1
