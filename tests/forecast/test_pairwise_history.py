import inspect

import numpy as np
import pandas as pd
import pytest

from mtdata.core.causal import common, cross
from mtdata.utils.time import bar_close_epoch, format_epoch_utc


def _feeds():
    index = pd.date_range("2025-01-01", periods=600, freq="h")
    rng = np.random.default_rng(2)
    return {
        "LEFT": pd.Series(rng.uniform(1, 2, 450), index=index[:450]),
        "RIGHT": pd.Series(rng.uniform(10, 20, 600), index=index),
    }


def test_cross_correlation_expands_across_sessions_independently_of_lag(monkeypatch):
    feeds = _feeds()
    calls = []

    def fetch(symbol, tf, count, **kwargs):
        calls.append(count)
        return feeds[symbol].tail(count), None

    monkeypatch.setattr(cross, "_causal_connection_error", lambda: None)
    monkeypatch.setattr(cross, "_fetch_series_for_window", fetch)
    calculate = inspect.unwrap(cross.cross_correlation)
    controls = []
    for lag in (0, 2, 24):
        result = calculate("LEFT,RIGHT", max_lag=lag, window_bars=100, bootstrap_samples=20)
        assert result["zero_lag"]["samples"] == 100
        controls.append(result["zero_lag"]["correlation"])
        assert result["context"]["data_as_of"] == format_epoch_utc(
            feeds["LEFT"].index[-1].tz_localize("UTC").timestamp() + 3600
        )
    assert len(set(controls)) == 1
    assert calculate("LEFT,RIGHT", max_lag=2, window_bars=60)["zero_lag"]["samples"] == 60
    calls.clear()
    limited = calculate("LEFT,RIGHT", max_lag=2, window_bars=60, start="2025-01-17")
    assert limited["error_code"] == "insufficient_overlap"
    assert len(calls) == 2


@pytest.mark.parametrize("tf", ["H1", "D1", "MN1"])
def test_pair_close_uses_aligned_end_and_discloses_heterogeneous_windows(tf):
    feeds = _feeds()
    first, last = "2025-01-01T00:00Z", "2025-02-01T00:00Z"
    rows = [{"left": "LEFT", "right": "RIGHT", "period_end": first}]

    def close(value):
        return format_epoch_utc(bar_close_epoch(pd.Timestamp(value).timestamp(), tf))

    for mapping in (feeds, dict(reversed(feeds.items()))):
        context = common._pairwise_analysis_context(rows, timeframe=tf, series_map=mapping)
        assert context["data_as_of"] == close(first)
    rows.append({"left": "RIGHT", "right": "OTHER", "period_end": last})
    context = common._pairwise_analysis_context(rows, timeframe=tf, series_map=feeds)
    assert "data_as_of" not in context
    assert context["data_as_of_range"] == {"oldest": close(first), "newest": close(last)}


def test_forming_bar_does_not_advance_completed_pair_close():
    feeds = _feeds()
    feeds["LEFT"].attrs["forming_candle_included"] = True
    index = feeds["LEFT"].index
    context = common._analysis_time_contract(timeframe="H1", series_map=feeds, sample_index=index)
    assert context["data_as_of"] == format_epoch_utc(index[-1].tz_localize("UTC").timestamp())
