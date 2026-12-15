from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import temporal


def _analyze(frame, **kwargs):
    with (
        patch.object(temporal, "create_mt5_gateway"),
        patch.object(temporal, "resolve_public_symbol", return_value=("TEST", None)),
        patch.object(temporal, "get_symbol_info_cached", return_value=None),
        patch.object(temporal, "_symbol_ready_guard", return_value=nullcontext((None, None))),
        patch.object(temporal, "_fetch_rates", return_value=(frame, None)),
    ):
        return temporal.temporal_analyze.__wrapped__(
            "TEST", timeframe="M1", timezone="UTC", min_bars=0, **kwargs,
        )


@pytest.mark.parametrize("detail", ["full", "compact", "standard", "summary"])
def test_temporal_ranking_counts_only_usable_returns(detail):
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(120) * 60, "open": 100.0,
        "close": [110] * 29 + [np.nan] * 31 + [101] * 30 + [np.nan] * 30,
    })
    result = _analyze(frame, group_by="hour", detail=detail, return_basis="bar_open")
    assert result["best"]["group_label"] == "01:00"
    assert result["best"]["ranking_filter"]["excluded_groups"] == ["00:00"]
    warning, = result["sample_warnings"]
    assert warning["bars"] == 60
    assert warning["return_observations"] == 29
    assert warning["recommended_min_return_observations"] == 30


def test_temporal_ranking_requires_returns_in_repeated_months():
    frame = pd.DataFrame({
        "time": np.r_[1704067200 + np.arange(60) * 60, 1735689600],
        "close": np.arange(61) + 100,
    })
    result = _analyze(frame, group_by="month", detail="compact")
    assert "best" not in result
    warning, = result["sample_warnings"]
    assert warning["distinct_period_instances"] == 2
    assert warning["return_period_instances"] == 1
    assert warning["return_observations"] == 59


def test_temporal_observations_ignore_flags_and_choose_one_volume_unit_after_filters():
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(6) * 60, "close": [100, True, 110, 121, 133, 145],
        "real_volume": [0, True, -1, np.inf, 100, 200], "tick_volume": [0, 20, -1, np.inf, 10, 10],
    })
    result = _analyze(frame, group_by="hour", detail="full", time_range="00:00-00:04")
    assert result["volume_source"] == "tick_volume"
    assert result["overall"]["return_observations"] == 1
    assert result["overall"]["avg_return_pct"] == 10
    assert result["overall"]["avg_volume"] == 10


def test_temporal_range_excludes_inverted_or_inconsistent_extremes_independently():
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(6) * 60, "close": 100, "open": 100,
        "high": [101, 90, 97, True, np.inf, 102], "low": [99, 110, 90, 0, 99, 98],
    })
    result = _analyze(frame, group_by="hour", detail="full")
    for stats in (result["overall"], result["groups"][0]):
        assert stats["avg_range"] == stats["avg_range_pct"] == 3
        assert stats["return_observations"] == 5


def test_log_win_rate_keeps_small_real_gains_at_large_price_scales():
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(60) * 60, "open": 1e280, "close": np.nextafter(1e280, np.inf),
    })
    result = _analyze(frame, group_by="hour", detail="full", return_basis="bar_open", return_mode="log")
    assert result["best"]["win_rate_pct"] == 100
    assert 0 < result["best"]["avg_return_pct"] < 1e-10


def test_temporal_statistics_survive_overflowing_sums_and_squared_deviations():
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(60) * 60, "open": 1.0,
        "close": [1e306, 1.6e306] * 30, "high": 1.5e308, "low": 1.0, "real_volume": 1e308,
    })
    with np.errstate(over="raise", invalid="raise"):
        result = _analyze(frame, group_by="hour", detail="full", return_basis="bar_open")
    for stats in (result["overall"], result["groups"][0], result["best"]):
        assert stats["avg_return_pct"] == pytest.approx(1.3e308)
        assert stats["median_return_pct"] == pytest.approx(1.3e308)
        assert stats["avg_abs_return_pct"] == pytest.approx(1.3e308)
        assert stats["volatility_pct"] == pytest.approx(3e307)
        assert stats["avg_range"] == pytest.approx(1.5e308)
        assert stats["avg_volume"] == pytest.approx(1e308)


@pytest.mark.parametrize("base", [1e-250, 1e250])
def test_temporal_volatility_preserves_changes_between_adjacent_floats(base):
    higher = np.nextafter(base, np.inf)
    stats = temporal._stats_for_group(pd.DataFrame({"__return": [base, higher]}), None)
    assert stats["volatility_pct"] == pytest.approx((higher - base) / 2, abs=0)


@pytest.mark.parametrize("detail", ["full", "standard", "compact", "summary"])
@pytest.mark.parametrize("group_by", ["hour", "all"])
def test_temporal_best_uses_unrounded_means_even_on_an_empty_page(detail, group_by):
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(120) * 60, "open": 100.0,
        "close": [100.0100001] * 60 + [100.0100004] * 60,
    })
    result = _analyze(frame, group_by=group_by, detail=detail, return_basis="bar_open", offset=10)
    best = result["best"]
    if group_by == "all":
        best = next(row for row in best if row["dimension"] == "hour")
    assert best["group_label"] == "01:00"
    assert best["avg_return_pct"] == 0.01
    assert best["edge_status"] == "not_distinguished"
    if detail == "summary":
        assert (result["group_counts"]["hour"] if group_by == "all" else result["group_count"]) == 2
