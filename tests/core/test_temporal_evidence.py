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
