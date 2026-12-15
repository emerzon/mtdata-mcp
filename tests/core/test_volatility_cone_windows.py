from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


def _cone(close, horizons="5", **kwargs):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(len(close)) * 3600, "close": close})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        return diagnostics.volatility_term_structure.__wrapped__(
            "TEST", horizons=horizons, annualize=False, **kwargs,
        )


@pytest.mark.parametrize("n, gap, expected", [(100, None, 19), (101, None, 20), (104, 52, 20), (103, 50, 19)])
def test_cones_require_twenty_disjoint_complete_return_windows(n, gap, expected):
    close = np.linspace(100, 120, n)
    if gap is not None:
        close[gap] = np.nan
    item = _cone(close)["items"][0]
    assert item["effective_samples"] == expected
    assert (item["cone"] is not None) == (expected >= 20)
    assert (item["percentile_rank"] is not None) == (expected >= 20)


def test_horizons_use_the_same_terminal_bar_even_after_a_gap():
    close = np.linspace(100, 120, 120)
    close[-5] = np.nan
    result = _cone(close, "1,3,5")
    assert [item["horizon_bars"] for item in result["items"]] == [1, 3]
    assert result["unavailable_horizons"] == [5]
    assert result["items"][0]["current_volatility"] == pytest.approx(
        np.log(close[-1] / close[-2]), abs=1e-8,
    )
    close[-1] = 0
    result = _cone(close, "1,3")
    assert result["error_code"] == "insufficient_data"
    assert result["details"]["unavailable_horizons"] == [1, 3]


def test_percentile_labels_preserve_distinct_requested_levels():
    item = _cone(np.linspace(100, 120, 120), percentiles="50,50.00001,50.00002")["items"][0]
    assert list(item["cone"]) == ["p50", "p50.00001", "p50.00002"]


def test_small_realized_volatility_remains_distinct_from_flat_samples():
    close = 1e180 * (1 + np.arange(101) * 1e-12)
    item, = _cone(close)["items"]
    expected = np.log1p(np.diff(close[-6:]) / close[-6:-1])
    assert item["current_volatility"] == pytest.approx(np.sqrt(np.mean(expected**2)), abs=1e-22)
    assert item["per_bar_volatility"] == item["current_volatility"]
    assert all(0 < value < 1e-8 for value in item["cone"].values())
    assert _cone(np.ones(101))["items"][0]["current_volatility"] == 0


def test_nonfinite_percentile_fails_before_market_access():
    with patch.object(diagnostics, "create_mt5_gateway") as gateway:
        result = diagnostics.volatility_term_structure.__wrapped__("TEST", percentiles="50,nan")
    gateway.assert_not_called()
    assert result["error_code"] == "invalid_parameter"


@pytest.mark.parametrize("factor", [None, True, 0, -1, np.inf, np.nan])
def test_invalid_annualization_cannot_relabel_per_bar_volatility(factor):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(101) * 3600, "close": np.linspace(100, 120, 101)})
    with (
        patch.object(diagnostics, "create_mt5_gateway"),
        patch.object(diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None)),
        patch.object(diagnostics, "annualization_context", return_value=(factor, "invalid")) as context,
    ):
        tool = diagnostics.volatility_term_structure.__wrapped__
        assert tool("TEST", horizons="5")["error_code"] == "invalid_annualization"
        assert tool("TEST", horizons="5", annualize=False)["unit"] == "per_bar_decimal_volatility"
        context.assert_called_once()
