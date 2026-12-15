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
