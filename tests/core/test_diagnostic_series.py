from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


def _run(tool, close, **kwargs):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(len(close)) * 3600, "close": close})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        return tool.__wrapped__("TEST", **kwargs)


@pytest.mark.parametrize("tool", [diagnostics.stationarity_test, diagnostics.seasonality_detect])
@pytest.mark.parametrize("target, value", [
    ("close", np.nan), ("diff", np.inf), ("log_price", 0), ("log_return", -1), ("return", 0),
])
def test_lag_tests_do_not_stitch_together_disjoint_observations(tool, target, value):
    close = 100 + np.sin(np.arange(240) * np.pi / 6)
    close[100] = value
    result = _run(tool, close, target=target)
    assert result["error_code"] == "invalid_series"
    assert "bar spacing" in result["error"]
