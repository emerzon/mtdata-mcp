import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


@pytest.mark.parametrize("bound, p, alpha", [("smaller", 0.01, 0.005), ("greater", 0.1, 0.2)])
def test_censored_kpss_p_value_cannot_vote_beyond_the_table(bound, p, alpha):
    def kpss(*args, **kwargs):
        warnings.warn(f"The actual p-value is {bound} than the look-up table limit.", stacklevel=2)
        return (0.9, p, 2, {"1%": 0.74, "10%": 0.35})

    frame = pd.DataFrame({"time": 1704067200 + np.arange(100) * 3600, "close": np.arange(100) + 1.0})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ), patch("statsmodels.tsa.stattools.kpss", kpss):
        result = diagnostics.stationarity_test.__wrapped__("TEST", tests="kpss", significance=alpha)
    assert result["items"][0]["stationary"] is None
    assert result["items"][0]["status"] == "inconclusive_p_value_bound"
    assert result["conclusion"] == "inconclusive"


def test_kpss_rejects_at_exact_critical_value():
    assert diagnostics._kpss_is_stationary(
        p_value=0.05, statistic=0.463, critical_values={"5%": 0.463}, alpha=0.05,
    ) is False
