import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.strategy_validate import _barrier_returns


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("policy", ["neutral", "sl_first"])
def test_opening_target_precedes_intrabar_reversal(side, policy):
    bars = pd.DataFrame({
        "open": [100, 100, 100 + side], "high": [100, 100, 102],
        "low": [100, 100, 98], "close": [100, 100, 100],
    })
    _, returns = _barrier_returns(bars, pd.Series([side, 0, 0]), 2, 0.5, 0.5, policy)
    assert returns.tolist() == [0.005]


def test_exact_half_percent_touch_is_not_lost_to_return_rounding():
    bars = pd.DataFrame({"open": [100, 100], "high": [100, 100.5], "low": [100, 100], "close": [100, 100]})
    _, returns = _barrier_returns(bars, pd.Series([1, 0]), 1, 0.5, 0.5)
    assert returns.tolist() == [0.005]
    bars.loc[1, "open"] = np.nan
    indices, _ = _barrier_returns(bars, pd.Series([1, 0]), 1, 0.5, 0.5)
    assert not indices.size
