import numpy as np
import pytest

from mtdata.core.labels import _build_triple_barrier_outputs


@pytest.mark.parametrize("direction,opening,expected", [
    ("long", 102, 1), ("long", 98, -1), ("short", 102, -1), ("short", 98, 1),
    ("long", 100, 0), ("short", np.nan, 0),
])
def test_dual_touch_labels_use_known_opening_order_before_neutral_policy(direction, opening, expected):
    labels, hold, _, tp, sl, same_bar, *_ = _build_triple_barrier_outputs(
        opens=np.array([100, opening]), closes=np.array([100, 100]),
        highs=np.array([100, 103]), lows=np.array([100, 97]),
        times=np.array([1700000000, 1700003600]), horizon=1, label_on="high_low",
        direction_value=direction, tick_size=0.01, same_bar_policy="neutral",
        barrier_kwargs={"tp_pct": 1, "sl_pct": 1},
    )
    assert labels == [expected]
    assert hold == [1] and same_bar == [True]
    assert tp == sl and tp[0] is not None
