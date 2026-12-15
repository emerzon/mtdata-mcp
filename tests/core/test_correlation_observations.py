import numpy as np
import pandas as pd
import pytest

from mtdata.core.causal.common import (
    _transform_aligned_pair,
    _transform_cointegration_frame,
)


def test_percent_change_excludes_undefined_zero_denominator():
    frame = pd.DataFrame({"A": [10, 0, 12, 13], "B": [7, 8, 9, 10]})
    pair = _transform_aligned_pair(frame, "A", "B", "pct")
    assert pair.index.tolist() == [1, 3]
    assert pair.loc[1, "A"] == -1
    assert np.isfinite(pair.to_numpy()).all()


def test_nonfinite_close_is_not_a_pair_predecessor_or_a_cointegration_level():
    frame = pd.DataFrame({"A": [10, np.inf, 12], "B": [7, 8, 9]})
    pair = _transform_aligned_pair(frame, "A", "B", "pct")
    assert pair.index.tolist() == [2]
    assert pair.loc[2, "A"] == pytest.approx(0.2)
    assert pair.loc[2, "B"] == pytest.approx(2 / 7)
    assert pd.isna(_transform_cointegration_frame(frame, "level").loc[1, "A"])
