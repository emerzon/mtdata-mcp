import numpy as np
import pandas as pd
import pytest

from mtdata.core.causal.common import (
    _transform_aligned_pair,
    _transform_cointegration_frame,
)
from mtdata.core.causal.correlation import (
    _build_correlation_summary,
    _rank_correlation_pairs,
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


def test_ranked_pairs_and_highlights_use_full_precision_before_display_rounding():
    values = np.arange(100)
    frame = pd.DataFrame({
        "A": values,
        "B": values + np.random.default_rng(5).normal(0, 0.005, 100),
        "C": values,
    }, index=pd.date_range("2024-01-01", periods=100, freq="h"))
    rows, _, _ = _rank_correlation_pairs(
        frame, list(frame), method="pearson", transform="level",
        window_bars=100, min_overlap=20, inference_supported=False,
    )
    assert all(row["correlation"] == 1 for row in rows)
    assert (rows[0]["left"], rows[0]["right"]) == ("A", "C")
    assert _build_correlation_summary(rows, top_n=1)["strongest_positive"][0]["item"] == 0
