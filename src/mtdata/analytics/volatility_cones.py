"""Compare the volatility of the last bars with that of earlier windows of the same length."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Windows that do not overlap. Fewer say little about what is usual.
FEWEST_WINDOWS = 20


def volatility_cones(
    returns: pd.Series, horizons: Sequence[int], percentiles: Sequence[float], usual: Optional[pd.Series] = None,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """The volatility per bar over the last bars of each horizon, and where it lies among all windows of that length.

    With ``usual`` sizes, a window counts by how much livelier it was than is usual at its hours. The cone then says
    what that means at the hours of the last window. The second result names horizons without enough returns at the end.
    """
    squares = returns.pow(2)
    compared = squares if usual is None else squares / usual.pow(2)
    # A missing return ends a run of returns. No window reaches across it.
    gaps = np.flatnonzero(np.r_[True, returns.isna().to_numpy(), True])
    runs = np.diff(gaps) - 1
    rows, unavailable = [], []
    for horizon in horizons:
        if runs[-1] < horizon:
            unavailable.append(horizon)
            continue
        current = math.sqrt(squares.iloc[-horizon:].mean())
        windows = np.sqrt(compared.rolling(horizon, min_periods=horizon).mean().dropna().to_numpy())
        row = {
            "horizon_bars": horizon, "volatility": current, "percentile_rank": None, "cone": None,
            "samples": len(windows), "effective_samples": int((runs // horizon).sum()),
        }
        if row["effective_samples"] >= FEWEST_WINDOWS:
            hours = 1.0 if usual is None else current / windows[-1] if windows[-1] > 0 else usual.iloc[-horizon:].mean()
            row["percentile_rank"] = 100.0 * float(np.mean(windows <= windows[-1]))
            row["cone"] = {level: float(np.percentile(windows, level)) * hours for level in percentiles}
        rows.append(row)
    return rows, unavailable
