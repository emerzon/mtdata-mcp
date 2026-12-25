"""Compare the volatility of the last bars with that of earlier windows of the same length."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..utils.time_of_day import limit_extremes, usual_sizes

# Windows that do not overlap. Fewer say little about what is usual.
FEWEST_WINDOWS = 20


def usual_at_that_hour(returns: pd.Series, times: pd.Series, seconds: int) -> Optional[pd.Series]:
    """The usual size of a return at the time of day of each bar, relative to the average bar.

    It is None on daily and longer charts, and with less than a week of bars.
    """
    if seconds >= 86_400:
        return None
    known = returns.notna()
    opened = times[known].to_numpy(dtype=float)
    previous = times.shift()[known].to_numpy(dtype=float)
    squares = limit_extremes(returns[known].to_numpy() ** 2, previous, opened, seconds)
    sizes = usual_sizes(np.sqrt(squares), previous, opened, 1, seconds) if known.any() else None
    return None if sizes is None else pd.Series(sizes[0], index=returns.index[known]).reindex(returns.index)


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
