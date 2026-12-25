"""What a history looks like: whether it wanders, and whether it repeats itself."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from ..shared.constants import TIMEFRAME_SECONDS

# A season has to make the squared errors smaller by at least this share.
_LEAST_GAIN = 0.02
_FEWEST_SEASONS = 3


def wanders(values: np.ndarray, bars: int = 1) -> bool:
    """Whether a value stays near the one before it like prices, instead of scattering around an average like returns.

    With ``bars``, whether it still does so many bars later. A tenth of the history can answer that at most.
    """
    if len(values) < 2:
        return False
    bars = max(1, min(bars, len(values) // 10))
    return bool(np.mean(np.abs(values[bars:] - values[:-bars])) < np.mean(np.abs(values - np.mean(values))))


def _bars_until_same_time(observed_times: Any, *, weekday: bool) -> int:
    """After how many bars the same time of day, or the same weekday, usually comes again. 0 if it never does.

    Counting the bars of every date would be misled by the first and the last day,
    which a history usually cuts off.
    """
    observed = pd.Series(observed_times)
    unit = "s" if pd.api.types.is_numeric_dtype(observed) else None
    times = pd.Series(pd.to_datetime(observed, unit=unit, utc=True, errors="coerce")).dropna()
    positions = pd.Series(np.arange(len(times)), index=times.index)
    waits = positions.groupby(times.dt.weekday if weekday else times.dt.time).diff().dropna()
    bars = int(waits.median()) if len(waits) else 0
    return bars if bars > 1 else 0


def default_seasonality(timeframe: str, observed_times: Any = None) -> int:
    """Bars of a day, of a week of daily bars, or of a year of longer ones. 0 if unknown."""
    seconds = TIMEFRAME_SECONDS.get(timeframe) or 0
    if 0 < seconds <= 86400:
        # Markets have five daily bars a week, and crypto has seven.
        season = 0 if observed_times is None else _bars_until_same_time(observed_times, weekday=timeframe == "D1")
        return season or (5 if timeframe == "D1" else round(86400 / seconds))
    return {"W1": 52, "MN1": 12}.get(timeframe, 0)


def _repeats(values: np.ndarray, period: int) -> bool:
    """Whether the average pattern of the other seasons comes closer to a season than one average for all points."""
    seasons = len(values) // period
    if seasons < _FEWEST_SEASONS:
        return False
    table = values[-seasons * period:].reshape(seasons, period)
    # Without the value itself, an average of n values is n / (n - 1) times as far away.
    apart = np.sum((table - table.mean(axis=0)) ** 2) * (seasons / (seasons - 1)) ** 2
    together = np.sum((table - table.mean()) ** 2) * (table.size / (table.size - 1)) ** 2
    return bool(apart < (1 - _LEAST_GAIN) * together)


def shows_season(values: Any, period: int) -> bool:
    """Whether the same point of other seasons says something about a value.

    Prices drift too far for that, so they can only show a season in their changes.

    On past data of 15 markets, a season that was always used made the price forecasts of
    theta 5% worse, and 26% on M5. With this test they stayed as good as without a season.
    Forecasts of the volume and the range of bars, which do repeat every day, became 28%
    and 11% better on H1.
    """
    history = np.asarray(values, dtype=float)
    return period > 1 and any(_repeats(data, period) for data in (history, np.diff(history)))


# Some models estimate one value for every bar of the season. For a day in bars of a few
# minutes, that takes long and mostly learns noise, so they need to be asked for it.
LONGEST_FITTED_SEASON = 24


def season_in_use(params: Mapping[str, Any], values: Any, period: Any, *, longest: Optional[int] = None) -> int:
    """The season to forecast with: ``period`` if the user gave it or the history shows it, otherwise 1.

    One that nobody gave is not used either if it has more than ``longest`` bars.
    """
    season = max(1, int(period or 0))
    if params.get("seasonality") is not None:
        return season
    return season if (longest is None or season <= longest) and shows_season(values, season) else 1


def seasonal_period(seasonality: Any, bars: int, subject: str, timeframe: Any) -> int:
    """Check that the history shows the season at least twice."""
    period = int(seasonality or 0)
    if period < 2:
        raise ValueError(f"{subject} requires a seasonality of at least 2")
    if bars < 2 * period:
        cycle = f"{period} bars" + (f" on {str(timeframe).strip().upper()}" if timeframe else "")
        raise ValueError(
            f"{subject} requires at least {2 * period} observations (2 full cycles of {cycle}); got {bars}. "
            "Increase lookback, set a shorter seasonality, or use ses or holt."
        )
    return period
