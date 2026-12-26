"""What a market does at each hour, session, weekday or month, and which of it is more than chance.

Everything about returns rests on one value per group and trading day: the move of that group on that day. The bars of
one day are not independent, so with single bars as observations one lively morning would look like proof.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..utils.ohlcv import (
    observed_bar_range,
    observed_real,
    paired_returns,
    select_bar_volume,
)
from ..utils.sessions import market_session_label
from ..utils.statistics import holm_adjusted, positive_mean_p_value
from ..utils.time_of_day import broker_clock

_DAY = 86_400
# Seconds without a bar that count as a pause in trading, and not as minutes without a quote.
PAUSE = 1_800
# Fewer days say little about a group, and a month that came up in one year only says nothing about the season.
MIN_DAYS, MIN_YEARS = 20, 2
SIGNIFICANCE = 0.05
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
SESSIONS = ("asia", "london", "london_ny_overlap", "ny", "off_session", "off_hours")
# Hours whose spread is this many times that of the median hour and larger by this many percent of the price. In nine
# forex pairs on M1 to H1, that was the hour after 17:00 in New York in all of 144 windows of 3,000 bars, and a second hour
# at night in 6. In 80 windows of an index, a stock and three coins, it was once the first hour of the stock.
_WIDE_SPREAD, _WIDER_BY_PCT = 3.0, 0.005


def trading_days(times: np.ndarray, calendar: str, timezone: Any, *, whole_days: bool) -> pd.DatetimeIndex:
    """The day that each bar belongs to. Forex begins a new one at 17:00 in New York, stocks at the broker's midnight.

    A market that never closes has the days of the reader's clock. Bars of a day or longer belong to the day on which
    they opened at the broker.
    """
    utc = pd.DatetimeIndex(pd.to_datetime(times, unit="s", utc=True))
    if whole_days or calendar == "equity":
        return pd.DatetimeIndex(pd.to_datetime(broker_clock(times) // _DAY, unit="D"))
    if calendar == "fx":
        return (utc.tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)).normalize()
    return utc.tz_convert(timezone).tz_localize(None).normalize()


def near_wide_spread(spreads: pd.Series, times: np.ndarray, seconds: int) -> np.ndarray:
    """Mark the bars of hours with an unusually wide spread, and those of the hours before and after them.

    Bars hold bid prices. The bid falls when the spread widens, and returns when it narrows. That looks like a loss
    and a gain, but whoever buys pays the wide spread.
    """
    length = max(3_600, seconds)
    hours = (broker_clock(times) % _DAY // length).astype(int)
    usual = spreads.groupby(hours).mean()
    wide = usual.index[(usual > _WIDE_SPREAD * usual.median()) & (usual > usual.median() + _WIDER_BY_PCT)]
    return np.isin(hours, [(hour + step) % (_DAY // length) for hour in wide for step in (-1, 0, 1)])


def describe_bars(
    frame: pd.DataFrame, *, seconds: int, calendar: str, timezone: Any, point: Optional[float] = None,
) -> pd.DataFrame:
    """Say of each bar when it traded and what happened in it, in log returns and percent of the price."""
    times = frame["time"].to_numpy(dtype=float)
    days = trading_days(times, calendar, timezone, whole_days=seconds >= _DAY)
    local = pd.to_datetime(times, unit="s", utc=True).tz_convert(timezone)
    close = observed_real(frame["close"]).astype(float)
    percent = 100.0 / close.where(close > 0)
    bars = pd.DataFrame({
        "day": days, "year": days.year, "month": days.month, "dow": days.dayofweek,
        "hour": local.hour, "minute": local.hour * 60 + local.minute,
        "move": paired_returns(close.to_numpy(), close.shift().to_numpy(), log=True),
        "range_pct": observed_bar_range(frame).to_numpy() * percent.to_numpy(),
    }, index=frame.index)
    if seconds < _DAY:
        # What happens while the market rests belongs to no hour. After a pause, a bar counts from its own open. The
        # first one of a forex week is left out, because it opens with a very wide spread: see near_wide_spread.
        pause = np.diff(times, prepend=np.nan) - seconds
        inside = paired_returns(close.to_numpy(), observed_real(frame["open"]).to_numpy(), log=True)
        bars["move_without_pause"] = bars["move"].mask(pause >= PAUSE, inside)
        if calendar == "fx":
            bars.loc[pause > _DAY, "move_without_pause"] = np.nan
        # A bar belongs to the session of its middle: the stock bar of 09:00 opens with the exchange at 09:30.
        boundaries: dict = {}
        bars["session"] = [
            market_session_label(at, analysis_tz=timezone, boundary_cache=boundaries, session_calendar=calendar)
            for at in (local + pd.Timedelta(seconds=seconds / 2)).to_pydatetime()
        ]
    bars["near_wide_spread"] = False
    if point and "spread" in frame:
        bars["spread_pct"] = observed_real(frame["spread"]) * point * percent
        if seconds < _DAY:
            bars["near_wide_spread"] = near_wide_spread(bars["spread_pct"], times, seconds)
    source, volumes = select_bar_volume(frame, ("real_volume", "tick_volume"), allow_flat_ticks=True)
    if volumes is not None:
        bars["volume"] = volumes
    bars.attrs["volume_source"] = source
    return bars


def _moves_per_day(bars: pd.DataFrame, *, by_clock: bool, log: bool) -> tuple[pd.Series, bool]:
    """The move of each trading day in percent, by the day, and whether it only shows how the spread changes.

    ``by_clock`` is for bars that are parts of days. Whole days count from close to close, where the spread cancels out.
    """
    near = bars["near_wide_spread"].to_numpy() if by_clock else np.zeros(len(bars), dtype=bool)
    wide = bool(np.mean(near) >= 0.5)
    moves = bars["move_without_pause" if by_clock else "move"][wide | ~near].dropna()
    sums = moves.groupby(bars["day"]).sum().round(12)  # A price that falls and returns has not moved.
    return 100.0 * (sums if log else np.expm1(sums)), wide


def _figures(bars: pd.DataFrame, moves: pd.Series) -> dict[str, Any]:
    """Describe a group: its moves per day, and the usual range, volume and spread of its bars."""
    values = moves.to_numpy()
    changed = values[values != 0]
    figures = {
        "days": len(values),
        "avg_return_pct": values.mean() if len(values) else None,
        "median_return_pct": np.median(values) if len(values) else None,
        "up_days_pct": 100.0 * (changed > 0).mean() if len(changed) else None,
        "volatility_pct": values.std(ddof=1) if len(values) > 1 else None,
        "avg_range_pct": bars["range_pct"].mean(),
        # Not the average: brokers can have impossible volumes, such as 3.5e16 in 138 old daily bars of an index.
        "median_volume": bars["volume"].median() if "volume" in bars else None,
        "avg_lowest_spread_pct": bars["spread_pct"].mean() if "spread_pct" in bars else None,
        "bars": len(bars),
    }
    return {name: value for name, value in figures.items() if value is not None and math.isfinite(value)}


def summarize(bars: pd.DataFrame, *, log: bool = False, parts_of_days: bool = False) -> dict[str, Any]:
    """Describe all bars together, with one move per trading day."""
    return _figures(bars, _moves_per_day(bars, by_clock=parts_of_days, log=log)[0])


def _label(by: str, key: Any) -> str:
    if by == "hour":
        return f"{key:02d}:00"
    if by == "session":
        return str(key).replace("_", " ")
    return (WEEKDAYS[key] if by == "dow" else MONTHS[key - 1])[:3]


def compare_groups(
    bars: pd.DataFrame, by: str, *, log: bool = False, min_bars: int = 0, parts_of_days: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Describe each hour, session, weekday or month, and how likely chance alone would make it look so good.

    ``p_value`` allows for the number of groups. Groups with too few days have none, nor do those whose moves only
    show how the spread widens and narrows. The latter are marked with ``wide_spread``. The second result names the
    groups that were left out because of ``min_bars``. ``parts_of_days`` says that the bars are those of some hours only.
    """
    by_clock = parts_of_days or by in ("hour", "session")
    order = SESSIONS.index if by == "session" else None
    rows, judged, left_out = [], [], []
    for key in sorted(bars[by].unique(), key=order):
        group = bars[bars[by] == key]
        if len(group) < min_bars:
            left_out.append(_label(by, key))
            continue
        moves, wide = _moves_per_day(group, by_clock=by_clock, log=log)
        row = {"group": _label(by, key), **_figures(group, moves)}
        if by == "month":
            row["years"] = moves.index.year.nunique()
        if wide:
            row["wide_spread"] = True
        elif len(moves) >= MIN_DAYS and row.get("years", MIN_YEARS) >= MIN_YEARS:
            judged.append((row, positive_mean_p_value(moves.to_numpy())))
        rows.append(row)
    for (row, _), p_value in zip(judged, holm_adjusted([p_value for _, p_value in judged])):
        row["p_value"] = p_value
    return rows, left_out


def best_group(rows: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The group that rose most, among those that rose by more than chance explains."""
    found = [row for row in rows if row.get("p_value", 1.0) < SIGNIFICANCE]
    return max(found, key=lambda row: row["avg_return_pct"], default=None)


def detectable_average(rows: list[dict[str, Any]]) -> Optional[float]:
    """The average return that a typical group would have needed to stand out in this sample."""
    from scipy.stats import t

    judged = [row for row in rows if "p_value" in row and row.get("volatility_pct")]
    if not judged:
        return None
    return float(np.median([
        t.ppf(1 - SIGNIFICANCE / len(judged), row["days"] - 1) * row["volatility_pct"] / math.sqrt(row["days"])
        for row in judged
    ]))
