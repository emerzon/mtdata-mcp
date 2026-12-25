"""Return scenarios for open positions, taken from the history of their symbols.

The filtered model divides every past return by the volatility expected just before
it, then replays those shocks at today's volatility (filtered historical simulation,
Barone-Adesi, Giannopoulos and Vosper 1999). Volatility follows recent bars, the time
of day, and whether trading pauses before the bar.

The defaults were chosen by scoring VaR and CVaR forecasts against the prices that
followed, on forex, index, crypto and stock history from M15 to D1.
"""

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import numpy as np
import pandas as pd

from ..shared.constants import MAX_HISTORY_BARS, TIMEFRAME_SECONDS
from ..utils.freshness import format_age_seconds
from ..utils.ohlcv import observed_real, paired_returns
from ..utils.time import bar_close_epoch, format_epoch_utc
from ..utils.time_of_day import (
    bar_slots,
    next_openings,
    slot_profile,
    slots_ahead,
    weekend_doubt,
)

MAX_LOOKBACK = 20_000
DEFAULT_VOLATILITY_HALF_LIFE = 30.0
DEFAULT_SIMULATIONS = 20_000
# Fewer losses than this in the tail say little about it.
MIN_TAIL_OBSERVATIONS = 5.0
_FEWEST_WEEKENDS = 4  # Fewer say little about the price gap of the next one.
_DAY = 86_400
_WEEK = 7 * _DAY
# Converts an average absolute return to a standard deviation for normal returns.
_SIZE_TO_SIGMA = math.sqrt(math.pi / 2)


def default_lookback(seconds: int) -> int:
    """Past bars to learn from: eight weeks, but at least 2,000.

    They need several weekends to know the price gap of the next one. On M5, the 95% VaR was exceeded over 17.6% of 221
    weekends in four markets with 2,000 bars, and over 7.2% with eight weeks. Other bars stayed at 5.6%.
    """
    return min(MAX_LOOKBACK, max(2_000, 8 * 7 * _DAY // seconds))


def stopped_trading(histories: Mapping[str, pd.DataFrame]) -> dict[str, float]:
    """Symbols that seem to trade no more, and when their last bar opened.

    They are behind the others by more than five days, and by more than any pause in their own history. Only bars that
    all symbols share are used, so a halted stock would take the volatility of all others back to its last day.
    """
    last = {symbol: float(bars["time"].iloc[-1]) for symbol, bars in histories.items()}
    pauses = {symbol: float(np.diff(bars["time"]).max(initial=0)) for symbol, bars in histories.items()}
    newest = max(last.values())
    return {symbol: end for symbol, end in last.items() if newest - end > max(5 * _DAY, pauses[symbol])}


def cover_same_period(
    histories: Mapping[str, pd.DataFrame],
    count: int,
    seconds: int,
    fetch: Callable[[str, int], Optional[pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """Load older bars of symbols that trade longer hours than the others.

    Bitcoin has as many hourly bars in ten weeks as a stock has in a year. Unless both
    go back equally far, few of their bars match.
    """
    starts = {symbol: float(bars["time"].iloc[0]) for symbol, bars in histories.items()}
    earliest = min(starts.values())
    covered = dict(histories)
    for symbol, start in starts.items():
        needed = min(MAX_HISTORY_BARS, count + math.ceil((start - earliest) / seconds))
        if needed < 1.05 * count:
            continue
        try:
            older = fetch(symbol, needed)
        except (RuntimeError, ValueError, OSError):
            continue  # The shorter history still works; it only leaves fewer matches.
        if older is not None and len(older) > len(histories[symbol]):
            covered[symbol] = older
    return covered


def shared_returns(histories: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Log returns of every symbol between the times at which all of them have a bar.

    Prices are matched before returns are taken. Matching returns instead would pair a
    stock's overnight gap with one hour of forex, or drop the gap altogether, and hide
    much of the risk. Spans that contain a rejected bar are left out.
    """
    closes, rejected = [], set()
    for symbol, bars in histories.items():
        prices = observed_real(bars["close"]).astype(float).to_numpy()
        series = pd.Series(prices, index=bars["time"].to_numpy(), name=symbol)
        usable = np.isfinite(prices) & (prices > 0)
        rejected.update(bars.attrs.get("invalid_candle_epochs", ()), series.index[~usable])
        series = series[usable]
        closes.append(series[~series.index.duplicated(keep="last")])
    matched = pd.concat(closes, axis=1, join="inner").sort_index()
    times, values = matched.index.to_numpy(), matched.to_numpy()
    returns = pd.DataFrame(
        paired_returns(values[1:], values[:-1], log=True),
        columns=list(histories),
        index=pd.MultiIndex.from_arrays([times[:-1], times[1:]], names=["start", "end"]),
    )
    if rejected:
        seen = np.searchsorted(np.sort(np.fromiter(rejected, float)), times)
        returns = returns[np.diff(seen) == 0]
    return returns.dropna()


def loader_warnings(histories: Mapping[str, pd.DataFrame]) -> list[str]:
    """Collect the problems that were found while loading, with their symbols."""
    return [
        warning if symbol in warning else f"{symbol}: {warning}"
        for symbol, bars in histories.items()
        for warning in bars.attrs.get("warnings", ())
    ]


def history_warnings(histories: Mapping[str, pd.DataFrame], lookback: int, timeframe: str) -> list[str]:
    """Name symbols with much less history than wanted, and the problems that were found while loading."""
    return [
        f"MT5 has only {len(bars):,} {timeframe} bars of {symbol}, not {lookback:,}. The history of your broker may begin "
        "there, or MT5 is still loading older bars."
        for symbol, bars in histories.items() if len(bars) < 0.9 * lookback
    ] + loader_warnings(histories)


def asked_at(histories: Mapping[str, pd.DataFrame]) -> Optional[float]:
    """The moment of the request, if the loader has noted it."""
    return max((bars.attrs["asked_at"] for bars in histories.values() if "asked_at" in bars.attrs), default=None)


def holding_period(
    histories: Mapping[str, pd.DataFrame], returns: pd.DataFrame, horizon: int, timeframe: str,
) -> tuple[str, list[str]]:
    """How long the next shared bars are likely to last, and what to know about them.

    They open at the times of the week at which all symbols had bars, so a night or weekend can be a part of them. With
    less than a week of history, trading is assumed to go on.
    """
    ends, seconds = returns.index.get_level_values("end").to_numpy(dtype=float), TIMEFRAME_SECONDS[timeframe]
    now = asked_at(histories)
    last, opens = ends[-1], next_openings(ends, horizon, seconds, now=now)
    begins = closes = bar_close_epoch(last, timeframe)
    busy = {symbol for symbol, bars in histories.items() if float(bars["time"].iloc[-1]) > last + _DAY}
    if opens is None:
        for _ in range(horizon):
            closes = bar_close_epoch(closes, timeframe)
    else:
        closes = bar_close_epoch(float(opens[-1]), timeframe)
        # Those that trade on had more bars than the shared ones in the same hours of last week.
        since, until = last - _WEEK, min(last, opens[-1] - _WEEK)
        shared = int(((ends > since) & (ends <= until)).sum())
        busy |= {
            symbol for symbol, bars in histories.items()
            if bars["time"].between(since, until, inclusive="right").sum() > shared
        }
    until = format_epoch_utc(closes, timespec="minutes")
    text = f"{horizon} {timeframe} bar{'s' if horizon > 1 else ''}, {format_age_seconds(closes - begins)} until {until}"
    if now is not None and closes > now:  # The estimate covers all of it, but a part of the first bar may be over.
        text += f", {format_age_seconds(closes - now)} from now"

    notes = []
    if busy:
        notes.append(
            f"{', '.join(sorted(busy))} also trade{'s' * (len(busy) == 1)} while others are closed. Only bars that all symbols "
            f"share are used: the last one closed at {format_epoch_utc(begins, timespec='minutes')}, and the "
            f"next {f'{horizon} close by' if horizon > 1 else 'one closes at'} {until}."
        )
    weekends = int((np.diff(ends) > 1.5 * _DAY).sum())
    if opens is None and seconds < _WEEK:
        notes.append("The history is shorter than a week, so this does not know whether a night or weekend is ahead.")
    elif opens is not None and weekends < _FEWEST_WEEKENDS and (np.diff(opens, prepend=last) > 1.5 * _DAY).any():
        notes.append(
            f"Only {weekends} weekends are in the history, so little is known about the price gap of the next one."
        )
    return text, notes


def too_few_shared_bars(histories: Mapping[str, pd.DataFrame], shared: int, needed: int, timeframe: str) -> Optional[str]:
    """Explain why symbols that have enough bars of their own share too few. None if a longer history would help."""
    fewest = min(len(bars) for bars in histories.values())
    if (
        len(histories) < 2 or fewest <= needed or TIMEFRAME_SECONDS[timeframe] >= _DAY
        or shared / fewest * MAX_LOOKBACK >= needed
    ):
        return None
    return (
        f"{' and '.join(histories)} share only {shared} returns of {timeframe} bars, and {needed} are needed. They trade "
        "at different hours, so a longer history does not help. Use timeframe D1."
    )


def value_changes(log_returns: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """Account-currency change per unit of exposure, one column per symbol.

    Profit of an inverse symbol, such as USDJPY in a USD account, is converted at the new
    price, so falls weigh more than they do for other symbols and rises less.
    """
    return np.where(inverse, -np.expm1(-log_returns), np.expm1(log_returns))


def window_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Log returns over every run of ``horizon`` consecutive bars, by its last bar."""
    starts, ends = (returns.index.get_level_values(level).to_numpy() for level in ("start", "end"))
    if len(returns) < horizon:
        return pd.DataFrame(columns=returns.columns, index=ends[:0], dtype=float)
    # Summing each window separately keeps small returns that a running total would
    # round away after an earlier extreme move.
    windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(dtype=float), horizon, axis=0)
    runs = np.cumsum(np.r_[True, starts[1:] != ends[:-1]])
    unbroken = runs[:len(windows)] == runs[horizon - 1:]
    return pd.DataFrame(
        windows.sum(axis=-1)[unbroken], columns=returns.columns, index=ends[horizon - 1:][unbroken],
    )


@dataclass(frozen=True)
class FilteredHistory:
    """Past shocks and the volatility at which to replay them, one column per symbol."""

    shocks: np.ndarray
    times: np.ndarray
    volatility: np.ndarray
    ahead: np.ndarray
    decay: float

    def horizon_volatility(self, horizon: int) -> np.ndarray:
        return self.volatility * np.sqrt((self.ahead[:horizon] ** 2).sum(axis=0))

    def scenarios(self, horizon: int, *, simulations: int, seed: int) -> np.ndarray:
        """Log returns over ``horizon`` bars, one row per scenario.

        One bar ahead, every past shock is used once. Longer paths draw whole rows, which
        keeps symbols moving together, and update volatility after every step.
        """
        if horizon == 1:
            return self.shocks * self.volatility * self.ahead[0]
        rng = np.random.default_rng([seed, horizon])
        volatility = np.tile(self.volatility, (simulations, 1))
        total = np.zeros_like(volatility)
        for factor in self.ahead[:horizon]:
            step = self.shocks[rng.integers(0, len(self.shocks), simulations)] * volatility
            total += step * factor
            volatility = self.decay * volatility + (1 - self.decay) * _SIZE_TO_SIGMA * np.abs(step)
        return total


def filter_history(
    returns: pd.DataFrame, *, seconds: int, half_life: float, horizon: int, now: Optional[float] = None,
) -> FilteredHistory:
    """Separate past returns into shocks and the volatility expected before each bar.

    ``horizon`` is the longest holding period that will be simulated, and ``now`` the moment of the request.
    """
    decay = 0.5 ** (1 / half_life)
    if not 0 < decay < 1:
        raise ValueError("The volatility half-life is too long for any bar to change the estimate.")
    values = returns.to_numpy(dtype=float)
    starts, times = (returns.index.get_level_values(level).to_numpy() for level in ("start", "end"))
    slots = bar_slots(starts, times, seconds)
    coming = slots_ahead(times, horizon, seconds, next_openings(times, horizon, seconds, now=now))
    if coming is None:
        # Too little history to know the sessions, so assume that trading continues.
        opens = times[-1] + seconds * np.arange(horizon + 1)
        coming = bar_slots(opens[:-1], opens[1:], seconds)
    sizes = np.abs(values - values.mean(axis=0)) * _SIZE_TO_SIGMA
    profile = np.column_stack([slot_profile(column, slots) for column in sizes.T])
    usual = sizes / profile[slots]
    # Start from the average, so that the first estimates do not rest on a few bars.
    level = pd.DataFrame(np.vstack([usual.mean(axis=0), usual])).ewm(
        alpha=1 - decay, adjust=False,
    ).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shocks = values / profile[slots] / level[:-1]
    usable = np.isfinite(shocks).all(axis=1)
    shocks = shocks[usable]
    return FilteredHistory(
        shocks=shocks - shocks.mean(axis=0) if len(shocks) else shocks,
        times=times[usable],
        volatility=level[-1],
        ahead=profile[coming] * np.sqrt(weekend_doubt(slots, coming))[:, None],
        decay=decay,
    )
