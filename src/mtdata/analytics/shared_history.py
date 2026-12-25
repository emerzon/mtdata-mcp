"""Bars of several symbols over the same period.

Symbols trade at different hours: 500 hourly bars are three weeks of Bitcoin, but more than three months of a US stock.
"""

from __future__ import annotations

import math
import time
from functools import partial
from itertools import combinations
from typing import Callable, Dict, Iterable, NamedTuple

import numpy as np
import pandas as pd

from ..shared.constants import MAX_HISTORY_BARS
from ..utils.mt5 import MT5ConnectionError
from ..utils.time import broker_date
from .market_scan import _PAUSES_FOR_LATE_BARS
from .return_scenarios import stopped_trading

_SPARE_BARS = 10  # Symbols with the same trading hours still lack a few of each other's bars.


class SharedHistory(NamedTuple):
    bars: Dict[str, pd.DataFrame]
    failures: Dict[str, str]  # why some symbols have no bars
    since: float  # when the first bar opened that counts for all pairs


def load_histories(
    symbols: Iterable[str], load: Callable[[str], pd.DataFrame],
) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Load the bars of all symbols, in their order, and say why some have none.

    Nobody waits for the bars of one symbol while others can be read. If some are missing, MetaTrader is asked again
    for all of these at the end.
    """
    histories: Dict[str, pd.DataFrame] = {}
    failures: Dict[str, str] = {}
    symbols = late = list(symbols)
    for pause in (0.0, *_PAUSES_FOR_LATE_BARS):
        if not late:
            break
        time.sleep(pause)
        asked, late = late, []
        for symbol in asked:
            try:
                bars = load(symbol)
                if bars.empty:
                    raise ValueError(f"No bar of {symbol} has closed in this period yet.")
            except MT5ConnectionError:
                raise  # Every symbol would fail with it.
            except (RuntimeError, ValueError, OSError) as exc:
                late.append(symbol)
                if symbol not in histories:
                    failures[symbol] = str(exc)
                continue
            failures.pop(symbol, None)
            histories[symbol] = bars
            if bars.attrs.get("newest_bars_missing"):
                late.append(symbol)
    return {symbol: histories[symbol] for symbol in symbols if symbol in histories}, failures


def load_shared_history(
    symbols: Iterable[str], needed: int, load: Callable[..., pd.DataFrame], *, seconds: int,
    earliest: float = -math.inf,
) -> SharedHistory:
    """Go back until every two symbols share as many bars as needed, as far as their history allows.

    ``load(symbol, count=...)`` gives the newest bars of a symbol, and ``load(symbol, since=...)`` all since a time,
    which is never before ``earliest``. All pairs count from the same bar on, so that they can be compared: the one from
    which the pair with the fewest shared bars has as many as needed, or all that it has if one of both histories is
    shorter.
    """
    count = min(MAX_HISTORY_BARS, needed + _SPARE_BARS)
    bars, failures = load_histories(symbols, partial(load, count=count))
    for symbol, opened in (stopped_trading(bars) if bars else {}).items():
        # Its last bars would take all others back to the time when it still traded.
        failures[symbol] = f"{symbol} has had no bar since {broker_date(opened)}."
        del bars[symbol]
    if len(bars) < 2:
        return SharedHistory(bars, failures, earliest)

    def load_more(symbol: str, **period: float) -> bool:
        try:
            older = load(symbol, **period)
        except MT5ConnectionError:
            raise
        except (RuntimeError, ValueError, OSError):
            return False  # The shorter history still works; it only leaves fewer shared bars.
        more = len(older) > len(bars[symbol])
        bars[symbol] = older if more else bars[symbol]
        return more

    def shared(pair: tuple[str, str]) -> np.ndarray:
        return np.intersect1d(*(bars[symbol]["time"].to_numpy(dtype=float) for symbol in pair), assume_unique=True)

    begins = {}  # of symbols without older bars
    for symbol in [symbol for symbol, frame in bars.items() if len(frame) < count]:
        # Its history begins there, or the terminal is still loading older bars. The next request tells.
        if not load_more(symbol, count=min(MAX_HISTORY_BARS, 2 * count)):
            begins[symbol] = float(bars[symbol]["time"].iloc[0])
    known_since = {symbol: float(frame["time"].iloc[0]) for symbol, frame in bars.items()}
    newest = max(float(frame["time"].iloc[-1]) for frame in bars.values())
    earliest = max(earliest, newest - (MAX_HISTORY_BARS - 1) * seconds, 0.0)
    since = max(earliest, min(known_since.values()))
    before: Dict[tuple[str, str], int] = {}
    while lacking := {pair: found for pair in combinations(bars, 2) if (found := len(shared(pair))) < needed}:
        behind = {
            symbol: None for pair in lacking for symbol in pair
            if known_since[symbol] > max(since, *(begins.get(other, since) for other in pair))
        }
        for symbol in behind:
            load_more(symbol, since=since)
            known_since[symbol] = since
        if behind:
            continue
        # At this rate, how much longer must the period be? More bars do not help a pair that found none in the last
        # step.
        growing = [
            found for pair, found in lacking.items() if found > before.get(pair, 0) and not begins.keys() & set(pair)
        ]
        if not growing or since <= earliest:
            break
        since, before = max(earliest, newest - 1.1 * (newest - since) * needed / min(growing)), lacking
    first_bars = []
    for pair in combinations(bars, 2):
        times = shared(pair)
        if len(times) >= needed:
            first_bars.append(times[-needed])
        elif short := [begins[symbol] for symbol in pair if symbol in begins]:
            first_bars.append(max(short))
    if not first_bars:
        return SharedHistory(bars, failures, min(known_since.values()))
    since = min(first_bars)
    for symbol, known in known_since.items():
        # It had enough bars in common with all others, but two of those needed a longer period.
        if known > max(since, earliest) and symbol not in begins:
            load_more(symbol, since=max(since, earliest))
    return SharedHistory(bars, failures, since)
