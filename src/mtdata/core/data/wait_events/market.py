"""What is watched in the prices of a symbol: levels, distances, and movement compared with the time before."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mtdata.core.data.wait_events.account import Event, side_of
from mtdata.core.data.wait_events.ticks import HISTORY_SECONDS, SymbolTicks, prices
from mtdata.utils.coercion import round_significant
from mtdata.utils.freshness import QUOTE_STALE_SECONDS
from mtdata.utils.statistics import population_std
from mtdata.utils.tick_flags import TRADE_FLAGS

LEVEL_EVENTS = {"price_touch_level", "price_break_level", "price_enter_zone"}
DISTANCE_EVENTS = {"pending_near_fill", "stop_threat"}
_COUNTS = {"volume_spike", "tick_count_spike", "tick_count_drought"}
_LABELS = {  # what was measured in the last window, and the usual value
    "price_change": ("current_change_pct", "baseline_median_abs_change_pct"),
    "range_expansion": ("current_window_range_pct", "baseline_median_window_range_pct"),
    "spread_spike": ("current_window_max_spread", "baseline_median_window_max_spread"),
}


class NoTrades(ValueError):
    """A watcher asks for last prices or traded volume, and the market has neither."""


def check_source(spec: Any, ticks: SymbolTicks) -> None:
    """Refuse a price or volume that the broker does not report, because it could never end the wait."""
    known = np.concatenate([ticks.rows, ticks.live])
    if not len(known) or any((known[name] > 0).any() for name in ("last", "volume", "volume_real")):
        return
    if getattr(spec, "price_source", None) == "last":
        raise NoTrades(f"{spec.symbol} has no last prices. Use bid, ask, mid or auto as price_source.")
    if getattr(spec, "source", None) in ("volume", "volume_real"):
        raise NoTrades(f"{spec.symbol} has no traded volume. Use tick_count or auto as source.")


def _price(value: float) -> float:
    """Clean a price that was computed: 1.1 - 0.0003 is 1.0997000000000001. Small coins have more than eight decimals."""
    return round_significant(value, 12)


class LevelWatcher:
    """Follows a price around a level or a zone. It sees every tick once, however long the last look was ago."""

    def __init__(self, spec: Any, chart_basis: str) -> None:
        self.spec = spec
        # Levels come from charts, so "auto" is the price of the candles. The middle reaches a support half a spread later.
        self.source = chart_basis if spec.price_source == "auto" else spec.price_source
        self.level = getattr(spec, "level", None)
        self.lower = spec.lower if self.level is None else _price(self.level - spec.tolerance)
        self.upper = spec.upper if self.level is None else _price(self.level + spec.tolerance)
        self.confirm = getattr(spec, "confirm_ticks", None)
        self.ways = ("up", "down") if spec.direction == "either" else (spec.direction,)
        self.price: Optional[float] = None
        self.runs: Dict[str, Optional[int]] = {}

    def start(self, ticks: SymbolTicks, *, accept_existing: bool) -> Optional[Event]:
        """Take in the minute before the wait. Its crossings count only if what is true already is accepted."""
        before = ticks.before()
        before = before[~np.isnan(prices(before, self.source))]
        minute = int(np.searchsorted(before["time_msc"], ticks.started - HISTORY_SECONDS * 1000))
        event = self._follow(before[max(0, minute - 1):], count=accept_existing)
        if self.confirm and self.price is not None and self.level is not None:
            # A price that has been within the tolerance all the time comes from the side on which it is.
            self.runs.setdefault("up", 0 if self.price <= self.level else None)
            self.runs.setdefault("down", 0 if self.price >= self.level else None)
        if event is None and accept_existing and self._holds(before):
            event = self._event(before[-1:], self.ways[0] if len(self.ways) == 1 else None)
        return event

    def look(self, fresh: np.ndarray, live: np.ndarray) -> Optional[Event]:
        """Return the first crossing in the new ticks. The last quote counts, too, but only the history is remembered."""
        event = self._follow(fresh, count=True)
        if event is None and len(live):
            price, runs = self.price, dict(self.runs)
            event = self._follow(live, count=True)
            self.price, self.runs = price, runs
        return event

    def _follow(self, ticks: np.ndarray, *, count: bool) -> Optional[Event]:
        for number, price in enumerate(prices(ticks, self.source).tolist()):
            if price != price:  # no price
                continue
            way = self._broken(price, count) if self.confirm else self._crossed(price) if count else None
            self.price = price
            if way in self.ways:
                return self._event(ticks[number:number + 1], way)
        return None

    def _crossed(self, price: float) -> Optional[str]:
        """Tell from which side the price has come to the zone, or has jumped over it."""
        if self.price is None:
            return None
        if self.price < self.lower <= price:
            return "up"
        return "down" if self.price > self.upper >= price else None

    def _broken(self, price: float, count: bool) -> Optional[str]:
        """Tell in which direction the price has broken the level: from below the tolerance to so many ticks above it."""
        found = None
        for way, back, beyond in (
            ("up", price < self.lower, price >= self.upper), ("down", price > self.upper, price <= self.lower),
        ):
            run = self.runs.get(way)
            if back:
                self.runs[way] = 0
            elif beyond and not count:
                self.runs[way] = None  # It broke before the wait began, so it has to come back first.
            elif run is not None:
                self.runs[way] = run + 1 if beyond else 0
                if self.runs[way] >= self.confirm and way in self.ways:
                    found = way
        return found

    def _holds(self, before: np.ndarray) -> bool:
        """Tell whether the price is at the level or in the zone, or beyond the level in the given direction."""
        known = prices(before[-(self.confirm or 1):], self.source)
        if not len(known) or self.confirm and (len(self.ways) > 1 or len(known) < self.confirm):
            return False
        if self.confirm:
            return bool((known >= self.upper).all() if self.ways == ("up",) else (known <= self.lower).all())
        return bool(self.lower <= known[-1] <= self.upper)

    def _event(self, tick: np.ndarray, way: Optional[str]) -> Event:
        zone = {"lower": self.lower, "upper": self.upper} if self.level is None else {"level": self.level}
        return Event(self.spec.type, self.spec.symbol, tick["time_msc"][0] / 1000, {
            **zone, "price": _price(prices(tick, self.source)[0]), "price_source": self.source, "direction": way,
        })


def near_events(spec: Any, rows: List[Any], ticks: SymbolTicks, now: float) -> List[Event]:
    """Return the pending orders that are close to their price, or the positions that are close to their stop."""
    last = ticks.last()
    if not len(last) or now - last["time_msc"][0] / 1000 > QUOTE_STALE_SECONDS:
        return []
    is_stop = spec.type == "stop_threat"
    found = []
    for row in rows:
        side = side_of(row)
        target = row.sl if is_stop else row.price_open
        # A buy order is filled at the ask and a sell order at the bid. A stop closes with the opposite order.
        fills_at = "ask" if (side == "buy") is not is_stop else "bid"
        price = float(prices(last, fills_at if spec.price_source == "auto" else spec.price_source)[0])
        # A price beyond a stop is a threat however far it is. An order that it has passed is filled already.
        distance = (price - target if side == "buy" else target - price) if is_stop else abs(price - target)
        if not target or not distance <= spec.distance + 1e-12:  # also if there is no price, which is NaN
            continue
        facts = (
            {"position_ticket": row.ticket, "position_side": side, "stop_price": target} if is_stop
            else {"order_ticket": row.ticket, "side": side, "order_price": target}
        )
        found.append(Event(
            spec.type, row.symbol, None, {**facts, "current_price": _price(price)}, side=side, magic=row.magic,
            order=None if is_stop else row.ticket,
            positions=frozenset({row.ticket, row.identifier}) if is_stop else frozenset(),
        ))
    return [event for event in found if event.fits(spec)]


class WindowWatcher:
    """Compares the last minutes or ticks with the ones before them."""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self._was_unusual = False

    def start(self, ticks: SymbolTicks, now: float) -> Optional[Event]:
        """Return what is unusual already. For ``look`` it counts again only after it was usual."""
        event = self._compare(ticks, now)
        self._was_unusual = event is not None
        return event

    def look(self, ticks: SymbolTicks, now: float) -> Optional[Event]:
        event = self._compare(ticks, now)
        self._was_unusual = self._was_unusual and event is not None
        return None if self._was_unusual else event

    def _compare(self, ticks: SymbolTicks, now: float) -> Optional[Event]:
        spec, volume_source = self.spec, None
        if spec.type in _COUNTS:
            volume_source, sizes = amounts(spec, ticks.rows, now)
        else:
            sizes = movements(spec, np.concatenate([ticks.rows, ticks.live]), now)
        wrong_way = {"up": -1, "down": 1}.get(getattr(spec, "direction", None))
        if not len(sizes) or np.isnan(sizes[-1]) or np.sign(sizes[-1]) == wrong_way:
            return None
        before = np.abs(sizes[:-1][~np.isnan(sizes[:-1])])
        usual, score = _score(spec.threshold_mode, abs(float(sizes[-1])), before)
        if spec.type == "tick_count_drought":
            is_unusual = score <= (-spec.threshold_value if spec.threshold_mode == "zscore" else spec.threshold_value)
        else:
            is_unusual = score >= spec.threshold_value
        if not is_unusual:  # also if there is nothing to compare with, which is NaN
            return None
        current_name, usual_name = _LABELS.get(spec.type, ("current_window_volume", "baseline_median_window_volume"))
        digits = 4 if current_name.endswith("_pct") else 12
        facts = {current_name: round_significant(float(sizes[-1]), digits)}
        if usual is not None:
            facts[usual_name] = round_significant(usual, digits)
            facts["zscore" if spec.threshold_mode == "zscore" else "ratio"] = round_significant(score, 4)
        windows = {name: window.model_dump() for name in ("window", "baseline_window") if (window := getattr(spec, name))}
        return Event(spec.type, spec.symbol, None, {**facts, "volume_source": volume_source, **windows})


def _score(mode: str, current: float, before: np.ndarray) -> tuple[Optional[float], float]:
    """Return the usual value, and how unusual the present one is. NaN if nothing can be said."""
    if mode == "fixed_pct":
        return None, current
    if not len(before):
        return None, np.nan
    usual = float(np.median(before))
    if mode == "ratio_to_baseline":
        return usual, current / usual if usual else np.nan
    scatter = population_std(before)
    return usual, (current - float(before.mean())) / scatter if scatter else np.nan


def needed_history(spec: Any) -> tuple[float, int]:
    """Return how many seconds and how many ticks back a watcher looks."""
    if not hasattr(spec, "window"):
        return HISTORY_SECONDS, getattr(spec, "confirm_ticks", 1) + 1
    size = spec.window.value + (spec.baseline_window.value if spec.baseline_window else 0)
    return (0.0, int(size) + 1) if spec.window.kind == "ticks" else (size * 60, 2)


def _windows(spec: Any, times: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
    """Return where the windows begin and end in a list of ticks. The last one is the present.

    Windows of minutes lie side by side and end now. Windows of ticks are compared with all others of the baseline,
    because twelve of them side by side are too few: that starts twice as many alarms.
    """
    size, before = spec.window.value, spec.baseline_window.value if spec.baseline_window else 0
    if spec.window.kind == "ticks":
        size, count = int(size), len(times)
        ends = np.r_[np.arange(max(size, count - int(before)), count - size + 1), count]
        ends = ends[ends >= size]
        return ends - size, ends
    width = round(size * 60_000)
    end = max(round(now * 1000), *times[-1:].tolist(), 0)
    cuts = np.searchsorted(times, end - width * np.arange(int(before / size + 1e-9) + 1, -1, -1), side="right")
    return cuts[:-1], cuts[1:]


def amounts(spec: Any, rows: np.ndarray, now: float) -> tuple[str, np.ndarray]:
    """Return what was traded in each window, or else the number of ticks, and which of them it is."""
    starts, ends = _windows(spec, rows["time_msc"], now)
    asked = getattr(spec, "source", "tick_count")
    is_trade = (rows["flags"] & TRADE_FLAGS) > 0  # A quote repeats the volume of the last trade.
    for source in ("volume_real", "volume"):
        if asked in ("auto", source):
            total = np.r_[0.0, np.cumsum(np.where(is_trade & (rows[source] > 0), rows[source], 0.0))]
            volumes = np.round(total[ends] - total[starts], 8)
            if asked == source or volumes.any():
                return source, volumes
    return "tick_count", (ends - starts).astype(float)


def movements(spec: Any, rows: np.ndarray, now: float) -> np.ndarray:
    """Return the change or the range of the price in percent, or the widest spread. NaN for a window without ticks."""
    is_spread = spec.type == "spread_spike"
    values = prices(rows, "ask") - prices(rows, "bid") if is_spread else prices(rows, spec.price_source)
    known = ~np.isnan(values)
    values = values[known]
    starts, ends = _windows(spec, rows["time_msc"][known], now)
    sizes = np.full(len(starts), np.nan)
    filled = ends > starts
    starts, ends = starts[filled], ends[filled]
    if not len(starts):
        return sizes
    # A window starts with the price in force. Otherwise a jump after a pause would be its start.
    first = values[np.maximum(starts - 1, 0)]
    if spec.type == "price_change":
        sizes[filled] = (values[ends - 1] / first - 1) * 100
        return sizes
    if spec.window.kind == "ticks":
        rolling = pd.Series(values).rolling(int(spec.window.value))
        lowest, highest = (edge.to_numpy()[ends - 1] for edge in (rolling.min(), rolling.max()))
    else:
        lowest, highest = (edge.reduceat(values, starts) for edge in (np.minimum, np.maximum))
    sizes[filled] = highest if is_spread else (np.maximum(highest, first) - np.minimum(lowest, first)) / first * 100
    return sizes
