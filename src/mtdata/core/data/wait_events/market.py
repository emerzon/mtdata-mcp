"""What is watched in the prices of a symbol: levels, distances, and movement compared with the time before."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

import numpy as np

from mtdata.core.data.wait_events.account import Event, side_of
from mtdata.core.data.wait_events.ticks import (
    HISTORY_SECONDS,
    SymbolTicks,
    _apply_window_metric_threshold,
    _current_price_change,
    _current_range_metric,
    _current_spread_metric,
    _current_volume_metric,
    _market_price_points,
    _price_change_baseline_samples,
    _range_baseline_samples,
    _resolve_market_volume_source,
    _slice_ticks_from_epoch,
    _spread_baseline_samples,
    _tick_instant,
    _volume_baseline_samples,
    _volume_metric_for_ticks,
    _zscore,
    prices,
)
from mtdata.utils.freshness import QUOTE_STALE_SECONDS

LEVEL_EVENTS = {"price_touch_level", "price_break_level", "price_enter_zone"}
DISTANCE_EVENTS = {"pending_near_fill", "stop_threat"}
_WINDOW_EVENTS = {
    "price_change", "volume_spike", "tick_count_spike", "spread_spike", "tick_count_drought", "range_expansion",
}
_MARKET_EVENT_TYPES = LEVEL_EVENTS | DISTANCE_EVENTS | _WINDOW_EVENTS


class LevelWatcher:
    """Follows a price around a level or a zone. It sees every tick once, however long the last look was ago."""

    def __init__(self, spec: Dict[str, Any], chart_basis: str) -> None:
        self.spec = spec
        # Levels come from charts, so "auto" is the price of the candles. The middle reaches a support half a spread later.
        self.source = {"auto": chart_basis}.get(spec["price_source"], spec["price_source"])
        self.level = spec.get("level")
        tolerance = spec.get("tolerance") or 0.0
        self.lower = spec["lower"] if self.level is None else self.level - tolerance
        self.upper = spec["upper"] if self.level is None else self.level + tolerance
        self.confirm = spec.get("confirm_ticks") if spec["type"] == "price_break_level" else None
        self.ways = ("up", "down") if spec["direction"] == "either" else (spec["direction"],)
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
            self.runs.setdefault("up", 0 if self.price < self.level else None)
            self.runs.setdefault("down", 0 if self.price > self.level else None)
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
        return Event(self.spec["type"], self.spec["symbol"], tick["time_msc"][0] / 1000, {
            **zone, "price": round(float(prices(tick, self.source)[0]), 8), "price_source": self.source, "direction": way,
        })


def near_events(spec: Dict[str, Any], rows: List[Any], ticks: SymbolTicks, now: float) -> List[Event]:
    """Return the pending orders that are close to their price, or the positions that are close to their stop."""
    last = ticks.last()
    if not len(last) or now - last["time_msc"][0] / 1000 > QUOTE_STALE_SECONDS:
        return []
    is_stop = spec["type"] == "stop_threat"
    found = []
    for row in rows:
        side = side_of(row)
        target = row.sl if is_stop else row.price_open
        # A buy order is filled at the ask and a sell order at the bid. A stop closes with the opposite order.
        fills_at = "ask" if (side == "buy") is not is_stop else "bid"
        price = float(prices(last, fills_at if spec["price_source"] == "auto" else spec["price_source"])[0])
        # A price beyond a stop is a threat however far it is. An order that it has passed is filled already.
        distance = (price - target if side == "buy" else target - price) if is_stop else abs(price - target)
        if not target or not distance <= spec["distance"] + 1e-12:  # also if there is no price, which is NaN
            continue
        facts = (
            {"position_ticket": row.ticket, "position_side": side, "stop_price": target} if is_stop
            else {"order_ticket": row.ticket, "side": side, "order_price": target}
        )
        found.append(Event(
            spec["type"], row.symbol, None, {**facts, "current_price": round(price, 8)}, side=side, magic=row.magic,
            order=None if is_stop else row.ticket,
            positions=frozenset({row.ticket, row.identifier}) if is_stop else frozenset(),
        ))
    return [event for event in found if event.fits(spec)]


def window_event(spec: Dict[str, Any], ticks: SymbolTicks, now: float) -> Optional[Event]:
    """Compare the last window with the ones before it."""
    evaluate = {
        "price_change": _evaluate_price_change, "volume_spike": _evaluate_volume_spike,
        "tick_count_spike": _evaluate_volume_spike, "spread_spike": _evaluate_spread_spike,
        "tick_count_drought": _evaluate_tick_count_drought, "range_expansion": _evaluate_range_expansion,
    }[spec["type"]]
    match = evaluate(spec, {
        "ticks": ticks.as_dicts(), "observed_epoch": now,
    })
    if match is None:
        return None
    facts = {name: value for name, value in match["observed"].items() if name != "symbol"}
    return Event(spec["type"], spec["symbol"], None, facts)


def _evaluate_price_change(spec: Dict[str, Any], market_data: Any) -> Optional[Dict[str, Any]]:
    ticks = list((market_data or {}).get("ticks", []))
    if not ticks:
        return None

    prices = _market_price_points(ticks, source=str(spec.get("price_source") or "auto"))
    current_change = _current_price_change(spec, prices)
    if current_change is None:
        return None
    magnitude = abs(current_change)
    if not _price_direction_matches(spec["direction"], current_change):
        return None

    observed: Dict[str, Any] = {
        "symbol": spec["symbol"],
        "window": spec["window"],
        "baseline_window": spec["baseline_window"],
        "price_source": spec["price_source"],
        "current_change_pct": round(current_change, 6),
        "absolute_change_pct": round(magnitude, 6),
    }

    threshold_mode = spec["threshold_mode"]
    threshold_value = float(spec["threshold_value"])
    if threshold_mode == "fixed_pct":
        if magnitude < threshold_value:
            return None
        observed["threshold_value"] = threshold_value
    else:
        samples = _price_change_baseline_samples(spec, prices)
        if not samples:
            return None
        baseline_center = statistics.median(samples)
        observed["baseline_median_abs_change_pct"] = round(baseline_center, 6)
        if threshold_mode == "ratio_to_baseline":
            if baseline_center <= 0.0:
                return None
            ratio = magnitude / baseline_center
            observed["ratio"] = round(ratio, 6)
            if ratio < threshold_value:
                return None
        elif threshold_mode == "zscore":
            zscore = _zscore(magnitude, samples)
            if zscore is None or zscore < threshold_value:
                return None
            observed["zscore"] = round(zscore, 6)
        else:
            return None

    return {
        "type": spec["type"],
        "criteria": {
            "symbol": spec["symbol"],
            "price_source": spec["price_source"],
            "direction": spec["direction"],
            "threshold_mode": spec["threshold_mode"],
            "threshold_value": threshold_value,
            "window": spec["window"],
            "baseline_window": spec["baseline_window"],
        },
        "observed": observed,
    }


def _activity_ticks(market_data: Any) -> List[Dict[str, Any]]:
    return [tick for tick in (market_data or {}).get("ticks", []) if not tick.get("quote_snapshot")]


def _activity_window(spec: Dict[str, Any], market_data: Any) -> tuple[List[Dict[str, Any]], Optional[float]]:
    ticks = _activity_ticks(market_data)
    if not ticks:
        return [], None
    # A longer watcher on the same symbol must not affect source selection.
    window = spec["window"]
    baseline = spec["baseline_window"]
    if window["kind"] == "ticks":
        return ticks[-int(window["value"] + baseline["value"]):], None
    # A successful poll advances the observation clock even in total silence.
    end = (market_data or {}).get("observed_epoch", _tick_instant(ticks[-1]))
    width = window["value"] * 60
    count = int((baseline["value"] * 60) / width)
    start = end - (count + 1) * width
    if market_data.get("history_start_epoch", start) > start + 1e-6:
        return [], None
    return _slice_ticks_from_epoch(ticks, start_epoch=start, end_epoch=end), end


def _evaluate_volume_spike(spec: Dict[str, Any], market_data: Any) -> Optional[Dict[str, Any]]:
    ticks, end = _activity_window(spec, market_data)
    if not ticks:
        return None

    window_kind = spec["window"]["kind"]
    volume_source = _resolve_market_volume_source(ticks, preferred=spec["source"], window_kind=window_kind)
    if volume_source != "tick_count" and _volume_metric_for_ticks(ticks, source=volume_source) is None:
        return None
    current_volume = _current_volume_metric(spec, ticks, source=volume_source, observed_epoch=end)
    if current_volume is None:
        return None

    observed: Dict[str, Any] = {
        "symbol": spec["symbol"],
        "window": spec["window"],
        "baseline_window": spec["baseline_window"],
        "volume_source": volume_source,
    }
    samples = _volume_baseline_samples(spec, ticks, source=volume_source, observed_epoch=end)
    threshold_value = _apply_window_metric_threshold(
        spec,
        current_value=current_volume,
        samples=samples,
        observed=observed,
        current_label="current_window_volume",
        baseline_label="baseline_median_window_volume",
        mode="spike",
    )
    if threshold_value is None:
        return None

    return {
        "type": spec["type"],
        "criteria": {
            "symbol": spec["symbol"],
            "source": spec["source"],
            "threshold_mode": spec["threshold_mode"],
            "threshold_value": threshold_value,
            "window": spec["window"],
            "baseline_window": spec["baseline_window"],
        },
        "observed": observed,
    }


def _evaluate_spread_spike(spec: Dict[str, Any], market_data: Any) -> Optional[Dict[str, Any]]:
    ticks = list((market_data or {}).get("ticks", []))
    current_spread = _current_spread_metric(spec, ticks)
    if current_spread is None:
        return None
    observed: Dict[str, Any] = {
        "symbol": spec["symbol"],
        "window": spec["window"],
        "baseline_window": spec["baseline_window"],
    }
    threshold_value = _apply_window_metric_threshold(
        spec,
        current_value=current_spread,
        samples=_spread_baseline_samples(spec, ticks),
        observed=observed,
        current_label="current_window_max_spread",
        baseline_label="baseline_median_window_max_spread",
        mode="spike",
    )
    if threshold_value is None:
        return None
    return {
        "type": spec["type"],
        "criteria": {
            "symbol": spec["symbol"],
            "threshold_mode": spec["threshold_mode"],
            "threshold_value": threshold_value,
            "window": spec["window"],
            "baseline_window": spec["baseline_window"],
        },
        "observed": observed,
    }


def _evaluate_tick_count_drought(spec: Dict[str, Any], market_data: Any) -> Optional[Dict[str, Any]]:
    ticks, end = _activity_window(spec, market_data)
    current_volume = _current_volume_metric(spec, ticks, source="tick_count", observed_epoch=end)
    if current_volume is None:
        return None
    observed: Dict[str, Any] = {
        "symbol": spec["symbol"],
        "window": spec["window"],
        "baseline_window": spec["baseline_window"],
        "volume_source": "tick_count",
    }
    threshold_value = _apply_window_metric_threshold(
        spec,
        current_value=current_volume,
        samples=_volume_baseline_samples(spec, ticks, source="tick_count", observed_epoch=end),
        observed=observed,
        current_label="current_window_volume",
        baseline_label="baseline_median_window_volume",
        mode="drought",
    )
    if threshold_value is None:
        return None
    return {
        "type": spec["type"],
        "criteria": {
            "symbol": spec["symbol"],
            "threshold_mode": spec["threshold_mode"],
            "threshold_value": threshold_value,
            "window": spec["window"],
            "baseline_window": spec["baseline_window"],
        },
        "observed": observed,
    }


def _evaluate_range_expansion(spec: Dict[str, Any], market_data: Any) -> Optional[Dict[str, Any]]:
    ticks = list((market_data or {}).get("ticks", []))
    prices = _market_price_points(ticks, source=str(spec.get("price_source") or "auto"))
    current_range_pct = _current_range_metric(spec, prices)
    if current_range_pct is None:
        return None
    observed: Dict[str, Any] = {
        "symbol": spec["symbol"],
        "window": spec["window"],
        "baseline_window": spec["baseline_window"],
        "price_source": spec["price_source"],
    }
    threshold_value = _apply_window_metric_threshold(
        spec,
        current_value=current_range_pct,
        samples=_range_baseline_samples(spec, prices),
        observed=observed,
        current_label="current_window_range_pct",
        baseline_label="baseline_median_window_range_pct",
        mode="spike",
    )
    if threshold_value is None:
        return None
    return {
        "type": spec["type"],
        "criteria": {
            "symbol": spec["symbol"],
            "price_source": spec["price_source"],
            "threshold_mode": spec["threshold_mode"],
            "threshold_value": threshold_value,
            "window": spec["window"],
            "baseline_window": spec["baseline_window"],
        },
        "observed": observed,
    }


def _price_direction_matches(direction: str, current_change: float) -> bool:
    if direction == "either":
        return True
    if direction == "up":
        return current_change > 0.0
    if direction == "down":
        return current_change < 0.0
    return False
