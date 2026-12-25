"""The ticks of a symbol that a wait needs, and what can be read from them."""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
)

import numpy as np

from mtdata.core.data.requests import WAIT_EVENT_MAX_TICKS, WaitEventWindow
from mtdata.services.data_service import newest_ticks, read_ticks, tick_array
from mtdata.utils.coercion import coerce_finite_float as _finite_number
from mtdata.utils.freshness import (
    TIMESTAMP_FUTURE_TOLERANCE_SECONDS,
)
from mtdata.utils.tick_flags import is_mt5_trade_event

HISTORY_SECONDS = 60.0  # A crossing of the last minute counts if accept_preexisting is set.
_LONGEST_SEARCH_MS = 30 * 86_400_000
_MARKET_BUFFER_EXTRA_TICKS = 32
_MAX_TICK_SECONDS = datetime.max.replace(tzinfo=timezone.utc, microsecond=0).timestamp()


class TooManyTicks(ValueError):
    """A wait would have to keep more ticks of a symbol than the memory should hold."""


class SymbolTicks:
    """Follows the ticks of a symbol until the wait ends, and keeps as many as the watchers need."""

    def __init__(
        self, gateway: Any, symbol: str, *, seconds: float, count: int, started: float, now: float,
        until: Optional[float] = None,
    ) -> None:
        self.symbol, self.seconds, self.count = symbol, max(seconds, HISTORY_SECONDS), count
        self._gateway, self._until = gateway, math.inf if until is None else until
        self._first = _millis(now - self.seconds)
        rows, begins = newest_ticks(gateway, symbol, self._last(now), WAIT_EVENT_MAX_TICKS + 1, self._first)
        if begins > self._first and len(rows) <= WAIT_EVENT_MAX_TICKS:
            raise LookupError(
                f"MetaTrader takes too long to find the ticks of {symbol} of the last {self.seconds / 60:.0f} minutes. "
                "A shorter window or baseline_window needs fewer of them."
            )
        # The price in force when the first window begins can be days old. A jump at the opening is measured from it.
        older, _ = newest_ticks(
            gateway, symbol, self._first - 1, max(1, count - len(rows)), self._first - _LONGEST_SEARCH_MS,
        )
        quote = self._quote(now)
        self.rows = np.concatenate([older, rows]) if len(older) or len(rows) else quote
        self.live = self._unless_known(quote)
        # The first answer can come seconds after the start. What has happened in between is new. A PC clock that is some
        # seconds fast looks right, but the last quote is not later than the present of the broker.
        self.started = min([_millis(started), *self.last()["time_msc"].tolist()])
        self._seen = int(np.searchsorted(self.rows["time_msc"], self.started, side="right"))
        self._check()

    def read(self, now: float) -> None:
        """Fetch what is new. That is one call while the last quote is the newest tick that is known."""
        quote = self._quote(now)
        self.live = self._unless_known(quote)
        if len(quote) and len(self.rows) and self._is_newest(quote):
            return
        # The history is read again from the last second on, in case not all of it had arrived.
        begin = int(self.rows["time_msc"][-1]) // 1000 * 1000 if len(self.rows) else self._first
        fresh = read_ticks(self._gateway, self.symbol, begin, self._last(now))
        self.rows = np.concatenate([self.rows[:np.searchsorted(self.rows["time_msc"], begin)], fresh])
        self.live = self._unless_known(quote)

    def _last(self, now: float) -> int:
        return _millis(min(now + TIMESTAMP_FUTURE_TOLERANCE_SECONDS, self._until))

    def _quote(self, now: float) -> np.ndarray:
        quote = self._gateway.symbol_info_tick(self.symbol)
        if quote is None:
            raise LookupError(f"MetaTrader did not return the quote of {self.symbol}.")
        quote = tick_array([quote])
        return quote[quote["time_msc"] <= self._last(now)]

    def _is_newest(self, quote: np.ndarray) -> bool:
        newest = self.rows[np.searchsorted(self.rows["time_msc"], self.rows["time_msc"][-1]):]
        return bool(np.logical_and.reduce([newest[name] == quote[name] for name in ("time_msc", "bid", "ask", "last")]).any())

    def _unless_known(self, quote: np.ndarray) -> np.ndarray:
        """Return the last quote if the history lags behind it. MetaTrader keeps the two apart."""
        if not len(quote) or not len(self.rows):
            return quote
        return quote[:0] if quote["time_msc"][0] < self.rows["time_msc"][-1] or self._is_newest(quote) else quote

    def news(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the ticks that are new since the last call, and the last quote if the history lags behind it."""
        fresh, self._seen = self.rows[self._seen:], len(self.rows)
        # The history can tell late what came before the wait.
        return fresh[fresh["time_msc"] > self.started], self.live[self.live["time_msc"] > self.started]

    def before(self) -> np.ndarray:
        """Return the ticks from before the wait. Call it before ``news``."""
        return np.concatenate([self.rows[:self._seen], self.live[self.live["time_msc"] <= self.started]])

    def last(self) -> np.ndarray:
        """Return the newest tick, or none if the symbol has never been quoted."""
        return self.live if len(self.live) else self.rows[-1:]

    def trim(self, now: float) -> None:
        """Forget what no window needs any more, but keep the price that is in force when the first window begins."""
        keep = int(np.searchsorted(self.rows["time_msc"], _millis(now - self.seconds))) - 1
        keep = max(0, min(keep, len(self.rows) - self.count))
        self.rows, self._seen = self.rows[keep:], self._seen - keep
        self._check()

    def _check(self) -> None:
        if len(self.rows) > WAIT_EVENT_MAX_TICKS:
            raise TooManyTicks(
                f"{self.symbol} has had more than {WAIT_EVENT_MAX_TICKS:,} ticks in the last {self.seconds / 60:.0f} minutes, "
                "and a wait keeps no more. Use a shorter window or baseline_window."
            )

    def as_dicts(self) -> List[Dict[str, Any]]:
        rows = [dict(zip(self.rows.dtype.names, row)) for row in self.rows.tolist()]
        rows += [{**dict(zip(self.live.dtype.names, row)), "quote_snapshot": True} for row in self.live.tolist()]
        return rows


def _millis(epoch: float) -> int:
    return round(epoch * 1000)


def prices(ticks: np.ndarray, source: str) -> np.ndarray:
    """Return the price of each tick, NaN where it has none.

    A spread of zero is an everyday state of accounts with raw spreads. Only an ask below the bid is no quote.
    """
    bid, ask, last = (np.where(ticks[name] > 0, ticks[name], np.nan) for name in ("bid", "ask", "last"))
    crossed = ask < bid
    bid[crossed] = ask[crossed] = np.nan
    if source in ("bid", "ask", "last"):
        return {"bid": bid, "ask": ask, "last": last}[source]
    middle = bid + (ask - bid) / 2
    if source == "auto":  # A feed of trades alone has no middle.
        for other in (last, bid, ask):
            middle = np.where(np.isnan(middle), other, middle)
    return middle


def _market_price_points(ticks: List[Dict[str, Any]], *, source: str) -> List[tuple[float, float]]:
    points: List[tuple[float, float]] = []
    for tick in ticks:
        price = _tick_price(tick, source=source)
        if price is None:
            continue
        points.append((_tick_instant(tick), float(price)))
    return points

def _slice_prices_from_epoch(
    prices: List[tuple[float, float]],
    *,
    start_epoch: float,
    end_epoch: Optional[float] = None,
    epochs: Optional[List[float]] = None,
) -> List[tuple[float, float]]:
    epoch_values = epochs if epochs is not None else [float(point[0]) for point in prices]
    start_idx = bisect_left(epoch_values, float(start_epoch))
    if end_epoch is None:
        return prices[start_idx:]
    end_idx = bisect_right(epoch_values, float(end_epoch))
    return prices[start_idx:end_idx]

def _slice_ticks_from_epoch(
    ticks: List[Dict[str, Any]],
    *,
    start_epoch: float,
    end_epoch: Optional[float] = None,
    epochs: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    epoch_values = epochs if epochs is not None else [_tick_instant(tick) for tick in ticks]
    # Counts and volumes are additive: each observation belongs to just one
    # (start, end] bin. Price returns separately share their endpoint prices.
    start_idx = bisect_right(epoch_values, float(start_epoch))
    if end_epoch is None:
        return ticks[start_idx:]
    end_idx = bisect_right(epoch_values, float(end_epoch))
    return ticks[start_idx:end_idx]

def _current_price_change(spec: Dict[str, Any], prices: List[tuple[float, float]]) -> Optional[float]:
    if not prices:
        return None
    if spec["window"]["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(spec["window"]["value"]))))
        if len(prices) <= window_ticks:
            return None
        return _pct_change(prices[-(window_ticks + 1)][1], prices[-1][1])
    window_seconds = float(spec["window"]["value"]) * 60.0
    end_epoch = prices[-1][0]
    start_epoch = end_epoch - window_seconds
    window_points = _slice_prices_from_epoch(prices, start_epoch=start_epoch)
    if len(window_points) < 2:
        return None
    return _pct_change(window_points[0][1], window_points[-1][1])

def _price_change_baseline_samples(
    spec: Dict[str, Any],
    prices: List[tuple[float, float]],
) -> List[float]:
    if spec["window"]["kind"] == "ticks":
        return _tick_price_change_baseline_samples(spec, prices)
    return _duration_price_change_baseline_samples(spec, prices)

def _tick_price_change_baseline_samples(
    spec: Dict[str, Any],
    prices: List[tuple[float, float]],
) -> List[float]:
    window_ticks = max(1, int(math.ceil(float(spec["window"]["value"]))))
    baseline_ticks = max(1, int(math.ceil(float(spec["baseline_window"]["value"]))))
    end_idx = len(prices) - window_ticks - 1
    start_idx = max(window_ticks, end_idx - baseline_ticks + window_ticks)
    samples: List[float] = []
    for idx in range(start_idx, end_idx + 1):
        change = _pct_change(prices[idx - window_ticks][1], prices[idx][1])
        if change is None:
            continue
        samples.append(abs(change))
    return samples

def _duration_price_change_baseline_samples(
    spec: Dict[str, Any],
    prices: List[tuple[float, float]],
) -> List[float]:
    def absolute_change(window: List[tuple[float, float]]) -> Optional[float]:
        if len(window) < 2:
            return None
        change = _pct_change(window[0][1], window[-1][1])
        return None if change is None else abs(change)

    return _window_metric_baseline_samples_for_prices(spec, prices, metric_fn=absolute_change)

def _resolve_market_volume_source(
    ticks: List[Dict[str, Any]],
    *,
    preferred: str,
    window_kind: str,
) -> str:
    if preferred != "auto":
        return str(preferred)
    trade_ticks = [tick for tick in ticks if is_mt5_trade_event(tick.get("flags"))]
    for source in ("volume_real", "volume"):
        total = _trade_volume_total(trade_ticks, source=source)
        if total is not None and total > 0:
            return source
    if window_kind == "minutes":
        return "tick_count"
    return "volume"

def _current_volume_metric(
    spec: Dict[str, Any],
    ticks: List[Dict[str, Any]],
    *,
    source: str,
    observed_epoch: Optional[float] = None,
) -> Optional[float]:
    if not ticks:
        return None
    if spec["window"]["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(spec["window"]["value"]))))
        if len(ticks) < window_ticks:
            return None
        return _volume_metric_for_ticks(ticks[-window_ticks:], source=source)
    window_seconds = float(spec["window"]["value"]) * 60.0
    end_epoch = _tick_instant(ticks[-1]) if observed_epoch is None else observed_epoch
    start_epoch = end_epoch - window_seconds
    window_ticks_rows = _slice_ticks_from_epoch(ticks, start_epoch=start_epoch, end_epoch=end_epoch)
    if not window_ticks_rows:
        return 0.0 if observed_epoch is not None and source == "tick_count" else None
    return _volume_metric_for_ticks(window_ticks_rows, source=source)

def _volume_baseline_samples(
    spec: Dict[str, Any],
    ticks: List[Dict[str, Any]],
    *,
    source: str,
    observed_epoch: Optional[float] = None,
) -> List[float]:
    samples = _window_metric_baseline_samples(
        spec, ticks, observed_epoch=observed_epoch,
        metric_fn=lambda window: _volume_metric_for_ticks(window, source=source),
    )
    if observed_epoch is not None and source == "tick_count" and spec["window"]["kind"] == "minutes":
        # An empty bin from a successful range read is measured inactivity.
        # Order does not affect median or z-score, including empty bins.
        count = int((spec["baseline_window"]["value"] * 60) / (spec["window"]["value"] * 60))
        samples.extend([0.0] * (count - len(samples)))
    return samples

def _volume_metric_for_ticks(ticks: List[Dict[str, Any]], *, source: str) -> Optional[float]:
    if not ticks:
        return None
    if source == "tick_count":
        return float(len(ticks))
    trade_ticks = [tick for tick in ticks if is_mt5_trade_event(tick.get("flags"))]
    return _trade_volume_total(trade_ticks, source=source)


def _trade_volume_total(trades: List[Dict[str, Any]], *, source: str) -> Optional[float]:
    total = 0.0
    for tick in trades:
        value = _row_float(tick, source)
        if value is None or value < 0:
            return None
        total += value
    return total if math.isfinite(total) else None

def _current_spread_metric(spec: Dict[str, Any], ticks: List[Dict[str, Any]]) -> Optional[float]:
    current_window = _window_ticks(ticks, spec["window"])
    if not current_window:
        return None
    spreads = _spread_values_for_ticks(current_window)
    if not spreads:
        return None
    return max(spreads)

def _spread_baseline_samples(spec: Dict[str, Any], ticks: List[Dict[str, Any]]) -> List[float]:
    return _window_metric_baseline_samples(spec, ticks, metric_fn=lambda window: _max_spread_for_ticks(window))

def _current_range_metric(spec: Dict[str, Any], prices: List[tuple[float, float]]) -> Optional[float]:
    current_window = _window_prices(prices, spec["window"])
    return _price_range_pct_for_points(current_window)

def _range_baseline_samples(spec: Dict[str, Any], prices: List[tuple[float, float]]) -> List[float]:
    return _window_metric_baseline_samples_for_prices(
        spec,
        prices,
        metric_fn=_price_range_pct_for_points,
    )

def _apply_window_metric_threshold(
    spec: Dict[str, Any],
    *,
    current_value: float,
    samples: List[float],
    observed: Dict[str, Any],
    current_label: str,
    baseline_label: str,
    mode: str,
) -> Optional[float]:
    observed[current_label] = round(float(current_value), 6)
    if not samples:
        return None
    threshold_mode = str(spec["threshold_mode"])
    threshold_value = float(spec["threshold_value"])
    baseline_center = statistics.median(samples)
    observed[baseline_label] = round(float(baseline_center), 6)
    if threshold_mode == "ratio_to_baseline":
        if baseline_center <= 0.0:
            return None
        ratio = float(current_value) / float(baseline_center)
        observed["ratio"] = round(ratio, 6)
        if mode == "spike" and ratio < threshold_value:
            return None
        if mode == "drought" and ratio > threshold_value:
            return None
        return threshold_value
    if threshold_mode == "zscore":
        zscore = _zscore(float(current_value), samples)
        if zscore is None:
            return None
        observed["zscore"] = round(zscore, 6)
        if mode == "spike" and zscore < threshold_value:
            return None
        if mode == "drought" and zscore > -threshold_value:
            return None
        return threshold_value
    return None

def _window_metric_baseline_samples(
    spec: Dict[str, Any],
    ticks: List[Dict[str, Any]],
    *,
    metric_fn: Callable[[List[Dict[str, Any]]], Optional[float]],
    observed_epoch: Optional[float] = None,
) -> List[float]:
    if not ticks:
        return []
    if spec["window"]["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(spec["window"]["value"]))))
        baseline_ticks = max(1, int(math.ceil(float(spec["baseline_window"]["value"]))))
        end_idx = len(ticks) - window_ticks
        start_idx = max(0, end_idx - baseline_ticks)
        samples: List[float] = []
        for idx in range(start_idx + window_ticks, end_idx + 1):
            metric = metric_fn(ticks[idx - window_ticks : idx])
            if metric is not None:
                samples.append(metric)
        return samples
    window_seconds = float(spec["window"]["value"]) * 60.0
    baseline_seconds = float(spec["baseline_window"]["value"]) * 60.0
    latest_epoch = _tick_instant(ticks[-1]) if observed_epoch is None else observed_epoch
    sample_count = int(math.floor(baseline_seconds / window_seconds))
    tick_epochs = [_tick_instant(tick) for tick in ticks]
    samples: List[float] = []
    # Right-align whole bins and visit only occupied bins, even for sparse
    # history or subsecond windows. Compute both edges from the same anchor.
    first = bisect_right(tick_epochs, latest_epoch - (sample_count + 1) * window_seconds)
    end_idx = bisect_right(tick_epochs, latest_epoch - window_seconds)
    while end_idx > first:
        sample_idx = max(1, int((latest_epoch - tick_epochs[end_idx - 1]) / window_seconds))
        # Floating subtraction can misclassify a tick exactly on an edge.
        if tick_epochs[end_idx - 1] > latest_epoch - sample_idx * window_seconds:
            sample_idx -= 1
        elif tick_epochs[end_idx - 1] <= latest_epoch - (sample_idx + 1) * window_seconds:
            sample_idx += 1
        start = latest_epoch - (sample_idx + 1) * window_seconds
        start_idx = bisect_right(tick_epochs, start, lo=first, hi=end_idx - 1)
        metric = metric_fn(ticks[start_idx:end_idx])
        if metric is not None:
            samples.append(metric)
        end_idx = start_idx
    return samples[::-1]

def _window_metric_baseline_samples_for_prices(
    spec: Dict[str, Any],
    prices: List[tuple[float, float]],
    *,
    metric_fn: Callable[[List[tuple[float, float]]], Optional[float]],
) -> List[float]:
    if not prices:
        return []
    if spec["window"]["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(spec["window"]["value"]))))
        baseline_ticks = max(1, int(math.ceil(float(spec["baseline_window"]["value"]))))
        end_idx = len(prices) - window_ticks
        start_idx = max(0, end_idx - baseline_ticks)
        samples: List[float] = []
        for idx in range(start_idx + window_ticks, end_idx + 1):
            metric = metric_fn(prices[idx - window_ticks : idx])
            if metric is not None:
                samples.append(metric)
        return samples
    window_seconds = float(spec["window"]["value"]) * 60.0
    baseline_seconds = float(spec["baseline_window"]["value"]) * 60.0
    latest_epoch = float(prices[-1][0])
    sample_count = int(math.floor(baseline_seconds / window_seconds))
    price_epochs = [float(point[0]) for point in prices]
    samples: List[float] = []
    for sample_idx in range(sample_count, 0, -1):
        window_start = latest_epoch - (sample_idx + 1) * window_seconds
        window_end = latest_epoch - sample_idx * window_seconds
        metric = metric_fn(
            _slice_prices_from_epoch(
                prices,
                start_epoch=window_start,
                end_epoch=window_end,
                epochs=price_epochs,
            )
        )
        if metric is not None:
            samples.append(metric)
    return samples

def _window_ticks(ticks: List[Dict[str, Any]], window: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not ticks:
        return []
    if window["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(window["value"]))))
        if len(ticks) < window_ticks:
            return []
        return ticks[-window_ticks:]
    window_seconds = float(window["value"]) * 60.0
    end_epoch = _tick_instant(ticks[-1])
    start_epoch = end_epoch - window_seconds
    return _slice_ticks_from_epoch(ticks, start_epoch=start_epoch)

def _window_prices(prices: List[tuple[float, float]], window: Dict[str, Any]) -> List[tuple[float, float]]:
    if not prices:
        return []
    if window["kind"] == "ticks":
        window_ticks = max(1, int(math.ceil(float(window["value"]))))
        if len(prices) < window_ticks:
            return []
        return prices[-window_ticks:]
    window_seconds = float(window["value"]) * 60.0
    end_epoch = float(prices[-1][0])
    start_epoch = end_epoch - window_seconds
    return _slice_prices_from_epoch(prices, start_epoch=start_epoch)

def _spread_values_for_ticks(ticks: List[Dict[str, Any]]) -> List[float]:
    values: List[float] = []
    for tick in ticks:
        bid = _row_float(tick, "bid")
        ask = _row_float(tick, "ask")
        if bid is None or ask is None or not 0 < bid < ask:
            continue
        values.append(ask - bid)
    return values

def _max_spread_for_ticks(ticks: List[Dict[str, Any]]) -> Optional[float]:
    spreads = _spread_values_for_ticks(ticks)
    if not spreads:
        return None
    return max(spreads)

def _price_range_pct_for_points(points: List[tuple[float, float]]) -> Optional[float]:
    if len(points) < 2:
        return None
    values = [float(price) for _, price in points if math.isfinite(float(price))]
    if len(values) < 2:
        return None
    base = abs(values[0])
    if base <= 0.0:
        return None
    return ((max(values) - min(values)) / base) * 100.0

def _window_payload(window: WaitEventWindow) -> Dict[str, Any]:
    return {
        "kind": str(window.kind),
        "value": float(window.value),
    }

def _pct_change(base_value: float, current_value: float) -> Optional[float]:
    try:
        base = float(base_value)
        current = float(current_value)
    except Exception:
        return None
    if not math.isfinite(base) or not math.isfinite(current) or base == 0.0:
        return None
    return ((current / base) - 1.0) * 100.0

def _zscore(current_value: float, samples: List[float]) -> Optional[float]:
    finite_samples: List[float] = []
    for value in samples:
        try:
            numeric = float(value)
        except Exception:
            continue
        if math.isfinite(numeric):
            finite_samples.append(numeric)
    if len(finite_samples) < 2:
        return None
    try:
        mean_value = statistics.mean(finite_samples)
        stdev_value = statistics.pstdev(finite_samples)
    except statistics.StatisticsError:
        return None
    if not math.isfinite(stdev_value) or stdev_value <= 0.0:
        return None
    return (float(current_value) - mean_value) / stdev_value

def _tick_value(row: Any, key: str) -> Any:
    if isinstance(row, dict):
        return row.get(key)
    if hasattr(row, "_asdict"):
        try:
            return row._asdict().get(key)
        except Exception:
            pass
    dtype_names = getattr(getattr(row, "dtype", None), "names", None)
    if dtype_names and key in dtype_names:
        try:
            value = row[key]
            return value.item() if hasattr(value, "item") else value
        except Exception:
            return None
    if hasattr(row, key):
        return getattr(row, key)
    return None

def _tick_instant(tick: Dict[str, Any]) -> float:
    """Use the same precision for event cutoffs, window slices and ordering."""
    return tick["time_msc"] / 1000.0 if tick.get("time_msc") else float(tick["epoch"])


def _tick_clock(row: Any) -> Optional[tuple[float, int]]:
    seconds = _tick_value(row, "time")
    if seconds is None:
        seconds = _tick_value(row, "epoch")
    epoch = None if isinstance(seconds, bool) else _finite_number(seconds)
    raw = _tick_value(row, "time_msc")
    millis = None if isinstance(raw, bool) else _finite_number(raw)
    if millis is not None and millis.is_integer() and 0 < millis < _MAX_TICK_SECONDS * 1000:
        # Preserve the provider's whole-second field for raw diagnostics.
        if epoch is None or int(epoch) != millis // 1000:
            epoch = millis / 1000.0
        return epoch, int(millis)
    if epoch is None or not 0 < epoch < _MAX_TICK_SECONDS:
        return None
    return epoch, round(epoch * 1000)

def _tick_price(tick: Dict[str, Any], *, source: str) -> Optional[float]:
    bid = _row_float(tick, "bid")
    ask = _row_float(tick, "ask")
    if bid is not None and ask is not None and bid >= ask > 0:
        bid = ask = None
    if source in ("bid", "ask"):
        price = bid if source == "bid" else ask
        return price if price is not None and price > 0 else None
    if source in ("mid", "auto") and bid is not None and ask is not None and 0 < bid < ask:
        return bid + (ask - bid) / 2
    if source == "mid":
        return None
    last = _row_float(tick, "last")
    candidates = (last, bid, ask) if source == "auto" else (last,)
    return next((price for price in candidates if price is not None and price > 0), None)

_row_value = _tick_value

def _row_float(row: Any, key: str) -> Optional[float]:
    value = _row_value(row, key)
    return None if isinstance(value, bool) else _finite_number(value)

