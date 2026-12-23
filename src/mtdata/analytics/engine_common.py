"""Statistical engines for the advanced MT5-native analytics tools."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..services.data_service import fetch_history_frame, fetch_tick_frame
from ..utils.ohlcv import observed_real, paired_returns
from ..utils.statistics import sample_mean, sample_median
from ..utils.time import MAX_TRADING_MINUTES_BACK, format_datetime_utc, format_epoch_utc
from ..utils.utils import (
    _parse_end_datetime,
    _parse_start_datetime,
)


def _mapping(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    converter = getattr(row, "_asdict", None)
    if callable(converter):
        return dict(converter())
    return {
        name: getattr(row, name)
        for name in dir(row)
        if not name.startswith("_")
        and not callable(getattr(row, name, None))
    }


def _parse_time(
    value: Optional[str],
    default: datetime,
    *,
    end_bound: bool = False,
) -> datetime:
    if not value:
        return default
    parser = _parse_end_datetime if end_bound else _parse_start_datetime
    parsed = parser(str(value))
    if parsed is None:
        raise ValueError(f"Could not parse datetime: {value}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)



def _window(start: Optional[str], end: Optional[str], minutes_back: int) -> Tuple[datetime, datetime]:
    now = datetime.now(timezone.utc)
    to_dt = _parse_time(end, now, end_bound=True)
    if start:
        from_dt = _parse_time(start, to_dt)
    else:
        minutes = int(minutes_back)
        if minutes > MAX_TRADING_MINUTES_BACK:
            raise ValueError(
                f"minutes_back={minutes} exceeds the maximum supported lookback of "
                f"{MAX_TRADING_MINUTES_BACK} minutes (~20 years)."
            )
        try:
            from_dt = to_dt - timedelta(minutes=minutes)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"minutes_back={minutes} exceeds the maximum supported lookback of "
                f"{MAX_TRADING_MINUTES_BACK} minutes (~20 years)."
            ) from exc
    if from_dt >= to_dt:
        raise ValueError("start must be earlier than end")
    return from_dt, to_dt



def _analysis_window_metadata(
    request: Any,
    start: datetime,
    end: datetime,
    *,
    source_override: Optional[str] = None,
) -> Dict[str, Any]:
    explicit_fields = request.model_fields_set
    requested = {
        name: getattr(request, name)
        for name in ("start", "end", "minutes_back")
        if name in explicit_fields
    }
    if source_override is not None:
        source = source_override
    elif request.start is not None and request.end is not None:
        source = "explicit_range"
    elif request.start is not None:
        source = "explicit_start_to_now"
    elif request.end is not None:
        source = "end_anchored_default_lookback"
    elif "minutes_back" in explicit_fields:
        source = "minutes_back"
    else:
        source = "default_lookback"
    out: Dict[str, Any] = {
        "start": format_datetime_utc(start, timespec="auto"),
        "end": format_datetime_utc(end, timespec="auto"),
        "timezone": "UTC",
        "source": source,
        "minutes_back_effective": round(
            (end - start).total_seconds() / 60.0,
            6,
        ),
        "requested": requested,
    }
    if "minutes_back" in explicit_fields:
        out["minutes_back_requested"] = int(request.minutes_back)
    elif request.start is None:
        out["defaulted"] = {"minutes_back": int(request.minutes_back)}
    return out



def _finite(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)



def _linear_quantiles(observed: np.ndarray, probabilities: Sequence[float]) -> List[float]:
    """Interpolate finite samples without subtracting opposite extreme values."""
    ordered = np.sort(observed)
    result = []
    for probability in probabilities:
        position = probability * (len(ordered) - 1)
        left, right = float(ordered[int(position)]), float(ordered[math.ceil(position)])
        weight = position - int(position)
        if left < 0 < right:
            result.append((1 - weight) * left + weight * right)
        elif weight < 0.5:
            result.append(left + weight * (right - left))
        else:
            result.append(right - (1 - weight) * (right - left))
    return result


def _percentiles(values: Iterable[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {key: None for key in ("mean", "median", "p90", "p95", "p99", "max")}
    p90, p95, p99 = _linear_quantiles(arr, (0.90, 0.95, 0.99))
    return {
        "mean": sample_mean(arr),
        "median": sample_median(arr),
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "max": float(np.max(arr)),
    }



def _circular_block_bootstrap_means(
    values: Sequence[float],
    samples: int,
    seed: int = 42,
    *,
    min_block_size: int = 1,
) -> Optional[np.ndarray]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        return None
    rng = np.random.default_rng(seed)
    block = max(int(min_block_size), int(round(math.sqrt(len(arr)))))
    means = []
    for _ in range(int(samples)):
        starts = rng.integers(0, len(arr), size=math.ceil(len(arr) / block))
        draw = np.concatenate([arr[(start + np.arange(block)) % len(arr)] for start in starts])[: len(arr)]
        with np.errstate(over="ignore", invalid="ignore"):
            average = float(np.mean(draw))
        means.append(average if math.isfinite(average) else sample_mean(draw))
    return np.asarray(means, dtype=float)


def _bootstrap_mean_ci(values: Sequence[float], samples: int, seed: int = 42) -> Optional[List[float]]:
    means = _circular_block_bootstrap_means(values, samples, seed)
    if means is None:
        return None
    return _linear_quantiles(means, (0.025, 0.975))


def _log_price_returns(prices: pd.Series) -> pd.Series:
    """Compute adjacent log changes without losing small moves at large levels."""
    observed = observed_real(prices).astype(float)
    return pd.Series(
        paired_returns(observed.to_numpy(), observed.shift().to_numpy(), log=True),
        index=prices.index,
    )


def _log_close_returns(bars: pd.DataFrame, *, name: Optional[str] = None) -> pd.Series:
    """Return close log differences indexed by native bar timestamps."""
    return pd.Series(
        _log_price_returns(bars["close"]).to_numpy(),
        index=bars["time"].to_numpy(),
        name=name,
    )


def _interval_log_returns(bars: pd.DataFrame, *, name: str) -> pd.Series:
    """Identify a return by both bar clocks and exclude known rejected candles."""
    if bars.empty:
        return pd.Series(dtype=float, name=name)
    values = _log_close_returns(bars, name=name)
    times = values.index.to_numpy()
    values = values.iloc[1:].copy()
    values.index = pd.MultiIndex.from_arrays([times[:-1], times[1:]], names=["start", "end"])
    rejected = bars.attrs.get("invalid_candle_epochs", ())
    if rejected:
        # Broker closures are legitimate gaps; a discarded bar between two
        # prices is explicit evidence that this is not a one-bar change.
        counts = np.searchsorted(np.sort(rejected), times)
        values = values[np.diff(counts) == 0]
    return values.dropna()



def _round_execution_stat(value: Any, *, significant_digits: int = 6) -> Any:
    """Remove binary float tails from derived execution statistics."""
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    if numeric == 0.0:
        return numeric
    decimals = significant_digits - int(math.floor(math.log10(abs(numeric)))) - 1
    try:
        return round(numeric, decimals)
    except OverflowError:
        return numeric



def _tick_frame(gateway: Any, symbol: str, start: datetime, end: datetime, max_ticks: int) -> Tuple[pd.DataFrame, bool]:
    return fetch_tick_frame(
        symbol,
        start,
        end,
        max_ticks,
        gateway=gateway,
    )



def _rates(
    gateway: Any,
    symbol: str,
    timeframe: str,
    count: int,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    try:
        return fetch_history_frame(
            symbol,
            timeframe,
            count,
            start=start,
            end=end,
            include_incomplete=False,
            gateway=gateway,
        )
    except ValueError as exc:
        if "No data is available" not in str(exc):
            raise
        return pd.DataFrame()


def _rates_with_warmup(
    gateway: Any,
    symbol: str,
    timeframe: str,
    count: int,
    warmup: int,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Tuple[pd.DataFrame, int]:
    """Load bars to evaluate and up to ``warmup`` bars before them.

    Returns the frame and the position of the first bar to evaluate. A start
    without an end runs to the latest complete bar and ignores ``count``.
    """
    if not start:
        frame = _rates(gateway, symbol, timeframe, count + warmup, end=end)
        return frame, max(0, len(frame) - count)
    frame = _rates(gateway, symbol, timeframe, count, start=start, end=end or format_datetime_utc(datetime.now(timezone.utc)))
    if frame.empty:
        return frame, 0
    first = float(frame["time"].iloc[0])
    earlier = _rates(gateway, symbol, timeframe, warmup, end=format_epoch_utc(first))
    if earlier.empty:
        return frame, 0
    earlier = earlier[earlier["time"] < first]
    joined = pd.concat([earlier, frame], ignore_index=True)
    joined.attrs = dict(frame.attrs)
    return joined, len(earlier)
