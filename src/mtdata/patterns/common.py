import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..shared.symbols import is_probably_crypto_symbol
from ..utils.bar_completion import _is_last_bar_forming
from ..utils.freshness import freshness_hole_explained_by_session
from ..utils.time import bar_close_epoch, coerce_time_epoch_seconds, format_epoch_utc
from ..utils.utils import _utc_epoch_seconds, to_float_np


def compute_atr_sma(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
) -> np.ndarray:
    """SMA of true range over ``period`` (min_periods = max(2, period//2))."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = min(h.size, l.size, c.size)
    if n <= 0:
        return np.asarray([], dtype=float)
    h = h[:n]
    l = l[:n]
    c = c[:n]
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    win = max(2, int(period))
    try:
        return (
            pd.Series(tr)
            .rolling(win, min_periods=max(2, win // 2))
            .mean()
            .to_numpy(dtype=float)
        )
    except (TypeError, ValueError):
        return tr.astype(float)


# Smallest swing, in median ATR(14) of the bars. 3 ATR give 6 to 7 swings per 100 bars and legs of 5 ATR on every
# timeframe from M5 to D1 (second half of 13 markets, chosen on the first half); 1.5 ATR give 22 to 24 wiggles.
DEFAULT_SWING_ATR = 3.0
# In shorter legs the wave rules and Fibonacci ratios would compare single bars.
MIN_LEG_BARS = 5


@dataclass(frozen=True)
class Swing:
    """A turning point of the price."""

    index: int
    kind: Literal["high", "low"]
    price: float
    confirmed_at: Optional[int] = None  # bar that proved the turn; None while the point can still move


def ohlc_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Open, high, low and close of the bars."""
    prices = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("Some bars have no price above zero. Choose a time range without them.")
    open_, high, low, close = prices.T
    return open_, high, low, close


def median_atr_share(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Median ATR(14) of the bars as a share of the price: the unit for swing sizes and distances. 0 with too few
    bars. Measured in price, it would be too small for the latest bars of a market that has doubled."""
    atr = compute_atr_sma(np.log(high), np.log(low), np.log(close), 14)
    atr = atr[np.isfinite(atr)]
    return float(np.median(atr)) if atr.size else 0.0


def find_swings(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, min_move: float
) -> List[Swing]:
    """Turning points with a move of at least ``min_move``, a share of the price, on both sides. Highs and lows
    follow each other in turn.

    A bar counts as two prices, its low first if it closed up, else its high first. The last swing is the
    extreme of the leg that is still running, so nothing has confirmed it yet.
    """
    if not min_move > 0:
        return []
    rising = close >= open_
    path = np.empty(2 * close.size)
    path[0::2] = np.where(rising, low, high)
    path[1::2] = np.where(rising, high, low)
    logs = np.log(path)
    found = sorted(
        [(int(at), "high") for at in find_peaks(logs, prominence=min_move)[0]]
        + [(int(at), "low") for at in find_peaks(-logs, prominence=min_move)[0]]
    )
    # Two highs or two lows in a row are the same price twice: keep the first.
    turns = [turn for before, turn in zip([(0, "")] + found, found) if turn[1] != before[1]]
    if not turns:
        return []

    swings: List[Swing] = []
    for (at, kind), (until, _) in zip(turns, turns[1:] + [(path.size - 1, "")]):
        away = np.abs(logs[at : until + 1] - logs[at])
        confirmed = at + int(np.argmax(away >= min_move))
        swings.append(Swing(at // 2, kind, float(path[at]), confirmed // 2))
    at, kind = turns[-1]
    rest = path[at:]
    at += int(np.argmin(rest) if kind == "high" else np.argmax(rest))
    swings.append(Swing(at // 2, "low" if kind == "high" else "high", float(path[at])))
    return swings


def swing_runs(swings: Sequence[Swing], count: int) -> Iterator[Tuple[Swing, ...]]:
    """Every ``count`` swings in a row whose legs last at least ``MIN_LEG_BARS`` bars."""
    for first in range(len(swings) - count + 1):
        run = tuple(swings[first : first + count])
        if all(b.index - a.index >= MIN_LEG_BARS for a, b in zip(run, run[1:])):
            yield run


def fallback_local_extrema(
    src: np.ndarray,
    min_dist: int,
    order: int,
    *,
    prefer_high: bool,
) -> np.ndarray:
    """Find local extrema with a sliding window when primary peak detection undershoots.

    Plateau runs are collapsed to their midpoint so flat tops/bottoms yield a
    single representative index. Candidates closer than ``min_dist`` keep the
    more extreme value.
    """
    values = np.asarray(src, dtype=float)
    n = int(values.size)
    if n < (2 * order + 1):
        return np.asarray([], dtype=int)
    candidates: List[int] = []
    for idx in range(order, n - order):
        center = float(values[idx])
        if not np.isfinite(center):
            continue
        window = values[idx - order : idx + order + 1]
        if not np.all(np.isfinite(window)):
            continue
        plateau_tol = max(1e-12, abs(center) * 1e-12)
        plateau_left = idx
        while (
            plateau_left > 0
            and np.isfinite(values[plateau_left - 1])
            and np.isclose(
                values[plateau_left - 1],
                center,
                rtol=0.0,
                atol=plateau_tol,
            )
        ):
            plateau_left -= 1
        plateau_right = idx
        while (
            plateau_right < (n - 1)
            and np.isfinite(values[plateau_right + 1])
            and np.isclose(
                values[plateau_right + 1],
                center,
                rtol=0.0,
                atol=plateau_tol,
            )
        ):
            plateau_right += 1
        if plateau_left != plateau_right:
            if int((plateau_left + plateau_right) // 2) != int(idx):
                continue
        if prefer_high:
            if center < float(np.max(window)):
                continue
        elif center > float(np.min(window)):
            continue
        candidates.append(int(idx))
    if not candidates:
        return np.asarray([], dtype=int)
    reduced: List[int] = []
    for idx in candidates:
        if not reduced or (idx - reduced[-1]) >= int(min_dist):
            reduced.append(int(idx))
            continue
        prev_idx = int(reduced[-1])
        prev_val = float(values[prev_idx])
        curr_val = float(values[idx])
        better = idx if (curr_val > prev_val if prefer_high else curr_val < prev_val) else prev_idx
        reduced[-1] = int(better)
    return np.asarray(reduced, dtype=int)


def repair_ohlc_extremes(
    close: np.ndarray,
    high: Optional[np.ndarray],
    low: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Substitute the close for individually unusable high/low bars.

    Returns ``(high, low, repaired_high_bars, repaired_low_bars)``.

    Repairing per bar matters for two reasons. Discarding the whole array on a
    single bad bar erases every wick, and it also leaves the surviving side
    paired with closes, so true range becomes ``close - low`` (or ``high -
    close``) — an asymmetric quantity belonging to no real bar. Because
    :func:`compute_pivot_thresholds` derives one ATR-adaptive prominence and
    spacing for peaks *and* troughs, that mis-sized range corrupts the side
    whose data was intact.
    """
    x = np.asarray(close, dtype=float)
    finite_close = np.isfinite(x)

    def _repair(values: Optional[np.ndarray], *, is_high: bool) -> Tuple[np.ndarray, int]:
        if values is None:
            return x.copy(), 0
        arr = np.asarray(values, dtype=float)
        if arr.size != x.size:
            # A length mismatch cannot be repaired bar by bar.
            return x.copy(), int(x.size)
        arr = arr.copy()
        bad = ~np.isfinite(arr)
        with np.errstate(invalid="ignore"):
            violates = (arr < x) if is_high else (arr > x)
        bad |= finite_close & violates
        # Never substitute a non-finite close for an existing value.
        bad &= finite_close
        count = int(np.count_nonzero(bad))
        if count:
            arr[bad] = x[bad]
        return arr, count

    hi, repaired_high = _repair(high, is_high=True)
    lo, repaired_low = _repair(low, is_high=False)
    return hi, lo, repaired_high, repaired_low


def compute_pivot_thresholds(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    cfg: Any,
) -> Tuple[float, int]:
    """ATR-adaptive prominence/distance for pivot extraction.

    ``cfg`` is the config of the classic detector.
    """
    x = np.asarray(close, dtype=float)
    finite = x[np.isfinite(x)]
    base = float(np.median(finite)) if finite.size else 0.0
    if not np.isfinite(base) or abs(base) <= 1e-12:
        base = float(np.mean(finite)) if finite.size else 1.0
    prom_abs = abs(base) * (float(getattr(cfg, "min_prominence_pct", 0.5)) / 100.0)
    min_dist = max(2, int(getattr(cfg, "min_distance", 5)))

    use_prom = bool(getattr(cfg, "pivot_use_atr_adaptive_prominence", False))
    use_dist = bool(getattr(cfg, "pivot_use_atr_adaptive_distance", False))
    if use_prom or use_dist:
        atr = compute_atr_sma(high, low, x, int(getattr(cfg, "pivot_atr_period", 14)))
        finite_atr = atr[np.isfinite(atr) & (atr > 0.0)]
        if finite_atr.size > 0:
            atr_med = float(np.median(finite_atr))
            if use_prom:
                prom_abs = max(
                    prom_abs,
                    float(getattr(cfg, "pivot_atr_prominence_mult", 1.0)) * atr_med,
                )
            if use_dist and abs(base) > 1e-12:
                atr_pct = abs(atr_med / base) * 100.0
                dist_mult = float(getattr(cfg, "pivot_atr_distance_mult", 0.0))
                scale = 1.0 + max(0.0, dist_mult) * atr_pct
                max_scale = float(max(1.0, getattr(cfg, "pivot_max_distance_scale", 3.0)))
                scale = min(max_scale, max(1.0, scale))
                base_dist = float(getattr(cfg, "min_distance", 5))
                min_dist = max(2, int(round(base_dist * scale)))
    return float(max(1e-12, prom_abs)), int(min_dist)


def detect_pivots(
    close: np.ndarray,
    cfg: Any,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return peak and trough indices using close or optional high/low arrays."""
    x = np.asarray(close, dtype=float)
    if x.size < max(5, int(getattr(cfg, "min_distance", 5)) * 3):
        return np.asarray([], dtype=int), np.asarray([], dtype=int)

    hi, lo, _, _ = repair_ohlc_extremes(x, high, low)

    prom_abs, min_dist = compute_pivot_thresholds(x, hi, lo, cfg)
    src_hi = hi if bool(getattr(cfg, "pivot_use_hl", True)) else x
    src_lo = lo if bool(getattr(cfg, "pivot_use_hl", True)) else x
    try:
        peaks, _ = find_peaks(src_hi, prominence=prom_abs, distance=min_dist)
        troughs, _ = find_peaks(-src_lo, prominence=prom_abs, distance=min_dist)
    except ValueError:
        return np.asarray([], dtype=int), np.asarray([], dtype=int)

    if bool(getattr(cfg, "pivot_enable_fallback", True)):
        min_peaks = int(max(0, getattr(cfg, "pivot_fallback_min_peaks", 2)))
        min_troughs = int(max(0, getattr(cfg, "pivot_fallback_min_troughs", 2)))
        order = max(1, int(getattr(cfg, "pivot_fallback_order", 2)))
        if int(peaks.size) < min_peaks:
            peaks = fallback_local_extrema(src_hi, min_dist, order, prefer_high=True)
        if int(troughs.size) < min_troughs:
            troughs = fallback_local_extrema(src_lo, min_dist, order, prefer_high=False)
    return peaks.astype(int), troughs.astype(int)


def _coerce_pattern_time_epoch(values: Any, expected_size: int) -> np.ndarray:
    """Convert a time column to UTC epoch seconds."""
    times = np.asarray(coerce_time_epoch_seconds(values), dtype=float)
    if times.size == 0:
        return times
    finite = times[np.isfinite(times)]
    if finite.size == 0:
        return times if times.size == expected_size else np.asarray([], dtype=float)
    return times


def prepare_ohlc_pattern_inputs(
    df: pd.DataFrame,
    *,
    max_bars: int,
    min_input_bars: int,
) -> Optional[Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Slice history and extract close/high/low/time arrays for the classic detector."""
    if not isinstance(df, pd.DataFrame) or "close" not in df.columns:
        return None
    # Slicing produces a copy, so degradation recorded on ``df`` below would not
    # reach the caller's frame. Keep the original to write to as well.
    source_df = df
    if len(df) > int(max_bars):
        df = df.iloc[-int(max_bars) :].copy()

    close = to_float_np(df["close"])
    used_close_for_high = "high" not in df.columns
    used_close_for_low = "low" not in df.columns
    high = to_float_np(df["high"]) if not used_close_for_high else close
    low = to_float_np(df["low"]) if not used_close_for_low else close
    if high.size != close.size:
        used_close_for_high = True
        high = close
    if low.size != close.size:
        used_close_for_low = True
        low = close

    high, low, repaired_high_bars, repaired_low_bars = repair_ohlc_extremes(
        close, high, low
    )
    if used_close_for_high or used_close_for_low:
        logging.getLogger(__name__).warning(
            "Classic pattern detection falling back to close for missing/mismatched "
            "high/low columns (high_fallback=%s, low_fallback=%s); pivot geometry "
            "will be less reliable than true OHLC.",
            used_close_for_high,
            used_close_for_low,
        )
    # A logger call cannot reach the tool response. Record the degradation on the
    # frame so the API layer can disclose that pivots came from close-only or
    # partially repaired geometry.
    ohlc_fallback = {
        "used_close_for_high": bool(used_close_for_high),
        "used_close_for_low": bool(used_close_for_low),
        "repaired_high_bars": int(repaired_high_bars),
        "repaired_low_bars": int(repaired_low_bars),
        "total_bars": int(close.size),
        "analyzed_bars": int(close.size),
        "input_bars": int(len(source_df)),
    }
    df.attrs["pattern_ohlc_fallback"] = ohlc_fallback
    if source_df is not df:
        source_df.attrs["pattern_ohlc_fallback"] = ohlc_fallback

    n = int(close.size)
    if n < int(min_input_bars):
        return None

    times = np.asarray([], dtype=float)
    if "time" in df.columns:
        epochs = _coerce_pattern_time_epoch(df["time"], n)
        if epochs.size == n and np.isfinite(epochs).any():
            times = epochs

    return df, times, close, high, low, n


@dataclass
class PatternResultBase:
    confidence: float
    start_index: int
    end_index: int
    start_time: Optional[float]
    end_time: Optional[float]

    @staticmethod
    def resolve_time(times: Any, index: int) -> Optional[float]:
        try:
            idx = int(index)
        except (TypeError, ValueError):
            return None
        if idx < 0:
            return None
        try:
            arr = np.asarray(times, dtype=float)
        except (TypeError, ValueError):
            return None
        if arr.ndim == 0 or arr.size <= idx:
            return None
        value = float(arr[idx])
        return value if np.isfinite(value) else None


def interval_overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Return the inclusive overlap ratio between two index intervals."""
    lo = max(int(a_start), int(b_start))
    hi = min(int(a_end), int(b_end))
    inter = max(0, hi - lo + 1)
    union = max(int(a_end), int(b_end)) - min(int(a_start), int(b_start)) + 1
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def interval_containment_ratio(
    a_start: int, a_end: int, b_start: int, b_end: int
) -> float:
    """Return how much of the shorter interval lies inside the longer one.

    Complements :func:`interval_overlap_ratio`, which is an
    intersection-over-union and therefore scores a short interval nested inside
    a long one very low even though they describe the same region.
    """
    lo = max(int(a_start), int(b_start))
    hi = min(int(a_end), int(b_end))
    inter = max(0, hi - lo + 1)
    shorter = min(
        int(a_end) - int(a_start) + 1,
        int(b_end) - int(b_start) + 1,
    )
    if shorter <= 0:
        return 0.0
    return float(inter) / float(shorter)


def _crosses_weekend(start_epoch: float, end_epoch: float) -> bool:
    try:
        start_dt = datetime.fromtimestamp(float(start_epoch), tz=timezone.utc)
        end_dt = datetime.fromtimestamp(float(end_epoch), tz=timezone.utc)
    except Exception:
        return False
    if end_dt <= start_dt:
        return False
    current = start_dt
    while current <= end_dt:
        if current.weekday() >= 5:
            return True
        current = (current + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
    return end_dt.weekday() >= 5


def _holes(times: np.ndarray, seconds: float, symbol: Optional[str]) -> List[Tuple[int, float, float]]:
    """Pauses in which the market was probably open: length in bars, with any closed hours in them, start and end.

    No hole are: a weekend; a closing time that the session calendar knows; the daily break of up to 2.5 hours
    around 22:00 UTC; a pause that starts at the same time of day at least three times and is not much longer
    than usual; on daily bars up to two missing days (holidays). Crypto trades on weekends and holidays.
    """
    gaps = np.diff(times)
    pauses = np.flatnonzero(gaps > 1.5 * seconds)
    time_of_day = times[pauses] % 86400
    crypto = is_probably_crypto_symbol(symbol)
    holes = []
    for pause, start_of_day in zip(pauses, time_of_day):
        gap, start, end = float(gaps[pause]), float(times[pause]), float(times[pause + 1])
        missing = round(gap / seconds) - 1
        if seconds < 86400:
            around_rollover = (start + seconds) % 86400 >= 20 * 3600 or end % 86400 <= 2 * 3600
            alike = gaps[pauses[time_of_day == start_of_day]]
            usual = (gap <= 2.5 * 3600 and around_rollover) or (
                alike.size >= 3 and gap <= 1.5 * float(np.median(alike))
            )
        else:
            usual = seconds == 86400 and not crypto and missing <= 2
        weekend = not crypto and gap <= (3.2 if seconds < 86400 else 4.2) * 86400 and _crosses_weekend(start, end)
        if not (
            usual
            or weekend
            # Of an hour the helper forgives 15 minutes, for brokers that open a little later than the exchange
            or freshness_hole_explained_by_session(
                symbol, last_completed_epoch=start + seconds, cutoff_epoch=end, bar_seconds=max(seconds, 3600.0)
            )
        ):
            holes.append((missing, start + seconds, end))
    return holes


def data_quality_warnings(  # noqa: C901
    df: Any,
    *,
    symbol: Optional[str] = None,
    timeframe_seconds: Optional[float] = None,
) -> list[str]:
    warnings: list[str] = []
    if not isinstance(df, pd.DataFrame) or len(df) < 3:
        return warnings

    missing_extremes = [name for name in ("high", "low") if name not in df.columns]
    if missing_extremes:
        warnings.append(
            "Data quality warning: missing "
            f"{'/'.join(missing_extremes)} column(s); pivots and pattern "
            "geometry fall back to close-only values, which detects different "
            "patterns than true intrabar extremes."
        )
    elif "close" in df.columns:
        try:
            extremes = df[["high", "low", "close"]].apply(
                pd.to_numeric, errors="coerce"
            )
        except Exception:
            extremes = None
        if extremes is not None and len(extremes) > 0:
            close_vals = extremes["close"].to_numpy(dtype=float)
            finite_close = np.isfinite(close_vals)
            unusable = 0
            for name, is_high in (("high", True), ("low", False)):
                values = extremes[name].to_numpy(dtype=float)
                bad = ~np.isfinite(values)
                with np.errstate(invalid="ignore"):
                    violates = (
                        values < close_vals if is_high else values > close_vals
                    )
                unusable += int(np.count_nonzero(bad | (finite_close & violates)))
            if unusable > 0:
                warnings.append(
                    "Data quality warning: "
                    f"{unusable} high/low value(s) were non-finite or violated "
                    "candle geometry and were replaced with the bar close; "
                    "pivot placement near those bars is less reliable."
                )

    close_col = "close" if "close" in df.columns else ("Close" if "Close" in df.columns else None)
    if close_col is not None:
        try:
            close = pd.to_numeric(df[close_col], errors="coerce").to_numpy(dtype=float, copy=False)
        except Exception:
            close = np.asarray([], dtype=float)
        close = close[np.isfinite(close)]
        if close.size >= 3:
            steps = np.abs(np.diff(close))
            if steps.size > 0:
                zero_share = float(np.mean(steps <= 1e-12))
                if zero_share >= 0.6:
                    warnings.append("Data quality warning: repeated close prices dominate the sample.")
                elif float(np.nanmax(steps)) <= 1e-12:
                    warnings.append("Data quality warning: close prices are nearly flat across the sample.")

    if timeframe_seconds is not None and float(timeframe_seconds) > 0:
        time_col = "time" if "time" in df.columns else ("Time" if "Time" in df.columns else None)
        if time_col is not None:
            try:
                times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float, copy=False)
            except Exception:
                times = np.asarray([], dtype=float)
            holes = _holes(times[np.isfinite(times)], float(timeframe_seconds), symbol)
            # A single missing bar in a hundred changes no pattern
            if sum(bars for bars, *_ in holes) > 0.01 * len(df):
                start, end = (format_epoch_utc(epoch, timespec="minutes") for epoch in max(holes)[1:])
                elsewhere = f" and in {len(holes) - 1} other place(s)" if len(holes) > 1 else ""
                warnings.append(
                    f"Data quality warning: bars are missing from {start} to {end}{elsewhere}. "
                    "Patterns across a hole are unreliable."
                )

    volume_col = None
    volume_series: Optional[np.ndarray] = None
    fallback_volume_col = None
    fallback_volume_series: Optional[np.ndarray] = None
    for candidate in ("real_volume", "volume", "tick_volume", "Volume"):
        if candidate in df.columns:
            try:
                candidate_volume = pd.to_numeric(
                    df[candidate], errors="coerce"
                ).to_numpy(dtype=float, copy=False)
            except Exception:
                candidate_volume = np.asarray([], dtype=float)
            candidate_volume = candidate_volume[np.isfinite(candidate_volume)]
            if candidate_volume.size < 5:
                continue
            if fallback_volume_series is None:
                fallback_volume_col = candidate
                fallback_volume_series = candidate_volume
            if np.any(candidate_volume > 0):
                volume_col = candidate
                volume_series = candidate_volume
                break
    if volume_series is None:
        volume_col = fallback_volume_col
        volume_series = fallback_volume_series
    if volume_col is not None and volume_series is not None:
        if volume_series.size >= 5:
            zero_share = float(np.mean(volume_series <= 0))
            if zero_share >= 0.6:
                if is_probably_crypto_symbol(symbol):
                    warnings.append(
                        "Data quality warning: zero-volume bars dominate the sample "
                        "(common for crypto low-volume periods)."
                    )
                else:
                    warnings.append("Data quality warning: zero-volume bars dominate the sample.")

    return warnings


def should_drop_last_live_bar(
    df: pd.DataFrame,
    timeframe: str,
    *,
    now_utc: Optional[datetime] = None,
    current_time_epoch: Optional[float] = None,
) -> bool:
    """Return True when the last bar is still forming or cannot be validated."""
    epoch = current_time_epoch
    if epoch is None and now_utc is not None:
        epoch = now_utc.timestamp()
    return _is_last_bar_forming(df, timeframe, current_time_epoch=epoch)


def closed_bar_cutoff_epoch(
    end_dt: Optional[datetime],
    now_utc: datetime,
) -> Optional[float]:
    """Return min(parsed end, now) as UTC epoch, or None when no end was given."""
    if end_dt is None:
        return None
    return min(float(_utc_epoch_seconds(end_dt)), float(now_utc.timestamp()))


def keep_bars_closed_at_or_before(
    df: pd.DataFrame,
    timeframe: str,
    cutoff_epoch: float,
) -> pd.DataFrame:
    """Keep bars whose close is knowable at *cutoff_epoch*."""
    if df.empty or "time" not in df.columns:
        return df
    return df.loc[
        df["time"].map(
            lambda value: bar_close_epoch(value, timeframe) <= cutoff_epoch
        )
    ].copy()
