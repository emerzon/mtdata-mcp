from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .coercion import finite_real


def observed_real(values: pd.Series) -> pd.Series:
    """Preserve bar alignment without turning flags or complex data into observations."""
    if values.dtype.kind in "iuf":
        return values.where(np.isfinite(values))
    return pd.Series(
        (finite_real(value) for value in values), index=values.index, name=values.name, dtype=float,
    )


def paired_returns(current: np.ndarray, previous: np.ndarray, *, log: bool) -> np.ndarray:
    """Keep aligned returns across nearby, tiny and extreme finite observations."""
    valid = np.isfinite(current) & np.isfinite(previous) & (previous != 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        change = (current - previous) / previous
        if log:
            valid &= (current > 0) & (previous > 0)
            # Logs of nearby prices may round to the same number. Far from
            # zero, use the log difference to avoid overflowing the ratio.
            result = np.where(
                np.abs(change) <= 0.5, np.log1p(change), np.log(current) - np.log(previous),
            )
        else:
            result = np.where(np.isfinite(change), change, current / previous - 1.0)
    return np.where(valid & np.isfinite(result), result, np.nan)


def observed_bar_range(frame: pd.DataFrame) -> pd.Series:
    """Use ordered finite extremes consistent with each available body price."""
    high = observed_real(frame["high"]).astype(float)
    low = observed_real(frame["low"]).astype(float)
    valid = high >= low
    for name in ("open", "close"):
        if name in frame:
            price = observed_real(frame[name])
            valid &= price.isna() | price.between(low, high)
    with np.errstate(over="ignore"):
        width = high - low
    return width.where(valid & np.isfinite(width))


def observed_volume(values: pd.Series) -> pd.Series:
    """Keep genuine zeroes and mask unusable broker sizes without mixing units."""
    numeric = observed_real(values)
    return numeric.where(numeric >= 0)


# MT5 can hold the traded volume of a few old bars only. In 13 of 104 stored series, 1 to 17% of the bars have it, all from
# before 2018 or on a single day, and 0 stands for "unknown" on the others. Within such a stretch, nearly every bar has it.
_BARS_WITH_REAL_VOLUME = 0.95


def _knows_real_volume(frame: pd.DataFrame, traded: pd.Series) -> bool:
    quoted = observed_volume(frame["tick_volume"]) > 0
    return not quoted.any() or (traded[quoted] > 0).mean() >= _BARS_WITH_REAL_VOLUME


def select_bar_volume(
    frame: pd.DataFrame, sources: tuple[str, ...], *, allow_flat_ticks: bool = False,
) -> tuple[str | None, pd.Series | None]:
    """Choose one volume for all bars, never a mixture. Real volume counts only if nearly all quoted bars have it."""
    for source in sources:
        if source not in frame:
            continue
        volumes = observed_volume(frame[source])
        if source == "real_volume" and "tick_volume" in sources and "tick_volume" in frame:
            if not _knows_real_volume(frame, volumes):
                continue
        if (volumes > 0).any() or (allow_flat_ticks and source == "tick_volume" and volumes.notna().any()):
            return source, volumes
    return None, None


def select_ohlcv_volume(frame: pd.DataFrame) -> tuple[str | None, pd.Series | None]:
    """Use traded volume first and ignore synthetic copies of broker tick counts."""
    sources = ("real_volume", "volume", "tick_volume")
    if frame.attrs.get("volume_source") == "tick_volume" and "tick_volume" in frame:
        sources = ("real_volume", "tick_volume")
    return select_bar_volume(frame, sources)


def validate_and_clean_ohlcv_frame(
    df: pd.DataFrame,
    *,
    epoch_col: str = "time",
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop malformed OHLCV rows and return user-facing warnings."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("OHLCV data must be a pandas DataFrame.")

    required_cols = [epoch_col, "open", "high", "low", "close"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"OHLCV data missing required columns: {', '.join(missing)}")

    clean = df.copy()
    warnings: List[str] = []

    numeric_cols = [epoch_col, "open", "high", "low", "close"]
    for col in numeric_cols:
        clean[col] = observed_real(clean[col])

    # Select the broker's last revision before checking its OHLC values.
    # Otherwise a bad correction silently resurrects the superseded candle.
    duplicate_mask = np.isfinite(clean[epoch_col]) & clean.duplicated(subset=[epoch_col], keep="last")
    removed_duplicates = int(duplicate_mask.sum())
    if removed_duplicates:
        clean = clean.loc[~duplicate_mask].copy()
        warnings.append(f"Removed {removed_duplicates} duplicate candle timestamp(s).")

    finite_mask = np.isfinite(clean[numeric_cols].to_numpy(dtype=float)).all(axis=1)
    removed_nonfinite = int((~finite_mask).sum())
    if removed_nonfinite:
        rejected = clean.loc[~finite_mask, epoch_col]
        clean.attrs["invalid_candle_epochs"] = tuple(rejected[np.isfinite(rejected)].astype(float))
        warnings.append(
            f"Removed {removed_nonfinite} candle row(s) with non-finite time/OHLC values."
        )
        clean = clean.loc[finite_mask].copy()

    if clean.empty:
        return clean.reset_index(drop=True), warnings

    range_mask = (
        (clean["low"] <= clean["high"])
        & (clean["open"] >= clean["low"])
        & (clean["open"] <= clean["high"])
        & (clean["close"] >= clean["low"])
        & (clean["close"] <= clean["high"])
    )
    removed_range = int((~range_mask).sum())
    if removed_range:
        clean.attrs["invalid_candle_epochs"] = (
            *clean.attrs.get("invalid_candle_epochs", ()), *clean.loc[~range_mask, epoch_col].astype(float),
        )
        warnings.append(
            f"Removed {removed_range} candle row(s) with inconsistent OHLC ranges."
        )
        clean = clean.loc[range_mask].copy()

    if clean.empty:
        return clean.reset_index(drop=True), warnings

    if not bool(clean[epoch_col].is_monotonic_increasing):
        clean = clean.sort_values(epoch_col, kind="mergesort").reset_index(drop=True)
        warnings.append("Sorted candle rows by timestamp after detecting out-of-order data.")

    return clean.reset_index(drop=True), warnings
