from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def observed_volume(values: pd.Series) -> pd.Series:
    """Keep genuine zeroes and mask unusable broker sizes without mixing units."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(np.isfinite(numeric) & (numeric >= 0))


def select_bar_volume(
    frame: pd.DataFrame, sources: tuple[str, ...], *, allow_flat_ticks: bool = False,
) -> tuple[str | None, pd.Series | None]:
    """Choose one volume series; all-zero real volume is an MT5 placeholder."""
    for source in sources:
        if source not in frame:
            continue
        volumes = observed_volume(frame[source])
        if (volumes > 0).any() or (allow_flat_ticks and source == "tick_volume" and volumes.notna().any()):
            return source, volumes
    return None, None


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
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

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
