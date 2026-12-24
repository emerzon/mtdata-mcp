"""Volume by price: the most traded price and the range that holds most of the volume."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .coercion import finite_real
from .ohlcv import select_bar_volume
from .tick_flags import mt5_trade_event_mask

VolumeProfilePriceSourceLiteral = Literal["mid", "last", "bid", "ask"]
VolumeProfileVolumeSourceLiteral = Literal[
    "auto",
    "real_volume",
    "tick_volume",
    "volume_real",
    "volume",
    "tick_count",
]
MAX_PROFILE_BUCKETS = 2_000
_DEFAULT_BUCKETS = 100
_LEVEL_TYPES = {"POC": "volume_poc", "VAH": "volume_value_area_high", "VAL": "volume_value_area_low"}

Observations = Tuple[np.ndarray, np.ndarray, str]


def usable_ticks(ticks: pd.DataFrame, price_source: str) -> pd.DataFrame:
    """Ticks that have the price. ``mid`` needs a bid and an ask, which may be equal."""
    if price_source == "mid":
        quoted = ticks[(ticks["bid"] > 0) & (ticks["ask"] >= ticks["bid"])]
        return quoted.assign(mid=(quoted["bid"] + quoted["ask"]) / 2)
    prices = ticks[price_source]
    return ticks[np.isfinite(prices) & (prices > 0)]


def tick_observations(ticks: pd.DataFrame, price_source: str, volume_source: str) -> Observations:
    """Price and weight of each tick, and what the weights count.

    A tick has a traded volume only if it reports a trade. If none does, every tick counts once.
    """
    prices = ticks[price_source].to_numpy(dtype=float)
    traded = (ticks["flags"].to_numpy(dtype=np.int64) & mt5_trade_event_mask()) != 0
    for name in ("volume_real", "volume"):
        volumes = ticks[name].to_numpy(dtype=float)
        counted = traded & (volumes > 0)
        if volume_source in ("auto", name) and counted.any():
            return prices[counted], volumes[counted], name
    if volume_source in ("auto", "tick_count"):
        return prices, np.ones(len(prices)), "tick_count"
    return prices[:0], prices[:0], volume_source


def bar_observations(bars: pd.DataFrame, volume_source: str) -> Observations:
    """Low, close and high of each bar with a third of its volume each, and what the volume counts."""
    prices = bars[["low", "close", "high"]].to_numpy(dtype=float)
    sources = tuple(name for name in ("real_volume", "tick_volume") if volume_source in ("auto", name))
    name, chosen = select_bar_volume(bars, sources)
    if name is None:
        return prices[:0].ravel(), prices[:0].ravel(), volume_source
    volumes = chosen.to_numpy(dtype=float)
    counted = volumes > 0
    return prices[counted].ravel(), np.repeat(volumes[counted] / 3, 3), name


def _bucket_width(
    low: Decimal, high: Decimal, *, point: Optional[float], bucket_size: Optional[float],
    bucket_points: Optional[float], bucket_count: int,
) -> Decimal:
    if bucket_size is not None:
        return Decimal(str(bucket_size))
    if point is None:
        # Without a point size, any width does. Equal prices need one, too.
        return (high - low) / bucket_count or max(high * Decimal("1e-6"), Decimal(math.ulp(float(high))))
    if bucket_points is not None:
        return Decimal(str(point)) * Decimal(str(bucket_points))
    return Decimal(str(point)) * max(1, math.ceil((high - low) / (Decimal(str(point)) * bucket_count)))


def _bucket_numbers(prices: np.ndarray, width: Decimal, point: Optional[float]) -> np.ndarray:
    """Number of the bucket that holds each price, counted from zero in steps of ``width``.

    Quotes lie on whole points, and the middle of bid and ask on half points. Counting these is
    exact, while dividing binary fractions is not: 0.3 // 0.1 is 2.
    """
    per_bucket = float(width) * 2 / point if point else 0.0
    if 0.5 < per_bucket < 2**53 and abs(per_bucket - round(per_bucket)) < 1e-6:
        half_points = prices * 2 / point
        whole = np.rint(half_points)
        if np.allclose(half_points, whole, rtol=0, atol=1e-3):
            return whole.astype(np.int64) // round(per_bucket)
    distinct, at = np.unique(prices, return_inverse=True)
    return np.array([int(Decimal(str(price)) // width) for price in distinct.tolist()], dtype=np.int64)[at]


def compute_volume_profile(
    prices: np.ndarray,
    volumes: np.ndarray,
    *,
    point: Optional[float] = None,
    bucket_size: Optional[float] = None,
    bucket_points: Optional[float] = None,
    bucket_count: Optional[int] = None,
    max_buckets: int = 120,
    value_area_fraction: float = 0.70,
) -> Dict[str, Any]:
    """Point of control, value area and volume per price bucket. Prices are not rounded.

    The value area grows from the fullest bucket to the fuller neighbour until it holds the fraction.
    """
    low, high = (Decimal(str(float(price))) for price in (prices.min(), prices.max()))
    wanted = width = _bucket_width(
        low, high, point=point, bucket_size=bucket_size, bucket_points=bucket_points,
        bucket_count=min(bucket_count or _DEFAULT_BUCKETS, max_buckets),
    )
    if float(width) < math.ulp(float(high)):
        raise ValueError(f"A bucket of {float(width):g} is too narrow for prices around {float(high):g}.")
    while (count := int(high // width) - int(low // width) + 1) > max_buckets:
        width *= math.ceil(Decimal(count) / max_buckets)

    numbers = _bucket_numbers(prices, width, point)
    first = int(numbers.min())
    # Sums of thirds differ in the last digits, but equal buckets shall count as equal.
    held = np.array([float(f"{volume:.12g}") for volume in np.bincount(numbers - first, weights=volumes)])
    total = float(held.sum())

    def edge(bucket: int) -> float:
        return float((first + bucket) * width)

    def middle(bucket: int) -> float:
        return float((first + bucket) * width + width / 2)

    average = float(np.average(prices, weights=volumes))
    fullest = np.flatnonzero(held == held.max()).tolist()
    poc = min(fullest, key=lambda bucket: abs(middle(bucket) - average))
    left = right = poc
    inside = held[poc]
    while inside < value_area_fraction * total * (1 - 1e-12) and (left > 0 or right < len(held) - 1):
        below = held[left - 1] if left > 0 else -1
        above = held[right + 1] if right < len(held) - 1 else -1
        if below >= above:
            left -= 1
            inside += below
        if above >= below:
            right += 1
            inside += above
    return {
        "poc": middle(poc),
        "vah": edge(right + 1),
        "val": edge(left),
        "bucket_size": float(width),
        "wanted_bucket_size": float(wanted),
        "total_volume": total,
        "poc_volume_share": held[poc] / total,
        "value_area_volume_share": inside / total,
        "buckets": [
            {
                "price_low": edge(bucket),
                "price_high": edge(bucket + 1),
                "volume": held[bucket],
                "volume_share": held[bucket] / total,
            }
            for bucket in np.flatnonzero(held).tolist()
        ],
    }


def profile_level_rows(profile: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The point of control and the edges of the value area as rows."""
    return [
        {"level": name, "type": kind, "price": profile[name.lower()]}
        for name, kind in _LEVEL_TYPES.items()
        if profile.get(name.lower()) is not None
    ]


def annotate_level_confluence(
    rows: Sequence[Dict[str, Any]],
    levels: Sequence[Dict[str, Any]],
    *,
    tolerance_points: Optional[float],
    price_point: Optional[float],
    price_key: str = "level_price",
) -> List[Dict[str, Any]]:
    tolerance_price = _resolve_tolerance_price(tolerance_points, price_point)
    level_candidates = [
        level
        for level in levels
        if isinstance(level, dict) and finite_real(level.get("price")) is not None
    ]
    out: List[Dict[str, Any]] = []
    for row in rows:
        enriched = dict(row)
        row_price = finite_real(enriched.get(price_key))
        if row_price is None:
            row_price = finite_real(enriched.get("price"))
        nearest = _nearest_profile_level(row_price, level_candidates, price_point)
        if nearest is not None:
            if tolerance_price is not None:
                nearest["within_tolerance"] = bool(nearest["distance_price"] <= tolerance_price)
                nearest["tolerance_price"] = tolerance_price
                nearest["tolerance_points"] = float(tolerance_points or 0.0)
            enriched["volume_profile_confluence"] = nearest
        out.append(enriched)
    return out


def _positive(value: Any) -> Optional[float]:
    number = finite_real(value)
    return number if number is not None and number > 0 else None


def _resolve_tolerance_price(
    tolerance_points: Optional[float],
    price_point: Optional[float],
) -> Optional[float]:
    points = finite_real(tolerance_points)
    point = _positive(price_point)
    if points is None or points < 0 or point is None:
        return None
    width = float(Decimal(str(points)) * Decimal(str(point)))
    return width if math.isfinite(width) and (width > 0 or points == 0) else None


def _nearest_profile_level(
    row_price: Optional[float],
    levels: Sequence[Dict[str, Any]],
    price_point: Optional[float],
) -> Optional[Dict[str, Any]]:
    if row_price is None or not levels:
        return None
    reference = Decimal(str(row_price))

    def distance(level: Dict[str, Any]) -> Decimal:
        return abs(Decimal(str(float(level["price"]))) - reference)

    nearest = min(levels, key=distance)
    distance_price = float(distance(nearest))
    point = _positive(price_point)
    out = {
        "level": nearest.get("level"),
        "type": nearest.get("type"),
        "price": nearest.get("price"),
        "distance_price": distance_price,
    }
    if point is not None:
        out["distance_points"] = round(float(distance_price / point), 10)
    return out
