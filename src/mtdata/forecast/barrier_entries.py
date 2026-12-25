"""Research entries, kept separate from live reference prices."""

from typing import Any

import numpy as np

from .requests import BarrierEntry


def assumed_quotes(entry: dict[str, Any], direction: str) -> tuple[float, float]:
    order = BarrierEntry.model_validate(entry)
    if order.type != "hypothetical" and order.type.startswith("buy") != (direction == "long"):
        raise ValueError("Pending order side disagrees with direction.")
    spread = order.spread or 0.0
    exit_price = order.price + (-spread if direction == "long" else spread)
    if exit_price <= 0:
        raise ValueError("Spread exceeds assumed entry.")
    return order.price, exit_price


def pending_paths(
    closes: np.ndarray, order: BarrierEntry, *, bid: float, horizon: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Follow a waiting order and restart every path at its fill.

    ``closes`` are relative to the current ``bid``. Returns the closes after the fill relative
    to the one that filled the order, the bars they belong to, and how often the order fills.
    A trigger consumes the entire observation interval. In particular its high,
    low and return are never reused to decide the first exit after a fill.
    """
    buy = order.type.startswith("buy")
    up = order.type in {"sell_limit", "buy_stop"}
    side = 1 if up else -1
    spread = (order.spread or 0.0) if buy else 0.0
    quote = bid + spread
    if side * (order.price - quote) <= 0:
        raise ValueError("Pending entry must be beyond the starting entry-side quote.")
    cancel = order.invalidation_price
    if cancel is not None and side * (cancel - quote) >= 0:
        raise ValueError("Invalidation must lie on the opposite side of the starting quote.")
    expiry = order.expiry_bars
    quotes = closes[:, :expiry] * bid + spread
    hits = side * (quotes - order.price) >= 0
    cancellations = side * (quotes - cancel) <= 0 if cancel is not None else np.zeros_like(hits)
    first = np.where(hits.any(axis=1), hits.argmax(axis=1), expiry)
    invalid = np.where(cancellations.any(axis=1), cancellations.argmax(axis=1), expiry)
    filled = np.flatnonzero(first < invalid)
    at_fill = first[filled, None]
    bars = at_fill + np.arange(1, horizon + 1)
    after_fill = closes[filled[:, None], bars] / closes[filled[:, None], at_fill]
    return after_fill, bars, {
        "entry_detection": "bar_close", "entry_quote": quote,
        "entry_quote_side": "ask" if buy else "bid",
        "paths_requested": len(closes), "paths_filled": len(filled),
        "prob_fill": len(filled) / len(closes), "prob_cancelled": float((invalid < first).mean()),
        "prob_expired": float(((first == expiry) & (invalid == expiry)).mean()),
        "median_fill_bars": float(np.median(at_fill + 1)) if len(filled) else None,
    }


def entry_report(fills: dict[str, Any], outcome: dict[str, Any] | None) -> dict[str, Any]:
    """How often the order fills. Odds elsewhere in the answer only count the fills; ``unconditional`` counts all."""
    odds = ("tp_first", "sl_first", "no_hit")
    report = {**fills, "conditioning_note": "Odds and results only count orders that fill. Holding starts one bar later."}
    if outcome:
        report["unconditional"] = {f"prob_fill_and_{name}": fills["prob_fill"] * outcome[f"prob_{name}"] for name in odds}
    return report
