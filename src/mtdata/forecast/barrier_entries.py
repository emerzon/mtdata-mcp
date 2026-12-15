"""Research entries, kept separate from live reference prices."""

from typing import Any

import numpy as np

from .requests import BarrierEntry


def assumed_quotes(entry: dict[str, Any], direction: str) -> tuple[float, float]:
    order = BarrierEntry.model_validate(entry)
    if order.type != "hypothetical" and order.type.startswith("buy") != (direction == "long"):
        raise ValueError("Pending order side disagrees with direction.")
    exit_price = order.price + (-order.spread if direction == "long" else order.spread)
    if exit_price <= 0:
        raise ValueError("Spread exceeds assumed entry.")
    return order.price, exit_price


def pending_paths(
    paths: np.ndarray, order: BarrierEntry, *, bid: float, calibration_anchor: float, horizon: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Check entry-side closes; rebase subsequent returns at the specified fill.

    A trigger consumes the entire observation interval. In particular its high,
    low and return are never reused to decide the first exit after a fill.
    """
    buy = order.type.startswith("buy")
    up = order.type in {"sell_limit", "buy_stop"}
    side = 1 if up else -1
    quote = bid + (order.spread if buy else 0.0)
    if side * (order.price - quote) <= 0:
        raise ValueError("Pending entry must be beyond the starting entry-side quote.")
    cancel = order.invalidation_price
    if cancel is not None and side * (cancel - quote) >= 0:
        raise ValueError("Invalidation must lie on the opposite side of the starting quote.")
    expiry = order.expiry_bars
    quotes = paths[:, :expiry] * (bid / calibration_anchor) + (order.spread if buy else 0.0)
    hits = side * (quotes - order.price) >= 0
    cancellations = side * (quotes - cancel) <= 0 if cancel is not None else np.zeros_like(hits)
    first = np.where(hits.any(axis=1), hits.argmax(axis=1), expiry)
    invalid = np.where(cancellations.any(axis=1), cancellations.argmax(axis=1), expiry)
    filled = np.flatnonzero(first < invalid)
    indices = first[filled, None]
    future = paths[filled[:, None], indices + np.arange(1, horizon + 1)]
    after_fill = future / paths[filled[:, None], indices] * calibration_anchor
    return after_fill, {
        "entry_detection": "bar_close", "entry_quote": quote,
        "entry_quote_side": "ask" if buy else "bid",
        "paths_requested": len(paths), "paths_filled": len(filled),
        "prob_fill": len(filled) / len(paths), "prob_cancelled": float((invalid < first).mean()),
        "prob_expired": float(((first == expiry) & (invalid == expiry)).mean()),
        "median_fill_bars": float(np.median(indices + 1)) if len(filled) else None,
    }


def entry_report(stats: dict[str, Any], outcome: dict[str, Any] | None) -> dict[str, Any]:
    keys = ("prob_tp_first", "prob_sl_first", "prob_no_hit", "prob_unresolved")
    return {
        **stats, "analysis_mode": "pending_entry", "tradable": False, "no_action": True,
        "trade_gate_passed": False, "usable_for_live_trading": False,
        "conditional_on_fill": {k: outcome[k] for k in keys} if outcome else None,
        "unconditional": {
            "prob_fill_and_" + k[5:]: stats["prob_fill"] * outcome[k] if outcome else 0.0
            for k in keys
        } if outcome or not stats["paths_filled"] else None,
    }
