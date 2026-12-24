from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from numbers import Real
from typing import Any, Dict, Literal, Optional

import numpy as np

from .coercion import exact_integer
from .freshness import (
    QUOTE_LIVE_SECONDS,
    QUOTE_ORDER_MAX_AGE_SECONDS,
    QUOTE_STALE_SECONDS,
    forex_closure_window,
)
from .market_metadata import (
    TICK_FUTURE_TOLERANCE_SECONDS,
    build_tick_freshness_context,
)
from .tick_flags import bid_ask_flags

QUOTE_EXECUTION_READINESS_BASIS = (
    "quote_age_market_session_and_positive_spread"
)
QUOTE_EXECUTION_SOURCE_AGREEMENT_BASIS = (
    "quote_age_market_session_spread_and_source_agreement"
)
MAX_BROKER_TICK_CLOCK_RECONCILIATION_SECONDS = 30.0


def tick_clock_reference(
    epoch: Optional[float],
    *,
    wall_clock_epoch: float,
) -> Dict[str, Any]:
    """Choose the clock used for a synchronously acquired trading tick.

    A modest positive lead is normally workstation clock lag, not a forecast
    from the broker. Reconcile that bounded case to the acquired broker tick;
    larger leads remain invalid and continue to fail closed.
    """
    wall_epoch = float(wall_clock_epoch)
    out: Dict[str, Any] = {
        "reference_epoch": wall_epoch,
        "clock_reference": "wall_clock",
        "clock_reconciled": False,
    }
    if epoch is None:
        return out
    lead_seconds = float(epoch - wall_epoch)
    if (
        lead_seconds >= float(TICK_FUTURE_TOLERANCE_SECONDS)
        and lead_seconds
        <= float(MAX_BROKER_TICK_CLOCK_RECONCILIATION_SECONDS)
    ):
        out.update(
            {
                "reference_epoch": epoch,
                "clock_reference": "broker_tick_at_acquisition",
                "clock_reconciled": True,
                "local_clock_lag_seconds": round(lead_seconds, 3),
                "clock_reconciliation_limit_seconds": int(
                    MAX_BROKER_TICK_CLOCK_RECONCILIATION_SECONDS
                ),
            }
        )
    return out


def quote_age_warning(age: Optional[float], *, symbol: str) -> Optional[str]:
    """Say how old a quote is, for actions that its age must not stop, such as a close."""
    if age is None:
        return f"The last quote of {symbol} has no time, so its age is unknown."
    if age <= QUOTE_LIVE_SECONDS:
        return None
    return f"The last quote of {symbol} is {age:.0f} s old. The broker fills at its own current price."


def tick_age_error(
    age: Optional[float], *, symbol: str, threshold: float = QUOTE_ORDER_MAX_AGE_SECONDS
) -> Optional[Dict[str, Any]]:
    """Refuse a quote that is too old for an order. See ``quote_age_warning`` for closes."""
    if age is None:
        return {
            "error": f"Tick for {symbol} has no usable timestamp; freshness cannot be verified.",
            "tick_age_status": "unknown",
            "tick_max_age_seconds": threshold,
        }
    if age < -float(TICK_FUTURE_TOLERANCE_SECONDS):
        future_skew = -age
        return {
            "error": (
                f"Tick for {symbol} is {future_skew:.1f}s ahead of the wall clock "
                "and is not safe for live trading."
            ),
            "tick_age_status": "future",
            "timestamp_in_future": True,
            "timestamp_skew_seconds": round(future_skew, 2),
            "tick_max_age_seconds": threshold,
        }
    if age <= threshold:
        return None
    return {
        "error": f"Tick for {symbol} is stale ({age:.1f}s old, threshold {threshold:.0f}s).",
        "tick_age_seconds": round(age, 2),
        "tick_max_age_seconds": threshold,
    }


def _source_conflict(cached: Any, stream: Any, epoch: float, source: str, point: Optional[float]) -> Dict[str, Any]:
    """Describe two different quotes with the same time, and tell whether the difference matters.

    It does if a side differs by 6 points and 0.6 spreads, or the middle by 10 points and 1 spread.
    """
    pairs = [_quote_pair(tick) for tick in (cached, stream)]
    material = None in (*pairs[0], *pairs[1])
    if not material:
        (cached_bid, cached_ask), (stream_bid, stream_ask) = pairs
        spread = min(abs(ask - bid) for bid, ask in pairs)
        sides = max(abs(cached_bid - stream_bid), abs(cached_ask - stream_ask))
        middle = abs(cached_bid + cached_ask - stream_bid - stream_ask) / 2
        step = point or 0.0
        material = sides >= max(6 * step, 0.6 * spread) or middle >= max(10 * step, spread)
    return {
        "reason": "equal_timestamp_bid_ask_disagreement",
        "time_epoch": epoch,
        "selected_source": source,
        "material": material,
        **{name: dict(zip(("bid", "ask"), pair)) for name, pair in zip(("symbol_info_tick", "stream_tick"), pairs)},
    }


def enforce_quote_execution_readiness(
    context: Dict[str, Any],
    *,
    bid: Any,
    ask: Any,
    quote_source_conflict: Any = None,
) -> Dict[str, Any]:
    """Apply the canonical executable-quote gate to a freshness context.

    Tick freshness alone only establishes that a quote is current and the
    market session is active. Live execution additionally requires a positive
    two-sided spread. Small same-timestamp book disagreements are disclosed
    but do not by themselves mark a two-sided quote unusable.
    """
    spread = compute_spread_metrics(bid, ask)
    spread_quality = str(spread["spread_quality"])
    source_conflict = isinstance(quote_source_conflict, dict)
    material_conflict = source_conflict and quote_source_conflict.get("material") is not False
    context["spread_valid"] = bool(spread["spread_valid"])
    context["spread_quality"] = spread_quality
    spread_is_executable = spread["spread_valid"] is True and not material_conflict
    freshness_available = "usable_for_live_trading" in context
    if not spread_is_executable:
        context["usable_for_live_trading"] = False
    elif freshness_available:
        context["usable_for_live_trading"] = (
            context.get("usable_for_live_trading") is True
        )
    if "usable_for_live_trading" in context:
        context["usable_for_live_trading_basis"] = (
            QUOTE_EXECUTION_SOURCE_AGREEMENT_BASIS
            if material_conflict
            else QUOTE_EXECUTION_READINESS_BASIS
        )

    warnings: list[str] = []
    if context.get("send_path_tick_fresh") is False:
        context["usable_for_live_trading"] = False
        context["usable_for_live_trading_basis"] = "submission_tick_freshness_required"
        if not (context.get("data_stale") is True and context.get("warning")):
            warnings.append(str(context.get("send_path_freshness_error") or "Submission tick freshness cannot be verified."))
    if spread_quality == "locked":
        warnings.append(
            "Locked quote (bid equals ask) is not usable for live trading."
        )
    elif spread_quality != "two_sided":
        warnings.append("Quote is not a valid positive two-sided market.")
    if source_conflict:
        warnings.append(
            "Cached and streamed quotes disagree at the same timestamp; "
            "review quote_source_conflict before trading."
        )
    if warnings:
        existing = str(context.get("warning") or "").strip()
        context["warning"] = " ".join(
            part for part in (existing, *warnings) if part
        )
    return context


def tick_value(tick: Any, field: str) -> Any:
    if isinstance(tick, dict):
        return tick.get(field)
    try:
        value = tick[field]
        if type(value).__module__ != "unittest.mock":
            return value
    except Exception:
        pass
    return getattr(tick, field, None)


def parse_book_level(level: Any) -> Optional[tuple[int, float, float, float]]:
    """Read a populated MT5 book row, including fractional BookInfo sizes."""
    real = tick_value(level, "volume_real")
    if real is None:
        real = tick_value(level, "volume_dbl")
    fields = (tick_value(level, "price"), tick_value(level, "volume"), real)
    if any(isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)) for value in fields):
        return None
    try:
        kind = exact_integer(tick_value(level, "type"))
        price, volume, volume_real = map(float, fields)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, (price, volume, volume_real))):
        return None
    if min(volume, volume_real) < 0 or max(volume, volume_real) == 0:
        return None
    # Market orders may carry a zero price; resting orders need a price.
    if price < 0 or (price == 0 and kind not in (3, 4)):
        return None
    return kind, price, volume, volume_real


def positive_quote_value(value: Any) -> Optional[float]:
    """Read a positive broker observation without treating flags or placeholders as prices."""
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def tick_epoch(tick: Any) -> Optional[float]:
    """Read a positive MT5 timestamp representable as a UTC datetime."""
    time_msc = positive_quote_value(tick_value(tick, "time_msc"))
    if time_msc is not None and 1 <= time_msc < 253_402_300_800_000:
        return time_msc / 1000.0
    seconds = positive_quote_value(tick_value(tick, "time"))
    return seconds if seconds is not None and seconds < 253_402_300_800 else None


def canonical_quote_midpoint(bid: Any, ask: Any) -> Optional[float]:
    """Return the exact decimal midpoint represented by broker quote strings.

    Converting each quote through ``str`` first removes binary-float addition
    artifacts while retaining legitimate half-tick precision.
    """
    try:
        bid_decimal = Decimal(str(bid))
        ask_decimal = Decimal(str(ask))
        midpoint = (bid_decimal + ask_decimal) / Decimal(2)
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not midpoint.is_finite() or midpoint <= 0:
        return None
    return float(midpoint)


def canonical_quote_spread(bid: Any, ask: Any) -> Optional[float]:
    """Return ask minus bid without leaking binary subtraction artifacts."""
    try:
        spread = Decimal(str(ask)) - Decimal(str(bid))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return float(spread) if spread.is_finite() else None


def quote_spread_bps(bid: Any, ask: Any) -> Optional[float]:
    """Return two-sided quoted spread in basis points, or None if invalid."""
    bid_value = positive_quote_value(bid)
    ask_value = positive_quote_value(ask)
    if bid_value is None or ask_value is None or ask_value <= bid_value:
        return None
    mid = bid_value + (ask_value - bid_value) / 2
    return round((ask_value - bid_value) / mid * 10_000.0, 4)


def compute_spread_metrics(
    bid: Any,
    ask: Any,
    *,
    point: Any = None,
    points_per_pip: Any = None,
    tick_size: Any = None,
    tick_value_money: Any = None,
    account_currency: Optional[str] = None,
) -> Dict[str, Any]:
    """Return unrounded spread measurements and a canonical quote-quality label."""

    bid_value = positive_quote_value(bid)
    ask_value = positive_quote_value(ask)
    if bid_value is None or ask_value is None:
        quality = "one_sided"
    elif ask_value < bid_value:
        quality = "inverted"
    elif ask_value == bid_value:
        quality = "locked"
    else:
        quality = "two_sided"

    out: Dict[str, Any] = {
        "mid": None,
        "spread": None,
        "spread_points": None,
        "spread_pips": None,
        "spread_pct": None,
        "spread_cost_per_lot": None,
        "spread_valid": quality == "two_sided",
        "spread_quality": quality,
        "pricing_basis": "quote_only",
    }
    if quality not in {"two_sided", "locked"}:
        return out

    spread = canonical_quote_spread(bid_value, ask_value)
    mid = canonical_quote_midpoint(bid_value, ask_value)
    if spread is None or mid is None:
        return out
    point_value = positive_quote_value(point)
    pip_points = positive_quote_value(points_per_pip)
    tick_size_value = positive_quote_value(tick_size)
    tick_money_value = positive_quote_value(tick_value_money)
    spread_points = spread / point_value if point_value is not None else None
    spread_pips = (
        spread_points / pip_points
        if spread_points is not None and pip_points is not None
        else None
    )
    spread_cost = (
        (spread / tick_size_value) * tick_money_value
        if tick_size_value is not None
        and tick_money_value is not None
        and account_currency
        else None
    )
    out.update(
        {
            "mid": mid,
            "spread": spread,
            "spread_points": spread_points,
            "spread_pips": spread_pips,
            "spread_pct": (spread / mid) * 100.0,
            "spread_cost_per_lot": spread_cost,
            "pricing_basis": (
                "per_1_lot_estimate" if spread_cost is not None else "quote_only"
            ),
        }
    )
    return out


def _stream_columns(rows: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the times, bids and asks of ticks as arrays. MT5 sends columns, made-up gateways send rows."""
    if getattr(getattr(rows, "dtype", None), "names", None):
        times = np.where(rows["time_msc"] > 0, rows["time_msc"] / 1000.0, rows["time"])
        return times, rows["bid"], rows["ask"]
    table = np.array([(tick_epoch(row), *_quote_pair(row)) for row in rows], dtype=float).reshape(-1, 3)
    return table[:, 0], table[:, 1], table[:, 2]


def _latest_stream_ticks(
    gateway: Any,
    symbol: str,
    *,
    now_epoch: float,
    since_epoch: Optional[float] = None,
) -> tuple[Any, Any]:
    """Return the newest tick and the newest one with a bid and an ask, of the last 15 minutes or since a time."""
    end = datetime.fromtimestamp(now_epoch, tz=timezone.utc) + timedelta(seconds=5)
    start = end - timedelta(minutes=15, seconds=5)
    # Probe recent trading first. A frozen weekend market only needs a
    # separate narrow window around Friday's close.
    closure = forex_closure_window(datetime.fromtimestamp(now_epoch, tz=timezone.utc))
    first = max(start, datetime.fromtimestamp(int(since_epoch or 0), tz=timezone.utc))
    try:
        rows = gateway.copy_ticks_range(symbol, first, end, gateway.COPY_TICKS_ALL)
        times, bids, asks = _stream_columns(rows if rows is not None else ())
    except Exception:
        return None, None
    end_epoch = min(end.timestamp(), now_epoch + TICK_FUTURE_TOLERANCE_SECONDS)
    recent = (times >= first.timestamp()) & (times <= end_epoch)

    def _newest(mask: np.ndarray) -> Any:
        found = np.flatnonzero(mask)
        return rows[int(found[times[found] == times[found].max()][-1])] if len(found) else None

    if not recent.any() and closure is not None and closure[0] < start:
        closed_at = closure[0].timestamp()
        if (since_epoch or 0.0) <= closed_at:
            return _latest_stream_ticks(gateway, symbol, now_epoch=closed_at, since_epoch=since_epoch)
    return _newest(recent), _newest(recent & (bids > 0) & (asks > bids) & np.isfinite(asks))


def _quote_pair(tick: Any) -> tuple[Optional[float], Optional[float]]:
    return positive_quote_value(tick_value(tick, "bid")), positive_quote_value(tick_value(tick, "ask"))


def _quote_pair_quality(tick: Any) -> str:
    bid, ask = _quote_pair(tick)
    if bid is None or ask is None:
        return "one_sided"
    if ask < bid:
        return "inverted"
    if ask == bid:
        return "locked"
    return "two_sided"


def _quote_pair_quality_rank(tick: Any) -> int:
    return {"inverted": 0, "one_sided": 1, "locked": 2, "two_sided": 3}[
        _quote_pair_quality(tick)
    ]


def _symbol_point(gateway: Any, symbol: str) -> Optional[float]:
    try:
        info = gateway.symbol_info(symbol)
        point = getattr(info, "point", None)
        value = float(point) if isinstance(point, (Real, str)) else None
    except (AttributeError, TypeError, ValueError):
        return None
    return value if value is not None and math.isfinite(value) and value > 0.0 else None


def _is_one_sided_quote_update(gateway: Any, tick: Any) -> bool:
    try:
        raw_flags = tick_value(tick, "flags")
        flags = int(raw_flags) if isinstance(raw_flags, (Real, str)) else 0
    except (TypeError, ValueError):
        return False
    bid_flag, ask_flag = bid_ask_flags(gateway)
    return bool(flags & bid_flag) != bool(flags & ask_flag)


def _quote_pairs_agree(
    left: Any,
    right: Any,
    *,
    point: Optional[float],
) -> bool:
    left_pair = _quote_pair(left)
    right_pair = _quote_pair(right)
    if left_pair == right_pair:
        return True
    if point is None or any(value is None for value in (*left_pair, *right_pair)):
        return False
    return all(
        abs(float(left_value) - float(right_value)) < point
        for left_value, right_value in zip(left_pair, right_pair, strict=True)
    )


def _unchanged_quote_side_agrees(
    gateway: Any, cached: Any, stream: Any, *, point: Optional[float]
) -> bool:
    """Check the unflagged side of an already validated one-sided update."""
    bid_flag, _ = bid_ask_flags(gateway)
    side = 1 if int(tick_value(stream, "flags")) & bid_flag else 0
    cached_value = _quote_pair(cached)[side]
    stream_value = _quote_pair(stream)[side]
    if cached_value is None or stream_value is None:
        return False
    return cached_value == stream_value or (
        point is not None and abs(cached_value - stream_value) < point
    )


def resolve_quote_tick(
    gateway: Any,
    symbol: str,
    tick: Any = None,
    *,
    now_epoch: float,
    stale_after_seconds: int = QUOTE_STALE_SECONDS,
    refresh_policy: Literal["always", "if_needed"] = "always",
) -> tuple[Any, Dict[str, Any]]:
    """Reconcile MT5's cached symbol tick with its authoritative tick stream."""
    if refresh_policy not in {"always", "if_needed"}:
        raise ValueError("refresh_policy must be 'always' or 'if_needed'.")
    if tick is not None:
        raw_tick = tick
    else:
        try:
            raw_tick = gateway.symbol_info_tick(symbol)
        except Exception:
            raw_tick = None
    raw_epoch = tick_epoch(raw_tick)
    clock = tick_clock_reference(raw_epoch, wall_clock_epoch=now_epoch)
    send_error = tick_age_error(
        float(clock["reference_epoch"]) - raw_epoch
        if raw_epoch is not None
        else None,
        symbol=symbol,
    )
    raw_freshness = build_tick_freshness_context(
        symbol,
        tick_epoch=raw_epoch,
        now_epoch=now_epoch,
        item="tick",
        stale_after_seconds=stale_after_seconds,
    )
    raw_live_ready = raw_freshness.get("usable_for_live_trading") is True
    if (
        refresh_policy == "if_needed"
        and send_error is None
        and raw_freshness.get("freshness_state") == "live"
        and _quote_pair_quality(raw_tick) == "two_sided"
    ):
        return raw_tick, {
            "quote_source": "mt5.symbol_info_tick",
            "quote_refresh_attempted": False,
            "send_path_tick_fresh": True,
            "quote_source_state": "current",
        }

    # Whatever the clock says, the stream must reach the cached quote. Otherwise an older tick would win.
    # Ticks from before a complete cached quote cannot be better: busy symbols have 50,000 of them in 15 minutes.
    latest_stream_tick, two_sided_stream_tick = _latest_stream_ticks(
        gateway,
        symbol,
        now_epoch=max(now_epoch, raw_epoch or 0.0),
        since_epoch=raw_epoch if _quote_pair_quality(raw_tick) == "two_sided" else None,
    )
    stream_tick = latest_stream_tick
    used_recent_two_sided_stream = False
    if (
        latest_stream_tick is not None
        and _quote_pair_quality(latest_stream_tick) != "two_sided"
        and two_sided_stream_tick is not None
    ):
        two_sided_epoch = tick_epoch(two_sided_stream_tick)
        two_sided_freshness = build_tick_freshness_context(
            symbol,
            tick_epoch=two_sided_epoch,
            now_epoch=now_epoch,
            item="tick",
            stale_after_seconds=stale_after_seconds,
        )
        if two_sided_freshness.get("usable_for_live_trading") is True:
            stream_tick = two_sided_stream_tick
            used_recent_two_sided_stream = True
    stream_epoch = tick_epoch(stream_tick)
    metadata: Dict[str, Any] = {
        "quote_source": "mt5.symbol_info_tick",
        "quote_refresh_attempted": True,
    }

    metadata["send_path_tick_fresh"] = send_error is None
    if send_error:
        metadata["send_path_freshness_error"] = send_error["error"]
        metadata["send_path_tick_source"] = "mt5.symbol_info_tick"

    if used_recent_two_sided_stream:
        latest_stream_epoch = tick_epoch(latest_stream_tick)
        metadata["raw_last_stream_event"] = {
            "time_epoch": latest_stream_epoch,
            "bid": _quote_pair(latest_stream_tick)[0],
            "ask": _quote_pair(latest_stream_tick)[1],
            "spread_quality": _quote_pair_quality(latest_stream_tick),
            "one_sided_update": _is_one_sided_quote_update(
                gateway,
                latest_stream_tick,
            ),
        }

    if stream_tick is None or stream_epoch is None:
        metadata["quote_source_state"] = (
            "current" if raw_live_ready else "unverified_stale"
        )
        return raw_tick, metadata

    stream_freshness = build_tick_freshness_context(
        symbol,
        tick_epoch=stream_epoch,
        now_epoch=now_epoch,
        item="tick",
        stale_after_seconds=stale_after_seconds,
    )
    stream_live_ready = stream_freshness.get("usable_for_live_trading") is True
    # Adjacent MT5 milliseconds are distinct observations. A one-millisecond
    # tolerance can select an older quote and report a fictitious conflict.
    same_epoch = raw_epoch == stream_epoch
    newer_stream = raw_epoch is not None and stream_epoch > raw_epoch
    pairs_differ = _quote_pair(raw_tick) != _quote_pair(stream_tick)
    point = _symbol_point(gateway, symbol)
    one_sided_stream_update = _is_one_sided_quote_update(gateway, stream_tick)
    equal_timestamp_one_sided_update = (
        same_epoch
        and one_sided_stream_update
        and _unchanged_quote_side_agrees(gateway, raw_tick, stream_tick, point=point)
    )
    within_point = same_epoch and _quote_pairs_agree(
        raw_tick,
        stream_tick,
        point=point,
    )
    benign_reconciliation = pairs_differ and (
        equal_timestamp_one_sided_update or within_point
    )
    quote_conflict = same_epoch and pairs_differ and not benign_reconciliation
    raw_rank = _quote_pair_quality_rank(raw_tick)
    stream_rank = _quote_pair_quality_rank(stream_tick)
    stream_execution_ready = stream_live_ready and stream_rank == 3
    use_stream_for_conflict = quote_conflict and stream_rank >= raw_rank
    reject_lower_quality_stream = (
        raw_tick is not None
        and newer_stream
        and raw_live_ready
        and raw_rank > stream_rank
    )
    use_stream = (
        raw_tick is None
        or use_stream_for_conflict
        or (newer_stream and not reject_lower_quality_stream)
        # Only a missing side is worth going back to an older tick.
        or (raw_rank < 3 and stream_execution_ready)
    )
    if not use_stream:
        metadata["quote_source_state"] = (
            "reconciled_equal_timestamp_conflict"
            if quote_conflict
            else "reconciled_lower_quality_stream_update"
            if reject_lower_quality_stream
            else "reconciled_one_sided_update"
            if one_sided_stream_update and pairs_differ
            else "reconciled_within_point"
            if within_point and pairs_differ
            else ("current" if raw_live_ready else "unverified_stale")
        )
        metadata["stream_tick_time_epoch"] = stream_epoch
        if quote_conflict:
            metadata["quote_source_conflict"] = _source_conflict(
                raw_tick, stream_tick, stream_epoch, "mt5.symbol_info_tick", point,
            )
        return raw_tick, metadata

    metadata.update(
        {
            "quote_source": "mt5.copy_ticks_range",
            "quote_source_state": (
                "reconciled_equal_timestamp_conflict"
                if quote_conflict
                else "reconciled_recent_two_sided_stream"
                if used_recent_two_sided_stream
                else "reconciled_stream_quality"
                if raw_epoch is not None and not newer_stream
                else "refreshed_from_tick_stream"
            ),
            "symbol_info_tick_time_epoch": raw_epoch,
            "stream_tick_time_epoch": stream_epoch,
        }
    )
    if quote_conflict:
        metadata["quote_source_conflict"] = _source_conflict(
            raw_tick, stream_tick, stream_epoch, "mt5.copy_ticks_range", point,
        )
    return stream_tick, metadata
