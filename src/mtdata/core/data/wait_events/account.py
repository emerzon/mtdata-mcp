"""Order, position, and history matching for wait events."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

from mtdata.core.data.wait_events.ticks import (
    _datetime_epoch_millis,
    _finite_number,
    _first_int,
    _format_utc_iso,
    _normalize_optional_utc_datetime,
    _normalize_utc_datetime,
    _require_gateway_rows,
    _row_float,
    _row_int,
    _row_value,
)
from mtdata.shared.market_units import snap_to_increment
from mtdata.utils.coercion import exact_integer
from mtdata.utils.mt5 import _to_server_query_dt

_ACCOUNT_HISTORY_SEED_LOOKBACK_SECONDS = 5.0

_ORDER_STATE_EVENT_TYPES = {"order_created", "pending_near_fill"}

_POSITION_STATE_EVENT_TYPES = {"position_opened", "position_closed", "stop_threat"}

_HISTORY_DEAL_EVENT_TYPES = {"order_filled", "position_opened", "position_closed", "tp_hit", "sl_hit"}

_HISTORY_ORDER_EVENT_TYPES = {"order_cancelled"}

def _build_account_history_state(
    *,
    gateway: Any,
    needs_history_deals: bool,
    needs_history_orders: bool,
    started_at_utc: datetime,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {}
    if needs_history_deals:
        seeded = _seed_account_history_state(
            fetch_impl=gateway.history_deals_get,
            started_at_utc=started_at_utc,
            row_kind="deal",
            label="deal history",
        )
        if isinstance(seeded, dict) and "error" in seeded:
            return seeded
        state["history_deals"] = seeded
    if needs_history_orders:
        seeded = _seed_account_history_state(
            fetch_impl=gateway.history_orders_get,
            started_at_utc=started_at_utc,
            row_kind="order",
            label="order history",
        )
        if isinstance(seeded, dict) and "error" in seeded:
            return seeded
        state["history_orders"] = seeded
    return state

def _seed_account_history_state(
    *,
    fetch_impl: Any,
    started_at_utc: datetime,
    row_kind: str,
    label: str,
) -> Dict[str, Any]:
    seed_from_utc = started_at_utc - timedelta(seconds=_ACCOUNT_HISTORY_SEED_LOOKBACK_SECONDS)
    try:
        rows = _require_gateway_rows(fetch_impl(
            _to_server_query_dt(seed_from_utc),
            _to_server_query_dt(started_at_utc),
        ))
    except Exception as exc:
        return {"error": f"Failed to fetch {label}: {exc}"}
    seen_keys: set[tuple[Any, ...]] = set()
    watermark: Optional[tuple[Any, ...]] = None
    for row in rows:
        when, _ = _row_event_clock(row)
        if when is not None and when > started_at_utc:
            continue
        row_key = _account_history_row_key(row, row_kind=row_kind)
        if row_key is not None:
            seen_keys.add(row_key)
        row_watermark = _account_history_row_watermark(row, row_kind=row_kind)
        if row_watermark is not None and (watermark is None or row_watermark > watermark):
            watermark = row_watermark
    return {
        "seen_keys": seen_keys,
        "watermark": watermark,
        "cursor_from_utc": _normalize_utc_datetime(started_at_utc),
    }

def _seed_account_history_keys(
    *,
    fetch_impl: Any,
    started_at_utc: datetime,
    row_kind: str,
    label: str,
) -> set[tuple[Any, ...]] | Dict[str, Any]:
    seeded = _seed_account_history_state(
        fetch_impl=fetch_impl,
        started_at_utc=started_at_utc,
        row_kind=row_kind,
        label=label,
    )
    if isinstance(seeded, dict) and "error" in seeded:
        return seeded
    return set(seeded.get("seen_keys", set()))

def _collect_new_account_history_rows(
    *,
    fetch_impl: Any,
    started_at_utc: datetime,
    observed_at_utc: datetime,
    state: Dict[str, Any],
    row_kind: str,
    label: str,
    require_timestamp: bool = False,
) -> List[Any] | Dict[str, Any]:
    cursor_from_utc = _normalize_optional_utc_datetime(state.get("cursor_from_utc")) or _normalize_utc_datetime(
        started_at_utc
    )
    fetch_from_utc = _account_history_poll_from_utc(cursor_from_utc)
    observed_at_utc = _normalize_utc_datetime(observed_at_utc)
    try:
        rows = _require_gateway_rows(
            fetch_impl(
                _to_server_query_dt(fetch_from_utc),
                _to_server_query_dt(observed_at_utc),
            )
        )
    except Exception as exc:
        return {"error": f"Failed to fetch {label}: {exc}"}

    seen_keys = state.setdefault("seen_keys", set())
    # Compare coarse rows with the startup snapshot, not the order in which
    # the broker happened to deliver other rows from this poll.
    startup_watermark = state.get("watermark")
    started_at_utc = _normalize_utc_datetime(started_at_utc)
    fresh_rows: List[Any] = []
    for row in rows:
        when, precise = _row_event_clock(row)
        if when is None:
            # Legacy gateways may omit clocks altogether. An explicitly bad
            # clock or an unprovable candle cutoff is never a match.
            if require_timestamp or _row_has_time_fields(row) or _row_int(row, "ticket") is None:
                continue
        elif when > observed_at_utc or when < fetch_from_utc:
            continue
        elif when < started_at_utc:
            if precise or when < started_at_utc.replace(microsecond=0):
                continue
            if startup_watermark is not None:
                mark = _account_history_row_watermark(row, row_kind=row_kind)
                if mark is None or mark <= startup_watermark:
                    continue
        row_key = _account_history_row_key(row, row_kind=row_kind)
        if row_key is None or row_key in seen_keys:
            continue
        seen_keys.add(row_key)
        fresh_rows.append(row)
    fresh_rows.sort(key=lambda row: _account_history_row_watermark(row, row_kind=row_kind))
    state["cursor_from_utc"] = observed_at_utc
    return fresh_rows

def _update_order_filled_snapshot_state(
    *,
    snapshot: Dict[str, Any],
    history_state: Dict[str, Any],
    gateway: Any,
) -> None:
    deals_state = history_state.setdefault("history_deals", {})
    filled_volume_by_order_ticket = deals_state.setdefault(
        "filled_volume_by_order_ticket",
        {},
    )
    target_volume_by_order_ticket = deals_state.setdefault(
        "target_volume_by_order_ticket",
        {},
    )
    last_row_by_order_ticket = deals_state.setdefault(
        "last_row_by_order_ticket",
        {},
    )
    volume_step_by_symbol: Dict[str, Optional[float]] = {}
    if not deals_state.get("baseline_orders_seeded"):
        baseline_orders = snapshot.get("baseline", {}).get("orders", [])
        _remember_order_fill_targets(
            target_volume_by_order_ticket, baseline_orders,
            filled_volume_by_order_ticket=filled_volume_by_order_ticket,
        )
        # The history cursor starts at the wait, possibly midway through an
        # order. Credit only the executed quantity visible at that instant.
        for row in baseline_orders:
            ticket = _account_order_ticket(row)
            initial = _row_float(row, "volume_initial")
            remaining = _row_float(row, "volume_current")
            if ticket is not None and initial is not None and remaining is not None and 0 < remaining < initial:
                filled_volume_by_order_ticket[ticket] = initial - remaining
        deals_state["baseline_orders_seeded"] = True
    _remember_order_fill_targets(
        target_volume_by_order_ticket,
        snapshot.get("orders", []),
        filled_volume_by_order_ticket=filled_volume_by_order_ticket,
    )
    for row in snapshot.get("history_deals", []):
        if not _is_deal_entry_in(row, gateway=gateway):
            continue
        order_ticket = _account_order_ticket(row)
        if order_ticket is None:
            continue
        fill_volume = _order_fill_volume(row)
        if fill_volume is None:
            continue
        last_row_by_order_ticket[order_ticket] = row
        filled_volume_by_order_ticket[order_ticket] = _accumulate_filled_volume(
            filled_volume_by_order_ticket.get(order_ticket),
            fill_volume,
            volume_step=_deal_volume_step(
                row,
                gateway=gateway,
                cache=volume_step_by_symbol,
            ),
        )
    _remember_order_fill_targets(
        target_volume_by_order_ticket,
        snapshot.get("orders", []),
        filled_volume_by_order_ticket=filled_volume_by_order_ticket,
    )
    _remember_order_fill_targets(
        target_volume_by_order_ticket,
        snapshot.get("history_orders", []),
        filled_volume_by_order_ticket=filled_volume_by_order_ticket,
    )
    snapshot["order_filled_state"] = {
        "filled_volume_by_order_ticket": filled_volume_by_order_ticket,
        "target_volume_by_order_ticket": target_volume_by_order_ticket,
        "last_row_by_order_ticket": last_row_by_order_ticket,
    }

def _accumulate_filled_volume(
    current_volume: Any,
    fill_volume: float,
    *,
    volume_step: Optional[float],
) -> float:
    current = _finite_number(current_volume) or 0.0
    total = math.fsum((current, float(fill_volume)))
    if volume_step is not None and volume_step > 0.0:
        snapped = snap_to_increment(total, volume_step)
        if snapped is not None:
            return snapped
    return total

def _deal_volume_step(
    row: Any,
    *,
    gateway: Any,
    cache: Dict[str, Optional[float]],
) -> Optional[float]:
    symbol_value = _row_value(row, "symbol")
    if symbol_value is None:
        return None
    symbol = str(symbol_value).strip()
    if not symbol:
        return None
    if symbol in cache:
        return cache[symbol]

    step: Optional[float] = None
    symbol_info = getattr(gateway, "symbol_info", None)
    if callable(symbol_info):
        try:
            info = symbol_info(symbol)
        except Exception:
            info = None
        candidate = _finite_number(_row_value(info, "volume_step"))
        if candidate is not None and candidate > 0.0:
            step = candidate
    cache[symbol] = step
    return step

def _remember_order_fill_targets(
    target_volume_by_order_ticket: Dict[int, float],
    rows: List[Any],
    *,
    filled_volume_by_order_ticket: Dict[int, float],
) -> None:
    for row in rows:
        order_ticket = _account_order_ticket(row)
        if order_ticket is None:
            continue
        target_volume = _order_target_volume(
            row,
            filled_volume=_finite_number(filled_volume_by_order_ticket.get(order_ticket)) or 0.0,
        )
        if target_volume is None or target_volume <= 0.0:
            continue
        existing_volume = _finite_number(target_volume_by_order_ticket.get(order_ticket))
        if existing_volume is None or target_volume > existing_volume:
            target_volume_by_order_ticket[order_ticket] = target_volume

def _evaluate_order_created_event(
    spec: Dict[str, Any], snapshot: Dict[str, Any], *, gateway: Any, cutoff_utc: Optional[datetime],
) -> Optional[Dict[str, Any]]:
    baseline = {_row_int(row, "ticket") for row in snapshot.get("baseline", {}).get("orders", [])}
    start = snapshot.get("started_at_utc")
    end = cutoff_utc or snapshot.get("observed_at_utc")
    for source in ("history_orders", "orders"):
        for row in snapshot.get(source, []):
            if _row_int(row, "ticket") in baseline:
                continue
            # A prior order can enter history because it just filled or was
            # cancelled. Its completion clock cannot prove a new placement.
            when, precise = _row_event_clock(row, creation=True)
            if when is None:
                if source == "history_orders" or cutoff_utc is not None:
                    continue
            else:
                if start is not None and when < (start if precise else start.replace(microsecond=0)):
                    continue
                if end is not None and when > end:
                    continue
            if _matches_account_filters(row, spec, gateway=gateway):
                return _format_account_match("order_created", row, gateway=gateway)
    return None


def _evaluate_order_filled_event(
    spec: Dict[str, Any],
    snapshot: Dict[str, Any],
    *,
    gateway: Any,
) -> Optional[Dict[str, Any]]:
    fill_state = snapshot.get("order_filled_state") or {}
    filled_volume_by_order_ticket = fill_state.get("filled_volume_by_order_ticket") or {}
    target_volume_by_order_ticket = fill_state.get("target_volume_by_order_ticket") or {}
    last_row_by_order_ticket = fill_state.get("last_row_by_order_ticket") or {}
    candidate_order_tickets: List[int] = []
    seen_tickets: set[int] = set()
    for row in snapshot.get("history_deals", []):
        if not _is_deal_entry_in(row, gateway=gateway) or _order_fill_volume(row) is None:
            continue
        if not _matches_account_filters(row, spec, gateway=gateway):
            continue
        order_ticket = _account_order_ticket(row)
        # If MT5 does not expose a durable order identifier for this fill, keep the
        # historical immediate-match fallback instead of inventing partial-fill semantics.
        if order_ticket is None:
            return _format_order_filled_match(
                row,
                gateway=gateway,
                filled_volume_by_order_ticket=filled_volume_by_order_ticket,
                target_volume_by_order_ticket=target_volume_by_order_ticket,
            )
        target_volume = _finite_number(target_volume_by_order_ticket.get(order_ticket))
        # Known target volume means "order_filled" now represents the cumulative fill
        # reaching the full requested size, so earlier partials must not match yet.
        if target_volume is None or target_volume <= 0.0:
            return _format_order_filled_match(
                row,
                gateway=gateway,
                filled_volume_by_order_ticket=filled_volume_by_order_ticket,
                target_volume_by_order_ticket=target_volume_by_order_ticket,
            )
        if order_ticket not in seen_tickets:
            seen_tickets.add(order_ticket)
            candidate_order_tickets.append(order_ticket)
    for order_ticket in candidate_order_tickets:
        target_volume = _finite_number(target_volume_by_order_ticket.get(order_ticket))
        filled_volume = _finite_number(filled_volume_by_order_ticket.get(order_ticket))
        if (
            target_volume is None
            or filled_volume is None
            or filled_volume + 1e-12 < target_volume
        ):
            continue
        matched_row = last_row_by_order_ticket.get(order_ticket)
        if matched_row is not None:
            return _format_order_filled_match(
                matched_row,
                gateway=gateway,
                filled_volume_by_order_ticket=filled_volume_by_order_ticket,
                target_volume_by_order_ticket=target_volume_by_order_ticket,
            )
    return None

def _format_order_filled_match(
    row: Any,
    *,
    gateway: Any,
    filled_volume_by_order_ticket: Dict[int, float],
    target_volume_by_order_ticket: Dict[int, float],
) -> Dict[str, Any]:
    match = _format_account_match("order_filled", row, gateway=gateway)
    observed = dict(match.get("observed") or {})
    order_ticket = _account_order_ticket(row)
    filled_volume = None
    target_volume = None
    if order_ticket is not None:
        filled_volume = _finite_number(filled_volume_by_order_ticket.get(order_ticket))
        target_volume = _finite_number(target_volume_by_order_ticket.get(order_ticket))
    if filled_volume is None:
        filled_volume = _order_fill_volume(row)
    remaining_volume = None
    if target_volume is not None and target_volume > 0.0 and filled_volume is not None:
        remaining_volume = max(0.0, float(target_volume) - float(filled_volume))
    observed["filled_volume"] = None if filled_volume is None else float(filled_volume)
    observed["target_volume"] = (
        None if target_volume is None or target_volume <= 0.0 else float(target_volume)
    )
    observed["remaining_volume"] = (
        None if remaining_volume is None else float(remaining_volume)
    )
    match["observed"] = observed
    return match

def _matches_account_filters(row: Any, spec: Dict[str, Any], *, gateway: Any) -> bool:
    symbol = spec.get("symbol")
    if symbol:
        row_symbol = str(_row_value(row, "symbol") or "").upper()
        if row_symbol != str(symbol).upper():
            return False

    magic = spec.get("magic")
    if magic is not None:
        row_magic = _row_int(row, "magic")
        if row_magic != int(magic):
            return False

    side = spec.get("side")
    if side:
        row_side = _row_side(row, gateway=gateway)
        if row_side != side:
            return False

    event_type = spec.get("type")
    if spec.get("order_ticket") is not None and _account_order_ticket(row, event_type) != spec["order_ticket"]:
        return False
    if spec.get("position_ticket") is not None and _account_position_ticket(row, event_type) != spec["position_ticket"]:
        return False

    return True

def _format_account_match(event_type: str, row: Any, *, gateway: Any) -> Dict[str, Any]:
    return {
        "type": event_type,
        "observed": {
            "ticket": _row_int(row, "ticket"),
            "order_ticket": _account_order_ticket(row, event_type),
            "position_ticket": _account_position_ticket(row, event_type),
            "symbol": _row_value(row, "symbol"),
            "magic": _row_int(row, "magic"),
            "side": _row_side(row, gateway=gateway),
            "reason": _row_value(row, "reason"),
            "comment": _row_value(row, "comment"),
            "time_utc": _row_time_iso(row, creation=event_type == "order_created"),
        },
    }

def _format_inferred_position_closed(row: Any, *, gateway: Any, observed_at_utc: datetime) -> Dict[str, Any]:
    return {
        "type": "position_closed",
        "observed": {
            "ticket": None,
            "order_ticket": _account_order_ticket(row, "position_closed"),
            "position_ticket": _account_position_ticket(row, "position_closed"),
            "symbol": _row_value(row, "symbol"),
            "magic": _row_int(row, "magic"),
            "side": _row_side(row, gateway=gateway),
            "reason": None,
            "comment": None,
            "time_utc": _format_utc_iso(observed_at_utc),
            "inferred": True,
            "source": "position_disappeared",
        },
    }

def _matches_exit_trigger_text(text: str, *, trigger: str) -> bool:
    text_norm = str(text or "").strip().lower()
    if not text_norm:
        return False
    if trigger == "tp":
        phrases = ("take profit", "tp hit", "hit tp", "closed by tp", "tp")
    elif trigger == "sl":
        phrases = ("stop loss", "sl hit", "hit sl", "closed by sl", "sl")
    else:
        return False
    for phrase in phrases:
        if " " in phrase:
            if re.search(rf"\b{re.escape(phrase)}\b", text_norm):
                return True
            continue
        if text_norm == phrase:
            return True
        if re.search(rf"\b(?:hit|closed by)\s+{re.escape(phrase)}\b", text_norm):
            return True
    return False

def _is_deal_entry_in(row: Any, *, gateway: Any) -> bool:
    return _row_enum_matches(
        row,
        "entry",
        text_patterns=("in",),
        numeric_constants=("DEAL_ENTRY_IN", "ENTRY_IN"),
        gateway=gateway,
    )

def _is_deal_entry_out(row: Any, *, gateway: Any) -> bool:
    return _row_enum_matches(
        row,
        "entry",
        text_patterns=("out", "out_by", "inout"),
        numeric_constants=(
            "DEAL_ENTRY_OUT", "DEAL_ENTRY_OUT_BY", "DEAL_ENTRY_INOUT",
            "ENTRY_OUT", "ENTRY_OUT_BY", "ENTRY_INOUT",
        ),
        gateway=gateway,
    )

def _is_order_cancelled(row: Any, *, gateway: Any) -> bool:
    return _row_enum_matches(
        row,
        "state",
        text_patterns=("canceled", "cancelled"),
        numeric_constants=("ORDER_STATE_CANCELED", "ORDER_STATE_CANCELLED"),
        gateway=gateway,
    )

def _is_exit_trigger(row: Any, *, gateway: Any, trigger: str) -> bool:
    trigger_txt = str(trigger or "").strip().lower()
    comment = str(_row_value(row, "comment") or "").lower()
    reason_trigger = _resolve_exit_trigger_reason(row, gateway=gateway)
    if reason_trigger is not None:
        return reason_trigger == trigger_txt
    if trigger_txt in {"tp", "sl"}:
        return _matches_exit_trigger_text(comment, trigger=trigger_txt)
    return False

def _resolve_exit_trigger_reason(row: Any, *, gateway: Any) -> Optional[str]:
    reason_text = str(_row_value(row, "reason") or "").lower()
    if _row_enum_matches(
        row,
        "reason",
        text_patterns=("deal_reason_tp", "take profit"),
        numeric_constants=("DEAL_REASON_TP",),
        gateway=gateway,
    ) or _matches_exit_trigger_text(reason_text, trigger="tp"):
        return "tp"
    if _row_enum_matches(
        row,
        "reason",
        text_patterns=("deal_reason_sl", "stop loss"),
        numeric_constants=("DEAL_REASON_SL",),
        gateway=gateway,
    ) or _matches_exit_trigger_text(reason_text, trigger="sl"):
        return "sl"
    return None

def _row_enum_matches(
    row: Any,
    column: str,
    *,
    text_patterns: tuple[str, ...],
    numeric_constants: tuple[str, ...],
    gateway: Any,
) -> bool:
    value = _row_value(row, column)
    if isinstance(value, str):
        text = "_".join(value.strip().lower().split())
        if text.upper() in numeric_constants or text in (pattern.replace(" ", "_") for pattern in text_patterns):
            return True
    try:
        numeric = exact_integer(value)
    except ValueError:
        return False
    for constant_name in numeric_constants:
        constant_value = getattr(gateway, constant_name, None)
        if constant_value is None:
            continue
        try:
            if exact_integer(constant_value) == numeric:
                return True
        except ValueError:
            continue
    return False

def _row_side(row: Any, *, gateway: Any) -> Optional[str]:
    # DEAL_TYPE_BALANCE, for example, shares its number with ORDER_TYPE_BUY_LIMIT.
    for field in ("type", "order_type", "position_type"):
        value = _row_value(row, field)
        if value is None:
            continue
        is_deal = field == "type" and _row_value(row, "entry") is not None
        is_position = field == "position_type"
        for side in ("buy", "sell"):
            names = (side,) if is_deal or is_position else (
                side, f"{side}_limit", f"{side}_stop", f"{side}_stop_limit",
            )
            prefix = "DEAL" if is_deal else "POSITION" if is_position else "ORDER"
            constants = tuple(f"{prefix}_TYPE_{name.upper()}" for name in names)
            if field == "type" and not is_deal:
                constants += (f"POSITION_TYPE_{side.upper()}",)
            if _row_enum_matches(row, field, text_patterns=names, numeric_constants=constants, gateway=gateway):
                return side
        try:
            numeric = exact_integer(value)
        except ValueError:
            return None
        if 0 <= numeric <= (1 if is_deal or is_position else 7):
            return "sell" if numeric % 2 else "buy"
        return None
    return None

def _account_order_ticket(row: Any, event_type: Optional[str] = None) -> Optional[int]:
    for field in ("order", "order_ticket"):
        if _row_value(row, field) is not None:
            return _row_int(row, field)
    # Legacy fills sometimes expose only a ticket. A position's ticket,
    # however, is never evidence of which order opened or closed it.
    if event_type is None or event_type in _ORDER_STATE_EVENT_TYPES | {"order_cancelled", "order_filled"}:
        return _row_int(row, "ticket")
    return None


def _deal_position_ticket(row: Any) -> Optional[int]:
    """Return the position id on a history deal, not the deal ticket itself."""
    return _first_int(
        _row_int(row, "position_id"),
        _row_int(row, "position"),
        _row_int(row, "position_ticket"),
    )


def _account_position_ticket(row: Any, event_type: Optional[str]) -> Optional[int]:
    if event_type in _POSITION_STATE_EVENT_TYPES and _row_value(row, "entry") is None:
        return _first_int(_row_int(row, "ticket"), _deal_position_ticket(row))
    return _deal_position_ticket(row)


def _snapshot_position_tickets(rows: List[Any]) -> set[int]:
    return {
        ticket
        for ticket in (_row_int(row, "ticket") for row in rows)
        if ticket is not None
    }

def _order_fill_volume(row: Any) -> Optional[float]:
    volume = _row_float(row, "volume")
    return volume if volume is not None and volume > 0 else None

def _order_target_volume(row: Any, *, filled_volume: float) -> Optional[float]:
    initial_volume = _row_float(row, "volume_initial")
    if initial_volume is not None and initial_volume > 0.0:
        return float(initial_volume)
    current_volume = _row_float(row, "volume_current")
    if current_volume is not None and current_volume > 0.0:
        return float(current_volume + max(0.0, filled_volume))
    volume = _row_float(row, "volume")
    if volume is not None and volume > 0.0:
        return float(volume)
    return None

def _account_history_poll_from_utc(value: datetime) -> datetime:
    return _normalize_utc_datetime(value).replace(microsecond=0)

_EVENT_TIME_FIELDS = ("time_done", "time", "time_setup", "time_update")


def _row_event_clock(row: Any, *, creation: bool = False) -> tuple[Optional[datetime], bool]:
    """Prefer precision within the relevant lifecycle stage, never across stages."""
    fields = ("time_setup", "time") if creation else _EVENT_TIME_FIELDS
    for key in fields:
        millis = _row_int(row, f"{key}_msc")
        if millis is not None:
            try:
                return datetime.fromtimestamp(millis / 1000, tz=timezone.utc), True
            except (OSError, OverflowError, ValueError):
                pass
        value = _row_value(row, key)
        if value is None or isinstance(value, bool):
            continue
        dt = _normalize_optional_utc_datetime(value)
        if dt is not None and dt.timestamp() > 0:
            return dt, bool(dt.microsecond)
    return None, False


def _row_event_time_millis(row: Any) -> Optional[int]:
    dt, _ = _row_event_clock(row)
    return _datetime_epoch_millis(dt) if dt is not None else None

def _account_history_row_key(row: Any, *, row_kind: str) -> Optional[tuple[Any, ...]]:
    ticket = _row_int(row, "ticket")
    order_ticket = _first_int(
        _row_int(row, "order"),
        _row_int(row, "order_ticket"),
    )
    position_ticket = _deal_position_ticket(row)
    time_millis = _row_event_time_millis(row)
    symbol = str(_row_value(row, "symbol") or "").upper().strip() or None
    entry = _row_value(row, "entry")
    state = _row_value(row, "state")
    side = _row_value(row, "type")
    key = (
        str(row_kind),
        ticket,
        order_ticket,
        position_ticket,
        time_millis,
        symbol,
        None if entry is None else str(entry),
        None if state is None else str(state),
        None if side is None else str(side),
    )
    if not any(value is not None for value in key[1:]):
        return None
    return key

def _account_history_row_watermark(row: Any, *, row_kind: str) -> Optional[tuple[Any, ...]]:
    ticket = _row_int(row, "ticket")
    order_ticket = _first_int(
        _row_int(row, "order"),
        _row_int(row, "order_ticket"),
    )
    position_ticket = _deal_position_ticket(row)
    time_millis = _row_event_time_millis(row)
    symbol = str(_row_value(row, "symbol") or "").upper().strip()
    entry = _row_value(row, "entry")
    state = _row_value(row, "state")
    side = _row_value(row, "type")
    watermark = (
        -1 if time_millis is None else time_millis,
        -1 if ticket is None else ticket,
        -1 if order_ticket is None else order_ticket,
        -1 if position_ticket is None else position_ticket,
        symbol,
        "" if entry is None else str(entry),
        "" if state is None else str(state),
        "" if side is None else str(side),
        str(row_kind),
    )
    if watermark[:4] == (-1, -1, -1, -1) and not any(watermark[4:8]):
        return None
    return watermark

def _row_has_time_fields(row: Any) -> bool:
    return any(
        _row_value(row, field) is not None
        for key in _EVENT_TIME_FIELDS for field in (key, f"{key}_msc")
    )

def _row_time_iso(row: Any, *, creation: bool = False) -> Optional[str]:
    dt, _ = _row_event_clock(row, creation=creation)
    return _format_utc_iso(dt) if dt is not None else None
