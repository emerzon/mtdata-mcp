"""Reading past deals and orders, and the pages of trade_history."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache, partial
from typing import Any, Dict, List, Optional

from mtdata.core.trading import comments, validation
from mtdata.core.trading.book import BookUnavailable, EndCall
from mtdata.core.trading.common import TradePeriod, resolve_trade_period
from mtdata.core.trading.requests import TradeHistoryRequest
from mtdata.core.trading.use_cases.common import (
    _epoch_series_to_utc_and_text,
    _text_column,
    _trade_cursor_key,
    _trade_event_seconds,
    _trade_page_identity_error,
    _trade_rows_to_dataframe,
    logger,
)
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.utils.coercion import exact_integer
from mtdata.utils.continuation import (
    check_cursor_issued_at,
    decode_continuation_cursor,
    encode_continuation_cursor,
)
from mtdata.utils.journal_costs import (
    DEAL_MONEY_FIELDS,
    account_charges,
    deal_net_pnl,
)
from mtdata.utils.mt5 import (
    MT5ConnectionError,
    account_money_digits,
    broker_now,
    broker_now_epoch,
    match_symbol_name,
    resolve_broker_symbol_name,
)
from mtdata.utils.mt5_enums import (
    deal_entry_action,
    decode_mt5_enum_label,
    mt5_enum_code,
    trade_direction,
)
from mtdata.utils.time import (
    _format_datetime_second_explicit,
    as_utc,
    format_epoch_utc,
)
from mtdata.utils.utils import _normalize_limit

_DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS = 7
_BEFORE_ALL_TRADES = datetime(2000, 1, 1)  # MetaTrader 5 is from 2010.
_TRADE_HISTORY_CURSOR_MAX_AGE_SECONDS = 3_600
_TRADE_HISTORY_CURSOR_SCOPE_KEYS = {
    "history_kind": "h",
    "start": "a",
    "end": "e",
    "minutes_back": "b",
    "symbol": "y",
    "magic": "g",
    "side": "d",
    "position_ticket": "pt",
    "deal_ticket": "dt",
    "order_ticket": "ot",
    "order": "o",
}
_ENUM_COLUMNS = {
    "deals": (("type", "DEAL_TYPE_"), ("entry", "DEAL_ENTRY_"), ("reason", "DEAL_REASON_")),
    "orders": (
        ("type", "ORDER_TYPE_"), ("state", "ORDER_STATE_"), ("type_time", "ORDER_TIME_"),
        ("type_filling", "ORDER_FILLING_"), ("reason", "ORDER_REASON_"),
    ),
}
_FUTURE_DEAL_SECONDS = 300.0  # Deals that are further ahead of the present have a wrong time.
_MOST_LOOK_UPS = 50  # Positions that are looked up one by one. For more of them, the whole history is read once.
_TRIGGER_TAG = re.compile(r"\[(sl|tp)\s+([+-]?\d+(?:\.\d+)?)\]", re.IGNORECASE)
_TRIGGERS = {  # by MetaTrader's number of the reason of a deal; SO is a stop-out
    0: "manual", 1: "manual", 2: "manual", 3: "expert", 4: "SL", 5: "TP", 6: "SO", 7: "rollover", 8: "variation_margin",
    9: "split", 10: "corporate_action",
}


def _history_price_currency(gateway: Any, symbol: Any, cache: Dict[str, Optional[str]]) -> Optional[str]:
    key = str(symbol or "").strip()
    if key in cache:
        return cache[key]
    currency: Optional[str] = None
    if key:
        try:
            info = gateway.symbol_info(key)
        except Exception:
            info = None
        text = getattr(info, "currency_profit", None)
        if isinstance(text, str) and text.strip():
            currency = text.strip()
    cache[key] = currency
    return currency


def _attach_history_price_currency(
    row: Dict[str, Any],
    *,
    history_kind: str,
    gateway: Any,
    cache: Dict[str, Optional[str]],
) -> None:
    currency = _history_price_currency(gateway, row.get("symbol"), cache)
    row["price_basis"] = "executed_fill" if history_kind == "deals" else "order_price"
    if currency:
        row["price_currency"] = currency
    else:
        row["price_currency"] = None
        row["price_currency_unavailable"] = True


def _coerce_history_identifier(value: Any) -> Optional[int]:
    """The shared MT5 uint64 domain includes the manual-trade magic value zero."""
    return validation._safe_int_magic(value)


def _attribute_deal_magic(
    df: Any,
    *,
    pd_module: Any,
) -> None:
    """Attribute deals to the position origin observed by the time of the fill.

    MT5 stamps each deal independently, so a manual exit commonly has magic
    zero even when the position was opened by an EA. Exits inherit the magic of
    the opening deal for strategy filtering. A reversal realizes the old position
    and establishes a new origin for subsequent deals under the same MT5 position
    identifier.
    """
    if "magic" not in df.columns:
        return

    deal_magic = pd_module.Series(
        [_coerce_history_identifier(value) for value in df["magic"].tolist()],
        index=df.index,
        dtype=object,
    )
    attributed_magic = deal_magic.copy()
    attribution_method = pd_module.Series(
        [
            "deal_magic" if value is not None else "deal_magic_unavailable"
            for value in deal_magic
        ],
        index=df.index,
        dtype=object,
    )

    clocks = _trade_event_seconds(df, "time", pd_module=pd_module)
    events = []
    for index, row in zip(df.index, df.to_dict(orient="records")):
        position = validation._safe_int_ticket(row.get("position_id"))
        ticket = validation._safe_int_ticket(row.get("ticket"))
        action = validation._trade_history_action(row, history_kind="deals")
        if position is None or ticket is None or action is None or pd_module.isna(clocks.at[index]):
            continue
        key = (str(row.get("symbol") or ""), position)
        events.append((clocks.at[index], ticket, index, key, action))
    origins: Dict[tuple[str, int], Optional[int]] = {}
    for _, _, index, key, action in sorted(events):
        if action == "open":
            origins.setdefault(key, deal_magic.at[index])
        if origins.get(key) is not None:
            attributed_magic.at[index] = origins[key]
            attribution_method.at[index] = "position_origin_entry"
        if action == "reverse":
            origins[key] = deal_magic.at[index]

    df["deal_magic"] = pd_module.Series(deal_magic, index=df.index, dtype=object)
    df["attributed_magic"] = pd_module.Series(
        attributed_magic,
        index=df.index,
        dtype=object,
    )
    df["attribution_method"] = attribution_method


# --- cursors


def _format_trade_history_snapshot_bound(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _trade_history_cursor_scope(request: TradeHistoryRequest) -> Dict[str, Any]:
    return {
        "history_kind": str(request.history_kind),
        "start": request.start,
        "end": request.end,
        "minutes_back": request.minutes_back,
        "symbol": request.symbol,
        "magic": str(request.magic) if request.magic is not None else None,
        "side": request.side,
        "position_ticket": (
            str(request.position_ticket)
            if request.position_ticket is not None
            else None
        ),
        "deal_ticket": (
            str(request.deal_ticket) if request.deal_ticket is not None else None
        ),
        "order_ticket": (
            str(request.order_ticket) if request.order_ticket is not None else None
        ),
        "order": str(request.order),
    }


def _encode_trade_history_cursor(
    request: TradeHistoryRequest,
    *,
    from_dt: datetime,
    to_dt: datetime,
    last_milliseconds: float,
    last_ticket: int,
    position: int,
    issued_at: Optional[int] = None,
) -> str:
    scope = {
        _TRADE_HISTORY_CURSOR_SCOPE_KEYS[key]: value
        for key, value in _trade_history_cursor_scope(request).items()
        if value is not None
    }
    payload = {
        "v": 2,
        "s": scope,
        "f": from_dt.isoformat(timespec="microseconds"),
        "t": to_dt.isoformat(timespec="microseconds"),
        "m": repr(float(last_milliseconds)),
        "k": str(int(last_ticket)),
        "p": int(position),
        "i": int(time.time() if issued_at is None else issued_at),
    }
    return encode_continuation_cursor(payload)


def _decode_trade_history_cursor(
    cursor: str,
    request: TradeHistoryRequest,
) -> Dict[str, Any]:
    payload = decode_continuation_cursor(
        cursor,
        invalid_message="cursor is not a valid trade-history continuation token",
        unsupported_version_message="cursor uses an unsupported trade-history continuation version",
        expected_versions={1, 2},
    )
    version = payload.get("v")
    if version == 1:
        cursor_scope = payload.get("scope")
        state_keys = {
            "issued_at": "issued_at",
            "from": "from",
            "to": "to",
            "last_milliseconds": "last_milliseconds",
            "last_ticket": "last_ticket",
            "position": "position",
        }
    else:
        compact_scope = payload.get("s")
        if not isinstance(compact_scope, dict):
            raise ValueError("cursor contains invalid trade-history continuation state")
        cursor_scope = {
            key: compact_scope.get(short_key)
            for key, short_key in _TRADE_HISTORY_CURSOR_SCOPE_KEYS.items()
        }
        state_keys = {
            "issued_at": "i",
            "from": "f",
            "to": "t",
            "last_milliseconds": "m",
            "last_ticket": "k",
            "position": "p",
        }
    if cursor_scope != _trade_history_cursor_scope(request):
        raise ValueError(
            "cursor does not match the requested history kind, filters, time controls, or order"
        )
    try:
        issued_at, last_milliseconds, last_ticket = _trade_cursor_key(
            payload[state_keys["issued_at"]],
            payload[state_keys["last_milliseconds"]],
            payload[state_keys["last_ticket"]],
        )
        from_dt = datetime.fromisoformat(str(payload[state_keys["from"]]))
        to_dt = datetime.fromisoformat(str(payload[state_keys["to"]]))
        position = exact_integer(payload[state_keys["position"]])
        if from_dt > to_dt or position < 1:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "cursor contains invalid trade-history continuation state"
        ) from exc
    check_cursor_issued_at(
        issued_at,
        max_age_seconds=_TRADE_HISTORY_CURSOR_MAX_AGE_SECONDS,
        expired_message=(
            "trade-history cursor expired; start a new query to create a fresh snapshot"
        ),
    )
    return {
        "from_dt": from_dt,
        "to_dt": to_dt,
        "last_milliseconds": last_milliseconds,
        "last_ticket": last_ticket,
        "position": position,
        "issued_at": issued_at,
    }


# --- reading


@dataclass
class PastTrades:
    """Past deals or orders that match a request, the oldest first."""

    rows: Any  # A DataFrame. "at" has the time as UTC epoch seconds, undated rows come last.
    others: Any  # Deals of the same positions that do not match, up to the end of the period.
    period: TradePeriod
    digits: int  # Decimals of the account's currency.
    message: Optional[str] = None  # why there are none
    charges: Dict[str, float] = field(default_factory=dict)  # Commission, interest and so on of the whole account.
    symbol: Optional[str] = None  # the name that the request means


def read_past_trades(
    request: TradeHistoryRequest, *, gateway: Any, default_days: int = _DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS,
    period: Optional[TradePeriod] = None,
) -> PastTrades:
    """Read everything that matches a request at once. ``period`` is that of an earlier page.

    Without a period, MetaTrader is asked for the ticket of a position or order itself, however old it is. It cannot
    look up deals, so these are searched in all of the history if the last days have none.
    """
    try:
        gateway.ensure_connection()
    except MT5ConnectionError as exc:
        raise EndCall(build_error_payload(str(exc), code="mt5_connection_error", operation="trade_history")) from exc
    selector = _ticket_selector(request)
    period = period or resolve_trade_period(request, default_days=default_days, by_ticket=selector is not None)
    digits = account_money_digits(gateway)
    windows = [period]
    if period.source == "default_lookback" and request.deal_ticket is not None:
        windows.append(TradePeriod(_BEFORE_ALL_TRADES, period.end, "ticket"))
    for period in windows:
        if period.source == "ticket" and selector:
            rows = _ask_terminal(gateway, request.history_kind, **selector)
        else:
            rows = _ask_terminal(gateway, request.history_kind, *period.epochs)
        named = request.model_copy(update={"symbol": _symbol_name(request, rows, gateway)})
        read = _past_deals if request.history_kind == "deals" else _past_orders
        frame = read(rows, named, gateway, period)
        with_charges = period.source != "ticket" and request.history_kind == "deals"
        charges = account_charges(rows, digits=digits) if with_charges else {}
        if frame is not None and frame["matches"].any():
            return PastTrades(
                frame[frame["matches"]], frame[~frame["matches"]], period, digits, charges=charges, symbol=named.symbol,
            )
    return PastTrades(None, None, period, digits, _nothing_found(named, period, gateway), charges, named.symbol)


def _symbol_name(request: TradeHistoryRequest, rows: List[Any], gateway: Any) -> Optional[str]:
    """How the broker or the history writes the symbol. The history also has those that the broker no longer lists."""
    if not request.symbol:
        return None
    names = {str(getattr(row, "symbol", None) or "") for row in rows}
    if request.symbol in names:
        return request.symbol
    listed = resolve_broker_symbol_name(request.symbol, gateway=gateway)
    error = validation._validate_trading_symbol(gateway, listed)
    if error is None:
        return listed
    found = match_symbol_name(request.symbol, names)
    if found is None:
        raise EndCall({**error, "error": f"{error['error']} There are no {request.history_kind} of it in this period either."})
    return found


def _ticket_selector(request: TradeHistoryRequest) -> Optional[Dict[str, int]]:
    """How to ask MetaTrader for everything that belongs to one ticket, unless the request names a period."""
    if request.start or request.end or request.minutes_back:
        return None
    if request.position_ticket is not None:
        return {"position": request.position_ticket}
    return None if request.order_ticket is None else {"ticket": request.order_ticket}


def _ask_terminal(gateway: Any, kind: str, *window: float, **selector: int) -> List[Any]:
    read = gateway.history_deals_get if kind == "deals" else gateway.history_orders_get
    try:
        rows = read(*window, **selector)
    except Exception as exc:
        reason = str(exc).strip()
        advice = " Try narrowing the range with --minutes-back, --start, or --end."
        raise EndCall({
            "error": f"Failed to fetch {kind[:-1]} history from MT5" + (
                f".{advice}" if "exception set" in reason.lower() else f": {reason}" if reason else "."
            ),
        }) from exc
    if rows is None:
        raise BookUnavailable(validation.snapshot_unavailable_error(
            gateway, snapshot=f"history_{kind}", context="read trade history",
        ))
    return list(rows)


def _past_orders(rows: List[Any], request: TradeHistoryRequest, gateway: Any, _period: TradePeriod) -> Any:
    import pandas as pd

    frame = _frame_of(rows, request, gateway)
    if frame is None:
        return None
    frame["matches"] = (
        _has_ticket(frame, "magic", request.magic) & _has_ticket(frame, "ticket", request.order_ticket)
        & _is_on_side(frame, request)
    )
    frame["at"] = _show_times(frame, "time_setup", "time")
    _show_times(frame, "time_done")
    _backfill_filled_order_price_open(frame, pd)
    return _in_order(frame)


def _past_deals(rows: List[Any], request: TradeHistoryRequest, gateway: Any, period: TradePeriod) -> Any:
    """Deals of the period, and those of the same positions before it: their costs and their strategy count."""
    import pandas as pd

    frame = _frame_of(rows, request, gateway)
    if frame is None:
        return None
    frame["matches"] = (
        _has_ticket(frame, "ticket", request.deal_ticket) & _has_ticket(frame, "order", request.order_ticket)
        & _is_on_side(frame, request)
    )
    unopened = _positions_without_opening(frame if request.magic is not None else frame[frame["matches"]], frame)
    earlier = _frame_of(_deals_of_positions(gateway, unopened, period), request, gateway) if unopened else None
    if earlier is not None:
        known = {_coerce_history_identifier(ticket) for ticket in frame["ticket"]}
        earlier = earlier.loc[[_coerce_history_identifier(ticket) not in known for ticket in earlier["ticket"]]]
        if len(earlier):
            frame = pd.concat([frame, earlier.assign(matches=False)], ignore_index=True)
    _attribute_deal_magic(frame, pd_module=pd)
    frame["matches"] &= _has_ticket(frame, "attributed_magic", request.magic)
    frame["at"] = _show_times(frame, "time")
    _mark_future_deals(frame)
    triggers = [_exit_trigger(row) for row in frame.to_dict(orient="records")]
    for position, column in enumerate(("exit_trigger", "exit_trigger_price", "exit_trigger_source")):
        frame[column] = pd.Series([trigger[position] for trigger in triggers], index=frame.index, dtype=object)
    return _in_order(frame)


def _frame_of(rows: List[Any], request: TradeHistoryRequest, gateway: Any) -> Any:
    """The rows of the symbol and position that a request names, with labels for MetaTrader's numbers. None if none are left."""
    import pandas as pd

    frame = _trade_rows_to_dataframe(rows, pd_module=pd, deals=request.history_kind == "deals")
    if not len(frame):
        return None
    keep = _has_ticket(frame, "position_id", request.position_ticket)
    if request.symbol:
        names = frame["symbol"] if "symbol" in frame.columns else [None] * len(frame)
        keep &= pd.Series([name == request.symbol for name in names], index=frame.index)
    frame = frame[keep].reset_index(drop=True)
    if not len(frame):
        return None
    for column, prefix in _ENUM_COLUMNS[request.history_kind]:
        _decode_enum_column(frame, column, prefix, gateway)
    return frame


def _positions_without_opening(wanted: Any, frame: Any) -> List[int]:
    """Positions with a closing deal, but without the deal that opened them. Its order has the number of the position."""
    def read(rows: Any) -> List[tuple[Optional[int], Optional[int], Optional[str]]]:
        return [
            (_ticket_of(row, "position_id"), _ticket_of(row, "order"), validation._trade_history_action(row, history_kind="deals"))
            for row in rows.to_dict(orient="records")
        ]

    opened = {position for position, order, action in read(frame) if action == "open" and order == position}
    closed = [position for position, _order, action in read(wanted) if action in ("close", "close_by", "reverse")]
    return [position for position in dict.fromkeys(closed) if position is not None and position not in opened]


def _ticket_of(row: Dict[str, Any], name: str) -> Optional[int]:
    return validation._safe_int_ticket(row.get(name))


def _deals_of_positions(gateway: Any, positions: List[int], period: TradePeriod) -> List[Any]:
    """All deals of some positions up to the end of the period. Without an answer, their costs stay unknown."""
    try:
        if len(positions) <= _MOST_LOOK_UPS:
            rows = [row for position in positions for row in _ask_terminal(gateway, "deals", position=position)]
        else:
            wanted = set(positions)
            rows = [
                row for row in _ask_terminal(gateway, "deals", as_utc(_BEFORE_ALL_TRADES).timestamp(), period.epochs[1])
                if validation._safe_int_ticket(getattr(row, "position_id", None)) in wanted
            ]
    except EndCall:
        return []
    end = period.epochs[1]
    return [row for row in rows if (getattr(row, "time", None) or 0) <= end]


def _in_order(frame: Any) -> Any:
    # Keep undated rows last. A cursor cannot name NaN, so they get a finite time outside of the calendar.
    frame["__milliseconds"] = (frame["at"] * 1000.0).round().fillna(_UNDATED)
    frame["__ticket"] = [_coerce_history_identifier(value) or 0 for value in frame.get("ticket", [0] * len(frame))]
    return frame.sort_values(["__milliseconds", "__ticket"], kind="stable")


_UNDATED = 253402300800000.0


def _has_ticket(frame: Any, column: str, wanted: Optional[int]) -> Any:
    """Which rows have a number in a column. All, if none is wanted."""
    import pandas as pd

    values = frame[column] if column in frame.columns else [None] * len(frame)
    return pd.Series([wanted is None or _coerce_history_identifier(value) == wanted for value in values], index=frame.index)


def _decode_enum_column(frame: Any, column: str, prefix: str, gateway: Any) -> None:
    import pandas as pd

    if column not in frame.columns:
        return
    raw = frame[column]
    codes = pd.Series([mt5_enum_code(value) for value in raw], index=raw.index, dtype="Int64")
    if codes.notna().any():
        frame[f"{column}_code"] = codes
    name = lru_cache(maxsize=None, typed=True)(partial(decode_mt5_enum_label, gateway, prefix=prefix))  # It is slow.
    labels = _text_column(map(name, raw), raw.index, pd)
    if labels.notna().any():
        frame[f"{column}_label"] = labels
    frame[column] = labels.where(labels.notna(), raw)


def _is_on_side(frame: Any, request: TradeHistoryRequest) -> Any:
    """Which rows match the side: long and short of the position, or buy and sell of the deal or order."""
    import pandas as pd

    side, orders = request.side, request.history_kind == "orders"
    if side is None:
        found = [True] * len(frame)
    elif side in {"LONG", "SHORT"}:
        found = [
            validation._trade_history_position_side(
                row, action=validation._trade_history_action(row, history_kind="deals"), history_kind="deals",
            ) == side.lower()
            for row in frame.to_dict(orient="records")
        ]
    else:
        found = [trade_direction(value, orders=orders) == side for value in frame.get("type", [None] * len(frame))]
    return pd.Series(found, index=frame.index)


def _show_times(frame: Any, column: str, *fallback: str) -> Any:
    """Write the times of a column as text, and return them as UTC epoch seconds. The adapter has converted them."""
    import pandas as pd

    seconds, text = _epoch_series_to_utc_and_text(
        _trade_event_seconds(frame, column, *fallback, pd_module=pd), pd_module=pd, mt5_epoch_to_utc=float,
        fmt_time=format_epoch_utc,
    )
    if column in frame.columns or seconds.notna().any():
        frame[column] = text
    return seconds


def _mark_future_deals(frame: Any) -> None:
    ahead = frame["at"] - broker_now_epoch()
    future = ahead > _FUTURE_DEAL_SECONDS
    if future.any():
        frame["timestamp_anomaly"] = future.where(future, None)
        frame["original_fill_time"] = frame["time"].where(future, None)
        frame["fill_time_future_seconds"] = ahead.where(future, None).round(3)


def _exit_trigger(row: Dict[str, Any]) -> tuple[Optional[str], Optional[float], Optional[str]]:
    """What closed a position, at which price, and where that stands."""
    entry = row.get("entry")
    if entry is not None and deal_entry_action(entry) not in {"close", "close_by", "reverse"}:
        return None, None, None
    comment = row.get("comment")
    tag = _TRIGGER_TAG.search(comment) if isinstance(comment, str) else None
    named, price = (tag.group(1).upper(), float(tag.group(2))) if tag else (None, None)
    trigger = _TRIGGERS.get(mt5_enum_code(row.get("reason_code")))
    if tag and trigger in (None, "manual", "expert"):
        return named, price, "comment_tag"
    return trigger, price if named == trigger else None, "mt5_reason" if trigger else None


def _backfill_filled_order_price_open(frame: Any, pd: Any) -> None:
    if not {"price_open", "price_current", "state"}.issubset(frame.columns):
        return
    opened = pd.to_numeric(frame["price_open"], errors="coerce")
    current = pd.to_numeric(frame["price_current"], errors="coerce")
    missing = (
        frame["state"].astype(str).str.lower().str.contains("filled", na=False)
        & (opened.isna() | opened.eq(0)) & current.notna() & current.ne(0)
    )
    if missing.any():
        frame["price_open"] = opened.astype(float)
        frame.loc[missing, "price_open"] = current.loc[missing]


def _nothing_found(request: TradeHistoryRequest, period: TradePeriod, gateway: Any) -> str:
    kind, side = request.history_kind, request.side
    text = f"No {kind} found"
    if side:
        dimension = "order side" if kind == "orders" else "position side" if side in {"LONG", "SHORT"} else "fill side"
        text += f" for {side} {dimension}" + (f" on {request.symbol}" if request.symbol else "")
    elif request.symbol:
        text += f" for {request.symbol}"
    tickets = [
        f"{name} {ticket}" for name, ticket in (
            ("position", request.position_ticket), ("deal", request.deal_ticket), ("order", request.order_ticket),
        ) if ticket is not None
    ]
    if tickets:
        text += f" with the ticket of {' and '.join(tickets)}"
    if request.magic is not None:
        text += f" with magic {request.magic}"
    if period.source == "ticket":
        text += " in all of the history"
    elif period.minutes:
        length = f"{period.minutes} minute(s)" if period.source == "minutes_back" else f"{period.minutes // 1440} days"
        text += f" in the {length} before {request.end}" if request.end else f" in the last {length}"
    if request.order_ticket is not None and gateway.orders_get(ticket=request.order_ticket):
        return f"{text}. It is in trade_get_pending; the history has only orders that have ended."
    if period.source == "minutes_back":
        soon = period.minutes < 30 and not request.end
        return text + " Note: MT5 history may take up to a few minutes to reflect very recent events." * soon
    return f"{text}. Orders that were cancelled or have expired are in --history-kind orders." if kind == "deals" else text


# --- pages


def _trade_history_period_summary(df: Any, *, history_kind: str, digits: int) -> Dict[str, Any]:
    """Aggregate matching history rows without returning a row tape."""
    count = int(len(df))
    summary: Dict[str, Any] = {"count": count, "history_kind": str(history_kind)}
    if str(history_kind) != "deals":
        return summary
    fields = (*DEAL_MONEY_FIELDS, "type", "type_label", "invalid_money_fields", "entry_label", "entry", "deal_effect")
    components = df[[key for key in fields if key in df.columns]].astype(object)
    records = components.where(components.notna(), None).to_dict(orient="records")
    observed = []
    others: Dict[str, float] = {}
    for row in records:
        action = row.get("deal_effect") or validation._trade_history_action(row, history_kind="deals")
        if action == "non_trade":
            summary["non_trade_count"] = summary.get("non_trade_count", 0) + 1
            count -= 1
            kind = str(row.get("type_label") or row.get("type"))
            others[kind] = others.get(kind, 0.0) + (deal_net_pnl(row, require_profit=False) or 0.0)
            continue
        net = deal_net_pnl(row, require_profit=action in {"close", "close_by", "reverse"})
        if net is not None:
            observed.append(net)
    if len(observed) != count:
        summary["net_pnl"] = None
        summary["deals_without_net_pnl"] = count - len(observed)
    else:
        try:
            summary["net_pnl"] = round(math.fsum(observed), digits)
        except OverflowError:
            summary["net_pnl"] = None
            summary["net_pnl_unavailable"] = "aggregate_overflow"
    if others:
        summary["non_trade_amounts"] = {kind: round(amount, digits) for kind, amount in others.items()}
    return summary


def run_trade_history(request: TradeHistoryRequest, *, gateway: Any) -> Dict[str, Any]:
    """A page of the deals or orders that match a request, or their sums."""
    return run_logged_operation(
        logger, operation="trade_history", symbol=request.symbol, history_kind=request.history_kind, limit=request.limit,
        continuation=bool(request.cursor), func=lambda: _answer(request, gateway),
    )


def _answer(request: TradeHistoryRequest, gateway: Any) -> Dict[str, Any]:
    try:
        state = _cursor_state(request)
        period = resolve_trade_period(
            request, default_days=_DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS, by_ticket=_ticket_selector(request) is not None,
        )
        if state is not None:
            period = replace(period, start=state["from_dt"], end=state["to_dt"])
        past = read_past_trades(request, gateway=gateway, period=period)
        if past.message:
            answer: Dict[str, Any] = {"message": past.message}
        elif request.detail == "summary":
            answer = {
                "items": [], "total_count": len(past.rows),
                "summary": _trade_history_period_summary(
                    past.rows, history_kind=request.history_kind, digits=past.digits,
                ),
            }
        else:
            answer = _page(past, request, state, gateway)
        return {**answer, "period": past.period, "symbol": past.symbol}
    except EndCall as end:
        return end.answer
    except Exception as exc:
        return {"error": str(exc)}


def _cursor_state(request: TradeHistoryRequest) -> Optional[Dict[str, Any]]:
    if not request.cursor:
        return None
    try:
        return _decode_trade_history_cursor(request.cursor, request)
    except TimeoutError as exc:
        raise EndCall({
            "error": str(exc), "error_code": "trade_history_cursor_expired",
            "remediation": "Repeat the original trade_history query without cursor.",
        }) from exc
    except ValueError as exc:
        raise EndCall({
            "error": str(exc), "error_code": "trade_history_invalid_cursor",
            "remediation": (
                "Use pagination.next_cursor from the preceding page with unchanged filters, time controls, and order."
            ),
        }) from exc


def _page(past: PastTrades, request: TradeHistoryRequest, state: Optional[Dict[str, Any]], gateway: Any) -> Dict[str, Any]:
    """Cut one page out of the rows. A cursor names the last row of the page before."""
    frame, period, total = past.rows, past.period, len(past.rows)
    limit, ascending = _normalize_limit(request.limit), request.order == "asc"
    if state is not None or (limit and total > limit):
        if error := _trade_page_identity_error(frame, operation="trade_history"):
            raise EndCall(error)
    if not ascending:  # Undated rows stay last.
        frame = frame.assign(__milliseconds=frame["__milliseconds"].replace(_UNDATED, -1.0))
        frame = frame.sort_values(["__milliseconds", "__ticket"], ascending=False, kind="stable")
    if state is not None:
        last = float(state["last_milliseconds"]), int(state["last_ticket"])
        keys = zip(frame["__milliseconds"], frame["__ticket"])
        frame = frame.loc[[key > last if ascending else key < last for key in keys]]
    remaining = len(frame)
    frame = frame.head(limit) if limit else frame
    rows = _rows_of_page(frame, kind=request.history_kind, gateway=gateway)
    page: Dict[str, Any] = {"items": rows}
    future = [row["fill_time_future_seconds"] for row in rows if row.get("timestamp_anomaly") is True]
    if future:
        page.update(
            observed_at=_format_datetime_second_explicit(broker_now()),
            data_quality={
                "timestamp_anomaly_count": len(future), "timestamp_anomaly_tolerance_seconds": int(_FUTURE_DEAL_SECONDS),
                "max_fill_time_ahead_seconds": round(max(future), 3),
            },
            warnings=[
                f"{len(future)} returned deal(s) have broker fill timestamps more than 5 minutes ahead of the observation "
                "clock; downstream journal and execution analytics exclude them."
            ],
        )
    if state is None and total <= len(rows) and not future:
        return page
    done = state["position"] if state is not None else 0
    page.update(
        total_count=total, offset=done, limit=limit, has_more=remaining > len(rows),
        snapshot_start=_format_trade_history_snapshot_bound(period.start),
        snapshot_end=_format_trade_history_snapshot_bound(period.end),
    )
    if remaining > len(rows):
        issued_at = state["issued_at"] if state is not None else int(time.time())
        page.update(
            truncated=True, more_available=remaining - len(rows),
            next_cursor=_encode_trade_history_cursor(
                request, from_dt=period.start, to_dt=period.end, last_milliseconds=frame["__milliseconds"].iloc[-1],
                last_ticket=frame["__ticket"].iloc[-1], position=done + len(rows), issued_at=issued_at,
            ),
            cursor_expires_at=_format_datetime_second_explicit(
                datetime.fromtimestamp(issued_at + _TRADE_HISTORY_CURSOR_MAX_AGE_SECONDS, tz=timezone.utc)
            ),
        )
    return page


def plain_records(frame: Any) -> List[Dict[str, Any]]:
    """The rows as dicts, with None for what is missing or not finite."""
    frame = frame.astype(object)
    frame = frame.mask(frame.map(lambda value: isinstance(value, float) and math.isinf(value)), None)
    return frame.where(frame.notna(), None).to_dict(orient="records")


def _rows_of_page(frame: Any, *, kind: str, gateway: Any) -> List[Dict[str, Any]]:
    records = plain_records(frame.drop(columns=["__milliseconds", "__ticket", "matches", "at"]))
    currencies: Dict[str, Optional[str]] = {}
    for row in records:
        row["timezone"] = "UTC"
        if kind == "deals":
            row.setdefault("deal_ticket", row.get("ticket"))
            row.setdefault("order_ticket", row.get("order"))
        else:
            row.setdefault("order_ticket", row.get("ticket"))
        position = validation._safe_int_ticket(row.get("position_id"))
        if position is not None:
            row["position_ticket"] = position
        _attach_history_price_currency(row, history_kind=kind, gateway=gateway, cache=currencies)
        row.update(comments._comment_row_metadata(row.get("comment")))
    return records
