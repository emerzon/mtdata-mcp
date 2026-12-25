import json
import logging
from difflib import get_close_matches
from typing import Any, Dict, List, Optional, Union

from pydantic import ValidationError

from mtdata.shared.execution_logging import run_logged_operation

from ...services.data_service import fetch_candles, fetch_ticks
from ...shared.constants import TIMEFRAME_SECONDS
from ...shared.schema import DetailLiteral, SymbolsList, TimeframeLiteral, several
from ...utils.mt5 import (
    ensure_mt5_connection_or_raise,
)
from .._mcp_instance import mcp
from ..mt5_gateway import create_mt5_gateway
from .requests import (
    WATCH_EVENTS,
    DataFetchCandlesRequest,
    DataFetchTicksRequest,
    WaitEventRequest,
)
from .use_cases import (
    run_data_fetch_candles,
    run_data_fetch_ticks,
    run_wait_event,
)

# Explicitly define what should be exported for '*' imports
__all__ = ['data_fetch_candles', 'data_fetch_ticks', 'wait_event']

logger = logging.getLogger(__name__)

_WAIT_EVENT_SPEC_HINT = (
    'Use event names like order_filled or JSON objects like {"type":"order_filled",'
    '"symbol":"EURUSD"}; use candle_close for candle-boundary waits.'
)
_WAIT_EVENT_MODE_HINT = (
    "Choose exactly one wait horizon: set timeframe for a candle boundary, or "
    "set max_wait_seconds for a duration. Omit end_on in duration mode."
)


def _read_wait_specs(value: Any, name: str) -> List[Dict[str, Any]]:
    """Accept watchers as objects, by their names, and as JSON text. A timeframe alone means the end of its candle."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [spec for item in value for spec in _read_wait_specs(item, name)]
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("[", "{"):
            try:
                return _read_wait_specs(json.loads(text), name)
            except json.JSONDecodeError as exc:
                raise ValueError(f"wait_event {name} JSON is invalid: {exc}") from exc
        if text.upper() in TIMEFRAME_SECONDS:
            return [{"type": "candle_close", "timeframe": text.upper()}]
        return [{"type": text}] if text else []
    if not isinstance(value, dict):
        raise ValueError(f"wait_event {name} must be event objects or event type strings.")
    spec = dict(value)
    if isinstance(spec.get("timeframe"), str):
        spec["timeframe"] = spec["timeframe"].strip().upper()
    if spec and not spec.get("type") and (name == "end_on" or "timeframe" in spec):
        spec["type"] = "candle_close"
    return [spec] if spec else []


def _unknown_event(name: str) -> str:
    # Less similar names would mislead: that of stop_hit is tp_hit.
    meant = get_close_matches(name.lower(), WATCH_EVENTS, n=1, cutoff=0.9)
    advice = f" Did you mean {meant[0]}?" if meant else ""
    return f"unknown event type {name!r}.{advice} There are {', '.join(WATCH_EVENTS)}, and candle_close"


def _unknown_field(event: str, name: str) -> str:
    fields = [field for field in WATCH_EVENTS[event].model_fields if field != "type"]
    if name == "ticket" and "order_ticket" in fields:
        return f"use {'order_ticket' if event.startswith(('order', 'pending')) else 'position_ticket'}"
    return f"{event} has no such field, but {', '.join(fields)}"


def _wait_event_validation_error(exc: ValidationError) -> tuple[str, str]:
    try:
        errors = exc.errors()
    except Exception:
        return "wait_event request is invalid.", "wait_event_invalid_request"
    messages: List[str] = []
    spec_error = False
    for item in errors:
        path = item.get("loc", ())
        loc = ".".join(str(part) for part in path)
        error_type = str(item.get("type") or "")
        if error_type == "union_tag_not_found":
            msg = (
                "missing 'type'; use event names like order_filled or "
                '{"type":"order_filled"}'
            )
        elif error_type == "union_tag_invalid":
            msg = _unknown_event(str((item.get("ctx") or {}).get("tag")))
        elif error_type == "extra_forbidden" and len(path) == 4 and path[2] in WATCH_EVENTS:
            msg = _unknown_field(path[2], str(path[3]))
        else:
            msg = str(item.get("msg") or "Invalid value.").removeprefix("Value error, ")
        if loc.split(".", 1)[0] in {"watch_for", "end_on"}:
            spec_error = True
        messages.append(f"{loc}: {msg}" if loc else msg)
    prefix = "Invalid wait_event event spec" if spec_error else "Invalid wait_event request"
    code = "wait_event_invalid_watch_spec" if spec_error else "wait_event_invalid_request"
    return f"{prefix}: {'; '.join(messages)}", code


@mcp.tool()
def data_fetch_candles(
    request: DataFetchCandlesRequest,
) -> Dict[str, Any]:
    """Fetch historical candle data with optional technical indicators and denoising.

    Features:
    ---------
    - OHLCV data as tabular rows
    - Optional lowest spread of each candle via include_spread=true
    - Technical indicators (RSI, MACD, EMA, SMA, etc.)
    - Data denoising and smoothing
    - Data simplification for large datasets
    - Defaults to closed candles only; set include_incomplete=true to keep the latest forming candle
    - Refuses the newest bars only if quotes show that later bars are missing or the terminal has lost its broker; allow_stale=true returns them anyway
    - Includes metadata for forming-candle handling (for example has_forming_candle and incomplete_candles_skipped)
    
    Parameters:
    -----------
    symbol : str (REQUIRED)
        Trading symbol (e.g., "EURUSD", "GBPUSD", "BTCUSD")
    
    timeframe : str, optional (default="H1")
        Candle timeframe: "M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"

    detail : {"compact", "standard", "summary", "full"}, optional
        `compact` (default) and `standard` return rows and what needs attention.
        `summary` returns statistics and the latest candle instead of rows.
        `full` adds time, freshness, quality and processing details in `meta`.

    limit : int, optional
        Maximum number of candles to return. By default the latest 20, or with a
        start the first 300 of the period.

    start : str, optional
        Where to begin: "2026-12-04", "last week" and "November 2026" from their
        first moment on, "2 days ago" and "2026-12-04 14:30" from that moment on.

    end : str, optional
        Where to stop. Days, weeks, months and years are included as a whole, or
        until now if they are not over.

    cursor : str, optional
        Opaque continuation token from a prior candle page. Reuse
        it with the original symbol, timeframe, start, end, and selection values.
        first_n continues forward; last_n continues backward. Both return
        each page in ascending time order.
    
    ohlcv : str, optional
        Returned candle fields to include. Projection happens after denoise and
        indicator calculation, which always receive the full source OHLCV;
        derived columns remain in the returned rows. Use "all", "ohlcv",
        "ohlc", "close"/"price", compact letters from o/h/l/c/v, or
        comma-separated field names such as "open,high,low,close,volume".

    include_spread : bool, optional
        Add the lowest spread inside each bar, as spread_low in the price and
        spread_low_points in points. The usual spread is higher, so do not
        take it for the cost of a trade. Defaults to false.

    indicators : list, optional
        Technical indicators list, e.g., [{"name": "rsi", "params": [14]}]
        Or compact string: "rsi(14),ema(20),macd(12,26,9)"
    
    denoise : dict, optional
        Denoising configuration to smooth price data
    
    simplify : dict, optional
        Return fewer rows, for example for a chart. true picks 200 points, with a
        start and no limit from the whole period. Or use a dict such as
        {"method": "lttb", "points": 100} or {"ratio": 0.25}.

    include_incomplete : bool, optional
        Keep the latest forming candle instead of trimming it. Defaults to false.

    allow_stale : bool, optional
        Return the newest bars that MT5 has, even if quotes show that later bars are
        missing or the terminal has lost its broker. This only affects requests without
        start and end. Bars from before a closed or paused market are always returned,
        with data_stale, their age and the reason. Defaults to false.

    explain_indicators : bool, optional
        When true, add compact latest-value interpretation notes for common
        requested indicators. Defaults to false to keep row output lean.
    
    Returns:
    --------
    dict
        - success: bool
        - symbol: str
        - timeframe: str
        - count: int (number of candles returned)
        - has_forming_candle: bool (true when the latest available candle is still forming)
        - forming_candle_status: str ("included", "skipped", "detected", or "none")
        - forming_candle_included: bool (true when the forming candle is present in data)
        - forming_candle_skipped: bool (true when a forming candle was detected but trimmed)
        - incomplete_candles_skipped: int (number of forming candles trimmed because include_incomplete=false)
        - data: list[dict] (tabular candle rows)
    
    Examples:
    ---------
    # Get last 20 H1 candles
    data_fetch_candles(symbol="EURUSD")
    
    # Get 100 M15 candles with RSI indicator
    data_fetch_candles(
        symbol="EURUSD",
        timeframe="M15",
        limit=100,
        indicators="rsi(14)"
    )
    
    # Get date range with multiple indicators
    data_fetch_candles(
        symbol="GBPUSD",
        start="2025-11-01",
        end="2025-11-30",
        indicators="rsi(14),ema(20),macd(12,26,9)"
    )

    # Add the lowest spread inside each candle
    data_fetch_candles(symbol="EURUSD", include_spread=True)
    """
    return run_logged_operation(
        logger,
        operation="data_fetch_candles",
        symbol=request.symbol,
        timeframe=request.timeframe,
        detail=request.detail,
        limit=request.limit,
        func=lambda: run_data_fetch_candles(
            request,
            gateway=create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise),
            fetch_candles_impl=fetch_candles,
        ),
    )

@mcp.tool()
def data_fetch_ticks(
    request: DataFetchTicksRequest,
) -> Dict[str, Any]:
    """Fetch tick data for a symbol.

    By default (`detail="compact"`), returns a row for each tick with its time, bid,
    ask, mid and spread. `detail="summary"` returns no rows, but the number of ticks,
    how many came per second, the spread, and the last quote. `detail="standard"` and
    `detail="full"` return rows with all columns.

    Without dates, the newest ticks are returned. If there are more ticks between a
    start and an end than `limit`, `pagination.next_cursor` leads to the next page.

    `simplify` only applies to row output. Use a dict such as
    {"method": "lttb", "points": 100} or pass true/"on"/"default" for
    default simplification; false/"off" disables it.
    """
    return run_logged_operation(
        logger,
        operation="data_fetch_ticks",
        symbol=request.symbol,
        limit=request.limit,
        detail=request.detail,
        func=lambda: run_data_fetch_ticks(
            request,
            gateway=create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise),
            fetch_ticks_impl=fetch_ticks,
        ),
    )


@mcp.tool()
def wait_event(
    symbol: Optional[str] = None,
    symbols: Optional[SymbolsList] = None,
    *,
    timeframe: Optional[TimeframeLiteral] = None,
    max_wait_seconds: Optional[float] = None,
    accept_preexisting: bool = False,
    watch_for: Optional[several(Union[str, Dict[str, Any]], fewest=None)] = None,
    end_on: Optional[List[Dict[str, Any]]] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Wait until the current bar of `timeframe` closes, or for `max_wait_seconds`. Give one of the two.

    Events in `watch_for`, such as a filled order or a price level, end the wait earlier. The answer says
    what ended it. If only `max_wait_seconds` runs out, the wait has failed. The call blocks until then,
    so stay below the time limit of your client, often 60 seconds, and repeat the call.

    The end of the bar is a success, also while something is watched: `status` is then
    `boundary_reached`, `matched` is false, and `closed_candle` is the finished candle. In a basket these are
    `closed_candles`, and `candle_failures` says which are missing and why. Without `watch_for`, a wait
    with a `timeframe` only waits for the candle, and one with `max_wait_seconds` is a timer that
    needs no symbol.

    A watcher without a symbol watches `symbol`, or each of the up to 12 `symbols`. The first event
    ends the wait; if several come together, the answer tells the one whose watcher comes first, and `also` names the
    others. A wait reports only what happens after its start; `accept_preexisting=true` also accepts what is true
    already. A named position or order that is gone ends the wait at once, with what has become of it. If only prices
    or candles are waited for, a market that stays closed until the end of the wait is told at once
    (`error_code=market_closed`), with the time when it opens again.

    `detail="full"` adds what was asked, all events of the last look, and how fresh the quote is.
    """
    def _run() -> Dict[str, Any]:
        try:
            watchers, boundaries = _read_wait_specs(watch_for, "watch_for"), _read_wait_specs(end_on, "end_on")
            request = WaitEventRequest(
                symbol=str(symbol or "").strip() or None,
                symbols=symbols,
                timeframe=timeframe,
                max_wait_seconds=max_wait_seconds,
                accept_preexisting=accept_preexisting,
                watch_for=[spec for spec in watchers if spec.get("type") != "candle_close"],
                end_on=boundaries + [spec for spec in watchers if spec.get("type") == "candle_close"],
            )
            return run_wait_event(
                request, gateway=create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise),
            )
        except ValidationError as exc:
            message, code = _wait_event_validation_error(exc)
        except ValueError as exc:
            message, code = str(exc), "wait_event_invalid_watch_spec"
        hint = _WAIT_EVENT_SPEC_HINT if code == "wait_event_invalid_watch_spec" else _WAIT_EVENT_MODE_HINT
        return {"error": message, "error_code": code, "hint": hint}

    return run_logged_operation(
        logger,
        operation="wait_event",
        symbol=symbol,
        symbols=symbols,
        timeframe=timeframe,
        max_wait_seconds=max_wait_seconds,
        detail=detail,
        func=_run,
    )
