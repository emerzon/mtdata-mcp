"""Trading-specific MT5 gateway helpers."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional

from ...shared.request_context import CallAbandoned
from ...utils.mt5 import (
    ensure_mt5_connection_or_raise,
    mt5_adapter,
    resolve_public_symbol,
)
from ..mt5_gateway import MT5Gateway, mt5_connection_error
from .validation import (
    _ambiguous_trade_retcode,
    _retcode_is_accepted,
    _safe_last_error,
)

_watched_requests: ContextVar[Optional[List[bool]]] = ContextVar("mtdata_watched_requests", default=None)


@contextmanager
def watch_sent_requests() -> Iterator[List[bool]]:
    """Tell what becomes of the requests that go to the broker inside this block, also if the tool fails later.

    Each request adds a value: False if the broker refused it, True if it accepted it or may have accepted it.
    """
    watched: List[bool] = []
    outer = _watched_requests.get()
    token = _watched_requests.set(watched)
    try:
        yield watched
    finally:
        _watched_requests.reset(token)
        if outer is not None:
            outer.extend(watched)


def send_order_once(mt5: Any, request: Dict[str, Any]) -> tuple[Any, Any]:
    """Send one request. Without a reply, nobody knows whether the broker has carried it out."""
    watched = _watched_requests.get()
    if watched is None:
        watched = []
    watched.append(True)
    try:
        result = mt5.order_send(request)
    except CallAbandoned:  # Nothing was sent.
        watched.pop()
        raise
    except Exception as exc:
        return None, {"operation": "order_send", "exception": type(exc).__name__}
    if result is not None:
        retcode = getattr(result, "retcode", None)
        # "No changes" counts as accepted: a late retry could undo what somebody has changed in the meantime.
        watched[-1] = (
            _retcode_is_accepted(mt5, retcode) or _ambiguous_trade_retcode(mt5, retcode)
            or retcode == getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
        )
    return result, _safe_last_error(mt5)


class MT5TradingGateway(MT5Gateway):
    """Small adapter boundary for trading execution helpers."""

    def __init__(
        self,
        *,
        adapter: Any,
        ensure_connection_impl: Callable[[], None],
        build_trade_preflight_impl: Optional[Callable[..., Dict[str, Any]]] = None,
        retcode_name_impl: Optional[Callable[[Any, Any], Optional[str]]] = None,
    ) -> None:
        super().__init__(
            adapter=adapter,
            ensure_connection_impl=ensure_connection_impl,
        )
        if build_trade_preflight_impl is None or retcode_name_impl is None:
            from .common import _build_trade_preflight, _retcode_name

            build_trade_preflight_impl = (
                build_trade_preflight_impl or _build_trade_preflight
            )
            retcode_name_impl = retcode_name_impl or _retcode_name
        self.build_trade_preflight_impl = build_trade_preflight_impl
        self.retcode_name_impl = retcode_name_impl

    def build_trade_preflight(
        self,
        *,
        account_info: Any = None,
        terminal_info: Any = None,
    ) -> Dict[str, Any]:
        return self.build_trade_preflight_impl(
            self.adapter,
            account_info=account_info,
            terminal_info=terminal_info,
        )

    def retcode_name(self, retcode: Any) -> Optional[str]:
        return self.retcode_name_impl(self.adapter, retcode)


def create_trading_gateway(
    gateway: Optional["MT5TradingGateway"] = None,
    *,
    adapter: Any = mt5_adapter,
    ensure_connection_impl: Optional[Callable[[], None]] = None,
) -> "MT5TradingGateway":
    if ensure_connection_impl is None:
        ensure_connection_impl = ensure_mt5_connection_or_raise

    if gateway is not None:
        return gateway

    return MT5TradingGateway(
        adapter=adapter,
        ensure_connection_impl=ensure_connection_impl,
    )


def trading_connection_error(
    gateway: Optional["MT5TradingGateway"] = None,
) -> Optional[Dict[str, Any]]:
    return mt5_connection_error(
        create_trading_gateway(gateway),
        operation="trading",
        needs_broker=True,
    )


def resolve_trading_symbol_request(
    request: Any,
    gateway: "MT5TradingGateway",
) -> tuple[Any, Optional[str]]:
    """Resolve a request's public symbol alias at the broker boundary.

    Canonical alphanumeric inputs already follow the public normalization
    policy and can proceed without an extra catalog read. Inputs containing
    separators or broker suffix punctuation require the connected broker
    catalog so an unambiguous alias can be resolved safely.
    """
    requested = str(getattr(request, "symbol", None) or "").strip()
    if not requested or requested.isalnum():
        return request, None

    try:
        gateway.ensure_connection()
        canonical, symbol_input = resolve_public_symbol(
            requested,
            gateway=gateway,
        )
    except Exception:
        # Preserve the normal tool-specific connection/error path.
        return request, None

    if canonical == requested:
        return request, symbol_input
    return request.model_copy(update={"symbol": canonical}), symbol_input
