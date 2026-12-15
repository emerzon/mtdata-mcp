"""Trading-specific MT5 gateway helpers."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from ...utils.mt5 import (
    ensure_mt5_connection_or_raise,
    mt5_adapter,
    resolve_public_symbol,
)
from ..mt5_gateway import MT5Gateway, mt5_connection_error
from .validation import _safe_last_error


def send_order_once(mt5: Any, request: Dict[str, Any]) -> tuple[Any, Any]:
    """Preserve the ambiguous-send path if the adapter loses the reply."""
    try:
        result = mt5.order_send(request)
    except Exception as exc:
        return None, {"operation": "order_send", "exception": type(exc).__name__}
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
