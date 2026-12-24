"""What the tools that find price levels share: the live price, bars, and errors that say what to do."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mtdata.shared.error_envelope import build_error_payload

from ..forecast.common import fetch_history as _fetch_history
from ..services.data_service import NoHistory
from ..shared.constants import TIMEFRAME_MAP
from ..shared.validators import invalid_timeframe_error
from ..utils.coercion import exact_integer, finite_real, round_finite
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import (
    MT5ConnectionError,
    symbol_candle_price_basis,
    symbol_price_digits_optional,
    symbol_price_point,
)
from ..utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    positive_quote_value,
    resolve_quote_tick,
    tick_value,
)
from ..utils.quote import (
    tick_epoch as quote_tick_epoch,
)
from ..utils.time import format_epoch_utc, format_observation_utc

_UNUSABLE_QUOTE = {
    "future_timestamp": "its time lies in the future",
    "market_closed": "the market is closed",
    "stale_age": "it is too old",
    "quote_age_exceeds_live_threshold": "it is a few seconds too old",
}


class WrongSetting(ValueError):
    """A parameter that cannot be used as given."""

    def __init__(self, parameter: str, message: str, remediation: Optional[str] = None):
        super().__init__(message)
        self.parameter = parameter
        self.remediation = remediation


def whole_number(name: str, raw: Any, lowest: int = 1, highest: Optional[int] = None) -> int:
    try:
        number = exact_integer(raw)
    except ValueError:
        number = lowest - 1
    if number < lowest or (highest is not None and number > highest):
        limit = "" if highest is None else f" and <= {highest}"
        raise WrongSetting(name, f"{name} must be an integer >= {lowest}{limit}.")
    return number


def non_negative(name: str, raw: Any) -> Optional[float]:
    """Return the number; None stays None."""
    number = None if raw is None else finite_real(raw)
    if raw is not None and (number is None or number < 0):
        raise WrongSetting(name, f"{name} must be a finite number >= 0.")
    return number


def known_timeframe(name: str, raw: Any) -> str:
    timeframe = str(raw or "").strip().upper()
    if timeframe not in TIMEFRAME_MAP:
        raise WrongSetting(name, invalid_timeframe_error(raw, TIMEFRAME_MAP))
    return timeframe


def live_price(gateway: Any, symbol: str, info: Any) -> Dict[str, Any]:
    """Read the live price on the side that the bars show, or say why it cannot be used.

    MetaTrader draws bars from bid prices, or from trades for some symbols, so levels
    found in these bars are prices of the same kind.
    """
    now_epoch = datetime.now(timezone.utc).timestamp()
    tick, source = resolve_quote_tick(gateway, symbol, now_epoch=now_epoch)
    epoch = quote_tick_epoch(tick)
    bid, ask = tick_value(tick, "bid"), tick_value(tick, "ask")
    context = {
        **build_tick_freshness_context(symbol, tick_epoch=epoch, now_epoch=now_epoch, item="reference quote"),
        **source,
    }
    enforce_quote_execution_readiness(
        context, bid=bid, ask=ask, quote_source_conflict=source.get("quote_source_conflict"),
        point=symbol_price_point(info),
    )
    side = "last" if symbol_candle_price_basis(info) == "last_trade" else "bid"
    price = positive_quote_value(tick_value(tick, side))
    if price is None or context.get("usable_for_live_trading") is not True:
        reason = _UNUSABLE_QUOTE.get(str(context.get("freshness_reason"))) or context.get("warning")
        return {"rejected": str(reason).rstrip(".") if epoch is not None and reason else "there is none"}
    metrics, digits = compute_spread_metrics(bid, ask), symbol_price_digits_optional(info)
    return {
        "price": price,
        "source": f"live_tick_{side}",
        "as_of": format_observation_utc(epoch),
        "spread": metrics["spread"] if digits is None else round_finite(metrics["spread"], digits),
        "sides": {"bid": bid, "ask": ask, "mid": metrics["mid"], "last": tick_value(tick, "last")},
    }


def reference_price(
    live: Dict[str, Any], close: float, closed_epoch: float,
) -> tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Choose the price that distances start from: the live one, or else the last close."""
    if live.get("price") is not None:
        return live["price"], {
            "current_price": live["price"],
            "current_price_source": live["source"],
            "current_price_as_of": live["as_of"],
            "spread": live["spread"],
        }, []
    warnings = [{
        "code": "reference_price_fallback_last_close",
        "message": (
            f"The last close stands in for the current price, because the live quote was not used: {live['rejected']}."
        ),
    }] if "rejected" in live else []
    return close, {
        "current_price": close,
        "current_price_source": "last_completed_bar_close",
        "current_price_as_of": format_epoch_utc(closed_epoch),
    }, warnings


def load_bars(symbol: str, timeframe: str, count: int, **window: Any) -> tuple[Any, List[Dict[str, Any]]]:
    """Return the newest complete bars of the window and what the loader warns about."""
    bars = _fetch_history(symbol, timeframe, count, **window)
    if bars.empty:
        raise NoHistory(f"{symbol} has no complete {timeframe} bar in this period.")
    return bars, [
        {"code": "history_quality", "timeframe": timeframe, "message": text}
        for text in bars.attrs.get("warnings", [])
    ]


def level_error(operation: str, exc: Exception) -> Dict[str, Any]:
    """Say what failed and what to do about it."""
    if isinstance(exc, WrongSetting):
        return build_error_payload(
            str(exc), code="invalid_parameter", operation=operation, details={"parameter": exc.parameter},
            remediation=exc.remediation,
        )
    if isinstance(exc, NoHistory):
        code = "no_data"
        remediation = "Choose a longer period in which the symbol was traded, or leave out start and end."
    elif isinstance(exc, MT5ConnectionError):
        code, remediation = "mt5_connection_error", None
    elif isinstance(exc, RuntimeError):
        code = "history_unavailable"
        remediation = (
            "Fix the cause named in the error. If MetaTrader is still loading bars, try again in a few seconds."
        )
    else:
        code, remediation = "tool_error", None
    return build_error_payload(str(exc), code=code, operation=operation, remediation=remediation)
