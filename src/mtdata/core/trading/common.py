"""Shared trading support helpers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from ...bootstrap.settings import mt5_config
from ...utils.coercion import coerce_optional_bool, exact_integer
from ...utils.market_metadata import build_tick_freshness_context
from ...utils.mt5 import broker_now, broker_now_epoch
from ...utils.mt5_enums import account_trade_mode_name
from ...utils.quote import (
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ...utils.time import (
    as_utc,
    format_datetime_utc,
    format_epoch_utc,
    timeframe_bar_open_epoch,
)
from ...utils.utils import (
    _parse_end_datetime,
    _parse_start_datetime,
    validate_historical_range,
)
from . import validation
from .book import EndCall


def account_context_id(login: Any, server: Any) -> Optional[str]:
    """Stable non-secret identity for one login on one broker server."""
    login_text = str(login).strip() if login is not None else ""
    server_text = str(server).strip() if server is not None else ""
    if not login_text and not server_text:
        return None
    return hashlib.sha256(f"{login_text}\n{server_text}".encode("utf-8")).hexdigest()[:16]


def resolve_trade_quote_context(gateway: Any, symbol: str, *, now_epoch: Optional[float] = None) -> Dict[str, Any]:
    """Check both the displayed quote and the cached tick used for submission."""
    tick, source = resolve_quote_tick(
        gateway, symbol, now_epoch=broker_now_epoch() if now_epoch is None else now_epoch,
    )
    return build_trade_quote_context(
        symbol, tick, now_epoch=broker_now_epoch() if now_epoch is None else now_epoch, source_metadata=source,
    )


def build_trade_quote_context(
    symbol: str,
    tick: Any,
    *,
    now_epoch: Optional[float] = None,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build trust metadata for a quote used by a pre-trade calculation."""
    epoch_value = tick_epoch(tick)
    if epoch_value is None or epoch_value <= 0.0:
        out = {
            "quote_source": "mt5.symbol_info_tick",
            "quote_timezone": "UTC",
            "freshness_state": "unknown",
            "freshness_reason": "timestamp_unavailable",
            "usable_for_live_trading": False,
            "warning": "Quote timestamp is unavailable; live readiness cannot be verified.",
        }
        out.update(source_metadata or {})
        return enforce_quote_execution_readiness(
            out,
            bid=tick_value(tick, "bid"),
            ask=tick_value(tick, "ask"),
            quote_source_conflict=out.get("quote_source_conflict"),
        )

    wall_clock_epoch = (
        float(now_epoch)
        if now_epoch is not None
        else broker_now_epoch()
    )
    clock_context = validation._tick_clock_reference(
        tick,
        wall_clock_epoch=wall_clock_epoch,
    )
    current_epoch = float(clock_context["reference_epoch"])
    freshness = build_tick_freshness_context(
        symbol,
        tick_epoch=epoch_value,
        now_epoch=current_epoch,
    )
    out: Dict[str, Any] = {
        "quote_source": "mt5.symbol_info_tick",
        "quote_time": format_epoch_utc(epoch_value),
        "quote_time_epoch": epoch_value,
        "quote_timezone": "UTC",
    }
    for key in (
        "data_age_seconds",
        "freshness",
        "freshness_state",
        "freshness_reason",
        "data_stale",
        "live_max_age_seconds",
        "usable_for_live_trading",
        "usable_for_live_trading_basis",
        "market_status",
        "market_status_reason",
        "timestamp_ahead_of_wall_clock",
        "timestamp_in_future",
        "timestamp_skew_seconds",
        "timestamp_skew_tolerance_seconds",
        "timestamp_warning",
        "assumed_closure_start",
        "assumed_closure_end",
        "assumed_closure_seconds",
        "note",
    ):
        if freshness.get(key) is not None:
            out[key] = freshness[key]
    out.update(source_metadata or {})
    if clock_context.get("clock_reconciled") is True:
        out.update(
            {
                "clock_reconciled": True,
                "quote_clock_reference": clock_context["clock_reference"],
                "local_clock_lag_seconds": clock_context[
                    "local_clock_lag_seconds"
                ],
                "clock_reconciliation_limit_seconds": clock_context[
                    "clock_reconciliation_limit_seconds"
                ],
                "data_age_anchor": "broker_tick_reconciled_clock",
                "clock_reconciliation_note": (
                    "The workstation clock trails the synchronously acquired "
                    "broker tick; quote age was evaluated on the bounded broker "
                    "clock reference."
                ),
            }
        )
    return enforce_quote_execution_readiness(
        out,
        bid=tick_value(tick, "bid"),
        ask=tick_value(tick, "ask"),
        quote_source_conflict=out.get("quote_source_conflict"),
    )


@dataclass(frozen=True)
class TradePeriod:
    """The period of a request for past trades, in naive UTC.

    ``source`` is explicit_range, minutes_back, default_lookback, or ticket: everything that belongs to a ticket,
    whatever its age.
    """

    start: datetime
    end: datetime
    source: str
    minutes: Optional[int] = None  # its length, unless the request has a start
    until_now: bool = False

    @property
    def epochs(self) -> tuple[float, float]:
        """What to ask MetaTrader for. It searches by whole seconds, and a deal of this moment can be in the next one."""
        return as_utc(self.start).timestamp(), as_utc(self.end).timestamp() + 86_400 * self.until_now

    def describe(self) -> Dict[str, Any]:
        """What an answer says about it."""
        if self.source == "ticket":
            return {"period_source": self.source}
        out: Dict[str, Any] = {
            "period_start": format_datetime_utc(self.start), "period_end": format_datetime_utc(self.end),
            "period_source": self.source,
        }
        if self.minutes is not None:
            out["minutes_back_effective"] = self.minutes
        if self.source == "default_lookback":
            out["note"] = f"Without start or minutes_back, the period has {self.minutes // 1440} days."
        return out


def resolve_trade_period(request: Any, *, default_days: int, by_ticket: bool = False) -> TradePeriod:
    """Read start, end and minutes_back of a request. Raises EndCall if that is impossible.

    A period that is not over yet, such as today or this month, ends now. A start can also be "broker day".
    """
    now, first = broker_now(), request.start
    if first and re.fullmatch(r"broker[ _-]day", first.strip(), re.IGNORECASE):
        first = _start_of_broker_day(now)
    problem = validate_historical_range(first, request.end, now=now, until_now=True)
    if problem is None and request.start and request.minutes_back is not None:
        problem = {
            "success": False, "error": "Use either start or minutes_back, not both.", "error_code": "invalid_input",
        }
    if problem is not None:
        raise EndCall(problem)
    end, until_now = now.replace(tzinfo=None), True
    if request.end and (wanted := _parse_end_datetime(request.end, now=now)) < end:
        end, until_now = wanted, False
    if request.start:
        start = _parse_start_datetime(first, now=now)
        if start > end:  # A slow PC clock allows a start that is a few minutes ahead.
            raise EndCall({
                "success": False, "error": f"{format_datetime_utc(start)} is in the future, so there are no trades yet.",
                "error_code": "future_date_range",
            })
        return TradePeriod(start, end, "explicit_range", until_now=until_now)
    if by_ticket:
        return TradePeriod(datetime(1970, 1, 1), end, "ticket", until_now=until_now)
    given = request.minutes_back is not None
    minutes, source = (request.minutes_back, "minutes_back") if given else (default_days * 1440, "default_lookback")
    return TradePeriod(end - timedelta(minutes=minutes), end, source, minutes, until_now)


def _start_of_broker_day(now: datetime) -> str:
    """The last midnight on the broker's clock."""
    if mt5_config.get_server_tz() is None and not mt5_config.time_offset_minutes:
        raise EndCall({
            "success": False, "error_code": "invalid_datetime",
            "error": "The time zone of the broker is not known, so nobody can tell when its day began.",
            "remediation": "Set MT5_SERVER_TZ, which is America/New_York+7 for most forex brokers, or pass a start time.",
        })
    return format_epoch_utc(timeframe_bar_open_epoch(now.timestamp(), "D1"))


def _trade_mode_text(mt5: Any, account_info: Any) -> Optional[str]:
    return account_trade_mode_name(getattr(account_info, "trade_mode", None), gateway=mt5)


def _account_type_fields(trade_mode: Optional[str]) -> Dict[str, Any]:
    if trade_mode is None:
        return {
            "account_type": None,
            "is_demo": None,
            "is_live": None,
        }
    account_type = str(trade_mode)
    return {
        "account_type": account_type,
        "is_demo": account_type == "demo",
        "is_live": account_type == "real",
    }


def _retcode_name(mt5: Any, retcode: Any) -> Optional[str]:
    try:
        ret = exact_integer(retcode)
    except Exception:
        return None
    try:
        for attr in dir(mt5):
            if not attr.startswith("TRADE_RETCODE_"):
                continue
            try:
                if exact_integer(getattr(mt5, attr)) == ret:
                    return attr
            except Exception:
                continue
    except Exception:
        return None
    return None


def _build_trade_preflight(mt5: Any, account_info: Any = None, terminal_info: Any = None) -> Dict[str, Any]:
    """Summarize account and terminal execution readiness."""
    info = account_info if account_info is not None else None
    term = terminal_info if terminal_info is not None else None
    if info is None:
        try:
            info = mt5.account_info()
        except Exception:
            info = None
    if term is None:
        try:
            term = mt5.terminal_info()
        except Exception:
            term = None

    account_trade_allowed = coerce_optional_bool(getattr(info, "trade_allowed", None)) if info is not None else None
    account_trade_expert = coerce_optional_bool(getattr(info, "trade_expert", None)) if info is not None else None
    terminal_trade_allowed = coerce_optional_bool(getattr(term, "trade_allowed", None)) if term is not None else None
    terminal_tradeapi_disabled = coerce_optional_bool(getattr(term, "tradeapi_disabled", None)) if term is not None else None
    terminal_connected = coerce_optional_bool(getattr(term, "connected", None)) if term is not None else None

    hard_blockers: List[str] = []
    soft_blockers: List[str] = []
    if account_trade_allowed is False:
        hard_blockers.append("Account trading is disabled.")
    if account_trade_expert is False:
        hard_blockers.append("Expert trading is disabled for the account.")
    if terminal_trade_allowed is False:
        soft_blockers.append("Terminal AutoTrading is disabled.")
    if terminal_tradeapi_disabled is True:
        hard_blockers.append("Terminal API trading is disabled.")
    if terminal_connected is False:
        hard_blockers.append("Terminal is not connected.")

    for flag, label in (
        (account_trade_allowed, "Account trading permission"),
        (account_trade_expert, "Account expert trading permission"),
        (terminal_tradeapi_disabled, "Terminal API trading permission"),
        (terminal_connected, "Terminal connection status"),
    ):
        if flag is None:
            hard_blockers.append(f"{label} could not be verified.")
    if terminal_trade_allowed is None:
        soft_blockers.append("Terminal AutoTrading permission could not be verified.")

    auto_trading_enabled = terminal_trade_allowed is True and terminal_tradeapi_disabled is False

    all_blockers = hard_blockers + soft_blockers

    trade_mode = _trade_mode_text(mt5, info) if info is not None else None

    return {
        "server": getattr(info, "server", None) if info is not None else None,
        "company": getattr(info, "company", None) if info is not None else None,
        "trade_mode": trade_mode,
        **_account_type_fields(trade_mode),
        "trade_mode_raw": getattr(info, "trade_mode", None) if info is not None else None,
        "login": getattr(info, "login", None) if info is not None else None,
        "account_trade_allowed": account_trade_allowed,
        "account_trade_expert": account_trade_expert,
        "terminal_trade_allowed": terminal_trade_allowed,
        "terminal_tradeapi_disabled": terminal_tradeapi_disabled,
        "terminal_connected": terminal_connected,
        "community_account": coerce_optional_bool(getattr(term, "community_account", None)) if term is not None else None,
        "auto_trading_enabled": auto_trading_enabled,
        "execution_ready": len(hard_blockers) == 0,
        "execution_ready_strict": len(all_blockers) == 0,
        "execution_hard_blockers": hard_blockers,
        "execution_soft_blockers": soft_blockers,
        "execution_blockers": all_blockers,
    }


def terminal_problem(mt5: Any) -> Optional[Dict[str, Any]]:
    """Why the terminal could send nothing at present. Only previews ask. A live request goes out: the broker decides."""
    preflight = mt5.build_trade_preflight()
    if preflight.get("execution_ready_strict", True):
        return None
    return {
        "error": " ".join(preflight.get("execution_blockers") or ["The terminal is not ready to trade."]),
        "error_code": "execution_not_ready",
        "remediation": " ".join(_build_trade_preflight_guidance(preflight)),
    }


def _build_trade_preflight_guidance(preflight: Optional[Dict[str, Any]]) -> List[str]:
    """Translate preflight blockers into concise next-step guidance."""
    if not isinstance(preflight, dict):
        return []

    blockers = [str(item).strip() for item in preflight.get("execution_blockers") or [] if str(item).strip()]
    guidance: List[str] = []

    if "Terminal AutoTrading is disabled." in blockers:
        guidance.append("Enable AutoTrading in the MT5 terminal toolbar, then retry the order.")
    if "Terminal API trading is disabled." in blockers:
        guidance.append(
            "In MT5, open Tools > Options > Expert Advisors and enable algorithmic/API trading."
        )
    if "Terminal is not connected." in blockers:
        guidance.append("Reconnect the MT5 terminal to the broker server before placing orders.")
    if "Expert trading is disabled for the account." in blockers:
        guidance.append("Use an account that permits expert trading, or ask the broker to enable it.")
    if "Account trading is disabled." in blockers:
        guidance.append("Check the account permissions/status with the broker before retrying.")

    if guidance:
        return guidance

    if blockers:
        return ["Review the returned preflight blockers and resolve them before retrying the order."]
    return []
