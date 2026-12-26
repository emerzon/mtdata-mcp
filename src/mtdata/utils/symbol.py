import re
from typing import Any

from ..shared.symbol_catalog import (
    _clean_broker_text,
    _extract_group_path,
    _symbol_search_sort_key,
    match_symbol_infos,
)
from ..shared.symbols import normalize_equity_provider_symbol
from .market_metadata import build_tick_freshness_context
from .quote import (
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)


def looks_like_invalid_symbol_error(message: str, symbol: str = "") -> bool:
    """Return whether a downstream error message looks like an unknown symbol."""
    text = str(message or "").lower()
    if "symbol" not in text:
        return False
    symbol_text = str(symbol or "").strip().lower()
    if symbol_text and symbol_text not in text:
        return False
    return any(
        phrase in text
        for phrase in (
            "not found",
            "not available",
            "unavailable",
            "unknown symbol",
        )
    )


def symbol_suggestions_from_gateway(
    gateway: Any,
    query: str,
    *,
    limit: int = 5,
) -> list[dict[str, str]]:
    """Return one canonical ordered broker-symbol suggestion shape."""
    text = str(query or "").strip()
    if not text:
        return []
    try:
        symbols = list(gateway.symbols_get() or [])
    except Exception:
        return []

    matches = match_symbol_infos(
        symbols,
        text,
        limit=limit,
        group_of=_extract_group_path,
        sort_key=lambda info: _symbol_search_sort_key(info, text, "auto"),
    )
    suggestions: list[dict[str, str]] = []
    for info in matches:
        symbol = str(getattr(info, "name", "") or "").strip()
        if not symbol:
            continue
        suggestion = {"symbol": symbol}
        description = _clean_broker_text(str(getattr(info, "description", "") or "")).strip()
        group = _clean_broker_text(_extract_group_path(info))
        if description:
            suggestion["description"] = description
        if group and group != "Unknown":
            suggestion["group"] = group
        suggestions.append(suggestion)
    return suggestions


def find_live_extended_session_symbols(
    gateway: Any,
    requested_symbol: str,
    *,
    limit: int = 3,
) -> list[dict[str, str]]:
    """Find executable extended-session siblings for a symbol."""
    from .mt5 import (  # utils.mt5 needs this module
        _symbol_ready_guard,
        broker_now_epoch,
    )

    requested = str(requested_symbol or "").strip()
    if not requested or gateway is None:
        return []
    try:
        symbol_infos = list(gateway.symbols_get() or [])
    except Exception:
        return []

    def _ticker(name: str) -> str:
        """Return the bare ticker, for example TSLA for TSLA.NAS-24."""
        return normalize_equity_provider_symbol(re.sub(r"[._-]24(?:[/_]?[57]|HR?)?$", "", name.upper()))

    now_epoch = broker_now_epoch()
    matches: list[dict[str, str]] = []
    for info in symbol_infos:
        name = str(getattr(info, "name", "") or "").strip()
        if not name or name.casefold() == requested.casefold():
            continue
        descriptor = " ".join(
            str(getattr(info, field, "") or "").upper()
            for field in ("name", "description", "path")
        )
        is_extended = any(
            marker in descriptor for marker in ("-24", "24HR", "24/5", "24H")
        )
        if not is_extended or _ticker(name) != _ticker(requested):
            continue
        try:
            with _symbol_ready_guard(name, info, gateway=gateway) as (error, _info):
                if error:
                    continue
                resolved_tick, quote_meta = resolve_quote_tick(
                    gateway,
                    name,
                    now_epoch=now_epoch,
                )
            freshness = build_tick_freshness_context(
                name,
                tick_epoch=tick_epoch(resolved_tick),
                now_epoch=now_epoch,
                item="tick",
                symbol_info=info,
            )
            freshness.update(quote_meta)
            enforce_quote_execution_readiness(
                freshness,
                bid=tick_value(resolved_tick, "bid"),
                ask=tick_value(resolved_tick, "ask"),
                quote_source_conflict=quote_meta.get("quote_source_conflict"),
            )
        except Exception:
            continue
        if freshness.get("usable_for_live_trading") is not True:
            continue
        matches.append(
            {
                "symbol": name,
                "session_type": "extended_24h",
                "quote_tool": "market_ticker",
            }
        )
        if len(matches) >= max(1, int(limit)):
            break
    return matches
