from __future__ import annotations

import weakref
from typing import Any, Dict, List, Optional

from .coercion import exact_integer

_ABBREVIATIONS = {"SL", "TP", "SO", "IOC", "FOK", "BOC", "GTC", "EA", "DMA"}
# Keyed weakly by module so a recycled id() can never serve stale constants
# from a previous (already collected) module instance.
_PREFIX_CONSTANTS_CACHE: "weakref.WeakKeyDictionary[Any, Dict[str, Dict[int, str]]]" = (
    weakref.WeakKeyDictionary()
)
_CANONICAL_ENUM_NAMES: Dict[str, Dict[int, str]] = {
    "SYMBOL_TRADE_EXECUTION_": {
        0: "SYMBOL_TRADE_EXECUTION_REQUEST",
        1: "SYMBOL_TRADE_EXECUTION_INSTANT",
        2: "SYMBOL_TRADE_EXECUTION_MARKET",
        3: "SYMBOL_TRADE_EXECUTION_EXCHANGE",
    },
    "DEAL_TYPE_": {  # The package calls them DEAL_DIVIDEND and so on, without TYPE.
        15: "DEAL_TYPE_DIVIDEND",
        16: "DEAL_TYPE_DIVIDEND_FRANKED",
        17: "DEAL_TYPE_TAX",
    },
}


def mt5_enum_code(value: Any) -> Optional[int]:
    """MT5 enumerations and flag sets fit in a signed or unsigned 32-bit field."""
    try:
        code = exact_integer(value)
    except ValueError:
        return None
    return code if -(2**31) <= code < 2**32 else None


def symbol_filling_modes(value: Any) -> list[str]:
    """Decode the SYMBOL_FILLING_MODE flags, distinct from ORDER_FILLING_* codes."""
    mask = mt5_enum_code(value)
    if mask is None or mask < 0:
        return []
    return [name for bit, name in ((1, "FOK"), (2, "IOC"), (4, "BOC")) if mask & bit]


def _enum_token(value: Any) -> str:
    return "_".join(value.upper().replace("_", " ").replace("-", " ").split()) if isinstance(value, str) else ""


def _trade_mode_code_name(
    gateway: Any, code: int, prefix: str, names: tuple[str, ...],
) -> Optional[str]:
    # Some adapters omit these constants. Use the standard MT5 enumeration
    # only for missing entries, never over an explicit broker mapping.
    fallback = None
    for standard, name in enumerate(names):
        declared = mt5_enum_code(getattr(gateway, prefix + name.upper(), None))
        if declared == code:
            return name
        if declared is None and standard == code:
            fallback = name
    return fallback


def symbol_trade_mode_name(gateway: Any, value: Any) -> Optional[str]:
    """Resolve an exact SYMBOL_TRADE_MODE code or label, including close-only."""
    prefix = "SYMBOL_TRADE_MODE_"
    names = ("DISABLED", "LONGONLY", "SHORTONLY", "CLOSEONLY", "FULL")
    code = mt5_enum_code(value)
    if code is None:
        token = _enum_token(value).removeprefix(prefix).replace("_ONLY", "ONLY")
        return token if token in names else None
    return _trade_mode_code_name(gateway, code, prefix, names)


_NEW_POSITIONS = {"FULL": "both", "LONGONLY": "long", "SHORTONLY": "short", "CLOSEONLY": "close_only", "DISABLED": "none"}


def allowed_direction(gateway: Any, trade_mode: Any) -> Optional[str]:
    """Which new positions the broker allows: both, long, short, close_only or none. None if it does not say."""
    return _NEW_POSITIONS.get(symbol_trade_mode_name(gateway, trade_mode))


def account_trade_mode_name(value: Any, *, gateway: Any = None) -> Optional[str]:
    """Decode account modes separately from symbol trading permissions."""
    names = ("demo", "contest", "real")
    if isinstance(value, str):
        label = value.strip().lower()
        return label if label in names else None
    code = mt5_enum_code(value)
    if code is None:
        return None
    return _trade_mode_code_name(gateway, code, "ACCOUNT_TRADE_MODE_", names)


def deal_entry_action(value: Any) -> Optional[str]:
    """Interpret only complete MT5 deal entry codes or labels."""
    code = mt5_enum_code(value)
    if code is not None:
        return {0: "open", 1: "close", 2: "reverse", 3: "close_by"}.get(code)
    token = _enum_token(value).removeprefix("DEAL_ENTRY_")
    return {
        "IN": "open", "OUT": "close", "INOUT": "reverse", "IN_OUT": "reverse", "OUT_BY": "close_by",
    }.get(token)


def trade_direction(value: Any, *, orders: bool = False) -> Optional[str]:
    """Cancelled deals and unrecognized type suffixes are not executed fills."""
    code = mt5_enum_code(value)
    if code is not None:
        if 0 <= code <= (7 if orders else 1):
            return "SELL" if code % 2 else "BUY"
        return None
    token = _enum_token(value).removeprefix("ORDER_TYPE_" if orders else "DEAL_TYPE_")
    side, _, suffix = token.partition("_")
    if side in ("BUY", "SELL") and (not suffix or (orders and suffix in ("LIMIT", "STOP", "STOP_LIMIT"))):
        return side
    return None


def _prettify_constant_name(name: str, prefix: str) -> str:
    raw = str(name)
    if raw.startswith(prefix):
        raw = raw[len(prefix):]
    if not raw:
        return raw
    tokens = [tok for tok in raw.split("_") if tok]
    if not tokens:
        return raw
    words: List[str] = []
    for token in tokens:
        upper = token.upper()
        if upper in _ABBREVIATIONS:
            words.append(upper)
        else:
            words.append(token.capitalize())
    return " ".join(words)


def _constants_by_prefix(mt5_module: Any, prefix: str) -> Dict[int, str]:
    prefix = str(prefix)
    per_module: Optional[Dict[str, Dict[int, str]]] = None
    try:
        per_module = _PREFIX_CONSTANTS_CACHE.get(mt5_module)
        if per_module is None:
            per_module = {}
            _PREFIX_CONSTANTS_CACHE[mt5_module] = per_module
    except TypeError:
        per_module = None
    if per_module is not None:
        cached = per_module.get(prefix)
        if cached is not None:
            return cached
    out: Dict[int, str] = {}
    sources = [mt5_module]
    adapter = getattr(mt5_module, "adapter", None)
    if adapter is not None:
        sources.append(adapter)
    for source in sources:
        for attr in dir(source):
            if not str(attr).startswith(prefix):
                continue
            try:
                value = getattr(source, attr)
            except Exception:
                continue
            if isinstance(value, int) and not isinstance(value, bool):
                out[int(value)] = str(attr)
    if per_module is not None:
        per_module[prefix] = out
    return out


def decode_mt5_enum_label(mt5_module: Any, value: Any, *, prefix: str) -> Optional[str]:
    code = mt5_enum_code(value)
    if code is None:
        return None
    canonical = (_CANONICAL_ENUM_NAMES.get(prefix) or {}).get(code)
    if canonical:
        return _prettify_constant_name(canonical, prefix)
    mapping = _constants_by_prefix(mt5_module, prefix)
    name = mapping.get(code)
    if not name:
        return None
    return _prettify_constant_name(name, prefix)


def decode_mt5_bitmask_labels(mt5_module: Any, value: Any, *, prefix: str) -> List[str]:
    code = mt5_enum_code(value)
    if code is None or code < 0:
        return []
    mapping = _constants_by_prefix(mt5_module, prefix)
    if not mapping:
        return []

    labels: List[str] = []
    for flag, name in sorted(mapping.items(), key=lambda item: item[0]):
        if flag <= 0:
            continue
        if (code & flag) == flag:
            labels.append(_prettify_constant_name(name, prefix))

    # Fallback for non-bitmask enums represented as a single integer value.
    if not labels and code in mapping:
        labels.append(_prettify_constant_name(mapping[code], prefix))
    return labels
