"""Symbol category, currency, search ranking, and suggestion helpers."""

import re
from difflib import SequenceMatcher
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
)

from ..utils.coercion import coerce_optional_bool
from .error_envelope import build_error_payload
from .symbols import (
    CRYPTO_QUOTE_CODES,
    CRYPTO_SYMBOL_HINTS,
    is_probably_crypto_symbol,
    is_probably_forex_symbol,
)
from .symbols import FOREX_CURRENCY_CODES as _FOREX_CURRENCY_CODES


def _normalize_symbol_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


_REVERSE_SYMBOL_MIN_LEN = 4
_FUZZY_SYMBOL_RATIO = 0.8


def catalog_symbol_name_matches_query(
    name: str,
    query: str,
    *,
    fuzzy: bool = False,
) -> bool:
    """Match a catalog symbol to a typed query, including suffix-style typos.

    Exact and forward substring matches stay first. Reverse substring covers
    broker-suffix typos such as ``EURUSD1`` → ``EURUSD``. Optional fuzzy
    matching is reserved for suggestion lists, not live search results.
    """
    name_text = str(name or "")
    query_text = str(query or "").strip()
    if not name_text or not query_text:
        return False
    if query_text.upper() in name_text.upper():
        return True
    name_token = _normalize_symbol_token(name_text)
    query_token = _normalize_symbol_token(query_text)
    if not name_token or not query_token:
        return False
    if len(name_token) >= _REVERSE_SYMBOL_MIN_LEN and name_token in query_token:
        return True
    if (
        fuzzy
        and SequenceMatcher(None, query_token, name_token).ratio() >= _FUZZY_SYMBOL_RATIO
    ):
        return True
    return False


def symbol_shorthand_rank(symbol: Any, query: str) -> int:
    """Prefer an exact crypto base/quote pair for common base shorthands."""
    query_text = re.sub(r"[^A-Z0-9]", "", str(query or "").upper())
    if query_text not in CRYPTO_SYMBOL_HINTS:
        return 0
    symbol_text = re.sub(
        r"[^A-Z0-9]",
        "",
        str(getattr(symbol, "name", "") or "").upper(),
    )
    tail = symbol_text[len(query_text) :] if symbol_text.startswith(query_text) else ""
    return 0 if tail in CRYPTO_QUOTE_CODES else 1


def market_watch_visibility(symbol: Any) -> Optional[bool]:
    """A missing or malformed broker flag is not evidence of visibility."""
    return coerce_optional_bool(getattr(symbol, "visible", None))


def _normalize_group_path_query(value: str) -> str:
    text = str(value or "").strip().replace("/", "\\")
    text = re.sub(r"\\+", r"\\", text)
    return text.strip("\\")


def _extract_group_path(sym) -> str:
    """Extract pure group path from a symbol, stripping the symbol name if present.

    MT5 sometimes reports `symbol.path` including the symbol at the tail. This trims the
    last component when it equals the symbol name (case-insensitive).
    """
    raw = getattr(sym, 'path', '') or ''
    name = getattr(sym, 'name', '') or ''
    if not raw:
        return 'Unknown'
    parts = _normalize_group_path_query(raw).split('\\')
    tail = parts[-1] if parts else ""
    tail_norm = _normalize_symbol_token(tail)
    name_norm = _normalize_symbol_token(name)
    tail_matches_symbol = bool(
        tail
        and name
        and (
            tail.lower() == name.lower()
            or tail_norm == name_norm
            or (
                len(name_norm) >= 3
                and tail_norm.startswith(name_norm)
                and any(sep in tail for sep in (".", "-", "_"))
            )
        )
    )
    if parts and tail_matches_symbol:
        parts = parts[:-1]
    group = '\\'.join(parts).strip('\\')
    return group or 'Unknown'


def match_symbol_infos(
    symbols: Sequence[Any],
    query: str,
    *,
    limit: int = 5,
    group_of: Optional[Callable[[Any], str]] = None,
    sort_key: Optional[Callable[[Any], Any]] = None,
) -> list[Any]:
    """Return symbol infos whose name/description/group contain ``query``."""
    text = str(query or "").strip()
    if not text:
        return []
    query_upper = text.upper()
    query_token = _normalize_symbol_token(text)
    query_tokens = {query_token}
    # Crypto venues commonly publish USD pairs when users search for the
    # equivalent USDT convention. This is suggestion-only, never auto-resolution.
    if query_token.endswith("usdt") and len(query_token) > 4:
        query_tokens.add(f"{query_token[:-4]}usd")
    matches: list[Any] = []
    for info in symbols:
        name = str(getattr(info, "name", "") or "")
        description = str(getattr(info, "description", "") or "")
        if group_of is not None:
            group = str(group_of(info) or "")
        else:
            group = str(getattr(info, "path", "") or "")
        searchable = f"{name} {description} {group}"
        searchable_token = _normalize_symbol_token(searchable)
        if (
            query_upper in searchable.upper()
            or any(token and token in searchable_token for token in query_tokens)
            or catalog_symbol_name_matches_query(name, text, fuzzy=True)
        ):
            matches.append(info)
    if sort_key is None:
        matches.sort(
            key=lambda info: (
                _normalize_symbol_token(str(getattr(info, "name", "") or ""))
                not in query_tokens,
                not any(
                    _normalize_symbol_token(str(getattr(info, "name", "") or "")).startswith(token)
                    for token in query_tokens
                ),
                symbol_shorthand_rank(info, text),
                str(getattr(info, "name", "") or "").casefold(),
            )
        )
    else:
        matches.sort(key=sort_key)
    return list(matches[: max(1, int(limit))])



def _clean_broker_text(value: Any) -> Any:
    """Replace invalid Unicode surrogate code points in broker metadata."""
    if not isinstance(value, str):
        return value
    return re.sub(r"[\ud800-\udfff]", "\ufffd", value)


_FOREX_SEARCH_PAIR_PRIORITY = {
    pair: idx
    for idx, pair in enumerate(
        (
            "EURUSD",
            "GBPUSD",
            "USDJPY",
            "USDCHF",
            "AUDUSD",
            "USDCAD",
            "NZDUSD",
            "EURGBP",
            "EURJPY",
            "EURCHF",
            "EURAUD",
            "EURCAD",
            "GBPJPY",
            "GBPCHF",
        )
    )
}

_SYMBOL_DEFAULT_CATEGORY_PRIORITY = {
    "indices": 2,
    "commodities": 3,
    "crypto": 4,
    "stocks": 5,
    "etfs": 6,
    "bonds": 7,
    "other": 8,
}

def _case_insensitive_sort_key(value: Any) -> tuple[str, str]:
    text = str(value or "").strip()
    return text.casefold(), text

def _normalize_symbol_search_term(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    pair_match = re.fullmatch(r"([A-Za-z]{2,5})\s*/\s*([A-Za-z]{2,5})", text)
    if pair_match:
        return f"{pair_match.group(1)}{pair_match.group(2)}".upper()
    return text


_SYMBOL_SEARCH_MODES = frozenset(
    {"auto", "name", "description", "group", "exact", "all"}
)

_SYMBOL_SEARCH_FIELDS: Dict[str, List[str]] = {
    "auto": ["symbol", "description", "group"],
    "name": ["symbol"],
    "description": ["description"],
    "group": ["group"],
    "exact": ["symbol"],
    "all": ["symbol", "description", "group"],
}

_SYMBOL_SEARCH_REASON_RANK: Dict[str, int] = {
    "exact_name": 0,
    "name_prefix": 1,
    "name_contains": 2,
    "description_contains": 3,
    "group_contains": 4,
    "matched": 9,
}

_METAL_SEARCH_ALIASES = {
    "GOLD": "XAU",
    "XAU": "XAU",
    "SILVER": "XAG",
    "XAG": "XAG",
}

_METAL_QUOTE_PRIORITY = {
    "USD": 0,
    "EUR": 1,
    "GBP": 2,
    "JPY": 3,
    "CHF": 4,
    "AUD": 5,
    "CAD": 6,
}

_SYMBOL_CATEGORY_ALIASES = {
    "fx": "forex",
    "forex": "forex",
    "crypto": "crypto",
    "cryptos": "crypto",
    "index": "indices",
    "indices": "indices",
    "commodity": "commodities",
    "commodities": "commodities",
    "stock": "stocks",
    "stocks": "stocks",
    "equity": "stocks",
    "equities": "stocks",
    "bond": "bonds",
    "bonds": "bonds",
    "etf": "etfs",
    "etfs": "etfs",
}

_SYMBOL_CATEGORY_CHOICES = (
    "forex",
    "crypto",
    "indices",
    "commodities",
    "stocks",
    "bonds",
    "etfs",
)


def _normalize_symbol_category_filter(value: Optional[str]) -> Optional[str]:
    text = str(value or "").strip().lower().replace("-", "_")
    if not text:
        return None
    return _SYMBOL_CATEGORY_ALIASES.get(text)


def _invalid_symbol_category_error(category: Any, *, operation: str) -> Dict[str, Any]:
    return build_error_payload(
        (
            "category must be one of forex, crypto, indices, "
            "commodities, stocks, bonds, or etfs."
        ),
        code="invalid_category",
        operation=operation,
        details={"parameter": "category", "received": category},
        valid_values={"category": list(_SYMBOL_CATEGORY_CHOICES)},
        remediation="Pass a canonical category such as forex, crypto, or stocks.",
    )


def _symbol_name_letters(symbol: Any) -> str:
    return re.sub(r"[^A-Z]", "", str(getattr(symbol, "name", "") or "").upper())

def _symbol_forex_pair(symbol: Any) -> Optional[str]:
    pair = _symbol_name_letters(symbol)[:6]
    if len(pair) == 6 and is_probably_forex_symbol(pair):
        return pair
    return None

# What words in the broker's group and description say about an instrument. The first line that fits counts, because
# groups are called "Stock Indices", "Stocks\\Energy" or "Forex\\Metals".
_CATEGORY_WORDS = {
    "etfs": {"etf", "etfs", "etn", "etns"},
    "indices": {"index", "indices", "indexes"},
    "stocks": {
        "stock", "stocks", "share", "shares", "equity", "equities", "adr",
        "inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc",
    },
    "bonds": {"bond", "bonds", "treasury", "treasuries", "bund", "gilt"},
    "crypto": {"crypto", "cryptos", "cryptocurrency", "cryptocurrencies", "bitcoin", "ethereum"},
    "commodities": {
        "commodity", "commodities", "metal", "metals", "energy", "energies", "oil", "crude", "brent", "wti", "gas",
        "gold", "silver", "copper", "platinum", "palladium", "softs", "agriculture", "agricultural", "grains",
    },
    "forex": {"forex", "fx"},
}  # fmt: skip
_STOCK_EXCHANGES = {"nyse", "nasdaq", "amex", "arca", "bats", "lse", "xetra", "euronext"}
_INDEX_NAMES = {"nasdaq", "dow", "dax", "ftse", "nikkei", "stoxx"}
_METAL_CODES = {"XAU", "XAG", "XPT", "XPD", "XCU"}


def _group_words(group: str) -> set[str]:
    """Return the words of a group in small letters, also those of names such as StockCFDs, SharesUS or USShares."""
    inner_starts = (r"(?<=[a-z])(?=[A-Z])", r"(?<=[A-Z])(?=[A-Z][a-z])")
    spaced = " ".join([group, *(re.sub(start, " ", group) for start in inner_starts)])
    return set(re.findall(r"[a-z0-9]+", spaced.casefold()))


def _category_of_words(words: set[str]) -> Optional[str]:
    return next((category for category, known in _CATEGORY_WORDS.items() if words & known), None)


def _symbol_category(symbol: Any) -> str:
    """Tell the kind of an instrument from the broker's group, else from its name, else from its description."""
    name = str(getattr(symbol, "name", "") or "")
    group = _group_words(_extract_group_path(symbol))
    about = set(re.findall(r"[a-z0-9]+", f"{name} {getattr(symbol, 'description', '') or ''}".casefold()))
    category = _category_of_words(group) or ("stocks" if group & _STOCK_EXCHANGES else None)
    if category == "stocks" and about & _CATEGORY_WORDS["etfs"]:
        return "etfs"
    if category is not None:
        return category
    if _symbol_forex_pair(symbol):
        return "forex"
    if is_probably_crypto_symbol(name):
        return "crypto"
    if _symbol_name_letters(symbol)[:3] in _METAL_CODES:
        return "commodities"
    return _category_of_words(about) or ("indices" if about & _INDEX_NAMES else "other")


def _symbol_group_matches(symbol: Any, group_filter: Optional[str]) -> bool:
    if not group_filter:
        return True
    group_path = _normalize_group_path_query(_extract_group_path(symbol))
    return group_filter.casefold() in group_path.casefold()

def _symbol_currency_match_basis(
    symbol: Any,
    currency_filter: Optional[str],
) -> Optional[str]:
    if not currency_filter:
        return "not_filtered"
    target = currency_filter.upper()
    for attr in ("currency_base", "currency_profit", "currency_margin"):
        value = str(getattr(symbol, attr, "") or "").upper()
        if value == target:
            return f"reported_{attr.removeprefix('currency_')}"
    inferred_base = _infer_symbol_base_from_name(
        getattr(symbol, "name", ""),
        getattr(symbol, "currency_profit", ""),
    )
    if _symbol_category(symbol) == "crypto" and inferred_base == target:
        return "inferred_base_from_crypto_pair"
    return None

def _symbol_currency_matches(symbol: Any, currency_filter: Optional[str]) -> bool:
    return _symbol_currency_match_basis(symbol, currency_filter) is not None

def _currency_filter_basis_summary(rows: List[Dict[str, Any]]) -> str:
    bases = {
        str(row.get("currency_match_basis") or "")
        for row in rows
        if row.get("currency_match_basis")
    }
    if not bases:
        return "no_returned_matches"
    if all(basis.startswith("reported_") for basis in bases):
        return "broker_reported_currency"
    if all(basis.startswith("inferred_") for basis in bases):
        return "asset_aware_inference"
    return "mixed_reported_and_inferred"

def _symbol_search_match_reason(symbol: Any, search_term: str, search_mode: str) -> str:
    query = search_term.casefold()
    name = str(getattr(symbol, "name", "") or "")
    description = str(getattr(symbol, "description", "") or "")
    group = str(_extract_group_path(symbol) or "")
    name_folded = name.casefold()

    if search_mode == "exact":
        return "exact_name"
    if search_mode in {"auto", "all", "name"} and name_folded == query:
        return "exact_name"
    if search_mode in {"auto", "all", "name"}:
        if name_folded.startswith(query):
            return "name_prefix"
        if query in name_folded:
            return "name_contains"
    if search_mode in {"auto", "all", "description"} and query in description.casefold():
        return "description_contains"
    if search_mode in {"auto", "all", "group"} and query in group.casefold():
        return "group_contains"
    return "matched"

def _symbol_search_sort_key(
    symbol: Any,
    search_term: str,
    search_mode: str,
) -> tuple[int, int, int, int, str, str]:
    reason = _symbol_search_match_reason(symbol, search_term, search_mode)
    metal_rank = _symbol_search_metal_rank(symbol, search_term)
    forex_rank = _symbol_search_forex_rank(symbol, search_term)
    reason_rank = _SYMBOL_SEARCH_REASON_RANK.get(reason, 9)
    if forex_rank < 100 or metal_rank < 100:
        reason_rank = min(reason_rank, _SYMBOL_SEARCH_REASON_RANK["name_prefix"])
    return (
        reason_rank,
        metal_rank,
        forex_rank,
        symbol_shorthand_rank(symbol, search_term),
        *_case_insensitive_sort_key(getattr(symbol, "name", "")),
    )

def _symbol_search_forex_rank(symbol: Any, search_term: str) -> int:
    query = re.sub(r"[^A-Z]", "", str(search_term or "").upper())
    if len(query) != 3 or query not in _FOREX_CURRENCY_CODES:
        return 100
    pair = _symbol_forex_pair(symbol)
    if not pair or query not in (pair[:3], pair[3:]):
        return 100
    return _FOREX_SEARCH_PAIR_PRIORITY.get(pair, 50)

def _symbol_default_list_sort_key(symbol: Any) -> tuple[int, int, str, str]:
    """Rank a no-filter symbol overview without fetching live market data."""
    pair = _symbol_forex_pair(symbol)
    if pair in _FOREX_SEARCH_PAIR_PRIORITY:
        return 0, _FOREX_SEARCH_PAIR_PRIORITY[pair], *_case_insensitive_sort_key(
            getattr(symbol, "name", "")
        )
    if pair:
        return 1, 0, *_case_insensitive_sort_key(getattr(symbol, "name", ""))
    category_rank = _SYMBOL_DEFAULT_CATEGORY_PRIORITY.get(_symbol_category(symbol), 9)
    return category_rank, 0, *_case_insensitive_sort_key(getattr(symbol, "name", ""))

def _symbol_match_context(
    rows: List[Dict[str, Any]], search_term: str
) -> Dict[str, Any]:
    """Resolve the leading exact or prefix matches before paging the results."""
    if not rows or not isinstance(rows[0], dict):
        return {}
    row = rows[0]
    reason = row.get("match_reason")
    if reason not in {"exact_name", "name_prefix"}:
        return {}
    query = re.sub(r"[^A-Z]", "", str(search_term or "").upper())

    def _semantic_rank(candidate: Dict[str, Any]) -> int:
        symbol_name = re.sub(r"[^A-Z]", "", str(candidate.get("symbol") or "").upper())
        if query in _FOREX_CURRENCY_CODES and len(symbol_name) >= 6:
            return _FOREX_SEARCH_PAIR_PRIORITY.get(symbol_name[:6], 50)
        metal_base = _METAL_SEARCH_ALIASES.get(query)
        if metal_base and symbol_name.startswith(metal_base):
            quote = symbol_name[len(metal_base) : len(metal_base) + 3]
            return _METAL_QUOTE_PRIORITY.get(quote, 50)
        return 0

    first_rank = _semantic_rank(row)
    candidates = list(dict.fromkeys(
        candidate["symbol"] for candidate in rows
        if candidate.get("match_reason") == reason and _semantic_rank(candidate) == first_rank
    ))
    if len(candidates) > 1:
        return {"ambiguous_match": True, "match_candidates": candidates[:5]}
    out = {
        "symbol": row.get("symbol"),
        "match_reason": reason,
    }
    group = row.get("group")
    if group not in (None, ""):
        out["group"] = group
    return {"top_match": out}

def _symbol_search_context(search_term: str, search_mode: str) -> Dict[str, Any]:
    context: Dict[str, Any] = {
        "term": search_term,
        "mode": search_mode,
        "fields": _SYMBOL_SEARCH_FIELDS.get(
            search_mode,
            ["symbol", "description", "group"],
        ),
        "match": (
            "case_insensitive_equality"
            if search_mode == "exact"
            else "case_insensitive_substring"
        ),
    }
    if search_mode in {"auto", "all"}:
        context["ranking"] = [
            "exact_name",
            "name_prefix",
            "name_contains",
            "description_contains",
            "group_contains",
        ]
    return context

def _symbol_search_normalized_from(
    raw_search_term: Optional[str],
    search_term: Optional[str],
) -> Optional[str]:
    raw = str(raw_search_term or "").strip()
    normalized = str(search_term or "").strip()
    if raw and normalized and raw != normalized:
        return raw
    return None

def _symbol_search_context_for_request(
    search_term: str,
    search_mode: str,
    *,
    raw_search_term: Optional[str],
) -> Dict[str, Any]:
    context = _symbol_search_context(search_term, search_mode)
    normalized_from = _symbol_search_normalized_from(raw_search_term, search_term)
    if normalized_from:
        context["normalized_from"] = normalized_from
    return context

def _symbol_search_suggestions(
    all_symbols: List[Any],
    search_term: str,
    *,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    query = str(search_term or "").strip().casefold()
    if not query:
        return []
    scored: List[tuple[float, str, Any]] = []
    for symbol in all_symbols:
        name = str(getattr(symbol, "name", "") or "")
        if not name:
            continue
        name_folded = name.casefold()
        if query in name_folded:
            score = 1.0
        else:
            score = SequenceMatcher(None, query, name_folded).ratio()
        if score >= 0.55:
            scored.append((score, name, symbol))
    scored.sort(key=lambda item: (-item[0], *_case_insensitive_sort_key(item[1])))
    return [
        _symbol_suggestion_from_info(symbol)
        for _, _, symbol in scored[: max(1, int(limit))]
    ]

def _symbols_empty_search_context(
    all_symbols: List[Any],
    search_term: str,
    search_mode: str,
) -> Dict[str, Any]:
    context: Dict[str, Any] = {
        "message": (
            f"No symbols matched '{search_term}'. "
            "Try search_mode=all for broader matching or check spelling."
        ),
        "universe_size": len(all_symbols),
    }
    suggestions = _symbol_search_suggestions(all_symbols, search_term)
    if suggestions:
        context["suggestions"] = suggestions
    if search_mode == "all":
        context["message"] = (
            f"No symbols matched '{search_term}'. "
            "Check spelling or inspect broker groups with list_mode=groups."
        )
    return context

def _symbols_from_groups(
    groups: Dict[str, List[Any]],
    group_names: List[str],
) -> List[Any]:
    matched: List[Any] = []
    for group_name in group_names:
        matched.extend(groups[group_name])
    return matched

def _match_symbols_for_search(
    all_symbols: List[Any],
    search_term: str,
    search_mode: str,
) -> List[Any]:
    search_upper = search_term.upper()
    groups: Dict[str, List[Any]] = {}
    symbol_name_matches: List[Any] = []
    description_matches: List[Any] = []
    all_field_matches: List[Any] = []

    for symbol in all_symbols:
        group_path = _extract_group_path(symbol)
        groups.setdefault(group_path, []).append(symbol)

        symbol_name = str(getattr(symbol, "name", "") or "")
        description = str(getattr(symbol, "description", "") or "")
        name_hit = search_upper in symbol_name.upper() or catalog_symbol_name_matches_query(
            symbol_name,
            search_term,
        )
        description_hit = search_upper in description.upper()
        group_hit = search_upper in str(group_path or "").upper()

        if search_mode == "exact":
            if symbol_name.upper() == search_upper:
                symbol_name_matches.append(symbol)
        elif name_hit:
            symbol_name_matches.append(symbol)
        if description_hit:
            description_matches.append(symbol)
        if name_hit or description_hit or group_hit:
            all_field_matches.append(symbol)

    matching_groups = [
        group_name
        for group_name in groups.keys()
        if search_upper in group_name.upper()
    ]

    if search_mode in {"exact", "name"}:
        return symbol_name_matches
    if search_mode == "description":
        return description_matches
    if search_mode == "group":
        return _symbols_from_groups(groups, matching_groups)
    if search_mode in {"auto", "all"}:
        return all_field_matches

_COMMON_QUOTE_CURRENCIES = (
    "USD",
    "USDT",
    "USDC",
    "EUR",
    "GBP",
    "JPY",
    "CHF",
    "AUD",
    "CAD",
    "NZD",
)

def _infer_symbol_base_from_name(symbol_name: Any, quote_currency: Any) -> Optional[str]:
    name = re.sub(r"[^A-Z0-9]", "", str(symbol_name or "").upper())
    quote = str(quote_currency or "").strip().upper()
    if not name or quote not in _COMMON_QUOTE_CURRENCIES:
        return None
    if not name.endswith(quote):
        return None
    base = name[: -len(quote)]
    for crypto_base in CRYPTO_SYMBOL_HINTS:
        if base == crypto_base or base.endswith(crypto_base):
            return crypto_base
    return None

def _add_symbol_currency_diagnostics(symbol_data: Dict[str, Any]) -> None:
    currency_base = str(symbol_data.get("currency_base") or "").strip().upper()
    currency_profit = str(symbol_data.get("currency_profit") or "").strip().upper()
    if not currency_base or not currency_profit or currency_base != currency_profit:
        return
    inferred_base = _infer_symbol_base_from_name(
        symbol_data.get("name") or symbol_data.get("symbol"),
        currency_profit,
    )
    if not inferred_base or inferred_base == currency_base:
        return
    symbol_data["currency_base_inferred"] = inferred_base
    symbol_data["currency_base_warning"] = (
        "MT5 reports identical currency_base and currency_profit; verify broker metadata."
    )

def _apply_symbol_currency_diagnostics(payload: Dict[str, Any]) -> None:
    inferred_base = payload.get("currency_base_inferred")
    reported_base = payload.get("currency_base")
    if inferred_base and payload.get("currency_base_warning"):
        payload["currency_base_reported"] = reported_base
        payload["currency_base_source"] = "reported_by_mt5"
        payload["currency_base_inference_source"] = "inferred_from_symbol_name"

def _attach_symbol_currency_anomaly_summary(
    payload: Dict[str, Any],
    *,
    anomalies: List[Dict[str, Any]],
) -> None:
    anomaly_count = len(anomalies)
    if anomaly_count <= 0:
        return
    payload["currency_metadata_anomaly_count"] = int(anomaly_count)
    payload["currency_metadata_anomalies"] = anomalies[:20]
    if anomaly_count > 20:
        payload["currency_metadata_anomalies_truncated"] = True
    named_symbols = ", ".join(
        str(item.get("symbol"))
        for item in anomalies[:5]
        if item.get("symbol")
    )
    payload["warnings"] = [
        f"{int(anomaly_count)} symbol(s) have broker currency metadata that "
        f"conflicts with the symbol name: {named_symbols}."
    ]
    payload["trust"] = "verify_broker_metadata"

def _symbol_search_metal_rank(symbol: Any, search_term: str) -> int:
    query = re.sub(r"[^A-Z]", "", str(search_term or "").upper())
    base = _METAL_SEARCH_ALIASES.get(query)
    if base is None:
        return 100
    letters = _symbol_name_letters(symbol)
    if not letters.startswith(base) or len(letters) < len(base) + 3:
        return 100
    quote = letters[len(base) : len(base) + 3]
    return _METAL_QUOTE_PRIORITY.get(quote, 50)

def _symbol_session_type(
    *,
    name: Any,
    group: Any = None,
    description: Any = None,
) -> Optional[str]:
    text = " ".join(
        str(value or "").upper()
        for value in (name, group, description)
        if value not in (None, "")
    )
    if any(token in text for token in ("-24", "24HR", "24/5", "24H")):
        return "extended_24h"
    if "." in str(name or "") and any(token in text for token in ("STOCK", "CFD")):
        return "regular"
    return None

def _symbol_suggestion_from_info(symbol_info: Any) -> Dict[str, Any]:
    group = _extract_group_path(symbol_info)
    description = getattr(symbol_info, "description", None)
    suggestion: Dict[str, Any] = {
        "symbol": _clean_broker_text(getattr(symbol_info, "name", None)),
        "group": _clean_broker_text(group),
    }
    if description not in (None, ""):
        suggestion["description"] = _clean_broker_text(description)
    session_type = _symbol_session_type(
        name=getattr(symbol_info, "name", None),
        group=group,
        description=description,
    )
    if session_type is not None:
        suggestion["session_type"] = session_type
    return {key: value for key, value in suggestion.items() if value not in (None, "")}
