"""Option chains and expirations from Yahoo and Tradier, in one form."""

from __future__ import annotations

import datetime as _dt
import email.utils as _email_utils
import logging
import math
import re
import threading as _threading
import time as _time
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple
from urllib.parse import quote as url_quote
from zoneinfo import ZoneInfo

import holidays
import requests

from ..bootstrap.settings import options_data_config
from ..utils.coercion import coerce_finite_float, finite_real
from ..utils.freshness import round_age_seconds
from ..utils.time import format_epoch_utc, parse_iso_utc

logger = logging.getLogger(__name__)

_YAHOO_OPTIONS_URL = "https://query2.finance.yahoo.com/v7/finance/options/{symbol}"
_YAHOO_COOKIE_URL = "https://fc.yahoo.com"
_YAHOO_CRUMB_URL = "https://query1.finance.yahoo.com/v1/test/getcrumb"
_HTTP_TIMEOUT_SECONDS = 15.0
_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}
_YAHOO_RETRY_STATUS_CODES = {429, 503}
_YAHOO_MAX_ATTEMPTS = 3
_YAHOO_BACKOFF_SECONDS = 0.5
# A request that waits keeps a worker of the server from all other tools.
_YAHOO_PATIENCE_SECONDS = 5.0
_YAHOO_MIN_REQUEST_INTERVAL_SECONDS = 1.0
_YAHOO_SESSION: Optional[requests.Session] = None
_YAHOO_CRUMB: Optional[str] = None
_YAHOO_SESSION_LOCK = _threading.Lock()
_YAHOO_AUTH_LOCK = _threading.Lock()
_YAHOO_RATE_LIMIT_LOCK = _threading.Lock()
_YAHOO_LAST_REQUEST_MONOTONIC = 0.0
OPTIONS_PROVIDER_MODES = ("auto", "tradier", "yahoo")
_PROVIDERS_WITH_QUOTE_TIMES = frozenset({"tradier"})

CURRENT_FOR_SECONDS = 900.0
_CLOCK_TOLERANCE_SECONDS = 30.0
_NEW_YORK = ZoneInfo("America/New_York")
# Providers send 0 or 0.00001 for a volatility that they could not work out.
_LOWEST_VOLATILITY = 0.01


class _IndexOption(NamedTuple):
    exercise_style: str
    settles_at_open: bool  # The opening prices of the last day decide, so trading ends the evening before.


# Options that settle in cash, by the root of the contract code, from the specifications of Cboe and Nasdaq.
_INDEX_OPTIONS = {
    "SPX": _IndexOption("european", True), "SPXW": _IndexOption("european", False),
    "XSP": _IndexOption("european", False),
    "NDX": _IndexOption("european", True), "NDXP": _IndexOption("european", False),
    "XND": _IndexOption("european", False),
    "RUT": _IndexOption("european", True), "RUTW": _IndexOption("european", False),
    "MRUT": _IndexOption("european", False),
    "DJX": _IndexOption("european", True),
    "VIX": _IndexOption("european", True), "VIXW": _IndexOption("european", True),
    "OEX": _IndexOption("american", False), "XEO": _IndexOption("european", False),
}
# What a broker calls an index, and roots of weekly options, by the index whose options are listed.
_LISTED_INDEX = {
    "US500": "SPX", "SPX500": "SPX", "NAS100": "NDX", "US100": "NDX", "USTEC": "NDX", "US2000": "RUT", "US30": "DJX",
    "DJ30": "DJX",
    "SPXW": "SPX", "NDXP": "NDX", "RUTW": "RUT", "VIXW": "VIX",
}
# Root, date, side and strike, as in SPXW261218C06900000. A digit at the end of the root marks an adjusted contract.
_CONTRACT_CODE = re.compile(r"([A-Z]+\d?)\d{6}[CP]\d{8}")
# Tradier passes on the Greeks of ORATS: theta for one day, vega for one point of volatility.
_GREEKS = {
    "delta": "delta", "gamma": "gamma", "theta": "theta_per_day", "vega": "vega_per_vol_point", "rho": "rho",
}
_YAHOO_NAMES = {
    "contract": "contractSymbol", "strike": "strike", "bid": "bid", "ask": "ask", "last": "lastPrice",
    "change": "change", "percent_change": "percentChange", "volume": "volume", "open_interest": "openInterest",
    "size": "contractSize", "traded": "lastTradeDate", "expiration": "expiration",
}
_TRADIER_NAMES = {
    "contract": "symbol", "strike": "strike", "bid": "bid", "ask": "ask", "last": "last",
    "change": "change", "percent_change": "change_percentage", "volume": "volume", "open_interest": "open_interest",
    "size": "contract_size", "traded": "trade_date", "expiration": "expiration_date",
}


class OptionsError(ValueError):
    """Why a provider gave no data, in words for users. It names no address, because Yahoo's contains session data."""

    def __init__(self, provider: str, code: str, message: str, *, final: bool = False, **fields: Any) -> None:
        super().__init__(message)
        self.provider, self.code, self.fields = provider, code, fields
        self.final = final  # Another provider would not help.


def get_options_expirations(symbol: str) -> Dict[str, Any]:
    """List the expirations of the options on a symbol."""
    return _ask_providers(symbol, {"yahoo": _yahoo_expirations, "tradier": _tradier_expirations})


def get_options_chain(symbol: str, expiration: Optional[str] = None, *, min_days: int = 0) -> Dict[str, Any]:
    """Load all calls and puts of one expiration.

    ``expiration`` is a listed date, or a distance such as "30d" for the listed date nearest to it. Without it, the next
    one is taken that still trades and is at least ``min_days`` away.
    """
    return _ask_providers(symbol, {
        "yahoo": lambda spelling: _yahoo_chain(spelling, expiration, min_days),
        "tradier": lambda spelling: _tradier_chain(spelling, expiration, min_days),
    })


def provider_has_quote_times(provider: str) -> bool:
    """Tell whether a provider says when an option was quoted. Yahoo knows the last trade only."""
    return provider in _PROVIDERS_WITH_QUOTE_TIMES


def options_providers() -> List[str]:
    """Name the providers that are asked, in this order."""
    mode = options_data_config.provider
    if mode == "tradier" or (mode == "auto" and options_data_config.api_key):
        return ["tradier", "yahoo"]
    return ["yahoo"]


@lru_cache(maxsize=512)
def trading_hours(day: _dt.date) -> Optional[Tuple[_dt.datetime, _dt.datetime]]:
    """Return when options start and stop trading on a day, in New York time, or None if they do not trade."""
    if day.weekday() >= 5 or day in holidays.financial_holidays("XNYS", years=day.year):
        return None
    half_day = day in holidays.financial_holidays("XNYS", years=day.year, categories=("half_day",))
    return _at(day, 9, 30), _at(day, 13 if half_day else 16)


def _at(day: _dt.date, hour: int, minute: int = 0) -> _dt.datetime:
    return _dt.datetime.combine(day, _dt.time(hour, minute), tzinfo=_NEW_YORK)


def _now() -> _dt.datetime:
    return _dt.datetime.fromtimestamp(_time.time(), tz=_dt.timezone.utc)


def _last_trading_moment(now: _dt.datetime) -> _dt.datetime:
    """Return ``now`` while options trade, and otherwise the end of the latest session."""
    day = now.astimezone(_NEW_YORK).date()
    while (hours := trading_hours(day)) is None or now < hours[0]:
        day -= _dt.timedelta(days=1)
    return min(now, hours[1])


def _expires_at(day: _dt.date, root: Optional[str]) -> _dt.datetime:
    """Return when the value of an option with this root is settled."""
    start, end = trading_hours(day) or (_at(day, 9, 30), _at(day, 16))
    index = _INDEX_OPTIONS.get(root or "")
    return start if index and index.settles_at_open else end


def _still_trades(day: str, symbol: str, now: _dt.datetime) -> bool:
    """Tell whether any option on a symbol lives on: on their last day those of SPXW outlive those of SPX."""
    roots = [root for root in _INDEX_OPTIONS if _LISTED_INDEX.get(root, root) == symbol] or [None]
    return max(_expires_at(_dt.date.fromisoformat(day), root) for root in roots) > now


def _choose_expiration(provider: str, symbol: str, listed: List[str], wanted: Optional[str], min_days: int) -> str:
    distance = re.fullmatch(r"(\d+)d", wanted or "")
    if wanted and not distance:
        if wanted not in listed:
            raise OptionsError(
                provider, "options_expiration_not_listed", f"No options on {symbol} expire on {wanted}.", final=True,
                expiration=wanted, expirations=listed,
                remediation="Choose one of these expirations, or leave expiration out for the next one.",
                related_tools=["options_expirations"],
            )
        return wanted
    now = _now()
    today = now.astimezone(_NEW_YORK).date()
    days = {day: (_dt.date.fromisoformat(day) - today).days for day in listed if _still_trades(day, symbol, now)}
    days = {day: away for day, away in days.items() if away >= min_days}
    if not days:
        raise OptionsError(
            provider, "options_expiration_not_listed",
            f"No listed option on {symbol} {f'lives for {min_days} more days' if min_days else 'still trades'}.",
            final=True, expirations=listed, remediation="Choose another symbol, or wait until later dates are listed.",
        )
    target = int(distance[1]) if distance else 0
    return min(days, key=lambda day: abs(days[day] - target))


def _yahoo_expirations(symbol: str) -> Dict[str, Any]:
    answer = _fetch_yahoo_options_payload(symbol)
    return _expirations_answer("yahoo", symbol, sorted(_yahoo_days(answer)), answer.get("quote"))


def _yahoo_chain(symbol: str, wanted: Optional[str], min_days: int) -> Dict[str, Any]:
    answer = _fetch_yahoo_options_payload(symbol)
    days = _yahoo_days(answer)
    if not days:
        raise _no_options("yahoo", symbol)
    expiration = _choose_expiration("yahoo", symbol.removeprefix("^"), sorted(days), wanted, min_days)
    # The first answer holds the chain of the nearest expiration.
    chain = _yahoo_slice(answer, expiration, was_requested=False)
    if chain is None:
        answer = _fetch_yahoo_options_payload(symbol, days[expiration])
        chain = _yahoo_slice(answer, expiration, was_requested=True)
    if chain is None:
        raise OptionsError("yahoo", "chain_expiration_mismatch", f"Yahoo sent another expiration than {expiration}.")
    contracts = (
        _contract(row, _YAHOO_NAMES, side=side, volatilities=[row.get("impliedVolatility")])
        for side in ("call", "put") for row in _dicts(chain.get(f"{side}s"))
    )
    return _chain_answer("yahoo", symbol, expiration, sorted(days), answer.get("quote"), contracts)


def _yahoo_days(answer: Dict[str, Any]) -> Dict[str, int]:
    """Return the epoch by which Yahoo knows each expiration, by date."""
    epochs = answer.get("expirationDates")
    days: Dict[str, int] = {}
    for value in epochs if isinstance(epochs, list) else []:
        epoch = _number(value)
        if epoch and 0 < epoch < 1e11 and epoch.is_integer():
            day = _dt.datetime.fromtimestamp(epoch, tz=_dt.timezone.utc).date().isoformat()
            days[day] = min(days.get(day, int(epoch)), int(epoch))
    return days


def _yahoo_slice(answer: Dict[str, Any], expiration: str, *, was_requested: bool) -> Optional[Dict[str, Any]]:
    """Return the chain of one expiration. One without a date counts only if that expiration was asked for."""
    slices = _dicts(answer.get("options"))
    undated_counts = was_requested and len(slices) == 1
    return next((
        item for item in slices
        if (undated_counts or item.get("expirationDate") not in (None, ""))
        and _matches_expiration(item.get("expirationDate"), expiration)
    ), None)


def _tradier_expirations(symbol: str) -> Dict[str, Any]:
    days = _tradier_days(symbol)
    return _expirations_answer("tradier", symbol, days, _tradier_quote(symbol) if days else None)


def _tradier_chain(symbol: str, wanted: Optional[str], min_days: int) -> Dict[str, Any]:
    days = _tradier_days(symbol)
    if not days:
        raise _no_options("tradier", symbol)
    expiration = _choose_expiration("tradier", symbol, days, wanted, min_days)
    answer = _tradier_http_get(
        "/markets/options/chains", params={"symbol": symbol, "expiration": expiration, "greeks": "true"},
    )
    quote = _tradier_quote(symbol)
    contracts = (
        _contract(
            row, _TRADIER_NAMES, side=row.get("option_type"),
            quoted=max(_epoch(row.get("bid_date")) or 0, _epoch(row.get("ask_date")) or 0) or None,
            volatilities=[greeks.get("mid_iv"), greeks.get("smv_vol")], greeks=greeks,
        )
        for row in _dicts((answer.get("options") or {}).get("option"))
        for greeks in [row.get("greeks") or {}]
    )
    return _chain_answer("tradier", symbol, expiration, days, quote, contracts)


def _tradier_days(symbol: str) -> List[str]:
    answer = _tradier_http_get(
        "/markets/options/expirations", params={"symbol": symbol, "includeAllRoots": "true", "strikes": "false"},
    )
    days = (answer.get("expirations") or {}).get("date") or []
    return sorted({day for day in ([days] if isinstance(days, str) else days) if _is_date(day)})


def _tradier_quote(symbol: str) -> Dict[str, Any]:
    """Return the quote of the underlying. A chain is useful without it."""
    try:
        answer = _tradier_http_get("/markets/quotes", params={"symbols": symbol})
    except OptionsError as error:
        logger.warning("No quote for %s: %s", symbol, error)
        return {}
    return next(iter(_dicts((answer.get("quotes") or {}).get("quote"))), {})


def _expirations_answer(
    provider: str, symbol: str, days: List[str], quote: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not days:
        raise _no_options(provider, symbol)
    return {
        "provider": provider,
        **_underlying(provider, quote or {}),
        "retrieved_at": format_epoch_utc(_time.time()),
        "expirations": days,
    }


def _contract(row: Dict[str, Any], names: Dict[str, str], **more: Any) -> Dict[str, Any]:
    """Read a contract into the names that both providers share."""
    contract = {ours: row.get(theirs) for ours, theirs in names.items()}
    code = _CONTRACT_CODE.fullmatch(str(contract["contract"]))
    root = code[1] if code else None
    return {**contract, "root": root, "traded": _epoch(contract["traded"]), "quoted": None, "greeks": {}, **more}


def _chain_answer(
    provider: str, symbol: str, expiration: str, listed: List[str], quote: Optional[Dict[str, Any]],
    contracts: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Bring all contracts of one expiration into the same form, whoever sent them."""
    contracts = list({  # A contract that is sent twice counts once.
        (contract["root"] or str(contract["contract"]), contract["side"], _positive(contract["strike"])): contract
        for contract in contracts
        if _positive(contract["strike"]) and contract["side"] in ("call", "put")
        and _matches_expiration(contract["expiration"], expiration)
    }.values())
    if not contracts:
        raise OptionsError(
            provider, "options_data_not_found",
            f"{_provider_label(provider)} sent no contracts on {symbol} for {expiration}.",
        )
    now, quote, underlier = _now(), quote or {}, symbol.removeprefix("^")
    underlying = _underlying(provider, quote)
    is_index = symbol != underlier or str(quote.get("quoteType") or quote.get("type")).lower() == "index"
    newest_quote, newest_trade = (
        max((contract[name] for contract in contracts if contract[name]), default=None) for name in ("quoted", "traded")
    )
    last_moment = _last_trading_moment(now)
    seen_at = newest_quote or last_moment.timestamp()
    current_since = now.timestamp() - CURRENT_FOR_SECONDS
    if last_moment == now and newest_quote and newest_quote >= current_since:
        # A quote stands until it changes. As long as the feed is current, all quotes of this session are.
        current_since = trading_hours(now.astimezone(_NEW_YORK).date())[0].timestamp()

    rows, settled = [], 0
    still_trades = _still_trades(expiration, underlier, now)
    for contract in contracts:
        end = _expires_at(_dt.date.fromisoformat(expiration), contract["root"] or underlier).timestamp()
        if still_trades and end <= seen_at:
            settled += 1
            continue
        rows.append({
            **_contract_values(contract, provider, underlying["underlying_price"]),
            **_quote_state(contract, now=now.timestamp(), current_since=current_since),
            **_contract_terms(contract, underlier, is_index),
            "expires_at": format_epoch_utc(end),
            "days_to_expiry": round(max(0.0, end - seen_at) / 86400, 4),
        })
    if not rows:
        raise OptionsError(
            provider, "options_expiration_not_listed",
            f"The options on {symbol} for {expiration} were settled at this morning's open.", final=True,
            expirations=listed, remediation="Choose a later one of these expirations.",
        )
    warnings = underlying.pop("warnings", [])
    if settled:
        warnings.append(f"{settled} contracts are left out, because they were settled at this morning's open.")
    return {
        "provider": provider,
        **underlying,
        "retrieved_at": format_epoch_utc(now.timestamp()),
        "expiration": expiration,
        "expiration_status": "listed" if still_trades else "expired",
        "market_open": last_moment == now,
        "quotes_as_of": format_epoch_utc(newest_quote),
        "newest_trade_at": format_epoch_utc(newest_trade),
        "expirations": listed,
        "options": rows,
        **({"warnings": warnings} if warnings else {}),
    }


def _underlying(provider: str, quote: Dict[str, Any]) -> Dict[str, Any]:
    """Return the price of the underlying with its age, and what the provider says about its quotes."""
    if provider == "yahoo":
        price, epoch = _positive(quote.get("regularMarketPrice")), _epoch(quote.get("regularMarketTime"))
        source, about = "yahoo_regular_market_price", _yahoo_quote_source(quote)
    else:
        price, epoch, source = _positive(quote.get("last")), _epoch(quote.get("trade_date")), "tradier_last"
        if price is None:  # The time of the last trade says nothing about the close.
            price, epoch, source = _positive(quote.get("close")), None, "tradier_close"
        about = {"exchange": quote.get("exch")}
    age = None if epoch is None else _time.time() - epoch
    about = {name: value for name, value in about.items() if value not in (None, "")}
    warnings: List[Any] = []
    if age is not None and age < -_CLOCK_TOLERANCE_SECONDS:
        warnings.append(
            f"The price of the underlying is dated {-age:.0f} seconds in the future. This computer's clock is probably "
            "slow, and then all ages in this answer are wrong. Turn on time synchronisation in Windows."
        )
    if about.get("delay_status") == "conflicting":
        warnings.append({
            "code": "underlying_quote_delay_conflict",
            "message": "Yahoo contradicts itself about the delay of the underlying price, so it may be delayed.",
            "details": about["provider_delay_indicators"],
        })
    return {
        "underlying_price": price,
        "currency": quote.get("currency") or ("USD" if provider == "tradier" else None),
        "underlying_as_of": format_epoch_utc(epoch),
        "underlying_data_age_seconds": None if age is None else round_age_seconds(max(0.0, age)),
        "underlying_data_stale": None if age is None else not -_CLOCK_TOLERANCE_SECONDS <= age <= CURRENT_FOR_SECONDS,
        "underlying_price_source": source,
        **({"underlying_quote": about} if about else {}),
        **({"warnings": warnings} if warnings else {}),
    }


def _yahoo_quote_source(quote: Dict[str, Any]) -> Dict[str, Any]:
    delay_minutes = _number(quote.get("exchangeDataDelayedBy"))
    delayed = None if delay_minutes is None or delay_minutes < 0 else delay_minutes > 0
    label = str(quote.get("quoteSourceName") or "").casefold()
    labelled_delayed = True if "delayed" in label else False if "real time" in label else None
    about = {
        "exchange": quote.get("exchange"),
        "venue": quote.get("fullExchangeName"),
        "exchange_timezone": quote.get("exchangeTimezoneName"),
        "market_state": quote.get("marketState"),
        "quote_source": quote.get("quoteSourceName"),
    }
    if None not in (delayed, labelled_delayed) and delayed != labelled_delayed:
        indicators = {name: quote.get(name) for name in ("exchangeDataDelayedBy", "quoteSourceName")}
        return {**about, "delay_status": "conflicting", "provider_delay_indicators": indicators}
    return {**about, "is_delayed": delayed, "delay_seconds": None if delayed is None else delay_minutes * 60}


def _contract_values(contract: Dict[str, Any], provider: str, price: Optional[float]) -> Dict[str, Any]:
    strike, side, greeks = _positive(contract["strike"]), contract["side"], contract["greeks"]
    volatilities = map(_number, contract["volatilities"])
    volatility = next((value for value in volatilities if value and value >= _LOWEST_VOLATILITY), None)
    known = {field: value for name, field in _GREEKS.items() if (value := _number(greeks.get(name))) is not None}
    if not any(known.values()):
        known = {}
    updated = format_epoch_utc(_epoch(greeks.get("updated_at")))
    return {
        "side": side,
        "contract": contract["contract"],
        "root": contract["root"],
        "strike": strike,
        "bid": _number(contract["bid"]),
        "ask": _number(contract["ask"]),
        "last": _number(contract["last"]),
        "change": _number(contract["change"]),
        "percent_change": _number(contract["percent_change"]),
        "volume": _count(contract["volume"]),
        "open_interest": _count(contract["open_interest"]),
        "in_the_money": None if price is None else price > strike if side == "call" else price < strike,
        "implied_volatility": volatility,
        **({} if volatility is None else {"implied_volatility_source": provider, "implied_volatility_as_of": updated}),
        **known,
        **({"greeks_source": provider, "greeks_as_of": updated} if known else {}),
    }


def _quote_state(contract: Dict[str, Any], *, now: float, current_since: float) -> Dict[str, Any]:
    """Say when a contract was traded and quoted, and whether that quote can be used now."""
    quoted = contract["quoted"]
    flaw = quote_flaw(_number(contract["bid"]), _number(contract["ask"])) or (
        "quote_timestamp_unavailable" if quoted is None else "quote_timestamp_stale" if quoted < current_since else None
    )
    return {
        "last_trade_at": format_epoch_utc(contract["traded"]),
        "quote_as_of": format_epoch_utc(quoted),
        "quote_age_seconds": None if quoted is None else round_age_seconds(max(0.0, now - quoted)),
        "quote_usable_for_live_analysis": flaw is None,
        **({"quote_usability_reason": flaw} if flaw else {}),
    }


def quote_flaw(bid: Optional[float], ask: Optional[float]) -> Optional[str]:
    """Name what keeps a quote from having a middle, or return None."""
    if bid is None or ask is None:
        return "quote_unavailable"
    if bid <= 0 and ask <= 0:
        return "quote_zero_sided"
    if bid <= 0 or ask <= 0:
        return "quote_one_sided"
    return "quote_crossed" if ask < bid else None


def _contract_terms(contract: Dict[str, Any], underlier: str, is_index: bool) -> Dict[str, Any]:
    """Say what one contract stands for. The provider's size alone does not tell shares from cash."""
    size, root = str(contract["size"] or "").strip().upper(), contract["root"] or underlier
    multiplier = 100 if size == "REGULAR" else int(size) if size.isdecimal() and int(size) > 0 else None
    index = _INDEX_OPTIONS.get(root)
    # Of an index that is not in the table only the multiplier is known.
    standard = multiplier == 100 and not root[-1].isdigit() and (index is not None or not is_index)
    if index:
        settlement, style = "cash", index.exercise_style
    else:
        settlement, style = ("physical", "american") if standard else (None, None)
    return {
        "contract_multiplier": multiplier,
        "multiplier_status": (
            "standard" if standard
            else "from_provider" if multiplier
            else "unavailable_nonstandard_or_adjusted" if size
            else "unavailable_provider_metadata_missing"
        ),
        "settlement_type": settlement,
        "exercise_style": style,
        "deliverable": "100 underlying shares" if settlement == "physical" else None,
    }


def _matches_expiration(value: Any, selected: str) -> bool:
    """A contract without a date belongs to the chain that was asked for; a date must agree."""
    if value in (None, "") or str(value).strip() == selected:
        return True
    epoch = _number(value)
    return bool(epoch and 0 < epoch < 1e11) and format_epoch_utc(epoch)[:10] == selected


def _is_date(value: Any) -> bool:
    try:
        return _dt.date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _dicts(value: Any) -> List[Dict[str, Any]]:
    """Return the rows of an answer. Tradier sends a single row without a list around it."""
    return [item for item in (value if isinstance(value, list) else [value]) if isinstance(item, dict)]


_number = finite_real


def _positive(value: Any) -> Optional[float]:
    found = _number(value)
    return found if found is not None and found > 0 else None


def _count(value: Any) -> int:
    return int(_positive(value) or 0)


def _epoch(value: Any) -> Optional[float]:
    """Read a time in seconds, in milliseconds or as ISO text. Text without a zone is UTC."""
    found = _number(value)
    try:
        if found is None:
            found = parse_iso_utc(value).timestamp()
    except (TypeError, ValueError):
        return None
    if 1e12 <= found < 1e13:
        found /= 1000
    return found if 0 < found < 1e11 else None


def _get_yahoo_session() -> requests.Session:
    global _YAHOO_SESSION
    with _YAHOO_SESSION_LOCK:
        if _YAHOO_SESSION is None:
            _YAHOO_SESSION = requests.Session()
        return _YAHOO_SESSION


def _provider_label(provider: str) -> str:
    return "Tradier" if provider == "tradier" else "Yahoo"


def _provider_symbol(symbol: str, provider: str) -> str:
    """Write an underlier as the provider does: Yahoo has ^SPX and BRK-B, Tradier has SPX and BRK/B."""
    share_class = re.fullmatch(r"([A-Z]{1,5})[./-]([A-Z])", symbol)
    if share_class:
        return ("/" if provider == "tradier" else "-").join(share_class.groups())
    if provider == "tradier":
        return symbol.removeprefix("^")
    return f"^{symbol}" if symbol in _INDEX_OPTIONS else symbol


def _ask_providers(symbol: str, load: Dict[str, Callable[[str], Dict[str, Any]]]) -> Dict[str, Any]:
    """Ask the configured provider and, if it fails, Yahoo. Each function in ``load`` gets the symbol as its provider
    writes it."""
    symbol = str(symbol).upper().strip()
    failures: List[OptionsError] = []
    for provider in options_providers():
        spelling = _provider_symbol(symbol, provider)
        try:
            answer = load[provider](spelling)
        except OptionsError as error:
            failures.append(error)
        except Exception as error:
            logger.exception("Could not read the answer of %s about %s", provider, spelling)
            failures.append(OptionsError(
                provider, "options_provider_error",
                f"{_provider_label(provider)} sent an answer that could not be read ({type(error).__name__}).",
            ))
        else:
            return _with_provenance(answer, symbol=symbol, provider_symbol=spelling, failures=failures)
        logger.warning("Options of %s: %s", spelling, failures[-1])
        if failures[-1].final:
            break
    return _failure_payload(symbol, failures)


def _attempts(failures: List[OptionsError]) -> List[Dict[str, Any]]:
    return [
        {"provider": error.provider, "success": False, "error_code": error.code, "error": str(error)}
        for error in failures
    ]


def _with_provenance(
    answer: Dict[str, Any], *, symbol: str, provider_symbol: str, failures: List[OptionsError],
) -> Dict[str, Any]:
    """Add what the provider calls the symbol, and why it was not the configured one that answered."""
    spelling = {} if provider_symbol == symbol else {"provider_symbol": provider_symbol}
    out = {"success": True, "symbol": symbol, **spelling, **answer}
    warnings = list(out.get("warnings") or [])
    configured = options_data_config.provider
    if configured not in OPTIONS_PROVIDER_MODES:
        out["configured_provider"] = configured
        warnings.insert(0, (
            f"MTDATA_OPTIONS_PROVIDER={configured!r} is no provider, so Yahoo is asked. "
            f"Use {', '.join(OPTIONS_PROVIDER_MODES)}."
        ))
    if failures:
        out["configured_provider"] = configured
        out["provider_attempts"] = [*_attempts(failures), {"provider": answer["provider"], "success": True}]
        reasons = " ".join(str(error) for error in failures)
        warnings.insert(0, f"These data come from {_provider_label(answer['provider'])}. {reasons}")
    if warnings:
        out["warnings"] = warnings
    return out


def _failure_payload(symbol: str, failures: List[OptionsError]) -> Dict[str, Any]:
    """Tell why no provider answered. The last one decides the error code."""
    last = failures[-1]
    out: Dict[str, Any] = {
        "success": False,
        "error": " ".join(str(error) for error in failures),
        "error_code": last.code,
        "symbol": symbol,
        "provider": last.provider,
        **last.fields,
    }
    if len(failures) > 1:
        out["provider_attempts"] = _attempts(failures)
    if last.code == "options_data_not_found":
        listed = _LISTED_INDEX.get(symbol)
        if listed:
            out["did_you_mean"] = [listed]
        out.setdefault("remediation", (
            f"Use {listed}." if listed
            else "Check the symbol. Options exist for US-listed shares, funds and indices, such as AAPL, SPY or SPX."
        ))
    if "remediation" not in out:
        out["remediation"] = _advice(failures)
        out["related_tools"] = ["options_provider_status"]
    return out


def _advice(failures: List[OptionsError]) -> str:
    wait = failures[-1].fields.get("retry_after_seconds")
    retry = f"Try again in {wait} seconds." if wait else "Try again later."
    if not options_data_config.api_key:
        return (
            f"{retry} Yahoo is asked without a login and refuses some requests. For reliable data get a key from "
            "Tradier and set MTDATA_OPTIONS_API_KEY."
        )
    if ("tradier", "options_provider_auth") in {(error.provider, error.code) for error in failures}:
        return f"Check MTDATA_OPTIONS_API_KEY, because Tradier refused it. {retry}"
    return retry


def _throttle_yahoo_request() -> None:
    global _YAHOO_LAST_REQUEST_MONOTONIC
    with _YAHOO_RATE_LIMIT_LOCK:
        now = _time.monotonic()
        wait_seconds = _YAHOO_MIN_REQUEST_INTERVAL_SECONDS - (now - _YAHOO_LAST_REQUEST_MONOTONIC)
        if _YAHOO_LAST_REQUEST_MONOTONIC > 0.0 and wait_seconds > 0.0:
            _time.sleep(wait_seconds)
            now = _time.monotonic()
        _YAHOO_LAST_REQUEST_MONOTONIC = now


def _refresh_yahoo_auth(session: requests.Session) -> Optional[str]:
    """Negotiate Yahoo's anonymous cookie and crumb for option-chain requests."""
    global _YAHOO_CRUMB
    with _YAHOO_AUTH_LOCK:
        _YAHOO_CRUMB = None
        try:
            session.get(_YAHOO_COOKIE_URL, headers=_YAHOO_HEADERS, timeout=_HTTP_TIMEOUT_SECONDS).close()
            with session.get(_YAHOO_CRUMB_URL, headers=_YAHOO_HEADERS, timeout=_HTTP_TIMEOUT_SECONDS) as response:
                response.raise_for_status()
                crumb = str(response.text or "").strip()
        except requests.exceptions.RequestException as exc:
            logger.debug("Yahoo gave no cookie or crumb: %s", type(exc).__name__)
            return None
        if not crumb or len(crumb) > 256 or crumb.startswith("<"):
            return None
        _YAHOO_CRUMB = crumb
        return crumb


def _yahoo_http_get(url: str, params: Dict[str, Any]) -> requests.Response:
    """Send a request, with a new crumb if Yahoo wants one, and again after a short pause if it is busy."""
    session = _get_yahoo_session()
    waited, pause, crumb_renewed = 0.0, _YAHOO_BACKOFF_SECONDS, False
    for attempt in range(1, _YAHOO_MAX_ATTEMPTS + 1):
        _throttle_yahoo_request()
        response = session.get(
            url,
            params={**params, **({"crumb": _YAHOO_CRUMB} if _YAHOO_CRUMB else {})},
            headers=_YAHOO_HEADERS,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        if attempt == _YAHOO_MAX_ATTEMPTS:
            break
        if response.status_code == 401 and not crumb_renewed:
            crumb_renewed = True
            if _refresh_yahoo_auth(session) is None:
                break
        elif response.status_code in _YAHOO_RETRY_STATUS_CODES:
            wait = max(pause, _parse_retry_after_seconds(response.headers.get("Retry-After")) or 0.0)
            if waited + wait > _YAHOO_PATIENCE_SECONDS:
                break
            _time.sleep(wait)
            waited, pause = waited + wait, 2 * pause
        else:
            break
        response.close()
    return response


def _read_json(provider: str, send: Callable[[], requests.Response]) -> Dict[str, Any]:
    """Send a request and read the answer, or say in words what went wrong."""
    label = _provider_label(provider)

    def failure(code: str, message: str, **fields: Any) -> OptionsError:
        return OptionsError(provider, code, f"{label} {message}.", **fields)

    try:
        with send() as response:
            status = response.status_code
            wait = _parse_retry_after_seconds(response.headers.get("Retry-After"))
            waiting = {} if wait is None else {"retry_after_seconds": math.ceil(wait)}
            if status in (401, 403):
                what = "API key" if provider == "tradier" else "request"
                raise failure("options_provider_auth", f"refused the {what} (HTTP {status})")
            if status == 404:
                raise failure("options_data_not_found", "does not know this symbol")
            if status == 429:
                raise failure("options_provider_rate_limit", "got too many requests (HTTP 429)", **waiting)
            if status >= 500:
                raise failure("options_provider_unavailable", f"has a problem (HTTP {status})", **waiting)
            if status >= 400:
                raise failure("options_provider_error", f"refused the request (HTTP {status})")
            data = response.json()
    except requests.exceptions.JSONDecodeError:
        raise failure("options_provider_error", "sent an answer that is not JSON") from None
    except requests.exceptions.Timeout:
        raise failure("options_provider_timeout", f"did not answer within {_HTTP_TIMEOUT_SECONDS:g} seconds") from None
    except requests.exceptions.RequestException:
        raise failure("options_provider_unreachable", "could not be reached") from None
    if not isinstance(data, dict):
        raise failure("options_provider_error", "sent an answer in an unknown form")
    return data


def _fetch_yahoo_options_payload(symbol: str, expiry_epoch: Optional[int] = None) -> Dict[str, Any]:
    url = _YAHOO_OPTIONS_URL.format(symbol=url_quote(symbol))
    params = {} if expiry_epoch is None else {"date": int(expiry_epoch)}
    data = _read_json("yahoo", lambda: _yahoo_http_get(url, params))
    results = (data.get("optionChain") or {}).get("result") or []
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise _no_options("yahoo", symbol)
    return results[0]


def _tradier_http_get(path: str, *, params: Dict[str, Any]) -> Dict[str, Any]:
    api_key = options_data_config.api_key
    if not api_key:
        raise OptionsError(
            "tradier", "options_provider_auth", "Tradier needs an API key, and MTDATA_OPTIONS_API_KEY is not set.",
        )
    return _read_json("tradier", lambda: requests.get(
        f"{options_data_config.base_url.rstrip('/')}{path}",
        params=params,
        headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
        timeout=_HTTP_TIMEOUT_SECONDS,
    ))


def _no_options(provider: str, symbol: str) -> OptionsError:
    return OptionsError(provider, "options_data_not_found", f"{_provider_label(provider)} has no options for {symbol}.")


def _parse_retry_after_seconds(value: Any) -> Optional[float]:
    """Read a Retry-After header, which holds a number of seconds or a date."""
    if value in (None, ""):
        return None
    seconds = coerce_finite_float(value)
    if seconds is None:
        try:
            seconds = _email_utils.parsedate_to_datetime(str(value)).timestamp() - _time.time()
        except (OverflowError, TypeError, ValueError):
            return None
    return max(0.0, seconds)
