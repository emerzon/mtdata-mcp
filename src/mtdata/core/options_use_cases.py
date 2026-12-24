"""What the options tools answer: which contracts they show, and how good the quotes are."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any, Dict, List, Optional

from ..bootstrap.settings import options_data_config
from ..services.options_service import (
    OPTIONS_PROVIDER_MODES,
    get_options_chain,
    get_options_expirations,
    options_providers,
    provider_has_quote_times,
)
from ..shared.output_contract import build_pagination_meta
from ..utils.freshness import format_age_seconds
from ..utils.time import parse_iso_utc

CHAIN_ORDERS = ("nearest_strike", "strike", "open_interest", "volume", "moneyness_pct")
_NO_PRICE = {"quote_unavailable", "quote_zero_sided", "quote_one_sided", "quote_crossed"}
_FULL_ONLY = {
    "contracts", "exercise_style", "expirations", "forward_source", "market_open", "provider_attempts", "retrieved_at",
    "underlying_price_source",
}
_FULL_ONLY_IN_ROWS = {"change", "in_the_money", "percent_change", "quote_age_seconds", "rho", "root"}
# Every other field of a contract is told once if it is the same for all.
_OWN_FIELDS = {
    "side", "contract", "strike", "moneyness_pct", "bid", "ask", "last", "volume", "open_interest",
    "implied_volatility", "delta", "gamma", "theta_per_day", "vega_per_vol_point",
}
_CHAIN_UNITS = {
    "bid": "currency for one unit of the underlying, like ask and last; times contract_multiplier for a whole contract",
    "implied_volatility": "decimal fraction a year: 0.25 is 25%",
    "delta": "change of the price if the underlying rises by 1",
    "gamma": "change of delta if the underlying rises by 1",
    "theta_per_day": "change of the price in one calendar day",
    "vega_per_vol_point": "change of the price if volatility rises by 0.01",
    "rho": "change of the price if the yearly rate rises by 0.01",
}


def provider_status(*, full: bool) -> Dict[str, Any]:
    """Describe the settings. No provider is asked."""
    mode, key = options_data_config.provider, bool(options_data_config.api_key)
    valid = mode in OPTIONS_PROVIDER_MODES
    effective = "tradier" if key and options_providers()[0] == "tradier" else "yahoo"
    if not valid:
        status, action = "invalid_using_fallback", "correct_provider_configuration"
        advice = f"Set MTDATA_OPTIONS_PROVIDER to {', '.join(OPTIONS_PROVIDER_MODES)}, and restart mtdata."
    elif effective == "tradier":
        status, action, advice = "ready", None, None
    elif key:
        status, action = "ready_degraded", "use_the_tradier_key"
        advice = "A key for Tradier is set but not used. Set MTDATA_OPTIONS_PROVIDER=auto, and restart mtdata."
    else:
        status = "misconfigured_using_fallback" if mode == "tradier" else "ready_degraded"
        action = "configure_tradier_credentials"
        advice = "For reliable chains get a key from Tradier, set MTDATA_OPTIONS_API_KEY, and restart mtdata."
    return {
        "success": valid,
        **({} if valid else {
            "error": f"MTDATA_OPTIONS_PROVIDER={mode!r} is no provider. Option chains come from Yahoo meanwhile.",
            "error_code": "options_provider_invalid",
            "parameter": "MTDATA_OPTIONS_PROVIDER",
            "value": mode,
            "valid_values": {"MTDATA_OPTIONS_PROVIDER": list(OPTIONS_PROVIDER_MODES)},
        }),
        "configured_provider": mode,
        "effective_provider": effective,
        "api_key_configured": key,
        "configuration_status": status,
        "health_status": "unknown_not_checked",
        **({} if effective == "tradier" else {"warnings": [
            "Option chains come from Yahoo without a login. It refuses some requests and does not say how old its "
            "quotes are."
        ]}),
        **({"recommended_action": action, "remediation": advice} if action else {}),
        **({
            "chain_dependent_tools": ["options_expirations", "options_chain", "options_heston_calibrate"],
            "local_tools": ["options_barrier_price"],
            "base_url": options_data_config.base_url,
            "tradier_docs": "https://documentation.tradier.com/",
        } if full else {}),
    }


def expirations_answer(symbol: str, *, limit: Optional[int], offset: int, full: bool) -> Dict[str, Any]:
    """List one page of the expirations of a symbol."""
    answer = get_options_expirations(symbol)
    if not answer["success"]:
        return answer
    days = answer["expirations"]
    page = days[offset:] if limit is None else days[offset:offset + limit]
    pagination = build_pagination_meta(total=len(days), returned=len(page), offset=offset, limit=limit)
    return {**_facts(answer, full), "expirations": page, "pagination": pagination}


def chain_answer(
    symbol: str, *, expiration: Optional[str], sort_by: str, limit: int, offset: int, full: bool, **filters: Any,
) -> Dict[str, Any]:
    """Show one page of the contracts that pass the filters."""
    from ..forecast.option_smile import add_volatility_and_greeks

    by_quote_time = filters["quote_usable_only"] or filters["max_quote_age_seconds"] is not None
    if by_quote_time and not any(map(provider_has_quote_times, options_providers())):
        return _no_quote_times({})
    chain = get_options_chain(symbol, expiration)
    if not chain["success"]:
        return chain
    if by_quote_time and not provider_has_quote_times(chain["provider"]):
        return _no_quote_times(chain)

    price = chain["underlying_price"]
    rows, nothing_left = _matching(chain["options"], price, **filters)
    rows = _ordered(rows, sort_by, price)
    page = [
        {
            **{name: row[name] for name in ("side", "contract", "strike")},
            **({"moneyness_pct": round(_moneyness_pct(row["strike"], price), 2)} if price else {}),
            **row,
        }
        for row in rows[offset:offset + limit]
    ]
    add_volatility_and_greeks(page, chain["options"], price)
    quality, advice = ("no_contracts", nothing_left) if nothing_left else _quote_quality(page or rows, chain)
    flawed = sum(row.get("quote_usability_reason") in _NO_PRICE for row in page)
    warnings = [*([advice] if advice else []), *chain.pop("warnings", [])]
    if page and price is None and sort_by == "nearest_strike":
        warnings.append("The price of the underlying is missing, so the contracts start at the lowest strike.")
    if offset:
        warnings.append("Each page is a new request, so prices can have moved since the last one.")
    shared, page = ({}, page) if full else _compact_rows(page)
    return {
        **_facts(chain, full),
        "option_chain_quality": quality,
        **({"contracts_without_two_sided_quote": flawed} if flawed else {}),
        **({"warnings": warnings} if warnings else {}),
        **({"shared_contract_status": shared} if shared else {}),
        "options": page,
        "pagination": build_pagination_meta(total=len(rows), returned=len(page), offset=offset, limit=limit),
        **({"units": _CHAIN_UNITS} if full else {}),
    }


def calibration_answer(*, full: bool, **settings: Any) -> Dict[str, Any]:
    """Fit Heston's model, and leave out details unless they are wanted. That goes for failures, too."""
    from ..forecast.heston_calibration import calibrate_heston

    answer = calibrate_heston(**settings)
    # Without a chain the answer is the error of a provider, and may list the expirations to choose from.
    return _facts(answer, full) if "retrieved_at" in answer else answer


def _facts(answer: Dict[str, Any], full: bool) -> Dict[str, Any]:
    """Return what holds for the whole answer. A missing price of the underlying is told, other gaps are left out."""
    facts = {
        name: value for name, value in answer.items()
        if name != "options" and (full or name not in _FULL_ONLY) and (value is not None or name == "underlying_price")
    }
    if not full and "underlying_quote" in facts:
        about = facts.pop("underlying_quote")
        about = {name: about[name] for name in ("market_state", "is_delayed", "delay_seconds") if name in about}
        facts.update({"underlying_quote": about} if about else {})
    return facts


def _no_quote_times(chain: Dict[str, Any]) -> Dict[str, Any]:
    reason = f" {chain['warnings'][0]}" if chain.get("provider_attempts") else ""
    return {
        "success": False,
        "error": f"quote_usable_only and max_quote_age_seconds need quote times, which Yahoo does not send.{reason}",
        "error_code": "capability_unavailable",
        "provider": "yahoo",
        "remediation": "Leave both out and look at last_trade_at, or use Tradier, which sends the time of each quote.",
        "related_tools": ["options_provider_status"],
    }


def _matching(
    rows: List[Dict[str, Any]], price: Optional[float], *, option_type: str, min_open_interest: int, min_volume: int,
    min_strike: Optional[float], max_strike: Optional[float], min_moneyness_pct: Optional[float],
    max_moneyness_pct: Optional[float], quote_usable_only: bool, max_quote_age_seconds: Optional[float],
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Return the contracts that pass all filters. If none does, say what is there instead."""
    def within(value: float, low: Optional[float], high: Optional[float]) -> bool:
        return (low is None or value >= low) and (high is None or value <= high)

    def strikes(rows: List[Dict[str, Any]]) -> str:
        found = [row["strike"] for row in rows]
        distances = "" if not price else (
            f", {_moneyness_pct(min(found), price):.1f}% to {_moneyness_pct(max(found), price):.1f}% from the price"
        )
        return f"No strike lies in this range. They go from {min(found):g} to {max(found):g}{distances}."

    steps = [
        (option_type != "both", lambda row: row["side"] == option_type,
         lambda rows: f"This expiration has no {option_type}s."),
        (min_open_interest, lambda row: row["open_interest"] >= min_open_interest,
         lambda rows: f"No contract passes min_open_interest={min_open_interest}. "
                      f"The largest open interest is {max(row['open_interest'] for row in rows)}."),
        (min_volume, lambda row: row["volume"] >= min_volume,
         lambda rows: f"No contract passes min_volume={min_volume}. "
                      f"The largest volume is {max(row['volume'] for row in rows)}."),
        ((min_strike, max_strike) != (None, None), lambda row: within(row["strike"], min_strike, max_strike), strikes),
        ((min_moneyness_pct, max_moneyness_pct) != (None, None),
         lambda row: price and within(_moneyness_pct(row["strike"], price), min_moneyness_pct, max_moneyness_pct),
         strikes if price else lambda rows: "The price of the underlying is missing, so moneyness is unknown."),
        (quote_usable_only, lambda row: row["quote_usable_for_live_analysis"],
         lambda rows: "None of these contracts has a current quote with a bid and an ask."),
        (max_quote_age_seconds is not None,
         lambda row: row["quote_age_seconds"] is not None and row["quote_age_seconds"] <= max_quote_age_seconds,
         lambda rows: f"No contract passes max_quote_age_seconds={max_quote_age_seconds}. "
                      f"The newest quote is {min(_ages(rows), default=float('inf')):g} seconds old."),
    ]
    for wanted, keep, what_is_there in steps:
        kept = [row for row in rows if keep(row)] if wanted else rows
        if not kept:
            return [], what_is_there(rows)
        rows = kept
    return rows, None


def _ages(rows: List[Dict[str, Any]]) -> List[float]:
    return [row["quote_age_seconds"] for row in rows if row["quote_age_seconds"] is not None]


def _moneyness_pct(strike: float, price: float) -> float:
    """Distance of a strike from the price. In binary numbers 1.1 would be a little more than 10% above 1."""
    base = Decimal(str(price))
    return float((Decimal(str(strike)) - base) * 100 / base)


def _ordered(rows: List[Dict[str, Any]], sort_by: str, price: Optional[float]) -> List[Dict[str, Any]]:
    def key(row: Dict[str, Any]) -> tuple[Any, ...]:
        first = {
            "nearest_strike": abs(row["strike"] - (price or 0.0)),
            "open_interest": -row["open_interest"], "volume": -row["volume"],
        }.get(sort_by, 0.0)
        return first, row["strike"], row["side"], str(row["contract"])

    return sorted(rows, key=key)


def _quote_quality(rows: List[Dict[str, Any]], chain: Dict[str, Any]) -> tuple[str, Optional[str]]:
    """Sum up how far the quotes can be trusted, and say what stands in the way."""
    usable = sum(row["quote_usable_for_live_analysis"] for row in rows)
    if usable == len(rows):
        return "live_usable", None
    two_sided = any(row.get("quote_usability_reason") not in _NO_PRICE for row in rows)
    unknown_age = two_sided and not provider_has_quote_times(chain["provider"])
    quality = "partially_usable" if usable else "quote_freshness_unavailable" if unknown_age else "unusable"
    if not chain["market_open"]:
        return quality, (
            "US options trade from 9:30 to 16:00 New York time. Until then quotes are missing or from the last session."
        )
    if unknown_age:
        traded = chain["newest_trade_at"]
        age = None if traded is None else format_age_seconds(time.time() - parse_iso_utc(traded).timestamp())
        newest = f" The newest trade in this chain is {age} old." if age else ""
        return quality, (
            f"Yahoo does not say how old its quotes are.{newest} Check prices with your broker before you trade."
        )
    return quality, (
        f"{len(rows) - usable} of {len(rows)} contracts have no current quote with a bid and an ask. "
        "quote_usability_reason says why."
    )


def _compact_rows(rows: List[Dict[str, Any]]) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Leave out details, and tell what all contracts have in common only once."""
    rows = [
        {name: value for name, value in row.items() if value is not None and name not in _FULL_ONLY_IN_ROWS}
        for row in rows
    ]
    shared = {
        name: value for name, value in (rows[0].items() if len(rows) > 1 else ())
        if name not in _OWN_FIELDS and all(row.get(name) == value for row in rows)
    }
    return shared, [{name: value for name, value in row.items() if name not in shared} for row in rows]
