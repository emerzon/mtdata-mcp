"""Options chain, expiration, and pricing tools."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Annotated, Any, Callable, Dict, Literal, Optional

from pydantic import Field

from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import normalize_output_verbosity_detail

from ..forecast.option_inputs import Refused, choice, number, whole_number, wrong
from ..shared.schema import DetailLiteral
from ..shared.symbols import (
    NON_US_VENUE_SUFFIXES,
    US_LISTING_SUFFIXES,
    is_probably_crypto_symbol,
    is_probably_forex_symbol,
)
from ._mcp_instance import mcp

logger = logging.getLogger(__name__)

_BARRIER_FULL_DETAIL_FIELDS = frozenset(
    {
        "barrier_already_hit",
        "barrier_state_source",
        "greeks_method",
        "pricing_assumptions",
        "time_to_maturity_years",
        "units",
        "valuation_date_source",
        "valuation_timezone",
    }
)
_OPTIONS_PROVIDER_STATUS_COMPACT_FIELDS = (
    "success",
    "error",
    "error_code",
    "effective_provider",
    "provider_mode",
    "configuration_status",
    "health_status",
    "degraded",
    "recommended_action",
    "warnings",
    "detail",
)
_SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.^=_/-]{0,63}")


def _underlier(symbol: Any) -> str:
    """Return the symbol without the additions of a broker, such as AAPL for AAPL.NAS-24."""
    name = str(symbol or "").strip().upper()
    if not _SYMBOL.fullmatch(name):
        raise wrong("symbol", symbol, "symbol must be a ticker such as AAPL, SPX or BRK.B.", code="invalid_symbol")
    if is_probably_forex_symbol(name) or is_probably_crypto_symbol(name):
        raise wrong(
            "symbol", name, f"{name} has no options here. Only US-listed shares, funds and indices have.",
            code="options_unsupported_symbol",
            remediation="Use a symbol such as AAPL, SPY or SPX. market_ticker has quotes of currencies and coins.",
            related_tools=["market_ticker", "symbols_list"],
        )
    name = re.sub(r"[._-]24$", "", name)
    listed = re.fullmatch(r"(.+)[._-]([A-Z0-9]+)", name)
    if listed and listed[2] in US_LISTING_SUFFIXES and listed[2] not in NON_US_VENUE_SUFFIXES:
        name = listed[1]
        listed = re.fullmatch(r"(.+)[._-]([A-Z0-9]+)", name)
    if listed and (listed[2] in NON_US_VENUE_SUFFIXES or re.fullmatch(r"[A-Z]{2,}", listed[2])):
        raise wrong(
            "symbol", name, f"{name} is not listed in the US. {listed[1]} there can be another company.",
            code="options_unsupported_symbol",
            remediation=f"If you mean the US listing, use {listed[1]}.",
            related_tools=["symbols_list", "market_ticker"],
        )
    return name


def _expiration(value: Any) -> Optional[str]:
    """Accept a date, or a distance such as 30d."""
    text = str(value or "").strip().lower()
    if not text or re.fullmatch(r"[1-9]\d{0,3}d", text):
        return text or None
    try:
        if date.fromisoformat(text).isoformat() == text:
            return text
    except ValueError:
        pass
    raise wrong(
        "expiration", value,
        f"Invalid expiration: {value}. Use a date such as 2026-07-17, or 30d for the listed date nearest to 30 days.",
        code="invalid_expiration", expected_format="YYYY-MM-DD or 30d",
    )


def _bounds(name: str, unit: str, low: Any, high: Any) -> Dict[str, Optional[float]]:
    """Check two ends of a range, each of which may be open."""
    names = (f"min_{name}{unit}", f"max_{name}{unit}")
    ends = [None if value is None else number(key, value) for key, value in zip(names, (low, high))]
    if None not in ends and ends[0] > ends[1]:
        raise wrong(",".join(names), f"{low}, {high}", f"{names[0]} is larger than {names[1]}.")
    return dict(zip(names, ends))


def _answer(operation: str, make: Callable[[], Dict[str, Any]], **fields: Any) -> Dict[str, Any]:
    """Run a tool and log it. What keeps it from answering is an answer, too."""
    def run() -> Dict[str, Any]:
        try:
            return make()
        except Refused as refusal:
            return refusal.answer

    return run_logged_operation(logger, operation=operation, func=run, **fields)


def _is_full(detail: Any) -> bool:
    return normalize_output_verbosity_detail(detail) == "full"


def _options_provider_readiness() -> Dict[str, Any]:
    from ..bootstrap.settings import options_data_config

    provider = str(getattr(options_data_config, "provider", "yahoo")).strip().lower()
    allowed_provider_values = {"auto", "tradier", "yahoo"}
    provider_configuration_valid = provider in allowed_provider_values
    api_key_configured = bool(getattr(options_data_config, "api_key", None))
    configuration_error_code = None
    if not provider_configuration_valid:
        effective_provider = "yahoo"
        configured_provider_ready = False
        configured_provider_status = "invalid_using_fallback"
        configuration_error_code = "options_provider_invalid"
        recommendation = (
            f"MTDATA_OPTIONS_PROVIDER={provider!r} is unsupported. mtdata will "
            "use anonymous Yahoo only as an explicit best-effort fallback until "
            "the setting is corrected."
        )
    elif provider == "tradier" and not api_key_configured:
        effective_provider = "yahoo"
        configured_provider_ready = False
        configured_provider_status = "misconfigured_using_fallback"
        recommendation = (
            "Configured Tradier mode is missing MTDATA_OPTIONS_API_KEY. mtdata will "
            "retry anonymous Yahoo cookie/crumb access as a best-effort fallback, but reliable "
            "options chains still require Tradier credentials."
        )
    else:
        effective_provider = (
            "tradier" if provider == "auto" and api_key_configured
            else "yahoo" if provider == "auto"
            else provider
        )
        configured_provider_ready = effective_provider == "yahoo" or (
            effective_provider == "tradier" and api_key_configured
        )
        configured_provider_status = (
            "ready_degraded"
            if configured_provider_ready and effective_provider == "yahoo"
            else "ready"
            if configured_provider_ready
            else "unsupported"
        )
        recommendation = (
            "Yahoo options data uses anonymous cookie/crumb access and may still return "
            "401/429. For reliable chains, set MTDATA_OPTIONS_PROVIDER=tradier and "
            "MTDATA_OPTIONS_API_KEY."
        ) if effective_provider == "yahoo" else None
    chain_request_supported = effective_provider in {"yahoo", "tradier"}
    provider_mode = (
        "anonymous_fallback" if effective_provider == "yahoo" else "credentialed"
    )
    action_required = (
        "correct_options_provider"
        if not provider_configuration_valid
        else None
        if chain_request_supported
        else "configure_options_provider"
    )
    remediation = None
    if not provider_configuration_valid:
        remediation = (
            "Set MTDATA_OPTIONS_PROVIDER to one of: auto, tradier, yahoo; then "
            "restart mtdata."
        )
    elif not chain_request_supported:
        remediation = (
            "Set MTDATA_OPTIONS_PROVIDER to yahoo or configure Tradier credentials."
        )
    warnings = []
    if not provider_configuration_valid:
        warnings.append(
            f"Invalid MTDATA_OPTIONS_PROVIDER value {provider!r}; effective "
            "provider fallback is yahoo."
        )
    if provider_mode == "anonymous_fallback":
        warnings.append(
            "Options chain access is using anonymous Yahoo cookie/crumb fallback; "
            "it is best-effort and may return 401/429."
        )
    out = {
        "configured_provider": provider,
        "effective_provider": effective_provider,
        "api_key_configured": api_key_configured,
        "provider_configuration_valid": provider_configuration_valid,
        "configuration_error_code": configuration_error_code,
        "provider_configured": configured_provider_ready,
        "configured_provider_ready": configured_provider_ready,
        "configured_provider_status": configured_provider_status,
        "local_tools_ready": True,
        "chain_request_supported": chain_request_supported,
        "chain_health_checked": False,
        "chain_provider_reachable": None,
        "chain_data_ready": None,
        "usable_now": None,
        "live_chain_requests_expected_to_work": None,
        "chain_health_status": "unknown_not_checked",
        "degraded": bool(provider_mode == "anonymous_fallback"),
        "provider_mode": provider_mode,
        "supported_providers": ["tradier", "yahoo"],
        "allowed_provider_values": sorted(allowed_provider_values),
        "chain_dependent_tools": [
            "options_expirations",
            "options_chain",
            "options_heston_calibrate",
        ],
        "local_tools": ["options_barrier_price"],
        "action_required": action_required,
        "recommended_action": (
            "correct_provider_configuration"
            if not provider_configuration_valid
            else "configure_tradier_credentials"
            if provider_mode == "anonymous_fallback"
            else None
        ),
        "recommendation": recommendation,
        "remediation": remediation,
    }
    if warnings:
        out["warnings"] = warnings
    return out


@mcp.tool()
def options_provider_status(
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Report configured options-chain provider readiness without querying market data."""
    readiness = _options_provider_readiness()
    invalid_provider = readiness.get("configuration_error_code") == (
        "options_provider_invalid"
    )
    payload: Dict[str, Any] = {
        "success": not invalid_provider,
        **readiness,
        "configuration_status": readiness.get("configured_provider_status"),
        "health_status": readiness.get("chain_health_status"),
    }
    if invalid_provider:
        payload.update(
            {
                "error": (
                    "MTDATA_OPTIONS_PROVIDER contains an unsupported provider "
                    "selection."
                ),
                "error_code": "options_provider_invalid",
                "parameter": "MTDATA_OPTIONS_PROVIDER",
                "value": readiness.get("configured_provider"),
                "valid_values": {
                    "MTDATA_OPTIONS_PROVIDER": readiness.get(
                        "allowed_provider_values"
                    )
                },
            }
        )
    detail_mode = normalize_output_verbosity_detail(detail)
    if detail_mode == "full":
        from ..bootstrap.settings import options_data_config

        payload["tradier_docs"] = "https://documentation.tradier.com/"
        payload["base_url"] = getattr(options_data_config, "base_url", None)
    else:
        compact = {
            key: payload[key]
            for key in _OPTIONS_PROVIDER_STATUS_COMPACT_FIELDS
            if key in payload and payload[key] is not None
        }
        compact["detail"] = "compact"
        payload = compact
    return _answer("options_provider_status", lambda: payload, detail=detail)


@mcp.tool()
def options_expirations(
    symbol: str,
    limit: Annotated[Optional[int], Field(ge=1)] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """List the dates on which options on a US-listed share, fund or index expire.

    Compact answers show the next 12 dates and ``detail=full`` all of them,
    unless ``limit`` is given. The data come from Tradier with an API key, and
    from Yahoo without one, which refuses some requests.
    """
    from .options_use_cases import expirations_answer

    def make() -> Dict[str, Any]:
        full = _is_full(detail)
        rows = (None if full else 12) if limit is None else whole_number("limit", limit, minimum=1)
        return expirations_answer(
            _underlier(symbol), limit=rows, offset=whole_number("offset", offset, minimum=0), full=full,
        )

    return _answer("options_expirations", make, symbol=symbol, limit=limit, offset=offset, detail=detail)


@mcp.tool()
def options_chain(
    symbol: str,
    expiration: Optional[str] = None,
    option_type: Literal["call", "put", "both"] = "both",  # type: ignore
    min_open_interest: Annotated[int, Field(ge=0)] = 0,
    min_volume: Annotated[int, Field(ge=0)] = 0,
    min_strike: Annotated[Optional[float], Field(description="Lowest strike to show.")] = None,
    max_strike: Annotated[Optional[float], Field(description="Highest strike to show.")] = None,
    min_moneyness_pct: Annotated[
        Optional[float],
        Field(description="Lowest distance of the strike from the price of the underlying, in percent; -5 is 5% below."),
    ] = None,
    max_moneyness_pct: Annotated[
        Optional[float],
        Field(description="Highest distance of the strike from the price of the underlying, in percent; 5 is 5% above."),
    ] = None,
    quote_usable_only: bool = False,
    max_quote_age_seconds: Annotated[Optional[int], Field(ge=1)] = None,
    sort_by: Annotated[
        Literal["nearest_strike", "strike", "open_interest", "volume", "moneyness_pct"],
        Field(description="Order of the contracts. nearest_strike starts at the price of the underlying."),
    ] = "nearest_strike",  # type: ignore
    limit: Annotated[Optional[int], Field(ge=1)] = None,
    offset: Annotated[int, Field(ge=0)] = 0,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Show the options on a US-listed share, fund or index for one expiration.

    Without ``expiration`` the next one is shown that still trades. Compact
    answers have the 20 contracts nearest to the price of the underlying, and
    ``detail=full`` has 200. Filters apply before ``limit`` and ``offset``.
    What all contracts have in common is told once in
    ``shared_contract_status``. ``option_chain_quality`` says how far the quotes
    can be trusted: only Tradier tells when an option was quoted.
    """
    from .options_use_cases import CHAIN_ORDERS, chain_answer

    def make() -> Dict[str, Any]:
        full = _is_full(detail)
        return chain_answer(
            _underlier(symbol),
            expiration=_expiration(expiration),
            option_type=choice("option_type", option_type, ("call", "put", "both")),
            min_open_interest=whole_number("min_open_interest", min_open_interest, minimum=0),
            min_volume=whole_number("min_volume", min_volume, minimum=0),
            **_bounds("strike", "", min_strike, max_strike),
            **_bounds("moneyness", "_pct", min_moneyness_pct, max_moneyness_pct),
            quote_usable_only=bool(quote_usable_only),
            max_quote_age_seconds=(
                None if max_quote_age_seconds is None
                else number("max_quote_age_seconds", max_quote_age_seconds, above=0)
            ),
            sort_by=choice("sort_by", sort_by, CHAIN_ORDERS),
            limit=(200 if full else 20) if limit is None else whole_number("limit", limit, minimum=1),
            offset=whole_number("offset", offset, minimum=0),
            full=full,
        )

    return _answer(
        "options_chain", make, symbol=symbol, expiration=expiration, option_type=option_type, limit=limit, detail=detail,
    )


@mcp.tool()
def options_barrier_price(
    spot: float,
    strike: float,
    barrier: float,
    maturity_days: float,
    option_type: Literal["call", "put"] = "call",  # type: ignore
    barrier_type: Optional[Literal["up_in", "up_out", "down_in", "down_out"]] = None,  # type: ignore
    risk_free_rate: Optional[float] = None,
    dividend_yield: float = 0.0,
    volatility: Optional[float] = None,
    rebate: float = 0.0,
    valuation_date: Optional[str] = None,
    calendar: str = "UnitedStates.NYSE",
    maturity_basis: Literal["calendar_days", "business_days"] = "calendar_days",  # type: ignore
    model: Literal["black_scholes_merton", "heston"] = "black_scholes_merton",  # type: ignore
    heston_v0: Optional[float] = None,
    heston_kappa: Optional[float] = None,
    heston_theta: Optional[float] = None,
    heston_sigma: Optional[float] = None,
    heston_rho: Optional[float] = None,
    barrier_already_hit: bool = False,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Price a European barrier option on your machine, without market data.

    The barrier ends a knock-out (``_out``) and starts a knock-in (``_in``).
    Without ``barrier_type`` the option is a knock-out: ``down_out`` if the
    barrier lies below spot, otherwise ``up_out``. ``volatility`` is required,
    unless ``model=heston`` prices with the five parameters from
    ``options_heston_calibrate``. The barrier is watched all the time, not only
    at the close of a day.
    """
    from ..forecast.quantlib_tools import price_barrier_option_quantlib as _impl

    def _run() -> Dict[str, Any]:
        payload = _impl(
            spot=spot,
            strike=strike,
            barrier=barrier,
            maturity_days=maturity_days,
            option_type=option_type,
            barrier_type=barrier_type,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
            rebate=rebate,
            valuation_date=valuation_date,
            calendar=calendar,
            maturity_basis=maturity_basis,
            model=model,
            heston_v0=heston_v0,
            heston_kappa=heston_kappa,
            heston_theta=heston_theta,
            heston_sigma=heston_sigma,
            heston_rho=heston_rho,
            barrier_already_hit=barrier_already_hit,
        )
        if _is_full(detail):
            return payload
        return {name: value for name, value in payload.items() if name not in _BARRIER_FULL_DETAIL_FIELDS}

    return _answer(
        "options_barrier_price",
        _run,
        option_type=option_type,
        barrier_type=barrier_type,
        maturity_days=maturity_days,
        valuation_date=valuation_date,
        calendar=calendar,
        maturity_basis=maturity_basis,
        detail=detail,
    )


@mcp.tool()
def options_heston_calibrate(
    symbol: str,
    expiration: Optional[str] = None,
    valuation_date: Optional[str] = None,
    option_type: Literal["call", "put", "both"] = "call",  # type: ignore
    risk_free_rate: float = 0.02,
    dividend_yield: float = 0.0,
    min_open_interest: Annotated[int, Field(ge=0)] = 0,
    min_volume: Annotated[int, Field(ge=0)] = 0,
    max_contracts: Annotated[int, Field(ge=5)] = 25,
    calendar: str = "UnitedStates.NYSE",
    maturity_basis: Literal["calendar_days", "business_days"] = "calendar_days",  # type: ignore
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Calibrate a single-expiry Heston smile from the options-chain provider.

    This is a cross-sectional fit to one expiration, not a term-structure
    calibration. Mean-reversion speed (kappa) and long-run variance (theta)
    are weakly identified from a single smile slice and should not be used
    as general dynamics for other maturities.

    Tradier requires MTDATA_OPTIONS_API_KEY. Yahoo Finance uses anonymous
    cookie/crumb negotiation and may still return 401 responses. When provider mode is `tradier` or
    `auto`, mtdata retries Yahoo if Tradier is unavailable or misconfigured. For
    reliable options-chain data, configure Tradier with
    MTDATA_OPTIONS_PROVIDER=tradier and MTDATA_OPTIONS_API_KEY. Tradier API
    tokens: https://documentation.tradier.com/. Use `calendar` and
    `maturity_basis` to override the default `UnitedStates.NYSE` /
    `calendar_days` maturity assumptions. The selected expiry must be at least
    seven calendar days after the chain observation date. Calibration requires
    at least five current, two-sided contracts whose last trade is within 15
    minutes of the underlying timestamp. Providers do not supply option quote
    timestamps, so this gate is a last-trade proxy rather than quote
    freshness. The fit is not attempted when that input gate fails. Fits that
    hit parameter or IV-error quality gates return `success=false`,
    `usable_for_pricing=false`, and `calibration_status=rejected`, while
    preserving fitted parameters for diagnostics.
    """
    from ..forecast.quantlib_tools import (
        calibrate_heston_quantlib_from_options as _impl,
    )
    def make() -> Dict[str, Any]:
        return _impl(
            symbol=_underlier(symbol),
            expiration=_expiration(expiration),
            valuation_date=valuation_date,
            option_type=choice("option_type", option_type, ("call", "put", "both")),
            risk_free_rate=number("risk_free_rate", risk_free_rate),
            dividend_yield=number("dividend_yield", dividend_yield),
            min_open_interest=whole_number("min_open_interest", min_open_interest, minimum=0),
            min_volume=whole_number("min_volume", min_volume, minimum=0),
            max_contracts=whole_number("max_contracts", max_contracts, minimum=5),
            calendar=calendar,
            maturity_basis=maturity_basis,
        )

    return _answer(
        "options_heston_calibrate", make, symbol=symbol, expiration=expiration, option_type=option_type,
        max_contracts=max_contracts, detail=detail,
    )
