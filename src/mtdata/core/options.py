"""Options chain, expiration, and pricing tools."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Annotated, Any, Callable, Dict, Literal, Optional

from pydantic import Field

from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import normalize_output_verbosity_detail

from ..forecast.option_inputs import (
    DEFAULT_RATE,
    Refused,
    choice,
    number,
    whole_number,
    wrong,
)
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
            "symbol", name, f"{name} does not look like a US listing. In the US, {listed[1]} can be another company.",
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


@mcp.tool()
def options_provider_status(
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Say from which provider option chains come, according to the settings.

    No provider is asked, so this does not show whether one answers. Run
    ``options_expirations`` to find out.
    """
    from .options_use_cases import provider_status

    return _answer("options_provider_status", lambda: provider_status(full=_is_full(detail)), detail=detail)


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
        Field(description="Lowest distance of the strike from the underlying price, in percent; -5 is 5% below."),
    ] = None,
    max_moneyness_pct: Annotated[
        Optional[float],
        Field(description="Highest distance of the strike from the underlying price, in percent; 5 is 5% above."),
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
    """Show the option chain of a US-listed share, fund or index, with volatility and Greeks.

    A chain has the calls and puts for one expiration, by default the next one
    that still trades. Compact answers have the 20 contracts nearest to the
    price of the underlying, and ``detail=full`` has 200. Filters apply before
    ``limit`` and ``offset``.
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
        "options_chain", make, symbol=symbol, expiration=expiration, option_type=option_type, limit=limit,
        detail=detail,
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
    option_type: Literal["otm", "call", "put", "both"] = "otm",  # type: ignore
    risk_free_rate: float = DEFAULT_RATE,
    dividend_yield: Optional[float] = None,
    min_open_interest: Annotated[int, Field(ge=0)] = 0,
    min_volume: Annotated[int, Field(ge=0)] = 0,
    max_contracts: Annotated[int, Field(ge=5)] = 25,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Fit Heston's volatility model to the options of one expiration.

    The five numbers in ``params`` price barrier options with
    ``options_barrier_price --model heston``, if those end at about the same
    time. ``kappa`` and ``theta`` are set and not fitted, because one
    expiration does not show them. ``usable_for_pricing`` says whether the
    model comes close enough to the quotes, and ``calibration_data_status``
    whether these quotes are current. Without ``expiration`` the next one is
    taken that is at least 7 days away.
    """
    from .options_use_cases import calibration_answer

    def make() -> Dict[str, Any]:
        return calibration_answer(
            symbol=_underlier(symbol),
            expiration=_expiration(expiration),
            option_type=choice("option_type", option_type, ("otm", "call", "put", "both")),
            risk_free_rate=number("risk_free_rate", risk_free_rate),
            dividend_yield=None if dividend_yield is None else number("dividend_yield", dividend_yield),
            min_open_interest=whole_number("min_open_interest", min_open_interest, minimum=0),
            min_volume=whole_number("min_volume", min_volume, minimum=0),
            max_contracts=whole_number("max_contracts", max_contracts, minimum=5),
            full=_is_full(detail),
        )

    return _answer(
        "options_heston_calibrate", make, symbol=symbol, expiration=expiration, option_type=option_type,
        max_contracts=max_contracts, detail=detail,
    )
