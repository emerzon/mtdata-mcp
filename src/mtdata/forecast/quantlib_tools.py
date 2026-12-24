"""Prices and Greeks of barrier options from QuantLib."""

from __future__ import annotations

import datetime as _dt
import math
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

from ..utils.coercion import coerce_finite_float
from .option_inputs import (
    DEFAULT_RATE,
    Refused,
    choice,
    number,
    percent_warnings,
    wrong,
)

_DEFAULT_QUANTLIB_CALENDAR = "UnitedStates.NYSE"
_DEFAULT_MATURITY_BASIS = "calendar_days"
_QUANTLIB_CALENDAR_TIMEZONES = {
    "NullCalendar": "UTC",
    "WeekendsOnly": "UTC",
    "TARGET": "Europe/Brussels",
    "UnitedStates": "America/New_York",
    "UnitedStates.NYSE": "America/New_York",
    "UnitedStates.GovernmentBond": "America/New_York",
    "UnitedStates.Settlement": "America/New_York",
    "Japan": "Asia/Tokyo",
    "UnitedKingdom": "Europe/London",
    "UnitedKingdom.Exchange": "Europe/London",
    "UnitedKingdom.Settlement": "Europe/London",
    "Canada": "America/Toronto",
    "Canada.TSX": "America/Toronto",
    "Australia": "Australia/Sydney",
    "HongKong": "Asia/Hong_Kong",
    "Switzerland": "Europe/Zurich",
    "Germany": "Europe/Berlin",
    "Germany.FrankfurtStockExchange": "Europe/Berlin",
    "SouthKorea": "Asia/Seoul",
    "China": "Asia/Shanghai",
    "India": "Asia/Kolkata",
    "Brazil": "America/Sao_Paulo",
    "Italy": "Europe/Rome",
    "France": "Europe/Paris",
    "Singapore": "Asia/Singapore",
    "Taiwan": "Asia/Taipei",
    "Poland": "Europe/Warsaw",
    "Sweden": "Europe/Stockholm",
    "Denmark": "Europe/Copenhagen",
    "Norway": "Europe/Oslo",
    "Finland": "Europe/Helsinki",
    "NewZealand": "Pacific/Auckland",
    "SouthAfrica": "Africa/Johannesburg",
    "Mexico": "America/Mexico_City",
    "Argentina": "America/Argentina/Buenos_Aires",
    "Hungary": "Europe/Budapest",
    "CzechRepublic": "Europe/Prague",
    "Iceland": "Atlantic/Reykjavik",
    "Russia": "Europe/Moscow",
    "SaudiArabia": "Asia/Riyadh",
    "Thailand": "Asia/Bangkok",
    "Turkey": "Europe/Istanbul",
    "Israel": "Asia/Jerusalem",
}
# Steps in time, price and variance. 400 time steps instead of 100 lowered the largest error of 30 known prices from 5.2%
# to 1.2%.
_HESTON_GRID = (400, 100, 50)
# How wrong the grid may price plain options with the same parameters: a share of the knock-out price, or for cheap
# options a share of spot. Of 151 knock-outs with prices from Monte Carlo this refuses 98% of the 56 that are off by more
# than 2%, and 8% of the others. It refuses none of 98 ordinary cases.
_GRID_ERROR_LIMIT, _WORTHLESS = 0.005, 5e-5
_BARRIER_MODELS = ("black_scholes_merton", "heston")
_BARRIER_TYPES = ("up_in", "up_out", "down_in", "down_out")
_CALENDAR_ALIASES = {"nyse": "unitedstates.nyse", "unitedstates": "unitedstates.nyse"}
_BARRIER_UNITS = {
    "price": "per unit of the underlying, in the currency of spot, strike and barrier",
    "delta": "change of the price if spot rises by 1",
    "gamma": "change of delta if spot rises by 1",
    "vega_per_vol_point": "change of the price if volatility rises by 0.01",
}
_QUANTLIB_SETTINGS_LOCK = threading.RLock()


@contextmanager
def quantlib_on(day: _dt.date) -> Iterator[Any]:
    """Lend QuantLib with ``day`` as its date. That date is global, so the lock lets in one caller at a time."""
    ql = load_quantlib()
    with _QUANTLIB_SETTINGS_LOCK:
        settings = ql.Settings.instance()
        before = settings.evaluationDate
        settings.evaluationDate = ql.Date.from_date(day)
        try:
            yield ql
        finally:
            settings.evaluationDate = before


def load_quantlib() -> Any:
    try:
        import QuantLib
    except ImportError as ex:
        raise Refused(
            "This tool needs QuantLib. Install it with: pip install QuantLib", "dependency_missing",
        ) from ex
    return QuantLib


def flat_market(
    ql: Any, today: Any, spot: float, rate: float, dividend: float, vol: float, heston: Optional[Dict[str, float]],
) -> Any:
    """A process with flat rates, and with one volatility or the parameters of Heston's model."""
    day_count = ql.Actual365Fixed()
    quote = ql.QuoteHandle(ql.SimpleQuote(spot))
    rates = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, day_count))
    dividends = ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, day_count))
    if heston is not None:
        parameters = (heston[name] for name in ("v0", "kappa", "theta", "sigma", "rho"))
        return ql.HestonProcess(rates, dividends, quote, *parameters)
    vols = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, day_count))
    return ql.BlackScholesMertonProcess(quote, dividends, rates, vols)


def _exact_heston_engine(ql: Any, model: Any) -> Any:
    # The default integration was off by up to 0.006 at spot 100, this one by less than 1e-9.
    return ql.AnalyticHestonEngine(model, 1e-10, 100_000)


def _quantlib_pricing_assumptions(
    model: str,
    *,
    calendar: str,
    maturity_basis: str,
) -> Dict[str, str]:
    return {
        "source": "QuantLib",
        "model": model,
        "day_count": "Actual365Fixed",
        "calendar": calendar,
        "rate_compounding": "continuous_flat",
        "maturity_basis": maturity_basis,
    }


def _normalize_quantlib_calendar_name(calendar: Any) -> str:
    name = str(calendar or _DEFAULT_QUANTLIB_CALENDAR).strip()
    return name or _DEFAULT_QUANTLIB_CALENDAR


def _valuation_timezone_for_calendar(calendar_name: Any) -> Optional[str]:
    name = _normalize_quantlib_calendar_name(calendar_name)
    return _QUANTLIB_CALENDAR_TIMEZONES.get(name) or _QUANTLIB_CALENDAR_TIMEZONES.get(name.split(".")[0])


def _default_valuation_date(
    calendar_name: Any,
    *,
    now_utc: Optional[_dt.datetime] = None,
) -> tuple[_dt.date, str, str, Optional[str]]:
    mapped_timezone = _valuation_timezone_for_calendar(calendar_name)
    if mapped_timezone is None:
        timezone_name = "UTC"
        source = "utc_fallback"
        warning = (
            f"No IANA timezone is mapped for calendar {calendar_name!r}; "
            "valuation_date used UTC. Pass valuation_date explicitly."
        )
    else:
        timezone_name = mapped_timezone
        source = "default_calendar_local_date"
        warning = None
    current_utc = now_utc or _dt.datetime.now(_dt.timezone.utc)
    return (
        current_utc.astimezone(ZoneInfo(timezone_name)).date(),
        timezone_name,
        source,
        warning,
    )


def _valuation_day(value: Any, calendar_name: str) -> tuple[_dt.date, str, str, Optional[str]]:
    """Return the day to price for, its time zone, where the day comes from, and a warning if that is unsure."""
    if value in (None, ""):
        return _default_valuation_date(calendar_name)
    try:
        day = _dt.datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except ValueError:
        raise wrong(
            "valuation_date", value, f"Invalid valuation_date: {value}. Use YYYY-MM-DD.",
            code="invalid_valuation_date", expected_format="YYYY-MM-DD",
        ) from None
    if not 1901 <= day.year < 2200:
        raise wrong("valuation_date", value, "valuation_date must lie between 1901 and 2199.")
    return day, _valuation_timezone_for_calendar(calendar_name) or "UTC", "explicit", None


def _resolve_quantlib_calendar(ql: Any, calendar_name: Any) -> tuple[Any, str]:
    """Find a calendar by its name in QuantLib, such as TARGET or UnitedStates.NYSE, in capitals or not."""
    wanted = _normalize_quantlib_calendar_name(calendar_name).lower()
    class_name, _, market = _CALENDAR_ALIASES.get(wanted, wanted).partition(".")
    for kind in vars(ql).values():
        if isinstance(kind, type) and issubclass(kind, ql.Calendar) and kind.__name__.lower() == class_name:
            markets = {name.lower(): name for name, value in vars(kind).items() if isinstance(value, int)}
            try:
                if not market:
                    return kind(), kind.__name__
                return kind(getattr(kind, markets[market])), f"{kind.__name__}.{markets[market]}"
            except (AttributeError, KeyError, TypeError):
                break
    raise wrong(
        "calendar",
        calendar_name,
        f"Invalid calendar: {calendar_name}. Use a calendar of QuantLib, such as UnitedStates.NYSE, TARGET, "
        "WeekendsOnly or NullCalendar.",
        code="invalid_calendar",
        valid_values=sorted(_QUANTLIB_CALENDAR_TIMEZONES),
    )


def _maturity(ql: Any, today: Any, calendar: Any, days: float, basis: str) -> tuple[Any, float]:
    """Return the day of expiry, and the share of the time until then that the option really has.

    QuantLib counts whole days only, so 1.25 days are priced as 62.5% of two days.
    """
    try:
        if basis == "business_days":
            if days != int(days):
                raise wrong(
                    "maturity_days", days, "maturity_days must be a whole number with maturity_basis=business_days.",
                )
            return calendar.advance(today, int(days), ql.Days), 1.0
        whole = math.ceil(days)
        return today + whole, days / whole
    except (RuntimeError, TypeError) as ex:  # TypeError: the number of days does not fit into QuantLib's integer.
        raise wrong("maturity_days", days, "maturity_days is too long. QuantLib knows dates up to 2199.") from ex


class _OutsideEngineRange(ValueError):
    """QuantLib's grid cannot price options with these Heston parameters."""


def _differences(value: Callable[[float], float], at: float, step: float) -> tuple[float, float]:
    """Slope and curvature of ``value``."""
    below, here, above = value(at - step), value(at), value(at + step)
    return (above - below) / (2 * step), (above - 2 * here + below) / step**2


def _price_option(
    ql: Any,
    today: Any,
    maturity: Any,
    *,
    spot: float,
    strike: float,
    barrier: Optional[float],
    option_type: str,
    barrier_type: str,
    rebate: float,
    rate: float,
    dividend: float,
    vol: float,
    heston: Optional[Dict[str, float]],
    time_share: float = 1.0,
) -> Dict[str, Optional[float]]:
    """Price a barrier option, or a plain one if ``barrier`` is None, with its Greeks.

    ``time_share`` is the part of the time until ``maturity`` that the option has. A shorter time has the same effect as
    lower rates and a lower volatility.
    """
    if heston is not None:
        # QuantLib's exact engine fails if rho is exactly -1 or 1.
        rho = max(1e-9 - 1, min(1 - 1e-9, heston["rho"]))
        heston = {**{name: value * time_share for name, value in heston.items()}, "rho": rho}
    exercise = ql.EuropeanExercise(maturity)
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if option_type == "call" else ql.Option.Put, strike)

    def with_barrier(kind: str, rebate: float) -> Any:
        code = {
            "up_in": ql.Barrier.UpIn, "up_out": ql.Barrier.UpOut,
            "down_in": ql.Barrier.DownIn, "down_out": ql.Barrier.DownOut,
        }[kind]
        return ql.BarrierOption(code, barrier, rebate, payoff, exercise)

    option = ql.VanillaOption(payoff, exercise) if barrier is None else with_barrier(barrier_type, rebate)

    def process(spot: float = spot, vol: float = vol) -> Any:
        return flat_market(
            ql, today, spot, rate * time_share, dividend * time_share, vol * math.sqrt(time_share), heston,
        )

    def value(spot: float = spot, vol: float = vol) -> float:
        if heston is not None:
            option.setPricingEngine(_exact_heston_engine(ql, ql.HestonModel(process(spot))))
        elif barrier is None:
            option.setPricingEngine(ql.AnalyticEuropeanEngine(process(spot, vol)))
        else:
            option.setPricingEngine(ql.AnalyticBarrierEngine(process(spot, vol)))
        return float(option.NPV())

    vega = None
    if heston is not None and barrier is not None:
        model = ql.HestonModel(process())
        engine = ql.FdHestonBarrierEngine(model, *_HESTON_GRID)
        option.setPricingEngine(engine)
        price, delta, gamma = float(option.NPV()), float(option.delta()), float(option.gamma())
        knock_out = price
        if barrier_type.endswith("_in"):
            twin = with_barrier(barrier_type.replace("_in", "_out"), 0.0)
            twin.setPricingEngine(engine)
            knock_out = float(twin.NPV())
        _check_heston_grid(ql, model, exercise, levels=(strike, barrier), knock_out=knock_out, spot=spot)
    else:
        price = value()
        distance = spot if barrier is None else abs(barrier - spot)
        delta, gamma = _differences(lambda spot: value(spot=spot), spot, min(1e-4 * spot, 0.25 * distance))
        if heston is None:
            vega, _ = _differences(lambda vol: value(vol=vol), vol, 0.05 * vol)

    # A knock-in is a plain option less a knock-out, so one that is worth nothing can end just below zero.
    if -_WORTHLESS * spot <= price < 0 and (barrier is None or barrier_type.endswith("_in")):
        price = 0.0
    if not math.isfinite(price) or price < 0:
        raise ValueError("Option premium must be finite and nonnegative.")
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega}


def _check_heston_grid(
    ql: Any, model: Any, exercise: Any, *, levels: tuple[float, float], knock_out: float, spot: float,
) -> None:
    """Refuse a price from the grid if it is wrong for plain options at the strike and at the barrier.

    The grid breaks down when variance is often close to zero, and a finer one does not help. Over years its small
    errors add up, while less and less is left of the knock-out.
    """
    worst = 0.0
    for level in levels:
        # Out of the money, because the grid is a little off for all options far in the money.
        side = ql.Option.Call if level >= spot else ql.Option.Put
        option = ql.VanillaOption(ql.PlainVanillaPayoff(side, level), exercise)
        option.setPricingEngine(_exact_heston_engine(ql, model))
        exact = option.NPV()
        option.setPricingEngine(ql.FdHestonVanillaEngine(model, *_HESTON_GRID))
        worst = max(worst, abs(option.NPV() - exact))
    if not worst <= max(_GRID_ERROR_LIMIT * knock_out, _WORTHLESS * spot):
        ratio = 4 * model.kappa() * model.theta() / model.sigma() ** 2
        raise _OutsideEngineRange(
            "QuantLib's grid is not exact enough for this option: with the same Heston parameters it misses the known "
            f"price of a plain option by {worst:.2g}. That happens if variance is often close to zero "
            f"(4 * kappa * theta / sigma^2 is {ratio:.2g}), or if the option lives for years."
        )


def price_barrier_option_quantlib(
    *,
    spot: float,
    strike: float,
    barrier: float,
    maturity_days: float,
    option_type: str = "call",
    barrier_type: Optional[str] = None,
    risk_free_rate: Optional[float] = None,
    dividend_yield: float = 0.0,
    volatility: Optional[float] = None,
    rebate: float = 0.0,
    valuation_date: Optional[str] = None,
    calendar: str = _DEFAULT_QUANTLIB_CALENDAR,
    maturity_basis: str = _DEFAULT_MATURITY_BASIS,
    model: str = "black_scholes_merton",
    heston_v0: Optional[float] = None,
    heston_kappa: Optional[float] = None,
    heston_theta: Optional[float] = None,
    heston_sigma: Optional[float] = None,
    heston_rho: Optional[float] = None,
    barrier_already_hit: bool = False,
) -> Dict[str, Any]:
    """Price a European barrier option with QuantLib.

    An explicit prior knock-out assumes its on-hit rebate was settled before
    valuation. Such historical cashflows are excluded from remaining premium.
    """
    heston = {
        "heston_v0": heston_v0, "heston_kappa": heston_kappa, "heston_theta": heston_theta,
        "heston_sigma": heston_sigma, "heston_rho": heston_rho,
    }
    try:
        contract = {
            "spot": number("spot", spot, above=0),
            "strike": number("strike", strike, above=0),
            "barrier": number("barrier", barrier, above=0),
            "option_type": choice("option_type", option_type, ("call", "put")),
            "rebate": number("rebate", rebate, minimum=0),
        }
        kind = "down_out" if contract["barrier"] < contract["spot"] else "up_out"
        if barrier_type is not None:
            kind = choice("barrier_type", barrier_type, _BARRIER_TYPES)
        elif barrier_already_hit:
            raise wrong(
                "barrier_type", None,
                "barrier_type is needed with barrier_already_hit: after a hit a knock-out is worth nothing, and a "
                "knock-in is a plain option.",
                valid_values=list(_BARRIER_TYPES),
            )
        return _price_contract(
            {**contract, "barrier_type": kind},
            type_was_derived=barrier_type is None,
            days=number("maturity_days", maturity_days, above=0),
            basis=choice("maturity_basis", maturity_basis, ("calendar_days", "business_days")),
            rate=None if risk_free_rate is None else number("risk_free_rate", risk_free_rate),
            dividend=number("dividend_yield", dividend_yield),
            volatility=volatility,
            model=choice("model", model, _BARRIER_MODELS),
            heston=heston,
            already_hit=bool(barrier_already_hit),
            valuation_date=valuation_date,
            calendar=calendar,
        )
    except Refused as ex:
        return ex.answer


def _price_contract(
    contract: Dict[str, Any],
    *,
    type_was_derived: bool,
    days: float,
    basis: str,
    rate: Optional[float],
    dividend: float,
    volatility: Any,
    model: str,
    heston: Dict[str, Any],
    already_hit: bool,
    valuation_date: Optional[str],
    calendar: str,
) -> Dict[str, Any]:
    state = _barrier_option_status(
        barrier_type=contract["barrier_type"], spot=contract["spot"], barrier=contract["barrier"],
        barrier_already_hit=already_hit,
    )
    parameters, vol = _volatility_inputs(model, heston, volatility, needed=state != "knocked_out")
    warnings = [
        *_contract_warnings(contract, state=state, already_hit=already_hit),
        *percent_warnings(risk_free_rate=rate, dividend_yield=dividend),
    ]
    if vol is not None and vol >= 5.0:
        warnings.append(f"volatility={vol:g} means {vol:.0%} a year. Write 0.2 for 20%.")
    if rate is None and days > 90 and state != "knocked_out":
        warnings.append(
            f"risk_free_rate was not given, so {DEFAULT_RATE:.0%} was used. It matters for an option this long: a call "
            "at the money for one year costs 11% more at 4%."
        )
    rate = DEFAULT_RATE if rate is None else rate

    calendar_obj, calendar_name = _resolve_quantlib_calendar(load_quantlib(), calendar)
    day, timezone, day_source, day_warning = _valuation_day(valuation_date, calendar_name)
    warnings += [day_warning] if day_warning else []
    with quantlib_on(day) as ql:
        today = ql.Date.from_date(day)
        maturity, time_share = _maturity(ql, today, calendar_obj, days, basis)
        years = (maturity - today) * time_share / 365
        if state == "knocked_out":
            # A rebate for an earlier hit has been paid.
            values = {"price": 0.0 if already_hit else contract["rebate"], "delta": 0.0, "gamma": 0.0, "vega": 0.0}
        else:
            option = {**contract, "barrier": None} if state == "knocked_in" else contract
            try:
                values = _price_option(
                    ql, today, maturity, **option, rate=rate, dividend=dividend, vol=vol or 0.0, heston=parameters,
                    time_share=time_share,
                )
            except _OutsideEngineRange as ex:
                raise Refused(
                    str(ex),
                    "heston_parameters_outside_engine_range",
                    remediation=(
                        "Price with model=black_scholes_merton and a volatility, or with the parameters that "
                        "options_heston_calibrate finds for another expiration."
                    ),
                ) from ex
            except Exception as ex:
                raise Refused(f"QuantLib pricing failed: {ex}", "pricing_failed") from ex
            if values["price"] == 0.0 and not _can_never_pay(contract):
                warnings.append("The option is worth less than the calculation can resolve, so its price is shown as 0.")

    rebate = contract.pop("rebate")
    if values["vega"] is not None:
        values["vega_per_vol_point"] = 0.01 * values["vega"]
    return {
        "success": True,
        "price": values["price"],
        **{
            name: coerce_finite_float(values[name])
            for name in ("delta", "gamma", "vega_per_vol_point") if name in values
        },
        **({"option_status": state} if state else {}),
        **contract,
        **({"barrier_type_derived": True} if type_was_derived else {}),
        **({"rebate": rebate} if rebate else {}),
        **(
            {"rebate_cashflow": "paid_before_valuation" if already_hit else "due_now_and_included_in_price"}
            if rebate and state == "knocked_out" else {}
        ),
        "maturity_days": int(days) if days == int(days) else days,
        # With a part of a day the date depends on the hour of the valuation, which is not known.
        **({"maturity_date": maturity.to_date().isoformat()} if time_share == 1.0 else {}),
        "valuation_date": day.isoformat(),
        "pricing_inputs": {
            "model": model,
            **({"volatility": vol} if vol is not None else {}),
            **{f"heston_{name}": value for name, value in (parameters or {}).items()},
            "risk_free_rate": rate,
            "dividend_yield": dividend,
        },
        **({"warnings": warnings} if warnings else {}),
        "barrier_already_hit": already_hit,
        "barrier_state_source": (
            "explicit_prior_hit" if already_hit else "spot_at_or_beyond_barrier" if state
            else "assumed_unhit_at_valuation"
        ),
        "valuation_timezone": timezone,
        "valuation_date_source": day_source,
        "time_to_maturity_years": years,
        "greeks_method": (
            "knocked_out" if state == "knocked_out"
            else "central_difference" if parameters is None or state == "knocked_in" else "heston_grid"
        ),
        "pricing_assumptions": {
            **_quantlib_pricing_assumptions(
                _barrier_model_label(model=model, heston_params=parameters, knocked_status=state),
                calendar=calendar_name,
                maturity_basis=basis,
            ),
            **({"heston_fd_grid": "t={},x={},v={}".format(*_HESTON_GRID)} if parameters and not state else {}),
        },
        "units": _BARRIER_UNITS,
    }


def _volatility_inputs(
    model: str, heston: Dict[str, Any], volatility: Any, *, needed: bool,
) -> tuple[Optional[Dict[str, float]], Optional[float]]:
    """Return Heston's parameters or the volatility, whichever the model uses."""
    given = [name for name, value in heston.items() if value is not None]
    if model == "heston":
        if volatility is not None:
            raise wrong(
                "volatility", volatility,
                "volatility has no effect with model=heston, where heston_v0 sets its level. Leave it out.",
            )
        missing = [name for name in heston if name not in given]
        if missing:
            raise wrong(
                ",".join(missing), None,
                f"model=heston needs all five parameters. Missing: {', '.join(missing)}.",
                missing_parameters=missing,
                remediation=(
                    "Take the five values from params of options_heston_calibrate, or use model=black_scholes_merton "
                    "with a volatility."
                ),
            )
        parameters = {
            name.removeprefix("heston_"): number(name, value, above=None if name == "heston_rho" else 0)
            for name, value in heston.items()
        }
        if not -1 <= parameters["rho"] <= 1:
            raise wrong("heston_rho", parameters["rho"], "heston_rho must lie between -1 and 1.")
        return parameters, None
    if given:
        raise wrong(
            "model", model, f"{', '.join(given)} needs model=heston. Leave it out, or switch the model.",
        )
    if volatility is None and needed:
        raise wrong(
            "volatility", None,
            "volatility is missing. It decides the price more than any other input.",
            remediation=(
                "Take implied_volatility of a similar option from options_chain, or volatility_annualized from "
                "forecast_volatility_estimate. 0.2 means 20% a year."
            ),
        )
    return None, None if volatility is None else number("volatility", volatility, above=0)


def _contract_warnings(contract: Dict[str, Any], *, state: Optional[str], already_hit: bool) -> List[str]:
    """Say when a contract is probably not the one that was meant."""
    spot, strike, barrier = contract["spot"], contract["strike"], contract["barrier"]
    side, effect = contract["barrier_type"].split("_")
    if state and not already_hit:
        outcome = f"so this option is {state.replace('_', ' ')} at once"
        if barrier == spot:
            return [f"The barrier equals spot, {outcome}."]
        place, other = ("below", "down") if side == "up" else ("above", "up")
        return [f"The barrier {barrier:g} is {place} spot {spot:g}, {outcome}. Did you mean {other}_{effect}?"]
    if not state and _can_never_pay(contract):
        return [
            f"This option can never pay off: price cannot pass the strike {strike:g} without touching the barrier "
            f"{barrier:g}, which ends the option." + (" Its value is that of the rebate." if contract["rebate"] else "")
        ]
    return []


def _can_never_pay(contract: Dict[str, Any]) -> bool:
    """Tell whether the price can only reach the strike through the barrier that ends the option."""
    kind = (contract["barrier_type"], contract["option_type"])
    return (
        kind == ("up_out", "call") and contract["strike"] >= contract["barrier"]
        or kind == ("down_out", "put") and contract["strike"] <= contract["barrier"]
    )


def _barrier_option_status(
    *,
    barrier_type: str,
    spot: float,
    barrier: float,
    barrier_already_hit: bool = False,
) -> Optional[str]:
    kind = str(barrier_type)
    if bool(barrier_already_hit):
        return "knocked_out" if kind.endswith("_out") else "knocked_in"
    if kind.startswith("up_") and barrier <= spot:
        return "knocked_out" if kind.endswith("_out") else "knocked_in"
    if kind.startswith("down_") and barrier >= spot:
        return "knocked_out" if kind.endswith("_out") else "knocked_in"
    return None


def _barrier_model_label(
    *,
    model: str,
    heston_params: Optional[Dict[str, float]],
    knocked_status: Optional[str] = None,
) -> str:
    if knocked_status == "knocked_out":
        return "already-breached knock-out (rebate)"
    if knocked_status == "knocked_in":
        if heston_params:
            return "already-breached knock-in priced as Heston European vanilla"
        return "already-breached knock-in priced as European vanilla"
    if heston_params or model == "heston":
        return "Heston finite-difference barrier (FdHestonBarrierEngine)"
    return "BlackScholesMerton analytic barrier"
