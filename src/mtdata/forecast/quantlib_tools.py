from __future__ import annotations

"""QuantLib-based pricing and calibration helpers."""

import datetime as _dt
import math
import threading
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

import numpy as np

from ..services.options_service import get_options_chain, get_options_expirations
from ..utils.coercion import coerce_finite_float, finite_real

_DEFAULT_QUANTLIB_CALENDAR = "UnitedStates.NYSE"
_DEFAULT_MATURITY_BASIS = "calendar_days"
_HESTON_CONTRACT_SPOT_SKEW_LIMIT_SECONDS = 900.0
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
_HESTON_SINGLE_EXPIRY_LIMITATIONS = [
    "single_expiry_fit: kappa and theta are weakly identified from one smile slice",
    "do not treat fitted parameters as a general Heston term-structure calibration",
]
_HESTON_CHAIN_PROVENANCE_KEYS = (
    "provider",
    "configured_provider",
    "provider_effective",
    "cached",
    "retrieved_at",
    "provider_attempts",
    "underlying_quote",
)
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
_DEFAULT_RATE = 0.02
_BARRIER_UNITS = {
    "price": "per unit of the underlying, in the currency of spot, strike and barrier",
    "delta": "change of the price if spot rises by 1",
    "gamma": "change of delta if spot rises by 1",
    "vega_per_vol_point": "change of the price if volatility rises by 0.01",
}
_QUANTLIB_SETTINGS_LOCK = threading.RLock()


class Refused(ValueError):
    """What keeps a tool from answering. ``answer`` is the error that the caller gets."""

    def __init__(self, message: str, code: str, **fields: Any) -> None:
        super().__init__(message)
        self.answer = {"success": False, "error": message, "error_code": code, **fields}


def _wrong(parameter: str, value: Any, message: str, *, code: str = "invalid_input", **fields: Any) -> Refused:
    shown = value if value is None or isinstance(value, (int, str)) or finite_real(value) is not None else str(value)
    return Refused(message, code, parameter=parameter, value=shown, **fields)


def _number(name: str, value: Any, *, above: Optional[float] = None, minimum: Optional[float] = None) -> float:
    number = finite_real(value)
    if number is None or (above is not None and number <= above) or (minimum is not None and number < minimum):
        limit = f" above {above:g}" if above is not None else f" of at least {minimum:g}" if minimum is not None else ""
        raise _wrong(name, value, f"{name} must be a number{limit}.")
    return number


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    text = str(value).strip().lower()
    if text not in choices:
        raise _wrong(name, value, f"Invalid {name}: {value}. Use {'|'.join(choices)}.", valid_values=list(choices))
    return text


def percent_warnings(**rates: Optional[float]) -> List[str]:
    """Point out yearly rates that look like percent. They are not refused, because a few countries had such rates."""
    return [
        f"{name}={rate:g} means {rate:.0%} a year. Rates are decimal fractions: write 0.05 for 5%."
        for name, rate in rates.items() if rate is not None and rate >= 1.0
    ]


@contextmanager
def quantlib_on(day: _dt.date) -> Iterator[Any]:
    """Lend QuantLib with ``day`` as its date. That date is global, so the lock lets in one caller at a time."""
    ql = _quantlib()
    with _QUANTLIB_SETTINGS_LOCK:
        settings = ql.Settings.instance()
        before = settings.evaluationDate
        settings.evaluationDate = ql.Date.from_date(day)
        try:
            yield ql
        finally:
            settings.evaluationDate = before


def _quantlib() -> Any:
    try:
        import QuantLib
    except ImportError as ex:
        raise Refused(
            "This tool needs QuantLib. Install it with: pip install QuantLib", "dependency_missing",
        ) from ex
    return QuantLib


def _isolated_quantlib_settings(func: Any) -> Any:
    """Serialize QuantLib global settings and restore the caller's date."""

    @wraps(func)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            import QuantLib as ql
        except Exception:
            return func(*args, **kwargs)
        with _QUANTLIB_SETTINGS_LOCK:
            settings = ql.Settings.instance()
            previous_evaluation_date = settings.evaluationDate
            try:
                return func(*args, **kwargs)
            finally:
                settings.evaluationDate = previous_evaluation_date

    return _wrapped


def _flat_market(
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


def _normalize_maturity_basis(maturity_basis: Any) -> str:
    value = str(maturity_basis or _DEFAULT_MATURITY_BASIS).strip().lower()
    if value not in {"calendar_days", "business_days"}:
        raise ValueError(
            f"Invalid maturity_basis: {maturity_basis}. "
            "Use calendar_days|business_days."
        )
    return value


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
        raise _wrong(
            "valuation_date", value, f"Invalid valuation_date: {value}. Use YYYY-MM-DD.",
            code="invalid_valuation_date", expected_format="YYYY-MM-DD",
        ) from None
    if not 1901 <= day.year < 2200:
        raise _wrong("valuation_date", value, "valuation_date must lie between 1901 and 2199.")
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
    raise _wrong(
        "calendar",
        calendar_name,
        f"Invalid calendar: {calendar_name}. Use a calendar of QuantLib, such as UnitedStates.NYSE, TARGET, "
        "WeekendsOnly or NullCalendar.",
        code="invalid_calendar",
        valid_values=sorted(_QUANTLIB_CALENDAR_TIMEZONES),
    )


def _quantlib_date(ql: Any, day: _dt.date) -> Any:
    return ql.Date(int(day.day), int(day.month), int(day.year))


def _maturity(ql: Any, today: Any, calendar: Any, days: float, basis: str) -> tuple[Any, float]:
    """Return the day of expiry, and the share of the time until then that the option really has.

    QuantLib counts whole days only, so 1.25 days are priced as 62.5% of two days.
    """
    try:
        if basis == "business_days":
            if days != int(days):
                raise _wrong(
                    "maturity_days", days, "maturity_days must be a whole number with maturity_basis=business_days.",
                )
            return calendar.advance(today, int(days), ql.Days), 1.0
        whole = math.ceil(days)
        return today + whole, days / whole
    except (RuntimeError, TypeError) as ex:  # TypeError: the number of days does not fit into QuantLib's integer.
        raise _wrong("maturity_days", days, "maturity_days is too long. QuantLib knows dates up to 2199.") from ex


def _days_to_expiry(
    *,
    ql: Any,
    calendar: Any,
    valuation_day: _dt.date,
    expiry_date: _dt.date,
    maturity_basis: str,
) -> int:
    if maturity_basis == "business_days":
        return int(
            calendar.businessDaysBetween(
                _quantlib_date(ql, valuation_day),
                _quantlib_date(ql, expiry_date),
            )
        )
    return int((expiry_date - valuation_day).days)


def validate_option_rates(risk_free_rate: float, dividend_yield: float) -> Dict[str, Any] | None:
    try:
        _number("risk_free_rate", risk_free_rate)
        _number("dividend_yield", dividend_yield)
    except Refused as ex:
        return ex.answer
    return None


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
        heston = {name: value if name == "rho" else value * time_share for name, value in heston.items()}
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
        return _flat_market(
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

    The grid breaks down when variance is often close to zero, and a finer one does not help.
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
            "QuantLib's grid cannot price barrier options with these Heston parameters: even plain options come out "
            f"wrong. Variance is too often close to zero (4 * kappa * theta / sigma^2 is {ratio:.2g})."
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
            "spot": _number("spot", spot, above=0),
            "strike": _number("strike", strike, above=0),
            "barrier": _number("barrier", barrier, above=0),
            "option_type": _choice("option_type", option_type, ("call", "put")),
            "rebate": _number("rebate", rebate, minimum=0),
        }
        kind = "down_out" if contract["barrier"] < contract["spot"] else "up_out"
        if barrier_type is not None:
            kind = _choice("barrier_type", barrier_type, _BARRIER_TYPES)
        elif barrier_already_hit:
            raise _wrong(
                "barrier_type", None,
                "barrier_type is needed with barrier_already_hit: after a hit a knock-out is worth nothing, and a "
                "knock-in is a plain option.",
                valid_values=list(_BARRIER_TYPES),
            )
        return _price_contract(
            {**contract, "barrier_type": kind},
            type_was_derived=barrier_type is None,
            days=_number("maturity_days", maturity_days, above=0),
            basis=_choice("maturity_basis", maturity_basis, ("calendar_days", "business_days")),
            rate=None if risk_free_rate is None else _number("risk_free_rate", risk_free_rate),
            dividend=_number("dividend_yield", dividend_yield),
            volatility=volatility,
            model=_choice("model", model, _BARRIER_MODELS),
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
            f"risk_free_rate was not given, so {_DEFAULT_RATE:.0%} was used. It matters for an option this long: a call "
            "at the money for one year costs 11% more at 4%."
        )
    rate = _DEFAULT_RATE if rate is None else rate

    calendar_obj, calendar_name = _resolve_quantlib_calendar(_quantlib(), calendar)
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
                        "Use the parameters of options_heston_calibrate unchanged, or price with "
                        "model=black_scholes_merton and a volatility."
                    ),
                ) from ex
            except Exception as ex:
                raise Refused(f"QuantLib pricing failed: {ex}", "pricing_failed") from ex
            if values["price"] == 0.0:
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
            raise _wrong(
                "volatility", volatility,
                "volatility has no effect with model=heston, where heston_v0 sets its level. Leave it out.",
            )
        missing = [name for name in heston if name not in given]
        if missing:
            raise _wrong(
                ",".join(missing), None,
                f"model=heston needs all five parameters. Missing: {', '.join(missing)}.",
                missing_parameters=missing,
                remediation=(
                    "Take the five values from params of options_heston_calibrate, or use model=black_scholes_merton "
                    "with a volatility."
                ),
            )
        parameters = {
            name.removeprefix("heston_"): _number(name, value, above=None if name == "heston_rho" else 0)
            for name, value in heston.items()
        }
        if not -1 <= parameters["rho"] <= 1:
            raise _wrong("heston_rho", parameters["rho"], "heston_rho must lie between -1 and 1.")
        return parameters, None
    if given:
        raise _wrong(
            "model", model, f"{', '.join(given)} needs model=heston. Leave it out, or switch the model.",
        )
    if volatility is None and needed:
        raise _wrong(
            "volatility", None,
            "volatility is missing. It decides the price more than any other input.",
            remediation=(
                "Take implied_volatility of a similar option from options_chain, or volatility_annualized from "
                "forecast_volatility_estimate. 0.2 means 20% a year."
            ),
        )
    return None, None if volatility is None else _number("volatility", volatility, above=0)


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
    never_pays = (side, contract["option_type"]) == ("up", "call") and strike >= barrier
    never_pays |= (side, contract["option_type"]) == ("down", "put") and strike <= barrier
    if effect == "out" and not state and never_pays:
        return [
            f"This option can never pay off: price cannot pass the strike {strike:g} without touching the barrier "
            f"{barrier:g}, which ends the option." + (" Its value is that of the rebate." if contract["rebate"] else "")
        ]
    return []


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


def _heston_pricing_assumptions(
    *,
    calendar: str,
    days_to_expiry_basis: str,
    american_surface_approximated_as_european: bool = False,
) -> Dict[str, str]:
    assumptions = _quantlib_pricing_assumptions(
        "Heston analytic calibration",
        calendar=calendar,
        maturity_basis=days_to_expiry_basis,
    )
    assumptions.pop("maturity_basis", None)
    assumptions["maturity_convention"] = "calendar_days_to_contract_expiry"
    assumptions["days_to_expiry_basis"] = days_to_expiry_basis
    if american_surface_approximated_as_european:
        assumptions["exercise_style"] = "american_approximated_as_european"
        assumptions["american_surface_approximated_as_european"] = "true"
        assumptions["pricing_engine"] = "AnalyticHestonEngine/HestonModelHelper (European)"
    else:
        assumptions["exercise_style"] = "european"
    return assumptions


def _heston_chain_provenance(source: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Copy provider/cache/retrieval envelope from a chain or catalog payload."""
    if not isinstance(source, dict):
        return {}
    out: Dict[str, Any] = {}
    for key in _HESTON_CHAIN_PROVENANCE_KEYS:
        if key not in source:
            continue
        value = source.get(key)
        if value in ("", [], {}):
            continue
        out[key] = value
    providers_used = source.get("providers_used")
    derived: List[str] = []
    if isinstance(providers_used, list):
        for item in providers_used:
            name = str(item or "").strip()
            if name and name not in derived:
                derived.append(name)
    if not derived:
        attempts = source.get("provider_attempts")
        if isinstance(attempts, list):
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    continue
                name = str(attempt.get("provider") or "").strip()
                if name and name not in derived:
                    derived.append(name)
        provider = str(source.get("provider") or "").strip()
        if provider and provider not in derived:
            derived.append(provider)
    if derived:
        out["providers_used"] = derived
    envelope = out.get("underlying_quote")
    if not isinstance(envelope, dict):
        envelope = source.get("underlying_quote")
    if isinstance(envelope, dict):
        market_state = envelope.get("market_state")
        if market_state not in (None, ""):
            out["market_state"] = market_state
    return out


def _validate_heston_barrier_params(
    *,
    heston_v0: Any,
    heston_kappa: Any,
    heston_theta: Any,
    heston_sigma: Any,
    heston_rho: Any,
) -> Dict[str, Any]:
    missing = [
        name
        for name, value in (
            ("heston_v0", heston_v0),
            ("heston_kappa", heston_kappa),
            ("heston_theta", heston_theta),
            ("heston_sigma", heston_sigma),
            ("heston_rho", heston_rho),
        )
        if value is None
    ]
    if missing:
        return {
            "error": (
                "Heston barrier pricing requires heston_v0, heston_kappa, "
                "heston_theta, heston_sigma, and heston_rho."
            ),
            "error_code": "invalid_parameter",
            "parameter": ",".join(missing),
            "missing_parameters": missing,
            "remediation": (
                "Pass the five calibrated Heston parameters from "
                "options_heston_calibrate, or use --model black_scholes_merton "
                "with --volatility."
            ),
        }
    try:
        v0 = float(heston_v0)
        kappa = float(heston_kappa)
        theta = float(heston_theta)
        sigma = float(heston_sigma)
        rho = float(heston_rho)
    except (TypeError, ValueError):
        return {
            "error": "Heston parameters must be numeric.",
            "error_code": "invalid_parameter",
            "parameter": "heston_v0,heston_kappa,heston_theta,heston_sigma,heston_rho",
        }
    if not all(math.isfinite(value) for value in (v0, kappa, theta, sigma, rho)):
        return {
            "error": "Heston parameters must be finite.",
            "error_code": "invalid_parameter",
        }
    if not (v0 > 0 and kappa > 0 and theta > 0 and sigma > 0):
        return {
            "error": "heston_v0, heston_kappa, heston_theta, and heston_sigma must be positive.",
            "error_code": "invalid_parameter",
        }
    if not -1.0 <= rho <= 1.0:
        return {
            "error": "heston_rho must be between -1 and 1.",
            "error_code": "invalid_parameter",
            "parameter": "heston_rho",
        }
    return {
        "v0": v0,
        "kappa": kappa,
        "theta": theta,
        "sigma": sigma,
        "rho": rho,
    }


def _chain_observation_date(
    as_of: Any,
    *,
    timezone_name: str,
) -> Optional[_dt.date]:
    if as_of in (None, ""):
        return None
    try:
        text = str(as_of).strip()
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        observed_at = _dt.datetime.fromisoformat(text)
        if observed_at.tzinfo is None:
            return None
        return observed_at.astimezone(ZoneInfo(timezone_name)).date()
    except (KeyError, TypeError, ValueError):
        return None


def _timezone_qualified_epoch(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        observed_at = _dt.datetime.fromisoformat(text)
        if observed_at.tzinfo is None:
            return None
        return float(observed_at.timestamp())
    except (TypeError, ValueError):
        return None


def _option_observation(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    return coerce_finite_float(value)


def _heston_contract_quality(
    row: Dict[str, Any],
    *,
    spot_epoch: float,
) -> tuple[List[str], Optional[float]]:
    failures: List[str] = []
    contract_epoch = _timezone_qualified_epoch(row.get("contract_as_of"))
    if contract_epoch is None:
        failures.append("contract_timestamp_unavailable")
        skew_seconds = None
    else:
        skew_seconds = abs(float(spot_epoch) - contract_epoch)
        if skew_seconds > _HESTON_CONTRACT_SPOT_SKEW_LIMIT_SECONDS:
            failures.append("contract_spot_timestamp_mismatch")
    if row.get("contract_data_stale") is not False:
        failures.append(
            "stale_contract_timestamp"
            if row.get("contract_data_stale") is True
            else "contract_freshness_unqualified"
        )
    bid = _option_observation(row.get("bid"))
    ask = _option_observation(row.get("ask"))
    if (
        row.get("quote_quality") not in (None, "two_sided")
        or bid is None or ask is None or not 0 < bid <= ask
    ):
        failures.append("contract_quote_not_two_sided")
    last_trade_proxy = row.get("last_trade_recent_and_market_two_sided")
    if last_trade_proxy is False:
        failures.append("last_trade_not_recent_or_market_not_two_sided")
    elif (
        last_trade_proxy is not True
        and row.get("quote_usable_for_live_analysis") is not True
    ):
        failures.append("contract_quote_not_live_usable")
    return failures, skew_seconds


@_isolated_quantlib_settings
def calibrate_heston_quantlib_from_options(  # noqa: C901
    *,
    symbol: str,
    expiration: Optional[str] = None,
    option_type: str = "call",
    risk_free_rate: float = 0.02,
    dividend_yield: float = 0.0,
    min_open_interest: int = 0,
    min_volume: int = 0,
    max_contracts: int = 25,
    valuation_date: Optional[str] = None,
    calendar: str = _DEFAULT_QUANTLIB_CALENDAR,
    maturity_basis: str = _DEFAULT_MATURITY_BASIS,
) -> Dict[str, Any]:
    """Calibrate a Heston model from option-chain implied vols using QuantLib."""
    rate_error = validate_option_rates(risk_free_rate, dividend_yield)
    if rate_error:
        return rate_error
    if int(min_open_interest) < 0:
        return {"error": "min_open_interest must be greater than or equal to 0."}
    if int(min_volume) < 0:
        return {"error": "min_volume must be greater than or equal to 0."}
    if int(max_contracts) < 5:
        return {"error": "max_contracts must be greater than or equal to 5."}
    if valuation_date is not None:
        try:
            _dt.datetime.strptime(str(valuation_date).strip(), "%Y-%m-%d")
        except (TypeError, ValueError):
            return {
                "error": (
                    f"Invalid valuation_date: {valuation_date}. Use YYYY-MM-DD."
                )
            }
    try:
        import QuantLib as ql
    except Exception as ex:
        return {"error": f"QuantLib is required: {ex}"}

    try:
        maturity_basis_norm = _normalize_maturity_basis(maturity_basis)
    except ValueError as ex:
        return {"error": str(ex)}
    calendar_name = _normalize_quantlib_calendar_name(calendar)
    try:
        calendar_obj, calendar_name = _resolve_quantlib_calendar(ql, calendar_name)
    except ValueError as ex:
        return {"error": str(ex)}

    side = str(option_type or "call").strip().lower()
    if side not in {"call", "put", "both"}:
        return {"error": f"Invalid option_type: {option_type}. Use call|put|both."}

    expiration_selection: Optional[Dict[str, Any]] = None
    if expiration is None:
        expirations_result = get_options_expirations(symbol)
        if isinstance(expirations_result, dict) and expirations_result.get("error"):
            return expirations_result
        listed_raw = (
            expirations_result.get("expirations", [])
            if isinstance(expirations_result, dict)
            else []
        )
        listed_expirations: List[_dt.date] = []
        for value in listed_raw if isinstance(listed_raw, list) else []:
            try:
                listed_expirations.append(
                    _dt.datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
                )
            except (TypeError, ValueError):
                continue
        listed_expirations = sorted(set(listed_expirations))
        valuation_timezone = (
            _valuation_timezone_for_calendar(calendar_name) or "UTC"
        )
        if valuation_date is not None:
            selection_day = _dt.datetime.strptime(
                str(valuation_date).strip(), "%Y-%m-%d"
            ).date()
            selection_date_source = "explicit_valuation_date"
        else:
            selection_day = _chain_observation_date(
                (
                    expirations_result.get("underlying_as_of")
                    or expirations_result.get("as_of")
                )
                if isinstance(expirations_result, dict)
                else None,
                timezone_name=valuation_timezone,
            )
            selection_date_source = "expirations_observation_date"
        if selection_day is None:
            return {
                "error": (
                    "Options provider timestamp is required to select an eligible "
                    "default Heston expiration."
                ),
                "error_code": "expiration_observation_time_unavailable",
                **_heston_chain_provenance(
                    expirations_result if isinstance(expirations_result, dict) else None
                ),
                "remediation": (
                    "Pass --expiration explicitly, or retry with a provider response "
                    "that includes a timezone-qualified underlying_as_of timestamp."
                ),
            }
        eligible = [
            value
            for value in listed_expirations
            if (value - selection_day).days >= 7
        ]
        if not eligible:
            return {
                "error": (
                    "No listed option expiration is at least 7 calendar days "
                    "after the provider observation date."
                ),
                "error_code": "heston_no_eligible_expiration",
                **_heston_chain_provenance(
                    expirations_result if isinstance(expirations_result, dict) else None
                ),
                "valuation_date": selection_day.isoformat(),
                "minimum_calendar_days": 7,
                "listed_expirations": [
                    value.isoformat() for value in listed_expirations
                ],
                "remediation": (
                    "Retry when a later contract is listed, or pass --expiration "
                    "with an eligible listed date."
                ),
            }
        selected_expiration = eligible[0]
        skipped = [
            value.isoformat()
            for value in listed_expirations
            if value < selected_expiration
        ]
        expiration = selected_expiration.isoformat()
        expiration_selection = {
            "mode": "nearest_eligible",
            "minimum_calendar_days": 7,
            "selection_date": selection_day.isoformat(),
            "selection_date_source": selection_date_source,
            "skipped_ineligible_expirations": skipped,
        }

    chain = get_options_chain(
        symbol=symbol,
        expiration=expiration,
        option_type=side,
        min_open_interest=int(min_open_interest),
        min_volume=int(min_volume),
        limit=max(50, int(max_contracts) * 6),
    )
    if isinstance(chain, dict) and chain.get("error"):
        return chain

    contracts = chain.get("options", []) if isinstance(chain, dict) else []
    if not isinstance(contracts, list):
        contracts = []
    chain_provenance = _heston_chain_provenance(chain if isinstance(chain, dict) else None)

    spot_val = _option_observation(chain.get("underlying_price")) if isinstance(chain, dict) else None
    if spot_val is None or spot_val <= 0:
        return {
            "success": False,
            "error": "Underlying spot price unavailable from options provider.",
            "error_code": "underlying_price_unavailable",
            "usable_for_pricing": False,
            **chain_provenance,
        }

    spot_as_of = chain.get("underlying_as_of")
    spot_epoch = _timezone_qualified_epoch(spot_as_of)
    if spot_epoch is None:
        return {
            "error": (
                "Options provider timestamp is required to anchor Heston "
                "calibration to a single market snapshot."
            ),
            "error_code": "chain_observation_time_unavailable",
            **chain_provenance,
            "spot_as_of": spot_as_of,
            "remediation": (
                "Retry with a provider response that includes a timezone-qualified "
                "underlying_as_of timestamp."
            ),
        }
    valuation_timezone = (
        _valuation_timezone_for_calendar(calendar_name) or "UTC"
    )
    observation_day = _chain_observation_date(
        spot_as_of,
        timezone_name=valuation_timezone,
    )
    if observation_day is None:
        return {
            "error": (
                "Options provider timestamp is required to anchor Heston "
                "calibration to a single market snapshot."
            ),
            "error_code": "chain_observation_time_unavailable",
            **chain_provenance,
            "spot_as_of": spot_as_of,
            "valuation_timezone": valuation_timezone,
            "remediation": (
                "Retry with a provider response that includes a timezone-qualified "
                "as_of timestamp."
            ),
        }
    if valuation_date is None:
        valuation_day = observation_day
        valuation_date_source = "chain_observation_date"
    else:
        try:
            valuation_day = _dt.datetime.strptime(
                str(valuation_date).strip(), "%Y-%m-%d"
            ).date()
        except (TypeError, ValueError):
            return {
                "error": f"Invalid valuation_date: {valuation_date}. Use YYYY-MM-DD.",
                **chain_provenance,
                "symbol": symbol,
                "expiration": expiration,
                "valuation_date": valuation_date,
            }
        if valuation_day != observation_day:
            return {
                "error": (
                    "valuation_date must match the options chain observation date. "
                    f"Received valuation_date={valuation_day.isoformat()} and "
                    f"chain_observation_date={observation_day.isoformat()}."
                ),
                "error_code": "valuation_date_chain_mismatch",
                **chain_provenance,
                "symbol": symbol,
                "expiration": expiration,
                "valuation_date": valuation_day.isoformat(),
                "chain_observation_date": observation_day.isoformat(),
                "spot_as_of": spot_as_of,
                "valuation_timezone": valuation_timezone,
                "remediation": (
                    "Omit valuation_date to use the chain observation date, or request "
                    "a chain snapshot from the intended valuation date."
                ),
            }
        valuation_date_source = "explicit_chain_observation_date"

    rows: List[Dict[str, Any]] = []
    contract_quality_rejections: Dict[str, int] = {}
    contracts_with_valid_iv = 0
    seen_contracts: set[str] = set()
    seen_quotes: set[tuple[str, float]] = set()
    for row in contracts:
        if not isinstance(row, dict):
            continue
        strike = _option_observation(row.get("strike"))
        iv = _option_observation(row.get("implied_volatility"))
        if strike is None or strike <= 0 or iv is None or not 0.01 <= iv <= 5.0:
            contract_quality_rejections["invalid_strike_or_implied_volatility"] = (
                contract_quality_rejections.get(
                    "invalid_strike_or_implied_volatility",
                    0,
                )
                + 1
            )
            continue
        contracts_with_valid_iv += 1
        quality_failures, skew_seconds = _heston_contract_quality(
            row,
            spot_epoch=spot_epoch,
        )
        contract_side = str(row.get("side") or "").strip().lower()
        contract_id = str(row.get("contract") or "").strip().upper()
        if contract_side not in {"call", "put"} or side not in {"both", contract_side}:
            quality_failures.append("contract_side_mismatch")
        if row.get("expiration") not in (None, "", expiration):
            quality_failures.append("contract_expiration_mismatch")
        if contract_id in seen_contracts or (contract_side, strike) in seen_quotes:
            quality_failures.append("duplicate_contract")
        if quality_failures:
            for failure in quality_failures:
                contract_quality_rejections[failure] = (
                    contract_quality_rejections.get(failure, 0) + 1
                )
            continue
        if contract_id:
            seen_contracts.add(contract_id)
        seen_quotes.add((contract_side, strike))
        selected_row = {
            "contract": row.get("contract"),
            "strike": strike,
            "iv": iv,
            "side": contract_side,
            "bid": row.get("bid"),
            "ask": row.get("ask"),
            "contract_as_of": row.get("contract_as_of"),
            "contract_data_age_seconds": row.get(
                "contract_data_age_seconds"
            ),
            "contract_data_stale": row.get("contract_data_stale"),
            "contract_freshness": row.get("contract_freshness"),
            "quote_quality": row.get("quote_quality"),
            "quote_usable_for_live_analysis": row.get(
                "quote_usable_for_live_analysis"
            ),
            "last_trade_recent_and_market_two_sided": row.get(
                "last_trade_recent_and_market_two_sided"
            ),
            "spot_contract_skew_seconds": (
                round(float(skew_seconds), 3)
                if skew_seconds is not None
                else None
            ),
        }
        if row.get("exercise_style") not in (None, ""):
            selected_row["exercise_style"] = row.get("exercise_style")
        rows.append(selected_row)

    if len(rows) < 5:
        return {
            "success": False,
            "error": (
                "Heston calibration requires at least 5 current, timestamped, "
                "two-sided option contracts from the same market snapshot."
            ),
            "error_code": "heston_contract_inputs_rejected",
            **chain_provenance,
            "calibration_status": "rejected",
            "calibration_data_status": "unusable_contracts",
            "usable_for_pricing": False,
            "spot_as_of": spot_as_of,
            "symbol": symbol,
            "expiration": expiration,
            "valuation_date": valuation_day.isoformat(),
            "chain_observation_date": observation_day.isoformat(),
            "contracts_available": len(contracts),
            "contracts_with_valid_implied_volatility": contracts_with_valid_iv,
            "contracts_usable": len(rows),
            "minimum_contracts_required": 5,
            "contract_spot_skew_limit_seconds": (
                _HESTON_CONTRACT_SPOT_SKEW_LIMIT_SECONDS
            ),
            "contract_quality_rejections": contract_quality_rejections,
            "pricing_usability_failures": ["unusable_option_contract_inputs"],
            "next_tool": "options_provider_status",
            "remediation": (
                "Anonymous Yahoo last-trade data is delayed about 15 minutes, "
                "which exceeds the 900s last-trade-vs-spot gate used for "
                "Heston calibration. Set MTDATA_OPTIONS_PROVIDER=tradier and "
                "MTDATA_OPTIONS_API_KEY, then run options_provider_status to "
                "verify a real-time provider. Delayed last-trade timestamps are "
                "intentionally rejected because calibrated parameters feed "
                "pricing."
            ),
            "warnings": [
                (
                    "Calibration was not attempted because fewer than five "
                    "contracts passed timestamp, freshness, quote, and spot-skew checks."
                )
            ],
        }

    rows.sort(key=lambda x: abs(float(x["strike"]) - spot_val))
    contract_limit = int(max_contracts)
    if side == "both":
        calls = [row for row in rows if row.get("side") == "call"]
        puts = [row for row in rows if row.get("side") == "put"]
        if not calls or not puts:
            return {
                "error": (
                    "option_type=both requires valid implied-volatility contracts "
                    "from both calls and puts."
                ),
                **chain_provenance,
                "side_coverage": "call_only" if calls else "put_only" if puts else "none",
            }
        rows = []
        for index in range(max(len(calls), len(puts))):
            if index < len(calls) and len(rows) < contract_limit:
                rows.append(calls[index])
            if index < len(puts) and len(rows) < contract_limit:
                rows.append(puts[index])
            if len(rows) >= contract_limit:
                break
    else:
        rows = rows[:contract_limit]
    expiry_text = str(chain.get("expiration") or "")
    if expiry_text and expiry_text != expiration:
        return {
            "success": False,
            "error": "Provider chain expiration does not match the selected Heston expiration.",
            "error_code": "chain_expiration_mismatch",
            "usable_for_pricing": False,
            "expiration": expiration,
            "provider_expiration": expiry_text,
            **chain_provenance,
        }
    if not expiry_text:
        return {
            "error": "Options expiration date missing from chain output.",
            **chain_provenance,
        }
    try:
        expiry_date = _dt.datetime.strptime(expiry_text, "%Y-%m-%d").date()
    except Exception:
        return {
            "error": f"Invalid expiration format: {expiry_text}",
            **chain_provenance,
        }
    if valuation_day >= expiry_date:
        return {
            "error": (
                "valuation_date must be before the option expiration date. "
                f"Received valuation_date={valuation_day.isoformat()} and "
                f"expiration={expiry_date.isoformat()}."
            ),
            "error_code": "invalid_expiration_date_range",
            **chain_provenance,
            "valuation_date": valuation_day.isoformat(),
            "expiration": expiry_date.isoformat(),
        }
    days_to_expiry = _days_to_expiry(
        ql=ql,
        calendar=calendar_obj,
        valuation_day=valuation_day,
        expiry_date=expiry_date,
        maturity_basis=maturity_basis_norm,
    )
    if days_to_expiry <= 0:
        return {
            "error": (
                "The selected calendar and maturity basis produce no positive "
                "time to expiration."
            ),
            "error_code": "invalid_expiration_maturity",
            **chain_provenance,
            "valuation_date": valuation_day.isoformat(),
            "expiration": expiry_date.isoformat(),
            "days_to_expiry_basis": maturity_basis_norm,
        }
    maturity_calendar_days = int((expiry_date - valuation_day).days)
    if maturity_calendar_days < 7:
        return {
            "error": (
                "Heston calibration requires at least 7 calendar days to "
                "expiration; the selected chain expires in "
                f"{maturity_calendar_days} day(s)."
            ),
            "error_code": "heston_maturity_too_short",
            **chain_provenance,
            "expiration": expiry_date.isoformat(),
            "valuation_date": valuation_day.isoformat(),
            "days_to_expiry": int(days_to_expiry),
            "calendar_days_to_expiry": maturity_calendar_days,
            "minimum_calendar_days": 7,
            "remediation": (
                "Pass --expiration with a listed expiry at least 7 calendar "
                "days after the chain observation date."
            ),
        }

    selected_exercise_styles = sorted(
        {
            str(row.get("exercise_style")).strip().lower()
            for row in rows
            if row.get("exercise_style") not in (None, "")
        }
    )
    american_surface_approximated_as_european = (
        "american" in selected_exercise_styles
    )

    ql_today = _quantlib_date(ql, valuation_day)
    ql.Settings.instance().evaluationDate = ql_today
    day_count = ql.Actual365Fixed()
    rf_ts = ql.YieldTermStructureHandle(ql.FlatForward(ql_today, float(risk_free_rate), day_count))
    div_ts = ql.YieldTermStructureHandle(ql.FlatForward(ql_today, float(dividend_yield), day_count))
    spot_handle = ql.QuoteHandle(ql.SimpleQuote(float(spot_val)))

    ivs = np.asarray([float(r["iv"]) for r in rows], dtype=float)
    theta0 = float(max(1e-6, np.median(ivs) ** 2))
    v0_0 = float(theta0)
    kappa0 = 1.0
    sigma0 = float(max(0.05, np.std(ivs) * 2.0))
    rho0 = -0.5

    process = ql.HestonProcess(rf_ts, div_ts, spot_handle, v0_0, kappa0, theta0, sigma0, rho0)
    model = ql.HestonModel(process)
    engine = ql.AnalyticHestonEngine(model)
    helpers: List[Any] = []
    # HestonModelHelper advances Period(Days) through the supplied calendar.
    # A calendar-day delta therefore requires NullCalendar to preserve the
    # contract's actual expiry date instead of skipping weekends and holidays.
    maturity = ql.Period(maturity_calendar_days, ql.Days)
    maturity_calendar = ql.NullCalendar()
    for row in rows:
        helper = ql.HestonModelHelper(
            maturity,
            maturity_calendar,
            float(spot_val),
            float(row["strike"]),
            ql.QuoteHandle(ql.SimpleQuote(float(row["iv"]))),
            rf_ts,
            div_ts,
            ql.BlackCalibrationHelper.ImpliedVolError,
        )
        helper.setPricingEngine(engine)
        helpers.append(helper)

    try:
        method = ql.LevenbergMarquardt()
        end_criteria = ql.EndCriteria(500, 100, 1e-8, 1e-8, 1e-8)
        model.calibrate(helpers, method, end_criteria)
        errors = [float(h.calibrationError()) for h in helpers]
        params = {
            key: _option_observation(getattr(model, key)())
            for key in ("kappa", "theta", "sigma", "rho", "v0")
        }
    except Exception as ex:
        return {
            "success": False,
            "error": f"QuantLib Heston calibration failed: {ex}",
            "error_code": "heston_calibration_failed",
            "usable_for_pricing": False,
            **chain_provenance,
        }

    rmse = math.hypot(*(error / math.sqrt(len(errors)) for error in errors))
    spot_data_stale = chain.get("underlying_data_stale")
    spot_freshness = chain.get("underlying_freshness")
    selected_contracts_current_count = sum(
        1 for row in rows if row.get("contract_data_stale") is False
    )
    selected_contracts_quote_usable_count = sum(
        1
        for row in rows
        if row.get("last_trade_recent_and_market_two_sided") is True
        or row.get("quote_usable_for_live_analysis") is True
    )
    selected_contract_max_spot_skew_seconds = max(
        (
            float(row["spot_contract_skew_seconds"])
            for row in rows
            if row.get("spot_contract_skew_seconds") is not None
        ),
        default=None,
    )
    selected_contracts_qualified = (
        selected_contracts_current_count == len(rows)
        and selected_contracts_quote_usable_count == len(rows)
        and selected_contract_max_spot_skew_seconds is not None
        and selected_contract_max_spot_skew_seconds
        <= _HESTON_CONTRACT_SPOT_SKEW_LIMIT_SECONDS
    )
    calibration_data_stale = spot_data_stale is True
    calibration_data_status = (
        "stale"
        if calibration_data_stale
        else "current"
        if spot_data_stale is False and selected_contracts_qualified
        else "unqualified"
    )
    identification_limitations = list(_HESTON_SINGLE_EXPIRY_LIMITATIONS)
    warnings = []
    if american_surface_approximated_as_european:
        identification_limitations.append(
            "american_surface_approximated_as_european: AnalyticHestonEngine "
            "and HestonModelHelper ignore early exercise"
        )
        warnings.append(
            "Selected contracts include American-exercise options. Calibration "
            "uses QuantLib AnalyticHestonEngine / HestonModelHelper, which are "
            "European. american_surface_approximated_as_european=true; "
            "early-exercise premium is not modeled."
        )
    warnings.extend(
        [
            "Calibration mode is single_expiry_fit; kappa and theta are weakly "
            "identified from one expiration and are not a term-structure surface.",
            "Contract selection uses last-trade recency as a quote-freshness "
            "proxy because providers do not supply option quote timestamps.",
        ]
    )
    if calibration_data_stale:
        warnings.append(
            "Heston calibration used a stale underlying quote; the "
            "fitted parameters are not usable for pricing until a current "
            "snapshot is calibrated."
        )
    if spot_data_stale is not False and not calibration_data_stale:
        warnings.append(
            "Underlying quote freshness is unqualified; the fitted parameters "
            "are not usable for pricing until a timestamped current snapshot is calibrated."
        )
    if not selected_contracts_qualified:
        warnings.append(
            "Selected option contracts did not all pass timestamp, freshness, "
            "two-sided quote, and spot-skew checks."
        )
    quality_failures: List[str] = []
    validated = _validate_heston_barrier_params(**{f"heston_{k}": v for k, v in params.items()})
    feller_left = feller_right = feller_satisfied = None
    if validated.get("error"):
        quality_failures.append("invalid_heston_parameters")
    else:
        feller_left = _option_observation(2.0 * params["kappa"] * params["theta"])
        feller_right = _option_observation(params["sigma"] * params["sigma"])
        if feller_left is None or feller_right is None:
            quality_failures.append("feller_terms_out_of_range")
        else:
            feller_satisfied = feller_left >= feller_right
    rho_at_bound = params["rho"] is not None and abs(params["rho"]) >= 0.98
    if not np.isfinite(rmse) or rmse > 0.15:
        quality_failures.append("implied_vol_rmse_exceeds_0.15")
    if rho_at_bound:
        quality_failures.append("rho_at_calibration_bound")
    if params["kappa"] is not None and params["kappa"] <= 1e-4:
        quality_failures.append("kappa_near_zero")
    if feller_satisfied is False:
        warnings.append(
            "Calibrated parameters violate the Feller condition; variance can "
            "approach zero and simulation schemes require extra care."
        )
    if quality_failures:
        warnings.append(
            "Heston calibration failed pricing-usability checks: "
            + ", ".join(quality_failures)
            + "."
        )
    pricing_usability_failures = list(quality_failures)
    if calibration_data_stale:
        pricing_usability_failures.append("stale_underlying_data")
    elif spot_data_stale is not False:
        pricing_usability_failures.append("underlying_freshness_unqualified")
    if not selected_contracts_qualified:
        pricing_usability_failures.append("option_contract_inputs_unqualified")
    usable_for_pricing = not pricing_usability_failures

    return {
        "success": usable_for_pricing,
        **(
            {
                "error": (
                    "Heston calibration is not usable for pricing: "
                    + ", ".join(pricing_usability_failures)
                    + "."
                ),
                "error_code": "heston_calibration_rejected",
            }
            if not usable_for_pricing
            else {}
        ),
        "symbol": str(symbol).upper().strip(),
        **chain_provenance,
        "expiration": expiry_text,
        "calibration_mode": "single_expiry_fit",
        "identification_limitations": identification_limitations,
        "american_surface_approximated_as_european": (
            american_surface_approximated_as_european
        ),
        "selected_exercise_styles": selected_exercise_styles,
        "quote_freshness_policy": "last_trade_proxy",
        **(
            {"expiration_selection": expiration_selection}
            if expiration_selection is not None
            else {}
        ),
        "valuation_date": valuation_day.isoformat(),
        "valuation_timezone": valuation_timezone,
        "valuation_date_source": valuation_date_source,
        "days_to_expiry": int(days_to_expiry),
        "contracts_used": int(len(rows)),
        "option_type": side,
        "calls_used": sum(1 for row in rows if row.get("side") == "call"),
        "puts_used": sum(1 for row in rows if row.get("side") == "put"),
        "spot": float(spot_val),
        "spot_as_of": spot_as_of,
        "spot_data_age_seconds": chain.get("underlying_data_age_seconds"),
        "spot_data_stale": spot_data_stale,
        "spot_freshness": spot_freshness,
        "spot_freshness_reason": chain.get("underlying_freshness_reason"),
        "spot_source": chain.get("underlying_price_source"),
        "spot_session": chain.get("underlying_price_session"),
        "option_chain_freshness": chain.get("option_chain_freshness"),
        "option_chain_quality": chain.get("option_chain_quality"),
        "selected_contracts_current_count": (
            selected_contracts_current_count
        ),
        "selected_contracts_quote_usable_count": (
            selected_contracts_quote_usable_count
        ),
        "selected_contract_max_spot_skew_seconds": (
            selected_contract_max_spot_skew_seconds
        ),
        "contract_spot_skew_limit_seconds": (
            _HESTON_CONTRACT_SPOT_SKEW_LIMIT_SECONDS
        ),
        "contract_quality_rejections": contract_quality_rejections,
        "calibration_data_status": calibration_data_status,
        "warnings": warnings,
        "calibration_error_rmse": float(rmse) if np.isfinite(rmse) else None,
        "calibration_error_rmse_unit": "absolute_implied_volatility",
        "calibration_status": "accepted" if usable_for_pricing else "rejected",
        "usable_for_pricing": usable_for_pricing,
        "calibration_quality_failures": quality_failures,
        "pricing_usability_failures": pricing_usability_failures,
        "feller_satisfied": feller_satisfied,
        "feller_left": feller_left,
        "feller_right": feller_right,
        "rho_at_bound": rho_at_bound,
        "params": params,
        "pricing_assumptions": _heston_pricing_assumptions(
            calendar=calendar_name,
            days_to_expiry_basis=maturity_basis_norm,
            american_surface_approximated_as_european=(
                american_surface_approximated_as_european
            ),
        ),
        "risk_free_rate": float(risk_free_rate),
        "dividend_yield": float(dividend_yield),
        "sample_contracts": rows[:10],
    }
