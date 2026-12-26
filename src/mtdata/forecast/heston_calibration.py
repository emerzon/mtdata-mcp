"""Heston's model fitted to the volatilities of one expiration."""

from __future__ import annotations

import datetime as _dt
import math
import time
from collections import Counter
from statistics import median
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np

from ..services.options_service import get_options_chain
from ..utils.coercion import round_significant
from ..utils.freshness import format_age_seconds, round_age_seconds
from ..utils.time import parse_iso_utc
from .option_inputs import DEFAULT_RATE, Refused, percent_warnings
from .option_smile import Smile, read_smile
from .quantlib_tools import flat_market, load_quantlib, quantlib_on

# One expiration does not show how fast variance returns to its mean, nor to which one. Fitted all the same, kappa ran
# to 0 or to 592, and a quarter of the barrier prices were impossible. With kappa set to 3, and just as well to anything
# from 2 to 8, they were off by 0.9% (median of 47 made-up smiles).
_KAPPA = 3.0
# Sigma and rho to begin with. From a small sigma the fit never finds the bend of the smile.
_STARTS = ((0.8, -0.4), (0.4, -0.2))
# Strikes, in standard deviations from the forward price. The 25 strikes nearest to an index reach a quarter of one. A
# fit to them looked as good, but barrier prices were off by 5.8% instead of 1.5% (medians of 38 made-up smiles).
_LOWEST, _HIGHEST = -2.5, 2.0
# How far the fit may miss the volatilities: half of the usual spread, within these limits. It missed ten smiles in the
# usual shapes of indices and stocks by 0.005 to 0.009. Of 500 smiles of pure noise 8 passed, all at the largest limit.
_SMALLEST_LIMIT, _LARGEST_LIMIT = 0.01, 0.03
# The default expiration is a week away. Its options can live a day less, counted from tonight to an open in the morning.
_MIN_DAYS, _MIN_CONTRACTS = 7, 5
_SAME_MOMENT_SECONDS = 60.0


class _Point(NamedTuple):
    contract: Dict[str, Any]
    volatility: float
    distance: float  # of the strike from the forward price, in standard deviations


def calibrate_heston(
    *,
    symbol: str,
    expiration: Optional[str] = None,
    option_type: str = "otm",
    risk_free_rate: float = DEFAULT_RATE,
    dividend_yield: Optional[float] = None,
    min_open_interest: int = 0,
    min_volume: int = 0,
    max_contracts: int = 25,
) -> Dict[str, Any]:
    """Fit Heston's model to the quotes of one expiration, to price barrier options that end at about that time."""
    try:
        load_quantlib()
    except Refused as refusal:
        return refusal.answer
    chain = get_options_chain(symbol, expiration, min_days=_MIN_DAYS)
    if not chain["success"]:
        return chain
    contracts = chain.pop("options")
    warnings = [
        *chain.pop("warnings", []), *percent_warnings(risk_free_rate=risk_free_rate, dividend_yield=dividend_yield),
    ]
    try:
        # Monthly options, weekly ones and those changed by a merger can share an expiration, but not a smile.
        root = Counter(contract["root"] for contract in contracts).most_common(1)[0][0]
        contracts = [contract for contract in contracts if contract["root"] == root]
        days = contracts[0]["days_to_expiry"]
        if days < _MIN_DAYS - 1:
            raise Refused(
                f"These options live for {days:.1f} more days. The fit needs about a week.",
                "heston_maturity_too_short", remediation="Choose a later expiration, for example 30d.",
            )
        smile = read_smile(contracts, chain["underlying_price"], rate=risk_free_rate, dividend=dividend_yield)
        points, at_the_money = _choose(
            smile,
            [row for row in contracts if row["open_interest"] >= min_open_interest and row["volume"] >= min_volume],
            option_type, max_contracts, market_open=chain["market_open"],
        )
        params, misses = _fit(smile, points, at_the_money, risk_free_rate)
    except Refused as refusal:
        told = {"warnings": warnings} if warnings else {}
        return {**refusal.answer, **told, **{name: value for name, value in chain.items() if name != "success"}}

    miss, limit = _typical_miss(misses), _limit(smile, points)
    age, age_warning = _age(chain)
    dividend = _implied_dividend(smile, chain, risk_free_rate) if dividend_yield is None else dividend_yield
    warnings += [*age_warning, *_range_warnings(points), *_exercise_warnings(points, smile)]
    answer = {
        "success": miss <= limit,
        **({} if miss <= limit else {
            "error": (
                f"The model misses the quoted volatilities by {miss:.3f} on average, and {limit:.3f} is the most that "
                "these quotes allow. Do not price with it."
            ),
            "error_code": "heston_calibration_rejected",
            "remediation": "Choose another expiration, or price with model=black_scholes_merton and a volatility.",
        }),
        "symbol": chain["symbol"],
        "params": {name: round_significant(value) for name, value in params.items()},
        "fixed_parameters": ["kappa", "theta"],
        **({
            "note": f"For options that end in about {round(days)} days. Calibrate again for another maturity.",
        } if miss <= limit else {}),
        "usable_for_pricing": miss <= limit,
        "calibration_error_rmse": round(miss, 4),
        "calibration_error_max": round(max(map(abs, misses)), 4),
        "calibration_error_limit": round(limit, 4),
        "expiration": chain["expiration"],
        "days_to_expiry": days,
        "underlying_price": chain["underlying_price"],
        "forward_price": round_significant(smile.forward),
        "risk_free_rate": risk_free_rate,
        **({} if dividend is None else {"dividend_yield": round(dividend, 4)}),
        # It is no forecast of dividends: with a rate that is too low, it is negative, and both together still fit the forward.
        **({"dividend_yield_source": "implied_by_forward_price_at_this_rate"} if dividend_yield is None and dividend is not None else {}),
        "atm_volatility": round(at_the_money, 4),
        "contracts_used": len(points),
        "strike_range": [points[0].contract["strike"], points[-1].contract["strike"]],
        "strike_range_in_deviations": [round(points[0].distance, 1), round(points[-1].distance, 1)],
        **age,
        **({"warnings": warnings} if warnings else {}),
        "exercise_style": points[0].contract["exercise_style"] or "unknown",
        "forward_source": smile.forward_source,
        "contracts": [
            {
                **{name: point.contract[name] for name in ("contract", "side", "strike", "bid", "ask")},
                "volatility": round(point.volatility, 4), "fitted_volatility": round(point.volatility + error, 4),
            }
            for point, error in zip(points, misses)
        ],
    }
    return {**answer, **{name: value for name, value in chain.items() if name not in answer}}


def _choose(
    smile: Optional[Smile], contracts: List[Dict[str, Any]], option_type: str, count: int, *, market_open: bool,
) -> tuple[List[_Point], float]:
    """Pick contracts from the whole smile. Return them with the volatility at the forward price."""
    quoted = []
    for row in contracts if smile else ():
        strike, side = row["strike"], row["side"]
        wanted = {"otm": smile.side(strike), "both": side}.get(option_type, option_type)
        if side == wanted and (side, strike) in smile.quotes:
            volatility = row["implied_volatility"] if smile.is_guess else smile.volatility(strike, side)
            if volatility:
                quoted.append((strike, volatility, row))
    points, at_the_money = [], 0.0
    if quoted:
        quoted.sort(key=lambda item: item[:2])
        at_the_money = float(np.interp(smile.forward, *zip(*(item[:2] for item in quoted))))
        deviation = at_the_money * math.sqrt(smile.years)
        points = [_Point(row, volatility, math.log(k / smile.forward) / deviation) for k, volatility, row in quoted]
        points = [point for point in points if _LOWEST <= point.distance <= _HIGHEST]
        if option_type == "both":
            calls, puts = ([point for point in points if point.contract["side"] == side] for side in ("call", "put"))
            points = _evenly(calls, count // 2) + _evenly(puts, count - count // 2)
        else:
            points = _evenly(points, count)
        points.sort(key=lambda point: point.distance)
    if len(points) < _MIN_CONTRACTS:
        raise Refused(
            f"The fit needs {_MIN_CONTRACTS} contracts with a bid and an ask at useful strikes, and found "
            f"{len(points) or 'none'}.",
            "heston_contract_inputs_rejected",
            remediation=(
                "Choose another expiration or symbol, or lower min_open_interest and min_volume." if market_open
                else "Try again from 9:30 to 16:00 New York time. While US options do not trade, quotes are missing."
            ),
        )
    return points, at_the_money


def _evenly(points: List[_Point], count: int) -> List[_Point]:
    """Pick ``count`` contracts that lie evenly over the range which they cover, or all if there are fewer."""
    if len(points) <= count:
        return points
    left, chosen = dict(enumerate(points)), []
    for target in np.linspace(points[0].distance, points[-1].distance, count):
        chosen.append(left.pop(min(left, key=lambda place: abs(left[place].distance - target))))
    return chosen


def _fit(smile: Smile, points: List[_Point], at_the_money: float, rate: float) -> tuple[Dict[str, float], List[float]]:
    """Return the parameters, and by how much the model misses each volatility."""
    # QuantLib counts whole days. Less variance has the same effect as less time.
    days = math.ceil(smile.years * 365)
    share = smile.years * 365 / days
    variance = at_the_money**2
    fits = []
    with quantlib_on(_dt.date.today()) as ql:
        today, spot = ql.Settings.instance().evaluationDate, smile.forward * smile.discount
        for sigma, rho in _STARTS:
            start = {"v0": variance * share, "kappa": _KAPPA * share, "theta": variance * share, "sigma": sigma * share}
            process = flat_market(ql, today, spot, rate * share, 0.0, 0.0, {**start, "rho": rho})
            model = ql.HestonModel(process)
            engine = ql.AnalyticHestonEngine(model)
            helpers = []
            for point in points:
                helper = ql.HestonModelHelper(
                    ql.Period(days, ql.Days), ql.NullCalendar(), spot, point.contract["strike"],
                    ql.QuoteHandle(ql.SimpleQuote(point.volatility * math.sqrt(share))), process.riskFreeRate(),
                    process.dividendYield(), ql.BlackCalibrationHelper.ImpliedVolError,
                )
                helper.setPricingEngine(engine)
                helpers.append(helper)
            try:
                model.calibrate(
                    helpers, ql.LevenbergMarquardt(), ql.EndCriteria(500, 100, 1e-8, 1e-8, 1e-8), ql.NoConstraint(), [],
                    [True, True, False, False, False],  # theta and kappa stay; sigma, rho and v0 move
                )
                misses = [helper.calibrationError() / math.sqrt(share) for helper in helpers]
            except RuntimeError:
                continue
            params = {name: getattr(model, name)() / share for name in start} | {"rho": model.rho()}
            if all(map(math.isfinite, (*misses, *params.values()))):
                fits.append((params, misses))
    if not fits:
        raise Refused(
            "QuantLib found no parameters that fit these quotes.", "heston_calibration_failed",
            remediation="Choose another expiration, or price with model=black_scholes_merton and a volatility.",
        )
    return min(fits, key=lambda fit: _typical_miss(fit[1]))


def _typical_miss(misses: List[float]) -> float:
    """Return the root mean square, corrected for the three parameters, which fit a part of any noise."""
    return math.sqrt(sum(miss * miss for miss in misses) / (len(misses) - 3))


def _limit(smile: Smile, points: List[_Point]) -> float:
    spreads = [smile.half_spread(p.contract["side"], p.contract["strike"], p.volatility) for p in points]
    return min(max(median(spreads), _SMALLEST_LIMIT), _LARGEST_LIMIT)


def _newest(chain: Dict[str, Any]) -> Optional[float]:
    """Return the time of the newest quote, or of the newest trade where quotes have no time."""
    newest = chain["quotes_as_of"] or chain["newest_trade_at"]
    return None if newest is None else parse_iso_utc(newest).timestamp()


def _age(chain: Dict[str, Any]) -> tuple[Dict[str, Any], List[str]]:
    """Say from when the quotes are, because the parameters belong to that time."""
    newest, timed = _newest(chain), chain["quotes_as_of"] is not None
    age = None if newest is None else max(0.0, time.time() - newest)
    status = (
        "last_session" if not chain["market_open"]
        else "current" if age is not None and age <= _SAME_MOMENT_SECONDS else "delayed"
    )
    fields = {"calibration_data_status": status}
    if age is not None:
        fields["newest_quote_age_seconds" if timed else "newest_trade_age_seconds"] = round_age_seconds(age)
    if status == "last_session":
        return fields, ["US options do not trade now. These parameters describe the quotes of the last session."]
    if status == "current":
        return fields, []
    if timed:
        return fields, [f"The newest quote is {format_age_seconds(age)} old, and the parameters are as old as that."]
    newest_trade = "" if age is None else f" The newest trade in this chain is {format_age_seconds(age)} old."
    return fields, [
        f"{chain['provider'].title()} does not say how old these quotes are.{newest_trade} The parameters are as old "
        "as the quotes."
    ]


def _implied_dividend(smile: Smile, chain: Dict[str, Any], rate: float) -> Optional[float]:
    """Return the dividend yield that leads from the price to the forward, if both are from the same moment."""
    spot, priced, quoted = chain["underlying_price"], chain["underlying_as_of"], _newest(chain)
    if smile.is_guess or not spot or None in (priced, quoted):
        return None
    if abs(parse_iso_utc(priced).timestamp() - quoted) > _SAME_MOMENT_SECONDS:
        return None
    return rate - math.log(smile.forward / spot) / smile.years


def _range_warnings(points: List[_Point]) -> List[str]:
    low, high = points[0].distance, points[-1].distance
    if low <= -1.0 and high >= 1.0:
        return []
    return [
        f"The strikes reach from {low:.1f} to {high:.1f} standard deviations around the forward price. Beyond them the "
        "model is a guess."
    ]


def _exercise_warnings(points: List[_Point], smile: Smile) -> List[str]:
    inside = [point for point in points if point.contract["side"] != smile.side(point.contract["strike"])]
    if not inside or points[0].contract["exercise_style"] == "european":
        return []
    return [
        f"{len(inside)} of these options are in the money and can be exercised early. Their volatilities can be off by "
        "several points; option_type=otm avoids them."
    ]
