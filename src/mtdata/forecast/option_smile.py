"""What the quotes of an expiration say: the forward price, the volatility at each strike, and the Greeks."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..services.options_service import quote_flaw
from ..utils.coercion import round_significant
from .option_inputs import DEFAULT_RATE

_PARITY_STRIKES = 5


@dataclass(frozen=True)
class Smile:
    """The quotes of one expiration, and what follows from them."""

    forward: float
    forward_source: str
    years: float
    discount: float
    quotes: Dict[Tuple[str, float], Tuple[float, float]]

    @property
    def is_guess(self) -> bool:
        """Without a pair of a call and a put the forward is a guess. Volatilities from it can be off by some points."""
        return self.forward_source == "price_and_rate"

    def volatility(self, strike: float, side: Optional[str] = None) -> Optional[float]:
        """Return the volatility at which a strike is quoted, by default from the side that is out of the money.

        In the money the volatility drowns in the price of the shares. Black's formula knows no early exercise, but out
        of the money that hardly matters: on 1,200 made-up chains of American options for up to four months, some with
        dividends, 90% of the volatilities were within 0.2 points. QuantLib's American model was no better and took 70
        times as long. On 80 chains for a year 90% were within 0.5 points, and for two years within 0.9.
        """
        import QuantLib as ql

        side = side or self.side(strike)
        quote = self.quotes.get((side, strike))
        if quote is None:
            return None
        kind = ql.Option.Call if side == "call" else ql.Option.Put
        try:
            deviation = ql.blackFormulaImpliedStdDev(kind, strike, self.forward, sum(quote) / 2, self.discount)
        except RuntimeError:  # No volatility gives this price.
            return None
        return deviation / math.sqrt(self.years)

    def half_spread(self, side: str, strike: float, volatility: float) -> float:
        """Return half of the distance between bid and ask, in volatility."""
        bid, ask = self.quotes[side, strike]
        return (ask - bid) / 2 / (100 * self.greeks(side, strike, volatility)["vega_per_vol_point"])

    def side(self, strike: float) -> str:
        """Name the side that is out of the money."""
        return "call" if strike >= self.forward else "put"

    def greeks(self, side: str, strike: float, volatility: float) -> Dict[str, float]:
        import QuantLib as ql

        payoff = ql.PlainVanillaPayoff(ql.Option.Call if side == "call" else ql.Option.Put, strike)
        option = ql.BlackCalculator(payoff, self.forward, volatility * math.sqrt(self.years), self.discount)
        spot = self.forward * self.discount
        return {
            "delta": option.delta(spot),
            "gamma": option.gamma(spot),
            "theta_per_day": option.theta(spot, self.years) / 365,
            "vega_per_vol_point": option.vega(self.years) / 100,
            "rho": option.rho(self.years) / 100,
        }


def read_smile(
    contracts: Iterable[Dict[str, Any]], spot: Optional[float], *, rate: float = DEFAULT_RATE,
    dividend: Optional[float] = None,
) -> Optional[Smile]:
    """Read the quotes of contracts with the same root and expiration.

    The forward price comes from the quotes themselves: where a call and a put cost the same, the strike is the forward.
    That needs no guess about rates and dividends, and it fits the quotes even if ``spot`` is newer. With ``dividend``,
    or without such a pair, it is worked out from ``spot``.

    Only quotes of the newest day count. Right after the open the others are still those of the day before, when the
    price was another one.
    """
    contracts = list(contracts)
    years = min((contract["days_to_expiry"] for contract in contracts), default=0.0) / 365
    if years <= 0:
        return None
    newest = max(map(_quoted_on, contracts))
    quotes = {
        (contract["side"], contract["strike"]): (contract["bid"], contract["ask"]) for contract in contracts
        if _quoted_on(contract) == newest and quote_flaw(contract["bid"], contract["ask"]) is None
    }
    discount = math.exp(-rate * years)
    gaps = {
        strike: (sum(call) - sum(quotes["put", strike])) / 2
        for (side, strike), call in quotes.items() if side == "call" and ("put", strike) in quotes
    }
    if dividend is None and gaps:
        nearest = sorted(gaps, key=lambda strike: abs(gaps[strike]))[:_PARITY_STRIKES]
        forward, source = median(strike + gaps[strike] / discount for strike in nearest), "put_call_parity"
    elif spot:
        forward = spot * math.exp((rate - (dividend or 0.0)) * years)
        source = "price_and_rate" if dividend is None else "dividend_yield"
    else:
        return None
    return Smile(forward, source, years, discount, quotes) if forward > 0 else None


def _quoted_on(contract: Dict[str, Any]) -> str:
    """Return the day of a quote in UTC. No session of US options runs past midnight there, not even the night one."""
    return (contract.get("quote_as_of") or "")[:10]


def add_volatility_and_greeks(
    rows: List[Dict[str, Any]], contracts: List[Dict[str, Any]], spot: Optional[float],
) -> None:
    """Replace the volatility of the provider, which can be an hour old, and fill in Greeks where it sends none."""
    try:
        import QuantLib  # noqa: F401
    except ImportError:
        for row in rows:
            if "delta" not in row:
                row["greeks_unavailable_reason"] = "quantlib_not_installed"
        return
    by_root = defaultdict(list)
    for contract in contracts:
        by_root[contract["root"]].append(contract)
    smiles = {root: read_smile(by_root[root], spot) for root in {row["root"] for row in rows}}
    for row in rows:
        smile = smiles[row["root"]]
        own = smile and not smile.is_guess and smile.volatility(row["strike"])
        if own:
            row["implied_volatility"], row["implied_volatility_source"] = round(own, 4), "mid_of_bid_and_ask"
            row.pop("implied_volatility_as_of", None)
        volatility = row["implied_volatility"]
        if volatility is None:
            row["implied_volatility_unavailable_reason"] = "no_two_sided_quote_out_of_the_money"
        elif smile and "delta" not in row:
            greeks = smile.greeks(row["side"], row["strike"], own or volatility)
            row.update({name: round_significant(value, 4) for name, value in greeks.items()}, greeks_source="quantlib")
