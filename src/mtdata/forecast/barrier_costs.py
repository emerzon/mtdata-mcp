"""What a round trip costs, and the price at which it could be closed right away.

The spread is not a deduction. A long trade is bought at the ask, but its levels are
reached when the bid gets there, so the spread moves the start of the price path. Taking
it off the result instead made targets look up to 20 points more likely than they are.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

# Settings for one kind of cost, with their size in percent of the price. All are round trips.
_UNITS = {"pct": 1.0, "bps": 0.01, "pips": None}


@dataclass(frozen=True)
class TradeCosts:
    """Costs of one round trip in percent of the entry price. None if nobody knows them."""

    entry_price: float
    # Price on the side of the quote at which the trade is closed, where price paths start.
    closing_price: float
    spread: Optional[float] = None
    commission: Optional[float] = None
    slippage: Optional[float] = None
    spread_source: str = "missing"
    # Costs that the user did not name, so that they are only what is usual.
    assumed: tuple[str, ...] = ()

    @property
    def deducted(self) -> float:
        """What the price path does not contain."""
        return (self.commission or 0.0) + (self.slippage or 0.0)

    @property
    def total(self) -> float:
        return (self.spread or 0.0) + self.deducted

    @property
    def trade(self) -> dict[str, float]:
        """Prices and costs as ``BarrierModel.score`` takes them."""
        return {"anchor": self.closing_price, "entry": self.entry_price, "cost": self.deducted / 100}

    @property
    def missing(self) -> list[str]:
        return [name for name in ("spread", "commission", "slippage") if getattr(self, name) is None]

    @property
    def basis(self) -> str:
        """Which costs a result contains, in words."""
        text = "after all costs" + (f" except {' and '.join(self.missing)}" if self.missing else "")
        return f"{text}; {are_assumed(self.assumed)}" if self.assumed else text

    def answer(self, factor: float) -> dict[str, Any]:
        """The costs in the unit of the distances; ``factor`` converts from percent."""
        parts = {name: getattr(self, name) for name in ("spread", "commission", "slippage")}
        return {
            "cost_per_trade": self.total * factor,
            **{name: value * factor for name, value in parts.items() if value is not None},
            "spread_source": self.spread_source,
            **({"assumed": list(self.assumed)} if self.assumed else {}),
            **({"missing_assumptions": self.missing} if self.missing else {}),
        }


def are_assumed(names: Sequence[str]) -> str:
    return f"{' and '.join(names)} {'is' if len(names) == 1 else 'are'} assumed"


def given_cost(settings: dict[str, Any], name: str, *, price: float, pip_size: Optional[float]) -> Optional[float]:
    """One cost in percent of the price as the user set it, or None."""
    total = None
    for unit, factor in _UNITS.items():
        value = settings.get(f"{name}_{unit}")
        if value is None:
            continue
        if unit == "pips":
            if value and not pip_size:
                raise ValueError(
                    f"{name}_pips needs a forex symbol. Use {name}_bps or {name}_pct for this one."
                )
            factor = 100.0 * (pip_size or 0.0) / price
        total = (total or 0.0) + float(value) * factor
    return total


def quoted_costs(entry_price: float, closing_price: Optional[float], source: str) -> TradeCosts:
    """The spread between both sides of a quote. Without one, trades are closed at the entry price."""
    if closing_price is None:
        return TradeCosts(entry_price, entry_price)
    return TradeCosts(
        entry_price, closing_price, spread=100.0 * abs(entry_price - closing_price) / entry_price, spread_source=source,
    )


def with_given_costs(
    costs: TradeCosts, settings: dict[str, Any], *, long: bool, pip_size: Optional[float],
) -> TradeCosts:
    """Replace what the user knows better. A given spread moves the closing price."""
    spread, commission, slippage = (
        given_cost(settings, name, price=costs.entry_price, pip_size=pip_size)
        for name in ("spread", "commission", "slippage")
    )
    costs = replace(costs, commission=commission, slippage=slippage)
    if spread is None:
        return costs
    closing = costs.entry_price * (1 - (spread if long else -spread) / 100)
    if closing <= 0:
        raise ValueError("The spread is larger than the price.")
    return replace(costs, closing_price=closing, spread=spread, spread_source="given")
