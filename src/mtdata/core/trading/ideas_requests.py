from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ...forecast.requests import MAX_FORECAST_HORIZON
from ...shared.constants import DEFAULT_SLIPPAGE_BPS
from ...shared.schema import (
    CommissionBps,
    DetailLiteral,
    SlippageBps,
    TimeframeLiteral,
    normalize_required_symbol,
)
from ...utils.barriers import normalize_trade_direction_alias
from .requests import TradeAmount, TradeCount, _reject_numeric_flag

_DistancePct = Annotated[float, Field(gt=0.0, lt=100.0, allow_inf_nan=False), BeforeValidator(_reject_numeric_flag)]


class TradeIdeaComposeRequest(BaseModel):
    """Plan a trade at the current quote, without sending anything."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, description="Broker symbol to plan a trade in (for example EURUSD).")
    timeframe: TimeframeLiteral = Field(
        default="H1",
        description="Length of the bars that horizon counts, and that the plan learns from.",
    )
    horizon: TradeCount = Field(
        default=12,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description=(
            "Bars that the trade may last from now on, each in full: 12 H1 bars are the next 12 trading hours. A longer "
            "horizon puts stop and target further away, so that costs matter less."
        ),
    )
    direction: Literal["auto", "long", "short"] = Field(
        default="auto",
        description=(
            "Side of the trade. With long or short, the order is also checked like in a preview of trade_place. Auto plans "
            "both sides and chooses none, because forecasts do not tell the direction reliably."
        ),
    )
    take_profit_pct: Optional[_DistancePct] = Field(
        default=None,
        description=(
            "Distance of the target in percent of the entry price (0.4 means 0.4%). By default one typical move over the "
            "horizon."
        ),
    )
    stop_loss_pct: Optional[_DistancePct] = Field(
        default=None,
        description=(
            "Distance of the stop loss in percent of the entry price (0.4 means 0.4%). By default one typical move over the "
            "horizon."
        ),
    )
    risk_pct: TradeAmount = Field(
        default=0.5,
        gt=0.0,
        le=100.0,
        description=(
            "Most that all trades in the symbol may lose at their stops together, in percent of the equity (0.5 means 0.5%). "
            "What open positions and waiting orders risk already is taken off."
        ),
    )
    commission_bps_per_side: CommissionBps = None
    slippage_bps: SlippageBps = DEFAULT_SLIPPAGE_BPS
    as_of: Optional[str] = Field(
        default=None,
        description=(
            "Moment in the past to plan the trade at. Such a plan has neither a volume nor a check of the order."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description="Full adds the parts of the costs, all points of the forecast, the quote, the sizing and the preview.",
    )

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> str:
        return normalize_required_symbol(value)

    @field_validator("direction", mode="before")
    @classmethod
    def _normalize_direction(cls, value: object) -> str:
        text = str(value or "auto").strip().lower()
        if text in {"", "auto"}:
            return "auto"
        normalized = normalize_trade_direction_alias(text)
        return str(normalized or text).strip().lower()

    @model_validator(mode="before")
    @classmethod
    def _no_template(cls, values: Any) -> Any:
        if isinstance(values, dict) and "template" in values:
            raise ValueError(
                "template was removed: ideas no longer move stop and target to price zones, because these hold no better "
                "than other prices. confluence_levels still shows the zones."
            )
        return values
