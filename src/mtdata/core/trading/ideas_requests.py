from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...forecast.requests import MAX_FORECAST_HORIZON
from ...shared.schema import DetailLiteral, TimeframeLiteral, normalize_required_symbol
from ...utils.barriers import normalize_trade_direction_alias
from .requests import TradeAmount, TradeCount

DEFAULT_TAKE_PROFIT_PCT = 0.40
DEFAULT_STOP_LOSS_PCT = 0.60
DEFAULT_RISK_PCT = 0.5


class TradeIdeaComposeRequest(BaseModel):
    """Compose a preview-only trade idea from existing research tools."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, description="Broker symbol to analyze (for example EURUSD).")
    timeframe: TimeframeLiteral = Field(
        default="H1",
        description="Bar timeframe used for forecast, volatility, and barriers.",
    )
    horizon: TradeCount = Field(
        default=12,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description="Forecast and barrier horizon in bars.",
    )
    direction: Literal["auto", "long", "short"] = Field(
        default="auto",
        description=(
            "Trade direction. Auto calibrates 95% rolling-residual conformal "
            "intervals and selects a side only when the horizon band excludes "
            "the last-price or live-quote anchor. Explicit long or short uses "
            "the faster forecast_generate point-forecast path and the requested "
            "side for barrier geometry."
        ),
    )
    template: Literal["quick", "standard"] = Field(
        default="quick",
        description=(
            "Idea template: quick runs session, forecast, volatility, one barrier "
            "pair, and sizing; standard also adds confluence and snaps exits "
            "toward nearby structure."
        ),
    )
    risk_pct: TradeAmount = Field(
        default=DEFAULT_RISK_PCT,
        gt=0.0,
        le=100.0,
        description=(
            "Fixed-fraction account risk in percent (0.5 means 0.5% "
            "of equity). Used only for preview sizing."
        ),
    )
    commission_bps_per_side: TradeAmount = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Commission per fill side in basis points; deducted twice from the "
            "barrier expected-value gate."
        ),
    )
    slippage_bps: TradeAmount = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Slippage per fill side in basis points; deducted twice from the "
            "barrier expected-value gate."
        ),
    )
    as_of: Optional[str] = Field(
        default=None,
        description=(
            "Optional historical research cutoff. When set, the idea is "
            "research-only and never requests a live dry-run preview."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "Response detail. Compact is the decision artifact; full adds "
            "source-tool diagnostics."
        ),
    )

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> str:
        return normalize_required_symbol(value)

    @property
    def round_trip_cost_bps(self) -> float:
        return 2.0 * (self.commission_bps_per_side + self.slippage_bps)

    @model_validator(mode="after")
    def _validate_round_trip_cost(self) -> TradeIdeaComposeRequest:
        if not math.isfinite(self.round_trip_cost_bps):
            raise ValueError("Combined round-trip costs must be finite.")
        return self

    @field_validator("direction", mode="before")
    @classmethod
    def _normalize_direction(cls, value: object) -> str:
        text = str(value or "auto").strip().lower()
        if text in {"", "auto"}:
            return "auto"
        normalized = normalize_trade_direction_alias(text)
        return str(normalized or text).strip().lower()
