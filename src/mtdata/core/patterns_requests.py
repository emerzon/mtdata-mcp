from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..shared.schema import (
    DenoiseSpecInput,
    TimeframeLiteral,
    reject_removed_field,
)
from ..utils.coercion import exact_integer
from ..utils.utils import validate_historical_range

DEFAULT_LOOKBACK = 150
MAX_LOOKBACK = 20_000
PatternsDetailLiteral = Literal["compact", "standard", "summary", "full"]
PatternModeLiteral = Literal["candlestick", "classic", "harmonic", "fractal", "elliott", "all"]


class PatternsDetectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    timeframe: Optional[TimeframeLiteral] = None
    mode: PatternModeLiteral = "candlestick"
    detail: PatternsDetailLiteral = "compact"
    lookback: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_LOOKBACK,
        description=(
            f"How many bars ago a listed pattern may have ended or broken: {DEFAULT_LOOKBACK} by default, or all bars "
            "since start. Earlier bars are always searched, too, so the same chart has the same patterns whatever the "
            "number."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _removed_names(cls, values: Any) -> Any:
        return reject_removed_field(values, field_name="last_n_bars", replacement="lookback")

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        normalized = value.strip().lower().replace("-", "_")
        return "elliott" if normalized == "elliott_wave" else normalized

    start: Optional[str] = Field(
        None,
        description="List only patterns since this time (UTC), such as 2026-12-01.",
    )
    end: Optional[str] = Field(
        None,
        description="Search the bars until this time (UTC), as if it were now.",
    )
    robust_only: bool = False
    whitelist: Optional[str] = None
    top_k: int = Field(3, ge=1)

    @field_validator("symbol")
    @classmethod
    def _validate_symbol(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("symbol is required")
        return value.strip()

    @field_validator("lookback", "top_k", mode="before")
    @classmethod
    def _whole_count(cls, value: Any) -> Optional[int]:
        return None if value is None else exact_integer(value)

    denoise: DenoiseSpecInput = None
    config: Optional[Dict[str, Any]] = None
    engine: Optional[str] = None

    @field_validator("engine", mode="before")
    @classmethod
    def _normalize_engine(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("engine must be a string")
        normalized = value.strip()
        if not normalized:
            return None
        allowed = {"native", "stock_pattern"}
        tokens = [
            part.strip().lower().replace("-", "_")
            for part in normalized.replace(";", ",").split(",")
            if part.strip()
        ]
        if not tokens:
            return None
        invalid = [token for token in tokens if token not in allowed]
        if invalid:
            raise ValueError(f"Invalid engine: {invalid[0]}")
        return normalized
    ensemble: bool = False
    include_series: bool = False
    series_time: Literal["string", "epoch"] = "string"
    include_completed: bool = False
    allow_partial: bool = True

    @model_validator(mode="after")
    def _validate_request(self) -> "PatternsDetectRequest":
        issue = validate_historical_range(self.start, self.end)
        if issue is not None:
            raise ValueError(str(issue.get("error") or "Invalid historical range."))
        for name, modes in (
            ("whitelist", ("candlestick",)), ("robust_only", ("candlestick", "all")), ("engine", ("classic",)),
            ("ensemble", ("classic",)),
        ):
            if getattr(self, name) and self.mode not in modes:
                raise ValueError(f"{name} works only with mode={' or mode='.join(modes)}")
        return self
