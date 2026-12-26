from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..shared.schema import (
    DenoiseSpecInput,
    DetailLiteral,
    TimeframeLiteral,
    WordsText,
    reject_removed_field,
)
from ..utils.coercion import exact_integer
from ..utils.utils import validate_historical_range

DEFAULT_LOOKBACK = 150
MAX_LOOKBACK = 20_000
_SHOWN_ROWS = 3
# The whole answer of mode=all had up to 59,000 tokens for one symbol. With 20 rows of each mode, it is about 8,000.
_SHOWN_ROWS_OF_ALL_MODES = 20
PatternModeLiteral = Literal["candlestick", "classic", "harmonic", "fractal", "elliott", "all"]


class PatternsDetectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    timeframe: Optional[TimeframeLiteral] = None
    mode: PatternModeLiteral = "candlestick"
    detail: DetailLiteral = "compact"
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
    whitelist: Optional[WordsText] = None
    top_k: Optional[int] = Field(None, ge=1)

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
    engine: Optional[WordsText] = None

    @field_validator("engine")
    @classmethod
    def _engine_names(cls, value: Optional[str]) -> Optional[str]:
        parts = (value or "").replace(";", ",").split(",")
        names = [part.strip().lower().replace("-", "_") for part in parts if part.strip()]
        for name in names:
            if name not in ("native", "stock_pattern"):
                raise ValueError(f"Invalid engine: {name}. Use native, stock_pattern or both with a comma")
        return ",".join(names) or None

    ensemble: bool = False
    include_series: bool = False
    series_time: Literal["string", "epoch"] = "string"
    include_completed: bool = False
    allow_partial: bool = True

    @property
    def shown_rows(self) -> Optional[int]:
        """How many rows of each mode the answer lists, or None for all of them."""
        if self.top_k is not None:
            return self.top_k
        if self.detail != "full":
            return _SHOWN_ROWS
        return _SHOWN_ROWS_OF_ALL_MODES if self.mode == "all" else None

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
