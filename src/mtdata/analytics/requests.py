"""Validated requests for advanced MT5-native analytics tools."""

from __future__ import annotations

import math
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from mtdata.analytics.return_scenarios import (
    DEFAULT_SIMULATIONS,
    DEFAULT_VOLATILITY_HALF_LIFE,
    MAX_LOOKBACK,
)
from mtdata.shared.constants import (
    DEFAULT_FAST_PERIOD,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_SLOW_PERIOD,
)
from mtdata.shared.schema import (
    CommissionBps,
    DetailLiteral,
    IncludeFinancing,
    SlippageBps,
    SpreadBps,
    SymbolsText,
    TimeframeLiteral,
    normalize_optional_symbol,
    normalize_required_symbol,
    reject_removed_cost_model,
    reject_removed_field,
    validate_complete_time_window,
)
from mtdata.utils.coercion import (
    MT5_UINT64_MAX,
    exact_integer,
    finite_real,
    parse_mt5_uint64,
)
from mtdata.utils.time import MAX_TRADING_MINUTES_BACK, lies_in_the_future
from mtdata.utils.utils import (
    _parse_end_datetime,
    _parse_start_datetime,
    validate_historical_range,
)


def _require_finite_real(value: Any) -> float:
    parsed = finite_real(value)
    if parsed is None:
        raise ValueError("Expected a finite real number.")
    return parsed


_Count = Annotated[int, BeforeValidator(exact_integer)]
_NonnegativeCount = Annotated[int, Field(ge=0), BeforeValidator(exact_integer)]
_Real = Annotated[float, BeforeValidator(_require_finite_real)]
_NonnegativeReal = Annotated[float, Field(ge=0.0), BeforeValidator(_require_finite_real)]
_PositiveReal = Annotated[float, Field(gt=0.0), BeforeValidator(_require_finite_real)]


def _validate_ordered_utc_window(
    start: Optional[str], end: Optional[str], *, allow_open: bool = False
) -> None:
    if not allow_open:
        validate_complete_time_window(start, end)
    if not start or not end:
        return
    parsed_start = _parse_start_datetime(start)
    parsed_end = _parse_end_datetime(end)
    if parsed_start is None or parsed_end is None:
        raise ValueError(
            "start and end must be parseable UTC datetimes, for example "
            "2026-08-12T10:00:00Z and 2026-08-12T11:00:00Z"
        )
    if parsed_start >= parsed_end:
        raise ValueError(
            "start must be earlier than end (UTC), for example "
            "start=2026-08-12T10:00:00Z end=2026-08-12T11:00:00Z"
        )


def _reject_conflicting_time_controls(request: BaseModel) -> None:
    if "minutes_back" in request.model_fields_set and (
        getattr(request, "start", None) is not None
        or getattr(request, "end", None) is not None
    ):
        raise ValueError(
            "minutes_back cannot be combined with start or end; use either an "
            "explicit UTC window or a relative lookback"
        )


class MarketMicrostructureRequest(BaseModel):
    symbol: str
    start: Optional[str] = None
    end: Optional[str] = None
    minutes_back: _Count = Field(
        60,
        gt=0,
        le=MAX_TRADING_MINUTES_BACK,
        description=(
            "Look back this many minutes from end/now instead of using start. "
            "Defaults to 60 when start/end are omitted. Maximum is "
            f"{MAX_TRADING_MINUTES_BACK} minutes (20 years)."
        ),
    )
    # In 15 markets, only BTCUSD had hours with more bid updates than this: 51% and 91% of the hours in two halves of
    # 1,660. With 10,000, ETHUSD lost a part of 46% and 83% of its hours, too.
    max_ticks: _Count = Field(50_000, ge=20, le=200_000)
    bucket_seconds: _Count = Field(60, ge=1, le=86_400)
    detail: DetailLiteral = "compact"

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, value: str) -> str:
        return normalize_required_symbol(value)

    @model_validator(mode="after")
    def _window(self) -> "MarketMicrostructureRequest":
        _validate_ordered_utc_window(self.start, self.end)
        _reject_conflicting_time_controls(self)
        return self


class TradeExecutionQualityRequest(BaseModel):
    start: Optional[str] = None
    end: Optional[str] = None
    minutes_back: _Count = Field(
        10_080,
        gt=0,
        le=MAX_TRADING_MINUTES_BACK,
        description=(
            "Execution-history lookback in minutes (default 10080 = 7 days). "
            f"Maximum is {MAX_TRADING_MINUTES_BACK} minutes (20 years)."
        ),
    )
    symbol: Optional[str] = None
    side: Optional[Literal["buy", "sell"]] = None
    magic: Optional[Annotated[int, Field(ge=0, le=MT5_UINT64_MAX)]] = Field(
        default=None,
        description=(
            "Only fills of one strategy, by its magic number. A fill counts for the strategy that opened its position, also "
            "if somebody closed it by hand. Zero stands for trades by hand."
        ),
    )
    limit: _Count = Field(
        200,
        ge=1,
        le=1_000,
        description="Most fills to examine, the newest first.",
    )
    benchmark: Literal["arrival_quote", "order_price"] = "arrival_quote"
    benchmark_fallback: Literal["skip", "order_price"] = "skip"
    # A quote counts until the next one. On a demo account, 5 s left 18% of 610 fills without a quote, and 60 s none.
    quote_window_seconds: _Count = Field(60, ge=1, le=300)
    markout_seconds: List[_Count] = Field(default_factory=lambda: [1, 5, 30])
    min_sample: _Count = Field(30, ge=1)
    detail: DetailLiteral = "compact"

    @field_validator("symbol")
    @classmethod
    def _optional_symbol(cls, value: Optional[str]) -> Optional[str]:
        return normalize_optional_symbol(value)

    @field_validator("magic", mode="before")
    @classmethod
    def _magic(cls, value: Any) -> Optional[int]:
        parsed = parse_mt5_uint64(value, name="magic", allow_zero=True)
        if value is not None and parsed is None:
            raise ValueError("magic must be a decimal integer")
        return parsed

    @field_validator("markout_seconds")
    @classmethod
    def _markouts(cls, value: List[int]) -> List[int]:
        normalized = sorted({int(item) for item in value})
        if not normalized or normalized[0] <= 0 or normalized[-1] > 3600:
            raise ValueError("markout_seconds must contain values from 1 to 3600")
        return normalized

    @model_validator(mode="after")
    def _window(self) -> "TradeExecutionQualityRequest":
        _validate_ordered_utc_window(self.start, self.end, allow_open=True)
        _reject_conflicting_time_controls(self)
        return self


class _MovingAverageParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast_period: StrictInt = Field(DEFAULT_FAST_PERIOD, ge=1)
    slow_period: StrictInt = Field(DEFAULT_SLOW_PERIOD, ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "_MovingAverageParams":
        if self.fast_period >= self.slow_period:
            raise ValueError(f"fast_period must be less than slow_period, got {self.fast_period} and {self.slow_period}")
        return self


class _ReversalParams(_MovingAverageParams):
    max_hold_bars: Optional[StrictInt] = Field(None, ge=1)


# Rules without _event hold a position as long as their signal, like those of strategy_backtest. The others enter once,
# when the signal begins, and leave at the barrier.
StrategyName = Literal[
    "sma_cross",
    "ema_cross",
    "rsi_reversion",
    "sma_cross_event",
    "ema_cross_event",
    "rsi_reversion_event",
]


class _RsiParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rsi_length: StrictInt = Field(14, ge=1)
    oversold: _Real = Field(30.0, gt=0.0, lt=100.0)
    overbought: _Real = Field(70.0, gt=0.0, lt=100.0)

    @model_validator(mode="after")
    def _ordered(self) -> "_RsiParams":
        if self.oversold >= self.overbought:
            raise ValueError("oversold must be less than overbought")
        return self


class _RsiReversalParams(_RsiParams):
    max_hold_bars: Optional[StrictInt] = Field(None, ge=1)


_STRATEGY_PARAMS = {
    "sma_cross": _ReversalParams,
    "ema_cross": _ReversalParams,
    "rsi_reversion": _RsiReversalParams,
    "sma_cross_event": _MovingAverageParams,
    "ema_cross_event": _MovingAverageParams,
    "rsi_reversion_event": _RsiParams,
}


class StrategyCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["builtin_strategy", "forecast_threshold"]
    strategy: Optional[StrategyName] = None
    method: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    horizon: Optional[Annotated[int, Field(ge=1, le=200), BeforeValidator(exact_integer)]] = Field(
        None,
        description=(
            "Bars ahead that a forecast_threshold candidate forecasts. Omit it to use the "
            "barrier horizon, the longest time that a trade is held."
        ),
    )
    long_above: _Real = Field(
        0.0,
        description=(
            "Long when the expected return is above this simple-return "
            "fraction. 0.005 means 0.5%; this is not the same unit as "
            "barrier tp_pct."
        ),
    )
    short_below: _Real = Field(
        0.0,
        description=(
            "Short when the expected return is below this simple-return "
            "fraction. -0.005 means -0.5%; this is not the same unit as "
            "barrier sl_pct."
        ),
    )

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        normalized = str(value).strip()
        if not normalized:
            raise ValueError("candidate id must not be blank")
        return normalized

    @model_validator(mode="after")
    def _source(self) -> "StrategyCandidate":
        if self.type == "builtin_strategy" and not self.strategy:
            raise ValueError("builtin_strategy candidates require strategy")
        if self.type == "forecast_threshold" and not str(self.method or "").strip():
            raise ValueError("forecast_threshold candidates require method")
        # Some clients send all defaults, so only other values were meant to change something.
        of_others = ("strategy",) if self.type == "forecast_threshold" else ("method", "horizon", "long_above", "short_below")
        if ignored := [name for name in of_others if getattr(self, name) != type(self).model_fields[name].default]:
            advice = (
                ". How long a trade lasts is set by barrier.horizon for _event strategies, and by params.max_hold_bars "
                "for the others" if "horizon" in ignored else ""
            )
            raise ValueError(f"{', '.join(ignored)} would have no effect on a {self.type} candidate{advice}")
        if self.strategy is not None:
            self.params = _STRATEGY_PARAMS[self.strategy].model_validate(self.params).model_dump(exclude_unset=True)
        if self.short_below > self.long_above:
            raise ValueError("short_below must be <= long_above")
        return self


class BarrierSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizon: _Count = Field(12, ge=1, le=200)
    tp_pct: Optional[_PositiveReal] = Field(
        None,
        description=(
            "Take-profit distance in percent of the entry price. Omit it to use one typical "
            "move over the horizon, measured on the bars before each trade. For forecasts and "
            "_event strategies. The others leave when their signal ends."
        ),
    )
    sl_pct: Optional[_PositiveReal] = Field(
        None,
        description=(
            "Stop-loss distance in percent of the entry price. Omit it to use one typical "
            "move over the horizon, measured on the bars before each trade. For forecasts and "
            "_event strategies. The others leave when their signal ends."
        ),
    )
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first"

    @model_validator(mode="before")
    @classmethod
    def _names_of_other_tools(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.keys() & {"take_profit", "stop_loss", "unit"}:
            raise ValueError("Write take_profit as tp_pct and stop_loss as sl_pct. Both are percent of the entry price")
        return values


_REMOVED_VALIDATION_FIELDS = {
    **dict.fromkeys(
        ("purge_bars", "embargo_bars"),
        "the rules are fixed and nothing is trained on earlier bars, so no bars have to be left out",
    ),
    **dict.fromkeys(
        ("bootstrap_samples", "seed"),
        "the confidence interval is calculated instead of drawn at random",
    ),
}


class StrategyValidateRequest(BaseModel):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    lookback: _Count = Field(
        3_000,
        ge=200,
        le=50_000,
        description=(
            "Complete bars to test the candidates on, ending now or at end. Bars that only "
            "prepare the signals are added on top. Ignored when start is given."
        ),
    )
    start: Optional[str] = Field(
        None, description="First bar to trade on (UTC). Without end, the test runs to the latest complete bar."
    )
    end: Optional[str] = Field(None, description="End of the test period (UTC).")
    candidates: List[StrategyCandidate] = Field(default_factory=list, max_length=10)
    strategy: Optional[StrategyName] = Field(
        None,
        description=(
            "One built-in strategy with its default settings. sma_cross, ema_cross and rsi_reversion are those of "
            "strategy_backtest. With _event, they enter when the signal begins and leave at the barrier. Use candidates "
            "for other settings, or to compare several."
        ),
    )
    n_splits: _Count = Field(
        5,
        ge=2,
        le=10,
        description=(
            "Equal, consecutive periods to look at separately. A real edge should "
            "show up in most of them."
        ),
    )
    barrier: BarrierSpec = Field(default_factory=BarrierSpec)
    spread_bps: SpreadBps = None
    slippage_bps: SlippageBps = DEFAULT_SLIPPAGE_BPS
    commission_bps_per_side: CommissionBps = None
    include_financing: IncludeFinancing = True
    significance_alpha: _Real = Field(
        0.025,
        gt=0.0,
        lt=0.5,
        description=(
            "Largest chance of calling a worthless rule positive, for all candidates together. The more of them are "
            "tried, the clearer each result has to be."
        ),
    )
    min_positive_fold_share: _Real = Field(
        0.8,
        ge=0.0,
        le=1.0,
        description="Share of the periods (0 to 1) that must be profitable for positive evidence.",
    )
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, values: Any) -> Any:
        reject_removed_cost_model(values)
        reject_removed_field(values, field_name="commission_bps", replacement="commission_bps_per_side")
        for name, reason in _REMOVED_VALIDATION_FIELDS.items():
            if isinstance(values, dict) and name in values:
                raise ValueError(f"{name} was removed: {reason}")
        return values

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, value: str) -> str:
        return normalize_required_symbol(value)

    @model_validator(mode="after")
    def _window(self) -> "StrategyValidateRequest":
        if problem := validate_historical_range(self.start, self.end):
            raise ValueError(problem["error"])
        if self.strategy is not None and self.candidates:
            raise ValueError("strategy and candidates cannot be combined")
        if self.strategy is not None:
            self.candidates = [
                StrategyCandidate(
                    id=str(self.strategy),
                    type="builtin_strategy",
                    strategy=self.strategy,
                )
            ]
        if not self.candidates:
            raise ValueError(
                "Provide strategy or at least one candidate. "
                "Example: --strategy ema_cross"
            )
        positions_by_id: Dict[str, List[int]] = {}
        display_by_id: Dict[str, str] = {}
        for position, candidate in enumerate(self.candidates):
            normalized_id = candidate.id.casefold()
            positions_by_id.setdefault(normalized_id, []).append(position)
            display_by_id.setdefault(normalized_id, candidate.id)
        duplicates = [
            (display_by_id[candidate_id], positions)
            for candidate_id, positions in positions_by_id.items()
            if len(positions) > 1
        ]
        if duplicates:
            duplicate_text = "; ".join(
                f"{candidate_id!r} at positions {positions}"
                for candidate_id, positions in duplicates
            )
            raise ValueError(
                "candidate ids must be unique after trimming and case normalization; "
                f"duplicates: {duplicate_text}"
            )
        self.candidates = [
            candidate.model_copy(update={"horizon": self.barrier.horizon})
            if candidate.type == "forecast_threshold" and candidate.horizon is None
            else candidate
            for candidate in self.candidates
        ]
        return self


class ProposedTrade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: str
    side: Literal["buy", "sell"] = Field(
        description=(
            "Order side. Canonical values are buy and sell; long maps to buy "
            "and short maps to sell."
        ),
    )
    volume: _PositiveReal

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, value: str) -> str:
        return normalize_required_symbol(value)

    @field_validator("side", mode="before")
    @classmethod
    def _side(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"buy", "long"}:
            return "buy"
        if text in {"sell", "short"}:
            return "sell"
        raise ValueError("side must be buy/sell or long/short")


class PortfolioRiskDecomposeRequest(BaseModel):
    timeframe: TimeframeLiteral = "D1"  # as in trade_var_cvar_calculate
    lookback: Optional[Annotated[int, Field(ge=100, le=MAX_LOOKBACK), BeforeValidator(exact_integer)]] = Field(
        None,
        description=(
            "Past returns to learn from, in bars that all symbols share. By default eight weeks, but at least 2,000 "
            f"and at most {MAX_LOOKBACK:,}."
        ),
    )
    horizon_bars: List[_Count] = Field(default_factory=lambda: [1, 5])
    confidence: List[_Real] = Field(default_factory=lambda: [0.95, 0.99])
    method: Literal["filtered_historical", "bootstrap_historical"] = Field(
        default="filtered_historical",
        description=(
            "Scenario generator: filtered_historical replays past moves at the "
            "volatility expected now, given recent bars and the time of day; "
            "bootstrap_historical replays every past window as it was. They match "
            "filtered_historical and historical in trade_var_cvar_calculate."
        ),
    )
    ewma_half_life: _Real = Field(
        DEFAULT_VOLATILITY_HALF_LIFE,
        gt=1.0,
        description=(
            "EWMA volatility half-life in bars of the requested timeframe. "
            "Applies only to method=filtered_historical."
        ),
    )
    simulations: _Count = Field(
        DEFAULT_SIMULATIONS, ge=500, le=50_000,
        description=(
            "Simulated paths for horizons beyond one bar with "
            "method=filtered_historical. Other estimates use every past window once."
        ),
    )
    seed: _Count = Field(42, ge=0, le=4_294_967_295, description="Makes simulated paths repeatable.")
    proposed_trade: Optional[ProposedTrade] = None
    allow_partial: bool = False
    detail: DetailLiteral = "compact"

    @field_validator("horizon_bars")
    @classmethod
    def _horizons(cls, value: List[int]) -> List[int]:
        out = sorted({int(item) for item in value})
        if not out or out[0] < 1 or out[-1] > 50:
            raise ValueError("horizon_bars must contain values from 1 to 50")
        return out

    @field_validator("confidence")
    @classmethod
    def _confidence(cls, value: List[float]) -> List[float]:
        out = sorted({float(item) for item in value})
        if not out or any(not math.isfinite(item) or not 0.5 < item < 1.0 for item in out):
            raise ValueError("confidence values must satisfy 0.5 < confidence < 1")
        return out

    @model_validator(mode="after")
    def _historical_ewma_unused(self) -> "PortfolioRiskDecomposeRequest":
        if self.method != "bootstrap_historical":
            return self
        if "ewma_half_life" not in self.model_fields_set:
            return self
        default = type(self).model_fields["ewma_half_life"].default
        if self.ewma_half_life != default:
            raise ValueError(
                "ewma_half_life applies only to method=filtered_historical; "
                "omit it for bootstrap_historical"
            )
        return self


class MarketRelativeStrengthRequest(BaseModel):
    as_of: Optional[str] = Field(None, description="Historical UTC cutoff; requires explicit symbols and excludes live quote/spread filters.")
    symbols: Optional[SymbolsText] = None
    group: Optional[str] = None
    universe: Literal["visible", "all"] = "visible"
    timeframe: TimeframeLiteral = "H1"
    horizons: List[_Count] = Field(default_factory=lambda: [5, 20, 60])
    weights: List[_Real] = Field(default_factory=lambda: [0.2, 0.3, 0.5])
    volatility_lookback: _Count = Field(60, ge=10, le=2_000)
    benchmark: Optional[str] = None
    max_symbols: _Count = Field(100, ge=2, le=500)
    max_spread_pct: Optional[_NonnegativeReal] = None
    min_tick_volume: Optional[_NonnegativeCount] = None
    limit: _Count = Field(20, ge=1, le=100)
    detail: DetailLiteral = "compact"

    @field_validator("as_of")
    @classmethod
    def _historical_cutoff(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        from ..services.data_service.query import bar_completion_cutoff

        parsed = _parse_end_datetime(value)
        if parsed is None:
            raise ValueError("as_of must be a valid date or datetime")
        parsed = bar_completion_cutoff(value, parsed)
        if lies_in_the_future(parsed):
            raise ValueError("as_of must not be in the future")
        return parsed.isoformat().replace("+00:00", "Z")

    @model_validator(mode="after")
    def _ranking(self) -> "MarketRelativeStrengthRequest":
        explicit_symbols = {
            item.strip().upper()
            for item in str(self.symbols or "").split(",")
            if item.strip()
        }
        if self.as_of is not None:
            if not explicit_symbols:
                raise ValueError("Historical relative strength requires explicit symbols; historical universe membership is unavailable")
            if self.max_spread_pct is not None:
                raise ValueError("max_spread_pct is unavailable with as_of; current quotes cannot filter historical rankings")
        if self.symbols is not None and not explicit_symbols:
            raise ValueError(
                "symbols was supplied but contains no symbols; omit it to rank "
                "the selected/default universe"
            )
        if explicit_symbols and self.group:
            raise ValueError(
                "market_relative_strength cannot combine symbols with group; "
                "choose one selector mode"
            )
        if len(explicit_symbols) == 1 and not str(self.benchmark or "").strip():
            raise ValueError(
                "market_relative_strength requires at least two comma-separated symbols; "
                "or supply --benchmark for a one-candidate comparison."
            )
        if len(self.weights) != len(self.horizons):
            raise ValueError("weights must have the same length as horizons")
        pairs = sorted((int(horizon), float(weight)) for horizon, weight in zip(self.horizons, self.weights))
        if len({horizon for horizon, _ in pairs}) != len(pairs):
            raise ValueError("horizons must not contain duplicates")
        self.horizons = [horizon for horizon, _ in pairs]
        self.weights = [weight for _, weight in pairs]
        if not self.horizons or self.horizons[0] < 1 or self.horizons[-1] > 2_000:
            raise ValueError("horizons must contain values from 1 to 2000")
        if any(float(item) < 0 or not math.isfinite(float(item)) for item in self.weights):
            raise ValueError("weights must be finite and non-negative")
        scale = max(self.weights)
        if scale <= 0:
            raise ValueError("weights must sum to a positive value")
        scaled = [item / scale for item in self.weights]
        total = math.fsum(scaled)
        self.weights = [item / total for item in scaled]
        if self.universe == "all" and not (self.symbols or self.group):
            raise ValueError("universe='all' requires symbols or group")
        return self
