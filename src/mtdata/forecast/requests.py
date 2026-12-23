from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from ..shared.schema import (
    BarrierPairSpec,
    DenoiseSpecInput,
    DetailLiteral,
    DimensionalityReductionSpec,
    ForecastLibraryLiteral,
    TimeframeLiteral,
    normalize_required_symbol,
    reject_removed_field,
    validate_as_of_time_window,
)
from ..utils.barriers import (
    normalize_trade_direction_alias,
)
from ..utils.coercion import exact_integer, finite_real
from ..utils.utils import validate_historical_range
from .barrier_constants import BARRIER_METHOD_SIM_PARAM_KEYS, BarrierProbMethodLiteral
from .tuning_contract import FitnessWeights, TuningMetricLiteral, TuningModeLiteral

VOLATILITY_PROXY_VALUES = ("squared_return", "abs_return", "log_r2")
VolatilityProxyLiteral = Literal["squared_return", "abs_return", "log_r2"]
DEFAULT_VOLATILITY_PROXY = "abs_return"
# General forecasters, which predict a proxy of volatility.
VOLATILITY_PROXY_METHODS = ("arima", "sarima", "ets", "theta")
VOLATILITY_METHODS = (
    "adaptive", "ewma", "parkinson", "gk", "rs", "yang_zhang", "rolling_std", "realized_kernel", "har_rv",
    "garch", "egarch", "gjr_garch", "garch_t", "egarch_t", "gjr_garch_t", "figarch",
    *VOLATILITY_PROXY_METHODS, "ensemble",
)

MAX_FORECAST_HORIZON = 500
MAX_BACKTEST_STEPS = 200
MAX_BACKTEST_SPACING = 10_000
MAX_BACKTEST_ANCHORS = 200


def _validate_backtest_spacing(*, steps: int, spacing: int, horizon: int) -> None:
    """Reject overlapping rolling validation windows before work begins."""
    if steps > 1 and spacing < horizon:
        raise ValueError(
            "spacing must be greater than or equal to horizon when steps > 1 "
            f"(got spacing={spacing}, horizon={horizon}); try "
            f"spacing={horizon} or steps=1"
        )


def _normalize_backtest_anchors(value: Optional[List[str]]) -> Optional[List[str]]:
    """Validate explicit UTC anchors and return their canonical wire form."""
    if value is None:
        return None

    normalized: List[str] = []
    seen: set[str] = set()
    previous: Optional[datetime] = None
    for index, item in enumerate(value):
        text = str(item).strip()
        if not text:
            raise ValueError(
                f"anchors[{index}] must be a timezone-aware UTC ISO timestamp"
            )
        parse_text = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(parse_text)
        except ValueError as exc:
            raise ValueError(
                f"anchors[{index}] must be a timezone-aware UTC ISO timestamp"
            ) from exc
        offset = parsed.utcoffset() if parsed.tzinfo is not None else None
        if offset is None:
            raise ValueError(
                f"anchors[{index}] must include an explicit UTC timezone (Z or +00:00)"
            )
        if offset != timedelta(0):
            raise ValueError(
                f"anchors[{index}] must use UTC, not offset {offset}"
            )

        utc_value = parsed.astimezone(timezone.utc).replace(microsecond=0)
        canonical = utc_value.isoformat(timespec="seconds").replace("+00:00", "Z")
        if canonical in seen:
            raise ValueError(
                "anchors must be unique after normalization to UTC seconds"
            )
        if previous is not None and utc_value <= previous:
            raise ValueError("anchors must be strictly increasing in time")
        normalized.append(canonical)
        seen.add(canonical)
        previous = utc_value
    return normalized


def _normalize_methods_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return value


def forecast_ci_alpha(value: Any) -> Optional[float]:
    """Normalize the engine's point-only sentinels before invoking an adapter."""
    if value is None:
        return None
    alpha = finite_real(value)
    if alpha is None or not 0.0 <= alpha <= 0.5:
        raise ValueError("ci_alpha must be a finite number between 0 and 0.5.")
    return alpha or None


class _PublicForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator(
        "horizon", "lookback", "steps", "spacing", "fast_period", "slow_period",
        "rsi_length", "max_hold_bars", "population", "generations", "n_trials",
        "n_jobs", "seed", "top_n", "top_k", "n_sims", "bins",
        mode="before", check_fields=False,
    )
    @classmethod
    def _exact_count(cls, value: Any) -> int | None:
        return None if value is None else exact_integer(value)

    @field_validator(
        "slippage_bps", "spread_bps", "commission_bps_per_side", "cost_bps",
        "trade_threshold", "oversold", "overbought", "max_search_time_seconds",
        "timeout", "crossover_rate", "mutation_rate", "min_ev", "min_edge", "min_kelly",
        mode="before", check_fields=False,
    )
    @classmethod
    def _finite_control(cls, value: Any) -> float | None:
        if value is None:
            return None
        number = finite_real(value)
        if number is None:
            raise ValueError("Expected a finite real number.")
        return number

    @field_validator("ci_alpha", mode="before", check_fields=False)
    @classmethod
    def _validate_ci_alpha(cls, value: Any) -> float:
        alpha = finite_real(value)
        if alpha is None:
            raise ValueError("ci_alpha must be a finite number.")
        return alpha

    @field_validator("symbol", mode="before", check_fields=False)
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return normalize_required_symbol(value)

    @model_validator(mode="after")
    def _validate_historical_bounds(self) -> "_PublicForecastRequest":
        issue = validate_historical_range(
            getattr(self, "start", None), getattr(self, "end", None)
        )
        if issue is not None:
            raise ValueError(str(issue.get("error") or "Invalid historical range."))
        validate_as_of_time_window(
            getattr(self, "as_of", None),
            getattr(self, "start", None),
            getattr(self, "end", None),
        )
        dimred = getattr(self, "dimred", None)
        if (
            isinstance(dimred, DimensionalityReductionSpec)
            and dimred.method.strip().lower() == "tsne"
        ):
            raise ValueError(
                "dimred method 'tsne' is not supported for forecasting because "
                "t-SNE cannot transform out-of-sample prediction rows; use pca, "
                "svd, umap, or selectkbest"
            )
        return self

    @property
    def dimred_method(self) -> Optional[str]:
        dimred = getattr(self, "dimred", None)
        return dimred.method if isinstance(dimred, DimensionalityReductionSpec) else None

    @property
    def dimred_params(self) -> Optional[Dict[str, Any]]:
        dimred = getattr(self, "dimred", None)
        return dict(dimred.params) if isinstance(dimred, DimensionalityReductionSpec) else None


class SinglePriceBarrierSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["single_price"] = "single_price"
    level: float = Field(gt=0.0, description="Positive absolute barrier price.")


def _normalize_forecast_barrier_spec(value: Any) -> Any:
    # Transport adapters may validate a flattened barrier argument before they
    # construct the enclosing request model. Keep this normalizer idempotent so
    # those already-valid model instances survive the second validation pass.
    if isinstance(value, (SinglePriceBarrierSpec, BarrierPairSpec)):
        return value
    if isinstance(value, bool):
        raise ValueError(
            "barrier must be an object with kind='single_price' or kind='tp_sl'"
        )
    if isinstance(value, (int, float)):
        return {"kind": "single_price", "level": float(value)}
    if isinstance(value, str):
        text = value.strip()
        if text in {"tp_sl", "single_price"}:
            raise ValueError(
                "barrier must be a JSON object, not a kind name. Example: "
                '\'{"kind":"tp_sl","unit":"pct","take_profit":0.2,"stop_loss":0.2}\''
            )
        try:
            return {"kind": "single_price", "level": float(text)}
        except ValueError:
            pass
    if not isinstance(value, dict):
        raise ValueError(
            "barrier must be an object with kind='single_price' or kind='tp_sl'. "
            "Example: "
            '\'{"kind":"tp_sl","unit":"pct","take_profit":0.2,"stop_loss":0.2}\''
        )
    out = dict(value)
    if "level" not in out:
        for alias in ("price", "barrier"):
            if alias in out:
                out["level"] = out.pop(alias)
                break
    if out.get("kind") in (None, ""):
        if "level" in out:
            out["kind"] = "single_price"
        elif any(key in out for key in ("unit", "take_profit", "stop_loss")):
            out["kind"] = "tp_sl"
        else:
            raise ValueError(
                "barrier.kind is required; allowed kinds are single_price and tp_sl. "
                "Example: "
                '{"kind":"tp_sl","unit":"pct","take_profit":0.2,"stop_loss":0.2}'
            )
    return out


ForecastBarrierSpec = Annotated[
    Union[SinglePriceBarrierSpec, BarrierPairSpec],
    BeforeValidator(_normalize_forecast_barrier_spec),
    Field(discriminator="kind"),
]


class ForecastGenerateRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    library: Optional[ForecastLibraryLiteral] = Field(
        None,
        description=(
            "Method library. Omit to resolve aliases such as sf_theta across "
            "libraries; an explicit library rejects methods that do not belong "
            "to it."
        ),
    )
    method: str = "theta"
    horizon: int = Field(
        12,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description=(
            "Number of target bar closes to forecast, counted from the open of "
            "the current forming bar unless as_of or a historical range is set. "
            "With closed-bar inputs, the first target is the currently forming "
            "bar when one is open; each row's bar_state identifies forming "
            "versus future targets."
        ),
    )
    lookback: Optional[int] = Field(None, ge=1)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    ci_alpha: float = Field(
        0.0,
        ge=0.0,
        le=0.5,
        description=(
            "Interval tail probability; confidence is 1 - ci_alpha. Defaults "
            "to 0 (point forecast); pass 0.05 to request a 95% interval from "
            "methods that support native intervals."
        ),
    )
    quantity: Literal["price", "return", "volatility"] = Field(
        "price",
        description="Forecast target: price levels, per-bar log returns, or volatility.",
    )
    proxy: Optional[Literal["squared_return", "abs_return", "log_r2"]] = None
    denoise: DenoiseSpecInput = None
    features: Optional[Dict[str, Any]] = None
    dimred: Optional[DimensionalityReductionSpec] = None
    target_spec: Optional[Dict[str, Any]] = None
    async_mode: bool = Field(
        False,
        description=(
            "When True, trainable methods submit a background training task and "
            "return a task_id. Non-trainable inference methods reject this flag."
        ),
    )
    model_id: Optional[str] = Field(
        None,
        description=(
            "Canonical trained model ID (method/data_scope/params_hash) returned by "
            "forecast_train or forecast_models_list. Skips training when found."
        ),
    )
    model_cache: Literal["reuse", "ephemeral", "require_existing"] = Field(
        "reuse",
        description=(
            "Trainable-model cache policy. reuse loads a compatible artifact or "
            "trains and persists one; ephemeral always trains without reading or "
            "writing the model store; require_existing fails instead of training "
            "when no compatible artifact exists."
        ),
    )
    detail: DetailLiteral = "compact"

    @field_validator("target_spec")
    @classmethod
    def _validate_target_spec(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if value is None:
            return None
        from .target_builder import validate_target_spec

        return validate_target_spec(value)

    @model_validator(mode="before")
    @classmethod
    def _normalize_request_identity(cls, values: Any) -> Any:
        values = reject_removed_field(
            values,
            field_name="target",
            replacement="quantity",
        )
        if not isinstance(values, dict):
            return values
        out = dict(values)
        model_id = str(out.get("model_id") or "").strip()
        if not model_id:
            return out
        parts = model_id.split("/")
        if len(parts) != 3 or not all(parts):
            return out
        stored_method = parts[0]
        # The stored artifact is authoritative. This also maps library selector
        # names such as AutoARIMA back to their registered trainable wrapper.
        out["method"] = stored_method
        return out

    @model_validator(mode="after")
    def _validate_time_window(self) -> "ForecastGenerateRequest":
        if self.model_cache == "ephemeral" and self.model_id is not None:
            raise ValueError("model_id cannot be used with model_cache='ephemeral'")
        if self.model_cache != "reuse" and self.async_mode:
            raise ValueError(
                "async_mode requires model_cache='reuse' because background "
                "training persists its artifact"
            )
        return self

    @property
    def effective_ci_alpha(self) -> Optional[float]:
        return None if self.ci_alpha == 0.0 else float(self.ci_alpha)


class _RollingWindowForecastRequest(_PublicForecastRequest):
    steps: int
    spacing: int
    horizon: int

    @model_validator(mode="after")
    def _validate_rolling_spacing(self) -> "_RollingWindowForecastRequest":
        if getattr(self, "anchors", None) is None:
            _validate_backtest_spacing(
                steps=int(self.steps),
                spacing=int(self.spacing),
                horizon=int(self.horizon),
            )
        return self


class ForecastBacktestRequest(_RollingWindowForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(
        12,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description=(
            "Bars forecast after each backtest anchor. In rolling mode, spacing "
            "must be at least this value when steps > 1."
        ),
    )
    steps: int = Field(
        5,
        ge=1,
        le=MAX_BACKTEST_STEPS,
        description=(
            "Number of rolling-origin backtest anchors when anchors is omitted; "
            "when greater than 1, spacing must be at least horizon."
        ),
    )
    spacing: int = Field(
        20,
        ge=1,
        le=MAX_BACKTEST_SPACING,
        description=(
            "Spacing in bars between rolling anchors when anchors is omitted; "
            "must be greater than or equal to horizon when steps > 1."
        ),
    )
    anchors: Optional[List[str]] = Field(
        None,
        min_length=1,
        max_length=MAX_BACKTEST_ANCHORS,
        description=(
            "Optional explicit backtest anchors (1-200), supplied in strictly "
            "increasing order as timezone-aware UTC ISO timestamps. Values are "
            "normalized to second-precision ...Z form. When provided, steps and "
            "spacing are rolling-mode settings and do not select or alter anchors."
        ),
    )
    start: Optional[str] = None
    end: Optional[str] = None
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Requested-timeframe training bars available at each anchor. When "
            "omitted, each origin trains on all available history up to that "
            "anchor (expanding window). When set, validation uses a fixed "
            "rolling window matching forecast_generate lookback. Specialized "
            "volatility methods may define another fit window: HAR-RV rejects "
            "lookback and uses params.days plus params.rv_timeframe instead."
        ),
    )
    methods: Optional[List[str]] = Field(
        None,
        description=(
            "Forecast methods to compare. When omitted, price/return backtests use "
            "the bounded baseline set [naive, drift, theta], while volatility "
            "backtests use [ewma, parkinson]. Pass larger, neural, or foundation "
            "method sweeps explicitly; they may run many fits, initialize large "
            "models, or download model assets."
        ),
    )
    params_per_method: Optional[Dict[str, Any]] = None
    quantity: Literal["price", "return", "volatility"] = "price"
    denoise: DenoiseSpecInput = None
    params: Optional[Dict[str, Any]] = None
    features: Optional[Dict[str, Any]] = None
    dimred: Optional[DimensionalityReductionSpec] = None
    slippage_bps: FiniteFloat = Field(0.0, ge=0.0)
    spread_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit round-trip spread in basis points deducted from every "
            "simulated trade. Omit to leave spread unmodeled."
        ),
    )
    commission_bps_per_side: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit commission in basis points per side, deducted twice per "
            "simulated round-trip. Omit to leave commission unmodeled."
        ),
    )
    trade_threshold: float = Field(0.0, ge=0.0)
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _normalize_methods_field(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        out = dict(values)
        # Singular `method` is not accepted; use plural `methods` only.
        reject_removed_field(out, field_name="method", replacement="methods")
        if "methods" in out:
            out["methods"] = _normalize_methods_value(out["methods"])
        return out

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_target(cls, values: Any) -> Any:
        return reject_removed_field(values, field_name="target", replacement="quantity")

    @field_validator("anchors")
    @classmethod
    def _normalize_explicit_anchors(
        cls, value: Optional[List[str]]
    ) -> Optional[List[str]]:
        return _normalize_backtest_anchors(value)


class StrategyBacktestRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    strategy: Literal["sma_cross", "ema_cross", "rsi_reversion"] = "sma_cross"
    lookback: int = Field(
        500,
        ge=5,
        description=(
            "Historical evaluation bars. Annualized metrics require at least 30 "
            "simulated trades; increase lookback when sample_status is insufficient_trades."
        ),
    )
    start: Optional[str] = None
    end: Optional[str] = None
    detail: DetailLiteral = "compact"
    position_mode: Literal["long_only", "long_short"] = "long_short"
    fast_period: int = Field(10, ge=1)
    slow_period: int = Field(30, ge=2)
    rsi_length: int = Field(14, ge=1)
    oversold: float = Field(30.0, gt=0.0, lt=100.0)
    overbought: float = Field(70.0, gt=0.0, lt=100.0)
    max_hold_bars: Optional[int] = Field(None, ge=1)
    cost_model: Literal["auto", "historical_bar_spread", "fixed"] = Field(
        "auto",
        description=(
            "Transaction-cost spread source. auto uses complete historical bar "
            "spreads when coverage is full, otherwise a disclosed conservative "
            "fixed estimate from available spread stats or the current broker "
            "quote. historical_bar_spread fails closed unless coverage is "
            "complete. fixed requires an explicit spread_bps."
        ),
    )
    spread_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit round-trip spread assumption for the fixed model. Omit it "
            "when using auto or historical_bar_spread."
        ),
    )
    commission_bps_per_side: FiniteFloat = Field(
        0.0,
        ge=0.0,
        description=(
            "Commission in basis points per fill side, deducted twice per "
            "simulated round-trip. The default 0 means no commission."
        ),
    )
    slippage_bps: FiniteFloat = Field(1.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_strategy_thresholds(self) -> "StrategyBacktestRequest":
        if self.strategy in {"sma_cross", "ema_cross"} and self.fast_period >= self.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if self.oversold >= self.overbought:
            raise ValueError("oversold must be less than overbought")
        if self.cost_model in {"historical_bar_spread", "auto"} and self.spread_bps is not None:
            raise ValueError("--spread-bps is only valid with --cost-model fixed")
        if self.cost_model == "fixed" and self.spread_bps is None:
            raise ValueError("--spread-bps is required with --cost-model fixed")
        return self


class ForecastConformalIntervalsRequest(_RollingWindowForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    method: str = "theta"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Training bars per calibration anchor and for the final point forecast."
        ),
    )
    steps: int = Field(
        50,
        ge=1,
        le=MAX_BACKTEST_STEPS,
        description="Number of rolling-origin calibration anchors; default 50 for stabler interval quantiles.",
    )
    spacing: int = Field(20, ge=1, le=MAX_BACKTEST_SPACING, description="Bars between consecutive calibration anchors.")
    ci_alpha: float = Field(
        0.05,
        gt=0.0,
        le=0.5,
        description=(
            "Residual-quantile alpha (alpha = 1 - nominal coverage) for "
            "rolling-backtest absolute-error bands. Use 0.05 for 95% bands "
            "or 0.10 for 90% bands. This is not a true conformal coverage guarantee. "
            "forecast_generate defaults to point-only output unless its ci_alpha is set. "
            "Values below 0.05 or above 0.20 are warned; values above 0.5 are rejected."
        ),
    )
    denoise: DenoiseSpecInput = None
    params: Optional[Dict[str, Any]] = None
    detail: DetailLiteral = "compact"

class _ForecastTuneRequestBase(_RollingWindowForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    methods: List[str] = Field(
        default_factory=lambda: ["fourier_ols"],
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Bars forecast after each tuning backtest anchor.")
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Training bars available at each rolling-origin anchor. When set, "
            "tuning uses a fixed window matching forecast_generate lookback. "
            "When omitted, fits use expanding anchor history and the fetch planner "
            "reserves 400 pre-anchor context bars. That fetch context is not the "
            "method minimum (native theta/fourier_ols: 300 bars)."
        ),
    )
    steps: int = Field(5, ge=1, le=MAX_BACKTEST_STEPS, description="Number of rolling-origin backtest anchors per trial.")
    spacing: int = Field(
        20,
        ge=1,
        le=MAX_BACKTEST_SPACING,
        description=(
            "Bars between consecutive tuning backtest anchors. Must be at least "
            "horizon when steps is greater than 1."
        ),
    )
    quantity: Literal["price", "return", "volatility"] = "price"
    search_space: Optional[Dict[str, Any]] = None
    metric: TuningMetricLiteral = "avg_rmse"
    mode: TuningModeLiteral = Field(
        "auto",
        description="Objective direction. auto uses the standard direction for the selected metric.",
    )
    seed: int = Field(42, ge=0, le=4_294_967_295)
    slippage_bps: float = Field(
        0.0,
        ge=0.0,
        description="Execution slippage in basis points per side, deducted from every simulated trade.",
    )
    spread_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit round-trip spread in basis points. Required with "
            "commission_bps_per_side when optimizing a trading metric."
        ),
    )
    commission_bps_per_side: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit commission in basis points per side. Required with "
            "spread_bps when optimizing a trading metric. Pass 0 to model "
            "zero commission."
        ),
    )
    trade_threshold: float = Field(0.0, ge=0.0)
    denoise: DenoiseSpecInput = None
    features: Optional[Dict[str, Any]] = None
    dimred: Optional[DimensionalityReductionSpec] = None
    detail: DetailLiteral = "compact"

    @property
    def method(self) -> Optional[str]:
        return self.methods[0] if len(self.methods) == 1 else None

    @field_validator("methods")
    @classmethod
    def _unique_methods(cls, value: List[str]) -> List[str]:
        normalized = [str(item).strip() for item in value if str(item).strip()]
        if len(normalized) != len(set(normalized)):
            raise ValueError("methods must contain unique method names")
        return normalized

class ForecastTuneGeneticRequest(_ForecastTuneRequestBase):
    population: int = Field(
        12,
        ge=2,
        le=100,
        description=(
            "Population size per generation (minimum 2). Defaults evaluate "
            "about 12*10*5=600 rolling backtests."
        ),
    )
    generations: int = Field(
        10,
        ge=1,
        le=100,
        description=(
            "Generation count. Combined with population and steps, defaults "
            "evaluate about 600 rolling backtests."
        ),
    )
    crossover_rate: float = Field(0.6, ge=0.0, le=1.0)
    mutation_rate: float = Field(0.3, ge=0.0, le=1.0)
    max_search_time_seconds: Optional[float] = Field(
        None,
        gt=0.0,
        description=(
            "Optional wall-clock search limit in seconds. A deadline returns "
            "the best completed candidate with partial-search accounting."
        ),
    )


class ForecastTuneOptunaRequest(_ForecastTuneRequestBase):
    n_trials: int = Field(
        40,
        ge=1,
        description=(
            "Optuna trial count. Each trial runs steps rolling backtests; the "
            "defaults evaluate 40*5=200 rolling backtests."
        ),
    )
    timeout: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional wall-clock search limit in seconds.",
    )
    n_jobs: int = Field(1, ge=1)
    sampler: Literal["tpe", "random", "cmaes"] = "tpe"
    study_name: Optional[str] = None
    storage: Optional[str] = None


class ForecastBarrierBacktestRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    barrier: BarrierPairSpec = Field(description="TP/SL levels or distances replayed at each historical close.")
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = Field(
        "sl_first", description="Resolve both levels touched in one bar; neutral scores a separate tie."
    )
    method: Literal["mc_gbm", "mc_gbm_bb", "bootstrap", "garch", "hmm_mc", "heston", "jump_diffusion"] = "mc_gbm_bb"
    params: Dict[str, Any] = Field(default_factory=dict, description="Method-specific parameters only.")
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Outcome bars after each historical close.")
    lookback: int = Field(250, ge=10, le=100_000)
    steps: int = Field(50, ge=1, le=MAX_BACKTEST_STEPS)
    spacing: Optional[int] = Field(None, ge=1, le=MAX_BACKTEST_SPACING, description="Defaults to horizon.")
    n_sims: int = Field(1000, ge=1, le=100_000, description="Simulated paths at each forecast origin.")
    seed: int = Field(42, ge=0, le=4_294_967_295)
    bins: int = Field(10, ge=2, le=50, description="Equal-width probability bins per outcome.")
    cost_bps: FiniteFloat = Field(0, ge=0, description="Total assumed round-trip costs in basis points.")
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    detail: DetailLiteral = "compact"

    @model_validator(mode="after")
    def _validate_experiment(self) -> "ForecastBarrierBacktestRequest":
        _validate_backtest_spacing(steps=self.steps, spacing=self.spacing or self.horizon, horizon=self.horizon)
        unknown = self.params.keys() - BARRIER_METHOD_SIM_PARAM_KEYS[self.method]
        if unknown:
            raise ValueError(f"Unknown params for {self.method}: {sorted(unknown)}")
        if self.n_sims * self.horizon > 2_000_000 or self.steps * self.n_sims * self.horizon > 100_000_000:
            raise ValueError("Reduce n_sims, horizon or steps to fit the backtest simulation budget.")
        return self


class BarrierEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["hypothetical", "buy_limit", "sell_limit", "buy_stop", "sell_stop"] = "hypothetical"
    price: FiniteFloat = Field(gt=0)
    spread: FiniteFloat = Field(default=0, ge=0, description="Assumed bid/ask spread in price units.")
    expiry_bars: int = Field(0, ge=0, le=MAX_FORECAST_HORIZON)
    invalidation_price: Optional[FiniteFloat] = Field(None, gt=0)

    @model_validator(mode="after")
    def check_expiry(self) -> "BarrierEntry":
        if self.type == "hypothetical":
            if self.expiry_bars or self.invalidation_price is not None:
                raise ValueError("An assumed fill cannot have expiry or invalidation.")
        elif not self.expiry_bars:
            raise ValueError("Pending entries need a positive expiry_bars.")
        return self


class ForecastBarrierProbRequest(_PublicForecastRequest):
    model_config = {"populate_by_name": True, "extra": "forbid"}

    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    method: Optional[BarrierProbMethodLiteral] = None
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first"
    barrier: ForecastBarrierSpec
    entry: Optional[BarrierEntry] = Field(None, description="Assumed fill or pending order with price, spread and expiry_bars.")
    params: Optional[Dict[str, Any]] = Field(None, description=(
        "Simulation settings, e.g. seed, n_sims, calibration_windows, drift_mode (default shrunk), "
        "volatility_mode (default adaptive), bridge_mode (default adaptive, or independent, joint) or "
        "selection_mode=walk_forward for auto."
    ))
    denoise: DenoiseSpecInput = None
    mu: Optional[FiniteFloat] = Field(
        None,
        description=(
            "Annual log-return drift as a decimal fraction on the shared "
            "symbol/timeframe annualization basis."
        ),
    )
    sigma: Optional[FiniteFloat] = Field(
        None,
        gt=0.0,
        description=(
            "Annual return volatility as a decimal fraction on the shared "
            "symbol/timeframe annualization basis."
        ),
    )
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_mc_method(cls, values: Any) -> Any:
        return reject_removed_field(values, field_name="mc_method", replacement="method")

    @model_validator(mode="after")
    def _validate_barrier_kind(self) -> "ForecastBarrierProbRequest":
        if self.entry and isinstance(self.barrier, SinglePriceBarrierSpec):
            raise ValueError("entry requires a TP/SL pair.")
        requested = str(self.method or "").strip().lower() or None
        if requested in (None, "auto"):
            return self
        if requested == "closed_form" and not isinstance(self.barrier, SinglePriceBarrierSpec):
            raise ValueError("closed_form requires barrier.kind='single_price'")
        if requested != "closed_form" and not isinstance(self.barrier, BarrierPairSpec):
            raise ValueError("Monte Carlo methods require barrier.kind='tp_sl'")
        return self

    def barrier_kwargs(self) -> Dict[str, float]:
        if isinstance(self.barrier, BarrierPairSpec):
            return self.barrier.as_legacy_kwargs()
        return {}

    def _barrier_value(self, name: str) -> Optional[float]:
        return self.barrier_kwargs().get(name)

    @property
    def tp_abs(self) -> Optional[float]:
        return self._barrier_value("tp_abs")

    @property
    def sl_abs(self) -> Optional[float]:
        return self._barrier_value("sl_abs")

    @property
    def tp_pct(self) -> Optional[float]:
        return self._barrier_value("tp_pct")

    @property
    def sl_pct(self) -> Optional[float]:
        return self._barrier_value("sl_pct")

    @property
    def tp_ticks(self) -> Optional[float]:
        return self._barrier_value("tp_ticks")

    @property
    def sl_ticks(self) -> Optional[float]:
        return self._barrier_value("sl_ticks")

    @property
    def tp_pips(self) -> Optional[float]:
        return self._barrier_value("tp_pips")

    @property
    def sl_pips(self) -> Optional[float]:
        return self._barrier_value("sl_pips")

    @property
    def barrier_level(self) -> float:
        return float(self.barrier.level) if isinstance(self.barrier, SinglePriceBarrierSpec) else 0.0

    @field_validator("direction", mode="before")
    @classmethod
    def _normalize_direction(cls, value: Optional[str]) -> Optional[str]:
        return normalize_trade_direction_alias(value)


class ForecastOptimizeHintsRequest(_RollingWindowForecastRequest):
    symbol: str
    timeframes: List[TimeframeLiteral] = Field(
        default_factory=lambda: ["H1", "H4", "D1", "W1"],
        min_length=1,
        description=(
            "One or more MT5 timeframes to evaluate. The default searches H1, "
            "H4, D1, and W1; pass one timeframe for a cheaper exploratory run."
        ),
        json_schema_extra={"uniqueItems": True},
    )
    methods: Optional[List[str]] = None
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Bars forecast after each optimization backtest anchor.")
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Training bars available at each rolling-origin anchor. When set, "
            "the search uses a fixed window matching forecast_generate lookback. "
            "When omitted, fits use expanding anchor history and the fetch planner "
            "reserves 400 pre-anchor context bars. That fetch context is not the "
            "method minimum (native theta/fourier_ols: 300 bars)."
        ),
    )
    steps: int = Field(5, ge=1, le=MAX_BACKTEST_STEPS, description="Number of rolling-origin backtest anchors per candidate.")
    spacing: int = Field(
        20,
        ge=1,
        le=MAX_BACKTEST_SPACING,
        description=(
            "Bars between consecutive optimization backtest anchors. Must be at "
            "least horizon when steps is greater than 1."
        ),
    )
    population: int = Field(
        8,
        ge=2,
        le=100,
        description=(
            "Population size (minimum 2). With the default generations and "
            "steps, the search evaluates about 190 rolling backtests."
        ),
    )
    generations: int = Field(
        5,
        ge=1,
        le=100,
        description="Generation count; work grows with population*generations*steps.",
    )
    crossover_rate: float = Field(0.6, ge=0.0, le=1.0)
    mutation_rate: float = Field(0.3, ge=0.0, le=1.0)
    fitness_metric: str = Field(
        "avg_rmse",
        description=(
            "Optimization objective. Composite trading fitness requires at least "
            "30 backtest anchors (--steps 30) so each candidate can produce a "
            "comparable trade sample. Use avg_rmse or another accuracy metric "
            "for cheaper five-step searches."
        ),
    )
    fitness_weights: Optional[FitnessWeights] = Field(
        None, description=(
            "Nonnegative composite weights: sharpe_ratio, win_rate, inverse_max_drawdown, "
            "avg_return, avg_rmse (inverse error). At least one must be positive."
        ),
    )
    slippage_bps: float = Field(
        0.0,
        ge=0.0,
        description="Execution slippage in basis points per side, deducted from every simulated trade.",
    )
    spread_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit round-trip spread in basis points. Required with "
            "commission_bps_per_side when optimizing a trading metric."
        ),
    )
    commission_bps_per_side: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit commission in basis points per side. Required with "
            "spread_bps when optimizing a trading metric. Pass 0 to model "
            "zero commission."
        ),
    )
    trade_threshold: float = Field(0.0, ge=0.0)
    seed: int = Field(42, ge=0, le=4_294_967_295)
    max_search_time_seconds: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional wall-clock search limit in seconds.",
    )
    denoise: DenoiseSpecInput = None
    features: Optional[Dict[str, Any]] = None
    top_n: int = Field(5, ge=1, le=20)
    dimred: Optional[DimensionalityReductionSpec] = None
    detail: DetailLiteral = "compact"

    @property
    def timeframe(self) -> Optional[TimeframeLiteral]:
        return self.timeframes[0] if len(self.timeframes) == 1 else None

    @model_validator(mode="after")
    def _validate_composite_weights(self) -> "ForecastOptimizeHintsRequest":
        if self.fitness_weights is not None and self.fitness_metric.strip().lower() != "composite":
            raise ValueError("fitness_weights require fitness_metric='composite'")
        return self

    @field_validator("timeframes")
    @classmethod
    def _unique_timeframes(cls, value: List[TimeframeLiteral]) -> List[TimeframeLiteral]:
        if len(value) != len(set(value)):
            raise ValueError("timeframes must contain unique values")
        return value

class ForecastBarrierOptimizeRequest(_PublicForecastRequest):
    model_config = {"populate_by_name": True, "extra": "forbid"}

    symbol: str
    entry: Optional[BarrierEntry] = Field(None, description="Assumed fill or pending order with price, spread and expiry_bars.")
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    method: Literal[
        "auto", "bootstrap", "garch", "heston", "hmm_mc", "jump_diffusion",
        "mc_gbm", "mc_gbm_bb", "ensemble"
    ] = "mc_gbm_bb"
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first"
    mode: Literal["pct", "ticks", "pips"] = "pct"
    params: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Optimizer extras as JSON or k=v. Grid bounds: tp_min, tp_max, sl_min, "
            "sl_max (percent points when mode=pct, ticks when mode=ticks, pips "
            "when mode=pips), plus tp_steps and sl_steps. Without bounds, the "
            "default grid scales to the symbol's volatility over the horizon. "
            "Fixed/ratio grids default to 0.25/1.5/0.25/2.5 percent, converted "
            "in tick/pips mode. ticks is the broker trade tick/point, not FX pips. "
            "Example: tp_min=20 tp_max=80 sl_min=20 sl_max=80."
        ),
    )
    denoise: DenoiseSpecInput = None
    objective: Literal[
        "robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev",
        "edge", "prob_tp_first", "prob_resolve", "kelly", "kelly_cond", "ev",
        "ev_cond", "ev_per_bar", "profit_factor", "min_loss_prob", "utility"
    ] = "ev"
    top_k: Optional[int] = Field(None, ge=1)
    candidate_filter: Literal["all", "viable"] = "viable"
    min_ev: Optional[FiniteFloat] = None
    min_edge: Optional[FiniteFloat] = None
    min_kelly: Optional[FiniteFloat] = None
    grid_style: Literal["auto", "fixed", "volatility", "ratio", "preset"] = Field(
        "auto",
        description=(
            "How TP/SL candidates are generated. auto uses fixed when params set "
            "tp/sl bounds and volatility otherwise."
        ),
    )
    preset: Optional[str] = None
    search_profile: Literal["fast", "medium", "long", "robust"] = Field(
        "medium", description="Search intensity: fast, medium, long, or robust for scenario ranking and holdouts."
    )
    spread_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Round-trip spread in basis points deducted from every simulated "
            "barrier trade. Prefer this over params.spread_bps. Omit to leave "
            "spread unmodeled unless a live bid/ask quote is available."
        ),
    )
    slippage_bps: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Execution slippage in basis points per side, deducted from every "
            "simulated barrier trade. Prefer this over params.slippage_bps. "
            "Pass 0 to model zero slippage."
        ),
    )
    commission_bps_per_side: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Commission in basis points per side, deducted twice per simulated "
            "round-trip. Prefer this over params.commission_bps. Pass 0 to "
            "model zero commission."
        ),
    )
    detail: DetailLiteral = "compact"

    @property
    def viable_only(self) -> bool:
        return self.candidate_filter != "all"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_output(cls, values: Any) -> Any:
        values = reject_removed_field(values, field_name="output", replacement="detail")
        values = reject_removed_field(values, field_name="output_mode", replacement="detail")
        values = reject_removed_field(values, field_name="format", replacement="json")
        if isinstance(values, dict) and values.get("preset") not in (None, ""):
            if "grid_style" not in values:
                values = dict(values)
                values["grid_style"] = "preset"
        return values

    @field_validator("direction", mode="before")
    @classmethod
    def _normalize_direction(cls, value: Optional[str]) -> Optional[str]:
        return normalize_trade_direction_alias(value)

    @model_validator(mode="after")
    def _validate_time_window(self) -> "ForecastBarrierOptimizeRequest":
        if self.grid_style == "preset" and not str(self.preset or "").strip():
            raise ValueError(
                "preset is required when grid_style='preset'; use one of: "
                "intraday, position, scalp, swing"
            )
        if self.grid_style != "preset" and self.preset is not None:
            raise ValueError(
                "preset is only valid when grid_style='preset'; either remove "
                "preset or set grid_style='preset'"
            )
        return self


def volatility_lookback(lookback: Any, nested: Any) -> int | None:
    """Resolve the shared history window before either value can be truncated."""
    try:
        outer = exact_integer(lookback) if lookback is not None else None
        inner = exact_integer(nested) if nested is not None else None
    except ValueError as exc:
        raise ValueError("Volatility lookback must be a positive integer.") from exc
    if outer is not None and inner is not None and outer != inner:
        raise ValueError(
            f"Conflicting volatility lookbacks: top-level lookback={lookback} and "
            f"params.lookback={nested}. Use one value or make them equal."
        )
    count = outer if outer is not None else inner
    if count is not None and count < 1:
        raise ValueError("Volatility lookback must be a positive integer.")
    return count


class ForecastVolatilityEstimateRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    method: str = Field(
        "adaptive",
        description=(
            "Volatility method. The default, adaptive, suits most uses and leaves "
            "nothing to tune. Others include har_rv, garch, ewma, yang_zhang, arima "
            "and ensemble. Use forecast_list_methods with detail=standard and "
            "search_term to see them all."
        ),
    )
    proxy: Optional[VolatilityProxyLiteral] = Field(
        None,
        description=(
            "What the general methods (arima, sarima, ets, theta) predict: "
            "abs_return (default), squared_return or log_r2. Omit for direct "
            "estimators such as adaptive, har_rv, and garch."
        ),
    )
    params: Optional[Dict[str, Any]] = None
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Closed bars to use. By default at least 2,000, and at least four "
            "weeks. Conflicts with params.lookback when the two values disagree. "
            "HAR-RV rejects lookback; use params.days and optionally "
            "params.rv_timeframe for its intraday fit window."
        ),
    )
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    denoise: DenoiseSpecInput = None
    detail: DetailLiteral = "compact"

    @model_validator(mode="after")
    def _validate_time_window(self) -> "ForecastVolatilityEstimateRequest":
        nested = (
            None if not isinstance(self.params, dict) else self.params.get("lookback")
        )
        volatility_lookback(self.lookback, nested)
        return self
