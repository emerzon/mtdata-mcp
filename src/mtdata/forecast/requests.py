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

from ..shared.constants import (
    DEFAULT_FAST_PERIOD,
    DEFAULT_FORECAST_METHOD,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_SLOW_PERIOD,
    DEFAULT_TARGET_METHOD,
    DEFAULT_VOLATILITY_METHOD,
    MAX_HISTORY_BARS,
)
from ..shared.schema import (
    BarrierPairSpec,
    CommissionBps,
    DenoiseSpecInput,
    DetailLiteral,
    DimensionalityReductionSpec,
    DimredInput,
    FeaturesInput,
    ForecastLibraryLiteral,
    IncludeFinancing,
    SlippageBps,
    SpreadBps,
    TimeframeLiteral,
    normalize_required_symbol,
    reject_removed_cost_model,
    reject_removed_field,
    several,
    validate_as_of_time_window,
)
from ..utils.barriers import (
    normalize_trade_direction_alias,
)
from ..utils.coercion import exact_integer, finite_real
from ..utils.utils import validate_historical_range
from .barrier_constants import (
    BARRIER_METHOD_SIM_PARAM_KEYS,
    EXACT_METHOD,
    BarrierProbMethodLiteral,
)

VOLATILITY_PROXY_VALUES = ("squared_return", "abs_return", "log_r2")
VolatilityProxyLiteral = Literal["squared_return", "abs_return", "log_r2"]
ModelCacheLiteral = Literal["use_existing", "reuse", "ephemeral", "require_existing"]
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


def validate_backtest_spacing(*, steps: Optional[int], spacing: Optional[int], horizon: int) -> None:
    """Reject test points whose forecasts would overlap. None stands for an automatic value."""
    if steps != 1 and spacing is not None and spacing < horizon:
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
    if isinstance(value, str) and not value.lstrip().startswith("["):  # That is a list as JSON text.
        return value.replace(",", " ").split()
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return value


_MethodNames = Optional[several(str, fewest=None)]
DEFAULT_CI_ALPHA = 0.1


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
        "seed", "top_n", "top_k", "n_sims", "bins",
        mode="before", check_fields=False,
    )
    @classmethod
    def _exact_count(cls, value: Any) -> int | None:
        return None if value is None else exact_integer(value)

    @field_validator(
        "slippage_bps", "spread_bps", "commission_bps_per_side",
        "trade_threshold", "oversold", "overbought", "max_search_time_seconds",
        "crossover_rate", "mutation_rate", "min_ev", "min_edge", "min_kelly",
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
    def _validate_ci_alpha(cls, value: Any) -> Optional[float]:
        if value is None:
            return None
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
        if getattr(self, "dimred", None) is not None and not self.features:
            raise ValueError("dimred reduces features, and there are none. Add features, or leave dimred out.")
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
    method: Optional[str] = Field(
        None,
        description=(
            f"Forecast method, such as theta. The default, {DEFAULT_FORECAST_METHOD}, combines several. For volume and "
            f"other targets of target_spec it is {DEFAULT_TARGET_METHOD}, and for volatility {DEFAULT_VOLATILITY_METHOD}. "
            "forecast_list_methods names all, and forecast_backtest_run shows which one did better than the last price."
        ),
    )
    horizon: int = Field(
        12,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description=(
            "Bars to forecast. The first is the rest of the running bar, unless as_of or a historical range is set."
        ),
    )
    lookback: Optional[int] = Field(None, ge=1, le=MAX_HISTORY_BARS)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    ci_alpha: Optional[Annotated[float, Field(ge=0.0, le=0.5)]] = Field(
        None,
        description=(
            "Chance that a price ends outside the range: 0.1, the default, gives a 90% range, "
            "and 0 turns it off. A custom target gets a range only if you set this."
        ),
    )
    quantity: Literal["price", "return", "volatility"] = Field(
        "price",
        description="Forecast target: price levels, per-bar log returns, or volatility.",
    )
    proxy: Optional[Literal["squared_return", "abs_return", "log_r2"]] = None
    denoise: DenoiseSpecInput = None
    features: FeaturesInput = None
    dimred: DimredInput = None
    target_spec: Optional[Dict[str, Any]] = None
    async_mode: bool = Field(
        False,
        description=(
            "Train the model in the background and return a task_id at once. forecast_task_wait then returns "
            "the forecast. Only for methods that train a model, and not in one-shot commands."
        ),
    )
    model_id: Optional[str] = Field(
        None,
        description=(
            "Canonical trained model ID (method/data_scope/params_hash) returned by "
            "forecast_train or forecast_models_list. Skips training when found."
        ),
    )
    model_cache: ModelCacheLiteral = Field(
        "use_existing",
        description=(
            "Stored models: use_existing takes a fitting one or trains for this forecast only, reuse also stores what "
            "it trains, ephemeral ignores the store, and require_existing never trains."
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
        # The ID names the method. If that is a whole library, the request says which of its models.
        library = str(out.get("library") or str(out.get("method") or "").partition(":")[0])
        if library.strip().lower() != parts[0]:
            out["method"] = parts[0]
        return out

    @model_validator(mode="after")
    def _validate_time_window(self) -> "ForecastGenerateRequest":
        if self.model_cache == "ephemeral" and self.model_id is not None:
            raise ValueError("model_id cannot be used with model_cache='ephemeral'")
        if self.async_mode and self.model_cache not in ("use_existing", "reuse"):
            raise ValueError(
                "async_mode stores the model that it trains, so model_cache must be use_existing or reuse"
            )
        return self

    @model_validator(mode="after")
    def _refuse_what_has_no_effect(self) -> "ForecastGenerateRequest":
        """Volatility has methods of its own. Clients that repeat the defaults of other settings may do so."""
        if self.quantity != "volatility":
            if self.proxy is not None:
                raise ValueError("proxy says how to measure volatility and needs quantity=volatility. Leave it out")
            return self
        useless = [name for name in ("target_spec", "features", "async_mode", "model_id") if getattr(self, name)]
        if self.model_cache != "use_existing":
            useless.append("model_cache")
        if useless:
            other_series = ". To forecast another series, such as the volume, use quantity=price with target_spec"
            raise ValueError(
                "quantity=volatility forecasts how much the price will move. It learns from prices alone and stores no "
                f"model, so leave out {', '.join(useless)}{other_series if 'target_spec' in useless else ''}"
            )
        return self

    @property
    def default_method(self) -> str:
        """The method if none is given."""
        if self.quantity == "volatility":
            return DEFAULT_VOLATILITY_METHOD
        return DEFAULT_TARGET_METHOD if self.target_spec else DEFAULT_FORECAST_METHOD

    @property
    def effective_ci_alpha(self) -> Optional[float]:
        """The range to ask the engine for. Not every method has one for custom targets."""
        if self.ci_alpha is None:
            return None if self.target_spec or self.quantity == "volatility" else DEFAULT_CI_ALPHA
        return float(self.ci_alpha) or None


class _RollingWindowForecastRequest(_PublicForecastRequest):
    steps: Optional[int]
    spacing: Optional[int]
    horizon: int

    @model_validator(mode="after")
    def _validate_rolling_spacing(self) -> "_RollingWindowForecastRequest":
        if getattr(self, "anchors", None) is None:
            validate_backtest_spacing(steps=self.steps, spacing=self.spacing, horizon=self.horizon)
        return self


class ForecastBacktestRequest(_RollingWindowForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Bars that each forecast covers.")
    steps: Optional[Annotated[int, Field(ge=1, le=MAX_BACKTEST_STEPS)]] = Field(
        None,
        description=(
            "Number of past points in time to forecast from. Omit it for 50, or 10 if a method is "
            "slow. Results from fewer than 50 are mostly luck."
        ),
    )
    spacing: Optional[Annotated[int, Field(ge=1, le=MAX_BACKTEST_SPACING)]] = Field(
        None,
        description=(
            "Bars from one test point to the next, at least horizon. Omit it for a few more than that, so that the "
            "tests cover all hours of the day (13 for 12 hourly bars), or to spread them over the period after start."
        ),
    )
    anchors: Optional[several(str)] = Field(
        None,
        max_length=MAX_BACKTEST_ANCHORS,
        description=(
            "Exact test points (1-200) in place of steps, spacing and start, oldest first: the UTC "
            "opening time of the last bar that each forecast may see, such as 2026-03-02T10:00:00Z."
        ),
    )
    start: Optional[str] = Field(
        None,
        description="First bar to forecast (UTC). The history that the methods learn from lies before it.",
    )
    end: Optional[str] = Field(None, description="End of the test period (UTC).")
    lookback: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_HISTORY_BARS,
        description=(
            "Bars that each forecast learns from. Omit it for the history that a live forecast with "
            "the method would use. HAR-RV takes params.days instead."
        ),
    )
    methods: _MethodNames = Field(
        None,
        description=(
            "Methods to compare. Omit it for ensemble, theta and ses (price), ensemble and theta (return), or "
            "adaptive and ewma (volatility). The simplest forecast is always tested as benchmark."
        ),
    )
    params_per_method: Optional[Dict[str, Dict[str, Any]]] = Field(
        None,
        description=(
            'Settings of single methods as {method: {name: value}}, such as {"ses": {"alpha": 0.5}}. '
            "They replace the same settings in params."
        ),
    )
    quantity: Literal["price", "return", "volatility"] = "price"
    denoise: DenoiseSpecInput = None
    params: Optional[Dict[str, Any]] = Field(
        None, description="Settings that every tested method knows, by name, such as {\"seasonality\":24}."
    )
    features: FeaturesInput = None
    dimred: DimredInput = None
    spread_bps: SpreadBps = None
    slippage_bps: SlippageBps = DEFAULT_SLIPPAGE_BPS
    commission_bps_per_side: CommissionBps = None
    include_financing: IncludeFinancing = True
    trade_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Trade only if the forecast expects a move larger than this fraction (0.001 = 0.1%). Omit it for the average "
            "cost of a trade in the test, which smaller moves cannot pay. 0 trades every forecast."
        ),
    )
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
        2_000,
        ge=5,
        le=MAX_HISTORY_BARS,
        description=(
            "Complete bars to trade on, ending now or at end. Bars that only start the "
            "indicators are added on top. Ignored when start is given."
        ),
    )
    start: Optional[str] = Field(
        None, description="First bar to trade on (UTC). Without end, the test runs to the latest complete bar."
    )
    end: Optional[str] = Field(None, description="End of the test period (UTC).")
    detail: DetailLiteral = "compact"
    position_mode: Literal["long_only", "long_short"] = "long_short"
    fast_period: int = Field(DEFAULT_FAST_PERIOD, ge=1)
    slow_period: int = Field(DEFAULT_SLOW_PERIOD, ge=2)
    rsi_length: int = Field(14, ge=1)
    oversold: float = Field(30.0, gt=0.0, lt=100.0)
    overbought: float = Field(70.0, gt=0.0, lt=100.0)
    max_hold_bars: Optional[int] = Field(None, ge=1)
    spread_bps: SpreadBps = None
    slippage_bps: SlippageBps = DEFAULT_SLIPPAGE_BPS
    commission_bps_per_side: CommissionBps = None
    include_financing: IncludeFinancing = True

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_cost_model(cls, values: Any) -> Any:
        return reject_removed_cost_model(values)

    @model_validator(mode="after")
    def _validate_strategy_thresholds(self) -> "StrategyBacktestRequest":
        if self.strategy in {"sma_cross", "ema_cross"} and self.fast_period >= self.slow_period:
            raise ValueError(f"fast_period must be less than slow_period, got {self.fast_period} and {self.slow_period}")
        if self.oversold >= self.overbought:
            raise ValueError("oversold must be less than overbought")
        return self


class ForecastConformalIntervalsRequest(_RollingWindowForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    method: str = DEFAULT_FORECAST_METHOD
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    as_of: Optional[str] = None
    start: Optional[str] = Field(
        None,
        description=(
            "First bar of the past forecasts (UTC). The history that they learn from lies before it, and that of the "
            "new forecast before its end."
        ),
    )
    end: Optional[str] = Field(
        None, description="End of the past forecasts, and where the new one starts (UTC). Omit it for now.",
    )
    lookback: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_HISTORY_BARS,
        description=(
            "Historical bars that each forecast learns from. By default 1,000 bars, 4,000 for pretrained models, five "
            "years of weekly bars, or 100 to 300 monthly ones."
        ),
    )
    steps: Optional[Annotated[int, Field(ge=1, le=MAX_BACKTEST_STEPS)]] = Field(
        None,
        description=(
            "Past forecasts to test the range with. Omit it for 200 with a fast method and 50 with others, or as many as "
            "fit into the history. With fewer than 20, the range is not corrected."
        ),
    )
    spacing: Optional[Annotated[int, Field(ge=1, le=MAX_BACKTEST_SPACING)]] = Field(
        None,
        description=(
            "Bars from one past forecast to the next, at least horizon. Omit it for a few more than that, so that they "
            "cover all hours of the day (13 for 12 hourly bars), or to spread them over the period after start."
        ),
    )
    ci_alpha: float = Field(
        DEFAULT_CI_ALPHA,
        gt=0.0,
        le=0.5,
        description="Chance that a price ends outside the range: 0.1, the default, gives a 90% range.",
    )
    denoise: DenoiseSpecInput = None
    params: Optional[Dict[str, Any]] = None
    detail: DetailLiteral = "compact"

class _TuningRequest(_RollingWindowForecastRequest):
    symbol: str
    methods: _MethodNames = Field(
        None,
        description=(
            "Methods to tune. Omit it for fourier_ols, holt, ses and theta (price), fourier_ols, ses and "
            "theta (return), or ewma, yang_zhang and garch (volatility)."
        ),
    )
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Bars that each forecast covers.")
    steps: Optional[Annotated[int, Field(ge=2, le=MAX_BACKTEST_STEPS)]] = Field(
        None,
        description=(
            "Number of past points in time to forecast from. The first half chooses the settings, and the "
            "later half checks them. Omit it for 100, or 20 if a method is slow."
        ),
    )
    spacing: Optional[Annotated[int, Field(ge=1, le=MAX_BACKTEST_SPACING)]] = Field(
        None,
        description=(
            "Bars from one test point to the next, at least horizon. Omit it for a few more than that, so that the "
            "tests cover all hours of the day (13 for 12 hourly bars), or to spread them over the period after start."
        ),
    )
    start: Optional[str] = Field(
        None, description="First bar to forecast (UTC). The history that the methods learn from lies before it.",
    )
    end: Optional[str] = Field(None, description="End of the test period (UTC).")
    lookback: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_HISTORY_BARS,
        description=(
            "Bars that each forecast learns from. Omit it for the history that a live forecast with "
            "the same settings would use."
        ),
    )
    quantity: Literal["price", "return", "volatility"] = "price"
    metric: Optional[Literal["avg_rmse", "avg_mae", "avg_qlike"]] = Field(
        None, description="Average error to minimize. Omit it for avg_rmse, or avg_qlike for volatility.",
    )
    search_space: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            'What to try, as {"name": [1, 2, 3]} or {"name": {"min": 8, "max": 48}}, for all methods or below '
            "the name of each method. Omit it for the settings that matter most."
        ),
    )
    seed: int = Field(42, ge=0, le=4_294_967_295, description="Repeats the same search, where a sampler chooses the settings.")
    max_search_time_seconds: Optional[float] = Field(
        None, gt=0.0, description=(
            "Stop searching after this time, for example 30 if your client gives up after 60 s. Forecasts with the "
            "default settings and the check of the best ones take more time, which is not limited."
        ),
    )
    denoise: DenoiseSpecInput = None
    features: FeaturesInput = None
    dimred: DimredInput = None
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _name_replacements(cls, values: Any) -> Any:
        for old, new in {
            "method": "methods", "as_of": "end", "timeout": "max_search_time_seconds", "fitness_metric": "metric",
        }.items():
            reject_removed_field(values, field_name=old, replacement=new)
        if isinstance(values, dict) and "methods" in values:
            return {**values, "methods": _normalize_methods_value(values["methods"])}
        return values


class ForecastTuneOptunaRequest(_TuningRequest):
    timeframe: TimeframeLiteral = "H1"
    n_trials: int = Field(
        20, ge=1, le=500,
        description="Settings to try for each method. More than 20 rarely find better ones, but more lucky ones.",
    )
    sampler: Literal["tpe", "random"] = Field(
        "tpe",
        description=(
            "Chooses the settings if several numbers vary: tpe learns from the errors of the first ten, and random does "
            "not. A single number is tried at even distances, and a few settings all."
        ),
    )


class ForecastTuneGeneticRequest(_TuningRequest):
    timeframe: TimeframeLiteral = "H1"
    population: int = Field(10, ge=2, le=100, description="Settings in each generation.")
    generations: int = Field(
        4, ge=1, le=100, description="Number of generations. Each method tries at most population x generations settings.",
    )
    crossover_rate: float = Field(0.6, ge=0.0, le=1.0, description="Chance that new settings mix two earlier ones.")
    mutation_rate: float = Field(0.3, ge=0.0, le=1.0, description="Chance that a setting is drawn anew.")


class ForecastBarrierBacktestRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    barrier: BarrierPairSpec = Field(description=(
        "TP/SL pair to replay at each historical close, such as {\"unit\":\"pct\",\"take_profit\":0.5,\"stop_loss\":0.5}."
    ))
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = Field(
        "sl_first",
        description=(
            "What counts if one past bar reached both levels. neutral leaves such trades out of the scores and "
            "reports their number."
        ),
    )
    method: Literal["mc_gbm", "mc_gbm_bb", "bootstrap", "garch", "hmm_mc", "heston", "jump_diffusion"] = "mc_gbm_bb"
    params: Dict[str, Any] = Field(
        default_factory=dict, description="Settings of the method by name, such as {\"n_states\":2} for hmm_mc.",
    )
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description="Outcome bars after each historical close.")
    lookback: Optional[int] = Field(
        None, ge=10, le=MAX_HISTORY_BARS,
        description="Bars before each test point that the method learns from. Default: as many as the live tools use.",
    )
    steps: int = Field(50, ge=1, le=MAX_BACKTEST_STEPS)
    spacing: Optional[int] = Field(None, ge=1, le=MAX_BACKTEST_SPACING, description="Defaults to horizon.")
    n_sims: int = Field(1000, ge=1, le=100_000, description="Paths at each test point; mc_gbm_bb needs none.")
    seed: int = Field(42, ge=0, le=4_294_967_295)
    bins: int = Field(10, ge=2, le=50, description="Equal-width probability bins per outcome.")
    spread_bps: SpreadBps = None
    slippage_bps: SlippageBps = DEFAULT_SLIPPAGE_BPS
    commission_bps_per_side: CommissionBps = None
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_cost(cls, values: Any) -> Any:
        return reject_removed_field(
            values, field_name="cost_bps", replacement="spread_bps, slippage_bps and commission_bps_per_side",
        )

    @model_validator(mode="after")
    def _validate_experiment(self) -> "ForecastBarrierBacktestRequest":
        validate_backtest_spacing(steps=self.steps, spacing=self.spacing, horizon=self.horizon)
        unknown = self.params.keys() - BARRIER_METHOD_SIM_PARAM_KEYS[self.method]
        if unknown:
            raise ValueError(f"Unknown params for {self.method}: {sorted(unknown)}")
        paths = 0 if self.method == EXACT_METHOD else self.n_sims
        if paths * self.horizon > 2_000_000 or self.steps * paths * self.horizon > 100_000_000:
            raise ValueError("Reduce n_sims, horizon or steps to fit the backtest simulation budget.")
        return self


class BarrierEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["hypothetical", "buy_limit", "sell_limit", "buy_stop", "sell_stop"] = "hypothetical"
    price: FiniteFloat = Field(gt=0)
    spread: Optional[FiniteFloat] = Field(default=None, ge=0, description=(
        "Bid/ask spread in price units. Without it, a waiting order pays that of the present quote."
    ))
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


_ENTRY = (
    "Assumed fill, such as {\"price\":1.1,\"spread\":0.0001}, or pending order, such as "
    "{\"type\":\"buy_limit\",\"price\":1.1,\"expiry_bars\":3}."
)
# These tools recommend a trade only with costs that the user has named. So they have to know whether somebody has.
AssumedSlippageBps = Annotated[
    Optional[FiniteFloat],
    Field(ge=0.0, description=(
        f"Slippage in basis points per fill, charged on entry and exit. Omit it to assume {DEFAULT_SLIPPAGE_BPS:g}."
    )),
]
_FROM_NOW_ON = (
    "Bars from now on, or from as_of or the fill of a waiting order. Each counts in full: 12 H1 bars are the next 12 trading "
    "hours, also if the running bar is nearly over."
)
# Said about the denoise setting that the barrier tools once had.
_REAL_PRICES = "real prices. Smoothed ones move less, so TP and SL would look harder to reach than they are"
_SAME_BAR_POLICY = (
    "What counts if one past bar reached both levels. Only matters where past bars are replayed, to compare models "
    "or to check a search; neutral leaves such trades out there."
)


class ForecastBarrierProbRequest(_PublicForecastRequest):
    model_config = {"populate_by_name": True, "extra": "forbid"}

    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description=_FROM_NOW_ON)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    method: Optional[BarrierProbMethodLiteral] = None
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = Field("sl_first", description=_SAME_BAR_POLICY)
    barrier: ForecastBarrierSpec
    entry: Optional[BarrierEntry] = Field(None, description=_ENTRY)
    params: Optional[Dict[str, Any]] = Field(None, description=(
        "Settings of the model, e.g. drift_mode (default shrunk, or zero for no trend), volatility_mode, "
        "calibration_windows, n_sims for simulated methods, or selection_mode=walk_forward for auto."
    ))
    mu: Optional[FiniteFloat] = Field(
        None, description="Your own trend: annual log return as a fraction, 0.05 for 5%. Default: a quarter of the past trend.",
    )
    sigma: Optional[FiniteFloat] = Field(
        None, gt=0.0,
        description=(
            "Your own yearly volatility as a fraction, 0.1 for 10%, such as volatility_annualized of "
            "forecast_volatility_estimate. It stands for an average bar and is scaled to the coming hours. Default: recent "
            "volatility, scaled in the same way."
        ),
    )
    slippage_bps: AssumedSlippageBps = None
    commission_bps_per_side: CommissionBps = None
    detail: DetailLiteral = "compact"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, values: Any) -> Any:
        values = reject_removed_field(values, field_name="denoise", replacement=_REAL_PRICES)
        return reject_removed_field(values, field_name="mc_method", replacement="method")

    @model_validator(mode="after")
    def _validate_barrier_kind(self) -> "ForecastBarrierProbRequest":
        if isinstance(self.barrier, SinglePriceBarrierSpec):
            for name in ("entry", "slippage_bps", "commission_bps_per_side"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} requires a TP/SL pair.")
        requested = str(self.method or "").strip().lower() or None
        if requested in (None, "auto"):
            return self
        if requested == "closed_form" and not isinstance(self.barrier, SinglePriceBarrierSpec):
            raise ValueError("closed_form requires barrier.kind='single_price'")
        if requested != "closed_form" and not isinstance(self.barrier, BarrierPairSpec):
            raise ValueError(f"{requested} requires barrier.kind='tp_sl'")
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


class ForecastOptimizeHintsRequest(_TuningRequest):
    timeframes: several(TimeframeLiteral) = Field(
        default_factory=lambda: ["H1", "H4", "D1"],
        description="Timeframes to compare. The horizon counts bars, so it covers more time on longer ones.",
        json_schema_extra={"uniqueItems": True},
    )
    n_trials: int = Field(10, ge=1, le=500, description="Settings to try for each method on each timeframe.")
    top_n: int = Field(5, ge=1, le=20, description="Number of results to show.")

    @field_validator("timeframes")
    @classmethod
    def _unique_timeframes(cls, value: List[TimeframeLiteral]) -> List[TimeframeLiteral]:
        if len(value) != len(set(value)):
            raise ValueError("timeframes must contain unique values")
        return value


class ForecastBarrierOptimizeRequest(_PublicForecastRequest):
    model_config = {"populate_by_name": True, "extra": "forbid"}

    symbol: str
    entry: Optional[BarrierEntry] = Field(None, description=_ENTRY)
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description=_FROM_NOW_ON)
    as_of: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    method: Literal[
        "auto", "bootstrap", "garch", "heston", "hmm_mc", "jump_diffusion",
        "mc_gbm", "mc_gbm_bb", "ensemble"
    ] = "mc_gbm_bb"
    direction: Literal["long", "short"] = "long"
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = Field("sl_first", description=_SAME_BAR_POLICY)
    mode: Literal["pct", "ticks", "pips"] = Field(
        "pct", description="Unit of distances and results: percent, the broker's trade ticks, or pips.",
    )
    params: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Search settings such as tp_min=20, tp_max=80, sl_min=20, sl_max=80 in the unit of mode "
            "(percent, ticks or pips). Without limits, distances follow the symbol's volatility over the horizon. "
            "Also tp_steps and sl_steps, limits for a pair such as rr_min or max_prob_no_hit, optimizer=optuna, and "
            "settings of the method. Costs in here, such as spread_pips, count for the round trip."
        ),
    )
    objective: Literal[
        "robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev",
        "edge", "prob_tp_first", "prob_resolve", "kelly", "kelly_cond", "ev",
        "ev_cond", "ev_per_bar", "profit_factor", "min_loss_prob", "utility"
    ] = Field("ev", description="What pairs are ranked by. The default is the average result after costs.")
    top_k: Optional[int] = Field(None, ge=1, description="List this many pairs, best first.")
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
    spread_bps: Optional[FiniteFloat] = Field(
        None, ge=0.0, description="Round-trip spread in basis points (1 bp = 0.01%). Default: the current spread.",
    )
    slippage_bps: AssumedSlippageBps = None
    commission_bps_per_side: CommissionBps = None
    detail: DetailLiteral = "compact"

    @property
    def viable_only(self) -> bool:
        return self.candidate_filter != "all"

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, values: Any) -> Any:
        values = reject_removed_field(values, field_name="denoise", replacement=_REAL_PRICES)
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
    if count is not None and not 1 <= count <= MAX_HISTORY_BARS:
        raise ValueError(f"Volatility lookback must be a positive integer up to {MAX_HISTORY_BARS:,}.")
    return count


class ForecastVolatilityEstimateRequest(_PublicForecastRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON, description=(
        "Bars to cover from the last complete one on. The first is the running bar, and all of it counts, also what is over."
    ))
    method: str = Field(
        DEFAULT_VOLATILITY_METHOD,
        description=(
            "Volatility method. The default, adaptive, suits most uses; others include har_rv, garch, ewma, yang_zhang, "
            "arima and ensemble. forecast_list_methods with category=volatility names all, and with detail=full their "
            "settings."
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
        le=MAX_HISTORY_BARS,
        description=(
            "Closed bars to use. By default at least 2,000, and at least four weeks. HAR-RV rejects lookback, so set "
            "params.days and optionally params.rv_timeframe for its intraday fit window."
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
