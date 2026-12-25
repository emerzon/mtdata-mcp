"""
Shared JSON schema helpers for CLI/server tool inputs.

Provides reusable $defs such as TimeframeSpec and helpers to apply them
to per-tool parameter schemas.
"""
import inspect
import json
import re
from difflib import get_close_matches
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypedDict,
    Union,
    is_typeddict,
)

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from ..utils.coercion import finite_real
from .annotations import get_runtime_annotations, get_runtime_signature
from .constants import TIMEFRAME_MAP
from .parameter_contracts import PARAMETER_HELP


def _finite_cost(value: Any) -> Any:
    number = finite_real(value)
    if value is not None and number is None:
        raise ValueError("Expected a finite real number.")
    return number


_Cost = Annotated[float, Field(ge=0.0)]
# Trading costs mean the same in every tool that simulates trades.
SpreadBps = Annotated[
    Optional[_Cost],
    BeforeValidator(_finite_cost),
    Field(
        description=(
            "Fixed round-trip spread in basis points (1 bp = 0.01%) for every trade. "
            "Omit it to charge the broker's real spread at the time of each trade."
        )
    ),
]
SlippageBps = Annotated[
    _Cost,
    BeforeValidator(_finite_cost),
    Field(
        description=(
            "Slippage in basis points per fill. It always works against the trade and "
            "is charged on entry and exit."
        )
    ),
]
CommissionBps = Annotated[
    Optional[_Cost],
    BeforeValidator(_finite_cost),
    Field(
        description=(
            "Commission in basis points per fill, charged on entry and exit. Omit it to "
            "use the average of your account's own past deals in the symbol."
        )
    ),
]
IncludeFinancing = Annotated[
    bool,
    Field(description="Charge the broker's current overnight rates for each night a trade is held."),
]
_REMOVED_COST_MODEL = (
    "cost_model was removed. Trades are charged the broker's real spreads by default; "
    "set spread_bps to charge a fixed spread instead"
)


def reject_removed_cost_model(values: Any) -> Any:
    if isinstance(values, dict) and "cost_model" in values:
        raise ValueError(_REMOVED_COST_MODEL)
    return values


# Prices and indicators of the bars to forecast are unknown. Their latest values stand in for them.
HOLD_LATEST = "carry_forward"
# ti is another name of indicators, and exog of include.
_FEATURE_SETTINGS = (
    "indicators", "ti", "include", "exog", "future_covariates", "country", "observed_future_policy", "dimred_method",
    "dimred_params",
)


def check_feature_settings(features: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Refuse settings that do not exist, and name the one that is probably meant."""
    if unknown := [name for name in features or {} if name not in _FEATURE_SETTINGS]:
        close = get_close_matches(str(unknown[0]), _FEATURE_SETTINGS, n=1)
        hint = f"Use {close[0]}." if close else f"Known ones are {', '.join(_FEATURE_SETTINGS)}."
        raise ValueError(f"there is no setting {unknown[0]!r}. {hint}")
    policy = (features or {}).get("observed_future_policy")
    if policy not in (None, "", HOLD_LATEST):
        raise ValueError(f"observed_future_policy can only be {HOLD_LATEST}, not {policy!r}.")
    return features


FeaturesInput = Annotated[Optional[Dict[str, Any]], AfterValidator(check_feature_settings)]


class DimensionalityReductionSpec(BaseModel):
    """Dimensionality-reduction method and its method-specific parameters."""

    model_config = ConfigDict(extra="forbid")

    method: str = Field(description="pca, svd, spca, kpca, isomap or selectkbest.")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Settings of the method: n_components for the number of new features, k for selectkbest.",
    )

    @model_validator(mode="after")
    def _refuse_unknown_settings(self) -> "DimensionalityReductionSpec":
        from ..utils.dimred import dimred_settings

        dimred_settings(self.method, self.params)
        return self


def _method_by_name(value: Any) -> Any:
    """A word alone names the method, which then has its usual settings."""
    return {"method": value} if isinstance(value, str) else value


DimredInput = Annotated[
    Optional[DimensionalityReductionSpec],
    BeforeValidator(_method_by_name, json_schema_input_type=Optional[Union[str, DimensionalityReductionSpec]]),
]


class BarrierPairSpec(BaseModel):
    """Take-profit and stop-loss pair expressed in one unit family."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tp_sl"] = Field(
        "tp_sl",
        description=(
            "Optional barrier-family discriminator. Accepted so the same TP/SL "
            "object can be reused by forecast_barrier_prob and labels_triple_barrier."
        ),
    )
    unit: Literal["price", "pct", "ticks", "pips"] = Field(
        description=(
            "Barrier unit: price means absolute instrument price levels; pct, "
            "ticks, and pips mean positive distances from the entry price. "
            "ticks uses the broker trade tick/point (0.1 pip on typical 5-digit "
            "FX), not conventional FX pips. pips uses forex_pip_size."
        )
    )
    take_profit: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Positive absolute take-profit level when unit=price, otherwise a "
            "positive distance from entry in percent, trade ticks, or FX pips."
        ),
    )
    stop_loss: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Positive absolute stop-loss level when unit=price, otherwise a "
            "positive distance from entry in percent, trade ticks, or FX pips."
        ),
    )

    def as_legacy_kwargs(self) -> Dict[str, float]:
        suffix = {
            "price": "abs",
            "pct": "pct",
            "ticks": "ticks",
            "pips": "pips",
        }[self.unit]
        return {
            f"tp_{suffix}": float(self.take_profit),
            f"sl_{suffix}": float(self.stop_loss),
        }


def normalize_required_symbol(value: Any, *, error_message: str = "symbol is required") -> str:
    """Normalize a required symbol while allowing callers to preserve wording."""
    normalized = str(value or "").strip().upper()
    if not normalized:
        raise ValueError(error_message)
    return normalized


def normalize_optional_symbol(value: Any) -> Optional[str]:
    """Normalize an optional symbol to uppercase, preserving missing values."""
    if not value:
        return None
    return str(value).strip().upper()


def validate_complete_time_window(
    start: Any,
    end: Any,
    *,
    error_message: str = "start and end must be supplied together",
) -> None:
    """Require start and end to be supplied together."""
    if bool(start) != bool(end):
        raise ValueError(error_message)


def validate_as_of_time_window(
    as_of: Any,
    start: Any,
    end: Any,
    *,
    error_message: str = "as_of cannot be combined with start/end",
) -> None:
    """Reject an as-of anchor combined with an explicit start/end range."""
    if as_of and (start or end):
        raise ValueError(error_message)


def reject_removed_field(values: Any, *, field_name: str, replacement: str) -> Any:
    if isinstance(values, dict) and field_name in values:
        raise ValueError(f"{field_name} was removed; use {replacement}")
    return values


PARAM_HINTS = {
    **PARAMETER_HELP,
    "direction": "Trade direction (long/short).",
    "limit": "Most rows of one page.",
    "offset": "Rows to skip before returning paginated results.",
    "start": (
        "Inclusive start time. A date-only value starts at 00:00 UTC, except "
        "session-based D1/W1/MN1 market-data windows use the broker calendar."
    ),
    "end": (
        "Inclusive end time. A date-only value includes the full UTC day, except "
        "session-based D1/W1/MN1 market-data windows use the broker calendar."
    ),
    "search": "Case-insensitive search text used to filter returned rows.",
    "search_term": "Case-insensitive search text used to filter returned rows.",
    "category": "Category filter for catalog/listing tools.",
    "day_of_week": "Weekday filter (0-6 or Mon..Sun).",
    "month": "Month filter (1-12 or Jan..Dec).",
    "return_mode": "Return calculation mode: pct or log.",
    "denoise": (
        "Smooth the prices first: a method of denoise_list_methods such as kalman, or "
        "{\"method\":\"ema\",\"params\":{\"span\":10}}."
    ),
    "include_incomplete": "Include the latest forming candle; defaults to false. Compact candle responses expose forming_candle_status=skipped and an inclusion hint when a forming bar is omitted; full detail also includes forming-candle counts and booleans.",
    "method": "Method/algorithm for this tool.",
    "adapter": "Optional forecast adapter-family filter, such as statsforecast or sktime.",
    "library": "Forecast library/group (e.g. native, statsforecast, sktime).",
    "horizon": (
        "Forecast horizon in bars, counted from the open of the current forming bar unless as_of or a historical range "
        "is set."
    ),
    "steps": "Number of past points in time to test.",
    "methods": "Names of methods, as a list or separated by commas.",
    "params": (
        "Settings of the method by name, such as {\"alpha\":0.3,\"beta\":0.1} for holt. "
        "forecast_list_methods with detail=full lists them."
    ),
    "as_of": "Inclusive reference cutoff; a date-only value includes that full trading day.",
    "features": (
        "Further inputs of the method, such as {\"future_covariates\":[\"hour\",\"dow\"]} or "
        "{\"indicators\":\"rsi(14),roc(12)\"}."
    ),
    "dimred": (
        "Reduce many features to a few, with a method such as pca or "
        "{\"method\":\"pca\",\"params\":{\"n_components\":4}}. Needs features."
    ),
    "quantity": "Quantity to model (price/return/volatility).",
    "bucket_seconds": "Resample bucket size in seconds.",
    "lookback": "Historical bars to use.",
    "list_mode": "List mode (symbols or groups).",
    "search_mode": "Symbol search mode: auto, name, description, group, exact, or all.",
    "include_account": "Include account snapshot fields in the session context.",
    "region": "Market region filter or status region.",
    "timezone_display": "Display timezone for market-hours timestamps.",
    "comment": "Order comment tag.",
    "ticket": "Ticket/order ID.",
    "position_ticket": "Filter history rows by the linked position ticket.",
    "deal_ticket": "Filter deal history by deal ticket.",
    "order_ticket": "Filter history by order ticket.",
    "minutes_back": "Look back this many minutes from end/now instead of using start.",
    "commission_bps_per_side": "Commission in basis points per fill, charged on entry and exit.",
    "robust_only": "Search only well-known candlestick patterns of two bars or more, such as engulfing.",
    "whitelist": "Candlestick patterns to search, separated by commas, such as doji,hammer. Needs mode=candlestick.",
    "universe": "Symbol scan universe: visible (fast default) or all (includes hidden tradable symbols and may be slower).",
    "series_time": "Series timestamp format (string or epoch).",
    "include_series": "Include raw series in output.",
    "config": (
        "Settings of the detector by name, such as {\"swing_atr\":3} for elliott and harmonic, {\"left_bars\":2} for "
        "fractal or {\"native_multiscale\":true} for classic."
    ),
    "label_on": "Barrier evaluation basis: close or high_low.",
    "min_ev": "Lowest average result of a TP/SL pair after costs, in the unit of mode.",
    "min_edge": (
        "Lowest edge_vs_breakeven of a TP/SL pair: its win rate minus the break-even rate, among trades that reach a level."
    ),
    "min_kelly": "Lowest Kelly leverage of a TP/SL pair: position value per unit of equity, such as 1.",
    "data_scope": "Task data-scope filter.",
    "since_minutes": "Only include task/activity records newer than this many minutes.",
    "available_only": "Only return methods currently available in this environment.",
    "show_unavailable": "Include unavailable methods/models and their requirement notes.",
    "supports_ci": "Only methods with a range of their own, which custom targets need. Price ranges work with every method.",
    "supports_training": "Filter to methods that support background training.",
    "seed": "Random seed for reproducibility.",
    "trade_threshold": "Trade only if the forecast expects a move larger than this fraction (0.001 = 0.1%).",
    "slippage_bps": "Slippage in basis points per fill, charged on entry and exit.",
    "candidate_filter": "TP/SL pairs to list: only viable ones, or all.",
    "preset": "TP/SL grid preset: scalp, intraday, swing, or position.",
    "option_type": "Option side filter: call, put, or both.",
    "min_open_interest": "Minimum option open interest filter.",
    "min_volume": "Minimum option volume filter.",
    "maturity_days": "Time to expiry in days.",
    "spot": "Current underlying spot price.",
    "strike": "Option strike price.",
    "rebate": (
        "Cash rebate: for knock-out options, paid when the barrier is hit; for "
        "knock-in options, paid at expiry if the barrier is never hit."
    ),
    "stop_loss": "Stop-loss price. Required for trade_place unless require_stop_loss=false.",
    "take_profit": "Take-profit price.",
    "name": "Name of the item to describe.",
    "tolerance_pct": "Levels closer together than this percentage of the price are joined; 0.15 means 0.15%.",
    "tolerance_points": "Tolerance as a broker-point count; for five-digit EURUSD, 10 points at point=0.00001 gives a 0.0001 price width.",
    "min_touches": "How often price must have turned at a level. Turning points less than six bars apart count once.",
    "max_levels": "Return at most this many levels, the nearest ones.",
    "max_distance_pct": "Leave out levels further from the price than this percentage. No limit by default.",
    "min_source_families": "How many kinds of levels a zone needs: pivots, past turning points, Fibonacci levels, volume profile. 1 shows every group of levels.",
    "pivot_timeframe": "MT5 timeframe used for formula pivot levels; D1 gives conventional daily pivots.",
    "sr_timeframe": "Support/resistance timeframe; auto merges M15, H1, H4, and D1 where supported.",
    "pivot_method": "Pivot formula to use: classic, fibonacci, camarilla, woodie, or demark.",
    "volume_profile_source": "Add a volume profile from ticks or one-minute bars (m1_bars); auto chooses, off leaves it out.",
    "volume_profile_max_tick_window_days": "Maximum raw-tick lookback window in days for confluence volume profile.",
    "volume_profile_max_ticks": "Maximum raw ticks fetched for confluence volume profile.",
    "price_source": "Volume-profile price source: mid, last, bid, or ask.",
    "bucket_size": "Volume-profile bucket width in symbol price units.",
    "bucket_points": "Volume-profile bucket width in MT5 points.",
    "bucket_count": "Target number of volume-profile price buckets.",
    "max_buckets": "Maximum volume-profile buckets returned after auto sizing.",
    "value_area_pct": (
        "Value area in percent for VAH/VAL; 70 means 70%."
    ),
    "max_tick_window_days": "Maximum raw-tick lookback window in days for volume profile.",
    "max_ticks": "Maximum raw ticks fetched for volume profile.",
    "max_m1_bars": "Maximum M1 bars fetched when using M1-bar volume-profile approximation.",
    "core_only": "Return only methods implemented by the core package.",
}


def spell_timeframe(value: Any) -> Any:
    """Read h1, 1h and 1H as H1, as other programs write it."""
    text = str(value).strip()
    if text == "1M":
        raise ValueError("1M can mean a minute or a month. Write M1 or MN1.")
    name = re.sub(r"^(\d+)([A-Z]+)$", r"\2\1", text.upper())
    return name if name in TIMEFRAME_MAP else value


def _as_list(value: Any) -> Any:
    """Read values that are separated by commas, a list that a client wrote as JSON text, or a single number."""
    if isinstance(value, str):
        if value.lstrip().startswith("["):
            try:
                return json.loads(value)
            except ValueError:
                pass
        return [part.strip() for part in value.split(",") if part.strip()]
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def _with_commas(value: Any) -> Any:
    if isinstance(value, str) and not value.lstrip().startswith("["):
        return value
    values = _as_list(value)
    if not isinstance(values, (list, tuple)):
        return value
    if not values:
        raise ValueError("The list is empty. Name at least one, or leave the argument out.")
    return ",".join(f"{item:g}" if isinstance(item, float) else str(item) for item in values)


def _list_or_text(item: Any, fewest: Optional[int] = 1) -> Any:
    return Union[Annotated[List[item], Field(min_length=fewest)], str]


def several(item: Any, *, fewest: Optional[int] = 1) -> Any:
    """The type of a list that callers can also write with commas, or as a single number."""
    return Annotated[
        List[item], Field(min_length=fewest),
        BeforeValidator(_as_list, json_schema_input_type=_list_or_text(item, fewest)),
    ]


# Callers write several values as a list or separated by commas. A tool gets the form that it works with.
WordsText = SymbolsText = Annotated[str, BeforeValidator(_with_commas, json_schema_input_type=_list_or_text(str))]
NumbersText = Annotated[str, BeforeValidator(_with_commas, json_schema_input_type=_list_or_text(float))]
SymbolsList = several(str)

_TIMEFRAME_CHOICES = tuple(TIMEFRAME_MAP.keys())
TimeframeLiteral = Annotated[Literal[_TIMEFRAME_CHOICES], BeforeValidator(spell_timeframe)]  # type: ignore
AutoTimeframeLiteral = Union[TimeframeLiteral, Literal["auto"]]
CANONICAL_OUTPUT_SHAPE_DETAILS = ("compact", "standard", "summary", "full")
DetailLiteral = Literal["compact", "standard", "summary", "full"]

# pandas-ta-classic categories are part of this public request contract. Keep
# the small, stable vocabulary local so importing shared schemas does not import
# pandas and the full indicator registry on every CLI/server process start.
_CATEGORY_CHOICES = [
    "candles",
    "cycles",
    "momentum",
    "overlap",
    "performance",
    "statistics",
    "trend",
    "volatility",
    "volume",
]

if _CATEGORY_CHOICES:
    CategoryLiteral = Literal[tuple(_CATEGORY_CHOICES)]  # type: ignore
else:
    CategoryLiteral = str  # fallback

IndicatorNameLiteral = str

class IndicatorSpec(TypedDict, total=False):
    """Structured TI spec: name with optional numeric or boolean params.

    Note: 'name' accepts any string to allow compact forms like "rsi(20)".
    The optional 'params' field accepts either positional values or a named parameter map.
    Numeric and boolean parameters retain their types.
    """
    name: str
    params: Union[List[Any], Dict[str, Any]]

# ---- Denoising (spec + application) ----
# Keep in sync with `@register_filter` names plus schema-only `"none"`.
_DENOISE_METHODS = (
    "none",        # no-op
    "ema",         # exponential moving average
    "sma",         # simple moving average
    "median",      # rolling median
    "lowpass_fft", # zero-phase FFT low-pass
    "butterworth", # Butterworth IIR filter
    "hp",          # Hodrick-Prescott trend filter
    "savgol",      # Savitzky-Golay smoothing
    "supersmoother",  # Ehlers 2-pole SuperSmoother
    "kama",        # Kaufman adaptive moving average
    "tv",          # total variation denoising
    "kalman",      # 1D Kalman filter smoothing
    "kalman_robust",  # Student-t robust Kalman
    "hampel",      # Hampel outlier filter
    "bilateral",   # bilateral smoothing
    "wavelet_packet", # wavelet packet denoise
    "ssa",         # singular spectrum analysis
    "l1_trend",    # L1 trend filtering
    "beta",        # beta-IRLS smoothing
    "loess",       # LOESS/LOWESS smoothing
    "stl",         # seasonal-trend decomposition
    "whittaker",   # Whittaker smoothing
    "gaussian",    # Gaussian kernel smoothing
    "wavelet",     # wavelet shrinkage
    "emd",         # empirical mode decomposition
)

DenoiseMethodLiteral = Literal[_DENOISE_METHODS]  # type: ignore

# Filters that are gone, and what to use instead.
_REMOVED_FILTERS = {
    "eemd": "emd", "ceemdan": "emd", "lms": "kalman", "rls": "kalman", "vmd": "butterworth or hp",
    "preaverage": "ema or the indicator wma",
}


def removed_filter_text(method: Any) -> Optional[str]:
    """Name the replacement for a filter that is gone."""
    name = str(method or "").strip().lower()
    return f"The filter {name} was removed; use {_REMOVED_FILTERS[name]}." if name in _REMOVED_FILTERS else None

class DenoiseSpec(TypedDict, total=False):
    method: DenoiseMethodLiteral  # type: ignore
    params: Dict[str, Any]
    columns: Union[str, List[str]]
    when: Literal['pre_ti', 'post_ti']  # type: ignore
    causality: Literal['causal', 'zero_phase']  # type: ignore
    keep_original: bool
    suffix: str


def normalize_denoise_input(value: Any) -> Any:
    """Accept a preset name or a DenoiseSpec object at public request boundaries."""
    if isinstance(value, str):
        value = {"method": value.strip()} if value.strip() else None
    if isinstance(value, dict) and (gone := removed_filter_text(value.get("method"))):
        raise ValueError(gone)
    return value


DenoiseSpecInput = Annotated[
    Optional[DenoiseSpec],
    BeforeValidator(
        normalize_denoise_input,
        json_schema_input_type=Optional[Union[str, DenoiseSpec]],
    ),
]

# ---- Simplify (schema for MCP) ----
_SIMPLIFY_MODES = (
    'select',        # pick representative existing rows
    'approximate',   # aggregate between selected rows
    'resample',      # time-bucket aggregation
    'encode',        # compact encodings (envelope, delta)
    'segment',       # swing points (e.g., ZigZag)
    'symbolic',      # SAX symbolic representation
)
TICK_SIMPLIFY_MODES = ('select', 'approximate', 'resample')
_SIMPLIFY_METHODS = (
    'lttb', 'rdp', 'pla', 'apca'
)
SimplifyModeLiteral = Literal[_SIMPLIFY_MODES]  # type: ignore
SimplifyMethodLiteral = Literal[_SIMPLIFY_METHODS]  # type: ignore
_Above0 = Field(gt=0, allow_inf_nan=False)


class SimplifySpec(TypedDict, total=False):
    mode: SimplifyModeLiteral  # type: ignore
    method: SimplifyMethodLiteral  # type: ignore
    points: Annotated[int, Field(ge=2, description="Rows to return. Default: 200.")]
    ratio: Annotated[float, Field(gt=0, lt=1, description="Share of the rows to return, instead of points.")]
    epsilon: Annotated[float, _Above0, Field(description="rdp: how far a price that is left out may be from the line.")]
    max_error: Annotated[float, _Above0, Field(description="pla and apca: how far a price may be from its line or level.")]
    segments: Annotated[int, Field(ge=2, description="pla and apca: number of lines or levels.")]
    bucket_seconds: Annotated[int, Field(ge=1, description="resample: seconds that each merged row covers.")]
    threshold_pct: Annotated[float, _Above0, Field(description="segment: smallest swing in percent. Default: 3 usual candles.")]
    schema: Annotated[Literal["delta", "envelope"], Field(
        description="encode: delta (default) writes every change, envelope only start, end, min and max.",
    )]
    scale: Annotated[float, _Above0, Field(description="encode: price of one step. Default: the median change.")]
    as_chars: Annotated[bool, Field(description="encode: write + and - instead of numbers.")]
    zero_char: Annotated[str, Field(min_length=1, max_length=1, description="encode: sign for no change. Default: 0.")]
    paa: Annotated[int, Field(ge=1, description="symbolic: number of letters. Default: 8.")]
    alphabet: Annotated[str, Field(min_length=2, description="symbolic: the letters from low to high. Default: a to z.")]
    znorm: Annotated[bool, Field(description="symbolic: compare with the mean and spread of the period. Default: true.")]
    value_col: Annotated[str, Field(description="segment, encode and symbolic: the column. Default: close.")]


_ROWS = ("points", "ratio")
# What each method or mode understands: settings of which it needs one at most, and others.
_SIMPLIFY_SETTINGS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "lttb": (_ROWS, ()), "rdp": ((*_ROWS, "epsilon"), ()),
    "pla": ((*_ROWS, "segments", "max_error"), ()), "apca": ((*_ROWS, "segments", "max_error"), ()),
    "resample": ((*_ROWS, "bucket_seconds"), ()), "segment": (("threshold_pct",), ("value_col",)),
    "encode": ((), ("schema", "scale", "as_chars", "zero_char", "value_col")),
    "symbolic": (("paa",), ("alphabet", "znorm", "value_col")),
}


def check_simplify_settings(spec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Refuse settings that would change nothing."""
    if not spec:
        return spec
    mode = spec.get("mode", "select")
    has_method = mode in ("select", "approximate")
    way = spec.get("method", "lttb") if has_method else mode
    sizes, others = _SIMPLIFY_SETTINGS[way]
    useless = [name for name in spec if name not in {"mode", *sizes, *others} and not (has_method and name == "method")]
    if useless:
        raise ValueError(f"{useless[0]} has no effect with {way}, which takes {', '.join([*sizes, *others])}.")
    given = [name for name in sizes if name in spec]
    if len(given) > 1:
        raise ValueError(f"Use only one of {' and '.join(given)}.")
    if len(set(letters := spec.get("alphabet", ""))) < len(letters):
        raise ValueError("alphabet has the same letter twice.")
    return spec


# ---- Pivot Point methods (enums) ----
_PIVOT_METHODS = (
    "classic",
    "fibonacci",
    "camarilla",
    "woodie",
    "demark",
)

PivotMethodLiteral = Literal[_PIVOT_METHODS]  # type: ignore

# ---- Fast Forecast methods (enums) ----
#
# Use a conservative static list here. Importing the forecast registry during
# shared schema module import pulls in optional forecast method stacks and their
# heavy dependencies (for example torch), which makes unrelated tools noisy and
# slow at startup.
_FALLBACK_FORECAST_METHODS: Tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "drift",
    "theta",
    "fourier_ols",
    "ses",
    "holt",
    "holt_winters_add",
    "holt_winters_mul",
    "ets",
    "arima",
    "sarima",
    "mc_gbm",
    "hmm_mc",
    "mlforecast",
    "mlf_rf",
    "mlf_lightgbm",
    "statsforecast",
    "sktime",
    "chronos3",
    "chronos2",
    "chronos_bolt",
    "timesfm",
    "timesfm3",
    "timestral",
    "ensemble",
    "analog",
)

_FORECAST_METHODS: Tuple[str, ...] = _FALLBACK_FORECAST_METHODS

ForecastLibraryLiteral = Literal[
    "native",
    "statsforecast",
    "sktime",
    "mlforecast",
    "pretrained",
]

ForecastMethodLiteral = Literal[_FORECAST_METHODS]  # type: ignore



def shared_defs() -> Dict[str, Any]:
    """Return shared $defs for input schemas (e.g., TimeframeSpec).

    Note: Additional shared enums (DenoiseMethod, etc.) are injected by the server.
    """
    return {
        "TimeframeSpec": {
            "type": "string",
            "enum": sorted(TIMEFRAME_MAP.keys()),
            "description": "MT5 timeframe code (e.g. H1/M30/D1)",
        }
    }


def complex_defs() -> Dict[str, Any]:
    """Return complex reusable definitions for nested params.

    These use $ref to shared enums that the server injects (e.g., DenoiseMethod).
    """
    return {
        "IndicatorSpec": {
            "type": "object",
            "properties": {
                "name": {"$ref": "#/$defs/IndicatorName"},
                "params": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "number"}},
                        {"type": "object", "additionalProperties": {"type": "number"}},
                    ]
                },
            },
            "required": ["name"],
            "additionalProperties": False,
            "description": "Indicator name plus optional numeric params.",
        },
        "DenoiseSpec": {
            "type": "object",
            "properties": {
                "method": {"$ref": "#/$defs/DenoiseMethod"},
                "params": {"type": "object", "description": "Method-specific overrides", "additionalProperties": True},
                "columns": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "when": {"$ref": "#/$defs/WhenSpec"},
                "causality": {"$ref": "#/$defs/CausalitySpec"},
                "keep_original": {"type": "boolean"},
                "suffix": {"type": "string"},
            },
            "required": ["method"],
            "additionalProperties": False,
            "description": "Denoise spec: method plus optional columns/params.",
        },
        "SimplifySpec": _definition_of(SimplifySpec),
    }


def tick_simplify_definition() -> Dict[str, Any]:
    """The JSON schema of a simplify spec for ticks, with the modes that they know and what these take."""
    schema = _definition_of(SimplifySpec)
    ways = [_SIMPLIFY_SETTINGS[way] for way in (*_SIMPLIFY_METHODS, *TICK_SIMPLIFY_MODES) if way in _SIMPLIFY_SETTINGS]
    known = {"mode", "method", *(name for groups in ways for group in groups for name in group)}
    properties = {name: value for name, value in schema["properties"].items() if name in known}
    properties["mode"]["enum"] = list(TICK_SIMPLIFY_MODES)
    return {**schema, "properties": properties}


def _definition_of(spec: Any) -> Dict[str, Any]:
    """The JSON schema of a spec, without the titles that pydantic adds."""
    schema = TypeAdapter(spec).json_schema()
    for entry in (schema, *schema["properties"].values()):
        entry.pop("title", None)
    return {**schema, "additionalProperties": False}


def _ensure_defs(schema: Dict[str, Any]) -> Dict[str, Any]:
    if "$defs" not in schema or not isinstance(schema.get("$defs"), dict):
        schema["$defs"] = {}
    defs = schema["$defs"]
    for k, v in shared_defs().items():
        defs.setdefault(k, v)
    return schema





def apply_param_hints(schema: Dict[str, Any]) -> Dict[str, Any]:
    params_obj = (
        schema
        if isinstance(schema.get("properties"), dict)
        else _parameters_obj(schema)
    )
    props = params_obj.get("properties", {}) if isinstance(params_obj, dict) else {}
    for name, prop in list(props.items()):
        if not isinstance(prop, dict):
            continue
        hint = PARAM_HINTS.get(name)
        if hint and not prop.get("description"):
            prop["description"] = hint
    return schema

def _parameters_obj(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Get or create the OpenAI/MCP-style parameters object inside a schema."""
    if not isinstance(schema.get("parameters"), dict):
        schema["parameters"] = {"type": "object", "properties": {}}
    params = schema["parameters"]
    if not isinstance(params.get("properties"), dict):
        params["properties"] = {}
    return params


def apply_timeframe_ref(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Replace simple timeframe property shapes with a $ref to TimeframeSpec.

    Looks for common parameter names and applies a $ref if present.
    """
    _ensure_defs(schema)
    params = _parameters_obj(schema)
    props = params["properties"]
    for key in ("timeframe", "target_timeframe", "source_timeframe"):
        if key in props and isinstance(props.get(key), dict):
            props[key] = {"$ref": "#/$defs/TimeframeSpec"}
    return schema



def _is_typed_dict_type(type_hint: Any) -> bool:
    try:
        if is_typeddict(type_hint):
            return True
    except Exception:
        pass
    annotations = getattr(type_hint, "__annotations__", None)
    return isinstance(annotations, dict) and (
        getattr(type_hint, "__required_keys__", None) is not None
        or getattr(type_hint, "__optional_keys__", None) is not None
    )


def enrich_schema_with_shared_defs(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure schema has $defs and timeframe refs."""
    _ensure_defs(schema)
    apply_timeframe_ref(schema)
    apply_param_hints(schema)
    return schema




def get_shared_enum_lists() -> Dict[str, List[str]]:
    """Return enum lists used to enrich schemas when attaching to tools."""
    enums: Dict[str, List[str]] = {
        "DENOISE_METHODS": list(_DENOISE_METHODS),
        "SIMPLIFY_MODES": list(_SIMPLIFY_MODES),
        "SIMPLIFY_METHODS": list(_SIMPLIFY_METHODS),
        "PIVOT_METHODS": list(_PIVOT_METHODS),
        "FORECAST_METHODS": list(_FORECAST_METHODS),
    }
    if _CATEGORY_CHOICES:
        enums["CATEGORY_CHOICES"] = list(_CATEGORY_CHOICES)
    return enums


def get_function_info(func: Any) -> Dict[str, Any]:
    """Extract minimal parameter info from a function for schema building."""
    try:
        target = inspect.unwrap(func)
    except Exception:
        target = func
    sig = get_runtime_signature(target)
    type_hints = get_runtime_annotations(target)

    params = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = type_hints.get(name, param.annotation)
        if annotation is inspect._empty:
            annotation = None
        params.append({
            "name": name,
            "required": param.default == inspect._empty,  # type: ignore[attr-defined]
            "default": None if param.default == inspect._empty else param.default,  # type: ignore[attr-defined]
            "type": annotation,
        })

    return {
        "name": getattr(target, "__name__", ""),
        "doc": inspect.getdoc(target) or "",
        "params": params,
    }
