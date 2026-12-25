from __future__ import annotations

import json
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, Union, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mtdata.shared.output_contract import normalize_output_detail

from ...shared.constants import MAX_HISTORY_BARS
from ...shared.schema import (
    _SIMPLIFY_METHODS,
    _SIMPLIFY_MODES,
    TICK_SIMPLIFY_MODES,
    DenoiseSpecInput,
    DetailLiteral,
    IndicatorSpec,
    SimplifySpec,
    SymbolsList,
    TimeframeLiteral,
    WordsText,
    check_simplify_settings,
    normalize_required_symbol,
    reject_removed_field,
)
from ...utils.coercion import (
    coerce_finite_float,
    exact_integer,
    parse_mt5_uint64,
    split_top_level_csv,
)
from ...utils.time import MAX_TRADING_MINUTES_BACK

_INDICATOR_FORMAT_HELP = (
    "Prefer compact CLI specs like 'rsi(14),macd(12,26,9)' "
    "or JSON arrays like '[{\"name\":\"rsi\",\"params\":[14]}]'. "
    "Bare names, underscore forms like 'rsi_14', key-value specs like "
    "'sma=20', and named params like 'rsi(length=14)' also work."
)
DATA_FETCH_CANDLES_DEFAULT_LIMIT = 20
# With dates, the period says how many candles are wanted. This many hold yesterday in M5 (288 bars of a forex pair), last
# week in H1 (120), last month in H4 (127) and last year in D1 (259). Only last month in H1 (506) takes two pages.
DATA_FETCH_CANDLES_PERIOD_LIMIT = 300
DATA_FETCH_CANDLES_MAX_LIMIT = MAX_HISTORY_BARS
DATA_FETCH_TICKS_DEFAULT_LIMIT = 20
DATA_FETCH_TICKS_MAX_LIMIT = 50_000


def _looks_like_indicator_token_start(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\s*=.*|\(.*\))?", token.strip()))


def _split_indicator_spec_tokens(spec: str) -> List[str]:
    parts = split_top_level_csv(spec)
    if len(parts) <= 1:
        return parts

    combined: List[str] = []
    for part in parts:
        if (
            combined
            and "=" in combined[-1]
            and "(" not in combined[-1]
            and not _looks_like_indicator_token_start(part)
        ):
            combined[-1] = f"{combined[-1]},{part.strip()}"
            continue
        combined.append(part)
    return combined


def _indicator_param_value_error(raw_text: str, source_spec: str) -> ValueError:
    return ValueError(
        "Indicator params must be finite numbers, booleans, or non-empty strings. "
        f"Invalid value {raw_text!r} in {source_spec!r}."
    )


def _parse_indicator_param_value(value: Any, *, raw_text: str, source_spec: str) -> Any:
    parsed = value
    if isinstance(parsed, str):
        text = parsed.strip()
        if not text:
            raise _indicator_param_value_error(raw_text, source_spec)
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = text
    if isinstance(parsed, bool):
        return parsed
    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        parsed_float = coerce_finite_float(parsed)
        if parsed_float is None:
            raise _indicator_param_value_error(raw_text, source_spec)
        return parsed_float
    if isinstance(parsed, str) and parsed.strip() and not re.search(r"[,()=]", parsed):
        return parsed.strip()
    raise _indicator_param_value_error(raw_text, source_spec)


def _normalize_indicator_param_mapping(params: Dict[Any, Any], *, source_spec: str) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for raw_key, raw_value in params.items():
        key = raw_key.strip() if isinstance(raw_key, str) else ""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError("Indicator param names must be non-empty identifiers.")
        if key in normalized:
            raise ValueError(f"Indicator specifies '{key}' more than once.")
        normalized[key] = _parse_indicator_param_value(
            raw_value,
            raw_text=f"{key}={raw_value}",
            source_spec=source_spec,
        )
    return normalized


def _unique_indicator_fields(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Indicator specifies '{key}' more than once.")
        fields[key] = value
    return fields


def _normalize_indicator_object(value: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(value)
    if "params" not in normalized and "kwargs" in normalized:
        normalized["params"] = normalized.pop("kwargs")
    if set(normalized) - {"name", "params"}:
        raise ValueError("Indicator objects accept only 'name' and optional 'params'.")
    name = normalized.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Indicator objects require a non-empty name.")
    params = normalized.get("params")
    if not re.fullmatch(r"[A-Za-z0-9_]+", name.strip()):
        if params or not re.fullmatch(r"[A-Za-z0-9_]+\([^()]*\)", name.strip()):
            raise ValueError("Use a single indicator name and specify its parameters only once.")
        return _normalize_indicator_entry(name)
    source_spec = json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(params, dict):
        normalized["params"] = _normalize_indicator_param_mapping(params, source_spec=source_spec)
    elif isinstance(params, (list, tuple)):
        normalized["params"] = [
            _parse_indicator_param_value(item, raw_text=str(item), source_spec=source_spec)
            for item in params
        ]
    elif params is not None:
        raise ValueError(
            "'params' must be a list of scalar values like [14] or a named map like {\"mamode\": \"ema\"}."
        )
    return normalized


def _normalize_indicator_entry(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return _normalize_indicator_object(value)
    if value is None:
        raise ValueError("Indicator entries cannot be null.")
    if not isinstance(value, str):
        raise ValueError("Indicators must be strings or objects.")

    stripped = value.strip()
    if not stripped:
        raise ValueError("Indicator entries cannot be empty.")

    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped, object_pairs_hook=_unique_indicator_fields)
        except Exception as exc:
            raise ValueError(f"Invalid indicator JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Indicator JSON entries must be objects with 'name' and optional 'params'.")
        return _normalize_indicator_entry(parsed)

    key_value_match = re.fullmatch(r"([A-Za-z0-9_]+)\s*=\s*(.+)", stripped)
    if key_value_match:
        name = key_value_match.group(1)
        params_blob = key_value_match.group(2).strip()
        if not params_blob:
            raise ValueError(f"Invalid indicator format. {_INDICATOR_FORMAT_HELP}")
        params = [
            _parse_indicator_param_value(
                part.strip(),
                raw_text=part.strip(),
                source_spec=stripped,
            )
            for part in split_top_level_csv(params_blob)
            if part.strip()
        ]
        if not params:
            raise ValueError(f"Invalid indicator format. {_INDICATOR_FORMAT_HELP}")
        return {"name": name, "params": params}

    match = re.fullmatch(r"([A-Za-z0-9_]+)(?:\((.*)\))?", stripped)
    if not match:
        raise ValueError(f"Invalid indicator format. {_INDICATOR_FORMAT_HELP}")

    name = match.group(1)
    params_blob = match.group(2)
    if params_blob is None or not params_blob.strip():
        return {"name": name}

    positional: List[Any] = []
    named: Dict[str, Any] = {}
    for raw_part in split_top_level_csv(params_blob):
        part = raw_part.strip()
        if not part:
            continue
        if "=" in part:
            key, raw_value = part.split("=", 1)
            key = key.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"Invalid named indicator param in {stripped!r}.")
            if key in named:
                raise ValueError(f"Indicator '{name}' specifies '{key}' more than once.")
            named[key] = _parse_indicator_param_value(
                raw_value,
                raw_text=part,
                source_spec=stripped,
            )
            continue
        positional.append(
            _parse_indicator_param_value(
                part,
                raw_text=part,
                source_spec=stripped,
            )
        )

    if named and positional:
        raise ValueError(
            f"Indicator params cannot mix positional and named values in {stripped!r}. "
            "Use either macd(12,26,9) or macd(fast=12,slow=26,signal=9)."
        )

    return {"name": name, "params": named or positional}


def _normalize_indicator_specs(value: Any) -> Any:
    if value is None:
        return None
    def _normalize_indicator_string(text_value: str) -> List[Dict[str, Any]]:
        stripped = text_value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped, object_pairs_hook=_unique_indicator_fields)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid indicator JSON: {exc}") from exc
            if isinstance(parsed, list):
                return [_normalize_indicator_entry(item) for item in parsed]
        return [_normalize_indicator_entry(token) for token in _split_indicator_spec_tokens(stripped)]

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return _normalize_indicator_string(stripped)
    if isinstance(value, list):
        entries: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, str):
                entries.extend(_normalize_indicator_string(item))
            else:
                entries.append(_normalize_indicator_entry(item))
        return entries
    return value


def _validate_indicator_entries(value: Any) -> Any:
    if value is None or not isinstance(value, list):
        return value

    validated: List[Dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            validated.append(item)
            continue
        name = str(item.get("name") or "").strip()
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", name):
            raise ValueError("Indicator params must use parentheses, e.g. sma(20), not sma,20.")
        normalized = dict(item)
        if name:
            normalized["name"] = name
        validated.append(normalized)
    return validated


IndicatorSpecsInput = Annotated[
    Optional[List[IndicatorSpec]],
    BeforeValidator(
        _normalize_indicator_specs,
        json_schema_input_type=Optional[Union[str, List[IndicatorSpec]]],
    ),
    AfterValidator(_validate_indicator_entries),
]


def normalize_simplify_input(value: Any) -> Any:
    if value is None or isinstance(value, dict):
        return value
    if isinstance(value, bool):
        return {} if value else None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "none", "null", "off", "false"}:
            return None
        if normalized in {"on", "auto", "true", "default"}:
            return {}
        if normalized in _SIMPLIFY_MODES:
            return {"mode": normalized}
        if normalized in _SIMPLIFY_METHODS:
            return {"method": normalized}
        raise ValueError(
            f"simplify must be a method ({', '.join(_SIMPLIFY_METHODS)}), a mode ({', '.join(_SIMPLIFY_MODES)}), "
            "or a dict such as {'method': 'lttb', 'points': 100}. "
            "true/on/auto turns it on with defaults, and false/off turns it off."
        )
    return value


SimplifySpecInput = Annotated[
    Optional[SimplifySpec],
    BeforeValidator(
        normalize_simplify_input,
        json_schema_input_type=Optional[Union[bool, str, SimplifySpec]],
    ),
    AfterValidator(check_simplify_settings),
]


class _DetailNormalizedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("limit", mode="before", check_fields=False)
    @classmethod
    def _validate_limit(cls, value: Any) -> Optional[int]:
        return None if value is None else exact_integer(value)

    @field_validator("detail", mode="before", check_fields=False)
    @classmethod
    def _normalize_detail(cls, value: Any) -> str:
        return normalize_output_detail(value, default="compact")


class DataFetchCandlesRequest(_DetailNormalizedRequest):
    symbol: str
    timeframe: TimeframeLiteral = "H1"
    detail: DetailLiteral = "compact"
    limit: Optional[int] = Field(
        None,
        ge=1,
        le=DATA_FETCH_CANDLES_MAX_LIMIT,
        description=(
            f"Maximum candles to return. Without start, the latest {DATA_FETCH_CANDLES_DEFAULT_LIMIT} by default. "
            f"With start, the first {DATA_FETCH_CANDLES_PERIOD_LIMIT} by default, and a cursor for the others. "
            "Indicators get the bars before the first candle that they need, so "
            "the limit need not be raised for them."
        ),
    )
    start: Optional[str] = Field(
        None,
        description=(
            "Start of the period. A day, week, month or year, such as 2026-12-04, last week or "
            "November 2026, begins at midnight: of the broker for D1/W1/MN1, otherwise UTC. "
            "A time or a distance such as 2 days ago is that exact moment."
        ),
    )
    end: Optional[str] = Field(
        None,
        description=(
            "End of the period. A day, week, month or year is included as a whole, or until now "
            "if it is not over. A time or a distance such as 2 days ago is that exact moment, and "
            "only bars that closed by then are returned."
        ),
    )
    selection: Optional[Literal["first_n", "last_n"]] = Field(
        None,
        description=(
            "Which end of a bounded candle range to keep when limit truncates the "
            "result. first_n keeps the earliest bars; last_n keeps the latest, "
            "including start-only queries whose implied end is now. Omit to use "
            "the default: first_n when start is set, otherwise last_n. End-only "
            "queries cannot use first_n."
        ),
    )
    cursor: Optional[str] = Field(
        None,
        description=(
            "Opaque continuation cursor returned by a previous candle range "
            "query. Reuse it with the same symbol, timeframe, start, and end. "
            "Omit selection to inherit the previous direction, or repeat it. "
            "first_n continues forward; last_n continues "
            "backward. Each page remains in ascending time order."
        ),
    )
    timestamp_format: Literal["epoch", "iso", "iso_utc"] = Field(
        "iso_utc",
        description=(
            "Timestamp representation for candle rows. iso_utc (default) returns "
            "UTC Z strings; iso returns ISO-8601 strings in CLIENT_TZ "
            "(iso_utc / iso_offset in the payload); epoch returns Unix seconds."
        ),
    )
    ohlcv: Optional[WordsText] = Field(
        None,
        description=(
            "Returned candle fields to include. This projection runs after denoise "
            "and indicator calculation: those transforms always receive the full "
            "source OHLCV, and their derived columns remain in returned rows. Use "
            "all, ohlcv, ohlc, close/price, compact letters from o/h/l/c/v "
            "(open/high/low/close/volume), or comma-separated names such as "
            "open,high,low,close,volume."
        ),
        examples=["ohlcv", "close", "open,high,low,close,volume"],
    )
    indicators: IndicatorSpecsInput = Field(
        None,
        description=(
            "Technical indicators to append, using name(params) syntax. "
            "Comma-separate multiple and use bare names for defaults, e.g. "
            "\"rsi(14),macd(12,26,9),sma\". Use indicators_list / "
            "indicators_describe to discover names and parameters."
        ),
        examples=["rsi(14)", "rsi(14),ema(20)", "macd(12,26,9)"],
    )
    denoise: DenoiseSpecInput = None
    simplify: SimplifySpecInput = None
    include_spread: bool = Field(
        False,
        description=(
            "Add the lowest spread inside each bar, which is what MT5 stores: spread_low in the "
            "price and spread_low_points in points. The usual spread is higher, and more so in "
            "longer bars. For costs, read the bid and ask of data_fetch_ticks or market_ticker."
        ),
    )
    include_incomplete: bool = Field(
        False, description="Include the candle that is still forming. Has an effect only if the request ends now.",
    )
    allow_stale: bool = Field(
        False,
        description=(
            "Return the newest bars that MT5 has, even if quotes show that later "
            "bars are missing or the terminal has lost its broker. By default such "
            "a request without start and end is refused. Bars from before a closed "
            "or paused market are always returned."
        ),
    )
    explain_indicators: bool = Field(
        False,
        description=(
            "When true and indicators are requested, include compact latest-value "
            "interpretation notes for common indicators."
        ),
    )

    @field_validator("denoise")
    @classmethod
    def _check_filter_inputs(cls, value: Any) -> Any:
        if value and value.get("causality") == "zero_phase":
            from ...utils.denoise.parameters import require_filter_inputs

            require_filter_inputs(value.get("method", "none"), value.get("params", {}))
        return value

    @field_validator("symbol")
    @classmethod
    def _validate_symbol(cls, value: str) -> str:
        return normalize_required_symbol(
            value,
            error_message="Symbol is required and cannot be empty",
        )


class DataFetchTicksRequest(_DetailNormalizedRequest):
    symbol: str
    limit: int = Field(DATA_FETCH_TICKS_DEFAULT_LIMIT, ge=1, le=DATA_FETCH_TICKS_MAX_LIMIT)
    start: Optional[str] = None
    end: Optional[str] = None
    selection: Optional[Literal["first_n", "last_n"]] = None
    cursor: Optional[str] = Field(
        None,
        description=(
            "Opaque continuation cursor returned by a previous bounded tick query. "
            "Reuse it with the same symbol, start, and end values. Omit selection "
            "to continue in the original direction, or repeat the same selection."
        ),
    )
    timestamp_format: Literal["epoch", "iso", "iso_utc"] = Field(
        "iso_utc",
        description=(
            "Timestamp representation for tick rows. iso_utc (default) returns "
            "UTC Z strings; iso returns ISO-8601 strings in CLIENT_TZ "
            "(iso_utc / iso_offset in the payload); epoch returns Unix seconds."
        ),
    )
    simplify: SimplifySpecInput = None
    detail: DetailLiteral = "compact"

    @field_validator("symbol")
    @classmethod
    def _validate_symbol(cls, value: str) -> str:
        return normalize_required_symbol(
            value,
            error_message="Symbol is required and cannot be empty",
        )

    @field_validator("simplify")
    @classmethod
    def _refuse_modes_of_candles(cls, value: Any) -> Any:
        mode = (value or {}).get("mode", "select")
        if mode not in TICK_SIMPLIFY_MODES:
            raise ValueError(f"mode={mode} works with candles only. Ticks take select, approximate or resample.")
        return value

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_output(cls, values: Any) -> Any:
        values = reject_removed_field(values, field_name="output", replacement="json")
        return reject_removed_field(values, field_name="output_mode", replacement="detail")


_PriceSource = Literal["auto", "bid", "ask", "mid", "last"]
_PriceDirection = Literal["up", "down", "either"]
# For each symbol, 30 MB. BTCUSD has 85,000 ticks in 65 minutes, and more than 226,000 in one of twenty.
WAIT_EVENT_MAX_TICKS = 500_000


def normalize_wait_symbol(value: str) -> str:
    symbol = value.strip()
    if not symbol:
        raise ValueError("symbol must be non-empty.")
    # Keep legacy shorthand for plain lowercase tickers without destroying
    # case-sensitive broker spellings such as EURUSDm and US500.cash.
    return symbol.upper() if symbol.isalpha() and symbol.islower() else symbol


class _WaitInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @field_validator(
        "value", "level", "lower", "upper", "threshold_value", "distance", "tolerance", "confirm_ticks",
        "max_wait_seconds", "buffer_seconds", mode="before", check_fields=False,
    )
    @classmethod
    def _reject_boolean_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} cannot be a boolean.")
        return value

    @field_validator("symbol", check_fields=False)
    @classmethod
    def _validate_symbol(cls, value: Optional[str]) -> Optional[str]:
        return normalize_wait_symbol(value) if value is not None else None


class WaitEventWindow(_WaitInput):

    kind: Literal["minutes", "ticks"] = "minutes"
    value: float = Field(5.0, gt=0.0)

    @field_validator("value")
    @classmethod
    def _validate_value(cls, value: float, info: ValidationInfo) -> float:
        if info.data.get("kind") == "ticks":
            if not value.is_integer() or value > WAIT_EVENT_MAX_TICKS:
                raise ValueError(f"A window of ticks needs a whole number up to {WAIT_EVENT_MAX_TICKS:,}.")
        elif value < 1 / 60_000 or value > MAX_TRADING_MINUTES_BACK:
            raise ValueError("Minute windows must be between one millisecond and 20 years.")
        return value


class CandleCloseEventSpec(_WaitInput):

    type: Literal["candle_close"]
    timeframe: Optional[TimeframeLiteral] = None
    buffer_seconds: float = Field(1.0, ge=0.0, le=60.0, description="Seconds after the close until the candle is read.")


class _WatchSpec(_WaitInput):

    symbol: Optional[str] = None


class AccountEventSpec(_WatchSpec):

    type: Literal[
        "order_created", "order_filled", "order_cancelled", "position_opened", "position_closed", "position_reduced",
        "tp_hit", "sl_hit",
    ]
    order_ticket: Optional[int] = Field(
        None, description="Number of an order. For events of positions, that of the order that opens the position."
    )
    position_ticket: Optional[int] = None
    magic: Optional[int] = Field(None, description="Magic number, which marks the orders and positions of a strategy.")
    side: Optional[Literal["buy", "sell"]] = Field(
        None, description="For positions their own side, not that of the closing deal."
    )

    @field_validator("order_ticket", "position_ticket", "magic", mode="before")
    @classmethod
    def _validate_identifier(cls, value: Any, info: ValidationInfo) -> Optional[int]:
        name = str(info.field_name)
        if value == "":
            raise ValueError(f"{name} cannot be empty.")
        return parse_mt5_uint64(value, name=name, allow_zero=name == "magic")

    @field_validator("side", mode="before")
    @classmethod
    def _accept_any_case(cls, value: Any) -> Any:
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_ticket(self) -> "AccountEventSpec":
        if self.position_ticket is not None and self.type in ("order_created", "order_cancelled", "pending_near_fill"):
            raise ValueError(f"{self.type} takes order_ticket, not position_ticket.")
        return self


class DistanceEventSpec(AccountEventSpec):

    type: Literal["pending_near_fill", "stop_threat"]
    distance: float = Field(ge=0.0, description="How close the price has to come, in units of the price.")
    price_source: _PriceSource = "auto"


class _ComparisonSpec(_WatchSpec):
    # What the last window is compared with, and how much more has to happen in it.

    window: WaitEventWindow = Field(default_factory=WaitEventWindow)
    baseline_window: Optional[WaitEventWindow] = Field(
        None, description="The time before the window. Twelve windows if left out."
    )
    threshold_mode: Literal["ratio_to_baseline", "zscore"] = "ratio_to_baseline"
    threshold_value: float = Field(gt=0.0, description="Times the usual value, or standard deviations with zscore.")

    @model_validator(mode="after")
    def _check_comparison(self) -> "_ComparisonSpec":
        if self.threshold_mode == "fixed_pct":
            self.baseline_window = None
            return self
        window = self.window
        if window.kind == "ticks" and (self.type.startswith("tick_count") or getattr(self, "source", "") == "tick_count"):
            raise ValueError("Ticks can only be counted in a window of minutes.")
        if self.baseline_window is None:
            self.baseline_window = WaitEventWindow(kind=window.kind, value=12 * window.value)
        windows = self.baseline_window.value / window.value
        if self.baseline_window.kind != window.kind:
            raise ValueError("window and baseline_window must both be in minutes or both in ticks.")
        if windows <= 1 or self.threshold_mode == "zscore" and windows < 2:
            raise ValueError(
                "baseline_window must be longer than window, and at least twice as long with zscore. "
                "Leave it out to compare with twelve windows."
            )
        ticks = window.value + self.baseline_window.value if window.kind == "ticks" else 0
        if max(windows, ticks) >= WAIT_EVENT_MAX_TICKS:
            raise ValueError(f"baseline_window is too long. A wait keeps at most {WAIT_EVENT_MAX_TICKS:,} ticks.")
        self._check_threshold()
        return self

    def _check_threshold(self) -> None:
        if self.threshold_mode == "ratio_to_baseline" and self.threshold_value <= 1:
            raise ValueError("threshold_value says how many times as much as usual, so it must be above 1, such as 3.")


class PriceChangeEventSpec(_ComparisonSpec):

    type: Literal["price_change"]
    threshold_mode: Literal["fixed_pct", "ratio_to_baseline", "zscore"]
    threshold_value: float = Field(gt=0.0, description="Percent, times the usual change, or standard deviations.")
    direction: _PriceDirection = "either"
    price_source: _PriceSource = "auto"


class SpikeEventSpec(_ComparisonSpec):

    type: Literal["tick_count_spike", "spread_spike"]


class VolumeSpikeEventSpec(_ComparisonSpec):

    type: Literal["volume_spike"]
    source: Literal["auto", "tick_count", "volume", "volume_real"] = Field(
        "auto", description="auto counts ticks if the broker reports no traded volume. That needs a window of minutes."
    )


class RangeExpansionEventSpec(_ComparisonSpec):

    type: Literal["range_expansion"]
    price_source: _PriceSource = "auto"


class TickCountDroughtEventSpec(_ComparisonSpec):

    type: Literal["tick_count_drought"]
    threshold_value: float = Field(
        0.5, gt=0.0, description="At most this part of the usual number, or standard deviations below it with zscore.",
    )

    def _check_threshold(self) -> None:
        if self.threshold_mode == "zscore" and "threshold_value" not in self.model_fields_set:
            raise ValueError("zscore needs a threshold_value, such as 2. The default of 0.5 is half the usual number.")
        if self.threshold_mode == "ratio_to_baseline" and self.threshold_value >= 1:
            raise ValueError("threshold_value is a part of the usual number of ticks, so it must be below 1, such as 0.5.")


class PriceTouchLevelEventSpec(_WatchSpec):

    type: Literal["price_touch_level"]
    level: float
    tolerance: float = Field(0.0, ge=0.0)
    direction: _PriceDirection = "either"
    price_source: _PriceSource = "auto"


class PriceBreakLevelEventSpec(_WatchSpec):

    type: Literal["price_break_level"]
    level: float
    tolerance: float = Field(0.0, ge=0.0)
    confirm_ticks: int = Field(1, ge=1, lt=WAIT_EVENT_MAX_TICKS, description="So many prices in a row beyond the level.")
    direction: _PriceDirection = "either"
    price_source: _PriceSource = "auto"


class PriceEnterZoneEventSpec(_WatchSpec):

    type: Literal["price_enter_zone"]
    lower: float
    upper: float
    direction: _PriceDirection = "either"
    price_source: _PriceSource = "auto"

    @model_validator(mode="after")
    def _validate_bounds(self) -> "PriceEnterZoneEventSpec":
        if self.upper <= self.lower:
            raise ValueError("upper must be greater than lower.")
        return self


WaitWatchEventSpec = Annotated[
    AccountEventSpec
    | DistanceEventSpec
    | PriceTouchLevelEventSpec
    | PriceBreakLevelEventSpec
    | PriceEnterZoneEventSpec
    | PriceChangeEventSpec
    | SpikeEventSpec
    | VolumeSpikeEventSpec
    | RangeExpansionEventSpec
    | TickCountDroughtEventSpec,
    Field(discriminator="type"),
]
WATCH_EVENTS: Dict[str, type[_WatchSpec]] = {
    name: spec for spec in get_args(get_args(WaitWatchEventSpec)[0]) for name in get_args(spec.model_fields["type"].annotation)
}
_NEED_ONLY_A_NAME = tuple(
    name for name, spec in WATCH_EVENTS.items() if sum(field.is_required() for field in spec.model_fields.values()) == 1
)
_NamedOrSpecified = Annotated[
    WaitWatchEventSpec,
    BeforeValidator(
        lambda value: {"type": value} if isinstance(value, str) else value,
        json_schema_input_type=Union[Literal[_NEED_ONLY_A_NAME], WaitWatchEventSpec],
    ),
]

WAIT_EVENT_MAX_SYMBOLS = 12


class WaitEventRequest(_WaitInput):

    symbol: Optional[str] = None
    symbols: Optional[SymbolsList] = Field(None, min_length=1, max_length=WAIT_EVENT_MAX_SYMBOLS)
    timeframe: Optional[TimeframeLiteral] = None
    max_wait_seconds: Optional[float] = Field(None, ge=0.0, le=86_400.0)
    watch_for: List[_NamedOrSpecified] = []
    end_on: List[CandleCloseEventSpec] = []
    accept_preexisting: bool = False

    @field_validator("symbols")
    @classmethod
    def _validate_symbols(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return None
        normalized: List[str] = []
        seen: set[str] = set()
        for raw_symbol in value:
            if not raw_symbol.strip():
                raise ValueError("symbols entries must be non-empty strings.")
            symbol = normalize_wait_symbol(raw_symbol)
            if symbol.upper() in seen:
                raise ValueError(
                    "symbols entries must be unique after normalization; "
                    f"received duplicate {symbol}."
                )
            seen.add(symbol.upper())
            normalized.append(symbol)
        return normalized

    @model_validator(mode="after")
    def _validate_wait_mode(self) -> "WaitEventRequest":
        if self.symbol is not None and self.symbols is not None:
            raise ValueError("symbol and symbols cannot be combined.")
        if self.symbols is not None:
            basket = {name.upper() for name in self.symbols}
            outside = sorted({spec.symbol.upper() for spec in self.watch_for if spec.symbol} - basket)
            if outside:
                raise ValueError(f"watch_for symbols must belong to the symbols basket; received {', '.join(outside)}.")
        has_boundary = self.timeframe is not None
        has_duration = self.max_wait_seconds is not None
        if has_boundary and has_duration:
            raise ValueError("Do not combine timeframe with max_wait_seconds.")
        if self.end_on and not has_boundary:
            raise ValueError("end_on requires a top-level timeframe.")
        if not has_boundary and not has_duration:
            raise ValueError("Provide exactly one of timeframe or max_wait_seconds.")
        if (self.symbol or self.symbols) and not has_boundary and not self.watch_for:
            raise ValueError(
                "A symbol with max_wait_seconds and no watch_for is a timer, not "
                "a market wait. Omit symbol and symbols for a timer, add watch_for "
                "for a monitored duration wait, or use timeframe for a boundary wait."
            )
        other_timeframes = {spec.timeframe for spec in self.end_on} - {None, self.timeframe}
        if other_timeframes:
            raise ValueError(
                f"end_on timeframes must match the top-level timeframe ({self.timeframe}); "
                f"received {', '.join(sorted(other_timeframes))}."
            )
        return self
