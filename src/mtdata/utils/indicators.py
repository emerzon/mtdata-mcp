import copy
import inspect
import logging
import math
import pydoc
import re
from datetime import time
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, get_args

import pandas as pd

from .coercion import coerce_cli_scalar
from .ohlcv import observed_real, observed_volume, select_ohlcv_volume


class _LoadedOnUse:
    """pandas-ta-classic takes a second to load, and most requests for bars name no indicator."""

    def __getattr__(self, name: str) -> Any:
        import pandas_ta_classic

        return getattr(pandas_ta_classic, name)


pta = _LoadedOnUse()
_INDICATOR_SERIES_NAMES = ("open", "open_", "high", "low", "close", "volume")
logger = logging.getLogger(__name__)
_DEFAULT_TOKEN_RE = r"(?:'[^']*'|\"[^\"]*\"|True|False|None|null|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*)"
_DEFAULT_MISSING = object()
_TA_PERIOD_PARAMETER_NAMES = frozenset(
    {
        "d",
        "drift",
        "fast",
        "k",
        "length",
        "lookback",
        "period",
        "signal",
        "slow",
        "smooth",
        "smooth_k",
        "timeperiod",
        "window",
        "atr_length", "lensig", "max_lookback", "min_lookback", "p", "q", "lower_length",
        "upper_length", "bars", "high_length", "low_length", "tenkan", "kijun", "senkou",
        "rvi_length", "roc1", "roc2", "roc3", "roc4", "sma1", "sma2", "sma3", "sma4",
        "swma_length", "bb_length", "kc_length", "mom_length", "mom_smooth", "tclength",
        "fastk", "fastd", "rsi_length", "medium",
    }
)
_TA_LENGTH_ALIASES = ("period", "timeperiod", "window")
# Several backend functions resolve their periods internally and their
# docstrings give a different value or the default of a nearby argument.
_CANDLE_DEFAULT_LENGTHS = {
    "accbands": 20, "bbands": 20, "cdl_z": 30, "decay": 5, "dpo": 20, "er": 10, "eri": 13,
    "linreg": 14, "log_return": 1, "mom": 10, "natr": 14, "nvi": 1,
    "percent_return": 1, "pvi": 1, "qstick": 10, "roc": 10, "sinwma": 14, "trix": 30,
}
_CANDLE_PARAMETER_DEFAULTS = {
    "adosc": {"fast": 3, "slow": 10},
    "adx": {"lensig": 14},
    "adxr": {"lensig": 14},
    "cdl_doji": {"factor": 10},
}
_NONCAUSAL_OPTIONS = {"ichimoku": "include_chikou", "dpo": "centered", "cdl_z": "full"}
_CANDLE_INDICATOR_LIMITS = {
    "beta": "Requires a separate benchmark series.",
    "correl": "Requires a separate benchmark series.",
    "long_run": "Requires two input series for the fast and slow signals.",
    "short_run": "Requires two input series for the fast and slow signals.",
    "tsignals": "Requires an input trend series.",
    "xsignals": "Requires an input signal series and crossing levels.",
    "ma": "Select a specific moving average such as sma(20) or ema(20).",
    "mavp": "Requires a separate period series. The backend default depends on future sample length and revises earlier candles.",
    "tos_stdevall": "Fits one regression and deviation to the entire window, using future observations on earlier candles.",
    "vp": "Produces price bins rather than candle rows. Use volume_profile_levels.",
    "cpr": "Takes the bar before for the day before, and older weeks and months than it says. Use pivot_compute_points.",
}


def candle_indicator_limitation(name: str) -> Optional[str]:
    """Explain why a backend catalog entry cannot be applied to one candle frame."""
    return _CANDLE_INDICATOR_LIMITS.get(name.strip().lower())


def _canonicalize_ta_period_kwargs(
    indicator: str,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    out = dict(kwargs)
    canonical = {"stoch": "k", "msw": "period", "donchian": "lower_length"}.get(
        _normalize_ta_indicator_name(indicator), "length",
    )
    for key in (*_TA_LENGTH_ALIASES, "length"):
        if key == canonical:
            continue
        if key in out:
            if canonical in out:
                raise ValueError(f"Indicator '{indicator}' specifies '{canonical}' more than once.")
            out[canonical] = out.pop(key)
    return out


def _normalize_ta_indicator_name(name: str) -> str:
    """Return the canonical lowercase indicator name (no historical nicknames)."""
    return str(name or "").strip().lower()


def clean_help_text(text: str, func_name: Optional[str] = None) -> str:
    if not isinstance(text, str):
        return ''
    cleaned = re.sub(r'.\x08', '', text)
    lines = [ln.rstrip() for ln in cleaned.splitlines()]
    sig_re = re.compile(rf"^\s*{re.escape(func_name)}\s*\(.*\)") if func_name else re.compile(r"^\s*\w+\s*\(.*\)")
    start = 0
    for i, ln in enumerate(lines):
        if sig_re.match(ln):
            start = i
            break
    kept = lines[start:]
    if kept:
        kept[0] = re.sub(r"\s+method of.*", "", kept[0], flags=re.IGNORECASE)
        if len(kept) > 1 and re.search(r"method of", kept[1], re.IGNORECASE):
            kept.pop(1)
    return "\n".join(kept).strip()


def _parse_doc_default_value(raw: str) -> Any:
    text = str(raw or "").strip().rstrip(".,)")
    if not text:
        return _DEFAULT_MISSING
    if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
        return text[1:-1]
    # Python docstrings can omit the leading zero required by CLI JSON numbers.
    numeric_text = re.sub(r"^([+-]?)\.(?=\d)", r"\g<1>0.", text)
    value = coerce_cli_scalar(numeric_text)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
        return text
    return _DEFAULT_MISSING


def _parse_ti_value(token: str) -> Any:
    token = token.strip().strip("\"'")
    if token.lower() in {"true", "false"}:
        return token.lower() == "true"
    if re.fullmatch(r"[a-zA-Z_]\w*", token):
        # Check textual choices after binding positional arguments to names.
        return token.lower()
    return _parse_ti_number(token)


def _parse_ti_number(token: str) -> int | float:
    """Parse a numeric TI arg, normalizing integral floats to int.

    pandas_ta uses the provided parameter values when building output column
    names; passing floats like 20.0 results in names like 'EMA_20.0'. Normalizing
    integer-like values to int keeps stable, expected names like 'EMA_20'.
    """
    try:
        val = float(token)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Indicator parameter {token!r} must be a finite number."
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"Indicator parameter {token!r} must be a finite number.")
    return int(val) if val.is_integer() else val


def infer_defaults_from_doc(func_name: str, doc_text: str, params: List[Dict[str, Any]]):
    if not doc_text:
        return
    text = re.sub(r'.\x08', '', doc_text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sig_line = None
    for ln in lines:
        if ln.startswith(func_name + '(') or re.match(rf"^\s*{re.escape(func_name)}\s*\(.*\)", ln):
            sig_line = ln
            break
    if sig_line:
        inside = sig_line[sig_line.find('(') + 1 : sig_line.rfind(')')] if '(' in sig_line and ')' in sig_line else ''
        for part in re.split(r'[\s,]+', inside):
            if '=' in part:
                k, v = part.split('=', 1)
                k = k.strip()
                v = v.strip().strip(',)')
                default_value = _parse_doc_default_value(v)
                if default_value not in (_DEFAULT_MISSING, None):
                    for p in params:
                        if p.get('name') == k and 'default' not in p:
                            p['default'] = default_value
    body_lines = text.splitlines()
    for p in params:
        if 'default' in p:
            continue
        k = p.get('name')
        if not k:
            continue
        parameter_header = re.compile(
            rf"^(?:[-*]\s*)?`?{re.escape(str(k))}`?"
            rf"(?:\s*\([^)]*\))?\s*:",
            flags=re.IGNORECASE,
        )
        any_parameter_header = re.compile(
            r"^(?:[-*]\s*)?`?[A-Za-z_][A-Za-z0-9_]*`?"
            r"(?:\s*\([^)]*\))?\s*:"
        )
        for index, line in enumerate(body_lines):
            if not parameter_header.search(line.strip()):
                continue
            block = [line.strip()]
            for continuation in body_lines[index + 1 :]:
                stripped = continuation.strip()
                if any_parameter_header.search(stripped):
                    break
                if re.fullmatch(r"[A-Za-z][A-Za-z ]*:", stripped):
                    break
                block.append(stripped)
            match = re.search(
                rf"\bdefault\s*:?\s*({_DEFAULT_TOKEN_RE})",
                " ".join(block),
                flags=re.IGNORECASE,
            )
            if not match:
                break
            default_value = _parse_doc_default_value(match.group(1))
            if default_value not in (_DEFAULT_MISSING, None):
                p['default'] = default_value
            break


@lru_cache(maxsize=2)
def _list_ta_indicators_cached(detailed: bool) -> Tuple[Dict[str, Any], ...]:
    items: List[Dict[str, Any]] = []
    seen = set()
    category_map = getattr(pta, "Category", None)
    if not isinstance(category_map, dict):
        return tuple()

    for category, names in category_map.items():
        category_name = str(category or "").strip().lower()
        # Since 0.9 the library lists its arithmetic, too. The sine of a price is no indicator, and a sum needs two
        # series.
        if category_name in ("", "math"):
            continue
        declared = names if isinstance(names, (list, tuple, set)) else ()
        for func_name in declared:
            if not isinstance(func_name, str):
                continue
            name = func_name.strip().lower()
            if not name or name in seen:
                continue
            func = getattr(pta, func_name.strip(), None)
            if not callable(func):
                continue
            try:
                sig = inspect.signature(func)
            except (TypeError, ValueError):
                continue
            seen.add(name)
            params: List[Dict[str, Any]] = []
            for p in sig.parameters.values():
                if p.name in _INDICATOR_SERIES_NAMES:
                    continue
                if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                entry: Dict[str, Any] = {"name": p.name}
                if p.default is not inspect._empty and p.default is not None:
                    entry["default"] = p.default
                params.append(entry)

            desc = ""
            if detailed:
                raw = ""
                try:
                    raw = pydoc.render_doc(func)
                    desc = clean_help_text(raw, func_name=name)
                except Exception:
                    desc = inspect.getdoc(func) or ""
                try:
                    doc_text = inspect.getdoc(func) or raw
                    infer_defaults_from_doc(name, doc_text, params)
                except Exception:
                    pass
            else:
                try:
                    desc = inspect.getdoc(func) or ""
                except Exception:
                    desc = ""

            if name == "vwap":
                params = []
                desc = (
                    "Volume Weighted Average Price (VWAP)\n\n"
                    "Resets on each broker-server calendar day. Uses cumulative "
                    "OHLC typical price times volume divided by cumulative volume. "
                    "Accepts no parameters."
                )
            defaults = _CANDLE_PARAMETER_DEFAULTS.get(name, {})
            for parameter in params:
                key = parameter["name"]
                if key in defaults:
                    value = defaults[key]
                    parameter.update(default=value, description=f"Backend default: {value}.")
                elif key == "length" and name in _CANDLE_DEFAULT_LENGTHS:
                    length = _CANDLE_DEFAULT_LENGTHS[name]
                    parameter.update(default=length, description=f"Rolling period in bars. Default: {length}.")
                elif key == _NONCAUSAL_OPTIONS.get(name):
                    parameter.update(default=False, description="Must be false: future-dependent output is unsupported. Default: false.")
                elif key == "talib":
                    parameter.update(default=False, description="Require the TA-Lib backend. Default: false.")
                elif name == "rsi" and key == "drift":
                    parameter["description"] = "Positive whole-bar lag. TA-Lib RSI requires drift=1."
                elif key == "offset":
                    parameter["description"] = "Nonnegative whole-bar lag. Negative offsets require future data and are rejected."

            items.append({
                "name": name,
                "params": params,
                "description": desc,
                "category": category_name,
            })
    items.sort(key=lambda x: x["name"])
    return tuple(items)


def list_ta_indicators(*, detailed: bool = False) -> List[Dict[str, Any]]:
    """Return a mutation-safe copy of the process-cached pandas-ta catalog."""
    return copy.deepcopy(list(_list_ta_indicators_cached(bool(detailed))))


def indicator_engine_provenance(*, uses_talib: bool = False) -> Dict[str, Any]:
    """Return compact pandas-ta / TA-Lib provenance for candle indicator output."""
    from importlib import metadata as importlib_metadata

    library_name = "pandas-ta-classic"
    library_version = getattr(pta, "__version__", None)
    if not library_version:
        try:
            library_version = importlib_metadata.version("pandas-ta-classic")
        except importlib_metadata.PackageNotFoundError:
            library_version = None
    talib_available = False
    talib_version = None
    try:
        import talib  # type: ignore

        talib_available = bool(pta.Imports.get("talib"))
        talib_version = getattr(talib, "__version__", None)
        if not talib_version:
            try:
                talib_version = importlib_metadata.version("TA-Lib")
            except importlib_metadata.PackageNotFoundError:
                talib_version = None
    except Exception:
        talib_available = False
        talib_version = None
    return {
        "pandas_ta": {"name": library_name, "version": library_version},
        "talib": {"available": talib_available, "version": talib_version},
        "effective_backend": (
            "pandas-ta-classic+talib" if uses_talib and talib_available else "pandas-ta-classic"
        ),
    }

def _parse_ti_specs(spec: str) -> List[Tuple[str, List[Any], Dict[str, Any]]]:
    """Parse a compact indicator spec string into [(name, args, kwargs)].

    Splits top-level by comma, respecting parentheses so nested commas in
    argument lists don't split functions. Supports numeric args and k=v pairs.
    """
    text = str(spec).strip()
    if not text:
        return []

    # Split by commas at top level only
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in text:
        if ch == '(':
            depth += 1
            buf.append(ch)
        elif ch == ')':
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ',' and depth == 0:
            token = ''.join(buf).strip()
            if token:
                parts.append(token)
            buf = []
        else:
            buf.append(ch)
    last = ''.join(buf).strip()
    if last:
        parts.append(last)

    specs: List[Tuple[str, List[Any], Dict[str, Any]]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        name = part
        args: List[Any] = []
        kwargs: Dict[str, Any] = {}
        if '(' in part and part.endswith(')'):
            name = part[: part.index('(')].strip()
            inside = part[part.index('(') + 1 : -1]
            # Split inside by commas (no nested parens expected here)
            for tok in inside.split(','):
                tok = tok.strip().strip('\"\'')
                if not tok:
                    continue
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    k = k.strip()
                    v = v.strip()
                    if not k:
                        raise ValueError(
                            f"Indicator parameter name must not be empty in {part!r}."
                        )
                    if k in kwargs:
                        raise ValueError(f"Indicator '{name}' specifies '{k}' more than once.")
                    kwargs[k] = _parse_ti_value(v)
                else:
                    args.append(_parse_ti_value(tok))
        # Flex: detect trailing number in name (EMA21 -> length=21)
        normalized_name = _normalize_ta_indicator_name(name.strip())
        m = re.search(r"(.*?)[_\-]?([0-9]{1,3})$", name)
        if (
            m
            and str(m.group(1) or "").strip()
            and not normalized_name.startswith("cdl_")
            and not _is_available_ta_indicator(normalized_name)
            and not args
            and 'length' not in kwargs
        ):
            try:
                kwargs['length'] = int(m.group(2))
                name = m.group(1)
            except Exception:
                pass
        specs.append((_normalize_ta_indicator_name(name.strip()), args, kwargs))
    return specs


@lru_cache(maxsize=512)
def _is_available_ta_indicator(name: str) -> bool:
    return callable(getattr(pta, str(name or "").strip(), None))


def _find_unknown_ta_indicators(spec: str) -> List[str]:
    """Return normalized indicator names not available in pandas_ta."""
    text = str(spec or "").strip()
    if not text:
        return []
    unknown: List[str] = []
    for name, _args, _kwargs in _parse_ti_specs(text):
        lname = _normalize_ta_indicator_name(str(name or "").strip())
        if not lname:
            continue
        if not _is_available_ta_indicator(lname):
            unknown.append(lname)
    return sorted(set(unknown))


def _format_unknown_ta_indicators_error(indicator_names: List[str]) -> str:
    names = [str(name).strip() for name in indicator_names if str(name).strip()]
    return (
        "Unknown indicator(s): "
        + ", ".join(names)
        + ". Parameters use name(params) syntax, e.g. rsi(14) or "
        "macd(12,26,9); use indicators_list to view valid indicator names."
    )


def _format_missing_indicator_columns(
    indicator_name: str,
    required: List[str],
    missing: List[str],
    available: List[str],
) -> str:
    def _display(col: str) -> str:
        if col == "volume":
            return "volume (or real_volume/tick_volume)"
        return col

    required_display = ", ".join(_display(col) for col in required)
    missing_display = ", ".join(_display(col) for col in missing)
    available_display = ", ".join(sorted(str(col) for col in available)) or "<none>"
    return (
        f"Indicator '{indicator_name}' requires columns: {required_display}. "
        f"Missing: {missing_display}. Available columns: {available_display}."
    )


def _resolve_indicator_volume_series(
    df: pd.DataFrame,
    *,
    record_source: bool = True,
) -> Optional[pd.Series]:
    source, volumes = select_ohlcv_volume(df)
    if record_source and source is not None:
        df.attrs["indicator_volume_source"] = source
    return volumes


def _series_read(params: Dict[str, inspect.Parameter]) -> List[str]:
    """Name the columns of bars that an indicator reads.

    An optional open turns ad, adosc, cmf and psl into variants: close minus open in place of the position of the close
    between low and high. On 21% of the bars, cmf then has the opposite sign of what every other program shows.
    """
    return [
        name for name in _INDICATOR_SERIES_NAMES
        if name in params and not (name == "open_" and params[name].default is not inspect.Parameter.empty)
    ]


def _resolve_indicator_series_inputs(
    df: pd.DataFrame,
    indicator_name: str,
    params: Dict[str, inspect.Parameter],
    *,
    volume_series: Optional[pd.Series] = None,
) -> Dict[str, pd.Series]:
    required = _series_read(params)
    resolved: Dict[str, pd.Series] = {}
    missing: List[str] = []

    for name in required:
        if name == "volume":
            if volume_series is None:
                volume_series = _resolve_indicator_volume_series(df)
            if volume_series is None:
                missing.append(name)
            else:
                resolved[name] = volume_series
            continue

        source_name = "open" if name == "open_" else name
        if source_name not in df.columns:
            missing.append(name)
            continue
        resolved[name] = df[source_name]

    if missing:
        raise ValueError(
            _format_missing_indicator_columns(
                indicator_name,
                required=required,
                missing=missing,
                available=list(df.columns),
            )
        )

    return resolved


def prices_read(ti_spec: str) -> set[str]:
    """Which of open, high, low and close the requested indicators read."""
    read: set[str] = set()
    for name, args, kwargs in _parse_ti_specs(ti_spec):
        if name == "vwap":
            read |= {"high", "low", "close"}
        else:
            _func, params, _explicit = _prepare_ta_indicator_parameters(name, args, kwargs)
            read |= {series.removesuffix("_") for series in _series_read(params)}
    return read - {"volume"}


def _daily_bars_per_year(index: pd.Index) -> int:
    """How many daily bars a year has. The library takes 252 for bars of any length."""
    spacing = index.to_series().diff().dt.total_seconds() if isinstance(index, pd.DatetimeIndex) else pd.Series(dtype=float)
    if spacing.median() != 86_400:
        raise ValueError(
            "Indicator 'hvol' needs annualization, the number of bars per year, unless the bars are daily: "
            "hvol(20,6240) for H1 bars of forex, for example, or hvol(20,8760) for those of coins."
        )
    return 365 if spacing.mean() < 1.2 * 86_400 else 252  # Coins also have bars on weekends.


def _broker_session_vwap(
    df: pd.DataFrame,
    *,
    volume: pd.Series,
) -> pd.Series:
    """Return daily VWAP reset on the configured broker calendar.

    pandas-ta groups VWAP through a timezone-dropping ``PeriodIndex`` and
    therefore resets at UTC midnight for the UTC-indexed bars used here.  MT5
    daily sessions instead follow the broker/server calendar.  Grouping a
    timezone-aware index after converting it to that calendar preserves each
    instant and also follows DST transitions.
    """
    from .time import _broker_calendar_timezone

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("VWAP requires a datetime index")
    utc_index = df.index
    if utc_index.tz is None:
        utc_index = utc_index.tz_localize("UTC")
    else:
        utc_index = utc_index.tz_convert("UTC")
    if len(utc_index) == 0:
        return pd.Series(dtype=float, index=df.index, name="VWAP_D")

    broker_tz = _broker_calendar_timezone(utc_index[0].to_pydatetime())
    local_index = utc_index.tz_convert(broker_tz)
    session_dates = local_index.date
    prices = [observed_real(df[name]) for name in ("high", "low", "close")]
    weights = observed_volume(volume)
    valid = weights.notna()
    if df.attrs.get("require_vwap_session_start") and local_index[0].time() != time.min:
        # A truncated first day cannot establish the daily cumulative sum.
        # Later broker dates still start with an independent accumulator.
        valid &= session_dates != session_dates[0]
    for price in prices:
        valid &= price.notna()
    # On the original units even a finite VWAP can overflow the HLC sum,
    # the notional, or an integer volume cumsum. Accumulate each broker
    # day independently, dividing only once per observed prefix.
    values = []
    previous_day = None
    with localcontext() as ctx:
        ctx.prec = 50
        for day, high, low, close, size, observed in zip(session_dates, *prices, weights, valid, strict=True):
            if day != previous_day:
                previous_day = day
                notional = total = Decimal(0)
            if not observed:
                values.append(math.nan)
                continue
            weight = Decimal(str(size))
            notional += (Decimal(str(high)) + Decimal(str(low)) + Decimal(str(close))) * weight
            total += weight
            values.append(float(notional / (3 * total)) if total else math.nan)
    df.attrs["vwap_reset_calendar"] = "broker_server_day"
    return pd.Series(values, index=df.index, name="VWAP_D", dtype=float)


def _validate_ta_indicator_parameters(
    indicator: str,
    values: Dict[str, Any],
    *,
    available_rows: Optional[int] = None,
) -> None:
    """Reject invalid or impossible explicit rolling-window parameters."""
    for name, raw_value in values.items():
        if str(name).lower() not in _TA_PERIOD_PARAMETER_NAMES or (indicator, name) == ("quantile", "q"):
            continue  # The q of quantile is a share, that of cksp a number of bars.
        try:
            numeric = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(
                f"Indicator '{indicator}' parameter '{name}' must be greater than 0; "
                f"received {raw_value!r}."
            )
        if not numeric.is_integer():
            raise ValueError(
                f"Indicator '{indicator}' parameter '{name}' must be a whole "
                f"number of bars; received {raw_value!r}."
            )
        if available_rows is not None and numeric > available_rows:
            raise ValueError(
                f"Indicator '{indicator}' parameter '{name}' requests {raw_value} bars, "
                f"but only {available_rows} input rows are available. Request more history "
                "or use a shorter period."
            )
    if str(indicator or "").strip().lower() == "macd":
        # pandas-ta swaps reversed periods, including an omitted default.
        fast = values.get("fast", 12)
        slow = values.get("slow", 26)
        if fast >= slow:
            raise ValueError(
                f"Indicator 'macd' requires fast < slow; received fast={fast!r}, "
                f"slow={slow!r}."
            )


def _validate_indicator_choice(indicator: str, name: str, value: Any, *, talib: bool) -> None:
    """Reject unknown modes instead of allowing the backend to substitute its default."""
    choices = {
        ("decay", "kind"): ("linear", "exponential"),
        ("decay", "mode"): ("linear", "exp"),
    }.get((indicator, name))
    if name == "mamode":
        if talib:
            if indicator not in {"bbands", "apo", "ppo"}:
                raise ValueError(f"Indicator '{indicator}' requires talib=false to honor mamode.")
            choices = ("sma", "ema", "wma", "dema", "tema", "trima", "kama", "mama", "t3")
        elif indicator == "zlma":
            choices = ("dema", "ema", "hma", "linreg", "rma", "sma", "swma", "t3", "tema", "trima", "vidya", "wma")
        else:
            choices = tuple(pta.ma())
    if not choices or value not in choices:
        allowed = ", ".join(choices) if choices else "no compact values; omit this parameter"
        raise ValueError(f"Indicator '{indicator}' parameter '{name}' must be one of: {allowed}.")


def _prepare_ta_indicator_parameters(
    indicator: str,
    args: List[Any],
    kwargs: Dict[str, Any],
) -> tuple[Any, Dict[str, inspect.Parameter], Dict[str, Any]]:
    """Bind and validate explicit parameters without invoking an indicator."""
    lname = _normalize_ta_indicator_name(indicator)
    if limitation := candle_indicator_limitation(lname):
        raise ValueError(f"Indicator '{lname}' is unavailable for candle features. {limitation}")
    func = getattr(pta, lname, None)
    if not callable(func):
        raise ValueError(_format_unknown_ta_indicators_error([lname]))

    params = dict(inspect.signature(func).parameters)
    explicit = _canonicalize_ta_period_kwargs(lname, kwargs)
    ordered_names = [
        name
        for name, parameter in params.items()
        if name not in _INDICATOR_SERIES_NAMES
        and parameter.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    ]
    unknown = sorted(set(explicit) - set(ordered_names))
    if unknown:
        accepted_text = ", ".join(sorted(ordered_names)) or "no named parameters"
        raise ValueError(
            f"Indicator '{lname}' does not accept parameter(s): "
            f"{', '.join(unknown)}. Accepted named parameters: {accepted_text}."
        )

    remaining_names = [name for name in ordered_names if name not in explicit]
    if len(args) > len(remaining_names):
        raise ValueError(
            f"Indicator '{lname}' accepts at most {len(remaining_names)} positional "
            f"parameter(s); received {len(args)}."
        )
    for name, value in zip(remaining_names, args):
        explicit[name] = value

    for name, value in explicit.items():
        parameter = params[name]
        if parameter.annotation is str or str in get_args(parameter.annotation) or isinstance(parameter.default, str):
            _validate_indicator_choice(lname, name, value, talib=explicit.get("talib") is True)
            continue
        if isinstance(value, str):
            raise ValueError(f"Indicator '{lname}' parameter '{name}' must be a finite number.")
        boolean = (
            parameter.annotation is bool
            or bool in get_args(parameter.annotation)
            or isinstance(parameter.default, bool)
        )
        if boolean and not isinstance(value, bool):
            raise ValueError(f"Indicator '{lname}' parameter '{name}' requires true or false; received {value!r}.")
        if not boolean and isinstance(value, bool):
            raise ValueError(f"Indicator '{lname}' parameter '{name}' requires a number, not a boolean.")

    if lname == "donchian":  # One number is the length of both lines, not only of the lower one.
        lengths = {name: explicit[name] for name in ("lower_length", "upper_length") if name in explicit}
        if len(lengths) == 1:
            explicit.update(dict.fromkeys(("lower_length", "upper_length"), *lengths.values()))
    if lname == "bbands":
        length = explicit.setdefault("length", 20)  # as everybody expects, and not 5
        if length < 2:
            raise ValueError("Indicator 'bbands' length must be at least 2.")
        ddof = explicit.get("ddof", 0)
        if not isinstance(ddof, int) or not 0 <= ddof < length:
            raise ValueError("Indicator 'bbands' ddof must be a whole number from 0 to length - 1.")
        if ddof and explicit.get("talib"):
            raise ValueError("TA-Lib bbands requires ddof=0. Use talib=false for other values.")
    positive = {"bbands": "std", "supertrend": "multiplier", "roc": "scalar", "rsi": "scalar"}.get(lname)
    if positive and explicit.get(positive, 1) <= 0:
        raise ValueError(f"Indicator '{lname}' parameter '{positive}' must be greater than 0.")
    if lname == "rsi" and explicit.get("talib") and explicit.get("drift", 1) != 1:
        raise ValueError("TA-Lib RSI requires drift=1. Set talib=false for other drift values.")
    if lname == "slope" and explicit.get("as_angle") is False:
        # The backend treats the presence of any bool as enabling angles.
        explicit.pop("as_angle")
    if explicit.get("talib") is True and not indicator_engine_provenance()["talib"]["available"]:
        raise ValueError(f"Indicator '{lname}' requested talib=true, but TA-Lib is unavailable.")
    offset = explicit.get("offset", 0)
    if offset < 0 or int(offset) != offset:
        raise ValueError(f"Indicator '{lname}' offset must be a nonnegative whole number of bars; negative offsets require future data.")
    noncausal_parameter = _NONCAUSAL_OPTIONS.get(lname)
    if noncausal_parameter:
        if explicit.get(noncausal_parameter, False):
            raise ValueError(f"Indicator '{lname}' requires {noncausal_parameter}=false; true places future-dependent values on earlier candles.")
        explicit[noncausal_parameter] = False
    return func, params, explicit


def whole_numbers(text: Optional[str]) -> str:
    """Write whole numbers in a request or a name without decimals: 20 instead of 20.0."""
    return re.sub(r"(?<![\d.])([+-]?\d+)\.0(?!\d)", r"\1", str(text or "").strip())


def shown_column(column: str) -> str:
    """The name of an indicator column in answers: rsi_14 for RSI_14, bbl_20_2 for BBL_20_2.0."""
    name = re.sub(r"^ATRr_", "ATR_", str(column or ""))
    return whole_numbers(re.sub(r"^MACD([a-z])_", r"MACD_\1_", name)).replace(".", "_").lower()


def _assign_indicator_result(df: pd.DataFrame, output: Any, indicator: str) -> List[str]:
    """Add the columns of an indicator to the bars. Returns their names, also if another one gave the same values."""
    if isinstance(output, pd.Series):
        output = output.to_frame(name=output.name or indicator)
    if not isinstance(output, pd.DataFrame) or output.empty:
        raise ValueError(f"Indicator '{indicator}' returned no usable output (type={type(output).__name__}).")
    # pandas-ta-classic's TD Sequential rebuilds a default index internally.
    # It is positional only when every input candle has a corresponding row.
    if indicator == "td_seq" and output.index.equals(pd.RangeIndex(len(df))):
        output = output.set_axis(df.index)
    # Some indicators omit a leading warmup. A shifted or unrelated clock
    # would otherwise be silently reindexed to missing or incorrect candles.
    if not output.index.is_unique or not output.index.equals(df.index[-len(output):]):
        raise ValueError(f"Indicator '{indicator}' output does not align with the input candle index.")
    if not output.columns.is_unique:
        raise ValueError(f"Indicator '{indicator}' returned two columns of the same name.")
    existing = {str(name).casefold(): name for name in df.columns}
    names = []
    for name in output.columns:
        known = existing.get(str(name).casefold())
        values = output[name].reindex(df.index)
        if known is None:
            df[name] = values
        elif not df[known].equals(values):
            raise ValueError(
                f"Indicator '{indicator}' has other values in the column {str(name).lower()} than another one of this "
                "request. Ask for them separately."
            )
        names.append(name if known is None else known)
    return names


def _apply_ta_indicators(df: pd.DataFrame, ti_spec: str) -> List[str]:  # noqa: C901
    """Apply indicators specified by ti_spec to df in-place, return list of added column names."""
    added_cols: List[str] = []
    if not ti_spec:
        return added_cols
    unknown_indicators = _find_unknown_ta_indicators(ti_spec)
    if unknown_indicators:
        raise ValueError(_format_unknown_ta_indicators_error(unknown_indicators))
    specs = _parse_ti_specs(ti_spec)
    prepared_specs = []
    for name, args, kwargs in specs:
        lname = _normalize_ta_indicator_name(name)
        if lname == "vwap":
            if args or kwargs:
                raise ValueError(
                    "Indicator 'vwap' uses the broker-server daily session and "
                    "does not accept parameters."
                )
            prepared_specs.append((lname, None, {}, {}))
            continue
        func, params, explicit = _prepare_ta_indicator_parameters(
            lname,
            args,
            kwargs,
        )
        prepared_specs.append((lname, func, params, explicit))
    needs_volume = any(name == "vwap" or "volume" in params for name, _, params, _ in prepared_specs)
    preflight_volume = _resolve_indicator_volume_series(df, record_source=False) if needs_volume else None
    for lname, _func, params, explicit in prepared_specs:
        if lname == "vwap":
            missing = [
                column for column in ("high", "low", "close") if column not in df.columns
            ]
            if preflight_volume is None:
                missing.append("volume")
            if missing:
                raise ValueError(
                    _format_missing_indicator_columns(
                        "vwap",
                        required=["high", "low", "close", "volume"],
                        missing=missing,
                        available=list(df.columns),
                    )
                )
            continue
        _resolve_indicator_series_inputs(
            df,
            lname,
            params,
            volume_series=preflight_volume,
        )
        _validate_ta_indicator_parameters(
            lname,
            explicit,
            available_rows=len(df),
        )
    # Many TA funcs expect a DatetimeIndex
    original_index = df.index
    try:
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                epoch_source = df['__epoch'] if '__epoch' in df.columns else df['time']
                df.index = pd.to_datetime(epoch_source, unit='s', utc=True)
            except Exception:
                try:
                    df.index = pd.to_datetime(df['time'])
                except Exception:
                    pass
        df.attrs.pop("indicator_volume_source", None)
        volume_series = _resolve_indicator_volume_series(df) if needs_volume else None
        inputs_by_column = {}
        for lname, func, params, explicit in prepared_specs:
            if lname == "vwap":
                missing = [
                    column for column in ("high", "low", "close") if column not in df.columns
                ]
                if volume_series is None:
                    missing.append("volume")
                if missing:
                    raise ValueError(
                        _format_missing_indicator_columns(
                            "vwap",
                            required=["high", "low", "close", "volume"],
                            missing=missing,
                            available=list(df.columns),
                        )
                    )
                added_cols += _assign_indicator_result(
                    df, _broker_session_vwap(df, volume=volume_series).rename("VWAP_D"), lname,
                )
                inputs_by_column["VWAP_D"] = ("high", "low", "close", df.attrs["indicator_volume_source"])
                continue
            try:
                series_inputs = _resolve_indicator_series_inputs(
                    df,
                    lname,
                    params,
                    volume_series=volume_series,
                )
                # Prepare keyword arguments safely. Passing resolved series by
                # name avoids binding collisions for multi-series indicators
                # such as supertrend(high, low, close, ...).
                call_kwargs = dict(explicit)
                if lname == "hvol" and "annualization" not in explicit:
                    call_kwargs["annualization"] = _daily_bars_per_year(df.index)
                if lname in {"rsi", "roc"} and explicit.get("talib") is True:
                    # TA-Lib has no scale. Some versions of the library ignore it, others then do without TA-Lib.
                    call_kwargs.pop("scalar", None)
                for series_name, series_value in series_inputs.items():
                    if series_name not in call_kwargs:
                        call_kwargs[series_name] = series_value

                # Call once with the signature-derived argument mapping. Retrying with
                # different bindings can silently change indicator semantics.
                try:
                    out = func(**call_kwargs)
                except Exception as exc:
                    raise ValueError(f"Indicator '{lname}' failed: {exc}") from exc
                if lname == "ichimoku" and isinstance(out, tuple) and len(out) == 2:
                    # The second frame is projected beyond the observed candle
                    # index. Candle features contain observed-time components.
                    out = out[0]
                if out is None:
                    raise ValueError(
                        f"Indicator '{lname}' returned no output for the supplied data and parameters."
                    )
                if lname in {"rsi", "roc"}:
                    scalar = explicit.get("scalar", 100)
                    uses_talib = explicit.get("talib") is True
                    column = str(out.name)
                    df.attrs.setdefault("indicator_backends", {})[column] = (
                        "talib" if uses_talib else "pandas-ta-classic"
                    )
                    if uses_talib and scalar != 100:
                        out = out * (scalar / 100)
                    if lname == "rsi":
                        df.attrs.setdefault("rsi_scales", {})[column] = scalar
                if lname == "td_seq" and "__epoch" in df:
                    first = 4 + explicit.get("offset", 0)
                    df.attrs["td_first_epoch"] = df["__epoch"].iloc[first] if first < len(df) else math.inf
                new_cols = _assign_indicator_result(df, out, lname)
            except ValueError:
                raise
            except Exception as apply_exc:
                # Surface unexpected apply failures instead of silently omitting columns.
                logger.warning(
                    "Indicator %s failed while applying output: %s",
                    lname,
                    apply_exc,
                    exc_info=True,
                )
                raise ValueError(
                    f"Indicator '{lname}' produced unusable output: {apply_exc}"
                ) from apply_exc
            inputs = tuple(
                df.attrs["indicator_volume_source"] if name == "volume" else name.removesuffix("_")
                for name in series_inputs
            )
            inputs_by_column.update(dict.fromkeys(new_cols, inputs))
            added_cols.extend(new_cols)
    finally:
        if original_index is not None:
            df.index = original_index
    df.attrs["indicator_inputs"] = inputs_by_column
    df.attrs["indicator_uses_talib"] = any(
        explicit.get("talib") is True or (name == "cdl_pattern" and pta.Imports.get("talib"))
        for name, _, _, explicit in prepared_specs
    )
    return list(dict.fromkeys(added_cols))


_RECURSIVE_WARMUP_MULTIPLIER = 25
_FINITE_WINDOW_WARMUP_MULTIPLIER = 3
# Each value of these depends on the one before it, so they settle slowly. Measured on 9,000 bars of five markets with
# periods up to four times the default: the newest value of all others is within 0.01 standard deviations of the value
# from the whole history. Running totals such as obv depend on their first bar for good.
_RECURSIVE_INDICATORS = frozenset(
    {
        "aberration", "adx", "adxr", "atr", "dema", "dm", "dx", "efi", "ema", "ht_dcphase", "ht_sine", "inertia",
        "kama", "kc", "kvo", "macdext", "mcgd", "minus_dm", "natr", "pgo", "plus_dm", "pvo", "qqe", "rma", "rsi",
        "rsx", "rvi", "smi", "stc", "stochrsi", "supertrend", "t3", "tema", "thermo", "trix", "trixh", "tsi", "vidya",
    }
)


def _estimate_warmup_bars(ti_spec: Optional[str]) -> int:
    if not ti_spec:
        return 0
    max_warmup = 0
    specs = _parse_ti_specs(ti_spec)
    for name, args, kwargs in specs:
        lname = _normalize_ta_indicator_name(name)
        if lname == "vwap" or not _is_available_ta_indicator(lname):
            max_warmup = max(max_warmup, 50 * _FINITE_WINDOW_WARMUP_MULTIPLIER)
            continue
        # Bind exactly as the calculation will, including a positional
        # argument following explicit named parameters.
        _, _, explicit = _prepare_ta_indicator_parameters(lname, args, kwargs)
        _validate_ta_indicator_parameters(lname, explicit)
        periods = [int(v) for k, v in explicit.items() if k in _TA_PERIOD_PARAMETER_NAMES]
        warm = max(periods, default=0)
        multiplier = _FINITE_WINDOW_WARMUP_MULTIPLIER
        if lname == "sma":
            warm = int(explicit.get("length", 14))
        elif lname in _RECURSIVE_INDICATORS:
            warm = max(warm, int(explicit.get("length", 14)))
            multiplier = _RECURSIVE_WARMUP_MULTIPLIER
        elif lname == "macd":
            warm = max(int(explicit.get("slow", 26)), int(explicit.get("signal", 9)))
            multiplier = _RECURSIVE_WARMUP_MULTIPLIER
        elif lname == "stoch":
            warm = sum(int(explicit.get(k, default)) for k, default in (("k", 14), ("d", 3), ("smooth_k", 3)))
        elif lname == "bbands":
            warm = int(explicit.get("length", 20))
        elif lname == "vfi":
            warm = max(int(explicit.get("length", 130)), 50)
        else:
            warm = max(warm, 50)
        candidate = max(warm * multiplier, 50) + int(explicit.get("offset", 0))
        if candidate > max_warmup:
            max_warmup = candidate
    return max_warmup
