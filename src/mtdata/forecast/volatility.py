"""Forecast how much a price will move.

``forecast_volatility`` loads closed bars, hands their returns to an estimator and
describes the result. The estimators are in ``volatility_models``; the methods with
their parameters and defaults are in ``volatility_catalog``.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..services.data_service.candles import fetch_history_frame
from ..services.data_service.query import (
    _parse_fetch_datetime_arg,
    bar_completion_cutoff,
)
from ..shared.constants import (
    CALENDAR_TIMEFRAMES,
    LONGEST_CLOSURE_SECONDS,
    MAX_HISTORY_BARS,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ..shared.schema import DenoiseSpec, DetailLiteral, TimeframeLiteral
from ..shared.validators import (
    invalid_timeframe_error,
    unsupported_timeframe_seconds_error,
)
from ..utils.bar_completion import closed_bar_count
from ..utils.coercion import exact_integer, finite_real, round_significant
from ..utils.denoise import apply_denoise, effective_denoise_base_col
from ..utils.denoise import normalize_denoise_spec as _normalize_denoise_spec
from ..utils.freshness import completed_bar_freshness_fields
from ..utils.mt5 import broker_now_epoch
from ..utils.time import (
    _format_time_minimal,
    bar_close_epoch,
    format_epoch_utc,
    lies_in_the_future,
)
from ..utils.time_of_day import broker_clock, next_openings
from ..utils.utils import _parse_end_datetime, _parse_start_datetime, parse_kv_or_json
from .common import (
    _normalize_weights,
    describe_forecast_calendar_treatment,
    log_returns_from_prices,
    next_times_from_last,
    trades_on_weekends,
    uses_exchange_intraday_projection,
)
from .common import annualization_context as _annualization_context
from .forecast_registry import ForecastRegistry
from .forecast_validation import (
    finite_forecast_array,
    observed_volatility,
    zero_phase_note,
)
from .requests import (
    DEFAULT_VOLATILITY_PROXY,
    MAX_FORECAST_HORIZON,
    VOLATILITY_METHODS,
    VOLATILITY_PROXY_METHODS,
    VOLATILITY_PROXY_VALUES,
    VolatilityProxyLiteral,
    volatility_lookback,
)
from .series_traits import default_seasonality
from .volatility_catalog import (
    GARCH_METHODS,
    GARCH_MIN_RETURNS,
    RANGE_METHODS,
    describe_methods,
    har_lookback_error,
    listed_methods,
    method_params,
    method_settings,
    unknown_method_error,
    unknown_params_error,
)
from .volatility_evidence import (
    VOLATILITY_DIGEST_ALGORITHM,
    VOLATILITY_DIGEST_ENCODING,
    VOLATILITY_INPUT_EVIDENCE_SCHEMA_VERSION,
    build_array_evidence,
    build_volatility_input_evidence,
    garch_fit_diagnostics,
)
from .volatility_models import (
    decay_weights,
    fit_garch,
    garch_path,
    garch_scale,
    har_bars_needed,
    har_forecast,
    highest_average,
    history_bars,
    proxy_series,
    range_variances,
    realized_kernel_variance,
    recency_weights,
    short_openings,
    usual_variances,
    variance_left,
    yang_zhang_inputs,
    yang_zhang_variance,
)

try:
    from arch import arch_model as _arch_model  # type: ignore
    _ARCH_AVAILABLE = True
except Exception:
    _ARCH_AVAILABLE = False

_DAY = 86_400
_FEWEST_BARS = 6
_FEWEST_PROXY_RETURNS = 10
# Returns below which an average is called rough, and those that a default window needs.
_ROUGH_BELOW = 100
_SHORTEST_DEFAULT_WINDOW = 20
# Latest returns that the general forecasters are fitted to. With a season SARIMA takes
# seconds even for few of them, and the time grows steeply with the length of the season.
_PROXY_RETURNS = 2_000
_SEASONAL_SARIMA_RETURNS = 300
_DEFAULT_SARIMA_SEASON = 24
_LONGEST_SARIMA_SEASON = 60

# Bars of the requested timeframe that HAR-RV reads to find where the forecast starts.
_GRID_BARS = 3

_RATES_CACHE: ContextVar[
    Optional[Dict[tuple[Any, ...], tuple[int, Any]]]
] = ContextVar("mtdata_volatility_rates_cache", default=None)
# Bars by symbol and timeframe.
_LOADED_BARS: ContextVar[Optional[Mapping[tuple[str, str], pd.DataFrame]]] = ContextVar(
    "mtdata_volatility_loaded_bars", default=None
)


@contextmanager
def volatility_rates_cache() -> Iterator[None]:
    """Reuse candle supersets within one explicit volatility workload."""
    if _RATES_CACHE.get() is not None:
        yield
        return
    token = _RATES_CACHE.set({})
    try:
        yield
    finally:
        _RATES_CACHE.reset(token)


@contextmanager
def loaded_volatility_bars(symbol: str, frames: Mapping[str, pd.DataFrame]) -> Iterator[None]:
    """Let forecasts as of a past time use bars that are already loaded, by timeframe.

    Repeated forecasts spend nearly all of their time on loading the same bars. A forecast that needs earlier bars than
    these still loads its own, unless the attribute ``no_older_bars`` says that MT5 has none, or that nobody needs them.
    """
    token = _LOADED_BARS.set({(symbol, timeframe): frame for timeframe, frame in frames.items()})
    try:
        yield
    finally:
        _LOADED_BARS.reset(token)


def _loaded_bars_until(symbol: str, timeframe: str, as_of: str, count: int) -> Optional[pd.DataFrame]:
    """The newest ``count`` loaded bars that had closed by then, or None if MT5 may have more than are loaded."""
    frame = (_LOADED_BARS.get() or {}).get((symbol, timeframe))
    parsed = None if frame is None else _parse_fetch_datetime_arg(as_of, timeframe=timeframe, end_bound=True)[0]
    if frame is None or parsed is None:
        return None
    closed = closed_bar_count(frame["time"], timeframe, bar_completion_cutoff(as_of, parsed).timestamp())
    if closed < count and not frame.attrs.get("no_older_bars"):
        return None
    bars = frame.iloc[max(0, closed - count):closed].reset_index(drop=True)
    bars.attrs = {key: value for key, value in frame.attrs.items() if key == "warnings"}
    return bars


def get_volatility_methods_data() -> Dict[str, Any]:
    """Return the volatility methods with their parameters, defaults and requirements."""
    return describe_methods(arch_available=_ARCH_AVAILABLE)


class _Failure(Exception):
    """A forecast that cannot be made, with the answer for the user."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        super().__init__(str(payload.get("error")))
        self.payload = {"success": False, **payload}


def _failure(error: str, code: Optional[str] = None, **details: Any) -> _Failure:
    return _Failure({"error": error, **({"error_code": code} if code else {}), **details})


@dataclass(frozen=True)
class _Request:
    """A checked request. ``given`` names the parameters that the user set."""

    symbol: str
    timeframe: str
    horizon: int
    method: str
    settings: Dict[str, Any]
    given: frozenset[str]
    proxy: Optional[str]
    as_of: Optional[str]
    start: Optional[str]
    end: Optional[str]
    denoise: Optional[Dict[str, Any]]
    denoise_columns_given: bool
    detail: str

    @property
    def seconds(self) -> int:
        return int(TIMEFRAME_SECONDS[self.timeframe])

    @property
    def live(self) -> bool:
        return self.as_of is None and self.end is None


@dataclass
class _Inputs:
    """Bars in use, and how large each return usually is at its time of day."""

    frame: pd.DataFrame
    timeframe: str
    columns: Dict[str, str]
    raw_columns: Dict[str, str]
    times: np.ndarray
    returns: np.ndarray
    usual: np.ndarray
    ahead: np.ndarray
    adjusted: bool
    warnings: List[str]
    last_open: float  # of the last closed bar of the requested timeframe

    @property
    def typical_returns(self) -> np.ndarray:
        """Returns as they would be if every hour were an average one, without extremes."""
        return self.returns / np.sqrt(self.usual)

    @property
    def scaled(self) -> bool:
        """Whether returns are divided by a usual size, which is learned from all bars."""
        return bool((self.usual != 1).any())

    def first_used(self, returns: int) -> int:
        """First bar behind an estimate."""
        return 0 if self.scaled else len(self.returns) - returns

    def prices(self) -> List[np.ndarray]:
        return [self.frame[column].to_numpy(dtype=float) for column in self.columns.values()]


@dataclass
class _Estimate:
    """Variance of each coming bar at an average time of day, and how it was found."""

    path: np.ndarray
    used: int  # latest returns that it was made from
    params_used: Dict[str, Any]
    evidence: Dict[str, Any]
    details: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _checked_proxy(method: str, proxy: Any) -> Optional[str]:
    """Return the proxy to model, or explain what is wrong with it."""
    if method not in VOLATILITY_PROXY_METHODS:
        if proxy is None:
            return None
        if method != "ensemble":
            raise _failure(
                f"Direct volatility method '{method}' does not accept proxy. "
                "Omit proxy or use arima, sarima, ets, or theta."
            )
    choices = list(VOLATILITY_PROXY_VALUES)
    name = str(proxy or DEFAULT_VOLATILITY_PROXY).strip().lower()
    if name not in choices:
        raise _failure(
            f"Unsupported proxy: {proxy}. Use --proxy {'|'.join(choices)}.",
            "invalid_volatility_proxy", method=method, valid_proxies=choices,
            remediation=f"Retry forecast_volatility_estimate with --proxy {', '.join(choices[:-1])}, or {choices[-1]}.",
        )
    return name


def _read_request(  # noqa: PLR0913
    *, symbol: str, timeframe: str, horizon: Any, method: Any, proxy: Any, params: Any, lookback: Any,
    as_of: Optional[str], start: Optional[str], end: Optional[str], denoise: Any, detail: Any,
) -> _Request:
    """Check a request before any price is read."""
    try:
        steps = exact_integer(horizon)
    except ValueError:
        steps = 0
    if not 1 <= steps <= MAX_FORECAST_HORIZON:
        raise _failure(f"Volatility horizon must be an integer between 1 and {MAX_FORECAST_HORIZON}.")
    if timeframe not in TIMEFRAME_MAP:
        raise _failure(invalid_timeframe_error(timeframe, TIMEFRAME_MAP))
    if not TIMEFRAME_SECONDS.get(timeframe):
        raise _failure(unsupported_timeframe_seconds_error(timeframe))
    name = str(method).strip().lower()
    if name not in VOLATILITY_METHODS:
        raise _Failure(unknown_method_error(method))
    if name in GARCH_METHODS and not _ARCH_AVAILABLE:
        raise _failure(f"{name} requires 'arch' package.", "missing_dependency", requires=["arch"])
    given = dict(parse_kv_or_json(params))
    if problem := har_lookback_error(name, given, lookback) or unknown_params_error(name, given):
        raise _Failure(problem)
    # Tuning and backtests know the proxy as one of the params, and what they recommend has to work here, too.
    own_proxy = given.pop("proxy", None) or proxy
    if proxy and str(proxy).strip().lower() != str(own_proxy).strip().lower():
        raise _failure(f"proxy={proxy} contradicts the proxy={own_proxy} in params. Give it once.", "invalid_volatility_proxy")
    checked_proxy = _checked_proxy(name, own_proxy)
    try:
        bars = volatility_lookback(lookback, given.pop("lookback", None))
        if bars is not None:
            if bars < _FEWEST_BARS:
                raise ValueError(f"Volatility lookback must be at least {_FEWEST_BARS} bars.")
            given["lookback"] = bars
        settings = method_settings(name, given)
    except ValueError as exc:
        raise _failure(str(exc)) from exc
    columns_given = isinstance(denoise, dict) and denoise.get("columns") is not None
    try:
        denoise = _normalize_denoise_spec(denoise, default_when="pre_ti")
    except Exception as exc:
        raise _failure(f"Invalid denoise specification: {exc}") from exc
    if denoise and name in RANGE_METHODS and not columns_given:
        denoise = {**denoise, "columns": "ohlc"}
    return _Request(
        symbol=symbol, timeframe=timeframe, horizon=steps, method=name, settings=settings,
        given=frozenset(key for key, value in given.items() if value is not None), proxy=checked_proxy,
        as_of=as_of, start=start, end=end, denoise=denoise or None, denoise_columns_given=columns_given,
        detail=str(detail or "compact").strip().lower(),
    )


def _snapshot_volatility_raw_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> Dict[str, str]:
    """Keep private pre-denoise values available for full-detail digests."""
    snapshots: Dict[str, str] = {}
    for column in columns:
        if column not in frame.columns:
            continue
        snapshot = f"_mtdata_volatility_raw_{column}"
        frame[snapshot] = pd.to_numeric(frame[column], errors="coerce")
        snapshots[str(column)] = snapshot
    return snapshots


def _volatility_denoise_application(
    frame: pd.DataFrame,
    spec: Any,
) -> Optional[Dict[str, Any]]:
    if not isinstance(spec, dict) or not spec:
        return None
    application = frame.attrs.get("denoise_last_application")
    if not isinstance(application, dict):
        return {
            "status": "not_attested",
            "added_columns": [],
            "overwrote_columns": [],
            "warnings": [],
        }
    added = [str(value) for value in application.get("added_columns") or []]
    overwritten = [str(value) for value in application.get("overwrote_columns") or []]
    warnings_out = [str(value) for value in frame.attrs.get("denoise_warnings") or []]
    return {
        "status": "applied" if added or overwritten else "not_applied",
        "added_columns": added,
        "overwrote_columns": overwritten,
        "ohlc_geometry_repaired_rows": int(
            application.get("ohlc_geometry_repaired") or 0
        ),
        "warnings": warnings_out,
    }


def _range_error(start: Optional[str], end: Optional[str]) -> Optional[str]:
    """Explain why a time range cannot hold any history."""
    first = _parse_start_datetime(start) if start else None
    if start and first is None:
        return "Invalid start time."
    last = _parse_end_datetime(end) if end else None
    if end and last is None:
        return "Invalid end time."
    if first is not None and lies_in_the_future(first):
        return "start must not be in the future."
    if end:
        # A date as the end covers the whole day, which may still be running.
        end_from = _parse_start_datetime(end)
        if end_from is not None and lies_in_the_future(end_from):
            return "end must not be in the future."
    if first is not None and last is not None and first > last:
        return "start must be before or equal to end."
    return None


def _fetch_mt5_rates_guarded(
    symbol: str,
    mt5_timeframe: Any,
    count: int,
    *,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    timeframe: Optional[str] = None,
    since: Optional[float] = None,
) -> tuple[Optional[Any], Optional[str]]:
    """Load the newest ``count`` closed bars, but none before ``start`` or the epoch ``since``.

    Returns the bars, or None and the reason.
    """
    if as_of and (start or end):
        return None, "as_of cannot be combined with start/end."
    if problem := _range_error(start, end):
        return None, problem
    if as_of and (loaded := _loaded_bars_until(symbol, str(timeframe), as_of, count)) is not None:
        return loaded, None
    if since is not None:
        first = _parse_fetch_datetime_arg(start, timeframe=timeframe)[0] if start else None
        start = format_epoch_utc(since if first is None else max(since, first.timestamp()))
        as_of, end = None, as_of or end
    cache = _RATES_CACHE.get()
    key = tuple(str(part or "") for part in (symbol, mt5_timeframe, as_of, start, end, timeframe))
    cached = cache.get(key) if cache is not None else None
    if cached is not None and cached[0] >= count:
        return cached[1][-count:], None
    try:
        rates = fetch_history_frame(
            symbol, str(timeframe), count, as_of, start=start, end=end, include_incomplete=False,
            range_selection="last_n" if start else None,
        )
    except (RuntimeError, ValueError) as exc:
        return None, str(exc)
    if cache is not None and rates is not None:
        cache[key] = (count, rates)
    return rates, None


def _requested_timeframe_grid_anchor(
    symbol: str,
    mt5_timeframe: Any,
    *,
    timeframe: str,
    as_of: Optional[str] = None,
    end: Optional[str] = None,
) -> tuple[Optional[float], Optional[str]]:
    """Find when the last closed bar of the requested timeframe opened."""
    rates, problem = _fetch_mt5_rates_guarded(
        symbol, mt5_timeframe, _GRID_BARS, as_of=as_of, end=end, timeframe=timeframe,
    )
    if problem:
        return None, problem
    try:
        opened = pd.to_numeric(pd.DataFrame(rates)["time"], errors="coerce").dropna()
        return float(opened.iloc[-1]), None
    except (IndexError, KeyError, TypeError, ValueError):
        return None, f"MT5 returned no usable {timeframe} bars."


def _first_needed(request: _Request, timeframe: str) -> Optional[float]:
    """When the history of HAR-RV begins. Its days hold far fewer bars of a stock than of a market that never closes."""
    if request.method != "har_rv":
        return None
    newest, _problem = _requested_timeframe_grid_anchor(
        request.symbol, TIMEFRAME_MAP[timeframe], timeframe=timeframe, as_of=request.as_of, end=request.end,
    )
    return None if newest is None else newest - request.settings["days"] * _DAY


def _read_bars(request: _Request, timeframe: str, count: int) -> pd.DataFrame:
    """Load at most ``count`` closed bars, or explain why there are none."""
    wanted = {"start": request.start, "end": request.end}
    count = min(count, MAX_HISTORY_BARS)
    rates, problem = _fetch_mt5_rates_guarded(
        request.symbol, TIMEFRAME_MAP[timeframe], count,
        as_of=request.as_of, start=request.start, end=request.end, timeframe=timeframe,
        since=_first_needed(request, timeframe),
    )
    if problem and "must not be in the future" in problem.lower():
        raise _failure(
            problem, "forecast_range_in_future", requested_range=wanted,
            remediation="Correct the time range or its timezone, so that it ends at or before the current UTC time.",
        )
    if problem:
        raise _failure(problem)
    found = 0 if rates is None else len(rates)
    if found < _FEWEST_BARS:
        ranged = bool(request.start or request.end)
        raise _failure(
            f"Not enough closed {timeframe} bars are available for {request.symbol}"
            f"{' in the requested range' if ranged else ''}.",
            "no_data_for_range" if ranged else "insufficient_history",
            requested_range=wanted, data_timeframe=timeframe, observed_bars=found, minimum_bars=_FEWEST_BARS,
            remediation=(
                "Choose a range in which the market was open, and check its timezone." if ranged
                else "Open the symbol's chart in MT5 to download more history, or use a shorter timeframe."
            ),
        )
    frame = pd.DataFrame(rates).iloc[-count:].reset_index(drop=True)
    frame.attrs = dict(getattr(rates, "attrs", None) or {})
    return frame


def _short_history(request: _Request, needed: int, available: int, remedy: str) -> _Failure:
    return _failure(
        f"{request.method} needs at least {needed} returns, but only {available} are available. {remedy}",
        "insufficient_history",
        details={
            "method": request.method, "parameter": "days" if request.method == "har_rv" else "lookback",
            "returns_used": int(available), "required_minimum_returns": int(needed),
        },
        remediation=remedy,
    )


def _no_movement(request: _Request, bars: int) -> _Failure:
    return _failure(
        f"The price of {request.symbol} did not change in the last {bars} bars, so its volatility cannot be forecast.",
        "no_price_movement",
        remediation="Check that the symbol is still traded, or choose a period in which it was.",
    )


def _clean_inputs(
    request: _Request, frame: pd.DataFrame, names: Sequence[str],
) -> tuple[pd.DataFrame, Dict[str, str], Dict[str, str]]:
    """Denoise the prices if asked to, and drop bars without usable ones.

    Returns the bars, the column in use for each price, and the column with its original.
    """
    raw = _snapshot_volatility_raw_columns(frame, names)
    if missing := [name for name in names if name not in raw]:
        raise _failure(f"The bars of {request.symbol} have no {', '.join(missing)} prices.")
    if request.denoise:
        try:
            apply_denoise(frame, request.denoise)
        except Exception as exc:
            raise _failure(
                f"Denoising failed: {exc}", "volatility_denoise_failed", denoise_used=request.denoise,
                denoise_application=_volatility_denoise_application(frame, request.denoise),
                remediation="Correct or remove the denoise settings.",
            ) from exc
    columns = {name: effective_denoise_base_col(frame, request.denoise, base_col=name) for name in names}
    values = frame[["time", *columns.values(), *raw.values()]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(values).all(axis=1) & (values[:, 1:] > 0).all(axis=1)
    return frame.loc[usable].reset_index(drop=True), columns, raw


def _har_timeframe(request: _Request) -> str:
    """Timeframe of the short bars that HAR-RV measures variance with."""
    asked = request.settings["rv_timeframe"]
    if asked is None:
        # For days, M15 bars did as well as M5 bars on 490 past dates of seven symbols (error -0.9 to +0.7%), and a test
        # of two years needs only a third as many of them.
        return "M15" if request.seconds >= _DAY else "M5" if request.seconds >= TIMEFRAME_SECONDS["M5"] else "M1"
    name = str(asked).strip().upper()
    if name not in TIMEFRAME_MAP:
        raise _failure(f"Invalid rv_timeframe: {name}")
    if name in CALENDAR_TIMEFRAMES:
        raise _failure(
            f"HAR-RV rv_timeframe must be intraday; {name} is a calendar/session timeframe.",
            "har_rv_intraday_timeframe_required",
            remediation="Use an intraday rv_timeframe such as M5, M15, or H1.",
        )
    if TIMEFRAME_SECONDS[name] > request.seconds:
        raise _failure(
            f"HAR-RV rv_timeframe {name} must not be longer than the requested timeframe {request.timeframe}.",
            "har_rv_timeframe_too_long", remediation="Omit rv_timeframe, or choose a shorter one.",
        )
    return name


def _bars_to_load(request: _Request, timeframe: str) -> int:
    """Bars that show both the current level and how each hour usually behaves.

    For HAR-RV, as many as its days would have if the market never closed, until a moment after a long holiday.
    """
    settings, seconds = request.settings, int(TIMEFRAME_SECONDS[timeframe])
    if request.method == "har_rv":
        return max(_FEWEST_BARS, (settings["days"] * _DAY + LONGEST_CLOSURE_SECONDS) // seconds) + 1
    if settings["lookback"] is not None:
        return settings["lookback"]
    returns = max(settings.get("window") or 0, settings.get("fit_bars") or 0, _bootstrap_returns(request))
    return max(history_bars(seconds), returns + 1)


def volatility_bars_needed(
    *, symbol: str, timeframe: str, horizon: int, method: str, params: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    """Bars of each timeframe that one forecast loads. Empty if it would be refused."""
    context = {
        "symbol": symbol, "timeframe": timeframe, "horizon": horizon, "proxy": None, "lookback": None, "as_of": None,
        "start": None, "end": None, "denoise": None, "detail": "compact",
    }
    needed: Dict[str, int] = {}
    try:
        whole = _read_request(method=method, params=params, **context)
        parts = [whole]
        if whole.method == "ensemble":
            parts = [
                _read_request(method=name, params=own, **context) for name, own in _ensemble_components(whole).items()
            ]
        for part in parts:
            read = {part.timeframe: _bars_to_load(part, part.timeframe)}
            if part.method == "har_rv":
                source = _har_timeframe(part)
                read = {part.timeframe: _GRID_BARS, source: _bars_to_load(part, source)}
            for name, count in read.items():
                needed[name] = max(count, needed.get(name, 0))
    except _Failure:
        return {}
    return needed


def _bootstrap_returns(request: _Request) -> int:
    """Returns that EGARCH needs, because it draws the coming shocks from past ones."""
    return max(101, 5 * request.horizon + 2) if request.method.startswith("egarch") and request.horizon > 1 else 0


def _missing_days(request: _Request, frame: pd.DataFrame, timeframe: str) -> List[str]:
    """Say so if HAR-RV learns from clearly fewer days than it should."""
    days, covered = request.settings["days"], float(np.ptp(frame["time"])) / _DAY
    if request.start or covered >= 0.9 * days:
        return []
    found = f"har_rv learned from only {covered:.0f} of {days} days of {timeframe} bars, because"
    if len(frame) < 0.9 * MAX_HISTORY_BARS:
        return [f"{found} no older ones are available."]
    if "days" not in request.given:
        return []  # The default means as far back as possible.
    return [f"{found} one forecast loads at most {MAX_HISTORY_BARS:,}. A longer rv_timeframe reaches further back."]


def _load(request: _Request) -> _Inputs:
    """Load the bars, and learn how much the price usually moves at each hour."""
    har = request.method == "har_rv"
    timeframe = _har_timeframe(request) if har else request.timeframe
    seconds = int(TIMEFRAME_SECONDS[timeframe])
    frame = _read_bars(request, timeframe, _bars_to_load(request, timeframe))
    warnings = [str(text) for text in frame.attrs.get("warnings") or []]
    names = ("open", "high", "low", "close") if request.method in RANGE_METHODS else ("close",)
    frame, columns, raw_columns = _clean_inputs(request, frame, names)
    if har and len(frame):
        opened = frame["time"].to_numpy(dtype=float)
        frame = frame.loc[opened >= opened[-1] - request.settings["days"] * _DAY].reset_index(drop=True)
        warnings += _missing_days(request, frame, timeframe)
    if len(frame) < _FEWEST_BARS:
        raise _short_history(request, _FEWEST_BARS - 1, max(0, len(frame) - 1), "Use more bars.")
    if request.denoise:
        warnings.append("Denoised prices move less than real ones, so this forecast understates the real volatility.")
    times = frame["time"].to_numpy(dtype=float)
    returns = log_returns_from_prices(frame[columns["close"]].to_numpy(dtype=float))
    if not returns.any() and request.method not in RANGE_METHODS:
        raise _no_movement(request, len(frame))

    clock, now, last_open = request.settings["time_of_day"], frame.attrs.get("asked_at"), float(times[-1])
    if har:
        last_open = _last_requested_bar(request, timeframe, last_open)
        start = bar_close_epoch(last_open, request.timeframe)
        opens = short_openings(times, start, request.horizon, request.seconds, seconds, now=now)
    else:
        opens = next_openings(times, request.horizon, seconds, now=now)
    count = request.horizon if opens is None else len(opens)
    usual = usual_variances(returns, times, count, seconds, time_of_day=clock, opens=opens)
    if usual.warning:
        advice = "If it was a stock split or a wrong price, leave it out with a later start or a smaller lookback."
        warnings.append(f"{usual.warning} {advice}")
    if clock and not usual.adjusted and request.seconds < _DAY:
        warnings.append("With less than a week of history, the forecast ignores the time of day.")
    inputs = _Inputs(
        frame=frame, timeframe=timeframe, columns=columns, raw_columns=raw_columns, times=times, returns=returns,
        usual=usual.scale, ahead=usual.ahead, adjusted=usual.adjusted, warnings=warnings, last_open=last_open,
    )
    if har and opens is None:
        # Weeks and months contain every hour, so average bars can stand for theirs.
        inputs.ahead = np.ones(round(len(times) * request.horizon * request.seconds / np.ptp(times)))
    return inputs


def _last_requested_bar(request: _Request, timeframe: str, newest: float) -> float:
    """When the last closed bar of the requested timeframe opened. ``newest`` is when the last short one did."""
    if timeframe == request.timeframe:
        return newest
    opened, problem = _requested_timeframe_grid_anchor(
        request.symbol, TIMEFRAME_MAP[request.timeframe], timeframe=request.timeframe,
        as_of=request.as_of, end=request.end,
    )
    if problem or opened is None:
        raise _failure(
            f"HAR-RV could not find the last closed {request.timeframe} bar: {problem or 'no bars'}",
            "forecast_grid_unavailable",
            requested_timeframe=request.timeframe, observed_timeframe=timeframe,
            remediation=f"Check that MT5 has {request.timeframe} bars for the same period.",
        )
    if request.seconds <= _DAY and newest < bar_close_epoch(opened, request.timeframe) - 7 * _DAY:
        raise _failure(
            f"{timeframe} history ends too early to forecast the next {request.timeframe} bars.",
            "insufficient_history",
            remediation=f"Check that MT5 has recent {timeframe} bars for {request.symbol}.",
        )
    return opened


def _describe_inputs(
    request: _Request, inputs: _Inputs, used: int, *, operation: str, model_input: np.ndarray,
    fields: Sequence[str], transformation: str,
) -> Dict[str, Any]:
    """Fingerprint the bars and numbers behind an estimate made from the latest ``used`` returns."""
    if request.detail != "full":
        return {}
    first = inputs.first_used(used)
    # Without a usual size, range estimators read only the prices.
    reads_returns = inputs.scaled or request.method not in RANGE_METHODS
    returns = inputs.returns[first:] if reads_returns else inputs.returns[:0]
    return build_volatility_input_evidence(
        inputs.frame,
        method=request.method,
        timeframe=inputs.timeframe,
        operation=operation,
        value_columns=list(inputs.columns.values()),
        raw_value_columns=list(inputs.columns),
        raw_source_columns=list(inputs.raw_columns.values()),
        source_positions=np.arange(first, len(inputs.frame)),
        returns=returns,
        return_start_timestamps=inputs.times[first:first + len(returns)],
        return_timestamps=inputs.times[first + 1:first + 1 + len(returns)],
        return_operation="log_return_between_neighbouring_bars" if reads_returns else "not_used",
        return_timestamp_policy="price_gaps_between_bars_included",
        transformed_input=model_input,
        transformed_fields=fields,
        transformed_operation=transformation + ("_after_dividing_by_usual_size_at_that_hour" if inputs.scaled else ""),
    )


def _level(inputs: _Inputs, variance: float) -> np.ndarray:
    """Path of a forecast that expects the same variance for every average bar."""
    return np.full(len(inputs.ahead), float(variance))


def _estimate_weighted(request: _Request, inputs: _Inputs) -> _Estimate:
    """Average all squared returns, with more weight on recent ones."""
    typical, settings = inputs.typical_returns, request.settings
    count = len(typical)
    if request.method == "adaptive":
        weights = recency_weights(count, request.horizon)
        params = {"weighting": "(bars_ago + 2 + horizon / 4) ** -1.25"}
    else:
        halflife = settings["halflife"]
        decay = settings["lambda_"] if halflife is None else math.exp(-math.log(2) / halflife)
        weights = decay_weights(count, decay)
        params = {"lambda_": decay, "lambda_source": "lambda_" if halflife is None else "halflife"}
        if halflife is not None:
            params["halflife"] = halflife
    evidence = _describe_inputs(
        request, inputs, count, operation=f"{request.method}_weighted_mean_of_squared_log_returns",
        model_input=np.column_stack((typical, weights)), fields=["log_return", "weight"],
        transformation="pair_log_returns_with_weights",
    )
    rough = [f"Only {count} returns are available, so this is a rough estimate."] if count < _ROUGH_BELOW else []
    return _Estimate(_level(inputs, weights @ typical**2), count, params, evidence, warnings=rough)


def _window(request: _Request, available: int) -> int:
    """Returns to average: the requested number, or what there is of the default."""
    window = request.settings["window"]
    if window <= available:
        return window
    if "window" not in request.given and available >= _SHORTEST_DEFAULT_WINDOW:
        return available
    needed = window if "window" in request.given else _SHORTEST_DEFAULT_WINDOW
    raise _short_history(request, needed, available, "Use a shorter window or more bars.")


def _estimate_window(request: _Request, inputs: _Inputs) -> _Estimate:
    """Average the latest bars with equal weights."""
    method, settings = request.method, request.settings
    window = _window(request, len(inputs.returns))
    params: Dict[str, Any] = {"window": window}
    typical, usual = inputs.typical_returns[-window:], inputs.usual[-window:]
    if method == "rolling_std":
        model_input, fields, transformation = typical, ["log_return"], "select_latest_log_returns"
        variance = float(np.var(typical, ddof=1))
    elif method == "realized_kernel":
        bandwidth = min(settings["bandwidth"], window - 1)
        params.update(kernel=settings["kernel"], bandwidth=bandwidth)
        model_input, fields, transformation = typical, ["log_return"], "select_latest_log_returns"
        variance = realized_kernel_variance(typical, kernel=settings["kernel"], bandwidth=bandwidth)
    elif method == "yang_zhang":
        gap, change, inside = (values[-window:] for values in yang_zhang_inputs(*inputs.prices()))
        size = np.sqrt(usual)
        parts = (gap / size, change / size, inside / usual)
        model_input = np.column_stack(parts)
        fields = ["opening_gap", "open_to_close_log_return", "rogers_satchell_variance"]
        transformation, variance = "split_bars_into_gap_and_range", yang_zhang_variance(*parts)
    else:
        model_input = range_variances(method, *inputs.prices())[-window:] / usual
        fields, transformation = ["bar_variance"], f"{method}_range_variance_plus_squared_opening_gap"
        variance = float(model_input.mean())
    evidence = _describe_inputs(
        request, inputs, window, operation=f"{method}_variance_of_latest_{window}_bars",
        model_input=model_input, fields=fields, transformation=transformation,
    )
    return _Estimate(_level(inputs, variance), window, params, evidence)


def _estimate_har(request: _Request, inputs: _Inputs) -> _Estimate:
    """Mix recent and long averages of the realized variance of short bars."""
    settings, ahead = request.settings, len(inputs.ahead)
    _, per_date = np.unique(inputs.times[1:] // _DAY, return_counts=True)
    per_day = max(1, round(float(np.median(per_date))))
    needed = har_bars_needed(ahead, per_day, settings["window_m"])
    count = len(inputs.returns)
    if count < needed:
        raise _short_history(
            request, needed, count, "Use more days, a shorter horizon or a longer rv_timeframe.",
        )
    seconds = int(TIMEFRAME_SECONDS[inputs.timeframe])
    forecast = har_forecast(
        inputs.typical_returns**2, ahead, 3_600 // seconds, per_day, settings["window_w"], settings["window_m"],
    )
    left = variance_left(inputs.typical_returns, max(1, min(3_600, request.seconds) // seconds))
    averages = [*(f"latest_{span}_bars" for span in forecast.spans), "all_bars"]
    evidence = _describe_inputs(
        request, inputs, count, operation="non_negative_regression_of_future_on_past_average_variances",
        model_input=forecast.design, fields=[*averages, f"next_{ahead}_bars"],
        transformation="average_squared_log_returns_over_each_span",
    )
    params = {
        "rv_timeframe": inputs.timeframe,
        **{key: settings[key] for key in ("days", "window_w", "window_m")},
        "bars_per_day": per_day,
        "short_bars_ahead": ahead,
        "average_weights": dict(zip(averages, forecast.weights.tolist(), strict=True)),
        "variance_left_after_bid_ask_bounce": left,
    }
    return _Estimate(_level(inputs, forecast.variance * left), count, params, evidence)


def _estimate_garch(request: _Request, inputs: _Inputs) -> _Estimate:
    """Fit a GARCH model to the latest returns, and let it forecast every bar."""
    method, settings, horizon = request.method, request.settings, request.horizon
    model, available = method.removesuffix("_t"), len(inputs.returns)
    needed = max(GARCH_MIN_RETURNS, _bootstrap_returns(request))
    wanted = settings["fit_bars"] if "fit_bars" in request.given else max(settings["fit_bars"], needed)
    count = min(wanted, available)
    if count < needed:
        raise _short_history(
            request, needed, count,
            "Raise lookback or fit_bars, or use method adaptive." if horizon == 1 else
            "Raise lookback or fit_bars, shorten the horizon, or use method adaptive.",
        )
    typical = inputs.typical_returns[-count:]
    if not typical.any():
        raise _no_movement(request, count + 1)
    scale = garch_scale(typical)
    orders = {key: settings[key] for key in ("mean", "dist", "p", "q", "o") if key in settings}
    params = {"fit_bars": count, **orders}
    if model == "egarch" and horizon > 1:
        params["forecast_method"] = "bootstrap"
    evidence = _describe_inputs(
        request, inputs, count, operation="arch_model_fit_and_multi_step_variance_forecast",
        model_input=typical * scale, fields=["scaled_log_return"], transformation=f"multiply_log_return_by_{scale:.6g}",
    )
    known: Dict[str, Any] = {
        "method": method, "params_used": params, "input_evidence": evidence,
        "remediation": "Use method adaptive, or another GARCH variant.",
    }
    diagnose = partial(
        garch_fit_diagnostics, method=method, timeframe=request.timeframe, fit_returns=count, scale=scale,
        horizon=horizon,
    )
    try:
        fitted = fit_garch(_arch_model, typical * scale, model, **orders)
    except Exception as exc:
        stage = {"converged": False, "fit_ready": False, "error_stage": "arch_fit", "exception_type": type(exc).__name__}
        raise _failure(
            f"{method} fit error: {str(exc)[:500]}", "garch_fit_error", fit_diagnostics=stage, **known,
        ) from exc
    try:
        raw_path = garch_path(fitted, model, horizon)
    except Exception as exc:
        stage = {"fit_ready": False, "error_stage": "arch_forecast", "exception_type": type(exc).__name__}
        raise _failure(
            f"{method} forecast error: {str(exc)[:500]}", "garch_fit_error",
            fit_diagnostics={**diagnose(fitted, [])[0], **stage}, **known,
        ) from exc
    diagnostics, path, problem = diagnose(fitted, raw_path)
    if path is None or problem:
        raise _failure(str(problem), "garch_fit_not_ready", fit_diagnostics=diagnostics, **known)
    if path.mean() > highest_average(typical**2, horizon):
        diagnostics["fit_ready"] = False
        raise _failure(
            f"The {method} forecast is above the volatility of every stretch this long in the fitted history, "
            "so the fit cannot be trusted.",
            "garch_forecast_implausible", fit_diagnostics=diagnostics, **known,
        )
    return _Estimate(path, count, params, evidence, {"fit_diagnostics": diagnostics})


def _season(request: _Request, inputs: _Inputs) -> int:
    """Bars after which a pattern may repeat, or 0 if there should be none."""
    settings, sarima = request.settings, request.method == "sarima"
    order = settings.get("seasonal_order")
    asked = order[3] if isinstance(order, (list, tuple)) and len(order) == 4 else settings.get("seasonality")
    if asked is not None:
        try:
            season = exact_integer(asked)
        except ValueError:
            season = -1
        if season < 0:
            raise _failure(f"{request.method} seasonality must be an integer of at least 0.")
        if sarima and season > _LONGEST_SARIMA_SEASON:
            raise _failure(
                f"sarima would need minutes to fit a season of {season} bars. The longest season it accepts here is "
                f"{_LONGEST_SARIMA_SEASON} bars.",
                "volatility_season_too_long", remediation="Use a shorter seasonality, or method ets or theta.",
            )
    elif inputs.adjusted or request.seconds >= _DAY:
        return 0
    else:
        season = default_seasonality(request.timeframe, inputs.times)
        if sarima and season > _DEFAULT_SARIMA_SEASON:
            # A day of short bars would take minutes to fit, so the season is an hour, if any.
            season = 3_600 // request.seconds
            season = season if season <= _DEFAULT_SARIMA_SEASON else 0
    return season if season > 1 else 0


def _estimate_proxy(request: _Request, inputs: _Inputs) -> _Estimate:
    """Let a general forecaster predict the size of the coming returns."""
    method, proxy, horizon = request.method, str(request.proxy), request.horizon
    season = _season(request, inputs)
    count = len(inputs.returns)
    if request.settings["lookback"] is None:
        few = method == "sarima" and season
        count = min(count, _SEASONAL_SARIMA_RETURNS if few else max(_PROXY_RETURNS, 3 * season))
    if count < _FEWEST_PROXY_RETURNS:
        raise _short_history(request, _FEWEST_PROXY_RETURNS, count, "Use more bars.")
    typical = inputs.typical_returns[-count:]
    if not typical.any():
        raise _no_movement(request, count + 1)
    series, to_variances = proxy_series(typical, proxy)
    params: Dict[str, Any] = {
        key: value for key, value in request.settings.items() if key not in ("lookback", "time_of_day", "seasonality")
    }
    if request.settings.get("seasonality") is not None:
        params["seasonality"] = season
    evidence = _describe_inputs(
        request, inputs, count, operation=f"forecast_{method}_on_{proxy}_volatility_proxy",
        model_input=series, fields=[proxy], transformation=f"scale_{proxy}_to_an_average_near_one",
    )

    def not_ready(error: str, stage: str, code: str = "volatility_proxy_forecast_not_ready", **facts: Any) -> _Failure:
        return _failure(
            error, code, method=method, proxy=proxy, horizon=horizon, input_evidence=evidence,
            params_used={**params, "fit_bars": count, "seasonality": season},
            fit_diagnostics={"forecast_ready": False, "error_stage": stage, "requested_horizon": horizon, **facts},
        )

    try:
        result = ForecastRegistry.get(method).forecast(
            pd.Series(series), horizon=horizon, seasonality=season, params=dict(params), timeframe=request.timeframe,
        )
        params.update(result.params_used or {})
        path = finite_forecast_array(result.forecast, (horizon,))
    except Exception as exc:
        raise not_ready(
            f"{method.upper()} proxy forecast error: {str(exc)[:500]}", "proxy_forecaster",
            "volatility_proxy_forecast_error", exception_type=type(exc).__name__,
        ) from exc
    if path is None:
        raise not_ready(
            f"Volatility proxy forecast output must be a finite one-dimensional path of exactly {horizon} step(s).",
            "proxy_forecast_output_validation", output_shape=list(getattr(result.forecast, "shape", ())),
        )
    with np.errstate(over="ignore"):
        variances = to_variances(path)
    if not np.isfinite(variances).all():
        raise not_ready("The volatility proxy forecast is too large to be converted.", "proxy_forecast_back_transform")
    clipped = 0 if proxy == "log_r2" else int(np.sum(path < 0))
    details: Dict[str, Any] = {"fit_diagnostics": {
        "forecast_ready": True, "requested_horizon": horizon, "clipped_forecast_steps": clipped,
    }}
    warnings = []
    if clipped:
        details["clipped_forecast_steps"] = clipped
        warnings.append(
            f"{clipped} proxy forecast step(s) were negative and clipped to zero before converting to volatility."
        )
    if not variances.any():
        details["trust_level"] = "unusable"
        warnings.append("Volatility proxy forecast collapsed to zero; do not use this estimate for sizing.")
    if evidence:
        evidence["forecast_output"] = build_array_evidence(
            np.column_stack((path, variances)), domain="volatility_proxy_forecast_path",
            operation=f"{method}_forecast_of_{proxy}_and_its_variance",
            fields=["proxy_forecast", "forecast_variance_decimal_return_squared"],
            context={"method": method, "timeframe": request.timeframe},
        )
    params["fit_bars"] = count
    params.setdefault("seasonality", 0)
    return _Estimate(variances, count, params, evidence, details, warnings)


def _estimate(request: _Request, inputs: _Inputs) -> _Estimate:
    if request.method in VOLATILITY_PROXY_METHODS:
        return _estimate_proxy(request, inputs)
    if request.method in GARCH_METHODS:
        return _estimate_garch(request, inputs)
    if request.method == "har_rv":
        return _estimate_har(request, inputs)
    if request.method in ("adaptive", "ewma"):
        return _estimate_weighted(request, inputs)
    return _estimate_window(request, inputs)


def _volatility_input_context(
    df: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    observed_timeframe: Optional[str] = None,
    returns_used: int,
    live_window: bool,
    horizon: int = 1,
    now_epoch: Optional[float] = None,
    forecast_grid_anchor_epoch: Optional[float] = None,
    first_used: int = 0,
) -> Dict[str, Any]:
    """Describe which bars were used, how fresh they are and which bars the forecast covers."""
    if "time" not in df.columns or len(df) == 0:
        return {}
    try:
        first_epoch = float(df["time"].iloc[first_used])
        last_epoch = float(df["time"].iloc[-1])
    except (TypeError, ValueError):
        return {}

    observation_timeframe = str(observed_timeframe or timeframe)
    last_bar_open = _format_time_minimal(last_epoch)
    try:
        last_close_epoch = bar_close_epoch(last_epoch, observation_timeframe)
        last_bar_close = _format_time_minimal(last_close_epoch)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        last_close_epoch = None
        last_bar_close = last_bar_open
    out: Dict[str, Any] = {
        "data_as_of": last_bar_close,
        "last_bar_open": last_bar_open,
        "last_observation_close_time": last_bar_close,
    }
    if last_close_epoch is not None:
        out["data_as_of_epoch"] = last_close_epoch
    out.update(
        {
            "data_window": {
                "start": _format_time_minimal(first_epoch),
                "end": last_bar_open,
                "bars_used": int(len(df) - first_used),
                "returns_used": int(returns_used),
                "input_bar_policy": "closed_bars_only",
            },
        }
    )
    if observation_timeframe != str(timeframe):
        out["data_window"]["observed_timeframe"] = observation_timeframe
    tf_secs = int(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    grid_anchor_epoch = (
        float(forecast_grid_anchor_epoch)
        if forecast_grid_anchor_epoch is not None
        else last_epoch
    )
    grid_last_epoch = last_epoch
    if (
        observation_timeframe != str(timeframe)
        and forecast_grid_anchor_epoch is not None
    ):
        grid_last_epoch = float(forecast_grid_anchor_epoch)
    observed_times = df["time"].to_numpy(dtype=float)
    if observation_timeframe != str(timeframe) and tf_secs < _DAY:
        # When the bars opened that the short ones belong to. They show the hours of trading.
        observed_times = np.unique(observed_times - broker_clock(observed_times) % tf_secs)
    session_projection = uses_exchange_intraday_projection(
        symbol,
        tf_secs,
        observed_times=observed_times,
    )
    forecast_epochs = (
        _next_volatility_times_on_grid(
            grid_last_epoch,
            grid_anchor_epoch,
            tf_secs,
            max(1, int(horizon)),
            symbol=symbol,
            timeframe=timeframe,
            observed_times=observed_times,
            now=df.attrs.get("asked_at"),
        )
        if tf_secs > 0
        else []
    )
    if forecast_epochs:
        start_epoch = float(forecast_epochs[0])
        end_epoch = float(forecast_epochs[-1])
        calendar_timeframe = str(timeframe).upper() in CALENDAR_TIMEFRAMES
        out["forecast_window"] = {
            "anchor": _format_time_minimal(grid_anchor_epoch),
            "start": _format_time_minimal(start_epoch),
            "end": _format_time_minimal(end_epoch),
            "bars": int(len(forecast_epochs)),
            "step_seconds": (
                None if calendar_timeframe or session_projection else tf_secs
            ),
            "nominal_step_seconds": tf_secs if session_projection else None,
            "forecast_start_gap_bars": round(
                1.0
                if (
                    calendar_timeframe
                    or session_projection
                    or not trades_on_weekends(symbol, observed_times)
                )
                else (start_epoch - grid_last_epoch) / float(tf_secs),
                4,
            ),
            "calendar_treatment": describe_forecast_calendar_treatment(
                symbol,
                tf_secs,
                calendar_timeframe=calendar_timeframe,
                observed_times=observed_times,
            ),
        }
        if not session_projection:
            out["forecast_window"].pop("nominal_step_seconds", None)
        if observation_timeframe != str(timeframe):
            out["forecast_window"]["timeframe"] = str(timeframe)
            out["forecast_window"]["input_data_as_of"] = _format_time_minimal(
                last_epoch
            )
            out["forecast_window"]["alignment_basis"] = (
                "mt5_requested_timeframe_candle_grid"
            )
    if not live_window:
        return out

    if now_epoch is None:
        now_epoch = broker_now_epoch()
    freshness = completed_bar_freshness_fields(
        symbol,
        observation_timeframe,
        last_epoch,
        now_epoch=now_epoch,
        item="data",
    )
    out.update(freshness)
    out["last_observation_close_time"] = freshness.get("data_as_of")
    if observation_timeframe != str(timeframe):
        out["freshness_timeframe"] = observation_timeframe
    return out


def _next_volatility_times_on_grid(
    last_observation_epoch: float,
    grid_anchor_epoch: float,
    tf_secs: int,
    horizon: int,
    *,
    symbol: str,
    timeframe: str,
    observed_times: Any = None,
    now: Optional[float] = None,
) -> List[float]:
    """Project targets from a requested-timeframe grid, not the input cadence."""
    skip_weekends = not trades_on_weekends(symbol, observed_times)
    normalized_timeframe = str(timeframe).upper()
    if uses_exchange_intraday_projection(
        symbol,
        tf_secs,
        observed_times=observed_times,
    ):
        return next_times_from_last(
            last_observation_epoch,
            tf_secs,
            horizon,
            skip_weekends=skip_weekends,
            timeframe=timeframe,
            symbol=symbol,
            observed_times=observed_times,
            now=now,
        )
    if normalized_timeframe not in CALENDAR_TIMEFRAMES:
        steps_after_anchor = math.floor(
            (float(last_observation_epoch) - float(grid_anchor_epoch))
            / float(tf_secs)
        ) + 1
        aligned_predecessor = (
            float(grid_anchor_epoch)
            + float(steps_after_anchor - 1) * float(tf_secs)
        )
        return next_times_from_last(
            aligned_predecessor,
            tf_secs,
            horizon,
            skip_weekends=skip_weekends,
            timeframe=timeframe,
            symbol=symbol,
            observed_times=observed_times,
            now=now,
        )

    candidate_count = max(int(horizon) + 8, 16)
    future: List[float] = []
    for _ in range(4):
        candidates = next_times_from_last(
            grid_anchor_epoch,
            tf_secs,
            candidate_count,
            skip_weekends=skip_weekends,
            timeframe=timeframe,
            symbol=symbol,
            observed_times=observed_times,
            now=now,
        )
        future = [
            value for value in candidates
            if float(value) > float(last_observation_epoch)
        ]
        if len(future) >= int(horizon):
            return future[: int(horizon)]
        candidate_count *= 2
    return future[: int(horizon)]


_VALUES = ("volatility_per_bar", "volatility_annualized", "volatility_horizon", "volatility_horizon_annualized")
# What the answer starts with.
_FIRST = (
    "success", "symbol", "timeframe", "method", "proxy", "horizon", "expected_move", "last_price", "volatility_horizon",
    "volatility_horizon_pct", "volatility_per_bar", "volatility_annualized", "forecast_window", "data_as_of",
)
_NOT_IN_SHORT = (
    "annualization_basis", "annualization_formula", "bars_per_year", "data_window", "last_bar_open",
    "last_observation_close_time", "volatility_horizon_annualized", "volatility_measure", "volatility_unit",
    # A warning says that the market is closed, and forecast_window when it opens again.
    "assumed_closure_end", "assumed_closure_seconds", "assumed_closure_start", "freshness_timeframe", "market_venue",
    "note", "session_calendar",
)
_ONLY_IN_FULL = (
    "denoise_used", "denoise_application", "fit_diagnostics", "input_evidence", "params_explained", "params_used",
    "volatility_interpretation",
)
_INTERPRETATION = {
    "expected_move": "volatility_horizon in the units of the price: last_price * volatility_horizon.",
    "volatility_per_bar": "Expected size of an average move over one bar of the horizon (one standard deviation).",
    "volatility_horizon": "Expected size of the move over the whole horizon (one standard deviation).",
    "volatility_annualized": "Yearly volatility if the market stays as volatile as it is forecast to be.",
    "volatility_horizon_annualized": (
        "volatility_per_bar scaled to a year with sqrt-time scaling. It differs from volatility_annualized "
        "when the coming bars fall into hours that are usually calmer or livelier than average."
    ),
    "volatility_unit": "All volatility values are decimal return fractions; 0.0525 means 5.25%.",
}


def _rounded(row: Dict[str, Any], *, short: bool) -> Dict[str, Any]:
    """Round to significant digits, because one-minute volatility starts at the fifth decimal."""
    out = {key: value for key, value in row.items() if not short or key not in _NOT_IN_SHORT}
    values = {key: value for key in _VALUES if (value := finite_real(out.get(key))) is not None}
    return {**out, **{key: round_significant(value) for key, value in values.items()}}


def _short_answer(answer: Dict[str, Any]) -> Dict[str, Any]:
    """How far the price may move, from when to when, and what the user has to know about it."""
    out = _rounded(answer, short=True)
    if "forecast_window" in out:
        out["forecast_window"] = {key: out["forecast_window"][key] for key in ("start", "end")}
    # On daily bars, only markets that trade on weekends have something to adjust.
    if out.get("time_of_day_adjusted") or TIMEFRAME_SECONDS.get(out["timeframe"], 0) >= _DAY:
        out.pop("time_of_day_adjusted", None)
    return out


def _finalize_volatility_output(payload: Dict[str, Any], *, detail: str = "full") -> Dict[str, Any]:
    """Add units and explanations, and leave out what the requested detail does not include."""
    mode = str(detail or "compact").strip().lower()
    out = dict(payload)
    if mode != "full":
        for key in _ONLY_IN_FULL:
            out.pop(key, None)
    if not out.get("success"):
        return out
    total = out["volatility_horizon"]
    out["volatility_horizon_pct"] = round_significant(100 * total)
    if "last_price" in out:
        out["expected_move"] = round_significant(out["last_price"] * total, 3)
    out = {**{key: out[key] for key in _FIRST if key in out}, **out}
    if mode in ("compact", "summary"):
        out = _short_answer(out)
        if "components" in out:
            out["components"] = [_rounded(row, short=True) for row in out["components"]]
        return out

    out.setdefault("volatility_unit", "return_fraction")
    out.setdefault("volatility_measure", "standard_deviation_of_returns")
    if out.get("bars_per_year"):
        out.setdefault("annualization_formula", "volatility_per_bar * sqrt(bars_per_year)")
    if mode != "full":
        out = _rounded(out, short=False)
        if "components" in out:
            out["components"] = [_rounded(row, short=False) for row in out["components"]]
    out.setdefault(
        "volatility_unit_note", "Volatility values are decimal return fractions; *_pct aliases are percentages.",
    )
    for key in _VALUES:
        if (value := finite_real(out.get(key))) is not None:
            out.setdefault(f"{key}_pct", round_significant(100 * value))
    note = {}
    if out.get("horizon") == 1:
        note = {"horizon_note": "horizon=1, so volatility_horizon equals volatility_per_bar."}
    if mode == "full":
        out.setdefault("volatility_interpretation", {**_INTERPRETATION, **note})
        return out
    out.update(note)
    if out.get("volatility_horizon_annualized") == out.get("volatility_annualized"):
        for key in ("volatility_horizon_annualized", "volatility_horizon_annualized_pct"):
            out.pop(key, None)
    return out


def _answer(request: _Request, inputs: _Inputs, estimate: _Estimate) -> Dict[str, Any]:
    """Scale the variance of average bars to the bars that lie ahead, and describe the result."""
    total = float(estimate.path @ inputs.ahead)
    if not math.isfinite(total):
        raise _failure(f"{request.method} produced a volatility that is not a finite number.")
    if total <= 0 and "trust_level" not in estimate.details:
        raise _no_movement(request, estimate.used + 1)
    per_bar = math.sqrt(total / request.horizon)
    out: Dict[str, Any] = {
        "success": True, "symbol": request.symbol, "timeframe": request.timeframe, "method": request.method,
        **({"proxy": request.proxy} if request.proxy else {}),
        "horizon": request.horizon,
        # MT5 may deliver 1.06794 as 1.0679400000000001.
        "last_price": round_significant(inputs.frame[inputs.raw_columns["close"]].iloc[-1], 12),
        "volatility_per_bar": per_bar,
        "volatility_horizon": math.sqrt(total),
        "time_of_day_adjusted": inputs.adjusted,
    }
    per_year, basis = _annualization_context(
        request.timeframe, request.symbol, observed_times=inputs.times, observed_timeframe=inputs.timeframe,
    )
    own_per_year = per_year
    if inputs.timeframe != request.timeframe:
        own_per_year, _ = _annualization_context(inputs.timeframe, request.symbol, observed_times=inputs.times)
    if math.isfinite(per_year) and per_year > 0:
        out.update(
            volatility_annualized=math.sqrt(float(estimate.path.mean()) * own_per_year),
            volatility_horizon_annualized=per_bar * math.sqrt(per_year),
            bars_per_year=round(per_year, 4),
            annualization_basis=basis,
        )
        if inputs.adjusted or own_per_year != per_year:
            out["annualization_formula"] = "volatility_of_an_average_bar * sqrt(bars_per_year)"
    if warnings := [*inputs.warnings, *estimate.warnings]:
        out["warnings"] = warnings
    shared = {"time_of_day": request.settings["time_of_day"]}
    if request.method != "har_rv":
        shared["lookback"] = len(inputs.frame)
    out.update(estimate.details, params_used={**estimate.params_used, **shared}, input_evidence=estimate.evidence)
    return {**out, **zero_phase_note(request.denoise)}


def _forecast(request: _Request) -> Dict[str, Any]:
    """Forecast with a single method."""
    inputs = _load(request)
    used, failure = len(inputs.returns), None
    try:
        estimate = _estimate(request, inputs)
        out, used = _answer(request, inputs, estimate), estimate.used
    except _Failure as exc:
        failure, out = exc, dict(exc.payload)
    if request.denoise:
        application = _volatility_denoise_application(inputs.frame, request.denoise)
        out.update(denoise_used=request.denoise, denoise_application=application)
        if out.get("input_evidence"):
            out["input_evidence"]["denoise_application"] = deepcopy(application)
    if explained := {
        param["name"]: param["description"] for param in method_params(request.method)
        if param["name"] in out.get("params_used", {})
    }:
        out["params_explained"] = explained
    first = inputs.first_used(used)
    context = _volatility_input_context(
        inputs.frame, symbol=request.symbol, timeframe=request.timeframe, observed_timeframe=inputs.timeframe,
        returns_used=len(inputs.returns) - first, live_window=request.live, horizon=request.horizon,
        forecast_grid_anchor_epoch=inputs.last_open if inputs.timeframe != request.timeframe else None,
        first_used=first,
    )
    if failure is not None:
        # Without a forecast, only the bars that there are can help.
        bars = {key: context[key] for key in ("data_as_of", "data_window") if key in context}
        raise _Failure({**out, **bars}) from failure
    return {**out, **context}


def _ensemble_weights(
    request: _Request, names: List[str], aggregator: str,
) -> Optional[Dict[str, float]]:
    """Check the weights. They keep their scale, so that survivors of a failure can be re-weighted."""
    weights = request.settings["weights"]
    if aggregator != "weighted":
        if isinstance(weights, (list, tuple)) and not weights:
            return None
        raise _failure("Volatility ensemble weights require aggregator=weighted.")
    if (
        not isinstance(weights, (list, tuple)) or len(weights) != len(names)
        or any((finite_real(weight) or 0.0) <= 0.0 for weight in weights)
    ):
        raise _failure("Weighted ensemble requires one finite positive weight for each component method.")
    return dict(zip(names, weights, strict=True))


def _run_component(request: _Request, name: str, params: Dict[str, Any]) -> Any:
    denoise = deepcopy(request.denoise)
    if denoise and not request.denoise_columns_given:
        denoise.pop("columns", None)
    try:
        return forecast_volatility(
            symbol=request.symbol, timeframe=request.timeframe, horizon=request.horizon, method=name, params=params or None,
            as_of=request.as_of, start=request.start, end=request.end, denoise=denoise, detail="full",
        )
    except Exception as exc:
        return {"error": str(exc), "error_code": "volatility_component_exception"}


_COMBINED = ("volatility_per_bar", "volatility_horizon")
_COMPONENT_EVIDENCE = (
    "proxy", "params_used", "input_evidence", "fit_diagnostics", "denoise_used", "denoise_application", "trust_level",
    "history_policy_ok", "clipped_forecast_steps",
)
# What describes one estimate rather than the bars behind it.
_COMPONENT_ONLY = {
    *_COMPONENT_EVIDENCE[:-2], "clipped_forecast_steps", "success", "symbol", "timeframe", "method", "horizon", "warnings",
    "params_explained", "time_of_day_adjusted", "annualization_formula", "expected_move",
}


def _component_problem(request: _Request, name: str, result: Any) -> Optional[Dict[str, Any]]:
    """Explain why a component cannot be part of the ensemble."""
    if not isinstance(result, dict):
        return {"method": name, "error": "Component forecast failed"}
    unusable = result.get("trust_level") == "unusable"
    if result.get("success") is not True or result.get("error") or unusable:
        default = "Component forecast was marked unusable" if unusable else "Component forecast failed"
        problem = {"method": name, "error": str(result.get("error") or default)}
        code = result.get("error_code") or ("volatility_component_unusable" if unusable else None)
        if code:
            problem["error_code"] = str(code)
        if request.detail == "full":
            for key in (*_COMPONENT_EVIDENCE, "remediation", "warnings", "data_window"):
                if result.get(key) is not None:
                    problem[key] = deepcopy(result[key])
        return problem
    expected = {
        "volatility_unit": "return_fraction", "symbol": request.symbol, "timeframe": request.timeframe, "method": name,
    }
    if (
        any(observed_volatility(result, (key,), horizon=request.horizon) is None for key in _COMBINED)
        or result.get("truncated") or any(result.get(key, value) != value for key, value in expected.items())
    ):
        return {
            "method": name, "error_code": "volatility_component_invalid",
            "error": "Expected finite nonnegative return volatility for the requested instrument and horizon.",
        }
    return None


def _component_row(request: _Request, name: str, result: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"method": name}
    for key in _VALUES:
        if (value := observed_volatility(result, (key,), horizon=request.horizon)) is not None:
            row[key] = value
    if result.get("proxy") is not None:
        row["proxy"] = result["proxy"]
    if request.detail == "full":
        for key in (*_COMPONENT_EVIDENCE, "warnings", "data_window"):
            if result.get(key) is not None:
                row[key] = deepcopy(result[key])
    return row


def _default_ensemble(request: _Request) -> List[str]:
    """The methods that did best together. HAR-RV cannot follow a lookback, and EGARCH needs arch."""
    return ["adaptive", *(["har_rv"] if request.settings["lookback"] is None else []), *(["egarch"] if _ARCH_AVAILABLE else [])]


def _ensemble_components(request: _Request) -> Dict[str, Dict[str, Any]]:
    """Names of the methods to combine, with the parameters of each."""
    settings = request.settings
    names = listed_methods(settings["methods"]) if "methods" in request.given else _default_ensemble(request)
    if unknown := sorted(name for name in names if name == "ensemble" or name not in VOLATILITY_METHODS):
        raise _failure(f"Unknown ensemble component method(s): {', '.join(unknown)}")
    if not names:
        raise _failure("Ensemble requires at least one valid component method.")
    own = settings["method_params"]
    if not isinstance(own, dict) or any(not isinstance(params, dict) for params in own.values()):
        raise _failure("Ensemble method_params must hold one set of parameters for each method name.")
    if unused := sorted(set(own) - set(names)):
        raise _failure(f"Ensemble method_params names methods that are not combined: {', '.join(unused)}")
    if request.proxy and not set(names) & set(VOLATILITY_PROXY_METHODS):
        raise _failure(
            f"None of the combined methods uses a proxy: {', '.join(names)}. Omit proxy, or combine arima, sarima, ets "
            "or theta."
        )
    shared = {key: settings[key] for key in ("lookback", "time_of_day") if key in request.given}
    proxy = {"proxy": request.proxy} if request.proxy else {}
    return {
        name: {**shared, **(proxy if name in VOLATILITY_PROXY_METHODS else {}), **own.get(name, {})} for name in names
    }


def _ensemble(request: _Request) -> Dict[str, Any]:
    """Combine the forecasts of several methods."""
    components = _ensemble_components(request)
    names = list(components)
    aggregator = str(request.settings["aggregator"]).strip().lower()
    if aggregator not in ("mean", "median", "weighted"):
        raise _failure(f"Unknown ensemble aggregator '{aggregator}'. Use mean, median, or weighted.")
    weights = _ensemble_weights(request, names, aggregator)
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    problems: List[Dict[str, Any]] = []
    with volatility_rates_cache():
        for name, params in components.items():
            result = _run_component(request, name, params)
            if problem := _component_problem(request, name, result):
                problems.append(problem)
            else:
                rows.append(_component_row(request, name, result))
                results.append(result)
    if not rows:
        causes = {problem["error"] for problem in problems}
        raise _failure(
            f"Ensemble failed: {causes.pop() if len(causes) == 1 else 'no successful component methods'}",
            "volatility_ensemble_all_components_failed", component_errors=problems,
        )
    return _combine(request, names, aggregator, weights, rows, results, problems)


def _combine(  # noqa: PLR0913
    request: _Request, names: List[str], aggregator: str, weights: Optional[Dict[str, float]],
    rows: List[Dict[str, Any]], results: List[Dict[str, Any]], problems: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Average the component forecasts, and carry over what is known about their bars."""
    survivors = [row["method"] for row in rows]
    share = np.full(len(rows), 1 / len(rows))
    if weights:
        share = _normalize_weights([weights[name] for name in survivors], len(survivors))

    def combined(key: str) -> float:
        values = np.array([row[key] for row in rows])
        return float(np.median(values) if aggregator == "median" else values @ share)

    context = {
        key: value for key, value in results[0].items()
        if key not in _COMPONENT_ONLY and not key.startswith("volatility_")
    }
    per_year = finite_real(context.get("bars_per_year"))
    if per_year is None or per_year <= 0:
        per_year, context["annualization_basis"] = _annualization_context(request.timeframe, request.symbol)
        context["bars_per_year"] = round(per_year, 4)
    per_bar, over_horizon = combined("volatility_per_bar"), combined("volatility_horizon")
    annualized = all("volatility_annualized" in row for row in rows)
    out: Dict[str, Any] = {
        "success": True, "symbol": request.symbol, "timeframe": request.timeframe, "method": "ensemble",
        "horizon": request.horizon,
        "volatility_per_bar": per_bar,
        "volatility_annualized": (
            combined("volatility_annualized") if annualized else per_bar * math.sqrt(per_year)
        ),
        "volatility_horizon": over_horizon,
        "volatility_horizon_annualized": over_horizon * math.sqrt(per_year / request.horizon),
        "time_of_day_adjusted": all(result.get("time_of_day_adjusted") is True for result in results),
        **context,
        "params_used": {
            "methods": names, "aggregator": aggregator,
            "weights": _normalize_weights(list(weights.values()), len(names)).tolist() if weights else None,
            "effective_component_weights": share.tolist() if weights else None,
        },
    }
    if annualized:
        kind = "weighted mean" if weights else aggregator
        out["annualization_formula"] = f"{kind} of the components' volatility_annualized"
    if request.proxy:
        out["proxy"] = request.proxy
    if request.settings["expose_components"]:
        out["components"] = rows
    if problems:
        out["component_errors"] = problems
        out["warning"] = f"{len(problems)} ensemble component(s) failed."
    if warnings := list(dict.fromkeys(text for result in results for text in result.get("warnings") or [])):
        out["warnings"] = warnings
    if request.detail == "full":
        out["input_evidence"] = {
            "schema_version": VOLATILITY_INPUT_EVIDENCE_SCHEMA_VERSION,
            "digest_algorithm": VOLATILITY_DIGEST_ALGORITHM,
            "digest_encoding": VOLATILITY_DIGEST_ENCODING,
            "method": "ensemble",
            "timeframe": request.timeframe,
            "operation": f"{aggregator}_of_component_volatility_outputs",
            "component_count": len(rows),
            "component_methods": survivors,
            "transformed_input": build_array_evidence(
                np.array([[row[key] for key in _COMBINED] + [part] for row, part in zip(rows, share, strict=True)]),
                domain="volatility_ensemble_aggregation_input",
                operation=f"{aggregator}_component_aggregation",
                fields=[*_COMBINED, "weight"],
                context={"method": "ensemble", "timeframe": request.timeframe},
            ),
            "components": [
                {key: deepcopy(row[key]) for key in ("method", *_COMPONENT_EVIDENCE) if row.get(key) is not None}
                for row in rows
            ],
        }
    return out


def forecast_volatility(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 1,
    method: str = "adaptive",
    proxy: Optional[VolatilityProxyLiteral] = None,
    params: Optional[Dict[str, Any]] = None,
    lookback: Optional[int] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    denoise: Optional[DenoiseSpec] = None,
    detail: DetailLiteral = "full",
) -> Dict[str, Any]:
    """Forecast the volatility of the next ``horizon`` bars.

    ``adaptive`` suits most uses. The other estimators work without a proxy as well, except
    for the general forecasters arima, sarima, ets and theta, which predict the ``proxy``
    squared_return, abs_return or log_r2. ``ensemble`` combines several methods.
    """
    try:
        request = _read_request(
            symbol=symbol, timeframe=timeframe, horizon=horizon, method=method, proxy=proxy, params=params,
            lookback=lookback, as_of=as_of, start=start, end=end, denoise=denoise, detail=detail,
        )
        payload = _ensemble(request) if request.method == "ensemble" else _forecast(request)
    except _Failure as failure:
        payload = failure.payload
    except Exception as exc:
        payload = {"success": False, "error": f"Error computing volatility forecast: {exc}"}
    return _finalize_volatility_output(payload, detail=detail)
