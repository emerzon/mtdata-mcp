"""Volume by price for one symbol: which ticks or bars it is built from, and the answer."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, get_args

import pandas as pd
from pydantic import Field

from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..services.data_service import NoHistory, fetch_tick_frame
from ..shared.schema import DetailLiteral, TimeframeLiteral
from ..utils.coercion import finite_real, round_finite
from ..utils.mt5 import (
    broker_now_epoch,
    ensure_mt5_connection_or_raise,
    resolve_public_symbol,
    symbol_candle_price_basis,
    symbol_price_digits_optional,
    symbol_price_point,
)
from ..utils.mt5 import symbol_history_guard as _symbol_ready_guard
from ..utils.time import _format_time_minimal, bar_close_epoch, format_epoch_utc
from ..utils.utils import (
    _parse_end_datetime,
    _parse_start_datetime,
    validate_historical_range,
)
from ..utils.volume_profile import (
    MAX_PROFILE_BUCKETS,
    VolumeProfilePriceSourceLiteral,
    VolumeProfileVolumeSourceLiteral,
    bar_observations,
    compute_volume_profile,
    tick_observations,
    usable_ticks,
)
from ._mcp_instance import mcp
from .level_inputs import (
    WrongSetting,
    known_timeframe,
    level_error,
    load_bars,
    newest_quote,
    reference_price,
    whole_number,
)
from .mt5_gateway import create_mt5_gateway

logger = logging.getLogger(__name__)

VolumeProfileSourceLiteral = Literal["auto", "ticks", "m1_bars"]

_DEFAULT_MAX_TICK_WINDOW_DAYS = 1
_DEFAULT_MAX_TICKS = 50_000
_DEFAULT_MAX_M1_BARS = 20_000
_MAX_TICK_WINDOW_DAYS = 90
_MAX_TICKS = 200_000
_MAX_M1_BARS = 100_000
_MAX_LOOKBACK = 20_000
_DEFAULT_MINUTES = 240
_DEFAULT_TIMEFRAME_BARS = 200
_SHOWN_BUCKETS = 50


def _positive(name: str, raw: Any, highest: float = math.inf) -> Optional[float]:
    number = None if raw is None else finite_real(raw)
    if raw is not None and (number is None or not 0 < number <= highest):
        limit = "" if highest == math.inf else f" and at most {highest:g}"
        raise WrongSetting(name, f"{name} must be greater than 0{limit}.")
    return number


def _check_settings(
    *, start: Any, timeframe: Any, lookback: Any, max_tick_window_days: Any, max_ticks: Any, max_m1_bars: Any,
    bucket_size: Any, bucket_points: Any, bucket_count: Any, max_buckets: Any, value_area_pct: Any,
    **choices: Tuple[str, Any],
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Return the limits of the input and the settings of the buckets, before anything is loaded."""
    for name, (chosen, allowed) in choices.items():
        if chosen not in get_args(allowed):
            raise WrongSetting(name, f"{name} must be one of: {', '.join(get_args(allowed))}.")
    if choices["source"][0] == "m1_bars" and choices["volume_source"][0] == "tick_count":
        raise _no_tick_count()
    if start is not None and (timeframe is not None or lookback is not None):
        raise WrongSetting("start", "Pass either start (and end), or timeframe with lookback, not both.")
    if lookback is not None and timeframe is None:
        raise WrongSetting("timeframe", "lookback counts bars of a timeframe.", "Pass a timeframe, too.")
    widths = [name for name, value in (
        ("bucket_size", bucket_size), ("bucket_points", bucket_points), ("bucket_count", bucket_count),
    ) if value is not None]
    if len(widths) > 1:
        raise WrongSetting(widths[1], f"Pass only one of {', '.join(widths)}.")
    bars = _DEFAULT_TIMEFRAME_BARS if lookback is None else lookback
    limits = {
        "lookback": whole_number("lookback", bars, 1, _MAX_LOOKBACK),
        "max_tick_window_days": whole_number(
            "max_tick_window_days", max_tick_window_days, 1, _MAX_TICK_WINDOW_DAYS,
        ),
        "max_ticks": whole_number("max_ticks", max_ticks, 1, _MAX_TICKS),
        "max_m1_bars": whole_number("max_m1_bars", max_m1_bars, 1, _MAX_M1_BARS),
    }
    percent = _positive("value_area_pct", value_area_pct, 100.0)
    if percent is None:
        raise WrongSetting("value_area_pct", "value_area_pct must be greater than 0 and at most 100.")
    return limits, {
        "bucket_size": _positive("bucket_size", bucket_size),
        "bucket_points": _positive("bucket_points", bucket_points),
        "bucket_count": None if bucket_count is None else whole_number("bucket_count", bucket_count),
        "max_buckets": whole_number("max_buckets", max_buckets, 1, MAX_PROFILE_BUCKETS),
        "value_area_fraction": percent / 100.0,
    }


def _no_tick_count() -> WrongSetting:
    return WrongSetting(
        "volume_source", "One-minute bars hold no single ticks to count.",
        "Use volume_source=tick_volume, or source=ticks with a window that max_ticks can hold.",
    )


def _utc_epoch(value: datetime) -> float:
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()


def _load_minutes(
    symbol: str, *, start: Optional[str], end: Optional[str], timeframe: Optional[str], lookback: int, max_bars: int,
    now: float,
) -> Tuple[pd.DataFrame, float, float, List[Dict[str, Any]]]:
    """Load the one-minute bars of the window. Returns them with its start and end, and warnings."""
    if start is None:
        name, count = ("M1", min(_DEFAULT_MINUTES, max_bars)) if timeframe is None else (timeframe, lookback)
        frame, warnings = load_bars(symbol, name, count, end=end)
        first, until = float(frame["time"].iloc[0]), bar_close_epoch(float(frame["time"].iloc[-1]), name)
        if name == "M1" and len(frame) <= max_bars:
            return frame, first, until, warnings
        window = {"start": format_epoch_utc(first), "end": format_epoch_utc(until)}
    else:
        until = now if end is None else _utc_epoch(_parse_end_datetime(end))
        first, warnings, window = _utc_epoch(_parse_start_datetime(start)), [], {"start": start, "end": end}
    minutes = math.ceil((until - first) / 60) + 2
    try:
        bars, notes = load_bars(symbol, "M1", max(1, min(max_bars, minutes)), range_selection="last_n", **window)
    except NoHistory as exc:
        raise _empty_window(symbol, window, exc) from exc
    if len(bars) == max_bars < minutes:
        first = float(bars["time"].iloc[0])
        notes = [*notes, {
            "code": "max_m1_bars_reached",
            "message": f"Only the newest {max_bars:,} one-minute bars of the window were used.",
        }]
    return bars, first, until, warnings + notes


def _empty_window(symbol: str, window: Dict[str, Any], exc: NoHistory) -> NoHistory:
    """Name the last bar before a window that has none."""
    try:
        bars, _ = load_bars(symbol, "M1", 1, end=window["start"])
    except Exception:
        return exc
    closed = _format_time_minimal(bar_close_epoch(float(bars["time"].iloc[-1]), "M1"))
    return NoHistory(
        f"No data is available for {symbol} M1 between {window['start']} and {window['end'] or 'now'}. The last bar "
        f"before that closed at {closed}."
    )


def _load_ticks(
    symbol: str, bars: pd.DataFrame, first: float, until: float, *, price_source: str, max_ticks: int,
    retry: bool = True,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Load the usable ticks of the window, or the newest ones if it holds more than ``max_ticks``."""
    expected = int(bars["tick_volume"].sum())
    warnings: List[Dict[str, Any]] = []
    if expected > max_ticks:
        newest = bars.loc[bars["tick_volume"][::-1].cumsum()[::-1] <= max_ticks, "time"]
        first = float(newest.iloc[0]) if len(newest) else float(bars["time"].iloc[-1])
        warnings.append({
            "code": "max_ticks_reached",
            "message": f"The window holds about {expected:,} ticks, but only the newest {max_ticks:,} were used.",
        })
    window = (datetime.fromtimestamp(epoch, timezone.utc) for epoch in (first, until))
    ticks, _ = fetch_tick_frame(symbol, *window, max_ticks, retry=retry)
    if ticks.empty:
        raise WrongSetting("source", f"The terminal has no ticks of {symbol} in this window.", "Use source=m1_bars.")
    usable = usable_ticks(ticks, price_source)
    if usable.empty:
        raise WrongSetting(
            "price_source", f"The ticks of {symbol} in this window have no {price_source} price.",
            f"Use price_source={'last' if price_source == 'bid' else 'bid'}.",
        )
    problem = None
    if ticks.attrs["gave_up"]:
        problem = f"MetaTrader was too slow to load the ticks before {_format_time_minimal(ticks['epoch'].iloc[0])}."
    elif len(usable) < min(expected, max_ticks) / 2:
        problem = f"Only {len(usable):,} usable ticks exist, but the one-minute bars count {expected:,}."
    if problem:
        warnings.append({"code": "ticks_incomplete", "message": problem})
    return usable, warnings


def _choose_ticks(
    symbol: str, bars: pd.DataFrame, first: float, until: float, *, source: str, price_source: str,
    limits: Dict[str, int],
) -> Tuple[Optional[pd.DataFrame], str, List[Dict[str, Any]]]:
    """Return the ticks if the profile shall use them. Else, for ``auto``, say why it cannot.

    The bars tell how many ticks the window has, so none have to be loaded to find out.
    """
    if source == "m1_bars":
        return None, "", []
    if source == "ticks":
        ticks, warnings = _load_ticks(
            symbol, bars, first, until, price_source=price_source, max_ticks=limits["max_ticks"],
        )
        return ticks, "", warnings
    days, count = limits["max_tick_window_days"], int(bars["tick_volume"].sum())
    # A window such as "1 day ago" to "now" is a moment longer than one day.
    if until - first > days * 86_400 + 1:
        return None, f"the window is longer than max_tick_window_days={days}", []
    if count > limits["max_ticks"]:
        return None, f"the window holds about {count:,} ticks, more than max_ticks={limits['max_ticks']:,}", []
    try:
        ticks, gaps = _load_ticks(
            symbol, bars, first, until, price_source=price_source, max_ticks=limits["max_ticks"], retry=False,
        )
    except (WrongSetting, RuntimeError):
        ticks, gaps = None, []
    if ticks is None or gaps:
        return None, "the terminal lacks usable ticks for this window", []
    return ticks, "", []


def _build_profile(
    *, symbol: str, start: Optional[str], end: Optional[str], timeframe: Optional[str], source: str,
    price_source: str, volume_source: str, limits: Dict[str, int], buckets: Dict[str, Any], round_prices: bool,
    show_price: bool,
) -> Dict[str, Any]:
    gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
    gateway.ensure_connection()
    symbol, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
    with _symbol_ready_guard(symbol) as (symbol_error, info):
        if symbol_error:
            return {"error": symbol_error}
        point, digits = symbol_price_point(info), symbol_price_digits_optional(info)
        if buckets["bucket_points"] is not None and point is None:
            raise WrongSetting("bucket_points", f"{symbol} has no known point size.", "Use bucket_size instead.")
        quote = newest_quote(gateway, symbol, info) if show_price and end is None else {}

    # The loaders take the same lock, so they can only run after the guard.
    bars, first, until, warnings = _load_minutes(
        symbol, start=start, end=end, timeframe=timeframe, lookback=limits["lookback"], max_bars=limits["max_m1_bars"],
        now=broker_now_epoch(),
    )
    ticks, reason, notes = _choose_ticks(
        symbol, bars, first, until, source=source, price_source=price_source, limits=limits,
    )
    warnings += notes
    if ticks is None:
        if volume_source == "tick_count":
            raise _no_tick_count()
        basis, window = symbol_candle_price_basis(info), bars["time"]
        prices, volumes, kind = bar_observations(bars, volume_source)
        opened, closed = float(window.iloc[0]), bar_close_epoch(float(window.iloc[-1]), "M1")
        last_price = float(bars["close"].iloc[-1])
    else:
        basis, window = price_source, ticks["epoch"]
        prices, volumes, kind = tick_observations(ticks, price_source, volume_source)
        opened, closed = float(window.iloc[0]), float(window.iloc[-1])
        last_price = float(ticks[price_source].iloc[-1])
        if "side" in quote and quote["prices"][price_source]:
            quote = {**quote, "side": price_source}
    if not len(prices):
        raise WrongSetting(
            "volume_source", f"{symbol} has no {volume_source} in this window.", "Use volume_source=auto.",
        )
    try:
        profile = compute_volume_profile(prices, volumes, point=point, **buckets)
    except ValueError as exc:
        name = "bucket_size" if buckets["bucket_points"] is None else "bucket_points"
        raise WrongSetting(name, str(exc), "Use wider buckets.") from exc
    if profile["bucket_size"] != profile["wanted_bucket_size"]:
        warnings.append({
            "code": "buckets_widened",
            "message": (
                f"Buckets of {profile['wanted_bucket_size']:g} would be more than max_buckets="
                f"{buckets['max_buckets']}, so they are {profile['bucket_size']:g} wide."
            ),
        })

    def shown(price: float) -> float:
        return round_finite(price, digits) if round_prices and digits is not None else price

    answer: Dict[str, Any] = {
        "success": True,
        "symbol": symbol,
        **({"symbol_input": symbol_input} if symbol_input is not None else {}),
    }
    if show_price:
        price, fields, notes = reference_price(quote, last_price, closed)
        fields.pop("spread", None)
        place = "above" if price > profile["vah"] else "below" if price < profile["val"] else "inside"
        answer.update(fields, current_price=shown(price), position=f"{place} the value area")
        warnings = notes + warnings
    answer.update(
        poc=shown(profile["poc"]),
        vah=shown(profile["vah"]),
        val=shown(profile["val"]),
        value_area_pct=round(100 * buckets["value_area_fraction"], 4),
        window={"start": _format_time_minimal(opened), "end": _format_time_minimal(closed)},
        price_basis=basis,
        profile_source="m1_bars" if ticks is None else "ticks",
        volume_kind=kind,
        bucket_size=profile["bucket_size"],
    )
    if ticks is None:
        answer["note"] = (
            "Estimated from one-minute bars" + (f", because {reason}" if reason else "")
            + ". The volume of each bar is split equally between its low, close, and high."
        )
    answer.update(
        total_volume=round(profile["total_volume"], 2),
        poc_volume_share=round(profile["poc_volume_share"], 4),
        value_area_volume_share=round(profile["value_area_volume_share"], 4),
        m1_bars=len(bars),
        **({} if ticks is None else {"ticks": len(ticks)}),
        buckets=[
            {
                "price_low": shown(row["price_low"]),
                "price_high": shown(row["price_high"]),
                "volume": round(row["volume"], 2),
                "volume_share": round(row["volume_share"], 4),
            }
            for row in profile["buckets"]
        ],
        timezone="UTC",
        **({} if show_price else {"price_point": point}),
        **({} if digits is None else {"price_precision": digits}),
        **({"warnings": warnings} if warnings else {}),
    )
    return answer


_STANDARD_ONLY = (
    "total_volume", "poc_volume_share", "value_area_volume_share", "m1_bars", "ticks", "buckets", "price_precision",
)


def _shape_profile(answer: Dict[str, Any], detail: str) -> Dict[str, Any]:
    """Compact leaves out the buckets, standard shows those around the POC, full shows all."""
    if detail == "compact":
        return {key: value for key, value in answer.items() if key not in _STANDARD_ONLY}
    buckets = answer["buckets"]
    if detail == "standard" and len(buckets) > _SHOWN_BUCKETS:
        middle = next(at for at, row in enumerate(buckets) if row["price_high"] >= answer["poc"])
        first = min(max(0, middle - _SHOWN_BUCKETS // 2), len(buckets) - _SHOWN_BUCKETS)
        answer = {
            **answer,
            "buckets": buckets[first:first + _SHOWN_BUCKETS],
            "bucket_note": f"{_SHOWN_BUCKETS} of {len(buckets)} buckets around the POC; detail=full lists all.",
        }
    return {**answer, "detail": detail}


def compute_volume_profile_payload(
    *,
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    timeframe: Optional[str] = None,
    lookback: Optional[int] = None,
    source: str = "auto",
    price_source: str = "mid",
    volume_source: str = "auto",
    bucket_size: Optional[float] = None,
    bucket_points: Optional[float] = None,
    bucket_count: Optional[int] = None,
    max_buckets: int = 120,
    value_area_pct: float = 70.0,
    max_tick_window_days: int = _DEFAULT_MAX_TICK_WINDOW_DAYS,
    max_ticks: int = _DEFAULT_MAX_TICKS,
    max_m1_bars: int = _DEFAULT_MAX_M1_BARS,
    detail: str = "compact",
    round_prices: bool = True,
    show_price: bool = False,
) -> Dict[str, Any]:
    """Volume profile of a window, or an error payload. ``show_price`` adds where the current price stands."""
    try:
        timeframe = None if timeframe is None else known_timeframe("timeframe", timeframe)
        limits, buckets = _check_settings(
            start=start, timeframe=timeframe, lookback=lookback, max_tick_window_days=max_tick_window_days,
            max_ticks=max_ticks, max_m1_bars=max_m1_bars, bucket_size=bucket_size, bucket_points=bucket_points,
            bucket_count=bucket_count, max_buckets=max_buckets, value_area_pct=value_area_pct,
            source=(source, VolumeProfileSourceLiteral), price_source=(price_source, VolumeProfilePriceSourceLiteral),
            volume_source=(volume_source, VolumeProfileVolumeSourceLiteral),
        )
        range_error = validate_historical_range(start, end)
        if range_error is not None:
            return range_error
        answer = _build_profile(
            symbol=symbol, start=start, end=end, timeframe=timeframe, source=source, price_source=price_source,
            volume_source=volume_source, limits=limits, buckets=buckets, round_prices=round_prices,
            show_price=show_price,
        )
        if "error" in answer:
            return answer
        return _shape_profile(answer, detail if detail in {"standard", "full"} else "compact")
    except Exception as exc:
        return level_error("volume_profile_levels", exc)


@mcp.tool()
def volume_profile_levels(  # noqa: PLR0913
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    timeframe: Optional[TimeframeLiteral] = None,
    lookback: Annotated[Optional[int], Field(ge=1, le=_MAX_LOOKBACK)] = None,
    source: VolumeProfileSourceLiteral = "auto",
    price_source: VolumeProfilePriceSourceLiteral = "mid",
    volume_source: VolumeProfileVolumeSourceLiteral = "auto",
    bucket_size: Optional[float] = None,
    bucket_points: Optional[float] = None,
    bucket_count: Optional[int] = None,
    max_buckets: Annotated[int, Field(ge=1, le=MAX_PROFILE_BUCKETS)] = 120,
    value_area_pct: Annotated[float, Field(gt=0.0, le=100.0)] = 70.0,
    max_tick_window_days: Annotated[int, Field(ge=1, le=_MAX_TICK_WINDOW_DAYS)] = _DEFAULT_MAX_TICK_WINDOW_DAYS,
    max_ticks: Annotated[int, Field(ge=1, le=_MAX_TICKS)] = _DEFAULT_MAX_TICKS,
    max_m1_bars: Annotated[int, Field(ge=1, le=_MAX_M1_BARS)] = _DEFAULT_MAX_M1_BARS,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Show at which prices most of the volume traded, and where the current price stands.

    `poc` (point of control) is the price with the most volume. The value area from `val` to `vah`
    around it holds 70% of the volume.

    Without a window, the profile covers the last 240 one-minute bars, whenever they were.
    Pass `start` (and `end`), or `timeframe` with `lookback` (200 bars if left out).
    `source="auto"` uses ticks if the window has at most `max_ticks` in `max_tick_window_days`,
    else an estimate from one-minute bars; `note` says so.
    `volume_kind` tells what was counted: most FX brokers only report the number of ticks.
    For orientation, not a signal: in tests on 14 markets price turned back at these prices
    as often as at others.
    """

    return run_mt5_logged_operation(
        logger,
        operation="volume_profile_levels",
        symbol=symbol,
        start=start,
        end=end,
        timeframe=timeframe,
        lookback=lookback,
        source=source,
        price_source=price_source,
        volume_source=volume_source,
        bucket_size=bucket_size,
        bucket_points=bucket_points,
        bucket_count=bucket_count,
        max_buckets=max_buckets,
        value_area_pct=value_area_pct,
        max_tick_window_days=max_tick_window_days,
        max_ticks=max_ticks,
        max_m1_bars=max_m1_bars,
        detail=detail,
        func=lambda: compute_volume_profile_payload(
            symbol=symbol, start=start, end=end, timeframe=timeframe, lookback=lookback, source=source,
            price_source=price_source, volume_source=volume_source, bucket_size=bucket_size,
            bucket_points=bucket_points, bucket_count=bucket_count, max_buckets=max_buckets,
            value_area_pct=value_area_pct, max_tick_window_days=max_tick_window_days, max_ticks=max_ticks,
            max_m1_bars=max_m1_bars, detail=detail, show_price=True,
        ),
    )
