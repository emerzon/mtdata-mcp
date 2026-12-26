"""labels_triple_barrier: what came after each past bar, the target, the stop or neither."""

import logging
from functools import partial
from typing import Annotated, Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import normalize_output_detail
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..analytics.barrier_labels import (
    DEFAULT_DISTANCE,
    WARMUP,
    Levels,
    label_bars,
    summarize_labels,
    usual_moves,
)
from ..services.data_service import (
    NoHistory,
    fetch_history_frame,
    history_with_warmup,
)
from ..shared.constants import MAX_HISTORY_BARS
from ..shared.schema import BarrierPairSpec, DetailLiteral, SpreadBps, TimeframeLiteral
from ..utils.barriers import (
    get_pip_size,
    get_tick_size,
    normalize_same_bar_policy,
    normalize_trade_direction,
    resolve_barrier_prices,
    unresolved_barrier_price_error,
)
from ..utils.coercion import exact_integer, round_significant
from ..utils.formatting import format_number
from ..utils.mt5 import (
    ensure_mt5_connection_or_raise,
    get_symbol_info_cached,
    mt5,
    resolve_public_symbol,
    symbol_price_digits,
    symbol_price_point,
)
from ..utils.ohlcv import observed_real
from ..utils.time import bar_close_epoch, format_epoch_utc
from ..utils.utils import validate_historical_range
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway

logger = logging.getLogger(__name__)

# Fifty labels in a row had a target rate from 0 to 92%, whatever the market. 2,000 cover some hundred separate outcomes.
_DEFAULT_LABELS = 2_000
_ROWS = {"compact": 10, "standard": 50, "full": 200}
_LOWEST_SPREAD = "after the lowest spread of each bar"  # MetaTrader keeps no other one.
_FEWEST_OUTCOMES = 30


def _refuse(message: str, code: str = "invalid_input", **guidance: Any) -> Dict[str, Any]:
    return build_error_payload(message, code=code, operation="labels_triple_barrier", **guidance)


def _count(name: str, value: Any) -> Optional[int]:
    try:
        number = None if value is None else exact_integer(value)
    except ValueError:
        number = 0
    if number is not None and number < 1:
        raise ValueError(f"{name} must be a whole number of at least 1.")
    return number


def _spreads(bars: pd.DataFrame, point: Optional[float], spread_bps: Optional[float]) -> Optional[np.ndarray]:
    """What a round trip pays at each bar, in units of the price: the lowest spread of the bar, or a fixed share.

    None means that no bar holds one. The lowest spread of four hours or a day is often zero.
    """
    closes = bars["close"].to_numpy(dtype=float)
    if spread_bps is not None:
        return closes * spread_bps / 10_000
    if not point or "spread" not in bars:
        return None
    spreads = observed_real(bars["spread"]).fillna(0).to_numpy(dtype=float) * point
    return spreads if spreads.any() else None


def _levels(barrier: Optional[BarrierPairSpec], symbol: str, direction: str, moves: np.ndarray) -> Levels:
    """How to find the target and the stop of an entry. A ValueError says why a unit does not fit the symbol."""
    tick, pip = get_tick_size(symbol), None
    if barrier is None:
        return lambda bar, entry: resolve_barrier_prices(
            price=entry, direction=direction, tick_size=tick,
            tp_pct=100 * DEFAULT_DISTANCE * moves[bar], sl_pct=100 * DEFAULT_DISTANCE * moves[bar],
        ) if np.isfinite(moves[bar]) else (None, None)
    distances = barrier.as_legacy_kwargs()
    if barrier.unit == "pips":
        pip = get_pip_size(symbol)
    if (barrier.unit == "pips" and not pip) or (barrier.unit == "ticks" and not tick):
        raise ValueError(unresolved_barrier_price_error(**distances, tick_size=tick, pip_size=pip))
    return lambda _bar, entry: resolve_barrier_prices(
        price=entry, direction=direction, tick_size=tick, pip_size=pip, **distances,
    )


def _percent(value: float) -> str:
    return f"{format_number(round_significant(value, 2))}%"


def _nothing_labeled(barrier: Optional[BarrierPairSpec], closes: np.ndarray, spreads: np.ndarray) -> str:
    if barrier is not None and barrier.unit == "price":
        return (
            f"No entry lies between {barrier.take_profit:g} and {barrier.stop_loss:g}: the price went from "
            f"{closes.min():g} to {closes.max():g}. unit=price means levels, not distances, and for a short trade the "
            "target is the lower one."
        )
    return (
        "No entry has room between its levels. They must lie above zero, and farther away than the spread, which is "
        f"{_percent(100 * float(np.mean(spreads / closes)))} of the price on average. spread_bps=0 leaves the spread out."
    )


def _verdict(summary: Dict[str, Any], charged: str) -> str:
    """Say what the labels brought, and whether that is more than costs and chance explain."""
    average, expected = summary["avg_result_pct"], summary["avg_result_without_direction_pct"]
    found = f"The average trade brought {_percent(average)} {charged}"
    if summary["avg_result_range_pct"] is None:
        return f"{found}. These are too few labels to say more."
    low, high = summary["avg_result_range_pct"]
    found += f" (95% range {_percent(low)} to {_percent(high)})."
    if charged == _LOWEST_SPREAD:
        found += " Real costs are higher."
    found += f" Without a direction, it would be {_percent(expected)}, so "
    if low <= expected <= high:
        return found + "this shows no direction beyond chance."
    return found + f"the price moved {'with' if average > expected else 'against'} these trades in this period."


def _cautions(summary: Dict[str, Any], charged: str) -> List[str]:
    """Reasons to trust the numbers less, with what to do about them."""
    found = []
    usual, outcomes = summary["usual_move_pct"], summary["independent_outcomes"]
    if (timeouts := summary["counts"]["timeout"] / summary["labels"]) >= 0.8:
        found.append(
            f"{timeouts:.0%} of the labels are timeouts, so they say little."
            + (f" The usual move over the horizon is {_percent(usual)}." if usual else "")
            + " Set nearer levels or a longer horizon, or omit barrier."
        )
    if outcomes < _FEWEST_OUTCOMES:
        found.append(
            f"Labels of neighbouring bars share their future, so these are worth about {outcomes} separate outcomes. "
            "Use a longer lookback for rates that mean something."
        )
    if (share := summary["avg_spread_pct"] / summary["avg_stop_loss_pct"]) > 0.1:
        found.append(
            f"The spread is {share:.0%} of the distance to the stop, and costs much of each trade."
            + (" Bars hold only their lowest spread, so real costs are higher." if charged == _LOWEST_SPREAD else "")
        )
    return found


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: _rounded(item) for name, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return round_significant(value, 3) if isinstance(value, float) else value


def _rows(labels: pd.DataFrame, times: np.ndarray, timeframe: str, digits: int) -> List[Dict[str, Any]]:
    def moment(epoch: float) -> Optional[str]:
        return format_epoch_utc(epoch, timespec="minutes")

    return [
        {
            "entry_bar_open_time": moment(times[row.bar]),
            "entry_price_available_at": moment(bar_close_epoch(times[row.bar], timeframe)),
            "label": row.label,
            "outcome": row.outcome,
            "result_pct": round(row.result_pct, 4),
            "holding_bars": row.holding_bars,
            "exit_bar_open_time": moment(times[row.bar + row.holding_bars]),
            **{name: round(getattr(row, name), digits or 8) for name in ("entry_price", "tp_price", "sl_price")},
            **({"same_bar": True} if row.same_bar else {}),
        }
        for row in labels.itertuples(index=False)
    ]


@mcp.tool()
def labels_triple_barrier(
    symbol: str,
    barrier: Optional[BarrierPairSpec] = None,
    timeframe: TimeframeLiteral = "H1",
    limit: Annotated[Optional[int], Field(ge=1)] = None,
    horizon: Annotated[int, Field(ge=1)] = 12,
    direction: Literal["long", "short"] = "long",
    label_on: Literal["close", "high_low"] = "high_low",
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first",
    spread_bps: SpreadBps = None,
    detail: DetailLiteral = "compact",
    lookback: Annotated[Optional[int], Field(ge=1, le=MAX_HISTORY_BARS)] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Label each past bar by what came after it: 1 for the take-profit, -1 for the stop-loss, 0 for neither in time.

    summary shows how often that happened and what the trades brought on average after the spread, by default the lowest
    of each bar, next to a market without direction. It covers all bars, not only those with a signal, and shows what
    your own entries have to beat.

    Without barrier, both levels lie at 0.75 times the move that is usual over the horizon, learned from the bars before
    each entry. A trade enters at the close of its bar. Bars hold only their lowest spread, so real costs are higher.

    Each label looks at the bars after its entry. So it is a target to learn, and never a feature. Features may use what
    was known at entry_price_available_at.
    """

    def _run() -> Dict[str, Any]:
        range_error = validate_historical_range(start, end or as_of)
        if range_error is not None:
            return {**range_error, "operation": "labels_triple_barrier"}
        if as_of and (start or end):
            return _refuse(
                "as_of cannot be combined with start or end.", "conflicting_time_controls",
                remediation="Use as_of or end for the newest bars up to a moment, or start and end for a period.",
            )
        try:
            pair = None if barrier is None else BarrierPairSpec.model_validate(barrier)
        except ValueError as exc:
            return _refuse(f"barrier cannot be used: {exc}", "barrier_invalid", example=(
                "{\"unit\":\"pct\",\"take_profit\":0.5,\"stop_loss\":0.5}"
            ))
        try:
            bars_ahead, wanted, most_rows = _count("horizon", horizon), _count("lookback", lookback), _count("limit", limit)
            policy = normalize_same_bar_policy(same_bar_policy)
            side, problem = normalize_trade_direction(direction)
            if problem or side is None:
                raise ValueError(problem)
            if label_on not in ("close", "high_low"):
                raise ValueError("label_on must be close or high_low.")
            level = normalize_output_detail(detail)
        except ValueError as exc:
            return _refuse(str(exc))

        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        name, symbol_input = resolve_public_symbol(symbol, gateway=gateway)
        info = get_symbol_info_cached(name)
        only_first = bool(start and not end and wanted)
        labeled = wanted or _DEFAULT_LABELS
        count = max(labeled, min(labeled + bars_ahead, MAX_HISTORY_BARS))  # Too many labels are refused, not cut.
        try:
            bars, first = history_with_warmup(
                partial(fetch_history_frame, name, timeframe), count, max(0, min(WARMUP, MAX_HISTORY_BARS - count)),
                start=start, end=end or as_of, only_first=only_first,
            )
        except NoHistory as exc:
            return _refuse(str(exc), "insufficient_data")
        except (RuntimeError, ValueError) as exc:
            return _refuse(str(exc), "labels_fetch_failed")
        entries = range(first, len(bars) - bars_ahead)
        if not len(entries):
            return _refuse(
                f"A label needs its bar and {bars_ahead} after it, but there are only {len(bars) - first} bars.",
                "insufficient_data", remediation="Use a shorter horizon or a longer period.",
            )

        warnings: List[str] = list(bars.attrs.get("warnings", ()))
        if only_first and len(entries) == wanted:
            warnings.append(
                f"Only the first {wanted:,} bars since start are labeled, because lookback is set. Omit it to go on until "
                "now."
            )
        elif start and end and wanted:
            warnings.append("lookback has no effect together with start and end: all bars between them are labeled.")
        spreads = _spreads(bars, symbol_price_point(info), spread_bps)
        charged = _LOWEST_SPREAD if spread_bps is None else "after your spread"
        if spreads is None:
            spreads, charged = np.zeros(len(bars)), "without a spread"
            warnings.append("The bars hold no spread, so none is charged. Set spread_bps to charge one.")
        closes, times = bars["close"].to_numpy(dtype=float), bars["time"].to_numpy(dtype=float)
        moves = usual_moves(closes, bars_ahead)
        settings: Dict[str, Any] = dict(
            horizon=bars_ahead, long=side == "long", spreads=spreads, policy=policy, on_close=label_on == "close",
        )
        try:
            labels = label_bars(bars, entries, _levels(pair, name, side, moves), **settings)
        except ValueError as exc:
            return _refuse(str(exc), "barrier_invalid")
        window = slice(entries.start, entries.stop)
        unknown = int(np.isnan(moves[window]).sum()) if pair is None else 0
        if unknown == len(entries):
            return _refuse(
                "There are too few bars before these to know the usual move. Set barrier, or label later bars.",
                "insufficient_data",
            )
        if labels.empty:
            return _refuse(_nothing_labeled(pair, closes[window], spreads[window]), "barrier_invalid")
        if unknown:
            warnings.append(
                f"The first {unknown:,} bars have no label, because too few bars before them show the usual move."
            )
        if without_room := len(entries) - unknown - len(labels):
            warnings.append(
                f"{without_room:,} of {len(entries):,} bars have no label, because their price or the spread leaves no room "
                "between the levels."
            )

        summary = summarize_labels(labels, bars, moves, **settings)
        warnings += _cautions(summary, charged)
        average_spread = summary.pop("avg_spread_pct")
        if charged == _LOWEST_SPREAD:
            summary["avg_lowest_spread_pct"] = average_spread
        if pair is not None and pair.unit == "pct":  # barrier names these distances already.
            del summary["avg_take_profit_pct"], summary["avg_stop_loss_pct"]
        shown = labels.tail(0 if level == "summary" else most_rows or _ROWS[level])
        return {
            "success": True,
            "symbol": name,
            **({"symbol_input": symbol_input} if symbol_input is not None else {}),
            "timeframe": timeframe,
            "direction": side,
            "horizon": bars_ahead,
            "barrier": pair.model_dump(exclude={"kind"}) if pair else {
                "unit": "usual_move", "take_profit": DEFAULT_DISTANCE, "stop_loss": DEFAULT_DISTANCE,
            },
            "verdict": _verdict(summary, charged),
            "summary": _rounded(summary),
            "first_entry": format_epoch_utc(times[labels["bar"].iloc[0]], timespec="minutes"),
            "last_entry": format_epoch_utc(times[labels["bar"].iloc[-1]], timespec="minutes"),
            **({"data": _rows(shown, times, timeframe, symbol_price_digits(info))} if len(shown) else {}),
            **({"warnings": warnings} if warnings else {}),
        }

    return run_mt5_logged_operation(
        logger, operation="labels_triple_barrier", symbol=symbol, timeframe=timeframe, direction=direction, horizon=horizon,
        detail=detail, func=_run,
    )
