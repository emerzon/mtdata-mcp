"""The candles that have closed at the end of a wait."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Tuple

from mtdata.services.data_service.candles import fetch_history_frame
from mtdata.shared.request_context import pause
from mtdata.utils.coercion import round_significant
from mtdata.utils.mt5 import symbol_price_digits, symbol_price_point
from mtdata.utils.quote import tick_epoch
from mtdata.utils.time import format_epoch_utc, timeframe_bar_open_epoch

_LOADING_SECONDS = 3.0
_LOADING_POLL_SECONDS = 0.2


def closed_candles(
    symbols: List[str], timeframe: str, closes: float, *, gateway: Any, closures: Mapping[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load the candle of each symbol that closed at this time, and say why some are missing.

    MetaTrader answers from its own files first and loads what is missing then, so this looks again for a moment.
    """
    candles, failures = [], []
    until = time.monotonic() + _LOADING_SECONDS
    for symbol in symbols:
        if symbol in closures:
            code, problem = "market_closed", f"{symbol} is closed until {closures[symbol]['assumed_closure_end']}."
        else:
            candle, code, problem = _closed_candle(symbol, timeframe, closes, gateway, until)
            if candle is not None:
                candles.append(candle)
                continue
        failures.append({"symbol": symbol, "error_code": code, "error": problem})
    return candles, failures


def _closed_candle(symbol: str, timeframe: str, closes: float, gateway: Any, until: float) -> tuple[Any, str, str]:
    opened = timeframe_bar_open_epoch(closes - 0.001, timeframe)
    while True:
        try:
            bars = fetch_history_frame(symbol, timeframe, 3, include_incomplete=True, gateway=gateway)
            found = bars[bars["time"] == opened]
            if len(found):
                return _candle(symbol, found.iloc[-1], gateway.symbol_info(symbol)), "", ""
            quoted = tick_epoch(gateway.symbol_info_tick(symbol)) or 0.0
            if quoted < opened or bars["time"].iloc[-1] > opened:
                period = f"between {format_epoch_utc(opened)} and {format_epoch_utc(closes)}"
                return None, "no_quotes_in_candle", f"{symbol} was not quoted {period}, so there is no {timeframe} candle."
            problem = f"MetaTrader has not loaded the last {timeframe} candle of {symbol} yet. Ask data_fetch_candles for it."
        except Exception as exc:
            problem = f"The last {timeframe} candle of {symbol} could not be read: {exc}"
        if time.monotonic() >= until:
            return None, "wait_event_closed_candle_unavailable", problem
        pause(_LOADING_POLL_SECONDS)


def _candle(symbol: str, bar: Any, info: Any) -> Dict[str, Any]:
    digits, point = symbol_price_digits(info), symbol_price_point(info)
    candle = {
        "symbol": symbol,
        "open_time_utc": format_epoch_utc(bar["time"]),
        **{name: float(bar[name]) for name in ("open", "high", "low", "close")},
        "tick_volume": int(bar["tick_volume"]),
        "change_pct": round_significant((bar["close"] / bar["open"] - 1) * 100, 3),
        "range_pct": round_significant((bar["high"] - bar["low"]) / bar["open"] * 100, 3),
    }
    if bar.get("real_volume"):
        candle["real_volume"] = int(bar["real_volume"])
    if point and bar.get("spread") is not None:
        # The lowest spread inside the bar is all that MetaTrader stores.
        candle.update(spread_low=round(bar["spread"] * point, digits), spread_low_points=int(bar["spread"]))
    return candle
