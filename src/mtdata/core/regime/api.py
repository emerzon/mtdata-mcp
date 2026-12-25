"""The tool regime_detect: how volatile a market is, whether its price trends, and when that changed."""

import logging
from functools import partial
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import Field

from ...analytics.market_state import EARLIER_BARS, RECENT_BARS
from ...analytics.volatility_changes import bars_for_hours
from ...forecast.common import log_returns_from_prices
from ...services.data_service.candles import (
    NoHistory,
    fetch_history_frame,
    history_with_warmup,
)
from ...shared.constants import MAX_HISTORY_BARS, TIMEFRAME_SECONDS
from ...shared.execution_logging import run_logged_operation
from ...shared.runtime_metadata import attach_mt5_source
from ...shared.schema import DenoiseSpecInput, DetailLiteral, TimeframeLiteral
from ...utils.denoise import DenoiseFailed, filtered_closes, normalize_denoise_spec
from ...utils.freshness import completed_bar_freshness_fields
from ...utils.mt5 import ensure_mt5_connection_or_raise, resolve_public_symbol
from ...utils.time import bar_close_epoch, format_epoch_utc
from ...utils.utils import validate_historical_range
from .._mcp_instance import mcp
from ..mt5_gateway import create_mt5_gateway, mt5_connection_error
from .answers import Window, describe, shorten
from .settings import (
    FEWEST_BARS,
    Refused,
    Request,
    options_without_effect,
    read_request,
    settings_used,
)

logger = logging.getLogger(__name__)

# Filters need some bars before the first one that counts.
_BARS_FOR_FILTERS = 20
# A warning says that the market is closed.
_ABOUT_A_CLOSED_MARKET = (
    "note", "assumed_closure_start", "assumed_closure_end", "assumed_closure_seconds", "holiday", "market_venue",
    "session_calendar",
)


@mcp.tool()
def regime_detect(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    method: Literal["rule_based", "hmm", "gmm", "ms_ar", "clustering", "garch", "bocpd", "pelt", "all"] = "rule_based",
    lookback: Annotated[Optional[int], Field(ge=FEWEST_BARS, le=MAX_HISTORY_BARS)] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    denoise: DenoiseSpecInput = None,
    detail: DetailLiteral = "compact",
    min_regime_bars: Annotated[Optional[int], Field(ge=1)] = None,
    max_regimes: Annotated[int, Field(ge=1)] = 3,
    include_series: bool = False,
) -> Dict[str, Any]:
    """Tell the regime of a market: are its moves small or large now, and does its price trend beyond chance?

    The label is calm, normal or volatile, compared with the bars before. It does not say where the price goes next.
    Other methods tell since when a phase lasts (hmm, gmm, ms_ar, clustering), what to expect of the next bar (garch), or
    when the size of the moves changed last (bocpd, pelt).
    """

    def _run() -> Dict[str, Any]:
        try:
            request = read_request(
                method, timeframe, params, has_start=bool(start), lookback=lookback, min_regime_bars=min_regime_bars,
            )
            spec = _read_filter(denoise, method)
            if problem := validate_historical_range(start, end):
                return problem
            gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
            if problem := mt5_connection_error(gateway):
                return problem
            name, asked_for = resolve_public_symbol(symbol, gateway=gateway)
            window, warnings = _load(name, timeframe, request, start, end, spec)
            if method == "all" and spec:
                del request.methods["rule_based"]
                warnings.append("rule_based is left out, because a smoothed price looks like a trend even if there is none.")
            answer = describe(window, request.methods, request.min_regime_bars)
        except Refused as exc:
            return exc.payload
        except NoHistory as exc:
            return {"error": str(exc), "error_code": "no_data"}
        except (RuntimeError, ValueError) as exc:  # from the loader
            return {"error": str(exc)}
        warnings += answer.pop("warnings", [])
        warnings += options_without_effect(method, detail, min_regime_bars, include_series)
        last_open, bars = float(window.times[-1]), len(window.analysed)
        out = {
            "success": True, "symbol": name, **({"symbol_input": asked_for} if asked_for else {}),
            "timeframe": timeframe, "method": method,
            **shorten(answer, detail, max_regimes, window if include_series else None),
            **({"denoise_method": spec["method"]} if spec else {}),
        }
        if detail == "full":
            out["analysis_window"] = {"start": window.opened(0), "end": window.opened(bars - 1), "bars": bars}
            out["params_used"] = settings_used(method, request)
        elif detail != "summary" and method != "rule_based":  # whose trend has a number of bars
            out["bars_analyzed"] = bars
        out.update(data_as_of=format_epoch_utc(bar_close_epoch(last_open, timeframe)), timezone="UTC")
        if not end:
            left_out = _ABOUT_A_CLOSED_MARKET[:1] if detail == "full" else _ABOUT_A_CLOSED_MARKET
            age = completed_bar_freshness_fields(name, timeframe, last_open, item="bar")
            out.update({key: value for key, value in age.items() if key not in left_out})
        if warnings:
            out["warnings"] = list(dict.fromkeys(warnings))
        return attach_mt5_source(out)

    return run_logged_operation(
        logger, operation="regime_detect", symbol=symbol, timeframe=timeframe, method=method, lookback=lookback,
        start=start, end=end, detail=detail, func=_run,
    )


def _read_filter(denoise: Any, method: str) -> Optional[Dict[str, Any]]:
    try:
        spec = normalize_denoise_spec(denoise)
    except ValueError as exc:
        raise Refused(str(exc), code="invalid_denoise_parameter") from exc
    if not spec or spec["method"] == "none":
        return None
    if method == "rule_based":
        raise Refused(
            "denoise does not go with method=rule_based: a smoothed price looks like a trend even if there is none.",
            code="incompatible_parameters", remediation="Leave denoise out, or choose another method, such as hmm.",
        )
    return spec


def _load(
    symbol: str, timeframe: str, request: Request, start: Optional[str], end: Optional[str], spec: Optional[Dict[str, Any]],
) -> Tuple[Window, List[str]]:
    """The returns that the methods need, with those before the analysed ones that only show what is usual."""
    seconds, needed = TIMEFRAME_SECONDS[timeframe], _BARS_FOR_FILTERS if spec else 0
    if "rule_based" in request.methods:
        needed = max(needed, RECENT_BARS + EARLIER_BARS)
    if not request.methods.keys().isdisjoint(("bocpd", "pelt")):
        needed = max(needed, bars_for_hours(seconds))
    count = 0 if start else min(request.bars, MAX_HISTORY_BARS - 1)
    before = max(needed - count, _BARS_FOR_FILTERS if spec else 0)
    frame, first = history_with_warmup(
        partial(fetch_history_frame, symbol, timeframe), count + 1, min(before, MAX_HISTORY_BARS - count - 1),
        start=start, end=end,
    )
    if start and request.lookback:
        first = max(first, len(frame) - request.lookback - 1)
    warnings = list(frame.attrs.get("warnings") or ())
    if len(frame) - first <= FEWEST_BARS:
        raise Refused(f"There are only {len(frame) - first} bars to analyse. At least {FEWEST_BARS + 1} are needed.")
    if max(frame.attrs.get("invalid_candle_epochs") or (0.0,)) > frame["time"].iloc[-1]:
        raise Refused(
            "The newest bar has impossible prices, so the present state is unknown.", code="regime_invalid_history",
            remediation="Ask again after the next bar, or set an end before that bar.",
        )
    closes = frame["close"].to_numpy(dtype=float)
    if spec:
        closes, notes = _smooth(frame, spec)
        warnings += notes
        skipped = int(np.isfinite(closes).argmax())
        frame, closes, first = frame.iloc[skipped:], closes[skipped:], max(0, first - skipped)
    returns = log_returns_from_prices(closes)
    if not returns[first:].any():
        raise Refused(f"The price of {symbol} did not move in these {len(returns) - first} bars.")
    return Window(returns, frame["time"].to_numpy(dtype=float), first, seconds), warnings


def _smooth(frame: Any, spec: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
    raw = np.array(frame["close"], dtype=float)
    try:
        smoothed, notes = filtered_closes(frame, spec)
    except DenoiseFailed as exc:
        raise Refused(
            f"The filter {spec['method']} failed, so there is no answer for smoothed prices. {exc}", code="denoise_failed",
            remediation="Correct the settings of the filter; denoise_describe lists them. Or leave denoise out.",
        ) from exc
    closes = smoothed.to_numpy(dtype=float)
    known = np.isfinite(closes)
    if not known.any() or not known[known.argmax():].all():
        raise Refused(f"The filter {spec['method']} left gaps in the prices.", code="denoise_failed")
    if not np.allclose(closes, raw, rtol=1e-9, atol=0):  # otherwise a note of the filter says that it changed nothing
        notes.append(
            f"Prices were smoothed with {spec['method']} first. So this is the volatility of the smoothed prices, and the "
            "filter can create phases and changes by itself."
        )
    if spec["causality"] == "zero_phase":
        notes.append("This filter uses later bars, so the answer is no use for live trading.")
    return closes, notes
