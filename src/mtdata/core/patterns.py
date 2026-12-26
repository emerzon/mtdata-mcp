import logging
from typing import Any, Dict

from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..utils.mt5 import ensure_mt5_connection_or_raise
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway
from .patterns_requests import PatternsDetectRequest
from .patterns_use_cases import run_patterns_detect

logger = logging.getLogger(__name__)


@mcp.tool()
def patterns_detect(
    request: PatternsDetectRequest,
) -> Dict[str, Any]:
    """Find candlestick, chart (classic) and harmonic patterns, fractal levels and Elliott waves in a price chart.

    They describe past prices. In our tests none of them told the next move better than a coin. Every mode answers
    with one table, latest pattern first. mode=all searches M30, H1, H4, D1 and W1 with all of them.

    Parameters:
    -----------
    symbol : str (REQUIRED)
        Trading symbol to analyze (e.g., "EURUSD", "GBPUSD", "BTCUSD")

    timeframe : str, optional
        H1 if omitted. mode="elliott" scans H1, H4 and D1 then, and mode="all" M30, H1, H4, D1 and W1.

    mode : str, optional (default="candlestick")
        - "candlestick": names for one to five candles in a row (doji, hammer, engulfing, etc.)
        - "classic": chart patterns (double tops, triangles, flags, trend lines, etc.) with the price that
          completes them, target and invalidation price
        - "harmonic": swings with Fibonacci ratios (ABCD, Gartley, Bat, Butterfly, Crab, etc.)
        - "fractal": the nearest unbroken fractal highs and lows (Bill Williams) as resistance and support
        - "elliott": five-wave impulses and three-wave corrections with their start and end prices
        - "all": all of these

    detail : str, optional (default="compact")
        - "compact": the first `top_k` patterns, one short row each
        - "summary": only how many there are
        - "full": with their turning points, and all of them unless `top_k` or mode="all" limits them

    lookback : int, optional
        How many bars ago a listed pattern may have ended or broken: 150 by default, or all bars since `start`.
        The detectors always see 300 bars more, so the same chart has the same patterns whatever the number.

    start/end : str, optional
        List only patterns of this period (UTC).

    top_k : int, optional
        How many rows to show, with mode="all" of each mode. For fractals it counts the levels on each side of the
        price. By default 3, or with detail="full" all of them, but 20 with mode="all".

    include_completed : bool, optional (default=False)
        A break is listed for 5 bars ("broke up 2 bars ago"), and a single trend line while the price is within
        2 ATR of it. Set true to list the others, too, which `hidden_patterns` counts otherwise.

    robust_only : bool, optional (default=False)
        Search only well-known candlestick patterns of two bars or more, such as engulfing and morning star.

    whitelist : str, optional
        Names of candlestick patterns to search, with commas (e.g., "doji,hammer,engulfing").

    denoise : str or dict, optional
        Smooth the prices before the search. All prices in the answer are real ones nevertheless.

    config : dict, optional
        Settings of the detectors. With mode="all", nest them below a mode to reach only that one. An unknown key
        is an error that lists the valid ones.
        Chart patterns:
        - swing_atr: smallest swing in average bar ranges (default 3)
        - native_multiscale: true to search swings of several sizes at once
        - native_scale_factors: factors of swing_atr for that (default [0.8, 1, 1.25])
        - scan_historical: true to list the patterns of the past, too, each with the bar at which it could first
          be seen (use with include_completed)
        Elliott waves:
        - swing_atr: smallest wave in average bar ranges (default 3)
        - pattern_types: ["impulse", "correction"], max_pattern_span_bars
        - scan_timeframes: what to scan when no timeframe is given
        Fractal levels:
        - left_bars, right_bars: how many neighbours a high or low must top (default 2)
        - breakout_basis: "close" (default) or "high_low"
        - volume_profile: true to compare the levels with a volume profile
        Harmonic patterns:
        - pattern_types: such as ["gartley", "bat", "crab", "abcd"]
        - swing_atr: smallest leg in average bar ranges (default 3)
        - ratio_tolerance: how far a ratio may be off (default 0.06)
        - stop_buffer_atr: room before a pattern is void (default 0.5)

    engine : str, optional
        Where chart patterns come from: "native", "stock_pattern" (a library that has to be installed by hand), or
        both with a comma.

    ensemble : bool, optional (default=False)
        Search chart patterns with all engines. `source_engines` names those that found a pattern, and what most of
        them found comes first.

    include_series : bool, optional (default=False)
        Add the closes and times of all analysed bars. `series_time` chooses "string" or "epoch".

    allow_partial : bool, optional (default=True)
        Keep what was found if a part of a scan fails. Set false to return `success=false` then.

    Returns:
    --------
    dict
        - last_close: the price from which all distances run
        - n_patterns: how many there are, `patterns_shown` of them in the table
        - patterns: the table
        - first_bar, last_bar, searched_bars: which bars were searched
        - usual_bar_range: the median ATR(14) of the last 300 bars. Distances named bar_ranges count in it. A scan has
          all four per timeframe in `timeframes`, with the number of patterns.

    Examples:
    ---------
    patterns_detect(symbol="EURUSD")
    patterns_detect(symbol="EURUSD", mode="all")
    patterns_detect(symbol="EURUSD", timeframe="M15", lookback=5, robust_only=True)
    patterns_detect(symbol="GBPUSD", mode="classic", include_completed=True)
    patterns_detect(symbol="EURUSD", mode="fractal", config={"breakout_basis": "high_low"})
    patterns_detect(symbol="BTCUSD", mode="elliott", timeframe="H4", detail="full")
    """
    gateway = create_mt5_gateway(ensure_connection_impl=ensure_mt5_connection_or_raise)
    return run_mt5_logged_operation(
        logger,
        operation="patterns_detect",
        symbol=request.symbol,
        timeframe=request.timeframe,
        mode=request.mode,
        detail=request.detail,
        func=lambda: run_patterns_detect(request, gateway),
    )
