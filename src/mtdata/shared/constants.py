"""Canonical shared constants module."""

from __future__ import annotations

# MT5 order and position volume is expressed in broker-defined lots.
BROKER_VOLUME_UNIT = "broker_lot"

# Approximate seconds per bar for each timeframe (no MT5 dependency)
TIMEFRAME_SECONDS = {
    "M1": 60,
    "M2": 120,
    "M3": 180,
    "M4": 240,
    "M5": 300,
    "M6": 360,
    "M10": 600,
    "M12": 720,
    "M15": 900,
    "M20": 1200,
    "M30": 1800,
    "H1": 3600,
    "H2": 7200,
    "H3": 10800,
    "H4": 14400,
    "H6": 21600,
    "H8": 28800,
    "H12": 43200,
    "D1": 86400,
    "W1": 604800,
    "MN1": 2592000,
}

# Bars whose boundaries follow broker trading sessions instead of fixed UTC spans.
CALENDAR_TIMEFRAMES = frozenset({"D1", "W1", "MN1"})

SERVICE_NAME = "MetaTrader5 Market Data Server"
TICKS_LOOKBACK_DAYS = 30
# A symbol that was hidden has zeros for about 43 ms after it was switched on, and then its last quote (seen on a demo
# account). Look often, because a scan of all symbols waits for each of them.
DATA_READY_TIMEOUT = 3.0
DATA_POLL_INTERVAL = 0.02
FETCH_RETRY_ATTEMPTS = 3
FETCH_RETRY_DELAY = 0.3
# MT5 downloads missing bars only after the first request for them. This usually takes
# less than 0.2 s, so look again often, but give up soon enough for scans of many symbols.
HISTORY_SYNC_TIMEOUT = 1.0
HISTORY_SYNC_POLL = 0.05
SANITY_BARS_TOLERANCE = 3
# Most bars that one request may load. For bars that it has not stored yet, the
# terminal downloads years of minute data and answers no program until it is done.
MAX_HISTORY_BARS = 100_000
# What one read may cover: those bars and room for a warm-up, or for closed hours within a period.
MAX_BARS_PER_READ = MAX_HISTORY_BARS * 3 // 2
# No market stays closed for longer, so a later first bar means that there are no older ones.
LONGEST_CLOSURE_SECONDS = 10 * 86_400

DEFAULT_TIMEFRAME = "H1"
# The average of three simple methods. On prices of 15 markets, its errors were 0.1% larger
# than those of repeating the last price at 12 bars and 0.2% at 48 bars. Those of theta,
# one of the three, were 0.4% and 1.0% larger.
DEFAULT_FORECAST_METHOD = "ensemble"
# For volume, the size of bars and other targets than prices and returns. Those can be forecast, and theta made 3%
# smaller errors than that average on volume and 2% on true ranges, at 783 past points from M5 to D1.
DEFAULT_TARGET_METHOD = "theta"
DEFAULT_VOLATILITY_METHOD = "adaptive"
DEFAULT_ROW_LIMIT = 50

# Simulated fills: about half a second of ordinary price movement, always
# against the trader.
DEFAULT_SLIPPAGE_BPS = 0.2
# Averages of 10 and 30 bars trade almost twice as often, which costs more than it earns.
DEFAULT_FAST_PERIOD = 20
DEFAULT_SLOW_PERIOD = 50

SIMPLIFY_DEFAULT_METHOD = "lttb"
SIMPLIFY_DEFAULT_MODE = "select"
# A line through so many closes lies 1.3% of the chart's height away from the others on average, from a week of M1 to five
# years of D1, and alike in both halves of 15 markets. With 100 points it is 2.0%, with 400 it is 0.8%.
SIMPLIFY_DEFAULT_POINTS = 200

# Shared timeframe mapping. Values are the documented MetaTrader 5 period
# codes so this module stays adapter-free at import time.
TIMEFRAME_MAP = {
    "M1": 1,
    "M2": 2,
    "M3": 3,
    "M4": 4,
    "M5": 5,
    "M6": 6,
    "M10": 10,
    "M12": 12,
    "M15": 15,
    "M20": 20,
    "M30": 30,
    "H1": 16385,
    "H2": 16386,
    "H3": 16387,
    "H4": 16388,
    "H6": 16390,
    "H8": 16392,
    "H12": 16396,
    "D1": 16408,
    "W1": 32769,
    "MN1": 49153,
}

