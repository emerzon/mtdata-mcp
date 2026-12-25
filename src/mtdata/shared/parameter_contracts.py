from __future__ import annotations

from typing import Final

PARAMETER_HELP: Final[dict[str, str]] = {
    "symbol": "Trading symbol (e.g. EURUSD).",
    "group": (
        "MT5 symbol group path (for example Forex\\Majors). Mutually exclusive "
        "with explicit symbol selectors when supported."
    ),
    "timeframe": "MT5 timeframe (e.g. H1/M30/D1).",
    "max_lag": "Maximum lag in bars for lagged statistical tests.",
    "significance": "p-value threshold for statistical significance.",
    "normalize": "Normalize input price series before analysis.",
    "trend": "Cointegration trend term to include in the test model.",
    "rsi_length": "RSI lookback period in bars.",
    "sma_period": "Simple moving-average lookback period in bars.",
    "min_price_change_pct": "Minimum price-change filter in percent.",
    "max_price_change_pct": "Maximum price-change filter in percent.",
    "max_spread_pct": "Maximum bid/ask spread filter in percent of price.",
    "min_tick_volume": "Minimum tick-volume filter.",
    "rsi_below": "Filter to symbols with RSI below this threshold.",
    "rsi_above": "Filter to symbols with RSI above this threshold.",
    "price_vs_sma": "Keep symbols whose last complete close is above or below the average of sma_period bars.",
    "strategy": "Backtest strategy to run.",
    "position_mode": "Trade direction mode for generated strategy positions.",
    "status_filter": "Task status filter: pending, running, completed, failed, or cancelled.",
    "fast_period": "Fast moving-average period in bars.",
    "slow_period": "Slow moving-average period in bars.",
    "oversold": "RSI oversold threshold.",
    "overbought": "RSI overbought threshold.",
    "max_hold_bars": "Maximum bars to hold each simulated trade.",
    "proxy": "Volatility proxy source or model.",
    "json": "Return structured JSON instead of default TOON text.",
    "output_fields": "Output fields to keep, as names or dotted paths, in a list or separated by commas.",
    "currency": "Currency filter or account currency code, such as USD, EUR, or GBP.",
    "detail": "Output detail level when supported by the tool.",
}
