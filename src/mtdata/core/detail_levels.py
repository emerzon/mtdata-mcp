"""What each level of ``detail`` changes, for the published schemas and the help pages.

compact is the default of all tools. A level that would change nothing is not listed here, and means compact.
"""

from __future__ import annotations

from typing import Any, Dict

_NUMBERS_BEHIND = {"full": "adds the numbers behind each result"}
_EVERY_COLUMN = {"full": "adds prices, quote and their age to each row"}
_TRIED_SETTINGS = {"full": "adds all settings that were tried"}
_JOB = {"full": "adds what is stored about the model, and the queue"}
_FORECAST = {
    "standard": "adds how the forecast was made",
    "summary": "has only its first and last bar",
    "full": "adds all technical details",
}

DETAIL_LEVELS: Dict[str, Dict[str, str]] = {
    "asset_performance": {"full": "adds columns, such as the change since the start of the month"},
    "calendar": {"full": "adds the figures as the provider writes them"},
    "causal_discover_signals": _NUMBERS_BEHIND,
    "cointegration_test": _NUMBERS_BEHIND,
    "confluence_levels": {"standard": "lists the levels of each zone", "full": "adds all levels that were compared"},
    "correlation_matrix": _NUMBERS_BEHIND,
    "cross_correlation": _NUMBERS_BEHIND,
    "data_fetch_candles": {
        "summary": "has statistics and the last candle instead of rows",
        "full": "adds gaps, and how times and volumes are counted",
    },
    "data_fetch_ticks": {
        "standard": "adds flags, gaps and statistics",
        "summary": "has the statistics without rows",
        "full": "adds how often bid and ask changed",
    },
    "denoise_list_methods": {"standard": "adds the parameters", "full": "explains them"},
    "equity_profile": {"full": "adds the whole description and links to filings"},
    "forecast_backtest_run": {"full": "adds every single test"},
    "forecast_barrier_backtest": {"full": "adds every past forecast"},
    "forecast_barrier_optimize": {
        "standard": "adds the best pairs, times, and odds without a trend",
        "full": "adds the bars and limits behind them",
    },
    "forecast_barrier_prob": {
        "standard": "adds the quote, times, and odds without a trend",
        "full": "adds the odds for each bar",
    },
    "forecast_conformal_intervals": _FORECAST,
    "forecast_generate": _FORECAST,
    "forecast_list_library_models": {
        "standard": "adds the packages that a model needs", "full": "adds descriptions and parameters",
    },
    "forecast_list_methods": {"standard": "adds descriptions", "full": "adds the parameters"},
    "forecast_models_cleanup": {"full": "adds age and size"},
    "forecast_models_list": {"standard": "adds method, age and history", "full": "adds all that is stored about a model"},
    "forecast_optimize_hints": _TRIED_SETTINGS,
    "forecast_task_list": _JOB,
    "forecast_task_status": _JOB,
    "forecast_task_wait": _JOB,
    "forecast_tune_genetic": _TRIED_SETTINGS,
    "forecast_tune_optuna": _TRIED_SETTINGS,
    "forecast_volatility_estimate": {"standard": "adds other units and the window", "full": "adds settings and evidence"},
    "indicators_describe": {"standard": "explains the parameters", "full": "adds the documentation"},
    "indicators_list": {"standard": "adds descriptions and parameters", "full": "adds defaults and limits"},
    "labels_triple_barrier": {
        "standard": "lists 50 labels instead of 10", "summary": "lists none", "full": "lists 200",
    },
    "market_microstructure_analyze": {
        "standard": "adds percentiles and the minutes with the widest spreads", "full": "adds a row for each bucket",
    },
    "market_radar": _EVERY_COLUMN,
    "market_relative_strength": {
        "standard": "adds averages, volume and volatility",
        "summary": "has only names and scores",
        "full": "adds the state of the quotes",
    },
    "market_scan": _EVERY_COLUMN,
    "market_snapshot": {"standard": "has the whole sections instead of a digest", "full": "adds all fields of their tools"},
    "market_status": {"full": "adds how the status was found, trading hours and coming holidays"},
    "market_ticker": {"full": "adds pips, the cost of the spread per lot, and the contract size"},
    "news": {"full": "adds scores and what each source sent"},
    "options_barrier_price": {"full": "adds the assumptions"},
    "options_chain": {"full": "lists up to 200 contracts with their terms and the age of each quote"},
    "options_expirations": {"full": "lists all dates"},
    "options_heston_calibrate": {"full": "adds the fitted contracts"},
    "options_provider_status": {"full": "names the tools that need a provider"},
    "outliers_detect": {"full": "adds the prices of each bar and all its scores"},
    "patterns_detect": {"summary": "only counts the patterns", "full": "lists all of them with their turning points"},
    "pivot_compute_points": {"standard": "compares all methods in one table", "full": "adds the levels of each method"},
    "portfolio_risk_decompose": {"full": "adds correlations, settings and what was left out"},
    "regime_detect": {"full": "adds what is known about each state, all earlier regimes and the settings"},
    "report_generate": {
        "standard": "adds the sections", "summary": "adds a digest of them", "full": "adds how they were made",
    },
    "screener": {"full": "adds company, sector, industry and country, or all values of the filters"},
    "seasonality_detect": {"full": "adds the window and the method"},
    "stationarity_test": {"full": "adds critical values and what each test means"},
    "strategy_backtest": {"full": "adds the trades, the equity curve and more figures"},
    "strategy_validate": {"full": "adds the results of each fold"},
    "support_resistance_levels": {"standard": "adds when a level was first touched", "full": "adds Fibonacci levels"},
    "symbols_describe": {
        "summary": "leaves out contract size and volumes", "full": "adds trading modes, swaps and margins",
    },
    "symbols_list": {
        "standard": "adds where the base currency comes from",
        "summary": "has counts and examples instead of rows",
        "full": "adds which spreads float",
    },
    "symbols_top_markets": _EVERY_COLUMN,
    "temporal_analyze": {
        "standard": "adds medians, p-values and all bars together",
        "summary": "has the findings without the table",
        "full": "adds how the data were read",
    },
    "tools_list": {"standard": "adds parameters and categories", "full": "adds the schemas, at most five tools at a time"},
    "trade_account_info": {"full": "adds login, server, and every check behind execution_ready"},
    "trade_close": {"full": "adds what was sent and what the broker replied"},
    "trade_execution_quality": {
        "standard": "adds tables by symbol, side and hour", "full": "adds every fill and explains the figures",
    },
    "trade_get_open": {"full": "adds contract size, value and quote of each position"},
    "trade_get_pending": {"full": "adds how the times were read"},
    "trade_history": {"summary": "adds up the period without rows", "full": "adds the raw fields of MetaTrader"},
    "trade_idea_compose": {"full": "adds the parts of the costs, the whole forecast, the quote and the preview"},
    "trade_journal_analyze": {
        "standard": "adds a table by symbol",
        "summary": "adds that and one by side",
        "full": "adds reasons of closing, the best and worst positions, and the deals",
    },
    "trade_modify": {"full": "adds what was sent and what the broker replied"},
    "trade_place": {
        "standard": "adds the quote, the account and the limits behind a preview",
        "full": "adds how a live order was sent and checked",
    },
    "trade_risk_analyze": {
        "standard": "adds the steps of the calculation", "full": "adds how fresh the quotes are",
    },
    "trade_session_context": {"full": "adds all fields of account, quote, positions and orders"},
    "trade_stress_test": {"full": "adds how each position was valued"},
    "trade_var_cvar_calculate": {
        "standard": "adds positions, settings and the worst days", "full": "adds how fresh the prices are",
    },
    "volatility_term_structure": {"full": "adds sample sizes and how the figures are scaled"},
    "volume_profile_levels": {"standard": "adds up to 50 price buckets", "full": "adds all buckets"},
    "wait_event": {"full": "adds what was asked and every event of the last look"},
}


def meant_detail(tool: str, detail: str) -> str:
    """The level that a tool answers with: the asked one, or compact if it would change nothing."""
    return detail if detail in DETAIL_LEVELS.get(tool, (detail,)) else "compact"


def publish_detail_levels(tool: str, schema: Dict[str, Any]) -> None:
    """Offer the levels that change something, and say what each of them does."""
    levels = DETAIL_LEVELS.get(tool)
    if levels and "detail" in schema.get("properties", {}):
        schema["properties"]["detail"] = {
            "type": "string", "enum": ["compact", *levels], "default": "compact",
            "description": " ".join(f"{level} {change}." for level, change in levels.items()),
        }
