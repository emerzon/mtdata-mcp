"""Canonical tool-category identifiers shared by discovery surfaces."""

from __future__ import annotations

_TOOLS_BY_CATEGORY = {
    "data": ("data_fetch_candles", "data_fetch_ticks", "wait_event"),
    "symbols": ("symbols_describe", "symbols_list", "symbols_top_markets"),
    "market": (
        "asset_performance", "market_depth_fetch", "market_microstructure_analyze", "market_radar",
        "market_relative_strength", "market_scan", "market_snapshot", "market_status", "market_ticker",
    ),
    "news": ("calendar", "news"),
    "forecast": (
        "forecast_backtest_run", "forecast_barrier_backtest", "forecast_barrier_optimize", "forecast_barrier_prob",
        "forecast_conformal_intervals", "forecast_generate", "forecast_list_library_models", "forecast_list_methods",
        "forecast_models_cleanup", "forecast_models_delete", "forecast_models_list", "forecast_optimize_hints",
        "forecast_task_cancel", "forecast_task_cancel_all", "forecast_task_list", "forecast_task_status",
        "forecast_task_wait", "forecast_train", "forecast_tune_genetic", "forecast_tune_optuna",
        "forecast_volatility_estimate", "strategy_backtest", "strategy_validate",
    ),
    "analysis": (
        "confluence_levels", "pivot_compute_points", "support_resistance_levels", "temporal_analyze",
        "volume_profile_levels",
    ),
    "methods": ("denoise_describe", "denoise_list_methods", "indicators_describe", "indicators_list"),
    "pattern_regime": ("patterns_detect", "regime_detect"),
    "research": (
        "causal_discover_signals", "cointegration_test", "correlation_matrix", "cross_correlation", "equity_profile",
        "labels_triple_barrier", "outliers_detect", "screener", "seasonality_detect", "stationarity_test",
        "tools_list", "volatility_term_structure",
    ),
    "report": ("report_generate",),
    "options": (
        "options_barrier_price", "options_chain", "options_expirations", "options_heston_calibrate",
        "options_provider_status",
    ),
    "trading": (
        "portfolio_risk_decompose", "trade_account_info", "trade_close", "trade_execution_quality", "trade_get_open",
        "trade_get_pending", "trade_history", "trade_idea_compose", "trade_journal_analyze", "trade_modify",
        "trade_place", "trade_risk_analyze", "trade_session_context", "trade_stress_test", "trade_var_cvar_calculate",
    ),
}
TOOL_CATEGORY_IDS = tuple(_TOOLS_BY_CATEGORY)
TOOL_CATEGORIES = {name: category for category, names in _TOOLS_BY_CATEGORY.items() for name in names}


def tool_catalog_category(name: str) -> str:
    """Return the category of a tool. One that is not listed, from a plugin for example, counts as research."""
    return TOOL_CATEGORIES.get(name, "research")
