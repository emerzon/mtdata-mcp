"""Find tools by category, or with a question in plain words."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Mapping

from ..shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category
from ._mcp_tools import get_tool_functions
from .schema_attach import get_public_tool_schema

# Words that say nothing about a tool, although some texts have them.
_SKIPPED = frozenset(
    "a am an and are at be between by can did do does for from has have how i if in is it me my of on or should that the "
    "there this to was what where which who will with would".split()
)
# What traders say if they mean a tool, and its own texts do not. Only the search reads these words.
_ALSO_SAID = {
    "asset_performance": "commodities metals oil currencies crypto futures performance this week month year",
    "calendar": "events releases fed fomc ecb nfp cpi inflation rate decision central bank meeting",
    "causal_discover_signals": "causes drives influences granger leading indicator",
    "cointegration_test": "pairs trading statistical arbitrage",
    "confluence_levels": "strong levels cluster",
    "correlation_matrix": "correlated diversify hedge move together",
    "cross_correlation": "leads lags follows lead lag",
    "data_fetch_candles": "chart bars ohlc history past prices value of rsi macd ema atr",
    "data_fetch_ticks": "tape time and sales every quote",
    "denoise_list_methods": "smooth smoothing noise filter",
    "equity_profile": "fundamentals company stock share pe ratio valuation analyst insider",
    "forecast_backtest_run": "best forecasting method accuracy accurate track record",
    "forecast_barrier_optimize": "best optimal stop and target distance",
    "forecast_barrier_prob": "odds chance probability of target before stop",
    "forecast_conformal_intervals": "sure confidence reliable range",
    "forecast_generate": "predict prediction outlook price go up or down tomorrow",
    "forecast_list_methods": "which methods exist available",
    "forecast_train": "machine learning",
    "forecast_tune_optuna": "optimize settings hyperparameters",
    "forecast_volatility_estimate": "far price move expected move usual average daily range adr vola",
    "indicators_describe": "explain formula meaning",
    "indicators_list": "rsi macd ema sma bollinger atr stochastic",
    "labels_triple_barrier": "outcome of past entries",
    "market_depth_fetch": "order book level 2 dom",
    "market_microstructure_analyze": "liquidity order flow thin",
    "market_radar": "watchlist",
    "market_relative_strength": "strongest weakest currency strength",
    "market_scan": "find overbought oversold stocks symbols screen filter gap breakout tightest spread",
    "market_snapshot": "overview at a glance",
    "market_status": "opening hours open right now holiday closed weekend",
    "market_ticker": "read current price now live quote bid ask spread cost",
    "news": "headlines stories",
    "options_barrier_price": "knock in knock out",
    "options_chain": "calls puts strikes implied volatility greeks premium",
    "options_expirations": "expiry dates",
    "options_heston_calibrate": "smile skew surface",
    "outliers_detect": "unusual abnormal strange anomalies spikes flash crash stand out",
    "patterns_detect": "double top head and shoulders triangle flag wedge engulfing doji elliott wave harmonic",
    "portfolio_risk_decompose": "diversification add another trade portfolio contribution",
    "regime_detect": "trend trending ranging sideways calm volatile choppy",
    "report_generate": "full analysis everything",
    "screener": "find stocks shares dividend growth value cap",
    "seasonality_detect": "cycle repeat repeats",
    "stationarity_test": "mean reverting reversion random walk",
    "strategy_backtest": "test trading rule moving average crossover rsi on past prices",
    "strategy_validate": "luck chance overfitting edge out of sample beat",
    "support_resistance_levels": "key levels price turned",
    "symbols_describe": "contract size pip value tick swap specification",
    "symbols_list": "find market instrument pair ticker",
    "symbols_top_markets": "movers gainers losers biggest move most active today",
    "temporal_analyze": "when market moves best hour of day weekday month session busy busiest",
    "trade_account_info": "balance equity free margin leverage",
    "trade_close": "exit flatten cancel liquidate get out",
    "trade_execution_quality": "slippage fills commission broker",
    "trade_get_open": "positions holding exposure floating profit",
    "trade_get_pending": "waiting working limit stop orders",
    "trade_history": "past closed trades fills deals statement",
    "trade_idea_compose": "setup plan entry",
    "trade_journal_analyze": "results performance of trades win rate expectancy statistics week month",
    "trade_modify": "move trail trailing tighten stop stoploss sl tp break even breakeven",
    "trade_place": "buy sell open enter go long short",
    "trade_risk_analyze": "lot lots position size sizing much risk risking big",
    "trade_session_context": "pre trade check before trade ready",
    "trade_stress_test": "crash crashes shock scenario market falls drops jumps",
    "trade_var_cvar_calculate": "value at risk much lose worst day",
    "volatility_term_structure": "livelier calmer quieter quiet than usual",
    "volume_profile_levels": "point of control value area poc",
    "wait_event": "alert notify tell price reaches hits level order fills",
}


def find_tools(*, category: str = "", search: str = "") -> list[str]:
    """Return the names of the tools in a category, or of all, and with a question only those that fit, best first."""
    tools = get_tool_functions()
    names = sorted(tools, key=lambda name: (TOOL_CATEGORY_IDS.index(tool_catalog_category(name)), name))
    if search.strip():
        names = _ranked(search, {name: tools[name] for name in names})
    return [name for name in names if category in ("", tool_catalog_category(name))]


def _ranked(question: str, tools: Mapping[str, Callable[..., Any]]) -> list[str]:
    """Rank tools by the words that they share with a question. Those of the name count most, then the first line."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if (name := question.strip().lower()) in tools:
        return [name]
    # Without norm, a long description does not count against a tool.
    vectorizer = TfidfVectorizer(tokenizer=_words, token_pattern=None, lowercase=False, sublinear_tf=True, norm=None)
    texts = vectorizer.fit_transform([_text_about(name, tool) for name, tool in tools.items()])
    known = vectorizer.vocabulary_
    # Half a word, such as "vola", stands for all that begin with it.
    asked = " ".join(
        word if word in known else " ".join(other for other in known if other.startswith(word))
        for word in _words(question)
    )
    fit = dict(zip(tools, (texts @ vectorizer.transform([asked]).T).toarray().ravel()))
    return sorted((name for name in tools if fit[name] > 0), key=lambda name: -fit[name])


def _words(text: str) -> list[str]:
    """Split a text into words without plural endings: candles and candle, or strategies and strategy, are the same."""
    words = (word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in _SKIPPED)
    # The s of loss and cross stays, because the words of a question are split twice.
    return [re.sub(r"ies$", "y", word) if word.endswith("ies") else re.sub(r"(?<=[a-z]{2}[a-rt-z])s$", "", word) for word in words]


def _text_about(name: str, tool: Callable[..., Any]) -> str:
    docstring = inspect.getdoc(inspect.unwrap(tool)) or ""
    parameters = [
        f"{parameter.replace('_', ' ')} {schema.get('description', '')}"
        for parameter, schema in get_public_tool_schema(name).get("properties", {}).items()
        if parameter not in ("json", "output_fields")
    ]
    title, also_said = name.replace("_", " "), _ALSO_SAID.get(name, "")
    return " ".join([*[title] * 8, *[docstring.partition("\n")[0], also_said] * 4, docstring, *parameters])
