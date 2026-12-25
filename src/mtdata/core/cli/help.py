"""Examples of the commands, and the help for a word."""

from __future__ import annotations

import argparse
from copy import copy
from difflib import get_close_matches
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..tool_search import find_tools
from .catalog import current_cli_program_name, similar_commands
from .parsing.discovery import (
    ToolInfo,
    apply_schema_overrides,
    format_cli_literal,
    get_function_info,
)

# What stands after the command. A test runs these lines, so that each works as it is.
EXAMPLES: Dict[str, Tuple[str, ...]] = {
    "asset_performance": ("--universe forex",),
    "calendar": ("--kind economic --impact high",),
    "causal_discover_signals": ("EURUSD GBPUSD", r'--group "Forex\Majors"'),
    "cointegration_test": ("EURUSD GBPUSD",),
    "confluence_levels": ("EURUSD --min-source-families 2",),
    "correlation_matrix": ("EURUSD GBPUSD USDJPY",),
    "cross_correlation": ("EURUSD GBPUSD --max-lag 12",),
    "denoise_describe": ("kalman",),
    "equity_profile": ("AAPL",),
    "forecast_backtest_run": ("EURUSD --methods theta,holt --horizon 8 --steps 20",),
    "forecast_barrier_backtest": ("EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.2,stop_loss=0.1 --horizon 8",),
    "forecast_barrier_optimize": ("EURUSD --horizon 8 --commission-bps-per-side 0.3 --slippage-bps 0.2",),
    "forecast_barrier_prob": (
        "EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.2,stop_loss=0.1 --horizon 8",
        "EURUSD --barrier kind=single_price,level=1.1 --horizon 8",
    ),
    "forecast_generate": (
        "EURUSD --horizon 8",
        "EURUSD --method analog --params window_size=64,top_k=20",
        "EURUSD --method mlf_lightgbm --features future_covariates=hour,dow",
        "EURUSD --denoise ema --set denoise.params.span=20",
    ),
    "forecast_optimize_hints": ("EURUSD --timeframes H1 H4 --quantity volatility",),
    "forecast_train": ("EURUSD --method skt_naive",),
    "forecast_tune_genetic": ("EURUSD --methods fourier_ols",),
    "forecast_tune_optuna": (
        """EURUSD --methods fourier_ols --search-space '{"seasonality": {"min": 8, "max": 48}}'""",
    ),
    "forecast_volatility_estimate": ("EURUSD --method yang_zhang --horizon 24",),
    "indicators_describe": ("rsi",),
    "labels_triple_barrier": ("EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.1,stop_loss=0.1",),
    "market_radar": ("--symbols EURUSD,GBPUSD,XAUUSD",),
    "market_relative_strength": ("EURUSD GBPUSD USDJPY",),
    "market_status": ("--symbol EURUSD", "--venue NYSE"),
    "news": ("AAPL --limit 5",),
    "options_barrier_price": ("150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25",),
    "options_chain": ("AAPL --limit 5",),
    "options_expirations": ("AAPL",),
    "options_heston_calibrate": ("AAPL",),
    "outliers_detect": ("EURUSD --method mad", "EURUSD --method zscore --threshold 3"),
    "patterns_detect": ("BTCUSD --timeframe H1 --mode candlestick", "BTCUSD --timeframe H1 --mode fractal --lookback 300"),
    "pivot_compute_points": ("BTCUSD --timeframe D1",),
    "portfolio_risk_decompose": ("--method bootstrap_historical", "--method filtered_historical --lookback 1000"),
    "regime_detect": ("BTCUSD --timeframe H1 --method hmm", "BTCUSD --timeframe H1 --method hmm --detail full"),
    "report_generate": ("EURUSD --template minimal", "EURUSD --template basic --detail standard"),
    "screener": ("--list-filters",),
    "strategy_validate": (
        "EURUSD --strategy ema_cross",
        """EURUSD --candidates '[{"id":"cross","type":"builtin_strategy","strategy":"ema_cross"}]'""",
    ),
    "trade_close": ("--ticket 123456789", "--ticket 123456789 --volume 0.05"),
    "trade_idea_compose": (
        "EURUSD --timeframe H1 --horizon 12 --template quick",
        "EURUSD --direction long --template standard --risk-pct 0.5",
    ),
    "trade_modify": ("--ticket 123456789 --price 1.065", "--ticket 123456789 --stop-loss 1.05 --take-profit 1.15"),
    "trade_place": (
        "EURUSD --volume 0.01 --order-type BUY --stop-loss 1.00 --take-profit 2.00 --dry-run true",
        "EURUSD --volume 0.01 --order-type SELL --stop-loss 2.00 --take-profit 1.00 --dry-run true",
    ),
    "trade_risk_analyze": (
        "--symbol BTCUSD --direction long --sizing method=fixed_fraction,risk_pct=1 --entry 66317 --stop-loss 65000",
        "--symbol BTCUSD --direction long --sizing method=fixed_fraction,risk_pct=1 --entry 66317 --stop-loss 65000 "
        "--take-profit 69000",
    ),
    "trade_stress_test": ("--shocks EURUSD=-1", "--shocks EURUSD=-1,XAUUSD=-3"),
    "wait_event": (
        "--max-wait-seconds 10",
        "EURUSD --timeframe H1",
        "EURUSD --max-wait-seconds 30 --watch-for order_filled",
        "--max-wait-seconds 30 --watch-for type=price_touch_level,symbol=EURUSD,level=1.16",
    ),
}


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Leaves out the spellings of options with underscores."""

    def _format_action_invocation(self, action: argparse.Action) -> str:
        shown = copy(action)
        shown.option_strings = [option for option in action.option_strings if "_" not in option]
        return super()._format_action_invocation(shown)


def example_lines(program: str, command: str, params: Sequence[Mapping[str, Any]]) -> List[str]:
    """Command lines to copy. What nobody can know before, such as the ID of a task, stands in <angle brackets>."""
    needed = " ".join(
        "EURUSD" if param["name"] == "symbol" else f"<{param['name']}>" for param in params if param["required"]
    )
    return [f"{program} {command} {words}".rstrip() for words in EXAMPLES.get(command, (needed,))]


_IN_DETAIL = 8
_NOTES: Dict[str, Tuple[str, ...]] = {
    "forecast_generate": (
        "Async: one-shot CLI cannot keep a training worker; --async-mode is rejected there. Use an interactive shell, "
        "MCP, or the Web API for background training.",
    ),
    "forecast_train": (
        "Wait: one-shot CLI and stdin batches wait by default so the in-process worker stays alive; --wait false is "
        "rejected there. The flag only applies in interactive shell, MCP, and Web API sessions.",
    ),
    "trade_place": (
        "Safety: every order needs --stop-loss, unless you explicitly set --require-stop-loss false. --take-profit is "
        "optional.",
        "Recovery: an unprotected market fill is always closed defensively.",
        "Preview: dry_run=true is the default; set --dry-run false explicitly to send an order to MT5.",
    ),
}
_GLOBAL_OPTIONS: Dict[str, str] = {
    "precision": (
        "--precision {auto,full}: numbers in text with seven significant digits (auto) "
        "or with every digit (full). JSON always has every digit."
    ),
    "output_fields": (
        "--output-fields FIELD[,FIELD...]: return only selected output fields plus "
        "success/error, symbol/timeframe, pagination, warnings, and quote trust "
        "fields (time/quote_as_of, data_stale, usable_for_live_trading, source, "
        "freshness) when present. Use dotted paths for nested row columns, "
        "e.g. data.time,data.close."
    ),
    "json": "--json: emit machine-readable JSON instead of TOON, with every digit of every number.",
    "timeframe": (
        "--timeframe TF: default timeframe; may be supplied before the command for one-shot sessionless use."
    ),
}


def _as_name(query: str) -> str:
    return query.strip().lower().lstrip("-").replace("-", "_")


def first_line(text: Optional[str]) -> str:
    return (text or "").strip().partition("\n")[0].rstrip()


def parameters_of(tool: ToolInfo) -> Dict[str, Any]:
    """What is known of the parameters of a tool."""
    info = tool.setdefault("_cli_func_info", get_function_info(tool["func"]))
    apply_schema_overrides(tool, info)
    return info


def find_commands(functions: Mapping[str, ToolInfo], query: str) -> List[str]:
    """The command with this name, even if it is mistyped, or those that fit the words, best first."""
    name = _as_name(query)
    if name in _GLOBAL_OPTIONS:
        return []
    # With a lower cutoff, forecast_tune would lead to forecast_train.
    return get_close_matches(name, functions, n=1, cutoff=0.85) or find_tools(search=query)


def print_extended_help(functions: Mapping[str, ToolInfo], names: Sequence[str], query: str) -> None:
    """Explain the commands that were found, or the option of all commands with this name."""
    program = current_cli_program_name()
    if not names:
        if option := _GLOBAL_OPTIONS.get(_as_name(query)):
            print(f"Global options matching '{query}':\n  {option}")
        else:
            similar = similar_commands(query, functions)
            print(f"No commands match '{query}'." + (f"\nDid you mean: {', '.join(similar)}" if similar else ""))
        print(f"\nRun `{program} --help` for the full command list.")
        return
    print(f"Extended help for query: {query}\n")
    for name in names[:_IN_DETAIL]:
        info = parameters_of(functions[name])
        required = [param["name"] for param in info["params"] if param["required"]]
        optional = [_with_default(name, param) for param in info["params"] if not param["required"]]
        print(name)
        print(f"  Summary: {first_line(info['doc'])}")
        if required:
            print(f"  Required: {', '.join(required)}")
        if optional:
            print(f"  Optional: {', '.join(optional)}")
        for note in _NOTES.get(name, ()):
            print(f"  {note}")
        for place, line in enumerate(example_lines(program, name, info["params"])):
            print(f"  Example{'+' if place else ''}: {line}")
        print(f"  More: {program} {name} --help\n")
    if names[_IN_DETAIL:]:
        print(f"These fit less: {', '.join(names[_IN_DETAIL:])}")


def _with_default(command: str, param: Mapping[str, Any]) -> str:
    if (command, param["name"]) == ("forecast_train", "wait"):
        return "wait=true"
    default = format_cli_literal(param.get("default"))
    return param["name"] if default is None else f"{param['name']}={default}"
