"""Static command catalog used by the lightweight CLI entry point.

Keep this module free of imports from the tool graph.  A parity test guards the
catalog against drift from the dynamically registered MCP tools.
"""

from __future__ import annotations

import os
from difflib import SequenceMatcher, get_close_matches
from typing import Any, Collection, Sequence

from mtdata.shared.error_envelope import build_error_payload

from ...shared.feature_flags import (
    MARKET_DEPTH_FETCH_FEATURE,
    feature_enable_env,
    feature_enabled,
)
from ...shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category

HELP_WORDS = frozenset({"--help", "-h", "help", "?"})
VERSION_WORDS = frozenset({"--version", "-V"})
_GLOBAL_OPTIONS_WITH_VALUE = frozenset({"--output-fields", "--precision", "--timeframe"})

CLI_COMMAND_NAMES = (
    "asset_performance",
    "calendar",
    "causal_discover_signals",
    "cointegration_test",
    "confluence_levels",
    "correlation_matrix",
    "cross_correlation",
    "data_fetch_candles",
    "data_fetch_ticks",
    "denoise_describe",
    "denoise_list_methods",
    "equity_profile",
    "forecast_backtest_run",
    "forecast_barrier_backtest",
    "forecast_barrier_optimize",
    "forecast_barrier_prob",
    "forecast_conformal_intervals",
    "forecast_generate",
    "forecast_list_library_models",
    "forecast_list_methods",
    "forecast_models_cleanup",
    "forecast_models_delete",
    "forecast_models_list",
    "forecast_optimize_hints",
    "forecast_task_cancel",
    "forecast_task_cancel_all",
    "forecast_task_list",
    "forecast_task_status",
    "forecast_task_wait",
    "forecast_train",
    "forecast_tune_genetic",
    "forecast_tune_optuna",
    "forecast_volatility_estimate",
    "indicators_describe",
    "indicators_list",
    "labels_triple_barrier",
    "market_microstructure_analyze",
    "market_radar",
    "market_relative_strength",
    "market_scan",
    "market_snapshot",
    "market_status",
    "market_ticker",
    "market_depth_fetch",
    "news",
    "options_barrier_price",
    "options_chain",
    "options_expirations",
    "options_heston_calibrate",
    "options_provider_status",
    "outliers_detect",
    "patterns_detect",
    "pivot_compute_points",
    "portfolio_risk_decompose",
    "regime_detect",
    "report_generate",
    "screener",
    "seasonality_detect",
    "stationarity_test",
    "strategy_backtest",
    "strategy_validate",
    "support_resistance_levels",
    "symbols_describe",
    "symbols_list",
    "symbols_top_markets",
    "temporal_analyze",
    "tools_list",
    "trade_account_info",
    "trade_close",
    "trade_execution_quality",
    "trade_get_open",
    "trade_get_pending",
    "trade_history",
    "trade_idea_compose",
    "trade_journal_analyze",
    "trade_modify",
    "trade_place",
    "trade_risk_analyze",
    "trade_session_context",
    "trade_stress_test",
    "trade_var_cvar_calculate",
    "volatility_term_structure",
    "volume_profile_levels",
    "wait_event",
)

_OPTIONAL_COMMAND_FEATURE = {
    "market_depth_fetch": MARKET_DEPTH_FETCH_FEATURE,
}

MULTI_VALUE_SYMBOL_POSITIONAL_COMMANDS = frozenset(
    {
        "causal_discover_signals",
        "correlation_matrix",
        "cointegration_test",
        "cross_correlation",
        "market_radar",
        "market_relative_strength",
        "market_scan",
    }
)

# A time frame before the command, or after `shell`, sets the one of these commands. It is left out for
# forecast_models_list, where it would hide models without a word.
SESSION_TIMEFRAME_COMMANDS = frozenset(
    """
    causal_discover_signals cointegration_test confluence_levels correlation_matrix cross_correlation
    data_fetch_candles forecast_backtest_run forecast_barrier_backtest forecast_barrier_optimize forecast_barrier_prob
    forecast_conformal_intervals forecast_generate forecast_optimize_hints forecast_train forecast_tune_genetic
    forecast_tune_optuna forecast_volatility_estimate labels_triple_barrier market_radar market_relative_strength
    market_scan market_snapshot outliers_detect patterns_detect pivot_compute_points portfolio_risk_decompose
    regime_detect report_generate seasonality_detect stationarity_test strategy_backtest strategy_validate
    support_resistance_levels symbols_top_markets temporal_analyze trade_idea_compose trade_var_cvar_calculate
    volatility_term_structure volume_profile_levels wait_event
    """.split()
)


def known_command_names() -> tuple[str, ...]:
    """Return the discoverable CLI command catalog."""
    return tuple(sorted(CLI_COMMAND_NAMES))


def split_global_options(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Return the global options in front, and the rest, which starts with the command."""
    index = 0
    while index < len(argv):
        option, assigned, _value = str(argv[index]).partition("=")
        if option == "--json":
            index += 1
        elif option in _GLOBAL_OPTIONS_WITH_VALUE:
            index += 1 if assigned else 2
        else:
            break
    return list(argv[:index]), list(argv[index:])


def similar_commands(name: str, known: Collection[str] | None = None) -> list[str]:
    """Commands that are spelled nearly like this one, or that have a word in common with it."""
    wanted = name.lower().replace("-", "_")
    alike = {
        known_name: SequenceMatcher(None, known_name, wanted).ratio()
        for known_name in ({*CLI_COMMAND_NAMES, "shell"} if known is None else known)
    }
    words = [word for word in wanted.split("_") if len(word) > 2]
    # Without a common word, a likeness of 0.5 is chance: frobnicate was taken for report_generate.
    near = [
        item for item in alike
        if alike[item] >= 0.6 or any(get_close_matches(word, item.split("_"), cutoff=0.8) for word in words)
    ]
    return sorted(near, key=lambda item: (-alike[item], item))[:3]


def unknown_command_error(name: str, program: str) -> dict[str, Any]:
    similar = similar_commands(name)
    return build_error_payload(
        f"Unknown command: {name}" + (f". Did you mean: {', '.join(similar)}?" if similar else ""),
        code="cli_unknown_command",
        operation="cli",
        remediation=f"Run '{program} --help' to list commands.",
        documentation="docs/CLI.md",
    )


def display_program_name(argv0: object) -> str:
    """Return a copy-pasteable CLI program name for help and recovery text."""
    basename = os.path.basename(str(argv0 or ""))
    if basename == "__main__.py":
        return "python -m mtdata"
    return basename or "mtdata-cli"


def current_cli_program_name(argv0: object | None = None) -> str:
    """Return the program name for copy-paste remediations in this process."""
    import sys

    raw = argv0 if argv0 is not None else (sys.argv[0] if sys.argv else "")
    path_text = str(raw or "").replace("\\", "/")
    basename = os.path.basename(path_text).lower()
    if basename in {
        "mtdata",
        "mtdata.exe",
        "mtdata-cli",
        "mtdata-cli.exe",
        "cli.py",
    }:
        return display_program_name(raw)
    if basename == "__main__.py":
        parent = os.path.basename(os.path.dirname(path_text)).lower()
        if parent == "mtdata":
            return "python -m mtdata"
    return "mtdata-cli"


def format_root_help(program: str) -> str:
    """Render root help without importing any tool implementation modules."""
    names = known_command_names()
    grouped_names: set[str] = set()
    lines = [
        f"usage: {program} [-h] [-V] [--json] [--output-fields FIELD[,FIELD...]]",
        "                  [--precision MODE]",
        "                  [--timeframe TIMEFRAME] <command> ...",
        "",
        "MetaTrader 5 research, forecasting, and trading CLI. One-shot commands",
        "load only their tool family; use shell for repeated commands in one warm",
        "process. TOON is the default output format; pass --json for JSON.",
        "",
        "Catalog categories (the same IDs are accepted by tools_list):",
        "  shell  Run interactive commands or a stdin batch in one warm process",
    ]
    for category in TOOL_CATEGORY_IDS:
        rows = [name for name in names if tool_catalog_category(name) == category]
        if not rows:
            continue
        grouped_names.update(rows)
        lines.extend(
            (
                "",
                f"  {category.upper()} [tools_list --category {category}]:",
                f"    {' '.join(rows)}",
            )
        )
    remaining = [name for name in names if name not in grouped_names]
    if remaining:
        lines.extend(("", "  OTHER:", f"    {' '.join(remaining)}"))
    lines.extend(
        (
            "",
            "  market_status scope: bare command = major-equity exchange calendar;",
            "                       pass a broker symbol for MT5 tradability.",
        )
    )
    lines.extend(
        (
            "",
            "Global options:",
            "  -h, --help              Show this help and exit",
            "  -V, --version           Show installed mtdata version and exit",
            "  --json                  Output structured JSON instead of TOON",
            "  --output-fields FIELD,...  Select output fields; nested columns",
            "                          use dotted paths such as data.close.",
            "                          Quote trust fields stay with price",
            "                          projections.",
            "  --precision MODE        Numbers in text: auto (seven digits) or full",
            "  --timeframe TIMEFRAME   Default MT5 timeframe for commands with a",
            "                          timeframe parameter; command-level",
            "                          --timeframe overrides it.",
            "                          For confluence_levels, it defaults",
            "                          --pivot-timeframe instead.",
            "                          For forecast_optimize_hints, it sets a",
            "                          single-item --timeframes search.",
            "",
            "Exit codes: 0 ok; 1 it failed; 2 the command is wrong.",
            "See docs/CLI.md#exit-codes.",
            "",
            f"Run '{program} <command> --help' for command arguments.",
            f"Run '{program} help <words>' to find commands, such as help cancel order.",
            "Kebab-case command spellings are also accepted.",
        )
    )
    disabled = [
        f"{command} (set {feature_enable_env(feature)}=1)"
        for command, feature in _OPTIONAL_COMMAND_FEATURE.items()
        if not feature_enabled(feature)
    ]
    if disabled:
        lines.extend(("", "  DISABLED FEATURES:", f"    {'; '.join(disabled)}"))
    return "\n".join(lines)
