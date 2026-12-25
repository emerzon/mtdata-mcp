"""Exit status 2 says that the command is wrong, 1 that something else failed. The error code decides."""

from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

import pytest

from mtdata.core.cli.api import _result_exit_status
from mtdata.shared.error_envelope import is_wrong_request
from tests.core._terminal import Result, Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()

SOURCE = Path(__file__).resolve().parents[3] / "src" / "mtdata"
CODE_NAMES = {"code", "error_code", "default_code", "fallback_code"}
WRONG_REQUESTS = """
    ambiguous_local_time asset_performance_symbol_mismatch asset_performance_universe_mismatch barrier_invalid
    barrier_parameters_missing calendar_invalid_view candidate_limit_exceeded candidate_universe_too_large
    cli_background_process_required cli_invalid_arguments cli_invalid_output_format cli_missing_required
    cli_unknown_command close_scope_required confirmation_required conflicting_lookback conflicting_protection_fields
    conflicting_time_controls contradictory_filters data_fetch_candles_invalid_cursor data_fetch_candles_invalid_date
    data_fetch_candles_unsupported_date_range data_fetch_ticks_invalid_cursor data_fetch_ticks_invalid_date
    data_fetch_ticks_invalid_date_range denoise_close_required denoise_column_not_found denoise_invalid
    denoise_invalid_causality denoise_invalid_configuration denoise_invalid_limit denoise_invalid_offset
    denoise_method_unknown denoise_non_causal_requires_opt_in diagnostic_unsupported_date_range
    direction_inference_ambiguous direction_unable_to_infer duplicate_method empty_symbol_selector
    equity_profile_invalid_section equity_profile_invalid_sections expiration_not_allowed
    feature_consumption_unverified finviz_crypto_unsupported_quote finviz_earnings_invalid_period
    finviz_filters_list_filter_not_found finviz_forex_invalid_symbol finviz_fundamentals_fields_invalid
    finviz_invalid_parameter finviz_screen_filters_invalid finviz_symbol_required finviz_unsupported_symbol
    forecast_as_of_in_future forecast_model_confirmation_mismatch forecast_model_confirmation_required
    forecast_model_incompatible forecast_range_in_future forecast_task_cancel_all_invalid_status
    forecast_task_list_invalid_since forecast_training_unsupported future_as_of future_date_range
    har_rv_intraday_timeframe_required har_rv_lookback_unsupported har_rv_timeframe_too_long history_request_too_large
    incompatible_barrier_for_state_reversal incompatible_parameters indicator_not_found invalid_annualization
    invalid_calendar invalid_category invalid_ci_alpha invalid_close_target_options invalid_configuration invalid_date
    invalid_date_range invalid_datetime invalid_denoise_parameter invalid_detail invalid_direction
    invalid_ensemble_methods invalid_ensemble_voting invalid_expiration invalid_forecast_configuration
    invalid_forecast_model invalid_forecast_window invalid_indicator_parameter invalid_indicator_parameters
    invalid_input invalid_kelly_inputs invalid_limit invalid_market_status_scope invalid_method
    invalid_offset invalid_ohlcv_selector invalid_parameter invalid_pending_expiration invalid_pending_price
    invalid_price invalid_proposed_trade_volume invalid_request invalid_search_space invalid_sizing_method
    invalid_sl_for_direction invalid_stop_limit_price invalid_stop_loss invalid_stops invalid_symbol
    invalid_take_profit invalid_target invalid_ticket invalid_timeframe invalid_tp_for_direction
    invalid_trade_candidate invalid_transform invalid_trend invalid_valuation_date invalid_venue
    invalid_volatility_method invalid_volatility_proxy invalid_volume market_snapshot_invalid_horizon
    market_ticker_invalid_price_field missing_forecast_parameter missing_stop_loss news_symbol_required
    no_modification_fields noncausal_denoise_blocked nonexistent_local_time options_provider_invalid
    options_unsupported_symbol parameter_dependency_missing position_sizing_inputs_missing price_not_allowed
    protection_clear_requires_flag report_end_in_future report_execution_gate_invalid_threshold
    report_sections_not_found research_capability_unsupported selection_unsupported_for_end_only
    stop_limit_price_not_allowed stop_loss_too_far symbol_required too_many_symbols trade_history_invalid_cursor
    trade_idea_as_of_in_future trade_idea_invalid_as_of trade_query_invalid_cursor unknown_config_key
    unknown_feature_column unsupported_detector unsupported_method
    unsupported_metric unsupported_quantity_method unsupported_volatility_method volatility_season_too_long
    wait_event_invalid_request wait_event_invalid_watch_spec
""".split()


def _texts(node: ast.expr) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _texts(node.body) + _texts(node.orelse)
    return [text for value in node.values for text in _texts(value)] if isinstance(node, ast.BoolOp) else []


def _places_of_codes(trees: list[ast.AST]) -> dict[str, int]:
    """Functions and classes that take an error code, and at which place."""
    places = {}
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, ast.FunctionDef):
            names = [argument.arg for argument in node.args.args if argument.arg not in ("self", "cls")]
        elif isinstance(node, ast.ClassDef):
            names = [field.target.id for field in node.body if isinstance(field, ast.AnnAssign)]
        else:
            continue
        for name in CODE_NAMES & set(names):
            places[node.name] = names.index(name)
    return places


def _codes(trees: list[ast.AST]) -> set[str]:
    """Texts that are passed or assigned as an error code."""
    places, values = _places_of_codes(trees), []
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, ast.keyword) and node.arg in CODE_NAMES:
            values.append(node.value)
        elif isinstance(node, ast.Call):
            place = places.get(ast.unparse(node.func).rpartition(".")[2])
            values += node.args[place:place + 1] if place is not None else []
        elif isinstance(node, ast.Dict):
            values += [value for key, value in zip(node.keys, node.values) if ast.unparse(key or value) == "'error_code'"]
        elif isinstance(node, ast.Assign):
            names = {re.split(r"\W+", ast.unparse(target).rstrip("]'"))[-1] for target in node.targets}
            values += [node.value] if names & CODE_NAMES else []
    return {text for value in values for text in _texts(value) if re.fullmatch(r"[a-z][a-z0-9_]+", text)}


def test_every_code_that_blames_the_request_does_so_on_purpose() -> None:
    """A new code with such a word fails here. Add it to this list, or to _NOT_THE_REQUEST if other things are wrong."""
    # No command answers with the codes of the servers and of the check of tool schemas.
    elsewhere = ("web_api", "_mcp", "schema_evaluation")
    paths = [path for path in SOURCE.rglob("*.py") if not path.name.startswith(elsewhere)]
    codes = _codes([ast.parse(path.read_text(encoding="utf-8")) for path in paths])

    assert {code for code in codes if is_wrong_request(code)} == set(WRONG_REQUESTS)


@pytest.fixture
def terminal(monkeypatch) -> Terminal:
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize("command", [
    "data_fetch_candles XRPUSD --cursor nonsense",
    "data_fetch_candles XRPUSD --indicators foo(3)",
    "data_fetch_candles XRPUSD --ohlcv x",
    "data_fetch_candles XRPUSD --start nonsense",
    "denoise_describe nonsense",
    "forecast_backtest_run XRPUSD --dimred pca",
    "forecast_backtest_run XRPUSD --methods nonsense",
    "forecast_barrier_optimize XRPUSD --preset nonsense",
    "forecast_barrier_prob XRPUSD --barrier unit=pct,take_profit=1,stop_loss=1 --as-of nonsense",
    "forecast_generate XRPUSD --as-of nonsense",
    "forecast_generate XRPUSD --features future_covariates=hour",
    "forecast_generate XRPUSD --horizon 999",
    "forecast_generate XRPUSD --method nonsense",
    "forecast_generate XRPUSD --method theta --params foo=1",
    "forecast_generate XRPUSD --model-id nonsense",
    "forecast_volatility_estimate XRPUSD --timeframe M5 --method har_rv --params rv_timeframe=H1",
    "labels_triple_barrier XRPUSD --barrier unit=pct,take_profit=1,stop_loss=1 --as-of nonsense",
    "labels_triple_barrier XRPUSD --barrier unit=pct,take_profit=1,stop_loss=1 --denoise nonsense",
    "market_snapshot XRPUSD --sections nonsense",
    "market_status --venue nonsense",
    "outliers_detect XRPUSD --as-of nonsense",
    "patterns_detect XRPUSD --config foo=1",
    "patterns_detect XRPUSD --mode fractal --robust-only true",
    "regime_detect XRPUSD --method hmm --params n_states=1",
    "regime_detect XRPUSD --params foo",
    "report_generate XRPUSD --include-sections nonsense",
    "stationarity_test XRPUSD --tests nonsense",
    "strategy_validate XRPUSD --strategy ema_cross --start nonsense",
    "symbols_list --category nonsense",
    "trade_close",
    "trade_close --symbol XRPUSD --volume 0.01",
    "trade_history --cursor nonsense",
    "trade_history --start 2026-12-01 --minutes-back 60",
    "trade_journal_analyze --start nonsense",
    "trade_modify --ticket 70001",
    "trade_place XRPUSD --volume 0.1 --order-type BUY",
    "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --expiration 2030-01-01",
    "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --price 1.05",
    "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.2",
    "volatility_term_structure XRPUSD --horizons nonsense",
    "wait_event --timeframe H1 --max-wait-seconds 1",
])
def test_a_wrong_command_leaves_with_status_two(terminal, command) -> None:
    ended = run(*shlex.split(command), "--json")

    assert (ended.status, terminal.sent) == (2, []), ended.answer


@pytest.mark.parametrize("command", [
    "data_fetch_candles NOPE",
    "forecast_generate NOPE",
    "forecast_models_delete --model-id a/b/c",
    "forecast_task_status --task-id nope",
    "market_radar --symbols NOPE",
    "market_ticker NOPE",
    "trade_close --ticket 1",
    "trade_place NOPE --volume 0.1 --order-type BUY",
    "wait_event XRPUSD --max-wait-seconds 0 --watch-for order_filled",
])
def test_what_depends_on_broker_market_or_store_leaves_with_status_one(terminal, command) -> None:
    ended = run(*shlex.split(command), "--json")

    assert ended.status == 1, ended.answer


@pytest.mark.parametrize("comment", ["Invalid volume", "Unsupported filling mode"])
@pytest.mark.parametrize("command", [
    "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --take-profit 1.2",
    "trade_place XRPUSD --volume 0.1 --order-type BUY_LIMIT --price 1.05 --stop-loss 1.0 --take-profit 1.2",
    "trade_modify --ticket 70002 --stop-loss 70000",
    "trade_close --ticket 70001",
    "trade_close --ticket 71001 --target pending",
    "trade_close --symbol XRPUSD --confirm-close-all true",
])
def test_a_refusal_by_the_broker_leaves_with_status_one(monkeypatch, terminal, command, comment) -> None:
    def refuse(request) -> Result:
        return Result(10014, 0, 0, 0.0, 0.0, 1.0, 1.1, comment, 77, 0, request)

    monkeypatch.setattr(terminal, "reply", refuse)

    ended = run(*shlex.split(command), "--dry-run", "false", "--json")

    assert terminal.sent
    assert (ended.status, ended.answer["success"]) == (1, False)


def test_a_price_with_a_comma_is_answered_with_one_that_works(terminal) -> None:
    ended = run(*shlex.split("trade_place XRPUSD --volume 1 --order-type BUY --stop-loss 0,0533 --json"))
    assert ended.status == 2 and not terminal.sent
    assert ended.answer["error"].endswith(": must be a price such as 1.085, with a point, not '0,0533'")


@pytest.mark.parametrize(("answer", "status"), [
    ({"success": True}, 0),
    ({"error": "Wrong stop.", "error_code": "invalid_stop_loss"}, 2),
    ({"error": "Wrong stop.", "error_code": "invalid_stops", "order_sent": True}, 1),
    ({"error": "No margin.", "error_code": "margin_insufficient", "preview_ok": False}, 1),
    ("error: something", 1),
])
def test_a_request_that_reached_the_broker_was_no_wrong_command(answer, status) -> None:
    assert _result_exit_status(answer) == status
