from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from mtdata.bootstrap.settings import trade_guardrails_config
from mtdata.core.trading.requests import TradePlaceRequest
from mtdata.core.trading.safety import (
    _estimate_order_risk_currency,
    _projected_exposure_lots,
    evaluate_trade_guardrails,
    pending_order_risk_increased,
    preview_trade_guardrails,
)
from mtdata.core.trading.use_cases import run_trade_place
from mtdata.shared.trade_limits import TradeLimits


def test_preview_trade_guardrails_reports_dynamic_checks(limits):
    limits(MAX_RISK_PCT_OF_EQUITY="1.0")

    preview = preview_trade_guardrails(
        trade_guardrails_config,
        symbol="EURUSD",
        volume=0.1,
        stop_loss=1.09,
        deviation=10,
        side="BUY",
    )

    assert preview["enabled"] is True
    assert preview["blocked"] is False
    assert "wallet_risk" in preview["checks_not_performed"]


def test_preview_trade_guardrails_evaluates_account_exposure():
    config = TradeLimits(max_total_exposure_lots=1.5)

    preview = preview_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=1.0,
        side="BUY",
        existing_positions=[
            SimpleNamespace(symbol="EURUSD", type=0, volume=1.0)
        ],
        account_info=SimpleNamespace(is_demo=False, margin_mode=2),
    )

    assert preview["blocked"] is True
    assert preview["rule"] == "account_risk"
    assert "account_risk" not in preview["checks_not_performed"]


def test_preview_trade_guardrails_includes_pending_exposure():
    preview = preview_trade_guardrails(
        TradeLimits(max_total_exposure_lots=1.5),
        symbol="EURUSD",
        volume=0.6,
        side="BUY",
        existing_positions=[],
        existing_pending_orders=[
            SimpleNamespace(symbol="EURUSD", type=2, volume_current=1.0)
        ],
        account_info=SimpleNamespace(is_demo=False),
    )

    assert preview["blocked"] is True
    assert preview["guardrail_context"]["projected_exposure_lots"] == 1.6


def test_wrong_side_pending_stop_is_classified_as_risk_increasing():
    symbol_info = SimpleNamespace(
        trade_tick_size=0.0001,
        trade_tick_value=10.0,
        trade_tick_value_loss=10.0,
    )

    assert pending_order_risk_increased(
        symbol_info=symbol_info,
        side="BUY",
        volume=1.0,
        existing_entry_price=1.0800,
        existing_stop_loss=1.0780,
        candidate_entry_price=1.0800,
        candidate_stop_loss=1.0810,
    ) is True

    assert pending_order_risk_increased(
        symbol_info=symbol_info,
        side="BUY",
        volume=1.0,
        existing_entry_price=1.0800,
        existing_stop_loss=1.0810,
        candidate_entry_price=1.0800,
        candidate_stop_loss=1.0850,
    ) is True


def test_preview_trade_guardrails_projects_demo_request_for_live_account():
    config = TradeLimits(guardrails_ignore_on_demo=True, blocked_symbols=["BTCUSD"])

    preview = preview_trade_guardrails(
        config,
        symbol="BTCUSD",
        volume=0.1,
        stop_loss=1.09,
        deviation=10,
        side="BUY",
        account_info=SimpleNamespace(trade_mode="demo"),
    )

    assert preview["enabled"] is False
    assert preview["blocked"] is False
    assert preview["ignored_for_demo"] is True
    assert preview["would_block_live"] is True
    assert preview["live_projection"]["blocked"] is True
    assert preview["live_projection"]["rule"] == "symbol_policy"
    assert preview["live_projection"]["violations"] == [
        "MTDATA_TRADE_BLOCKED_SYMBOLS has BTCUSD, so mtdata takes no new risk in it."
    ]

    allowed_preview = preview_trade_guardrails(
        TradeLimits(guardrails_ignore_on_demo=True, max_volume_by_symbol={"BTCUSD": 0.1}),
        symbol="BTCUSD",
        volume=0.1,
        side="BUY",
        account_info=SimpleNamespace(trade_mode="demo"),
    )

    assert allowed_preview["ignored_for_demo"] is True
    assert allowed_preview["would_block_live"] is False
    assert allowed_preview["live_projection"]["blocked"] is False


def test_preview_trade_guardrails_surfaces_allowlist_context():
    config = TradeLimits(max_volume_by_symbol={"EURUSD": 0.5, "GBPUSD": 0.25})

    preview = preview_trade_guardrails(
        config,
        symbol="XAUUSD",
        volume=0.1,
        stop_loss=None,
        deviation=None,
        side="BUY",
    )

    assert preview["blocked"] is True
    assert preview["rule"] == "symbol_policy"
    assert preview["error_code"] == "symbol_not_in_allowlist"
    assert preview["allowed_symbols_sample"] == ["EURUSD", "GBPUSD"]
    assert preview["allowed_symbols_count"] == 2
    assert "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL does not have XAUUSD" in preview["violations"][0]


def test_exposure_cap_allows_reducing_opposite_side_order():
    existing = [SimpleNamespace(symbol="EURUSD", type=0, volume=2.0)]
    block = evaluate_trade_guardrails(
        TradeLimits(max_total_exposure_lots=2.0),
        symbol="EURUSD",
        volume=1.0,
        side="SELL",
        existing_positions=existing,
        account_info=SimpleNamespace(
            is_demo=False,
            margin_mode=0,
            margin_level=500.0,
            profit=0.0,
            margin=100.0,
        ),
        enforce_wallet_risk=False,
        enforce_safety_policy=False,
    )
    assert block is None


def test_exposure_cap_blocks_same_side_increase_over_limit():
    existing = [SimpleNamespace(symbol="EURUSD", type=0, volume=2.0)]
    block = evaluate_trade_guardrails(
        TradeLimits(max_total_exposure_lots=2.0),
        symbol="EURUSD",
        volume=0.5,
        side="BUY",
        existing_positions=existing,
        account_info=SimpleNamespace(
            is_demo=False, margin_level=500.0, profit=0.0, margin=100.0
        ),
        enforce_wallet_risk=False,
        enforce_safety_policy=False,
    )
    assert block is not None
    assert block["guardrail_rule"] == "account_risk"


def test_exposure_cap_counts_opposite_order_on_hedging_account():
    block = evaluate_trade_guardrails(
        TradeLimits(max_total_exposure_lots=1.5),
        symbol="EURUSD",
        volume=1.0,
        side="SELL",
        existing_positions=[SimpleNamespace(symbol="EURUSD", type=0, volume=1.0)],
        account_info=SimpleNamespace(
            is_demo=False,
            margin_mode=2,
            margin_level=500.0,
            profit=0.0,
            margin=100.0,
        ),
        enforce_wallet_risk=False,
        enforce_safety_policy=False,
    )

    assert block is not None
    assert block["guardrail_rule"] == "account_risk"
    assert block["guardrail_context"]["projected_exposure_lots"] == 2.0


def test_exposure_cap_counts_opposite_order_when_margin_mode_is_unknown():
    block = evaluate_trade_guardrails(
        TradeLimits(max_total_exposure_lots=1.5),
        symbol="EURUSD",
        volume=1.0,
        side="SELL",
        existing_positions=[SimpleNamespace(symbol="EURUSD", type=0, volume=1.0)],
        account_info=SimpleNamespace(is_demo=False, margin_level=500.0),
        enforce_wallet_risk=False,
        enforce_safety_policy=False,
    )

    assert block is not None
    assert block["guardrail_context"]["projected_exposure_lots"] == 2.0


def test_exposure_cap_counts_existing_and_candidate_pending_orders():
    block = evaluate_trade_guardrails(
        TradeLimits(max_total_exposure_lots=2.0),
        symbol="EURUSD",
        volume=0.75,
        side="SELL",
        existing_positions=[],
        existing_pending_orders=[
            SimpleNamespace(
                symbol="EURUSD",
                type=2,
                volume_current=1.5,
                price_open=1.1,
                sl=1.09,
            )
        ],
        account_info=SimpleNamespace(is_demo=False, margin=0.0),
        enforce_wallet_risk=False,
        enforce_safety_policy=False,
    )

    assert block is not None
    assert block["guardrail_rule"] == "account_risk"
    assert block["guardrail_context"]["projected_exposure_lots"] == 2.25


def test_evaluate_trade_guardrails_blocks_wallet_risk_threshold():
    config = TradeLimits(max_risk_pct_of_equity=1.0)
    account = SimpleNamespace(equity=10000.0, balance=10000.0, margin_free=8000.0)
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )

    result = evaluate_trade_guardrails(
        config,
        symbol="BTCUSD",
        volume=200.0,
        stop_loss=90.0,
        side="BUY",
        entry_price=100.0,
        account_info=account,
        existing_positions=[],
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
    )

    assert result is not None
    assert result["guardrail_blocked"] is True
    assert result["guardrail_rule"] == "wallet_risk"


def test_wallet_risk_counts_contingent_pending_order_risk():
    config = TradeLimits(max_risk_pct_of_equity=1.5)
    account = SimpleNamespace(
        equity=10000.0,
        balance=10000.0,
        margin_free=8000.0,
    )
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )

    result = evaluate_trade_guardrails(
        config,
        symbol="BTCUSD",
        volume=10.0,
        stop_loss=90.0,
        side="BUY",
        entry_price=100.0,
        account_info=account,
        existing_positions=[],
        existing_pending_orders=[
            SimpleNamespace(
                symbol="BTCUSD",
                type=4,
                volume_current=10.0,
                price_open=100.0,
                sl=90.0,
            )
        ],
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
    )

    assert result is not None
    assert result["guardrail_rule"] == "wallet_risk"
    assert result["guardrail_context"] == {
        "symbol": "BTCUSD",
        "candidate_risk": 100.0,
        "portfolio_risk_after": 200.0,
    }


def test_netting_pending_reduction_is_not_counted_as_new_exposure():
    projected = _projected_exposure_lots(
        existing_positions=[
            SimpleNamespace(symbol="EURUSD", type=0, volume=5.0),
        ],
        existing_pending_orders=[],
        symbol="EURUSD",
        side="SELL",
        volume=5.0,
        account_info=SimpleNamespace(margin_mode=0),
    )

    assert projected == 0.0


def test_wallet_risk_fails_closed_for_pending_order_without_stop():
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )

    result = evaluate_trade_guardrails(
        TradeLimits(max_risk_pct_of_equity=5.0),
        symbol="BTCUSD",
        volume=1.0,
        stop_loss=90.0,
        side="BUY",
        entry_price=100.0,
        account_info=SimpleNamespace(equity=10000.0),
        existing_positions=[],
        existing_pending_orders=[
            SimpleNamespace(
                symbol="BTCUSD",
                type=4,
                volume_current=1.0,
                price_open=100.0,
                sl=0.0,
            )
        ],
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
    )

    assert result is not None
    assert result["guardrail_rule"] == "wallet_risk"
    assert "has no stop loss, so its risk is not known" in result["violations"][0]


def test_wallet_risk_measures_trailed_stop_from_current_mark():
    config = TradeLimits(max_risk_pct_of_equity=1.0)
    account = SimpleNamespace(
        equity=10000.0,
        balance=10000.0,
        margin_free=8000.0,
    )
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )
    existing = [
        SimpleNamespace(
            symbol="BTCUSD",
            type=0,
            volume=10.0,
            price_open=100.0,
            price_current=120.0,
            sl=110.0,
        )
    ]

    result = evaluate_trade_guardrails(
        config,
        symbol="BTCUSD",
        volume=1.0,
        stop_loss=90.0,
        side="BUY",
        entry_price=100.0,
        account_info=account,
        existing_positions=existing,
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
        enforce_account_risk=False,
    )

    assert result is not None
    assert result["guardrail_blocked"] is True
    assert result["guardrail_rule"] == "wallet_risk"


def test_wallet_risk_adds_opposite_order_risk_on_hedging_account():
    config = TradeLimits(max_risk_pct_of_equity=1.5)
    account = SimpleNamespace(
        margin_mode=2,
        equity=10000.0,
        balance=10000.0,
        margin_free=8000.0,
    )
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )
    existing = [
        SimpleNamespace(
            symbol="EURUSD",
            type=0,
            volume=1.0,
            price_open=100.0,
            price_current=100.0,
            sl=0.0 + 0.01,
        )
    ]

    result = evaluate_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=1.0,
        stop_loss=200.0,
        side="SELL",
        entry_price=100.0,
        account_info=account,
        existing_positions=existing,
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
        enforce_account_risk=False,
    )

    assert result is not None
    assert result["guardrail_rule"] == "wallet_risk"
    assert result["guardrail_context"] == {
        "symbol": "EURUSD",
        "candidate_risk": 100.0,
        "portfolio_risk_after": 200.0,
    }


def test_wallet_risk_rejects_wrong_side_candidate_stop_loss():
    config = TradeLimits(max_risk_pct_of_equity=10.0)
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )

    result = evaluate_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=1.0,
        stop_loss=110.0,
        side="BUY",
        entry_price=100.0,
        account_info=SimpleNamespace(equity=10000.0),
        existing_positions=[],
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
        enforce_account_risk=False,
        enforce_safety_policy=False,
    )

    assert result is not None
    assert result["guardrail_rule"] == "wallet_risk"
    assert "the stop loss lies on the wrong side of the price" in result["violations"][0]


def test_evaluate_trade_guardrails_blocks_demo_account_by_default():
    config = TradeLimits(blocked_symbols=["BTCUSD"], max_risk_pct_of_equity=1.0)
    account = SimpleNamespace(
        trade_mode=0,
        equity=10000.0,
        balance=10000.0,
        margin_free=8000.0,
    )
    symbol_info = SimpleNamespace(
        trade_tick_size=1.0,
        trade_tick_value=1.0,
        trade_tick_value_loss=1.0,
    )

    result = evaluate_trade_guardrails(
        config,
        symbol="BTCUSD",
        volume=200.0,
        stop_loss=90.0,
        side="BUY",
        entry_price=100.0,
        account_info=account,
        existing_positions=[],
        symbol_info=symbol_info,
        symbol_info_resolver=lambda _symbol: symbol_info,
    )

    assert result is not None
    assert result["guardrail_rule"] == "symbol_policy"


def test_evaluate_trade_guardrails_kill_switch_blocks_demo_account():
    config = TradeLimits(MTDATA_TRADING_ENABLED=False, guardrails_ignore_on_demo=True)

    result = evaluate_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=0.1,
        side="BUY",
        account_info=SimpleNamespace(trade_mode=0),
    )

    assert result is not None
    assert result["guardrail_rule"] == "trading_disabled"
    assert result["violations"][0].startswith("Orders are switched off (MTDATA_TRADING_ENABLED=0).")


def test_preview_trade_guardrails_kill_switch_blocks_demo_account():
    preview = preview_trade_guardrails(
        TradeLimits(MTDATA_TRADING_ENABLED=False, guardrails_ignore_on_demo=True),
        symbol="EURUSD",
        volume=0.1,
        side="BUY",
        account_info=SimpleNamespace(trade_mode=0),
    )

    assert preview["blocked"] is True
    assert preview["rule"] == "trading_disabled"
    assert preview.get("ignored_for_demo") is not True


def test_estimate_order_risk_treats_zero_stop_loss_as_missing():
    symbol_info = SimpleNamespace(
        trade_tick_size=0.0001,
        trade_tick_value=10.0,
        trade_tick_value_loss=10.0,
    )

    risk, error = _estimate_order_risk_currency(
        symbol_info=symbol_info,
        volume=1.0,
        entry_price=1.1000,
        stop_loss=0.0,
        side="BUY",
    )

    assert risk is None
    assert error == "stop_loss_missing"


def test_pending_order_risk_ignores_mt5_zero_stop_loss_sentinel():
    symbol_info = SimpleNamespace(
        trade_tick_size=0.0001,
        trade_tick_value=10.0,
        trade_tick_value_loss=10.0,
    )

    assert pending_order_risk_increased(
        symbol_info=symbol_info,
        side="BUY",
        volume=1.0,
        existing_entry_price=1.1000,
        existing_stop_loss=0.0,
        candidate_entry_price=1.1000,
        candidate_stop_loss=None,
    ) is False


def test_reduce_only_blocks_trade_place_on_hedging_account():
    config = TradeLimits(safety_reduce_only=True)

    result = evaluate_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=0.25,
        side="SELL",
        account_info=SimpleNamespace(trade_mode=1, margin_mode=2),
        existing_positions=[SimpleNamespace(symbol="EURUSD", type=0, volume=0.5)],
    )

    assert result is not None
    assert "trade_close" in result["violations"][0]


def test_reduce_only_blocks_trade_place_when_margin_mode_is_unknown():
    config = TradeLimits(safety_reduce_only=True)

    result = evaluate_trade_guardrails(
        config,
        symbol="EURUSD",
        volume=0.25,
        side="SELL",
        account_info=SimpleNamespace(trade_mode=1),
        existing_positions=[SimpleNamespace(symbol="EURUSD", type=0, volume=0.5)],
    )

    assert result is not None
    assert result["error_code"] == "margin_mode_unknown"


def test_wallet_stop_limit_uses_fill_price():
    from types import SimpleNamespace

    from mtdata.core.trading import safety

    for kind in (6, 7):
        order = SimpleNamespace(symbol="X", type=kind, volume_current=1., price_open=100.,
                                price_stoplimit=99., sl=90. if kind == 6 else 110.)
        with patch.object(safety, "_estimate_order_risk_currency", return_value=(10., None)) as estimate:
            safety._total_portfolio_risk_currency(existing_positions=[], existing_pending_orders=[order],
                                                   symbol_info_resolver=lambda _: object())
        assert estimate.call_args.kwargs["entry_price"] == 99.
