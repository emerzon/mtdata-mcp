from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mtdata.core.trading.requests import TradeStressTestRequest
from mtdata.core.trading.use_cases import run_trade_stress_test
from tests.trading._broker import BUY


def stress(shocks):
    from mtdata.core.trading import trade_stress_test

    return trade_stress_test(request=TradeStressTestRequest(shocks=shocks), __cli_raw=True)


class _Gateway:
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    def ensure_connection(self) -> None:
        return None

    def account_info(self):
        return SimpleNamespace(equity=10_000.0, currency="USD")

    def positions_get(self):
        return [
            SimpleNamespace(
                ticket=1,
                symbol="EURUSD",
                type=0,
                volume=1.0,
                price_current=1.1000,
                price_open=1.0900,
            ),
            SimpleNamespace(
                ticket=2,
                symbol="EURUSD",
                type=1,
                volume=0.5,
                price_current=1.1000,
                price_open=1.1200,
            ),
        ]

    def symbol_info(self, symbol):
        return SimpleNamespace(
            trade_tick_size=0.0001,
            trade_tick_value=10.0,
            trade_tick_value_profit=10.0,
            trade_tick_value_loss=10.0,
            point=0.0001,
        )

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.0999, ask=1.1001, time=1)


def test_trade_stress_test_rejects_total_loss_shock() -> None:
    with pytest.raises(ValidationError, match="greater than -100"):
        TradeStressTestRequest(shocks={"EURUSD": -100.0})


def test_trade_stress_test_accepts_percent_suffix() -> None:
    request = TradeStressTestRequest(shocks={"EURUSD": "-2%"})
    assert request.shocks == {"EURUSD": -2.0}


def test_trade_stress_test_shock_pct_applies_uniform_wildcard() -> None:
    request = TradeStressTestRequest(shock_pct=-2)
    assert request.shocks == {"*": -2.0}


def test_trade_stress_test_rejects_shock_pct_with_shocks() -> None:
    with pytest.raises(ValidationError, match="not both"):
        TradeStressTestRequest(shocks={"EURUSD": -1}, shock_pct=-2)


def test_trade_stress_test_rejects_non_numeric_shock_with_value() -> None:
    with pytest.raises(ValidationError, match="Invalid shock value"):
        TradeStressTestRequest(shocks={"EURUSD": "two"})


@pytest.mark.parametrize("values", [
    {"shocks": {"EURUSD": 1, " eurusd ": -1}},
    {"shocks": {"*": False}},
    {"shocks": {1: 2}},
    {"shock_pct": True},
])
def test_trade_stress_test_rejects_ambiguous_scenarios(values):
    with pytest.raises(ValidationError):
        TradeStressTestRequest(**values)


def test_trade_stress_test_schema_publishes_exclusive_minimum() -> None:
    schema = TradeStressTestRequest.model_json_schema()
    additional = schema["properties"]["shocks"]["additionalProperties"]
    assert additional["exclusiveMinimum"] == -100


def test_trade_stress_test_offsets_long_and_short_positions():
    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}, detail="full"),
        gateway=_Gateway(),
    )

    assert result["success"] is True
    assert result["positions_evaluated"] == 2
    assert result["total_pnl_impact"] == -550.0
    assert result["equity_after"] == 9450.0
    assert result["mark_freshness_status"] == "stale_or_unverified"
    assert result["mark_usability_status"] == "not_live_ready"
    assert "usable_for_live_trading" not in result
    assert result["data_stale"] is True
    assert result["valuation_time"] == "1970-01-01T00:00:01Z"
    assert {item["symbol"] for item in result["mark_freshness"]} == {"EURUSD"}


def test_trade_stress_test_falls_back_from_zero_directional_tick_values() -> None:
    gateway = _Gateway()
    gateway.symbol_info = lambda _symbol: SimpleNamespace(
        trade_tick_size=0.0001,
        trade_tick_value=10.0,
        trade_tick_value_profit=0.0,
        trade_tick_value_loss=0.0,
        point=0.0001,
    )

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}, detail="full"),
        gateway=gateway,
    )

    assert result["success"] is True
    assert result["positions_evaluated"] == 2
    assert result["total_pnl_impact"] == -550.0
    assert {item["tick_value_used"] for item in result["items"]} == {10.0}


def test_trade_stress_test_profit_tick_can_fall_back_to_loss_tick() -> None:
    gateway = _Gateway()
    gateway.positions_get = lambda: [
        SimpleNamespace(
            ticket=1,
            symbol="EURUSD",
            type=0,
            volume=1.0,
            price_current=1.1000,
            price_open=1.0900,
        )
    ]
    gateway.symbol_info = lambda _symbol: SimpleNamespace(
        trade_tick_size=0.0001,
        trade_tick_value=0.0,
        trade_tick_value_profit=0.0,
        trade_tick_value_loss=7.0,
        point=0.0001,
    )

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": 1.0}, detail="full"),
        gateway=gateway,
    )

    assert result["success"] is True
    assert result["positions_evaluated"] == 1
    assert result["total_pnl_impact"] == pytest.approx(770.0)
    assert result["items"][0]["tick_value_used"] == 7.0
    assert result["items"][0]["tick_value_role"] == "reward"


def test_trade_stress_test_preserves_broker_symbol_case():
    gateway = _Gateway()
    gateway.positions_get = lambda: [
        SimpleNamespace(
            ticket=3,
            symbol="EURUSD.pro",
            type=0,
            volume=1.0,
            price_current=1.1,
            price_open=1.09,
        )
    ]
    looked_up = []
    original_symbol_info = gateway.symbol_info

    def symbol_info(symbol):
        looked_up.append(symbol)
        return original_symbol_info(symbol)

    gateway.symbol_info = symbol_info

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"eurusd.PRO": -1.0}),
        gateway=gateway,
    )

    assert result["success"] is True
    assert result["items"][0]["symbol"] == "EURUSD.pro"
    assert looked_up == ["EURUSD.pro"]


def test_offsetting_positions_use_one_symbol_snapshot_and_isolate_lookup_failure():
    gateway = _Gateway()
    positions = gateway.positions_get()
    positions[1].volume = positions[0].volume
    positions.append(SimpleNamespace(symbol="OTHER", ticket=3))
    gateway.positions_get = lambda: positions
    lookups = []

    def symbol_info(symbol):
        lookups.append(symbol)
        if symbol == "OTHER":
            raise RuntimeError("No metadata")
        info = _Gateway().symbol_info(symbol)
        info.trade_tick_value_loss *= len(lookups)
        return info

    gateway.symbol_info = symbol_info
    result = run_trade_stress_test(TradeStressTestRequest(shock_pct=1), gateway=gateway)
    assert lookups == ["EURUSD", "OTHER"]
    assert result["total_pnl_impact"] == 0
    assert result["positions_evaluated"] == 2
    assert result["partial_failure"] is True
    assert result["warnings"][0]["ticket"] == 3
    assert result["pnl_impact_scope"] == "evaluated_positions_only"
    assert "equity_after" not in result
    assert "equity_impact_pct" not in result


def test_trade_stress_test_labels_entry_price_fallback_as_non_live():
    gateway = _Gateway()
    gateway.positions_get = lambda: [
        SimpleNamespace(
            ticket=3,
            symbol="EURUSD",
            type=0,
            volume=1.0,
            price_current=0.0,
            price_open=1.1,
        )
    ]
    gateway.symbol_info_tick = lambda _symbol: SimpleNamespace(
        bid=1.0999, ask=1.1001, time=4_102_444_800
    )

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}), gateway=gateway
    )

    assert result["items"][0]["valuation_basis"] == "entry_price_fallback"
    assert result["mark_freshness_status"] == "entry_price_fallback"
    assert result["valuation_basis"] == "entry_price_fallback"
    assert result["mark_usability_status"] == "not_live_ready"
    assert "usable_for_live_trading" not in result


def test_trade_stress_test_names_one_sided_quote_as_usability_blocker():
    gateway = _Gateway()
    gateway.symbol_info_tick = lambda _symbol: SimpleNamespace(
        bid=1.1,
        ask=0.0,
        time=int(time.time()),
    )

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}),
        gateway=gateway,
    )

    assert result["mark_freshness_status"] in {"live", "stale_or_unverified"}
    assert result["mark_usability_status"] == "not_live_ready"
    assert result["data_stale"] is True
    assert "usable_for_live_trading" not in result
    assert result["valuation_basis"] in {
        "position_marks_quote_not_live_ready",
        "stale_or_unverified_position_marks",
    }
    assert result["unusable_marks"] == [
        {
            "symbol": "EURUSD",
            "reason": "one_sided_quote",
            "spread_quality": "one_sided",
            "retry_hint": "Refresh the quote and retry.",
        }
    ]


def test_trade_stress_test_rejects_failed_position_snapshot():
    gateway = _Gateway()
    gateway.positions_get = lambda: None

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}),
        gateway=gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "positions_snapshot_unavailable"


def test_trade_stress_test_flat_account_has_no_live_quote_gate():
    gateway = _Gateway()
    gateway.positions_get = lambda: []

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"*": -2.0}),
        gateway=gateway,
    )

    assert result["success"] is True
    assert result["empty"] is True
    assert result["status"] == "no_open_positions"
    assert result["portfolio_status"] == "no_open_positions"
    assert result["actionability"] == "informational_no_exposure"
    assert result["positions_evaluated"] == 0
    assert result["mark_freshness_status"] == "not_applicable"
    assert "data_stale" not in result
    assert result["valuation_time"].endswith("Z")
    assert "usable_for_live_trading" not in result


def test_trade_stress_test_fails_when_no_position_matches_shocks():
    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"USDJPY": -1.0}),
        gateway=_Gateway(),
    )

    assert result["success"] is False
    assert result["error_code"] == "stress_no_positions_evaluated"


@pytest.mark.parametrize("unusable_match", [True, False])
def test_unshocked_rows_cannot_turn_an_unevaluated_scenario_into_success(unusable_match):
    gateway = _Gateway()
    positions = gateway.positions_get()
    if unusable_match:
        positions.append(SimpleNamespace(symbol="USDJPY", volume=0, ticket=3))
    gateway.positions_get = lambda: positions
    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"USDJPY": -1}, include_unshocked=True), gateway=gateway,
    )
    assert len(result["items"]) == 2
    assert result["success"] is False
    assert result["error_code"] == "stress_no_positions_evaluated"
    assert "equity_after" not in result


def test_explicit_zero_shock_is_a_matched_scenario():
    result = run_trade_stress_test(TradeStressTestRequest(shock_pct=0), gateway=_Gateway())
    assert result["success"] is True
    assert result["positions_matched"] == result["positions_matched_evaluated"] == 2
    assert result["positions_shocked"] == 0
    assert result["equity_after"] == result["equity_before"]


def test_stress_preserves_small_net_loss_between_offsetting_large_positions():
    gateway = _Gateway()
    gateway.positions_get = lambda: [
        SimpleNamespace(ticket=i, symbol="TEST", type=side, volume=size, price_current=100)
        for i, (side, size) in enumerate([(0, 1e15), (0, 0.01), (1, 1e15)])
    ]
    gateway.symbol_info = lambda _: SimpleNamespace(trade_tick_size=1, trade_tick_value=1)
    result = run_trade_stress_test(TradeStressTestRequest(shock_pct=-1), gateway=gateway)
    assert result["total_pnl_impact"] == -0.01
    assert result["equity_after"] == 9999.99


def test_unrepresentable_stress_impact_cannot_contaminate_equity():
    gateway = _Gateway()
    result = run_trade_stress_test(TradeStressTestRequest(shock_pct=1e308), gateway=gateway)
    assert result["success"] is False
    assert result["positions_evaluated"] == 0
    assert "equity_after" not in result
    assert "representable" in result["warnings"][0]["message"]


@pytest.mark.parametrize("invalid_side", [False, True, 0.1, 1.5, "BUYBACK", "SELL_UNKNOWN"])
def test_stress_rejects_truncated_or_ambiguous_position_sides(invalid_side):
    gateway = _Gateway()
    position = gateway.positions_get()[0]
    position.type = invalid_side
    gateway.positions_get = lambda: [position]
    result = run_trade_stress_test(TradeStressTestRequest(shock_pct=-1), gateway=gateway)
    assert result["positions_evaluated"] == 0
    assert "side" in result["warnings"][0]["message"]


def test_trade_stress_test_freshness_only_covers_evaluated_positions():
    gateway = _Gateway()
    gateway.positions_get = lambda: [
        SimpleNamespace(
            ticket=1,
            symbol="EURUSD",
            type=0,
            volume=1.0,
            price_current=1.1,
            price_open=1.09,
        ),
        SimpleNamespace(
            ticket=2,
            symbol="AAPL.NAS",
            type=0,
            volume=1.0,
            price_current=200.0,
            price_open=190.0,
        ),
    ]

    result = run_trade_stress_test(
        TradeStressTestRequest(shocks={"EURUSD": -1.0}),
        gateway=gateway,
    )

    assert result["positions_total"] == 2
    assert result["positions_evaluated"] == 1
    assert result["marks_evaluated"] == 1
    assert [item["symbol"] for item in result["unusable_marks"]] == ["EURUSD"]
    assert "mark_freshness" not in result


def test_a_shock_without_a_position_is_named(broker):
    """A typing error once made the loss of the scenario too small without a word."""
    broker.add("GBPUSD", price=1.3).add("XLMUSD", price=0.2)
    for symbol in ("EURUSD", "XLMUSD"):
        broker.open(BUY, 0.1, broker.symbols[symbol].price, symbol=symbol)
    answer = stress({"EURUSD": -5, "XLMUS": -10, "GBPUSD": -1, "*": 0})
    assert (answer["success"], answer["positions_matched"]) == (True, 2)
    warnings = {warning["symbol"]: warning for warning in answer["warnings"]}
    assert warnings.keys() == {"XLMUS", "GBPUSD"}
    assert warnings["XLMUS"]["message"].startswith("The broker does not know XLMUS, so its shock changes nothing.")
    assert "XLMUSD" in warnings["XLMUS"]["message"]
    assert warnings["GBPUSD"]["message"] == "There is no open position in GBPUSD, so its shock changes nothing."
    assert {warning["code"] for warning in warnings.values()} == {"shock_without_position"}
    assert "partial_failure" not in answer

    # All other tools read EUR/USD as well. It was said that there is no position in it.
    other = stress({"EUR/USD": -5})
    assert "warnings" not in other
    assert other["total_pnl_impact"] == stress({"EURUSD": -5})["total_pnl_impact"] < 0

    assert "XLMUS" in str(stress({"XLMUS": -10}))
    assert "warnings" not in stress({"EURUSD": -5, "XLMUSD": -1})
