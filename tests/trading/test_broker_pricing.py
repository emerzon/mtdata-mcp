"""Risk tools price moves with MT5's own profit calculator."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.core.trading.prepare import OrderPlan, _check_money
from mtdata.core.trading.requests import (
    TradeRiskAnalyzeRequest,
    TradeStressTestRequest,
    TradeVarCvarRequest,
)
from mtdata.core.trading.safety import (
    TradeGuardrailsConfig,
    WalletRiskLimits,
    evaluate_trade_guardrails,
    pending_order_risk_increased,
)
from mtdata.core.trading.sizing import (
    broker_move_pnl,
    broker_pnl,
    move_tick_value,
    price_sensitivity,
)
from mtdata.core.trading.use_cases import (
    run_trade_risk_analyze,
    run_trade_stress_test,
    run_trade_var_cvar_calculate,
)
from tests._terminal import calculated_profit

_HOUR = 3600


class _Broker:
    """A USD account whose calculator behaves like MT5's.

    Profit is rounded to cents and, when it is in yen, converted at the closing price.
    Positions worth 1e13 or more in the profit currency give zero.
    """

    ORDER_TYPE_BUY = POSITION_TYPE_BUY = 0
    ORDER_TYPE_SELL = POSITION_TYPE_SELL = 1
    prices = {"EURUSD": 1.1, "USDJPY": 150.0}

    def __init__(self, positions=(), orders=(), equity=100_000.0):
        self.positions, self.orders, self.equity = positions, orders, equity

    def ensure_connection(self):
        return None

    def account_info(self):
        return SimpleNamespace(equity=self.equity, balance=self.equity, margin_free=self.equity, currency="USD")

    def positions_get(self, **kwargs):
        return list(self.positions)

    def orders_get(self, **kwargs):
        return list(self.orders)

    def symbol_info(self, symbol):
        yen = symbol == "USDJPY"
        tick_size = 0.001 if yen else 0.00001
        tick_value = 100_000 * tick_size / (self.prices[symbol] if yen else 1.0)
        return SimpleNamespace(
            name=symbol, trade_contract_size=100_000.0, trade_tick_size=tick_size, point=tick_size,
            digits=3 if yen else 5, trade_tick_value=tick_value, trade_tick_value_profit=tick_value,
            trade_tick_value_loss=tick_value, volume_min=0.01, volume_step=0.01, volume_max=100.0,
        )

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=self.prices[symbol], ask=self.prices[symbol], time=int(time.time()))

    def order_calc_profit(self, action, symbol, volume, opened, closed):
        if volume * 100_000 * opened >= 1e13:
            return 0.0
        profit = volume * 100_000 * (closed - opened) * (1 if action == self.ORDER_TYPE_BUY else -1)
        return round(profit / closed if symbol == "USDJPY" else profit, 2)

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        steps = np.random.default_rng(3).normal(0, 0.002, count)
        closes = self.prices[symbol] * np.exp(steps.cumsum() - steps.sum())
        last = int(time.time()) // _HOUR * _HOUR
        return [
            {"time": last - _HOUR * (count - index), **dict.fromkeys(("open", "high", "low", "close"), float(close))}
            for index, close in enumerate(closes)
        ]


def _position(symbol="USDJPY", side=0, *, volume=1.0, opened=None, **levels):
    price = _Broker.prices[symbol]
    return SimpleNamespace(
        ticket=1, symbol=symbol, type=side, volume=volume, price_open=opened or price, price_current=price,
        profit=0.0, sl=levels.get("sl", 0.0), tp=levels.get("tp", 0.0),
    )


def _sensitivity(symbol="USDJPY", side="BUY", *, volume=1.0, opened=None):
    broker = _Broker()
    return price_sensitivity(
        broker, symbol, broker.symbol_info(symbol), side=side, volume=volume,
        price=broker.prices[symbol], opened=opened,
    )


@pytest.mark.parametrize(("symbol", "per_lot", "inverse"), [
    ("EURUSD", 110_000, False), ("USDJPY", 100_000, True),
])
@pytest.mark.parametrize("volume", [0.01, 1.0, 50.0])
def test_sensitivity_is_exact_for_any_position_size(symbol, per_lot, inverse, volume):
    # At 0.01 lots, a 0.01% move is worth about 0.11, which cents distort by up to 5%.
    for side, sign in (("BUY", 1), ("SELL", -1)):
        measured = _sensitivity(symbol, side, volume=volume)
        assert measured.notional == pytest.approx(sign * per_lot * volume, rel=1e-6)
        assert measured.exposure == measured.notional
        assert measured.inverse is inverse


def test_open_profit_of_an_inverse_position_follows_the_conversion_rate():
    measured = _sensitivity(opened=100.0)
    # The 50 yen gained so far lose dollar value as the dollar rises.
    assert measured.notional == pytest.approx(100_000, rel=1e-6)
    assert measured.exposure == pytest.approx(100_000 * 100 / 150, rel=1e-6)
    move = measured.exposure * 0.1 / 1.1
    broker = _Broker()
    assert broker_move_pnl(
        broker, "USDJPY", broker.symbol_info("USDJPY"), side="BUY", start=150.0, end=165.0, opened=100.0,
    ) == pytest.approx(move, rel=1e-6)
    assert move == pytest.approx(100_000 * (65 / 165 - 50 / 150), rel=1e-6)


def test_priced_position_stays_where_the_calculator_still_answers():
    broker = _Broker()
    asked = []
    broker.order_calc_profit = lambda action, symbol, volume, opened, closed: (
        asked.append(volume * 100_000 * max(opened, closed)) or _Broker.order_calc_profit(
            broker, action, symbol, volume, opened, closed,
        )
    )
    pnl = broker_pnl(
        broker, "USDJPY", broker.symbol_info("USDJPY"), side="BUY", volume=0.01, opened=150.0, closed=120.0,
    )
    assert pnl == pytest.approx(-250.0, abs=1e-6)
    assert max(asked) <= 1.01e11


@pytest.mark.parametrize("price", [0.6, 0.54, 0.12, 0.01, 0.00001])
@pytest.mark.parametrize("side, sign", [("BUY", -1), ("SELL", 1)])
def test_coins_that_cost_next_to_nothing_are_priced_right(price, side, sign):
    """The volume that gives enough decimal places was more than MT5 can count, so losses looked up to 200 times too small."""
    calculator = SimpleNamespace(order_calc_profit=lambda action, _symbol, volume, opened, closed: calculated_profit(
        action, volume, opened, closed, 1.0,
    ))
    info = SimpleNamespace(trade_contract_size=1.0)

    for volume in (1.0, 1_000.0):
        result = broker_pnl(
            calculator, "XLMUSD", info, side=side, volume=volume, opened=price, closed=price * 0.95,
        )
        assert result == pytest.approx(sign * 0.05 * price * volume, rel=1e-4)


def test_terminal_that_refuses_large_volumes_prices_the_volume_held():
    broker = _Broker()
    calculate = broker.order_calc_profit
    broker.order_calc_profit = lambda action, symbol, volume, opened, closed: (
        calculate(action, symbol, volume, opened, closed) if volume <= 100 else None
    )
    info = broker.symbol_info("USDJPY")
    measured = price_sensitivity(broker, "USDJPY", info, side="BUY", volume=20.0, price=150.0)
    assert measured.notional == pytest.approx(2_000_000, rel=1e-3)
    assert broker_pnl(
        broker, "USDJPY", info, side="SELL", volume=2.0, opened=150.0, closed=142.5,
    ) == pytest.approx(200_000 * 7.5 / 142.5, abs=0.01)


@pytest.mark.parametrize("answer", [None, 0.0, 12.0, math.nan, math.inf, True, RuntimeError("terminal closed")])
def test_unusable_answers_fall_back_to_the_published_tick_value(answer):
    broker = _Broker()

    def calculate(*args):
        if isinstance(answer, Exception):
            raise answer
        return answer

    broker.order_calc_profit = calculate
    # A long position cannot gain from a fall, so +12 is rejected like the other answers.
    assert move_tick_value(
        broker, "EURUSD", broker.symbol_info("EURUSD"), side="BUY", start=1.1, end=1.0,
        tick_size=0.00001, quoted=1.0,
    ) == 1.0
    with pytest.raises((ValueError, RuntimeError)):
        price_sensitivity(broker, "EURUSD", None, side="BUY", volume=1.0, price=1.1)


@pytest.mark.parametrize("closed", [0.0, -1.0, math.nan, math.inf])
def test_impossible_prices_never_reach_the_calculator(closed):
    broker = _Broker()
    broker.order_calc_profit = lambda *args: pytest.fail("the calculator was asked")
    assert broker_pnl(broker, "EURUSD", None, side="BUY", volume=1.0, opened=1.1, closed=closed) is None


@pytest.mark.parametrize(("direction", "stop", "loss_per_lot"), [
    ("long", 120.0, 100_000 * 30 / 120), ("short", 180.0, 100_000 * 30 / 180),
])
def test_sizing_uses_the_loss_at_the_stop(direction, stop, loss_per_lot):
    result = run_trade_risk_analyze(TradeRiskAnalyzeRequest(
        symbol="USDJPY", direction=direction, entry=150.0, stop_loss=stop,
        sizing={"method": "fixed_fraction", "risk_pct": 10.0}, detail="full",
    ), gateway=_Broker())
    sizing = result["position_sizing"]
    volume = math.floor(10_000 / loss_per_lot * 100) / 100
    # The quoted tick value would give 0.50 lots both ways: a loss of 12,500 or 8,333.
    assert result["trade_evaluation"]["risk_per_lot"] == pytest.approx(loss_per_lot, abs=0.01)
    assert sizing["suggested_volume"] == volume
    assert sizing["risk_currency"] == pytest.approx(volume * loss_per_lot, abs=0.01)


def test_open_and_pending_risk_use_the_loss_at_the_stop():
    pending = SimpleNamespace(
        ticket=2, symbol="USDJPY", type=2, volume_current=1.0, volume_initial=1.0,
        price_open=140.0, price_current=150.0, sl=133.0, tp=160.0,
    )
    result = run_trade_risk_analyze(TradeRiskAnalyzeRequest(detail="full"), gateway=_Broker(
        [_position(sl=142.5, tp=165.0)], [pending],
    ))
    held, order = result["positions"][0], result["pending_orders"][0]
    assert held["risk_currency"] == pytest.approx(100_000 * 7.5 / 142.5, abs=0.01)
    assert held["reward_currency"] == pytest.approx(100_000 * 15 / 165, abs=0.01)
    assert order["risk_currency"] == pytest.approx(100_000 * 7 / 133, abs=0.01)
    assert order["reward_currency"] == pytest.approx(100_000 * 20 / 160, abs=0.01)


@pytest.mark.parametrize(("side", "shock", "expected"), [
    (0, -20, -100_000 * 30 / 120), (1, -20, 100_000 * 30 / 120), (1, 20, -100_000 * 30 / 180),
])
def test_stress_test_converts_profit_at_the_shocked_price(side, shock, expected):
    result = run_trade_stress_test(
        TradeStressTestRequest(shock_pct=shock, detail="full"), gateway=_Broker([_position(side=side)]),
    )
    assert result["items"][0]["pnl_impact"] == pytest.approx(expected, abs=0.01)


def test_wallet_guardrail_blocks_on_the_loss_at_the_stop():
    broker = _Broker()
    config = TradeGuardrailsConfig(enabled=True, wallet_risk_limits=WalletRiskLimits(max_risk_pct_of_equity=22.0))

    def evaluate(gateway):
        return evaluate_trade_guardrails(
            config, symbol="USDJPY", volume=1.0, stop_loss=120.0, side="BUY", entry_price=150.0,
            account_info=broker.account_info(), existing_positions=[], symbol_info=broker.symbol_info("USDJPY"),
            symbol_info_resolver=broker.symbol_info, gateway=gateway,
        )

    # One lot loses 25% of equity at the stop. Tick values, used without a gateway, say 20%.
    assert evaluate(None) is None
    blocked = evaluate(broker)
    assert blocked["guardrail_rule"] == "wallet_risk"
    assert blocked["guardrail_context"]["candidate_risk"] == 25_000.0


@pytest.mark.parametrize("before, after, losses, more", [
    ((150.0, 149.0), (140.0, 139.0), (671.14, 719.42), True), ((150.0, 140.0), (135.0, 125.0), (7_142.86, 8_000.0), True),
    ((140.0, 139.0), (150.0, 148.95), (719.42, 704.93), False), ((150.0, 149.0), (150.0, 149.0), (671.14, 671.14), False),
])
def test_a_changed_order_is_judged_by_the_money_at_risk(before, after, losses, more):
    """Yen are worth more dollars at a lower price, so the same distance to the stop can cost more."""
    broker = _Broker()
    info = broker.symbol_info("USDJPY")
    for (entry, stop), loss in zip((before, after), losses):
        assert -broker.order_calc_profit(0, "USDJPY", 1.0, entry, stop) == loss
    assert pending_order_risk_increased(
        symbol_info=info, side="BUY", volume=1.0, existing_entry_price=before[0], existing_stop_loss=before[1],
        candidate_entry_price=after[0], candidate_stop_loss=after[1], gateway=broker,
    ) is more


def test_order_preview_agrees_with_the_risk_tool():
    broker = _Broker()
    levels = {"entry": 150.0, "stop_loss": 142.5, "take_profit": 165.0}
    evaluation = run_trade_risk_analyze(
        TradeRiskAnalyzeRequest(symbol="USDJPY", direction="long", detail="full", **levels), gateway=broker,
    )["trade_evaluation"]

    plan = OrderPlan("USDJPY", "BUY", 1.0, info=broker.symbol_info("USDJPY"), levels={"sl": 142.5, "tp": 165.0})
    _check_money(broker, plan, broker.account_info(), 150.0, 0.0)
    priced = plan.shown["candidate_risk"]
    assert priced["risk_currency"] == evaluation["risk_per_lot"] == pytest.approx(5_263.16)
    assert priced["reward_currency"] == evaluation["reward_per_lot"] == pytest.approx(9_090.91)


def test_var_reports_the_notional_and_prices_losses_from_the_exposure():
    def analyze(**position):
        out = run_trade_var_cvar_calculate(
            TradeVarCvarRequest(method="historical", detail="full"), gateway=_Broker([_position(**position)]),
        )
        assert out["success"] is True, out
        return out["positions"][0], out["summary"]

    fresh, new_summary = analyze()
    aged, old_summary = analyze(opened=100.0)
    assert fresh["signed_notional"] == aged["signed_notional"] == 100_000.0
    assert new_summary["pnl_model"] == fresh["notional_model"] == "broker_profit_calculator"
    # A third of the older position's value is yen profit, which offsets part of each move.
    assert old_summary["var"] == pytest.approx(new_summary["var"] * 100 / 150, abs=0.01)
    assert old_summary["worst_observed_pnl"] == pytest.approx(new_summary["worst_observed_pnl"] * 100 / 150, abs=0.01)
