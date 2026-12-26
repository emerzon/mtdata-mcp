"""What a plan contains, and where its numbers come from. The tools behind it are the real ones."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mtdata.core.forecast import (
    forecast_barrier_backtest,
    forecast_barrier_optimize,
    forecast_barrier_prob,
)
from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest
from mtdata.utils.minimal_output import format_result_minimal
from tests._terminal import utc
from tests.trading._broker import BUY, place

from ._market import D1, H1, add_bars, as_client, compose

SIDES = [("long", "BUY", 1), ("short", "SELL", -1)]


@pytest.mark.parametrize("side, order_type, sign", SIDES)
def test_a_side_gets_an_order_with_exits_one_typical_move_away(market, side, order_type, sign):
    answer = compose(direction=side)

    order, entry = answer["order"], answer["entry"]
    assert answer["order_ready"] is True
    assert "blockers" not in answer
    assert entry == (1.1001 if side == "long" else 1.1)
    # Twelve hours of 0.1% each move the price by 0.35% on average.
    assert answer["typical_move_pct"] == pytest.approx(0.35, abs=0.05)
    assert sign * (order["take_profit"] / entry - 1) * 100 == pytest.approx(answer["typical_move_pct"], abs=0.002)
    assert sign * (1 - order["stop_loss"] / entry) * 100 == pytest.approx(answer["typical_move_pct"], abs=0.002)
    assert (order["symbol"], order["order_type"]) == ("EURUSD", order_type)
    assert market.sent == []


def test_the_order_can_be_sent_as_it_stands(market):
    order = compose(direction="long")["order"]

    placed = place(**order)

    assert placed["success"] is True
    assert market.book == [("BUY", order["volume"], order["stop_loss"], order["take_profit"])]
    assert not [warning for warning in placed["warnings"] if warning["code"] == "price_rounded"]


def test_levels_are_rounded_to_the_steps_of_the_symbol(market):
    market.symbols["EURUSD"].trade_tick_size = 0.00025
    market.quote(1.1, 1.10025)

    order = compose(direction="short")["order"]

    assert [round(order[level] / 0.00025, 6) % 1 for level in ("stop_loss", "take_profit")] == [0, 0]


def test_the_volume_loses_what_is_allowed_at_the_stop(market):
    answer = compose(direction="long", risk_pct=1.0)

    at_stop = answer["order"]["volume"] * 100_000 * (answer["entry"] - answer["order"]["stop_loss"])
    assert answer["risk_currency"] == pytest.approx(at_stop, abs=0.01)
    assert 98 < answer["risk_currency"] <= 100
    assert answer["risk_pct"] == pytest.approx(1.0, abs=0.02)


def test_own_distances_replace_the_usual_ones(market):
    order = compose(direction="long", take_profit_pct=0.5, stop_loss_pct=0.25)["order"]

    assert (order["take_profit"], order["stop_loss"]) == (pytest.approx(1.10560, abs=1e-5), pytest.approx(1.09735, abs=1e-5))


def test_auto_plans_both_sides_and_chooses_none(market):
    answer = compose()

    long, short = answer["plans"]
    assert (long["direction"], short["direction"]) == ("long", "short")
    assert long["stop_loss"] < long["entry"] < long["take_profit"]
    assert short["take_profit"] < short["entry"] < short["stop_loss"]
    assert long["volume"] == short["volume"] > 0
    assert answer["order_ready"] is False
    assert "blockers" not in answer and "order" not in answer and "preview" not in answer
    assert "forecasts do not tell the direction reliably" in answer["decision"]


def test_a_ready_order_is_no_advice(market):
    assert "Nothing here speaks for going long" in compose(direction="long")["decision"]


def test_the_forecast_is_information_with_the_usual_method_and_range(market):
    from mtdata.shared.constants import DEFAULT_FORECAST_METHOD

    forecast = compose(direction="long")["forecast"]

    assert forecast["method"] == DEFAULT_FORECAST_METHOD
    assert forecast["lower_price"] < forecast["price"] < forecast["upper_price"]


@pytest.mark.parametrize("now", ["2026-12-22 22:10", "2026-12-23 20:30"])
def test_the_range_covers_the_same_time_as_the_odds(broker, now):
    """Late in the day, the range of the forecast ended 0.16% away, next to 31% for a stop 0.45% away. It only covered the
    rest of the running bar, and the odds the next 24 hours."""
    broker.now = utc(now)
    add_bars(broker, timeframe=D1, count=500, move=0.005)

    answer = compose(direction="long", timeframe="D1", horizon=1, commission_bps_per_side=0.3, detail="full")

    forecast, reach = answer["forecast"], 1.587 * answer["typical_move_pct"] / 100  # In 90% of all cases.
    assert forecast["upper_price"] / forecast["price"] - 1 == pytest.approx(reach, rel=0.02)
    assert 1 - forecast["lower_price"] / forecast["price"] == pytest.approx(reach, rel=0.02)
    assert not {"lower_price", "upper_price"} & answer["forecast_points"][-1].keys()


def test_the_forecast_starts_at_the_price_of_the_plan(market):
    """Seen from the last complete bar, it would look like a way back to where that one closed."""
    market.quote(1.1044, 1.1045)
    running = market.bars["EURUSD", H1]
    running["close"][-1] = running["high"][-1] = 1.1044

    answer = compose(direction="long")

    assert answer["entry"] == 1.1045
    assert answer["forecast"]["price"] == pytest.approx(1.1044, abs=0.0002)


def test_a_plan_does_without_the_forecast_if_it_fails(market, monkeypatch):
    def fail(request):
        raise RuntimeError("no such model")

    monkeypatch.setattr("mtdata.core.forecast.forecast_generate", fail)

    answer = compose(direction="long")

    assert answer["order_ready"] is True
    assert "forecast" not in answer
    assert "no such model" in next(row["message"] for row in answer["warnings"] if row["code"] == "no_forecast")


def test_odds_of_near_exits_are_numbers_and_never_zero(market):
    answer = compose(direction="long")

    assert answer["prob_tp_first"] + answer["prob_sl_first"] + answer["prob_no_hit"] == pytest.approx(1.0)
    # The spread has to be earned first, so the stop is nearer than the target.
    assert 0.25 < answer["prob_tp_first"] < answer["prob_sl_first"] < 0.4
    # Without costs, the target would have to come first in half of the trades that reach an exit.
    assert 0.5 < answer["breakeven_win_rate"] < 0.52
    assert "odds" not in answer


def test_the_numbers_are_those_of_the_tools_for_volatility_and_exits(market):
    from mtdata.core.forecast import (
        forecast_barrier_prob,
        forecast_volatility_estimate,
    )

    answer = compose(direction="long")
    same = {"symbol": "EURUSD", "timeframe": "H1", "horizon": 12, "__cli_raw": True}
    usual = forecast_volatility_estimate(**same)
    exits = {"kind": "tp_sl", "unit": "price", **{name: answer["order"][name] for name in ("take_profit", "stop_loss")}}
    odds = forecast_barrier_prob(**same, direction="long", barrier=exits, detail="full")["odds_without_trend"]

    assert answer["typical_move_pct"] == pytest.approx(100 * usual["volatility_horizon"], abs=0.001)
    assert {name: answer[name] for name in odds} == pytest.approx(odds, abs=0.01)


def test_odds_of_far_exits_come_from_the_past(market):
    answer = compose(direction="long", take_profit_pct=0.7, stop_loss_pct=1.5)

    assert "prob_tp_first" not in answer
    assert "as far as the target (2.0 typical moves) in about 5%" in answer["odds"]
    assert "as far as the stop (4.3) in less than 1%" in answer["odds"]


def test_the_commission_comes_from_the_deals_of_the_account(market):
    market.commission = 5.5  # USD per lot, which is worth 110,000 USD: half a basis point.
    for _ in range(3):
        market.traded("2026-12-20 10:00", 1.0)

    costs = compose(direction="long", detail="full")["execution_costs"]

    assert (costs["commission_bps_per_side"], costs["commission_source"]) == (0.5, "account_deals")
    assert costs["slippage_bps_per_side"] == 0.2
    assert costs["round_trip_bps"] == pytest.approx(costs["spread_bps"] + 1.4, abs=0.01)


def test_every_tool_counts_the_same_costs_for_a_trade(market):
    """The barrier tools counted only the spread, much less than the idea and the backtest counted for the same trade."""
    market.commission = 5.5
    market.traded("2026-12-20 10:00", 1.0)
    request = {"symbol": "EURUSD", "direction": "long", "__cli_raw": True}
    barrier = {"unit": "pct", "take_profit": 0.3, "stop_loss": 0.3}

    pair = forecast_barrier_prob(barrier=barrier, detail="full", **request)["trading_costs"]
    search = forecast_barrier_optimize(detail="full", **request)["trading_costs"]
    past = forecast_barrier_backtest(barrier=barrier, steps=5, **request)["trading_costs"]["round_trip_cost_bps"]
    idea = compose(direction="long", detail="full")["execution_costs"]["round_trip_bps"]

    assert idea == pytest.approx(0.91 + 2 * (0.5 + 0.2), abs=0.01) == past
    for costs, name in ((pair, "cost_per_trade_pct"), (search, "cost_per_trade")):
        assert 100 * costs[name] == pytest.approx(idea, abs=0.01)
        assert costs["assumed"] == ["commission", "slippage"]


def test_an_unknown_commission_is_named(market):
    answer = compose(detail="full")

    assert "none could be learned from past deals in EURUSD" in answer["warnings"][0]["message"]
    assert answer["execution_costs"]["commission_source"] == "none_found"
    assert "warnings" not in compose(commission_bps_per_side=0.3)


def test_an_extreme_past_move_is_named(market):
    """The distances of stop and target count it only in part."""
    for price in ("open", "high", "low", "close"):
        market.bars["EURUSD", 16385][price][-30:] *= 1.2
    market.quote(1.32, 1.3201)

    warning, = compose(direction="long", commission_bps_per_side=0.3)["warnings"]

    assert warning["code"] == "extreme_past_move"
    assert warning["message"].startswith("The price moved by +20% at 2026-12-21")
    assert warning["message"].endswith("this one move would dominate the result.")


def test_a_past_moment_is_planned_without_volume_and_order(market):
    rows = market.bars["EURUSD", 16385]
    rows["spread"][:-1000] = 40

    answer = compose(direction="long", as_of="2026-11-05 10:00")

    then = rows[rows["time"] == market.raw(utc("2026-11-05 09:00"))][0]
    assert answer["as_of"] == "2026-11-05T10:00:00Z"
    assert answer["entry"] == pytest.approx(then["close"] + 0.0004, abs=1e-5)
    assert answer["cost_pct_of_risk"] > compose(direction="long")["cost_pct_of_risk"]
    assert answer["order_ready"] is False
    assert not {"order", "volume", "preview", "blockers"} & answer.keys()
    assert "look back" in answer["decision"]


def test_the_removed_template_says_where_the_zones_are_now():
    with pytest.raises(ValidationError, match="template was removed: .*confluence_levels still shows the zones"):
        TradeIdeaComposeRequest(symbol="EURUSD", template="standard")


def test_the_symbol_may_be_written_as_people_do(market):
    answer = compose("eur/usd")

    assert (answer["symbol"], answer["symbol_input"]) == ("EURUSD", "EUR/USD")


def test_a_hidden_symbol_is_shown_only_for_the_plan(market, monkeypatch):
    """Other programs cannot read meanwhile, so they need not wait for the forecast, which takes longest."""
    from mtdata.core.trading import ideas

    symbol, visible, add_forecast = market.symbols["EURUSD"], [], ideas._add_forecast
    monkeypatch.setattr(ideas, "_add_forecast", lambda idea: visible.append(symbol.visible) or add_forecast(idea))
    symbol.visible = False

    answer = compose(direction="long")

    assert answer["order_ready"] is True and "forecast" in answer
    assert (visible, symbol.visible) == ([False], False)


def test_the_value_of_a_hidden_symbol_is_read_once_it_has_a_quote(market, monkeypatch):
    """Without tick values, the past deals would be worth nothing, and the commission would count as unknown."""
    market.commission = 5.5
    market.traded("2026-12-20 10:00", 1.0)
    market.symbols["EURUSD"].visible = False
    read, names = market.symbol_info, ("trade_tick_value", "trade_tick_value_profit", "trade_tick_value_loss")

    def without_values(name):
        info = read(name)
        if info is not None and not info.bid:
            vars(info).update(dict.fromkeys(names, 0.0))
        return info

    monkeypatch.setattr(market, "symbol_info", without_values)

    odds = forecast_barrier_prob(symbol="EURUSD", barrier={"unit": "pct", "take_profit": 0.3, "stop_loss": 0.3}, json=True)
    assert odds["ev_basis"] == "after all costs; commission and slippage are assumed"
    assert compose(direction="long", detail="full")["execution_costs"]["commission_source"] == "account_deals"


@pytest.mark.parametrize("request_, lines", [({"direction": "long"}, 33), ({}, 21)])
def test_the_short_answer_fits_on_a_screen(market, request_, lines):
    text = format_result_minimal(as_client(compose(**request_)))

    assert len(text.splitlines()) <= lines
    assert text.index("decision:") < text.index("entry")


def test_full_detail_shows_what_the_plan_rests_on(market):
    short, full = compose(direction="long"), compose(direction="long", detail="full")

    assert full.keys() - short.keys() == {
        "quote", "data_as_of", "bars_used", "execution_costs", "sizing", "preview", "forecast_points",
    }
    assert full["preview"]["preview_ok"] is True
    # "Repeat the call with --dry-run false to send it." This tool has no such switch.
    assert "dry-run" not in str(full)
    assert len(full["forecast_points"]) == 12


def test_on_netting_accounts_the_position_keeps_its_levels(monkeypatch):
    from tests.trading._broker import Broker

    from ._market import add_bars

    broker = add_bars(Broker(netting=True).add().install(monkeypatch))
    broker.open(BUY, 0.01, 1.1, sl=1.0995)

    answer = compose(direction="long")

    assert answer["order_ready"] is False
    assert answer["blockers"] == ["netting_position_protection_conflict"]
