"""trade_risk_analyze finds a volume whose loss at the stop is what the user allows, also for the account as a whole."""

import pytest

from tests.trading._broker import BUY, Broker, codes, place, preview
from tests.trading.test_risk_and_broker_rules import analyze


def _trade_once(broker, commission):
    """One closed trade, from which the commission can be learned."""
    broker.commission = commission
    broker.hit_target(place(volume=0.1, stop_loss=1.09, take_profit=1.11)["position_ticket"])
    broker.quote(1.1, 1.1001)


@pytest.mark.parametrize("pips", [5, 20])
@pytest.mark.parametrize("side", ["long", "short"])
def test_the_loss_at_the_stop_includes_the_commission(broker, pips, side):
    """With a stop of 5 pips and 7 USD per lot, a trade once lost 1.14% of the equity instead of 1%."""
    _trade_once(broker, 3.5)
    entry, sign = (1.1001, 1) if side == "long" else (1.1, -1)
    stop, target = entry - sign * pips / 10_000, entry + sign * 2 * pips / 10_000
    answer = analyze(0.5, direction=side, stop_loss=round(stop, 5), take_profit=round(target, 5))
    trade, size = answer["trade_evaluation"], answer["position_sizing"]
    assert (trade["commission_per_lot"], trade["commission_source"]) == (pytest.approx(7.0, rel=0.02), "account_deals")
    assert trade["reward_risk_ratio"] == pytest.approx((20 * pips - 7) / (10 * pips + 7), rel=0.001)
    assert size["rr_ratio"] == pytest.approx(trade["reward_risk_ratio"], abs=0.005)
    assert "warnings" not in answer

    order = place(volume=size["suggested_volume"], order_type="BUY" if side == "long" else "SELL", stop_loss=round(stop, 5))
    broker.hit_stop(order["position_ticket"], round(stop, 5))
    lost = -sum(deal.profit + deal.commission for deal in broker.deals if deal.position_id == order["position_ticket"])
    assert lost == pytest.approx(size["risk_currency"], rel=0.002)
    assert 0.98 * 0.005 * 10_000 < lost <= 0.005 * 10_000


def test_an_unknown_commission_is_named(broker):
    answer = analyze(direction="long", stop_loss=1.095)
    assert answer["trade_evaluation"]["commission_per_lot"] is None
    warning, = answer["warnings"]
    assert warning["code"] == "commission_unavailable" and "commission_bps_per_side" in warning["message"]
    assert answer["candidate_valid"] is True


@pytest.mark.parametrize("known", [False, True])
def test_a_commission_that_the_user_names_counts(broker, known):
    """A new account has no deals to learn it from, and nobody could tell the tool."""
    if known:
        _trade_once(broker, 3.5)
    answer = analyze(1, direction="long", stop_loss=1.0951, commission_bps_per_side=2)
    trade, size = answer["trade_evaluation"], answer["position_sizing"]
    assert (trade["commission_per_lot"], trade["commission_source"]) == (pytest.approx(4 / 10_000 * 110_010, rel=1e-3), "explicit")
    # 50 pips and 44 USD of commission are 544 USD for one lot. Without the commission, 1.09% would be at risk.
    assert size["risk_currency"] == pytest.approx(size["suggested_volume"] * 544, rel=0.001)
    assert 0.97 < size["risk_pct"] <= 1.0
    assert "commission_unavailable" not in codes(answer)


def test_a_commission_that_nobody_can_convert_is_named(broker):
    """The advice was to name a commission, although that had been done."""
    broker.add("EURUSD", price=1.1, trade_tick_value=0.0, trade_tick_value_profit=0.0, trade_tick_value_loss=0.0)
    warning, = analyze(None, direction="long", stop_loss=1.095, commission_bps_per_side=2)["warnings"]
    assert (warning["code"], warning["message"]) == (
        "commission_unavailable",
        "Your commission is not counted, because the broker does not say what a tick of EURUSD is worth.",
    )


def test_a_year_of_deals_is_read_once_an_hour(broker, monkeypatch):
    _trade_once(broker, 3.5)
    reads, read = [], broker.history_deals_get
    monkeypatch.setattr(broker, "history_deals_get", lambda *args, **options: reads.append(options) or read(*args, **options))
    for _ in range(3):
        analyze(direction="long", stop_loss=1.095)
    assert reads == [{"group": "EURUSD"}]
    broker.login = 2  # Another account can pay another commission.
    analyze(direction="long", stop_loss=1.095)
    assert len(reads) == 2
    broker.wait(3_601)
    analyze(direction="long", stop_loss=1.095)
    assert len(reads) == 3


@pytest.mark.parametrize("risk_pct, volume, wanted", [(1.0, 2.0, None), (4.25, 6.06, 8.5)])
def test_a_trade_leaves_the_account_in_good_shape(broker, risk_pct, volume, wanted):
    """8.5 lots were proposed without a word. They took 9,945 of 10,000 USD as margin, and the stop would have cost 425."""
    answer = analyze(risk_pct, direction="long", stop_loss=1.0996)
    size = answer["position_sizing"]
    assert (size["suggested_volume"], size.get("unconstrained_volume")) == (volume, wanted)
    assert any("margin call" in note for note in size["sizing_notes"]) is (wanted is not None)
    shown = preview(volume=volume, stop_loss=1.0996)
    assert shown["margin_required"] == size["margin_required"]
    assert not any(code.startswith("margin_") for code in codes(shown))


def test_the_free_margin_covers_the_loss_at_a_wide_stop(broker):
    """The margin alone would allow 10 lots, but their stop would cost all of the equity, and 2,200 USD are taken as margin."""
    broker.leverage = 500
    size = analyze(100.0, direction="long", stop_loss=1.0901)["position_sizing"]
    assert (size["suggested_volume"], size["unconstrained_volume"]) == (8.19, 10.0)
    assert 10_000 - size["margin_required"] >= size["risk_currency"] > 0.99 * (10_000 - size["margin_required"])


def test_a_volume_that_needs_more_margin_than_there_is_gets_an_error(broker):
    answer = analyze(6.0, direction="long", stop_loss=1.0996)
    assert (answer["candidate_valid"], answer["error_code"]) == (False, "insufficient_free_margin")
    assert answer["position_sizing_error"]["affordable_volume"] == 6.06
    assert answer["position_sizing"]["suggested_volume"] == 0


@pytest.mark.parametrize("risk_pct, volume, wanted", [(0.25, 0.5, None), (1.0, 1.21, 2.0)])
def test_if_the_margin_is_stressed_already_a_trade_does_not_make_it_critical(broker, risk_pct, volume, wanted):
    """With 1% instead of 0.25%, the answer was that even the smallest volume would leave too little free margin."""
    broker.margin = 7_000.0  # The margin level is 143%. At 120%, it is critical.
    size = analyze(risk_pct, direction="long", stop_loss=1.0996)["position_sizing"]
    assert (size["suggested_volume"], size.get("unconstrained_volume")) == (volume, wanted)
    assert "margin_critical_after" not in codes(preview(volume=volume, stop_loss=1.0996))
    if wanted:
        assert "margin_critical_after" in codes(preview(volume=volume + 0.01, stop_loss=1.0996))


def test_if_no_volume_leaves_enough_margin_that_is_an_error(broker):
    broker.margin = 8_330.0
    answer = analyze(0.05, direction="long", stop_loss=1.0996)
    assert answer["error_code"] == "insufficient_free_margin"
    assert "Even the smallest volume" in answer["error"] and "affordable_volume" not in answer["position_sizing_error"]


@pytest.mark.parametrize("setting, value", [
    ("MAX_RISK_PCT_OF_EQUITY", "0.7"), ("MAX_RISK_PCT_OF_FREE_MARGIN", "0.7"), ("MAX_VOLUME", "0.3"),
    ("MAX_TOTAL_EXPOSURE_LOTS", "0.6"), ("MIN_MARGIN_LEVEL_PCT", "2000"),
])
def test_the_proposed_volume_is_the_largest_that_the_limits_allow(broker, limits, setting, value):
    """Only the limits for one order were known. Of the others, trade_place told after the plan was made."""
    broker.open(BUY, 0.1, sl=1.095)
    limits(**{setting: value})
    answer = analyze(4.0, direction="long", stop_loss=1.095)
    size = answer["position_sizing"]
    assert answer["candidate_valid"] is True and size["unconstrained_volume"] == 0.78
    assert any(f"MTDATA_TRADE_{setting}" in note for note in size["sizing_notes"])
    volume = size["suggested_volume"]
    assert preview(volume=round(volume + 0.01, 2), stop_loss=1.095)["error_code"] == "trade_guardrail_blocked"
    assert place(volume=volume, stop_loss=1.095)["success"] is True


def test_if_no_volume_passes_a_limit_it_is_named(broker, limits):
    limits(MAX_RISK_PCT_OF_EQUITY="0.7")
    ticket = broker.open(BUY, 0.1)
    answer = analyze(direction="long", stop_loss=1.095)
    assert (answer["success"], answer["error_code"]) == (False, "guardrail_volume_block")
    assert f"Position {ticket} (EURUSD) has no stop loss" in answer["error"]
    assert answer["position_sizing"]["suggested_volume"] == 0

    broker.positions.clear()
    broker.open(BUY, 0.14, sl=1.095)  # That is all of the 0.7%, and the smallest trade risks 0.05% more.
    answer = analyze(direction="long", stop_loss=1.095)
    assert "would lose 0.75% of the equity" in answer["error"] and "MAX_RISK_PCT_OF_EQUITY allows 0.7%" in answer["error"]
    assert "does not help to risk less" in answer["remediation"]


def test_an_order_that_waits_does_not_count_as_a_reduction(monkeypatch, limits):
    """On a netting account, a sale at the market reduces the position. A waiting one can be filled when that is gone."""
    broker = Broker(netting=True).add().install(monkeypatch)
    limits(MAX_RISK_PCT_OF_EQUITY="0.7")
    broker.open(BUY, 0.5)  # Without a stop, so nothing may be added.
    assert analyze(5.0, direction="short", stop_loss=1.11)["position_sizing"]["suggested_volume"] == 0.5
    assert analyze(5.0, direction="short", entry=1.105, stop_loss=1.115)["error_code"] == "guardrail_volume_block"
    assert preview(volume=0.01, order_type="SELL_LIMIT", price=1.105, stop_loss=1.115)["error_code"] == "trade_guardrail_blocked"


def test_a_position_that_the_price_has_carried_beyond_its_stop_is_named(broker):
    ticket = broker.open(BUY, 0.1, 1.11, sl=1.105)
    broker.open(BUY, 0.1, sl=1.095)
    risk = analyze(None)["scoped_risk"]
    assert (risk["overall_risk_status"], risk["tickets_beyond_stop_loss"]) == ("unlimited", [ticket])
    assert risk["tickets_without_stop_loss"] == []


@pytest.mark.parametrize("stop, status, level", [(0.0, "unlimited", "unlimited"), (1.095, "partial", "unknown")])
def test_positions_in_other_symbols_do_not_hide_that_one_here_has_no_stop(broker, stop, status, level):
    """With a symbol, "unlimited" became "partial" as soon as there was a position in another one."""
    broker.add("GBPUSD", price=1.3)
    broker.open(BUY, 0.01, 1.3, symbol="GBPUSD")
    ticket = broker.open(BUY, 0.01, sl=stop)
    answer = analyze(None)
    risk = answer["scoped_risk"]
    assert (risk["overall_risk_status"], risk["quantified_risk_level"]) == (status, level)
    assert risk["tickets_without_stop_loss"] == ([] if stop else [ticket])
    assert "1 open position(s) exist on other symbols, 1 of them without a stop loss" in answer["scope_warning"]
