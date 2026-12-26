"""Every simulated trade is charged what it would have cost at this broker."""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.analytics.trade_costs import (
    PricedTrades,
    SpreadUnavailable,
    TradeCostModel,
    account_commission_bps,
    nightly_financing_bps,
    nights_held,
)
from mtdata.utils.strategy_execution import SimulatedTrade

from ._broker import HOUR, MONDAY, Broker, bars_from

BARS = bars_from(np.full(10, 100.0))


def _trade(direction, entry, leave, exit_at="open"):
    return SimulatedTrade(direction, entry, leave, 100.0, 100.0, "test", exit_at)


def _model(broker, **settings):
    settings = {"slippage_bps": 0.0, "commission_bps_per_side": 0.0, **settings}
    return TradeCostModel("TEST", "H1", broker.bars, gateway=broker, **settings)


def _spreads(broker, *trades):
    return _model(broker).price(list(trades))[0].spread_bps


def test_buyers_pay_the_spread_at_entry_and_sellers_at_exit():
    # Bars hold bid prices: only the purchase happens at the ask.
    broker = Broker(BARS, spread_bps=np.arange(10.0))
    assert _spreads(broker, _trade(1, 2, 5), _trade(-1, 2, 5)) == pytest.approx([2.0, 5.0])


def test_a_seller_who_exits_at_a_close_pays_the_next_opening_spread():
    broker = Broker(BARS, spread_bps=np.arange(10.0))
    assert _spreads(broker, _trade(-1, 2, 5, "close")) == pytest.approx([6.0])
    # After the last bar, the opening of the exit bar is the closest one known.
    assert _spreads(broker, _trade(-1, 2, 9, "close")) == pytest.approx([9.0])


def test_an_exit_inside_a_bar_uses_the_spread_from_the_middle_of_the_bar():
    broker = Broker(BARS, spread_bps=1.0)
    broker.quotes.append((MONDAY + 5.6 * HOUR, 100.0, 100.4))
    assert _spreads(broker, _trade(-1, 2, 5, "inside")) == pytest.approx([40.0])


def test_trades_without_a_quote_pay_the_average_of_the_others():
    broker = Broker(BARS, spread_bps=np.arange(10.0))
    del broker.quotes[4]
    model = _model(broker)
    priced, other = model.price([_trade(1, 2, 3), _trade(1, 4, 5)], [_trade(1, 6, 7)])
    # Both lists share the quotes, so neither gets a cheaper estimate.
    assert priced.spread_bps == pytest.approx([2.0, 4.0])
    assert priced.quoted.tolist() == [True, False]
    assert other.spread_bps == pytest.approx([6.0])
    described = model.describe(priced)
    assert (described["trades_priced_from_quotes"], described["trades_at_average_spread"]) == (1, 1)
    assert model.quality(priced) == "mixed"
    assert model.quality(other) == "observed"


@pytest.mark.parametrize("quoted, trades, quality", [(1, 8, "estimated"), (4, 8, "mixed"), (9, 40, "estimated"), (10, 40, "mixed")])
def test_a_few_quotes_are_not_enough_to_know_the_usual_spread(quoted, trades, quality):
    broker = Broker(bars_from([100.0] * 60), spread_bps=2.0)
    broker.quotes = [quote for quote in broker.quotes if quote[0] >= MONDAY + (trades - quoted) * HOUR]
    model = _model(broker)
    priced, = model.price([_trade(1, bar, bar + 1) for bar in range(trades)])
    assert (int(priced.quoted.sum()), model.quality(priced)) == (quoted, quality)
    warned = any(f"only {quoted} of {trades} trades" in note for note in model.warnings(priced))
    assert warned is (quality == "estimated")


def test_a_given_spread_is_charged_without_asking_the_broker():
    broker = Broker(BARS, spread_bps=5.0)
    model = _model(broker, spread_bps=1.5, slippage_bps=0.25, commission_bps_per_side=0.5)
    priced, = model.price([_trade(1, 2, 5), _trade(-1, 5, 6)])
    assert not broker.quote_requests
    assert priced.cost_bps == pytest.approx([3.0, 3.0])
    assert model.quality(priced) == "user_assumption"
    assert model.describe(priced)["spread_source"] == "explicit"


@pytest.mark.parametrize("bar_spread, tick, expected, source", [
    (30, None, 30.0, "average_bar_spread"),
    (30, SimpleNamespace(bid=99.75, ask=100.25), 50.0, "current_quote"),
    (0, SimpleNamespace(bid=99.75, ask=100.25), 50.0, "current_quote"),
])
def test_a_broker_without_past_quotes_gives_an_estimate_that_is_labelled(bar_spread, tick, expected, source):
    # One point is 1 bp of the price. Bars store their lowest spread, so the wider value counts.
    broker = Broker(BARS.assign(spread=bar_spread))
    broker.tick = tick
    model = _model(broker)
    priced, = model.price([_trade(1, 2, 5)])
    assert priced.spread_bps == pytest.approx([expected])
    assert model.describe(priced)["spread_source"] == source
    assert model.quality(priced) == "estimated"
    assert "no past quotes" in model.warnings(priced)[0]


def test_results_are_refused_when_no_spread_is_known():
    with pytest.raises(SpreadUnavailable) as raised:
        _model(Broker(BARS)).price([_trade(1, 2, 5)])
    assert raised.value.payload["error_code"] == "cost_model_unavailable"
    assert "spread_bps" in raised.value.payload["remediation"]
    # Without trades there is nothing to charge.
    assert _model(Broker(BARS)).price([])[0].cost_bps.size == 0


def _epoch(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize("entry, leave, triple_day, nights", [
    ("2024-01-02T10:00", "2024-01-02T20:00", 3, 0),  # within one Tuesday
    ("2024-01-02T10:00", "2024-01-03T10:00", 3, 1),
    ("2024-01-03T10:00", "2024-01-04T10:00", 3, 3),  # Wednesday night pays for the weekend
    ("2024-01-05T10:00", "2024-01-08T10:00", 3, 1),  # Friday night only
    ("2024-01-05T10:00", "2024-01-08T10:00", 5, 3),  # shares: Friday night is the triple one
    ("2024-01-01T00:00", "2024-01-15T00:00", 3, 14),
    ("2024-01-01T00:00", "2024-01-15T00:00", 5, 14),
    ("2024-01-05T10:00", "2024-01-08T10:00", 7, 3),  # crypto pays every night
    ("2024-01-05T10:00", "2024-01-09T10:00", 0, 5),  # a triple night on the weekend, which is free otherwise
    ("2024-01-02T10:00", "2024-01-02T10:00", 3, 0),
])
def test_nights_are_counted_the_way_the_broker_charges_them(entry, leave, triple_day, nights):
    assert nights_held(np.array([_epoch(entry)]), np.array([_epoch(leave)]), triple_day).tolist() == [nights]


@pytest.mark.parametrize("contract, expected", [
    ({"swap_mode": 0}, (0.0, 0.0)),
    ({"swap_mode": 1}, (0.5, -0.2)),  # points of 0.01 at a price of 200
    ({"swap_mode": 2, "currency_profit": "TST"}, (0.5, -0.2)),  # money per lot of 100 units at 200
    ({"swap_mode": 3, "currency_margin": "TST"}, (100.0, -40.0)),  # units of the traded asset per lot
    ({"swap_mode": 4, "trade_tick_value": 2.0}, (0.25, -0.1)),  # account money per lot worth 40,000
    ({"swap_mode": 5}, (1.0 / 3.6, -0.4 / 3.6)),  # percent per year
])
def test_overnight_rates_are_understood_in_every_unit(contract, expected):
    info = Broker(BARS, **{"swap_long": -1.0, "swap_short": 0.4, **contract}).info
    assert tuple(nightly_financing_bps(info, 200.0).values()) == pytest.approx(expected)


@pytest.mark.parametrize("quoted", [
    {"symbol_info": {"bid": 1_000.0}},
    {"tick": SimpleNamespace(bid=1_000.0, ask=1_000.5)},
    {},  # A symbol that was hidden has no quote for a moment, but its newest bar has the price.
])
@pytest.mark.parametrize("contract", [{"swap_mode": 1}, {"swap_mode": 4, "trade_tick_value": 1.0}])
def test_rates_of_today_are_shares_of_the_price_of_today(quoted, contract):
    """Divided by the price at the end of an old test period, every night cost ten times as much as it does."""
    history = bars_from(np.linspace(80.0, 1_000.0, 400))
    broker = Broker(history, spread_bps=0.0, swap_long=-10.0, swap_short=-10.0, **contract, **quoted.get("symbol_info", {}))
    broker.tick = quoted.get("tick")
    now, long_ago = (
        TradeCostModel("TEST", "H1", history.iloc[:count], gateway=broker).financing_bps_per_night for count in (400, 10)
    )
    assert long_ago == now
    # Ten points of 0.01 at a price of 1,000, or ten units of money for a lot worth 100,000 of them.
    assert now["long"] == pytest.approx(1.0)


def test_unknown_overnight_rates_only_matter_to_trades_held_overnight():
    broker = Broker(bars_from(np.full(40, 100.0)), spread_bps=1.0, swap_mode=2, trade_contract_size=None)
    model = _model(broker)
    same_day, overnight = model.price([_trade(1, 2, 5)], [_trade(1, 2, 30)])
    assert model.complete(same_day)
    assert not model.warnings(same_day)
    assert not model.complete(overnight)
    assert "no financing" in model.warnings(overnight)[0]
    assert model.describe(overnight)["financing_source"] == "unavailable"


def test_financing_follows_the_direction_and_can_be_left_out():
    broker = Broker(bars_from(np.full(40, 100.0)), spread_bps=0.0, swap_mode=1, swap_long=-2.0, swap_short=1.0)
    trades = [_trade(1, 2, 30), _trade(-1, 2, 30), _trade(1, 2, 5)]
    priced, = _model(broker).price(trades)
    # Two points a night cost the buyer 2 bps; the seller is paid 1 bp.
    assert priced.financing_bps == pytest.approx([2.0, -1.0, 0.0])
    assert priced.cost_bps == pytest.approx([2.0, -1.0, 0.0])
    without = _model(broker, include_financing=False)
    free, = without.price(trades)
    assert free.financing_bps == pytest.approx([0.0, 0.0, 0.0])
    assert without.describe(free)["financing_source"] == "excluded"


def _deal(volume, price, commission, *, symbol="TEST", kind=0, fee=0.0):
    return SimpleNamespace(symbol=symbol, type=kind, volume=volume, price=price, commission=commission, fee=fee)


def test_commission_is_learned_from_the_accounts_own_deals():
    broker = Broker(BARS, spread_bps=0.0)
    broker.deals = [
        _deal(1.0, 100.0, -0.5),  # one lot is worth 10,000
        _deal(3.0, 100.0, -1.0, kind=1, fee=-0.5),
        _deal(9.0, 100.0, -99.0, symbol="OTHER"),
        _deal(0.0, 0.0, 500.0, kind=2),  # a deposit
    ]
    assert account_commission_bps("TEST", broker.info, broker) == pytest.approx(0.5)
    model = _model(broker, commission_bps_per_side=None)
    priced, = model.price([_trade(1, 2, 5)])
    assert priced.cost_bps == pytest.approx([1.0])
    assert model.describe(priced)["commission_source"] == "account_deals"
    assert not model.warnings(priced)


def test_commission_is_learned_where_the_broker_gives_no_general_tick_value():
    """Other tools use its tick value for profits then, so the same deals must not count as free of charge here."""
    broker = Broker(BARS, spread_bps=0.0)
    broker.deals = [_deal(1.0, 100.0, -0.5)]
    broker.info.trade_tick_value_profit, broker.info.trade_tick_value = broker.info.trade_tick_value, 0.0

    assert account_commission_bps("TEST", broker.info, broker) == pytest.approx(0.5)


@pytest.mark.parametrize("deals, contract", [
    ([], {}),
    ([_deal(1.0, 100.0, -0.5, symbol="OTHER")], {}),
    ([_deal(1.0, 100.0, -0.5)], {"trade_tick_value": 0.0}),  # The broker does not say what a lot is worth.
])
def test_costs_are_not_complete_if_the_commission_is_unknown(deals, contract):
    broker = Broker(BARS, spread_bps=0.0, **contract)
    broker.deals = deals
    model = _model(broker, commission_bps_per_side=None)
    priced, = model.price([_trade(1, 2, 5)])
    described = model.describe(priced)
    assert (described["commission_source"], described["commission_bps_per_side"], described["complete"]) == ("none_found", 0.0, False)
    warning, = model.warnings(priced)
    assert warning["code"] == "commission_unavailable"
    assert warning["message"].startswith("No commission is charged, because none could be learned from past deals in TEST")
    assert "commission_bps_per_side to what your broker charges, or to 0" in warning["message"]
    # Whoever says that there is none knows it.
    known = _model(broker, commission_bps_per_side=0.0)
    assert known.complete(priced) and not known.warnings(priced)


def test_public_symbol_names_reach_the_brokers_own_symbol():
    broker = Broker(BARS, spread_bps=3.0, name="EURUSD", swap_mode=1)
    model = TradeCostModel("EUR/USD", "H1", broker.bars, gateway=broker)
    assert model.price([_trade(1, 2, 5)])[0].spread_bps == pytest.approx([3.0])
    assert model.financing_bps_per_night is not None


def _priced(trades, *, spread=0.0, financing=0.0, fixed=0.0):
    count = len(trades)
    return PricedTrades(
        trades, np.full(count, spread), np.ones(count, dtype=bool), np.full(count, financing), np.ones(count), fixed
    )


def test_the_account_is_valued_at_every_close_with_costs_from_the_start():
    closes = np.array([100.0, 90.0, 110.0, 120.0, 120.0, 120.0])
    priced = _priced([SimulatedTrade(1, 1, 3, 100.0, 120.0, "test")], spread=60.0, financing=30.0, fixed=40.0)
    # Entry costs of 1% count at once, the financing of 0.3% over the three steps of the trade.
    assert priced.equity_at_closes(closes) == pytest.approx([1.0, 1 - 0.1 - 0.01 - 0.001, 1.1 - 0.01 - 0.002, 1.187, 1.187, 1.187])
    assert priced.net_returns == pytest.approx([0.187])
    assert priced.equity_at_closes(closes, 1) == pytest.approx(priced.equity_at_closes(closes)[1:])


def test_trades_compound_and_a_missing_close_keeps_the_last_value():
    closes = np.array([100.0, 110.0, np.nan, 121.0, 133.1])
    priced = _priced([
        SimulatedTrade(1, 0, 3, 100.0, 121.0, "test"),
        SimulatedTrade(-1, 3, 4, 121.0, 133.1, "test", "close"),
    ])
    equity = priced.equity_at_closes(closes)
    assert equity == pytest.approx([1.0, 1.1, 1.1, 1.21, 1.21 * 0.9])
    assert equity[-1] == pytest.approx(np.prod(1.0 + priced.net_returns))


def test_no_trade_can_lose_more_than_the_account():
    priced = _priced([SimulatedTrade(-1, 0, 2, 100.0, 350.0, "test")])
    assert priced.gross_returns == pytest.approx([-2.5])
    assert priced.net_returns == pytest.approx([-0.999])
    assert priced.equity_at_closes(np.array([300.0, 350.0, 350.0])).min() == pytest.approx(0.001)
