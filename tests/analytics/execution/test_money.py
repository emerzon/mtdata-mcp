"""What the fills cost in the currency of the account, and as a share of what they traded."""

from __future__ import annotations

import pytest

from mtdata.analytics.trade_costs import account_commission_bps

from ._desk import BUY, SELL, SL, report, rows_of


def _costs(answer):
    return rows_of(answer, "costs", "part")


def test_the_parts_add_up_to_the_total(desk):
    desk.quote_every(1, 60, 1.1, 1.1002)
    for seconds in range(10, 50):
        desk.fill_at(seconds, 1.1003, BUY, volume=0.5, commission=-1.5, fee=-0.25)

    costs = _costs(report())

    # 0.5 lots are 50,000 EUR: half the spread of two pips costs 5 USD, and one pip of slippage as well.
    assert {part: row["amount"] for part, row in costs.items()} == {
        "spread": 200, "slippage": 200, "commission_and_fees": 70, "total": 470,
    }
    assert costs["total"]["bps"] == pytest.approx(470 / (40 * 50_000 * 1.1003) * 10_000, abs=0.01)


def test_fees_of_fills_without_a_quote_count(desk):
    """The old report showed half of the fees then, without a word."""
    desk.quote_every(1, 60)
    for _ in range(30):
        desk.fill_at(20, 1.1001, commission=-0.35)
        desk.fill_at(4_000, 1.1001, commission=-0.35)

    answer = report()

    costs = _costs(answer)
    assert (costs["commission_and_fees"]["amount"], costs["commission_and_fees"]["fills"]) == (21, 60)
    assert costs["spread"]["fills"] == costs["slippage"]["fills"] == 30
    assert "total" not in costs  # Nobody knows it.
    assert answer["fills_without_quote"] == 30
    assert any("30 of 60 fills have no quote" in warning for warning in answer["warnings"])


def test_without_any_quotes_the_fills_are_still_there(desk):
    """The old report said that there were no matching fills."""
    for hour in range(5):
        desk.fill_at(3_600 * 0.5 * hour, 1.1001, commission=-0.5)

    answer = report()

    assert (answer["fills"], answer["status"]) == (5, "no_quotes_for_fills")
    assert "No quotes were found for these 5 fills, so the spread and the slippage of market orders" in answer["message"]
    assert _costs(answer)["commission_and_fees"]["amount"] == 2.5
    assert "warnings" not in answer or not answer["warnings"]


def test_a_large_order_counts_more_than_a_small_one(desk):
    """An average over fills made 0.44 basis points look like 3.5, because of the minimum fee on small orders."""
    desk.quote_every(1, 60)
    for seconds in range(10, 40):
        desk.fill_at(seconds, 1.1001, volume=0.01, commission=-0.5)
    for seconds in range(40, 50):
        desk.fill_at(seconds, 1.1001, volume=1.0, commission=-3.5)

    answer = report(detail="standard")

    fees = _costs(answer)["commission_and_fees"]
    by_symbol, = answer["breakdowns"]["fees_by_symbol"]
    assert fees["bps"] == by_symbol["bps"] == pytest.approx(50 / (10.3 * 110_010) * 10_000, abs=0.001)
    assert by_symbol["per_lot"] == pytest.approx(50 / 10.3, abs=0.001)
    assert (by_symbol["median_fill_bps"], by_symbol["p90_fill_bps"]) == (4.54, 4.54)
    # Tools that simulate trades learn the same commission from these deals.
    learned = account_commission_bps("EURUSD", desk.symbol_info("EURUSD"), desk)
    assert fees["bps"] == pytest.approx(learned, abs=0.001)


def test_micro_lots_are_not_rounded_to_cents(desk):
    """One point of 0.01 lots USDJPY is worth 0.7 cents. MetaTrader's calculator says 1 cent for each fill."""
    desk.add("USDJPY", price=150.0, digits=3, point=0.001, trade_tick_size=0.001, trade_tick_value=0.667,
             currency_profit="JPY")
    desk.order_calc_profit = lambda action, _name, volume, opened, closed: round(
        (closed - opened) * (1 if action == BUY else -1) * volume * 100_000 / 150.0, 2,
    )
    desk.quote_every(1, 60, 149.999, 150.0, name="USDJPY")
    for _ in range(100):
        desk.fill_at(20, 150.001, volume=0.01, name="USDJPY")

    assert _costs(report())["slippage"]["amount"] == pytest.approx(0.67, abs=0.01)


def test_rebates_are_taken_off_and_named(desk):
    desk.quote_every(1, 60)
    desk.fill_at(20, 1.1001, commission=-3.5)
    desk.fill_at(21, 1.1001, commission=0.5)

    answer = report()

    assert (_costs(answer)["commission_and_fees"]["amount"], answer["rebates_in_fees"]) == (3, 0.5)


def test_no_fees_take_one_line(desk):
    desk.quote_every(1, 60).fill_at(20, 1.1001)

    answer = report(detail="standard")

    assert _costs(answer)["commission_and_fees"] == {"part": "commission_and_fees", "fills": 1, "amount": 0, "bps": 0}
    assert "fees_by_symbol" not in answer["breakdowns"]


@pytest.mark.parametrize("bad", [{"commission": float("inf")}, {"fee": "invalid"}, {"fee": True}])
def test_invalid_fees_are_left_out_and_named(desk, bad):
    desk.quote_every(1, 60)
    desk.fill_at(20, 1.1001, commission=-2.0)
    desk.fill_at(21, 1.1001, **bad)

    answer = report()

    fees = _costs(answer)["commission_and_fees"]
    assert (fees["amount"], fees["fills"], "total" in _costs(answer)) == (2, 1, False)
    assert any("no valid commission or fee for 1 of 2 fills" in warning for warning in answer["warnings"])


def test_a_stop_beyond_its_level_costs_money(desk):
    desk.quote_every(1, 60, 1.0995, 1.0996)
    desk.fill_at(20, 1.0995, SELL, entry=1, reason=SL, asked=1.1, volume=1.0)
    desk.fill_at(21, 1.0997, BUY, volume=1.0)

    answer = report()

    assert {row["kind"]: row["amount"] for row in answer["slippage"]} == {"market": 10, "stop": 50}
    assert _costs(answer)["slippage"]["amount"] == 60


def test_commission_in_deals_of_its_own_is_named(desk):
    """Some brokers book it once a day. Without a word, the fees of the fills would look like all there are."""
    desk.quote_every(1, 60).fill_at(20, 1.1001)
    desk.booked(8, -12.5)

    assert any("also booked 12.50 of commission" in warning for warning in report()["warnings"])


def test_amounts_have_the_decimals_of_the_account(desk):
    desk.currency, desk.currency_digits = "BTC", 8
    desk.quote_every(1, 60).fill_at(20, 1.1001, commission=-0.00012345)

    answer = report()

    assert (answer["currency"], _costs(answer)["commission_and_fees"]["amount"]) == ("BTC", 0.00012345)


def test_tick_values_help_where_the_calculator_has_no_answer(desk):
    """Such as for symbols that are not in Market Watch."""
    desk.quote_every(1, 60, 1.1, 1.1002)
    desk.fill_at(20, 1.1003, volume=1.0)
    known = _costs(report())
    desk.order_calc_profit = lambda *_order: None

    assert _costs(report()) == known
    assert (known["spread"]["amount"], known["slippage"]["amount"]) == (10, 10)


def test_without_tick_values_there_is_no_share_of_the_value(desk):
    for name in ("trade_tick_value", "trade_tick_value_profit", "trade_tick_value_loss"):
        setattr(desk.symbols["EURUSD"], name, 0.0)
    desk.quote_every(1, 60).fill_at(20, 1.1001, commission=-1.0)

    fees = _costs(report())["commission_and_fees"]

    assert fees["amount"] == 1 and fees["bps"] is None
