"""VaR of a book whose markets keep different hours, or of which one trades no more."""

from tests._terminal import DAY
from tests.trading._prices import (
    CODES,
    add_prices,
    all_hours,
    stock_hours,
    value_at_risk,
)


def _hold(broker, name, volume, price, hours, *, until="2026-12-23 00:00", timeframe="H1", first="2026-08-31 00:00", **moves):
    """Open a position in a market with random prices until some day."""
    broker.add(name, price=price, trade_contract_size=1.0)
    broker.open(0, volume, price, symbol=name)
    add_prices(broker, name, timeframe, first, until, hours, **moves)


def test_a_symbol_that_trades_no_more_is_left_out_and_named(broker):
    """One share of a halted stock once took the volatility of all other positions back to its last day."""
    _hold(broker, "BTCUSD", 1.0, 60_000.0, all_hours)
    alone = value_at_risk(timeframe="H1")
    _hold(broker, "TSLA", 1.0, 400.0, stock_hours, until="2026-11-20 00:00")

    answer = value_at_risk(timeframe="H1")

    assert answer["summary"]["var"] == alone["summary"]["var"]
    assert answer["summary"]["positions"] == 1
    assert answer["omitted_symbols"] == ["TSLA"]
    assert "omitted_symbols" not in alone
    first = answer["warnings"][0]
    assert "TSLA" in first and "2026-11-19" in first and "400 USD" in first
    assert "unusable_marks" not in answer or not answer["unusable_marks"]


def test_a_market_on_holiday_still_counts(broker):
    """It was closed for as long before."""
    _hold(broker, "BTCUSD", 1.0, 60_000.0, all_hours)
    _hold(broker, "BABA", 1.0, 100.0, stock_hours, until="2026-12-15 00:00")
    rows = broker.bars["BABA", CODES["H1"]]
    since = rows["time"] - rows["time"][100]
    broker.bars["BABA", CODES["H1"]] = rows[(since < 0) | (since > 12 * DAY)]

    answer = value_at_risk(timeframe="H1")
    assert answer["summary"]["positions"] == 2
    assert "omitted_symbols" not in answer
