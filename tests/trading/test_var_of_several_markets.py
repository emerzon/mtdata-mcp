"""VaR of a book whose markets keep different hours, or of which one trades no more."""

import pytest

import mtdata.core.analytics  # noqa: F401  # Registers portfolio_risk_decompose.
from mtdata.analytics.portfolio_risk import _from_a_closed_market
from tests._terminal import DAY, utc
from tests.core._terminal import json_answer
from tests.trading._prices import (
    CODES,
    add_prices,
    all_hours,
    by_pause,
    forex_hours,
    index_hours,
    stock_hours,
    value_at_risk,
)


def _hold(broker, name, volume, price, hours, *, until="2026-12-23 00:00"):
    """Open a position in a market with random hourly prices until some day."""
    broker.add(name, price=price, trade_contract_size=1.0)
    broker.open(0, volume, price, symbol=name)
    add_prices(broker, name, "H1", "2026-11-02 00:00", until, hours)


def test_a_symbol_that_trades_no_more_is_left_out_and_named(broker):
    """One share of a halted stock once took the volatility of all other positions back to its last day."""
    _hold(broker, "BTCUSD", 1.0, 60_000.0, all_hours)
    alone = value_at_risk(timeframe="H1")
    _hold(broker, "TSLA", 1.0, 400.0, stock_hours, until="2026-11-20 00:00")
    broker.symbols["TSLA"].last_quote = utc("2026-11-19 20:59")

    answer = value_at_risk(timeframe="H1")

    assert answer["summary"]["var"] == alone["summary"]["var"]
    assert answer["summary"]["positions"] == 1
    assert answer["omitted_symbols"] == ["TSLA"]
    assert "omitted_symbols" not in alone
    first = answer["warnings"][0]
    assert "TSLA" in first and "2026-11-19" in first and "400 USD" in first
    assert "unusable_marks" not in answer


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


@pytest.mark.parametrize(("now", "timeframe", "horizon", "said"), [
    ("2026-12-16 10:20", "H1", 1, "1 H1 bar, 1h 0m until 2026-12-16T11:00Z, 40m 0s from now"),
    # The figures cover a whole day, although most of it is over.
    ("2026-12-16 20:30", "D1", 1, "1 D1 bar, 1d 0h until 2026-12-16T22:00Z, 1h 30m from now"),
    ("2026-12-18 22:20", "H1", 1, "1 H1 bar, 2d 1h until 2026-12-20T23:00Z, 2d 0h from now"),
    ("2026-12-18 22:20", "D1", 1, "1 D1 bar, 3d 0h until 2026-12-21T22:00Z, 2d 23h from now"),
    ("2026-12-11 22:20", "D1", 5, "5 D1 bars, 7d 0h until 2026-12-18T22:00Z, 6d 23h from now"),
    ("2026-12-18 22:20", "D1", 5, "5 D1 bars, 10d 0h until 2026-12-28T22:00Z, 9d 23h from now"),  # Christmas is a Friday.
])
def test_the_holding_period_contains_the_weekend(broker, now, timeframe, horizon, said):
    """One bar of EURUSD on a Friday evening once was "1 H1 bar", like at any other time."""
    broker.now = utc(now)
    broker.add("EURUSD", price=1.1)
    broker.open(0, 0.1, 1.1)
    add_prices(broker, "EURUSD", timeframe, "2024-01-01 00:00", "2026-12-23 00:00", forex_hours)
    answer = value_at_risk(timeframe=timeframe, horizon_bars=horizon, lookback=600)
    assert answer["summary"]["holding_period"] == said
    assert "warnings" not in answer


@pytest.mark.parametrize(("timeframe", "said"), [
    ("H1", "1 H1 bar, 3d 1h until 2026-12-27T23:00Z, 3d 0h from now"),
    ("D1", "1 D1 bar, 4d 0h until 2026-12-28T22:00Z, 3d 23h from now"),
])
def test_the_holding_period_contains_christmas(broker, timeframe, said):
    """It ended in the middle of the night, although the figures contained the price gap after the holiday."""
    broker.now = utc("2026-12-24 22:10")
    broker.add("EURUSD", price=1.1, last_quote="2026-12-24 21:59")
    broker.open(0, 0.1, 1.1)
    add_prices(broker, "EURUSD", timeframe, "2024-01-01 00:00", "2026-12-24 22:00", forex_hours)
    answer = value_at_risk(timeframe=timeframe, lookback=600)
    assert answer["summary"]["holding_period"] == said


@pytest.mark.parametrize("closed", ["19:00", "22:00"])
def test_after_an_early_close_the_estimate_covers_the_holiday(broker, closed):
    """The next hour of an index seemed to end on Christmas Eve, and its loss was a tenth of that over the holiday."""
    broker.now = utc("2026-12-25 14:00")
    broker.add("US500", price=7_300.0, trade_contract_size=1.0, last_quote=f"2026-12-24 {closed}")
    broker.open(0, 1.0, 7_300.0, symbol="US500")
    add_prices(broker, "US500", "H1", "2026-09-07 00:00", f"2026-12-24 {closed}", index_hours,
               moves=by_pause(usual=0.001, night=0.001, weekend=0.01))
    summary = value_at_risk(timeframe="H1", lookback=1_500)["summary"]
    assert "until 2026-12-28T00:00Z" in summary["holding_period"]
    assert summary["var"] == pytest.approx(0.01 * 7_300, rel=0.1)


def test_a_holiday_last_week_does_not_move_the_end(broker):
    """On the Monday after one, the next hour of a US stock seemed to end on Friday."""
    broker.now = utc("2026-12-14 21:05")  # Five minutes after the close in New York.
    _hold(broker, "TSLA", 10.0, 400.0, stock_hours)
    rows = broker.bars["TSLA", CODES["H1"]]
    broker.bars["TSLA", CODES["H1"]] = rows[rows["time"] // DAY != utc("2026-12-07 00:00") // DAY]
    said = value_at_risk(timeframe="H1")["summary"]["holding_period"]
    assert said.startswith("1 H1 bar, 18h 0m until 2026-12-15T15:00Z")


def test_a_market_that_trades_on_is_named_with_the_time_that_the_estimate_covers(broker):
    """On a Saturday, the figures for EURUSD and BTCUSD cover two days, although the answer said one hour."""
    broker.now = utc("2026-12-19 12:00")
    _hold(broker, "EURUSD", 0.1, 1.1, forex_hours)
    broker.symbols["EURUSD"].last_quote = utc("2026-12-18 21:59")
    _hold(broker, "BTCUSD", 1.0, 60_000.0, all_hours)
    answer = value_at_risk(timeframe="H1", lookback=700)
    assert answer["summary"]["holding_period"].startswith("1 H1 bar, 2d 1h until 2026-12-20T23:00Z")
    warning, = answer["warnings"]
    assert warning.startswith("BTCUSD also trades while others are closed.")
    assert "2026-12-18T22:00Z" in warning and "2026-12-20T23:00Z" in warning


def _two_markets(broker, now="2026-12-19 12:00", last_quote="2026-12-18 21:59"):
    """A pair and a coin, on a Saturday."""
    broker.now = utc(now)
    _hold(broker, "EURUSD", 10_000.0, 1.1, forex_hours)
    broker.symbols["EURUSD"].last_quote = utc(last_quote)
    _hold(broker, "BTCUSD", 0.1, 60_000.0, all_hours)


def test_both_tools_value_a_closed_market_at_its_last_quote(broker):
    """One tool refused every book on weekends. Its advice, allow_partial, left out the position with the coming gap."""
    _two_markets(broker)
    alone, split = (json_answer(name, timeframe="H1", lookback=700, **extra) for name, extra in (
        ("trade_var_cvar_calculate", {}),
        ("portfolio_risk_decompose", {"horizon_bars": [1], "confidence": [0.95]}),
    ))
    assert split["risk"][0]["var"] == pytest.approx(alone["summary"]["var"], rel=0.01)
    assert {row["symbol"] for row in split["risk"][0]["component_cvar"]} == {"EURUSD", "BTCUSD"}
    assert "partial_failure" not in split
    said = [[warning["message"] for warning in answer["warnings"]] for answer in (alone, split)]
    assert said[0] == said[1] and "The market is closed; the latest completed data is shown." in said[1]


def test_a_weekend_can_be_judged_while_the_broker_is_away(broker):
    """Many brokers service their servers then. The last quote before the close is still the last one."""
    broker.now = utc("2026-12-19 12:00")
    _hold(broker, "EURUSD", 10_000.0, 1.1, forex_hours)
    broker.symbols["EURUSD"].last_quote = utc("2026-12-18 21:59")
    broker.connected = False
    alone, split = (json_answer(name, timeframe="H1", lookback=700) for name in (
        "trade_var_cvar_calculate", "portfolio_risk_decompose",
    ))
    assert split["risk"][0]["var"] == pytest.approx(alone["summary"]["var"], rel=0.01)
    for answer in (alone, split):
        assert {"mt5_broker_connection_error", "market_closed"} <= {warning.get("code") for warning in answer["warnings"]}


@pytest.mark.parametrize(("market", "ask"), [
    pytest.param({}, 1.09, id="crossed"),
    pytest.param({"now": "2026-12-18 15:20", "last_quote": "2026-12-18 08:00"}, 1.1001, id="old"),
])
def test_a_crossed_quote_and_an_old_one_of_an_open_market_are_still_refused(broker, market, ask):
    _two_markets(broker, **market)
    broker.quote(1.1, ask)
    refused = json_answer("portfolio_risk_decompose", timeframe="H1", lookback=300)
    assert refused["error_code"] == "portfolio_mark_unusable"
    assert [failure["symbol"] for failure in refused["failures"]] == ["EURUSD"]


@pytest.mark.parametrize(("quote", "counts"), [
    ({}, True), ({"market_status": None}, False), ({"spread_valid": False}, False), ({"timestamp_in_future": True}, False),
    ({"quote_source_conflict": {"material": True}}, False), ({"quote_source_conflict": {"material": False}}, True),
])
def test_only_a_sound_quote_stands_for_a_closed_market(quote, counts):
    assert _from_a_closed_market({"market_status": "closed", "spread_valid": True, **quote}) is counts


def test_markets_that_are_never_open_together_need_daily_bars(broker):
    """The advice was a longer lookback, which cannot help."""
    _hold(broker, "TSLA", 10.0, 400.0, stock_hours)
    _hold(broker, "7203.T", 10.0, 20.0, lambda weekday, hour: weekday < 5 and 2 <= hour < 8)
    refused = value_at_risk(timeframe="H1")["error"]
    assert "TSLA and 7203.T share only 0 returns" in refused and "Use timeframe D1" in refused
    for name, hours in (("TSLA", stock_hours), ("7203.T", forex_hours)):
        add_prices(broker, name, "D1", "2025-12-01 00:00", "2026-12-23 00:00", hours)
    assert value_at_risk(timeframe="D1")["summary"]["symbols"] == 2


def test_markets_that_share_two_hours_a_day_need_a_longer_history(broker):
    """Daily bars were the advice here, too, and a longer history was said to be of no use."""
    _hold(broker, "TSLA", 10.0, 400.0, stock_hours)
    _hold(broker, "SAP.DE", 10.0, 200.0, lambda weekday, hour: weekday < 5 and 10 <= hour < 18)
    assert "Increase lookback" in value_at_risk(timeframe="H1", lookback=100)["error"]
    assert value_at_risk(timeframe="H1", lookback=250)["success"]


def test_an_estimate_that_knows_no_weekend_says_so(broker):
    broker.now = utc("2026-12-18 22:20")
    _hold(broker, "EURUSD", 0.1, 1.1, forex_hours)
    assert "shorter than a week" in value_at_risk(timeframe="H1", lookback=110)["warnings"][0]
    assert value_at_risk(timeframe="H1", lookback=300)["warnings"] == [
        "Only 2 weekends are in the history, so little is known about the price gap of the next one.",
    ]
    assert "warnings" not in value_at_risk(timeframe="H1", lookback=600)
