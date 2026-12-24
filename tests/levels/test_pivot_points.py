"""Pivot levels: which bar they come from, what the answer says, and the formulas."""

import math
import time

import numpy as np
import pandas as pd
import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.core.level_inputs import reference_price
from mtdata.core.pivot import confluence_levels, pivot_compute_points
from mtdata.utils.mt5 import MT5ConnectionError
from mtdata.utils.pivot_points import compute_pivot_method_levels
from mtdata.utils.time import format_epoch_utc

from ._terminal import Terminal

DAY = 86_400


@pytest.fixture
def terminal(mt5_module, monkeypatch):
    """Twenty days of prices around 1000 that move by about 10 a day."""
    walk = np.random.default_rng(5).normal(0, 1, 1_920).cumsum()
    made_up = Terminal(1_000 + walk, step=900).plug_in(mt5_module, monkeypatch)
    # Shortly before midnight, its path reaches into tomorrow. The tests count their days from today.
    days = made_up.timeframe("D1")
    made_up.bars["D1"] = days[days["time"] <= time.time()].copy()
    return made_up


def _pivots(**settings):
    return pivot_compute_points.__wrapped__("BTCUSD", **settings)


def _classic_pp(bar):
    return round((bar["high"] + bar["low"] + bar["close"]) / 3, 2)


def _prices(result):
    return {row["level"]: row["price"] for row in result["levels"]}


def test_pivots_come_from_the_last_complete_day(terminal):
    result = _pivots()
    day = terminal.timeframe("D1").iloc[-2]
    today = pd.Timestamp.now("UTC").normalize()
    assert pd.Timestamp(result["period"]["end"]) == today
    assert result["timeframe"] == "D1" and day["time"] == today.timestamp() - DAY
    assert _prices(result)["PP"] == _classic_pp(day)
    assert "warnings" not in result


def test_answer_shows_where_the_live_price_stands(terminal):
    result = _pivots()
    levels = result["levels"]
    assert [row["level"] for row in levels] == ["R3", "R2", "R1", "PP", "S1", "S2", "S3"]
    assert [row["price"] for row in levels] == sorted((row["price"] for row in levels), reverse=True)
    assert result["current_price"] == terminal.bid
    assert result["current_price_source"] == "live_tick_bid" and result["price_basis"] == "bid"
    assert result["spread"] == pytest.approx(0.02)
    for row in levels:
        assert row["distance_pct"] == pytest.approx((row["price"] / terminal.bid - 1) * 100, abs=0.001)


@pytest.mark.parametrize(("moved", "position"), [
    (lambda prices: prices["R3"] + 1, "above R3"),
    (lambda prices: prices["S3"] - 1, "below S3"),
    (lambda prices: (prices["PP"] + prices["R1"]) / 2, "between PP and R1"),
    (lambda prices: prices["S1"], "between S1 and PP"),
])
def test_position_names_the_levels_around_the_price(terminal, moved, position):
    terminal.bid = moved(_prices(_pivots()))
    terminal.ask = terminal.bid + 0.02
    assert _pivots()["position"] == position


def test_symbol_whose_bars_come_from_trades_is_compared_with_the_last_trade(terminal):
    terminal.info.chart_mode = 1
    terminal.last = terminal.bid - 1
    result = _pivots()
    assert result["price_basis"] == "last_trade"
    assert (result["current_price"], result["current_price_source"]) == (terminal.last, "live_tick_last")


@pytest.mark.parametrize(("quote", "problem"), [
    ({"quoted": False}, "there is none"), ({"ask": 1}, "bid and ask"), ({"quote_age": -300}, "in the future"),
    ({"info.chart_mode": 1}, "no last price"),  # its bars come from trades, and there was none
])
def test_without_a_usable_quote_the_last_close_is_the_price(terminal, quote, problem):
    for name, value in quote.items():
        *path, name = name.split(".")
        setattr(terminal.info if path else terminal, name, value)
    result = _pivots()
    day = terminal.timeframe("D1").iloc[-2]
    assert result["current_price"] == round(day["close"], 2)
    assert result["current_price_source"] == "last_completed_bar_close"
    assert pd.Timestamp(result["current_price_as_of"]).timestamp() == day["time"] + DAY
    (warning,) = result["warnings"]
    assert warning["code"] == "reference_price_fallback_last_close" and problem in warning["message"]


def test_old_quote_is_better_than_the_close_of_last_week(terminal):
    """The position used to be that of last week's close as soon as the quote was a little too old."""
    terminal.quote_age = 90
    result = _pivots(timeframe="w1")
    assert result["timeframe"] == "W1"
    assert (result["current_price"], result["current_price_source"]) == (terminal.bid, "last_tick_bid")
    (warning,) = result["warnings"]
    assert warning["code"] == "reference_price_not_live" and "more than a minute old" in warning["message"]


@pytest.mark.parametrize(("problem", "quoted_at", "source"), [
    (None, 900, "live_tick_bid"),
    ("it is too old", 1_000, "last_tick_bid"),
    ("the market is closed", 999, "last_completed_bar_close"),
])
def test_newer_of_last_quote_and_last_close_stands_in_for_a_live_price(problem, quoted_at, source):
    quote = {"side": "bid", "prices": {"bid": 5.0}, "epoch": quoted_at, "spread": 0.1, "problem": problem}
    price, fields, warnings = reference_price(quote, close=4.0, closed_epoch=1_000)
    assert (fields["current_price"], fields["current_price_source"]) == (price, source)
    assert price == (4.0 if source == "last_completed_bar_close" else 5.0)
    assert [problem in item["message"] for item in warnings] == ([True] if problem else [])


@pytest.mark.parametrize("tool", [pivot_compute_points, confluence_levels])
def test_pivots_wait_for_a_day_that_the_terminal_still_loads(terminal, tool):
    terminal.delayed["D1"] = (3, 2)
    result = tool.__wrapped__("BTCUSD")
    period = result.get("period") or result["pivot_period"]
    assert pd.Timestamp(period["end"]) == pd.Timestamp.now("UTC").normalize()


@pytest.mark.parametrize("tool", [pivot_compute_points, confluence_levels])
def test_day_that_never_arrives_is_reported_once(terminal, mt5_module, monkeypatch, tool):
    """The zones need the days twice, and each time the warning named another second of the last quote."""
    monkeypatch.setattr("mtdata.services.data_service.candles.HISTORY_SYNC_TIMEOUT", 0)
    terminal.delayed["D1"] = (2, 1_000)

    def getting_older(name):
        terminal.quote_age += 2
        return terminal.symbol_info_tick(name)

    mt5_module.symbol_info_tick.side_effect = getting_older
    result = tool.__wrapped__("BTCUSD")
    (text,) = [item["message"] for item in result["warnings"] if item.get("timeframe") == "D1"]
    assert "latest D1 bar" in text


@pytest.mark.parametrize("tool", [pivot_compute_points, confluence_levels])
def test_damaged_day_is_left_out_with_a_warning(terminal, tool):
    days = terminal.timeframe("D1")
    days.loc[days.index[-2], "close"] = days["high"].iloc[-2] + 1
    result = tool.__wrapped__("BTCUSD")
    period = result.get("period") or result["pivot_period"]
    assert pd.Timestamp(period["end"]) == pd.Timestamp.now("UTC").normalize() - pd.Timedelta(days=1)
    assert any("inconsistent OHLC ranges" in item["message"] for item in result["warnings"])


@pytest.mark.parametrize("name", ["end", "as_of"])
def test_historical_cutoff_never_looks_ahead(terminal, name):
    days = terminal.timeframe("D1")
    noon = days["time"].iloc[-5] + DAY / 2
    result = _pivots(**{name: str(format_epoch_utc(noon))})
    assert _prices(result)["PP"] == _classic_pp(days.iloc[-6])
    assert result["current_price"] == round(days["close"].iloc[-6], 2)
    assert result["current_price_source"] == "last_completed_bar_close" and "warnings" not in result


def test_both_cutoff_names_are_refused():
    result = _pivots(end="2026-08-30T10:00:00Z", as_of="2026-08-30T10:00:00Z")
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["conflicting_parameters"] == ["end", "as_of"]


def test_daily_period_names_the_broker_trading_day(terminal):
    result = _pivots()
    assert result["period"]["broker_trading_day"] == result["period"]["start"][:10]
    assert result["period"]["broker_timezone"] == "UTC"


def test_period_is_shown_in_the_time_zone_of_the_client(terminal):
    mt5_config.client_tz_name = "Asia/Tokyo"
    result = _pivots()
    assert result["timezone"] == "Asia/Tokyo"
    assert result["period"]["end"].endswith("T09:00+09:00")


@pytest.mark.parametrize("detail", ["standard", "full"])
def test_table_compares_all_methods(terminal, detail):
    result = _pivots(detail=detail)
    rows = {row["level"]: row for row in result["levels"]}
    assert list(rows) == ["R4", "R3", "R2", "R1", "PP", "S1", "S2", "S3", "S4"]
    assert set(rows["PP"]) == {"level", "classic", "fibonacci", "camarilla", "woodie", "demark"}
    # A method that does not define a level has no cell, instead of a null.
    assert set(rows["R4"]) == {"level", "camarilla"}
    assert ("methods" in result) is (detail == "full")
    assert result["current_price"] == terminal.bid


@pytest.mark.parametrize(("method", "count", "convention"), [
    ("fibonacci", 7, None), ("camarilla", 9, "prior_close_reference"), ("demark", 3, "retail_x_over_4_extension"),
])
def test_one_method_can_be_chosen(terminal, method, count, convention):
    compact = _pivots(method=method)
    assert compact["method"] == method and len(compact["levels"]) == count
    assert compact.get("pivot_convention") == convention
    table = _pivots(method=method, detail="standard")
    assert {key for row in table["levels"] for key in row} == {"level", method}


def test_quiet_bar_whose_levels_fall_together_is_reported(terminal):
    days = terminal.timeframe("D1")
    days.loc[days.index[-2], ["open", "high", "low", "close"]] = [1_000.00, 1_000.01, 1_000.00, 1_000.01]
    assert [item["code"] for item in _pivots()["warnings"]] == ["levels_degenerate"]


def test_prices_follow_the_digits_of_the_symbol(terminal):
    terminal.info.digits = 0
    assert all(price == round(price) for price in _prices(_pivots()).values())
    terminal.info.digits = None
    assert any(price != round(price, 2) for price in _prices(_pivots()).values())


def test_wrong_method_and_timeframe_name_the_valid_ones():
    assert _pivots(method="quarterly")["error"] == (
        "Invalid pivot method: quarterly. Valid methods: classic, fibonacci, camarilla, woodie, demark"
    )
    assert "Valid options" in _pivots(timeframe="H9")["error"]


@pytest.mark.parametrize(("failure", "code"), [
    (None, "no_data"), (RuntimeError("terminal is busy"), "history_unavailable"),
    (MT5ConnectionError("No IPC connection"), "mt5_connection_error"),
])
def test_failed_history_says_what_to_do(terminal, monkeypatch, failure, code):
    if failure is None:
        result = _pivots(end="1990-01-02T00:00Z")
    else:
        monkeypatch.setattr(
            "mtdata.core.level_inputs._fetch_history", lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
        )
        result = _pivots()
    assert result["success"] is False and result["error_code"] == code
    assert result["remediation"] and "Retry the request" not in result["remediation"]


def test_date_as_cutoff_is_the_day_of_the_broker(terminal):
    """Without the broker's time zone, a date could mean the wrong day, so the loader refuses it."""
    date = pd.Timestamp(terminal.timeframe("D1")["time"].iloc[-5], unit="s").date().isoformat()
    assert _prices(_pivots(end=date))["PP"] == _classic_pp(terminal.timeframe("D1").iloc[-5])
    mt5_config.server_tz_name = None
    assert "MT5_SERVER_TZ" in _pivots(end=date)["error"]


def test_unknown_symbol_is_refused(terminal, mt5_module):
    mt5_module.symbol_select.return_value = False
    terminal.info.visible = False
    assert "error" in _pivots()


BAR = {"open_price": 1.10, "high_price": 1.1050, "low_price": 1.0950, "close_price": 1.1020}


def _formula(method, **changes):
    return compute_pivot_method_levels(method, digits=10, **{**BAR, **changes})["levels"]


def test_formulas():
    middle, spread = (1.1050 + 1.0950 + 1.1020) / 3, 0.01
    classic = _formula("classic")
    assert classic["PP"] == pytest.approx(middle)
    assert (classic["R1"], classic["S1"]) == pytest.approx((2 * middle - 1.0950, 2 * middle - 1.1050))
    fibonacci = _formula("fibonacci")
    assert (fibonacci["R1"], fibonacci["S1"]) == pytest.approx((middle + 0.382 * spread, middle - 0.382 * spread))
    camarilla = _formula("camarilla")
    assert (camarilla["PP"], camarilla["R1"]) == pytest.approx((1.1020, 1.1020 + 1.1 * spread / 12))
    assert _formula("woodie")["PP"] == pytest.approx((1.1050 + 1.0950 + 2 * 1.1020) / 4)


@pytest.mark.parametrize(("close", "weights"), [
    (1.0970, (1, 2, 1)),  # closed lower: the low counts twice
    (1.1040, (2, 1, 1)),  # closed higher: the high counts twice
    (1.1000, (1, 1, 2)),  # unchanged: the close counts twice
    (1.10000000001, (1, 1, 2)),  # the remainder of a calculation is no change
])
def test_demark_depends_on_the_direction_of_the_bar(close, weights):
    expected = sum(weight * price for weight, price in zip(weights, (1.1050, 1.0950, close))) / 4
    assert _formula("demark", close_price=close)["PP"] == pytest.approx(expected)


@pytest.mark.parametrize("prices", [
    {"high_price": math.nan}, {"low_price": -math.inf}, {"close_price": math.inf}, {"close_price": 1.2},
    {"low_price": 1.12}, {"open_price": math.nan}, {"open_price": 1.2},
])
def test_formulas_refuse_impossible_bars(prices):
    with pytest.raises(ValueError):
        _formula("demark", **prices)


def test_finished_call_is_logged(terminal, caplog):
    with caplog.at_level("DEBUG", logger="mtdata.core.pivot"):
        _pivots()
    assert any("event=finish operation=pivot_compute_points success=True" in item.message for item in caplog.records)
