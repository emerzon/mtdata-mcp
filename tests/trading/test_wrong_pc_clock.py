"""A PC clock that is wrong by some seconds neither blocks trading nor hides deals, bars or quotes."""

from functools import partial
from inspect import unwrap

import numpy as np
import pytest

from mtdata.core import market_depth, market_status, pivot
from mtdata.core.data import data_fetch_candles, data_fetch_ticks
from mtdata.core.data import use_cases as data_use_cases
from mtdata.core.data.requests import (
    DataFetchCandlesRequest,
    DataFetchTicksRequest,
    WaitEventRequest,
)
from mtdata.core.mt5_gateway import create_mt5_gateway
from mtdata.core.trading import account, validation
from mtdata.core.trading import time as trading_time
from mtdata.core.trading.requests import (
    TradeHistoryRequest,
    TradeJournalAnalyzeRequest,
)
from mtdata.forecast.common import future_as_of_error
from mtdata.services.data_service import candles
from mtdata.utils.mt5 import MT5Adapter
from tests._terminal import DAY, HOUR, Terminal, utc

pytestmark = pytest.mark.parametrize("pc_error", [-45.0, 0.0, 12.0])


@pytest.fixture
def terminal(monkeypatch, pc_error):
    terminal = Terminal("2026-12-08 14:00:20", pc_error=pc_error).add("EURUSD")
    terminal.add_bars("EURUSD", 16385, list(np.arange(terminal.now - 5 * DAY, terminal.now, 600)))
    terminal.add_bars("EURUSD", 1, list(np.arange(terminal.now - HOUR, terminal.now, 30)))
    return terminal.install(monkeypatch, server_tz="America/New_York+7")


def _names_the_error(answer, pc_error) -> bool:
    return ("PC clock is" in str(answer)) is (pc_error != 0)


def test_the_age_of_the_newest_quote_is_right(terminal, pc_error):
    quote = MT5Adapter().symbol_info_tick("EURUSD")

    assert quote.time == pytest.approx(terminal.now, abs=1.5)
    assert validation._tick_age_seconds(quote) == pytest.approx(0, abs=1.5)


def test_quote_tools_show_the_newest_price_as_live(terminal, pc_error):
    ticker = unwrap(market_depth.market_ticker)("EURUSD")
    status = unwrap(market_status.market_status)(symbol="EURUSD", detail="full")

    assert ticker["usable_for_live_trading"] is True
    assert ticker["data_age_seconds"] < 2
    assert _names_the_error(ticker, pc_error)
    assert status["can_open_new_positions"] is True
    assert _names_the_error(status, pc_error)


def test_the_account_has_the_time_of_the_broker(terminal, pc_error):
    """It was behind that of trade_get_open one call before, so an agent took the newer figures for the older ones."""
    answer = unwrap(account.trade_account_info)()

    assert utc(answer["retrieved_at"][:-1]) == pytest.approx(terminal.now, abs=1.5)
    assert "session_note" not in answer  # On this Tuesday the forex market is open.


def test_a_bar_counts_as_closed_when_its_time_is_over(terminal, pc_error):
    """At 14:00:20 the hour from 13:00 is over, but the minute from 14:00 is not."""
    hours = candles.fetch_history_frame("EURUSD", "H1", 3)
    minutes = candles.fetch_history_frame("EURUSD", "M1", 3)

    assert hours["time"].iloc[-1] == utc("2026-12-08 13:00")
    assert minutes["time"].iloc[-1] == utc("2026-12-08 13:59")


def test_the_candle_tool_names_the_wrong_clock(terminal, pc_error):
    gateway = create_mt5_gateway(adapter=MT5Adapter(), ensure_connection_impl=lambda: None)
    answer = data_use_cases.run_data_fetch_candles(
        DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=3),
        gateway=gateway, fetch_candles_impl=candles.fetch_candles,
    )

    assert answer["data"][-1]["time"] == "2026-12-08T13:00Z"
    assert _names_the_error(answer, pc_error)


def test_the_newest_ticks_are_there(terminal, pc_error):
    answer = unwrap(data_fetch_ticks)(DataFetchTicksRequest(symbol="EURUSD", limit=3, timestamp_format="epoch"))

    assert answer["data"][-1]["time"] == pytest.approx(terminal.now, abs=1.5)
    assert _names_the_error(answer, pc_error)


def _stop_loss(terminal, ago: float):
    return terminal.row(
        "Deal", ticket=7, order=7, position_id=7, symbol="EURUSD", time=terminal.now - ago, type=1,
        entry=terminal.DEAL_ENTRY_OUT, reason=terminal.DEAL_REASON_SL, volume=0.1, price=1.1, profit=-500.0,
        commission=0.0, swap=0.0, fee=0.0, magic=0, comment="",
    )


def test_a_deal_from_a_few_seconds_ago_is_in_the_history(terminal, pc_error):
    terminal.deals = [_stop_loss(terminal, ago=5)]

    answer = account._run_trade_history_request(TradeHistoryRequest(minutes_back=60))

    assert [row["deal_ticket"] for row in answer["items"]] == [7]


def test_a_history_that_starts_in_ten_minutes_is_refused_for_that_reason(terminal, pc_error):
    answer = account._run_trade_history_request(TradeHistoryRequest(start="2026-12-08T14:10:20Z"))
    assert answer["error_code"] == "future_date_range"


@pytest.mark.parametrize("window", [{"end": "now"}, {"start": "10 minutes ago"}])
def test_words_for_times_mean_the_true_time(terminal, pc_error, window):
    terminal.deals = [_stop_loss(terminal, ago=5)]

    answer = account._run_trade_history_request(TradeHistoryRequest(**window))

    assert [row["deal_ticket"] for row in answer["items"]] == [7]
    assert answer["period_end"] >= "2026-12-08T14:00:20Z"


def test_the_end_of_the_newest_bar_can_be_asked_for_at_once(terminal, pc_error):
    """An agent takes the time from one answer for the next request, seconds after the bar has closed."""
    newest = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=2))["data"][-1]["time"]
    end = "2026-12-08T14:00:00Z"
    again = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=2, end=end))

    assert newest == again["data"][-1]["time"] == "2026-12-08T13:00Z"
    assert unwrap(pivot.support_resistance_levels)("EURUSD", end=end)["success"] is True
    assert future_as_of_error(end) is None
    assert future_as_of_error("2026-12-08T14:20:00Z") is not None


def test_the_next_page_can_be_asked_for_at_once(terminal, pc_error):
    page = dict(symbol="EURUSD", timeframe="H1", limit=2, start="2026-12-08T03:00:00Z")
    cursor = unwrap(data_fetch_candles)(DataFetchCandlesRequest(**page))["pagination"]["next_cursor"]

    answer = unwrap(data_fetch_candles)(DataFetchCandlesRequest(**page, cursor=cursor))

    assert [row["time"] for row in answer["data"]] == ["2026-12-08T05:00Z", "2026-12-08T06:00Z"]


def test_an_order_for_half_an_hour_ends_half_an_hour_from_now(terminal, pc_error):
    expiration, _ = trading_time._normalize_pending_expiration("30 minutes")

    assert expiration % 60 == 0 and 1800 <= expiration - terminal.now < 1860 + 1.5  # at the next full minute


@pytest.mark.parametrize(("ago", "status"), [(20, "timeout"), (-20, "matched")])
def test_a_wait_reports_only_what_happens_after_its_start_and_at_once(terminal, pc_error, ago, status):
    terminal.deals = [_stop_loss(terminal, ago)]
    started = terminal.now

    result = data_use_cases.run_wait_event(
        WaitEventRequest(symbol="EURUSD", watch_for=[{"type": "sl_hit"}], max_wait_seconds=60),
        gateway=create_mt5_gateway(adapter=MT5Adapter(), ensure_connection_impl=lambda: None),
    )

    assert result["status"] == status
    if status == "matched":
        assert terminal.now - started < 23


@pytest.fixture
def new_process(terminal):
    """Every command starts like this: the terminal answers nothing before the process has connected."""
    terminal.answers = False
    return terminal


def _wait_event(**request):
    return data_use_cases.run_wait_event(WaitEventRequest(**request), gateway=create_mt5_gateway())


def test_a_single_command_waits_for_the_true_end_of_a_candle(new_process, pc_error):
    new_process.add_bars("EURUSD", 1, list(np.arange(new_process.now - HOUR, new_process.now + HOUR, 30)))
    _wait_event(symbol="EURUSD", timeframe="M1", watch_for=[])
    assert new_process.now == pytest.approx(utc("2026-12-08 14:01:01"), abs=1.5)


def test_a_single_command_reports_no_event_from_before_its_start(new_process, pc_error):
    new_process.deals = [_stop_loss(new_process, ago=20)]
    result = _wait_event(symbol="EURUSD", watch_for=[{"type": "sl_hit"}], max_wait_seconds=30)
    assert result["status"] == "timeout"


def test_a_single_command_sees_the_newest_deals(new_process, pc_error):
    new_process.deals = [_stop_loss(new_process, ago=5)]

    journal = unwrap(account.trade_journal_analyze)(TradeJournalAnalyzeRequest(minutes_back=60))

    assert journal["summary"]["worst_trade"] == -500


@pytest.mark.parametrize(("tool", "request_type"), [
    (data_fetch_candles, partial(DataFetchCandlesRequest, timeframe="M1")), (data_fetch_ticks, DataFetchTicksRequest),
], ids=["candles", "ticks"])
def test_words_for_times_mean_the_true_time_in_a_single_command(new_process, pc_error, tool, request_type):
    answer = unwrap(tool)(request_type(symbol="EURUSD", start="10 minutes ago", limit=1, timestamp_format="epoch"))
    first_minute = utc("2026-12-08 13:51:00") if tool is data_fetch_candles else utc("2026-12-08 13:50:20")
    assert answer["data"][0]["time"] == pytest.approx(first_minute, abs=1.5)


def test_a_timer_needs_no_terminal(new_process, pc_error):
    _wait_event(timeframe="M1")
    assert "initialize" not in new_process.calls
