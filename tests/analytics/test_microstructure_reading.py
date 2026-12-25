"""Which ticks the tick analysis reads, and what it says if MetaTrader has none."""

import numpy as np
import pytest

from mtdata.core.analytics import market_microstructure_analyze, trade_execution_quality
from mtdata.core.tool_calling import call_tool_sync_structured
from mtdata.shared.error_envelope import normalize_error_payload
from tests.services.ticks.test_reading import rows_read, slow_without_ticks
from tests.services.wait_event._broker import Broker

DAY = 86_400.0


@pytest.fixture
def broker(monkeypatch) -> Broker:
    """Wednesday, 18 March 2026, 12:00 UTC."""
    return Broker().install(monkeypatch)


def analyze(**request):
    return call_tool_sync_structured(market_microstructure_analyze, symbol="EURUSD", **request)


def test_a_long_window_reads_only_the_newest_ticks(broker):
    """A window of a year was one request for all of its ticks: for EURUSD about 13 million."""
    broker.tape("EURUSD", np.arange(-20 * DAY, 1.0, 10.0), 1.1)
    sizes = rows_read(broker)

    answer = analyze(minutes_back=525_600, max_ticks=1_000)

    assert answer["summary"]["ticks"] == 1_000
    assert answer["data_quality"]["truncated"] is True
    assert any("numbers cover the time since 2026-03-18T09:13:30Z" in warning for warning in answer["warnings"])
    assert sum(sizes) <= 2_000


def test_a_window_that_fits_is_read_at_once(broker):
    broker.tape("EURUSD", np.arange(-7_200.0, 1.0), 1.1)
    sizes = rows_read(broker)

    answer = analyze()

    assert (answer["summary"]["ticks"], answer["data_quality"]["truncated"]) == (3_601, False)
    assert len(sizes) == 1


def test_a_search_among_missing_ticks_ends_soon(broker):
    """The terminal answers no other program while it looks for ticks that the broker does not have."""
    broker.tape("EURUSD", np.arange(-1_800.0, 1.0, 10.0), 1.1)
    slow_without_ticks(broker, 5.0)

    answer = analyze(minutes_back=525_600)

    assert broker.passed <= 10.0
    assert (answer["summary"]["ticks"], answer["data_quality"]["truncated"]) == (181, True)
    [warning] = [text for text in answer["warnings"] if "since 2026-03-18T11:30:00Z" in text]
    assert "slow to find them" in warning and "max_ticks" not in warning  # A higher one would find no more.


def test_a_terminal_without_ticks_is_an_answer(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.fail("copy_ticks_range", 1_000)

    answer = normalize_error_payload(analyze())

    assert (answer["success"], answer["error_code"]) == (False, "tick_unavailable")
    assert answer["error"].startswith("MetaTrader did not return the ticks of EURUSD")
    assert answer["remediation"].startswith("Try again in a moment.")


def test_a_failed_read_of_the_last_session_is_an_answer_too(monkeypatch):
    """On weekends, the last hour has no ticks, so those of Friday evening are read next. The tool crashed if that failed."""
    broker = Broker("2026-03-21 12:00").install(monkeypatch)
    broker.path("EURUSD", {0: 1.1}, first=-DAY, last=-DAY / 2)
    read = broker.copy_ticks_range
    assert analyze()["summary"]["ticks"] == 3_601
    broker.copy_ticks_range = lambda name, start, *rest: None if start.timestamp() < broker.now - DAY / 2 else read(name, start, *rest)

    answer = normalize_error_payload(analyze())

    assert (answer["success"], answer["error_code"]) == (False, "tick_unavailable")


@pytest.mark.parametrize("removed", [False, True])
def test_fills_without_ticks_are_told_to_have_no_quote(broker, removed):
    """Brokers remove symbols, but the fills stay in the history. One of them stopped the analysis of all others."""
    read = broker.copy_ticks_range
    for ticket, symbol in ((700, "EURUSD"), (701, "GONE")):
        broker.path(symbol, {0: 1.1})
        broker.deal(-60.0, ticket, side="buy", entry="IN", volume=1.0, position=ticket, symbol=symbol)
        broker.order(ticket, "BUY", placed=-61.0, symbol=symbol)
        broker.finish(ticket, -60.0, "FILLED")
    broker.wait(0.0)
    if removed:
        del broker.symbols["GONE"], broker.tapes["GONE"]
    broker.copy_ticks_range = lambda name, *args: None if name == "GONE" else read(name, *args)
    broker.order_calc_profit = lambda *_order: None

    answer = call_tool_sync_structured(trade_execution_quality, minutes_back=60)

    assert (answer["fills"], answer["fills_without_quote"]) == (2, 1)
    assert "did not return all quotes of GONE" in " ".join(answer["warnings"])


def test_a_symbol_whose_ticks_cannot_be_read_does_not_hold_up_the_analysis(broker):
    """A failed read takes a second with its repetitions, and a removed symbol can have hundreds of fills."""
    broker.path("EURUSD", {0: 1.1})
    for number in range(20):
        at = -60.0 - 600 * number
        broker.deal(at, 700 + number, side="buy", entry="IN", volume=1.0, position=700 + number)
        broker.order(700 + number, "BUY", placed=at - 1)
        broker.finish(700 + number, at, "FILLED")
    broker.wait(0.0)
    asked = []
    broker.copy_ticks_range = lambda *args: asked.append(args)

    answer = call_tool_sync_structured(trade_execution_quality, minutes_back=600)

    assert answer["fills"] == answer["fills_without_quote"] == 20
    assert len(asked) == 7 and broker.passed < 3
