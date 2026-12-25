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


def test_fills_without_ticks_are_told_to_have_no_quote(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.fail("copy_ticks_range", 1_000)
    broker.deal(-60.0, 700, side="buy", entry="IN", volume=1.0, position=700)
    broker.order(700, "BUY", placed=-61.0)
    broker.finish(700, -60.0, "FILLED")
    broker.wait(0.0)

    answer = call_tool_sync_structured(trade_execution_quality, minutes_back=60)

    assert answer["summary"]["fills"] == 0
    assert answer["data_quality"]["benchmark"]["arrival_quote_coverage"] == 0
