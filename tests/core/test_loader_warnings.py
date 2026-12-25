"""What the history loader warns about reaches the answer of every tool that uses it."""

import json

import pytest

from mtdata.services.data_service import candles
from tests.core._terminal import Terminal, connect, json_answer
from tests.core.test_answer_forms import CALLS

_mt5_stub = Terminal()

NOTE = "Removed 3 bars for this test."
OVERVIEWS = {"market_snapshot", "report_generate"}  # Their shortest answers leave out most of what other tools say.
SILENT = {
    # Scans mark rows whose newest bars are missing, and use only the bars after a damaged one.
    "market_radar", "market_scan", "symbols_top_markets",
    "trade_idea_compose",
}


@pytest.mark.parametrize("call", sorted(CALLS.keys() - SILENT))
def test_a_warning_of_the_loader_reaches_the_answer(monkeypatch, call):
    """A new tool that forgets it fails here. Tools that load no bars always pass."""
    connect(monkeypatch, _mt5_stub)
    clean, loaded = candles.validate_and_clean_ohlcv_frame, []

    def with_a_note(bars, **options):
        frame, warnings = clean(bars, **options)
        loaded.append(len(frame))
        return frame, [*warnings, NOTE]

    monkeypatch.setattr(candles, "validate_and_clean_ohlcv_frame", with_a_note)
    detail = {"detail": "standard"} if call in OVERVIEWS else {}
    answer = json_answer(call.split(":")[0], **CALLS[call], **detail)
    assert not loaded or NOTE in json.dumps(answer)
