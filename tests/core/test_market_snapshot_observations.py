import pytest

from mtdata.core import market_snapshot as snapshot
from tests.core.test_market_snapshot import _raw_market_snapshot


def _compose(monkeypatch, sections, **kwargs):
    monkeypatch.setattr(snapshot, "_call_section", lambda name, *_: sections[name])
    return _raw_market_snapshot(symbol="TEST", sections=",".join(sections), **kwargs)


@pytest.mark.parametrize("missing", [None, [], {}, "no data"])
def test_malformed_sections_do_not_report_success(monkeypatch, missing):
    result = _compose(monkeypatch, {"levels": missing})
    assert result["success"] is False
    assert result["failed_sections"] == ["levels"]
    assert result["failure_reason"] == "all_sections_failed"


def test_snapshot_does_not_promote_failed_sections(monkeypatch):
    sections = {
        "forecast": {"success": False, "forecast": [1, 2]},
        "quote": {"success": False, "mid": 999, "time_epoch": 123, "usable_for_live_trading": True},
        "patterns": {"error": "unavailable", "bias": "bullish"},
        "regime": {"current_regime": "ranging"},
    }
    result = _compose(monkeypatch, sections)
    assert result["success"] and result["partial_failure"]
    assert result["snapshot"] == {"regime": {"current_regime": "ranging"}}
    assert "usable_for_live_trading" not in result and "quote_as_of" not in result
    assert "forecast=" not in result["summary"] and "mid=" not in result["summary"]
    assert snapshot._compact_quote(sections["quote"])["success"] is False
    assert _compose(monkeypatch, sections, detail="full")["forecast"]["success"] is False


@pytest.mark.parametrize("sections, horizon, code", [
    ("all,typo", 1, "invalid_parameter"),
    ("forecast", 1.9, "market_snapshot_invalid_horizon"),
    ("forecast", True, "market_snapshot_invalid_horizon"),
    ("forecast", float("inf"), "market_snapshot_invalid_horizon"),
])
def test_snapshot_validates_entire_request_before_broker_access(monkeypatch, sections, horizon, code):
    monkeypatch.setattr(snapshot, "_preflight_snapshot_symbol", lambda *_: pytest.fail("unexpected preflight"))
    result = snapshot.market_snapshot.__wrapped__(symbol="TEST", sections=sections, horizon=horizon)
    assert result["error_code"] == code
