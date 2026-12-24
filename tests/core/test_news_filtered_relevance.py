import pytest

from mtdata.core import news as tool
from mtdata.core.news import _attach_news_row_keys


@pytest.mark.parametrize("keep_related,keep_general", [(False, False), (False, True), (True, True)])
def test_relevance_describes_retained_news(monkeypatch, keep_related, keep_general):
    def row(keep):
        return {"published_at": "2026-09-05T12:00:00Z" if keep else "2026-09-01T12:00:00Z"}
    payload = {"symbol": "EURUSD", "relevance_status": "symbol_matched", "related_news": [row(keep_related)],
               "general_news": [row(keep_general)]}
    monkeypatch.setattr(tool, "fetch_unified_news", lambda **_: payload)
    result = tool.news.__wrapped__(symbol="EURUSD", start="2026-09-05")
    assert result["relevance_status"] == ("symbol_matched" if keep_related else "no_symbol_specific_news")
    assert len(result.get("related_news", [])) == int(keep_related)
    assert len(result.get("general_news", [])) == int(keep_general)
    assert ("symbol_news_note" in result) == (keep_general and not keep_related)
    if not keep_related and not keep_general:
        assert result["empty_reason"] == "no_recent_news"


def test_pagination_cannot_leave_symbol_match_without_related_rows():
    rest = {"symbol": "EURUSD", "relevance_status": "symbol_matched", "general_news": [{"title": "Market context"}]}
    result = _attach_news_row_keys(rest)
    assert result["relevance_status"] == "no_symbol_specific_news"
