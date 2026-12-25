"""JSON and both texts say the same about news. tests/core/test_answer_forms.py asks that of the tools without websites."""

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.detail_levels import DETAIL_LEVELS
from mtdata.core.output_serialization import sanitize_json
from tests.core._levels import levels_that_count
from tests.core.test_answer_forms import assert_all_say_the_same, forms, names_lost
from tests.services.news._feed import headline, mt5_headline, release

CALLS = {
    "general": {},
    "pair": {"symbol": "EURUSD"},
    "share": {"symbol": "AAPL.NAS"},
    "last hour": {"symbol": "EURGBP", "max_age": "1h"},
    "page of a company": {"symbol": "AAPL", "view": "ticker"},
    "page of the market": {"view": "market"},
}


@pytest.fixture
def full_feed(feed, monkeypatch):
    """Providers with a merged story, a day without a time, a headline from the future and a release with its figures."""
    feed.general = [
        headline("Fed raises rates by a quarter point", 30),
        headline("Fed raises rates by a quarter point - Reuters", 25, source="Example"),
        headline("Missiles hit Iran", 40),
        headline('Euro, dollar: what is "next"?', 70),
        headline("Euro zone grows", date="Dec-01"),
    ]
    feed.companies = {"AAPL": [headline("Apple unveils phone", 20), headline("Chip makers rally", 300)]}
    feed.calendar = [
        release("ADP", "2026-12-02T08:15:00", importance=2, actual="100K", previous="95K"),
        release("Nonfarm Payrolls", "2026-12-04T08:30:00", reference="11/30", forecast="150K"),
    ]
    feed.mt5 = [mt5_headline("Euro jumps", -20), mt5_headline("Gold steady", 100)]
    raw_page = {"success": True, "items": feed.general}
    monkeypatch.setattr("mtdata.core.finviz.news.get_general_news", lambda **_: raw_page)
    monkeypatch.setattr("mtdata.core.finviz.news.get_stock_news", feed._company)
    return feed


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("call", CALLS)
def test_json_and_both_texts_say_the_same(full_feed, monkeypatch, capsys, call, detail):
    raw = full_feed.news(detail=detail, **CALLS[call])

    answer = forms(monkeypatch, capsys, "news", raw, detail)

    assert answer.mcp_json["success"] is True
    assert_all_say_the_same(answer)
    if detail == "full":
        assert names_lost(sanitize_json(raw), answer.mcp_json) == set()


def test_every_published_level_changes_the_answer(full_feed):
    bootstrap_tools()
    assert levels_that_count("news") == DETAIL_LEVELS["news"].keys()


def test_a_failed_part_is_named_in_every_form(full_feed, monkeypatch, capsys):
    full_feed.calendar = {"success": False, "error": "The page has moved.", "error_code": "finviz_endpoint_moved"}

    answer = forms(monkeypatch, capsys, "news", full_feed.news("EURUSD"))

    assert_all_say_the_same(answer)
    assert answer.mcp_json["partial"] is True
    assert answer.mcp_json["provider_failures"]["finviz"]["endpoints"] == ["upcoming_events"]
