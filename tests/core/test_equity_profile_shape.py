import pytest

from mtdata.core.equity_profile import _compose_profile, _fetch_finviz_profile
from mtdata.core.finviz.insider import (
    _finviz_price_target_fields,
    _summarize_insider_activity_tickers,
)


@pytest.mark.parametrize("extra", [None, "ratings", "peers", "description", "insider", "failed"])
def test_section_paths_do_not_depend_on_other_sections(extra):
    fundamentals = {"success": True, "symbol": "AAPL", "fundamentals": {"price": 120}, "units": {"price": "USD"}}
    payloads = {"fundamentals": fundamentals}
    if extra:
        payloads[extra] = {"success": False, "error": "Unavailable"} if extra == "failed" else {"success": True, extra: []}
    result = _compose_profile(payloads, sections=tuple(payloads), provider="finviz")
    assert result["fundamentals"]["price"] == 120
    assert result["units"] == {"price": "USD"}
    if extra == "failed":
        assert result["partial_failure"] is True


@pytest.mark.parametrize("section,data_key,content", [
    ("ratings", "ratings", [{"rating": "Buy"}]),
    ("peers", "peers", ["MSFT"]),
    ("insider", "items", [{"transaction": "Sale"}]),
    ("description", "description", "Company description"),
])
def test_section_content_and_metadata_have_stable_paths(section, data_key, content):
    payload = {"success": True, "symbol": "AAPL", data_key: content, "pagination": {"returned": 1}, "provider": "finviz"}
    alone = _compose_profile({section: payload}, sections=(section,), provider="finviz")
    combined = _compose_profile({section: payload, "fundamentals": {"fundamentals": {"price": 120}}}, sections=(section, "summary"), provider="finviz")
    key = "text" if section == "description" else "items"
    assert alone[section] == combined[section]
    assert alone[section][key] == content
    assert alone[section]["pagination"] == {"returned": 1}
    assert alone[section]["provider"] == "finviz"
    assert section not in alone[section]


@pytest.mark.parametrize("payload", [None, [], "error", {}, {"status": "failed"}, {"success": True, "peers": "MSFT"}])
def test_malformed_profile_sections_are_not_counted_as_successful(payload):
    alone = _compose_profile({"peers": payload}, sections=("peers",), provider="finviz")
    assert alone["success"] is False and alone["error"]
    combined = _compose_profile({
        "fundamentals": {"status": "ok", "fundamentals": {"price": 120}}, "peers": payload,
    }, sections=("summary", "peers"), provider="finviz")
    assert combined["status"] == "partial"
    assert combined["sections_completed"] == ["fundamentals"]
    assert combined["failed_sections"] == ["peers"]
    assert "peers" not in combined


def test_profile_endpoint_exception_keeps_later_empty_but_valid_sections(monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("endpoint timeout")

    monkeypatch.setattr("mtdata.core.finviz.finviz_company_error", lambda _symbol: None)
    monkeypatch.setattr("mtdata.core.finviz.finviz_description", timeout)
    monkeypatch.setattr("mtdata.core.finviz.finviz_peers", lambda *a, **kw: {"success": True, "peers": []})
    sections = ("description", "peers")
    payloads = _fetch_finviz_profile(symbol="AAPL", sections=sections, detail="compact",
                                     fields=None, limit=5, offset=0, page=1)
    result = _compose_profile(payloads, sections=sections, provider="finviz")
    assert result["peers"]["items"] == []
    assert result["section_errors"]["description"]["error"] == "endpoint timeout"


@pytest.mark.parametrize("text", [
    "($15)", "-$25", "$0 -> $125", "12-month target $115", "$120–$130", "$1,25",
    "2026-12-01", "$12 -> $15 -> $20", "€40", "1e2", "9" * 400,
])
def test_ambiguous_ratings_keep_the_provider_text_without_inventing_usd_targets(text):
    assert _finviz_price_target_fields(text) == {"price_target_display": text}


def test_grouped_target_prices_and_price_cuts():
    assert _finviz_price_target_fields("$1,200.50 → $600.25") == {
        "price_target_display": "$1,200.50 -> $600.25", "price_target_previous": 1200.50,
        "price_target_new": 600.25, "price_target_change_pct": -50,
    }


@pytest.mark.parametrize("missing", [None, True, float("inf"), "NaN", "15%", "2,4", "-"])
def test_insider_rankings_require_complete_dollars_and_keep_unobserved_shares_unknown(missing):
    rows = [
        {"symbol": symbol, "transaction": "Sale", "shares": shares, "value_usd": value}
        for symbol, shares, value in [
            ("A", 10, 10000), ("A", 1, missing), ("A", 10, 2500),
            ("B", missing, "$1,000"), ("B", 1, -25), ("C", 0, 0),
            ("D", 1, 1e308), ("D", 1, 1e308),
        ]
    ]
    assert _summarize_insider_activity_tickers(rows, transaction_class="executed_sale") == [
        {"symbol": "B", "transactions": 2, "shares": None, "value_usd": 1025},
        {"symbol": "C", "transactions": 1, "shares": 0, "value_usd": 0},
    ]
