import pytest

from mtdata.core.equity_profile import _compose_profile, _fetch_finviz_profile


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

    monkeypatch.setattr("mtdata.core.finviz.finviz_description", timeout)
    monkeypatch.setattr("mtdata.core.finviz.finviz_peers", lambda *a, **kw: {"success": True, "peers": []})
    sections = ("description", "peers")
    payloads = _fetch_finviz_profile(symbol="AAPL", sections=sections, detail="compact",
                                     fields=None, limit=5, offset=0, page=1)
    result = _compose_profile(payloads, sections=sections, provider="finviz")
    assert result["peers"]["items"] == []
    assert result["section_errors"]["description"]["error"] == "endpoint timeout"
