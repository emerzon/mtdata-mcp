from inspect import unwrap

import pytest

from mtdata.core import _mcp_tools
from mtdata.core.tools import tools_list


@pytest.mark.parametrize("detail", ["compact", "summary", "standard", "full"])
def test_related_tools_opt_in_covers_disabled_rows(monkeypatch, detail):
    rows = [
        {"name": "listed", "category": "market", "related_tools": ["market_ticker"]},
        {"name": "gated", "category": "market", "enabled": False, "related_tools": ["market_snapshot"]},
    ]
    monkeypatch.setattr(_mcp_tools, "registered_tool_catalog", lambda **_: {"tools": rows})
    catalog = unwrap(tools_list)
    hidden = catalog(category="market", detail=detail)
    shown = catalog(category="market", detail=detail, include_related=True)
    for key, related in (("tools", "market_ticker"), ("gated_tools", "market_snapshot")):
        assert "related_tools" not in hidden[key][0]
        assert shown[key][0]["related_tools"] == [related]
    assert shown["pagination"]["total"] == 1


def test_exact_catalog_search_is_independent_of_schema_generation(monkeypatch):
    def catalog(*, detail):
        if detail == "full":
            raise RuntimeError("schema provider unavailable")
        return {"tools": [
            {"name": "quote", "category": "market"},
            {"name": "other", "category": "forecast", "description": "Uses a quote"},
        ]}

    monkeypatch.setattr(_mcp_tools, "registered_tool_catalog", catalog)
    lookup = unwrap(tools_list)
    assert [row["name"] for row in lookup(search=" QUOTE ")["tools"]] == ["quote"]
    assert lookup(search="quote", category="forecast", detail="standard")["tools"] == []
