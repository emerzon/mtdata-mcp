from inspect import unwrap

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import tools

bootstrap_tools()


@pytest.mark.parametrize("detail", ["compact", "summary", "standard", "full"])
def test_related_tools_opt_in_covers_disabled_rows(monkeypatch, detail):
    monkeypatch.delenv("MTDATA_ENABLE_MARKET_DEPTH_FETCH", raising=False)
    entry = tools.registered_tool_catalog_entry
    monkeypatch.setattr(
        tools, "registered_tool_catalog_entry", lambda name, **kw: {**entry(name, **kw), "related_tools": ["news"]},
    )
    catalog = unwrap(tools.tools_list)
    hidden = catalog(category="market", detail=detail)
    shown = catalog(category="market", detail=detail, include_related=True)
    for key in ("tools", "gated_tools"):
        assert "related_tools" not in hidden[key][0]
        assert shown[key][0]["related_tools"] == ["news"]
    assert [row["name"] for row in shown["gated_tools"]] == ["market_depth_fetch"]


@pytest.mark.parametrize("category, names", [(None, ["market_ticker"]), ("market", ["market_ticker"]), ("news", [])])
def test_an_exact_name_finds_this_tool_alone(category, names):
    found = unwrap(tools.tools_list)(search=" MARKET_TICKER ", category=category)
    assert [row["name"] for row in found["tools"]] == names
