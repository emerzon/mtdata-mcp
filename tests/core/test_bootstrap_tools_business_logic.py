from __future__ import annotations

from types import SimpleNamespace

from mtdata.bootstrap import tools as tools_module
from mtdata.core import schema_attach


def test_bootstrap_attaches_schemas_only_when_module_set_expands(monkeypatch) -> None:
    first, second = tools_module.TOOL_MODULE_NAMES[:2]
    imported = []
    attached = []

    monkeypatch.setattr(tools_module, "_BOOTSTRAPPED_MODULES", {})
    monkeypatch.setattr(tools_module, "_BOOTSTRAPPED_TOOLS", {})
    monkeypatch.setattr(
        tools_module,
        "import_module",
        lambda name: imported.append(name) or SimpleNamespace(__name__=name),
    )
    monkeypatch.setattr(
        tools_module,
        "attach_schemas_to_tools",
        lambda *args: attached.append(args),
    )
    monkeypatch.setattr(tools_module, "get_shared_enum_lists", lambda: {})

    tools_module.bootstrap_tools((first,))
    tools_module.bootstrap_tools((first,))
    tools_module.bootstrap_tools((second,))

    assert imported == [first, second]
    assert len(attached) == 2


def test_loading_a_further_module_leaves_the_other_schemas_alone() -> None:
    """The interactive shell loads modules when they are needed. Each time all rules were appended once more."""
    tools_module.bootstrap_tools()
    before = schema_attach.get_public_tool_schemas()

    schema_attach.attach_schemas_to_tools(tools_module.mcp, tools_module.get_shared_enum_lists())

    assert schema_attach.get_public_tool_schemas() == before
