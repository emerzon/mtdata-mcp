from __future__ import annotations

from typing import Annotated, get_args, get_origin, get_type_hints

from mtdata.core.equity_profile import equity_profile


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_equity_profile_mt5_pin_is_unsupported() -> None:
    result = _unwrap(equity_profile)("AAPL", source="mt5")

    assert result["success"] is False
    assert result["error_code"] == "research_capability_unsupported"


def test_equity_profile_source_schema_omits_mt5() -> None:
    annotation = get_type_hints(_unwrap(equity_profile), include_extras=True)["source"]
    source_type = (
        get_args(annotation)[0] if get_origin(annotation) is Annotated else annotation
    )
    assert set(get_args(source_type)) == {"auto", "finviz"}
