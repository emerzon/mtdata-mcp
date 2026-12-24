from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, get_args, get_origin, get_type_hints

from mtdata.core.equity_profile import equity_profile
from mtdata.core.finviz.common import _us_equity_session_context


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


def test_us_equity_session_context_marks_after_hours_age_unknown() -> None:
    # Wednesday 2026-08-26 00:27 UTC is Tuesday evening in New York.
    session = _us_equity_session_context(
        datetime(2026, 8, 26, 0, 27, 34, tzinfo=timezone.utc)
    )

    assert session["observation_age_status"] == "unknown"
    assert session["market_state"] == "closed"
    assert session["session_venue"] == "XNYS"
    assert session["session_date"] == "2026-08-25"
    assert session["latest_completed_session"].startswith("2026-08-25T20:00:00")
