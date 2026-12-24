from __future__ import annotations

import pytest

from mtdata.core.calendar import calendar
from mtdata.services.research.capabilities import CALENDAR


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_calendar_range_uses_finviz_adapter(monkeypatch) -> None:
    captured = {}

    def _fake_run_finviz_calendar(**kwargs):
        captured.update(kwargs)
        return {"success": True, "items": [{"title": "CPI"}], "count": 1}

    monkeypatch.setattr(
        "mtdata.core.finviz.run_finviz_calendar",
        _fake_run_finviz_calendar,
    )

    result = _unwrap(calendar)(kind="economic", impact="high", currency="USD")

    assert result["success"] is True
    assert result["providers_used"] == ["finviz"]
    assert result["provider"] == "finviz"
    assert captured["calendar"] == "economic"
    assert captured["impact"] == "high"
    assert captured["currency"] == "USD"


def test_calendar_forwards_comma_separated_impact(monkeypatch) -> None:
    captured = {}

    def _fake_run_finviz_calendar(**kwargs):
        captured.update(kwargs)
        return {"success": True, "items": [], "count": 0}

    monkeypatch.setattr(
        "mtdata.core.finviz.run_finviz_calendar",
        _fake_run_finviz_calendar,
    )

    result = _unwrap(calendar)(kind="economic", impact="high,medium")

    assert result["success"] is True
    assert captured["impact"] == "high,medium"


def test_calendar_period_view_requires_earnings() -> None:
    result = _unwrap(calendar)(kind="economic", view="period")

    assert result["success"] is False
    assert result["error_code"] == "calendar_invalid_view"


def test_calendar_mt5_pin_is_capability_unsupported() -> None:
    result = _unwrap(calendar)(source="mt5")

    assert result["success"] is False
    assert result["error_code"] == "research_capability_unsupported"
    assert result["capability"] == CALENDAR
    assert "finviz" in result["valid_values"]["source"]


def test_calendar_source_help_says_mt5_is_not_a_provider() -> None:
    from typing import get_args, get_type_hints

    from mtdata.core.param_help import COMMAND_PARAM_HELP_OVERRIDES

    hints = get_type_hints(_unwrap(calendar), include_extras=True)
    field_info = get_args(hints["source"])[-1]
    description = str(getattr(field_info, "description", ""))
    help_text = COMMAND_PARAM_HELP_OVERRIDES[("calendar", "source")]
    assert "mt5 is not a calendar provider" in description
    assert "mt5 is not a calendar provider" in help_text


def test_calendar_period_view_rejects_range_controls(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_earnings",
        lambda **_kwargs: pytest.fail("period view must not fetch with range controls"),
    )

    result = _unwrap(calendar)(
        kind="earnings",
        view="period",
        period="next-week",
        start="2000-01-01",
        end="2000-01-02",
    )

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert "start" in result["details"]["invalid"]
    assert "end" in result["details"]["invalid"]


def test_calendar_non_economic_kind_rejects_impact() -> None:
    result = _unwrap(calendar)(kind="earnings", impact="high")

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["invalid"] == ["impact"]
    assert result["details"]["kind"] == "earnings"
    assert "Drop impact" in result["remediation"]


def test_calendar_range_view_rejects_period_controls(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.run_finviz_calendar",
        lambda **_kwargs: pytest.fail("range view must not fetch with period controls"),
    )

    result = _unwrap(calendar)(
        kind="earnings",
        view="range",
        period="next-week",
    )

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["invalid"] == ["period"]


def test_calendar_period_view_uses_earnings_alias(monkeypatch) -> None:
    def _fake_earnings(**kwargs):
        return {
            "success": True,
            "period": kwargs.get("period"),
            "items": [{"ticker": "AAPL"}],
            "count": 1,
        }

    monkeypatch.setattr("mtdata.core.finviz.finviz_earnings", _fake_earnings)

    result = _unwrap(calendar)(
        kind="earnings",
        view="period",
        period="this-week",
    )

    assert result["success"] is True
    assert result["period"] == "this-week"
    assert result["providers_used"] == ["finviz"]


def test_calendar_period_hint_is_cli_runnable(monkeypatch) -> None:
    def _fake_earnings(**kwargs):
        return {
            "success": True,
            "period": "this-week",
            "detail": "compact",
            "hint": (
                "Period-based earnings view; use "
                "calendar --kind earnings --view range "
                "--start 2026-03-01 --end 2026-03-07 "
                "for date-range EPS/sales actuals and surprises."
            ),
            "items": [{"ticker": "AAPL"}],
            "count": 1,
        }

    monkeypatch.setattr("mtdata.core.finviz.finviz_earnings", _fake_earnings)

    result = _unwrap(calendar)(kind="earnings", view="period")

    hint = result["hint"]
    assert "finviz_calendar" not in hint
    assert "calendar --kind earnings --view range" in hint
    assert "--start" in hint
    assert "--end" in hint


def test_economic_release_value_parses_percent_and_millions() -> None:
    from mtdata.core.finviz.calendar import parse_economic_release_value

    percent = parse_economic_release_value("3.790%")
    millions = parse_economic_release_value("1.374M")

    assert percent == {
        "value": 3.79,
        "unit": "percent",
        "scale": 1.0,
        "currency": None,
        "parse_status": "ok",
    }
    assert millions == {
        "value": 1_374_000.0,
        "unit": "count",
        "scale": 1_000_000.0,
        "currency": None,
        "parse_status": "ok",
    }


def test_economic_release_value_detects_currency_symbols() -> None:
    from mtdata.core.finviz.calendar import parse_economic_release_value

    dollars = parse_economic_release_value("$23.15T")
    euros = parse_economic_release_value("€1.2B")
    count = parse_economic_release_value("1.374M")
    percent = parse_economic_release_value("3.790%")

    assert dollars == {
        "value": 23.15e12,
        "unit": "currency",
        "scale": 1_000_000_000_000.0,
        "currency": "USD",
        "parse_status": "ok",
    }
    assert euros == {
        "value": 1.2e9,
        "unit": "currency",
        "scale": 1_000_000_000.0,
        "currency": "EUR",
        "parse_status": "ok",
    }
    assert count["unit"] == "count"
    assert count["currency"] is None
    assert percent["unit"] == "percent"
    assert percent["currency"] is None


def test_economic_release_value_parses_leading_sign_before_currency() -> None:
    from mtdata.core.finviz.calendar import parse_economic_release_value

    deficit = parse_economic_release_value("-$68.2B")

    assert deficit == {
        "value": -68.2e9,
        "unit": "currency",
        "scale": 1_000_000_000.0,
        "currency": "USD",
        "parse_status": "ok",
    }


def test_large_amounts_carry_no_rounding_noise() -> None:
    from mtdata.core.finviz.calendar import parse_economic_release_value

    assert parse_economic_release_value("$8.28B")["value"] == 8_280_000_000


def test_economic_release_value_unparseable_does_not_invent_count_unit() -> None:
    from mtdata.core.finviz.calendar import parse_economic_release_value

    garbled = parse_economic_release_value("n.a.")

    assert garbled["parse_status"] == "unparseable"
    assert garbled["unit"] is None
    assert garbled["value"] is None


def test_economic_calendar_trade_balance_uses_currency_unit_when_unparseable() -> None:
    from mtdata.core.finviz.calendar import (
        _attach_economic_release_values,
        _compact_finviz_calendar_item,
    )

    normalized = _attach_economic_release_values(
        {
            "event": "Goods Trade Balance Adv",
            "category": "Goods Trade Balance",
            "scheduled_at": "2026-08-27T12:30:00Z",
            "previous": "n.a.",
            "forecast": "n.a.",
        }
    )
    row = _compact_finviz_calendar_item(normalized, mode="compact")

    assert normalized["unit"] == "currency"
    assert normalized["value_parse_status"] == "unparseable"
    assert row["unit"] == "currency"
    assert row["raw_previous"] == "n.a."
    assert row["raw_forecast"] == "n.a."
    assert "previous_value" not in row


def test_calendar_success_includes_retrieval_freshness(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.run_finviz_calendar",
        lambda **_kwargs: {"success": True, "items": [{"event": "CPI"}], "count": 1},
    )

    result = _unwrap(calendar)(kind="economic")

    assert result["success"] is True
    assert result["data_fetched_at"].endswith("Z")
    assert "T" in result["data_fetched_at"]
    assert result["is_realtime"] is False


