"""The short report says how far the price may move, not only that a range exists."""

import pytest

from mtdata.core import report, report_templates
from mtdata.core.forecast import forecast_generate
from mtdata.core.report import report_generate
from tests.services.candles._market import Market


@pytest.fixture
def market(monkeypatch):
    return Market().install(monkeypatch, server_tz="America/New_York+7")


@pytest.mark.parametrize("symbol", ["EURUSD", "BTCUSD"])
def test_the_short_report_gives_the_range_at_the_end_of_the_forecast(market, symbol):
    market.load(symbol, "H1", 80)
    report, answer = (tool(symbol=symbol, timeframe="H1", json=True) for tool in (report_generate, forecast_generate))
    forecast, last = report["summary_structured"]["forecast"], answer["forecast"][-1]
    # With all digits of the symbol, also for a price of 45,000.00.
    assert [forecast[key] for key in ("lower_price", "upper_price")] == pytest.approx([last["lower_price"], last["upper_price"]], rel=1e-7)
    assert (forecast["ci_alpha"], forecast["horizon"], forecast["current_price"]) == (0.1, 12, answer["current_price"])
    lower, upper = (f"{forecast[key]:.10g}" for key in ("lower_price", "upper_price"))
    assert f"In about 90% of all cases, {symbol} closes between {lower} and {upper} after 12 bars." in report["narrative"]
    assert "neutral" not in report["narrative"]
    assert not {"terminal_value", "min", "max", "trust_level"} & set(forecast)
    assert "warnings" not in report


def test_the_short_report_passes_on_doubts_about_the_forecast(market):
    market.load("EURUSD", "H1", 4)
    report = report_generate(symbol="EURUSD", timeframe="H1", json=True)
    forecast = report["summary_structured"]["forecast"]
    assert (forecast["trust_level"], forecast["trust_blockers"]) == ("low", ["insufficient_history_sample"])
    assert "history_too_short" in [warning.get("code") for warning in report["warnings"]]


@pytest.mark.parametrize("template", ["basic", "advanced"])
def test_a_full_report_has_no_field_without_a_name(monkeypatch, template):
    """It had a field called moderate or high with the value null."""
    monkeypatch.setattr(report, "ensure_mt5_connection_or_raise", lambda: None)
    sections = {"context": {"last_snapshot": {"close": 1.1}}}
    monkeypatch.setattr(report_templates, f"template_{template}", lambda *args, **kwargs: {"sections": sections})
    answer = report.report_generate(symbol="EURUSD", template=template, include_sections="context", detail="full", json=True)
    assert "compute_hint" in answer["meta"]["diagnostics"]
    assert None not in answer["meta"]["diagnostics"].values()
