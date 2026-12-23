"""What a report says about its forecast follows the evidence of the backtest."""

import inspect

import pytest

from mtdata.core import report
from mtdata.core.report.requests import ReportGenerateRequest
from mtdata.core.report.utils import pick_best_forecast_method

ROWS = {
    "theta": {"success": True, "avg_rmse": 1.00, "avg_directional_accuracy": 0.52, "successful_tests": 50},
    "holt": {"success": True, "avg_rmse": 1.02, "avg_directional_accuracy": 0.60, "successful_tests": 50},
}
CONVINCING = {"method": "theta", "beats_benchmark": True, "explanation": "theta was reliably better."}
NOTHING_WORKS = {"method": "naive", "beats_benchmark": False, "explanation": "No method was reliably better."}


def _report(monkeypatch, recommendation, **params):
    """Return a basic report whose backtest gives a certain recommendation."""
    asked = []

    def section(func, **kwargs):
        if func.__name__ == "forecast_backtest":
            return {
                "results": ROWS, "recommendation": recommendation,
                "benchmark": {"method": "naive", "meaning": "The price stays at the last close."},
                "backtest_plan": {"steps": 50, "spacing_bars": 12},
            }
        asked.append(kwargs["method"])
        return {"forecast_price": [1.1, 1.2], "last_price": 1.0, "method": kwargs["method"]}

    monkeypatch.setattr(report, "ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr("mtdata.core.report_templates.basic._get_raw_result", section)
    answer = inspect.unwrap(report.report_generate)(request=ReportGenerateRequest(
        symbol="EURUSD", template="basic", detail="full", include_sections=["backtest", "forecast"], params=params,
    ))
    return answer, asked


def test_a_method_that_is_reliably_better_is_used(monkeypatch):
    answer, asked = _report(monkeypatch, CONVINCING)
    # holt got the direction right more often, but only by chance.
    assert asked == ["theta"]
    assert "evidence_note" not in answer["sections"]["forecast"]
    summary = answer["summary_structured"]
    assert summary["backtest"]["beats_benchmark"] is True
    assert summary["backtest"]["explanation"] == "theta was reliably better."
    assert "reliably better" not in summary["narrative"]


def test_a_forecast_without_evidence_says_so(monkeypatch):
    answer, _ = _report(monkeypatch, NOTHING_WORKS)
    assert answer["sections"]["forecast"]["evidence_note"] == "No method was reliably better."
    assert answer["sections"]["backtest"]["recommendation"] == NOTHING_WORKS
    assert answer["sections"]["backtest"]["benchmark"]["method"] == "naive"
    summary = answer["summary_structured"]
    assert summary["backtest"]["beats_benchmark"] is False
    assert "No method was reliably better." in summary["narrative"]
    assert "backtest: No method was reliably better." in answer["summary"]


def test_the_section_shows_the_test_points_that_were_used(monkeypatch):
    answer, _ = _report(monkeypatch, NOTHING_WORKS)
    section = answer["sections"]["backtest"]
    assert (section["steps"], section["spacing"]) == (50, 12)


@pytest.mark.parametrize("recommendation, options, chosen", [
    (CONVINCING, {}, "theta"),
    # Without a convincing method, a higher hit rate decides among similar errors.
    (NOTHING_WORKS, {}, "holt"), (None, {}, "holt"),
    # A hit rate that the user demands still has to be reached.
    (CONVINCING, {"min_directional_accuracy": 0.55}, "holt"),
])
def test_the_recommendation_comes_first(recommendation, options, chosen):
    method, _ = pick_best_forecast_method({"results": ROWS, "recommendation": recommendation}, **options)
    assert method == chosen
