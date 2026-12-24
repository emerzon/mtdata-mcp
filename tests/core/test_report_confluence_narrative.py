"""The report names the nearest confluence zone."""

import inspect

import pytest

from mtdata.core import report, report_templates
from mtdata.core.report.requests import ReportGenerateRequest


@pytest.mark.parametrize("levels", [
    [
        {"price": 1.16215, "distance_pct": 0.0594, "role": "above"},
        {"price": 1.16443, "distance_pct": 0.2557, "role": "above"},
    ],
    [{"price": 1.16215, "distance_pct": 0.0594, "role": "above"}],
    [],
])
def test_narrative_names_the_nearest_zone(monkeypatch, levels):
    monkeypatch.setattr(report, "ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr(
        report_templates, "template_basic",
        lambda *args, **kwargs: {
            "sections": {
                "context": {"price_precision": 5, "last_snapshot": {"close": 1.16146}},
                "confluence": {"reference_price": 1.16146, "levels": levels},
            },
        },
    )
    out = inspect.unwrap(report.report_generate)(request=ReportGenerateRequest(
        symbol="EURUSD", template="basic", detail="full",
        include_sections=["context", "confluence"],
    ))
    narrative = out["summary_structured"]["narrative"]
    if levels:
        assert "The nearest confluence zone is 1.16215 (above)." in narrative
    else:
        assert "confluence" not in narrative
