import pytest

from mtdata.core.report.extras import (
    attach_optional_report_sections,
    compact_report_pattern_row,
    extract_report_pattern_rows,
    summarize_confluence_payload,
    summarize_news_payload,
    summarize_volume_profile_payload,
)


def test_extract_report_pattern_rows_takes_the_rows_of_a_short_answer() -> None:
    rows = [{"name": "hammer", "direction": "bullish"}, {"name": "doji", "direction": "neutral"}]

    assert extract_report_pattern_rows({"patterns": rows}, limit=1) == rows[:1]
    assert extract_report_pattern_rows({"patterns": [], "timeframe": "H1"}) == []


def test_compact_report_pattern_row_says_where_a_wave_ended() -> None:
    wave = {"name": "Impulse", "direction": "down", "status": "confirmed", "end_date": "2026-12-04T12:00Z", "end_price": 1.07}

    assert compact_report_pattern_row({**wave, "age_bars": 69, "distance_bar_ranges": None}) == wave


@pytest.mark.parametrize(
    "prices", [{"trigger_price": 1.07}, {"support": 1.05, "resistance": 1.09}, {"level_price": 1.09}],
)
def test_compact_report_pattern_row_says_where_a_chart_pattern_breaks(prices) -> None:
    """Lines and channels, the most common shapes, had no price at all."""
    row = {"name": "Rectangle", "direction": "neutral", "status": "forming", "end_date": "2026-12-22T12:00Z", **prices}

    assert compact_report_pattern_row({**row, "target_price": 1.06, "distance_bar_ranges": 0.4}) == row


def test_summarize_confluence_payload_keeps_nearest_levels() -> None:
    out = summarize_confluence_payload(
        {
            "reference_price": 1.1,
            "levels": [
                {
                    "price": 1.102,
                    "role": "above",
                    "distance_pct": 0.18,
                    "source_families": ["pivot_formula", "touch_derived"],
                    "sources": [{"unused": True}],
                }
            ],
        }
    )
    assert out["reference_price"] == 1.1
    assert out["levels"] == [
        {
            "price": 1.102,
            "role": "above",
            "distance_pct": 0.18,
            "source_families": ["pivot_formula", "touch_derived"],
        }
    ]


def test_summarize_volume_profile_and_news_payloads() -> None:
    profile = summarize_volume_profile_payload(
        {"poc": 1.101, "vah": 1.105, "val": 1.098, "unused": True}
    )
    news = summarize_news_payload(
        {
            "upcoming_events": [{"title": "CPI", "when": "tomorrow"}],
            "related_news": [{"headline": "Fed speak"}],
        }
    )
    assert profile == {"poc": 1.101, "vah": 1.105, "val": 1.098}
    assert news["upcoming_events"] == [{"title": "CPI", "when": "tomorrow"}]
    assert news["related_news"] == [{"headline": "Fed speak"}]


def test_bounded_report_volume_profile_uses_only_explicit_window() -> None:
    calls = []

    def _call(_tool, **kwargs):
        calls.append(kwargs)
        return {"poc": 1.101, "vah": 1.105, "val": 1.098}

    report = {"sections": {}}
    attach_optional_report_sections(
        report,
        call=_call,
        symbol="EURUSD",
        timeframe="H4",
        params={"_report_execution_sections": ["volume_profile"]},
        start="2026-07-01",
        end="2026-08-01",
    )

    assert calls == [
        {
            "symbol": "EURUSD",
            "start": "2026-07-01",
            "end": "2026-08-01",
            "detail": "compact",
        }
    ]
    assert report["sections"]["volume_profile"]["poc"] == 1.101


def test_unbounded_report_volume_profile_uses_bar_window() -> None:
    calls = []

    def _call(_tool, **kwargs):
        calls.append(kwargs)
        return {"poc": 1.101, "vah": 1.105, "val": 1.098}

    attach_optional_report_sections(
        {"sections": {}},
        call=_call,
        symbol="EURUSD",
        timeframe="H4",
        params={
            "_report_execution_sections": ["volume_profile"],
            "volume_profile_lookback": 24,
        },
        start=None,
        end=None,
    )

    assert calls == [
        {
            "symbol": "EURUSD",
            "end": None,
            "timeframe": "H4",
            "lookback": 24,
            "detail": "compact",
        }
    ]
