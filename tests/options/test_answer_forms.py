"""JSON and both texts say the same about options. tests/core/test_answer_forms.py asks that of tools without websites."""

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.detail_levels import DETAIL_LEVELS
from mtdata.core.output_serialization import sanitize_json
from tests.core._levels import levels_that_count
from tests.core._terminal import raw_answer
from tests.core.test_answer_forms import assert_all_say_the_same, forms, names_lost

from . import _providers

pytest.importorskip("QuantLib")

CALLS = {
    "expirations": ("options_expirations", {}),
    "chain": ("options_chain", {}),
    "no contracts": ("options_chain", {"min_open_interest": 1_000}),
    "wrong date": ("options_chain", {"expiration": "2026-12-19"}),
    "fit": ("options_heston_calibrate", {"expiration": "30d"}),
}


@pytest.fixture(autouse=True)
def tools():
    bootstrap_tools()


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("call", CALLS)
def test_json_and_both_texts_say_the_same(quoted_market, monkeypatch, capsys, call, detail, provider):
    quoted_market.use(provider, "key")
    name, arguments = CALLS[call]
    raw = raw_answer(name, symbol="AAPL", detail=detail, **arguments)

    answer = forms(monkeypatch, capsys, name, raw, detail)

    assert answer.mcp_json["success"] is (call != "wrong date")
    assert_all_say_the_same(answer)
    if detail == "full" or "error" in raw:
        assert names_lost(sanitize_json(raw), answer.mcp_json) == set()


@pytest.mark.parametrize("call", ["expirations", "chain", "fit"])
def test_every_published_level_changes_the_answer(quoted_market, call):
    name, arguments = CALLS[call]
    assert levels_that_count(name, symbol="AAPL", **arguments) == DETAIL_LEVELS[name].keys()


def test_the_failures_of_both_providers_are_in_every_form(quoted_market, monkeypatch, capsys):
    quoted_market.use("tradier", "key")
    quoted_market.fails = {
        "tradier": _providers.answer("", 401), "yahoo": _providers.answer("", 429, Retry_After="30"),
    }

    answer = forms(monkeypatch, capsys, "options_chain", raw_answer("options_chain", symbol="AAPL"))

    assert_all_say_the_same(answer)
    assert answer.mcp_json["retry_after_seconds"] == 30
    assert [attempt["error_code"] for attempt in answer.mcp_json["provider_attempts"]] == [
        "options_provider_auth", "options_provider_rate_limit",
    ]
