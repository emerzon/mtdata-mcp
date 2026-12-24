"""What does an answer with fewer rows say about the candles behind them?"""

from typing import get_args

import pytest

from mtdata.shared.schema import SimplifyModeLiteral

from ._market import codes


@pytest.mark.parametrize("request_", [{"limit": 500}, {"start": "2026-11-20", "end": "2026-12-18"}])
@pytest.mark.parametrize("mode", get_args(SimplifyModeLiteral))
def test_every_mode_makes_the_answer_shorter(market, mode, request_):
    """Two of them return a text instead of candles, and the tool failed with a KeyError."""
    market = market()
    market.load("EURUSD", "H1", 60)
    whole = market.ask(**{"limit": 1000, **request_})["data"]

    answer = market.ask(**request_, simplify={"mode": mode})

    assert answer["success"], answer
    assert 0 < len(answer["data"]) < len(whole)
    assert answer["simplify"]["original_rows"] == len(whole)
    assert codes(answer) == []


@pytest.mark.parametrize("mode", ["select", "approximate", "resample"])
def test_a_short_answer_stays_as_it_is(market, mode):
    """150 candles are fewer than the 200 points of the default. Some buckets still held two of them."""
    market = market()
    market.load("EURUSD", "H1", 20)
    assert market.ask(limit=150, simplify={"mode": mode})["data"] == market.ask(limit=150)["data"]


def test_fewer_rows_are_no_shortfall(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    assert market.ask(limit=500, simplify=True)["limit_satisfied"] is True
    assert market.ask(limit=5000, simplify=True)["limit_satisfied"] is False


@pytest.mark.parametrize("mode", ["select", "resample", "encode"])
def test_a_forming_bar_within_the_last_row_is_named(market, mode):
    """The last bucket of four hours opened before the forming bar, so it passed for complete."""
    market = market()
    market.load("EURUSD", "H1", 20)
    simplify = {"mode": mode, **({"bucket_seconds": 14_400} if mode == "resample" else {"points": 10})}
    for include, status in ((True, "included"), (False, "skipped")):
        answer = market.ask(limit=50, include_incomplete=include, simplify=simplify)
        assert answer["forming_candle_status"] == status
        assert ("forming_candle_included" in codes(answer)) is include
