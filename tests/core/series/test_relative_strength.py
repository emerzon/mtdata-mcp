"""market_relative_strength on markets whose common move is known, and whose trading hours differ."""

import json

import numpy as np
import pytest

from mtdata.analytics.requests import MarketRelativeStrengthRequest
from mtdata.core.analytics import market_relative_strength
from tests._terminal import utc
from tests.services.candles._market import CODES, texts

from ._market import noise

PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCHF", "USDJPY", "USDCAD", "USDSEK"]


def _ask(**request) -> dict:
    return market_relative_strength(json=True, **request)


def _rows(answer: dict) -> dict[str, dict]:
    return {row["symbol"]: row for row in [*answer["leaders"], *answer["laggards"]]}


@pytest.fixture
def pairs(market):
    """Eight pairs that mostly follow the dollar: up if it comes first in the name, down if it comes last."""
    market = market()
    for number, name in enumerate(PAIRS):
        side = 1 if name.startswith("USD") else -1
        market.trade(
            name, "H1", days=30, like="EURUSD", seed=number, size=1e-4,
            drift=lambda local, side=side: side * (noise(99, 4e-4)(local) + 3e-5),
        )
    return market


def test_a_move_that_all_symbols_have_in_common_disappears_whatever_its_sign(pairs):
    """The plain average of the others removed nothing, because half of the pairs rise when the dollar falls."""
    rows = _rows(_ask(symbols=",".join(PAIRS)))
    moved = [abs(row["momentum_pct"]["60"]) for row in rows.values()]
    left = [abs(row["residual_momentum_pct"]["60"]) for row in rows.values()]
    assert np.mean(moved) > 5 * np.mean(left)
    ranks = {name: rows[name]["rank"] for name in PAIRS}
    first, last = ([rank for name, rank in ranks.items() if name.startswith("USD") == side] for side in (True, False))
    assert not (max(first) < min(last) or max(last) < min(first)), ranks


def test_what_moves_beyond_the_others_leads(pairs):
    pairs.trade(
        "GBPUSD", "H1", days=30, like="EURUSD", seed=1, size=1e-4,
        drift=lambda local: -noise(99, 4e-4)(local) - 3e-5 + 3e-5 * (np.arange(len(local)) > len(local) - 12 * 60),
    )
    pairs.trade(
        "USDCAD", "H1", days=30, like="EURUSD", seed=6, size=1e-4,
        drift=lambda local: noise(99, 4e-4)(local) + 3e-5 - 3e-5 * (np.arange(len(local)) > len(local) - 12 * 60),
    )
    answer = _ask(symbols=",".join(PAIRS), limit=2)
    assert (answer["leaders"][0]["symbol"], answer["laggards"][0]["symbol"]) == ("GBPUSD", "USDCAD")
    # Twelve steps of 0.003% in each of 60 hours, in units of what is usual in that time.
    assert answer["leaders"][0]["residual_momentum_pct"]["60"] == pytest.approx(2.2, abs=0.9)
    assert answer["leaders"][0]["score"] > 1.5 > 1 > -1.5 > answer["laggards"][0]["score"]


def test_a_symbol_is_compared_with_the_benchmark_if_there_is_one(pairs):
    answer = _ask(symbols="EURUSD,GBPUSD", benchmark="USDCHF", detail="standard")
    assert answer["compared_with"] == "USDCHF"
    assert set(_rows(answer)) == {"EURUSD", "GBPUSD"}
    assert all(-1.2 < row["beta"] < -0.8 for row in _rows(answer).values())
    one = _ask(symbols="EURUSD", benchmark="USDCHF")
    assert (one["status"], one["laggards"], one["symbols_ranked"]) == ("compared", [], 1)
    assert "breadth" not in one


def test_the_benchmark_is_not_ranked_and_takes_no_place(pairs):
    answer = _ask(symbols="EURUSD,GBPUSD,USDJPY", benchmark="usdjpy", max_symbols=2)
    assert set(_rows(answer)) == {"EURUSD", "GBPUSD"}


def test_a_benchmark_with_old_bars_moves_the_comparison_back_and_says_so(pairs):
    rows = pairs.bars["USDCHF", 16385]
    pairs.bars["USDCHF", 16385] = rows[rows["time"] < pairs.raw(utc("2026-12-22 10:00"))]
    pairs.symbols["USDCHF"].last_quote = utc("2026-12-22 09:59")
    answer = _ask(symbols="EURUSD,GBPUSD", benchmark="USDCHF")
    assert answer["window"]["until"] == "2026-12-22T10:00Z"
    assert "have closed 5h 30m ago" in texts(answer)


@pytest.fixture
def stock(market):
    """A stock and an index at 16:10 in New York on Friday, 18 December 2026: the stock has just closed."""
    market = market("2026-12-18 21:10")
    for timeframe, days in (("M15", 30), ("H1", 60), ("H4", 200)):
        market.trade("TSLA.NAS", timeframe, days=days, size=5e-4, seed=3)
        market.trade("US500", timeframe, days=days, seed=4)
    for code in ("M15", "H1", "H4"):  # The stock rises by 1% in every night.
        rows = market.bars["TSLA.NAS", CODES[code]]
        nights = np.cumsum(np.diff(rows["time"], prepend=rows["time"][0]) > 6 * 3_600)
        for field in ("open", "high", "low", "close"):
            rows[field] *= 1.01 ** nights
    return market


@pytest.mark.parametrize("timeframe", ["M15", "H1", "H4"])
def test_a_stock_can_be_compared_with_its_index_and_nights_count(stock, timeframe):
    """The question had no answer below D1, and with other settings every night was missing from the momentum."""
    answer = _ask(symbols="TSLA.NAS", benchmark="US500", timeframe=timeframe)
    assert answer["status"] == "compared", answer
    closes = stock._known_bars("TSLA.NAS", CODES[timeframe])["close"]
    closes = closes[:-1] if timeframe == "H4" else closes  # The last four hours are not over.
    for horizon, momentum in answer["leaders"][0]["momentum_pct"].items():
        assert momentum == pytest.approx(100 * (closes[-1] / closes[-1 - int(horizon)] - 1), abs=0.01), horizon
    assert "trade at different hours" in texts(answer)


def test_the_answer_says_how_far_back_the_horizons_reach(stock):
    window = _ask(symbols="TSLA.NAS", benchmark="US500", horizons=[5, 60], weights=[0.5, 0.5])["window"]
    assert window == {"until": "2026-12-18T21:00Z", "since": {"5": "2026-12-18T16:00Z", "60": "2026-12-08T17:00Z"}}


def test_at_night_the_open_markets_are_ranked(market):
    """The largest group of symbols whose bars end together won, even if all of it was closed for hours."""
    market = market("2026-12-22 02:10")
    for number in range(8):
        market.trade(f"STOCK{number}", "H1", days=60, like="TSLA.NAS", seed=number)
    for number, name in enumerate(PAIRS[:3]):
        market.trade(name, "H1", days=30, like="EURUSD", seed=number)
    del market.symbols["US500"], market.symbols["BTCUSD"], market.symbols["TSLA.NAS"]
    answer = _ask()
    assert set(_rows(answer)) == set(PAIRS[:3])
    assert "Left out for newest bars that did not end around 2026-12-22T02:00Z" in texts(answer)
    assert "STOCK0" in texts(answer)

    only_one_is_open = _ask(symbols="EURUSD,STOCK0,STOCK1,STOCK2")
    assert set(_rows(only_one_is_open)) == {"STOCK0", "STOCK1", "STOCK2"}
    assert "EURUSD" in texts(only_one_is_open)
    assert "have closed 5h 10m ago" in texts(only_one_is_open)


def test_on_mondays_daily_charts_compare_coins_with_all_other_markets(market):
    """The newest daily bar of a coin is that of Sunday then, and that of a pair the one of Friday. All open markets but the
    coins were left out as if they were closed."""
    market = market("2026-12-21 12:00")
    names = ["BTCUSD", "ETHUSD", *PAIRS[:3]]
    for number, name in enumerate(names):
        market.trade(name, "D1", days=150, like="BTCUSD" if number < 2 else "EURUSD", seed=number)
    answer = _ask(symbols=",".join(names), timeframe="D1")
    assert set(_rows(answer)) == set(names)
    assert answer["window"]["until"] == "2026-12-18T22:00Z"

    rows = market.bars["AUDUSD", 16408]  # A market without a bar since Wednesday is still left out.
    market.bars["AUDUSD", 16408] = rows[rows["time"] < market.raw(utc("2026-12-16 12:00"))]
    market.symbols["AUDUSD"].last_quote = utc("2026-12-16 21:59")
    assert set(_rows(_ask(symbols=",".join(names), timeframe="D1"))) == set(names) - {"AUDUSD"}


def test_a_stock_can_be_compared_by_the_minute_after_a_weekend(market):
    """Its last 450 minutes reach back to Thursday, which was taken for a symbol that hardly trades."""
    market = market("2026-12-21 14:45:30")
    for symbol in ("TSLA.NAS", "US500"):
        market.load(symbol, "M1", 8)
    answer = _ask(symbols="TSLA.NAS", benchmark="US500", timeframe="M1", volatility_lookback=300)
    assert answer["status"] == "compared", answer


@pytest.mark.parametrize("selector", ["group", "symbols"])
def test_one_symbol_without_recent_bars_does_not_stop_a_ranking(pairs, selector):
    """In a group, one delisted symbol made the ranking of all others 'incomparable'."""
    rows = pairs.bars["AUDUSD", 16385]
    pairs.bars["AUDUSD", 16385] = rows[rows["time"] < pairs.raw(utc("2026-12-20 12:00"))]
    pairs.symbols["AUDUSD"].last_quote = utc("2026-12-18 21:30")
    answer = _ask(**({"group": "Forex"} if selector == "group" else {"symbols": ",".join(PAIRS)}))
    assert set(_rows(answer)) == set(PAIRS) - {"AUDUSD"}
    assert "Left out for newest bars" in texts(answer) and "AUDUSD" in texts(answer)


def test_a_symbol_whose_first_bar_is_still_forming_is_named(pairs):
    """It was missing in the ranking without a word."""
    pairs.bars["AUDUSD", 16385] = pairs.bars["AUDUSD", 16385][-1:]
    answer = _ask(symbols=",".join(PAIRS))
    assert set(_rows(answer)) == set(PAIRS) - {"AUDUSD"}
    assert "Left out for bars that could not be loaded or used: AUDUSD." in texts(answer)
    # Who asked for these symbols could take the first of the others for the leader of all.
    assert answer["partial_failure"] is True and [row["symbol"] for row in answer["skipped"]] == ["AUDUSD"]
    assert "symbols_left_out" in [warning.get("code") for warning in answer["warnings"]]


def test_a_symbol_that_shares_no_hours_with_the_others_is_left_out(market):
    market = market("2026-12-22 15:30")
    for number in range(3):
        market.trade(f"STOCK{number}", "H1", days=60, like="TSLA.NAS", seed=number)
    market.trade("ODD", "H1", days=60, like="EURUSD")
    rows = market.bars["ODD", 16385]
    market.bars["ODD", 16385] = rows[(rows["time"] % 86_400 < 10 * 3_600) | (rows["time"] >= rows["time"][-2])]
    answer = _ask(symbols="STOCK0,STOCK1,STOCK2,ODD")
    assert set(_rows(answer)) == {"STOCK0", "STOCK1", "STOCK2"}
    assert "trading hours that leave too few shared bars: ODD" in texts(answer)


def test_a_symbol_that_hardly_trades_does_not_make_the_others_load_months(market):
    market = market()
    market.trade("BTCUSD", "M1", days=2)
    market.load("EURUSD", "M1", 5)
    market.load("BTCUSD", "M1", 5)
    market.add("RARE", path="Crypto", price=5.0)
    # Two minutes with a price in every four hours, so that 100 of them take more than a week.
    market.add_bars("RARE", 1, [market.now - 120 - 14_400 * step - 60 * minute for step in range(200) for minute in (0, 1)])
    market.reads.clear()
    answer = _ask(symbols="EURUSD,BTCUSD,RARE", timeframe="M1")
    assert set(_rows(answer)) == {"EURUSD", "BTCUSD"}
    assert "bars that are too far apart: RARE" in texts(answer)
    assert max(rows for _kind, rows in market.reads) < 300


def test_more_symbols_than_allowed_are_named_and_open_markets_come_first(market):
    market = market("2026-12-22 02:10")
    del market.symbols["US500"], market.symbols["BTCUSD"], market.symbols["TSLA.NAS"]
    for number in range(5):
        market.trade(f"ASTOCK{number}", "H1", days=60, like="TSLA.NAS", seed=number)
    for number, name in enumerate(PAIRS[:4]):
        market.trade(name, "H1", days=30, like="EURUSD", seed=number)
    answer = _ask(max_symbols=4)
    assert set(_rows(answer)) == set(PAIRS[:4])
    assert "9 symbols match, and only 4 of them are compared, open markets first." in texts(answer)


def test_other_spellings_are_understood_and_unknown_names_are_named(pairs):
    answer = _ask(symbols="EUR/USD,gbpusd,USDJPY,NOTREAL")
    assert set(_rows(answer)) == {"EURUSD", "GBPUSD", "USDJPY"}
    assert "Not in the broker's list, and left out: NOTREAL." in texts(answer)
    assert "Read EUR/USD as EURUSD." in texts(answer)
    assert _ask(symbols="GBPUSD", benchmark="EUR/USD")["compared_with"] == "EURUSD"


@pytest.mark.parametrize(("request_", "code", "words"), [
    ({"symbols": "EURUSD,GBPUSD", "benchmark": "NOTREAL"}, "benchmark_not_found", "NOTREAL"),
    ({"symbols": "NOPE,NEITHER"}, "symbol_not_found", "none of the requested"),
    ({"symbols": "EURUSD,NOTREAL"}, "insufficient_data", "Fewer than two symbols"),
    ({"symbols": "eurusd", "benchmark": "EUR/USD"}, "insufficient_data", "EURUSD cannot be compared with itself."),
    ({"symbols": ",".join(PAIRS), "max_symbols": 3}, "candidate_limit_exceeded", "max_symbols is 3"),
    ({"group": "NoSuchGroup"}, "symbol_group_error", "NoSuchGroup"),
])
def test_a_request_that_cannot_work_says_why(pairs, request_, code, words):
    pairs.reads.clear()
    answer = _ask(**request_)
    assert answer["error_code"] == code
    assert words in answer["error"]
    if code != "insufficient_data":
        assert pairs.reads == []


def test_a_benchmark_without_enough_bars_is_an_error(pairs):
    pairs.add("EMPTY", path="Indices")
    pairs.trade("NEW", "H1", days=2, like="EURUSD", seed=9, size=1e-4)
    for benchmark, code in (("EMPTY", "no_data"), ("NEW", "benchmark_history_unavailable")):
        answer = _ask(symbols="EURUSD,GBPUSD", benchmark=benchmark)
        assert answer["error_code"] == code
        assert f"The benchmark {benchmark} cannot be compared with" in answer["error"]


def test_groups_can_be_written_with_repeated_separators(pairs):
    assert _ask(group="Forex\\\\Majors")["symbols_ranked"] == 8


def test_filters_say_what_they_left_out(pairs):
    spread = _ask(symbols=",".join(PAIRS), max_spread_pct=0.0)
    assert (spread["status"], spread["leaders"]) == ("no_matches", [])
    assert "spread above max_spread_pct (8)" in spread["message"]
    ticks = _ask(symbols=",".join(PAIRS), min_tick_volume=10_000)
    assert "fewer ticks than min_tick_volume (8)" in ticks["message"]
    pairs.symbols["GBPUSD"].last_quote = pairs.now - 3 * 3_600
    assert "GBPUSD" not in _rows(_ask(symbols=",".join(PAIRS), max_spread_pct=1.0))
    pairs.bars["EURUSD", 16385]["tick_volume"] = 20
    one = _ask(symbols="EURUSD,USDJPY", benchmark="USDCHF", min_tick_volume=50, detail="full")
    assert (one["status"], one["leaders"][0]["symbol"]) == ("compared", "USDJPY")
    assert one["skipped"] == [{"symbol": "EURUSD", "reason": "fewer ticks than min_tick_volume"}]


def test_the_past_can_be_replayed(pairs):
    """as_of sees neither later prices nor today's quotes."""
    request = {"symbols": ",".join(PAIRS), "as_of": "2026-12-15T12:30:00Z", "detail": "full"}
    before = _ask(**request)
    assert before["window"]["until"] == "2026-12-15T12:00Z"
    pairs.calls.clear()
    for name in PAIRS:
        rows = pairs.bars[name, 16385]
        for field in ("open", "high", "low", "close"):
            rows[field][rows["time"] >= pairs.raw(utc("2026-12-15 12:00"))] *= 10
    assert _ask(**request) == before
    assert "spread_pct" not in before["leaders"][0]
    assert "warnings" not in before


@pytest.mark.parametrize(("as_of", "until"), [
    ("2026-12-14", "2026-12-15T00:00Z"), ("2026-12-14T23:59:59.999999Z", "2026-12-14T23:00Z"),
    ("2026-12-14T07:00:00-05:00", "2026-12-14T12:00Z"),
])
def test_a_day_includes_the_bar_that_closes_at_its_end(pairs, as_of, until):
    assert _ask(symbols="EURUSD,GBPUSD", as_of=as_of)["window"]["until"] == until


@pytest.mark.parametrize(("request_", "words"), [
    ({"as_of": "invalid", "symbols": "EURUSD,GBPUSD"}, "valid date"),
    ({"as_of": "2999-01-01", "symbols": "EURUSD,GBPUSD"}, "future"),
    ({"as_of": "2025-01-01"}, "explicit symbols"),
    ({"as_of": "2025-01-01", "symbols": "EURUSD,GBPUSD", "max_spread_pct": .1}, "current quotes"),
    ({"symbols": "EURUSD"}, "at least two comma-separated symbols"),
])
def test_requests_without_an_answer_are_refused(request_, words):
    with pytest.raises(ValueError, match=words):
        MarketRelativeStrengthRequest(**request_)


def test_equal_scores_have_no_leader(pairs):
    pairs.bars["GBPUSD", 16385] = pairs.bars["EURUSD", 16385].copy()
    answer = _ask(symbols="EURUSD,GBPUSD")
    assert (answer["status"], answer["leaders"], answer["laggards"]) == ("tied", [], [])


def test_breadth_is_left_out_for_currency_pairs(pairs):
    assert "breadth" not in _ask(symbols=",".join(PAIRS))
    pairs.trade("BTCUSD", "H1", days=30, drift=1e-4)
    breadth = _ask(symbols="EURUSD,USDCHF,BTCUSD")["breadth"]
    assert breadth["rose"]["60"] in (0.33, 0.67)
    assert set(breadth) == {"rose", "above_sma20", "above_sma50"}


def test_the_limit_is_shared_by_both_ends(pairs):
    answer = _ask(symbols=",".join(PAIRS), limit=3)
    assert ([row["rank"] for row in answer["leaders"]], [row["rank"] for row in answer["laggards"]]) == ([1, 2], [8])
    assert answer["symbols_ranked"] == 8


def test_answers_are_short_and_round(pairs):
    compact, standard, full, summary = (
        _ask(symbols=",".join(PAIRS), limit=4, detail=detail) for detail in ("compact", "standard", "full", "summary")
    )
    assert set(summary["leaders"][0]) == {"symbol", "rank", "score"}
    assert set(compact["leaders"][0]) == {"symbol", "rank", "score", "momentum_pct", "residual_momentum_pct", "spread_pct"}
    assert set(standard["leaders"][0]) - set(compact["leaders"][0]) == {
        "volatility_pct", "tick_volume", "above_sma20", "above_sma50",
    }
    assert "quote_quality" in full["leaders"][0]
    text = json.dumps(compact)
    assert len(text) < 1_300
    assert max(len(number.split(".")[1].rstrip("}],")) for number in text.split() if number[:1] in "-0123456789" and "." in number) <= 5


@pytest.mark.parametrize("pc_error", [0, -20])
def test_a_scan_waits_once_for_all_symbols(market, pc_error):
    """With a PC clock 20 seconds behind the broker's, every symbol used to wait for a second on short timeframes."""
    market = market("2026-12-22 15:30:05")
    for number, name in enumerate(PAIRS):
        market.trade(name, "M1", "M5", days=2, like="EURUSD", seed=number)
    market.pc_error = pc_error
    asked_at = market.now
    answer = _ask(symbols=",".join(PAIRS), timeframe="M5")
    assert answer["window"]["until"] == "2026-12-22T15:30Z"
    assert market.now - asked_at < 3


def test_bars_that_arrive_late_are_asked_for_again(pairs):
    pairs.lag(3, "2026-12-22 09:00")
    answer = _ask(symbols=",".join(PAIRS))
    assert set(_rows(answer)) == set(PAIRS)
    assert answer["window"]["until"] == "2026-12-22T15:00Z"


def test_bars_that_stay_missing_are_named_once_for_all_symbols(pairs):
    """After the computer has slept, all symbols can lack their newest bars. Each had a warning of its own."""
    pairs.lag(1_000, "2026-12-22 09:00")
    warnings = [warning["message"] for warning in _ask(symbols=",".join(PAIRS))["warnings"]]
    assert [text for text in warnings if "loading" in text] == [
        f"Recent bars may still be loading, so try again in a few seconds: {', '.join(PAIRS)}."
    ]
    assert len(warnings) == 2  # The other one says how old the newest shared bar is.
