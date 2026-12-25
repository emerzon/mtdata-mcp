"""Which quote a fill is compared with, and how long the report goes on looking for quotes."""

from __future__ import annotations

import pytest

from ._desk import BUY, SELL, report, rows_of


def test_a_quote_counts_until_the_next_one(desk):
    """The old report dropped fills whose last quote was more than 5 s old, which were those of quiet hours."""
    desk.quote_at(0, 1.1, 1.1002)
    desk.fill_at(40, 1.1003, BUY)

    fill, = report(detail="full")["items"]

    assert (fill["benchmark"], fill["benchmark_price"], fill["quote_age_seconds"]) == ("arrival_quote", 1.1002, 40)
    assert fill["slippage_bps"] == pytest.approx(0.909, abs=0.001)


@pytest.mark.parametrize("window, measured", [(None, False), (300, True)])
def test_but_not_for_ever(desk, window, measured):
    desk.quote_at(0, 1.1).fill_at(90, 1.1001)

    answer = report(**({"quote_window_seconds": window} if window else {}))

    assert ("fills_without_quote" not in answer) is measured


def test_the_last_quote_can_lie_before_the_chunk_of_the_fill(desk):
    desk.quote_at(299, 1.1).fill_at(301, 1.1001)

    assert report()["slippage"][0]["mean_bps"] == 0


def test_an_order_is_compared_with_the_quote_when_it_was_sent(desk):
    desk.quote_at(0, 1.1, 1.1001).quote_at(9, 1.1010, 1.1011)
    desk.fill_at(10, 1.1011, BUY, sent=5)
    desk.fill_at(10, 1.1010, SELL, sent=5)

    fills = {fill["side"]: fill for fill in report(detail="full")["items"]}

    assert {side: fill["benchmark_price"] for side, fill in fills.items()} == {"BUY": 1.1001, "SELL": 1.1}
    assert fills["BUY"]["slippage_bps"] > 9 and fills["SELL"]["slippage_bps"] < -9
    assert fills["BUY"]["duration_ms"] == report()["market_order_latency_ms"]["median"] == 5_000


def test_quotes_without_a_spread_count(desk):
    """The old report took an older quote instead, and showed improvements that never happened."""
    desk.quote_at(0, 1.1, 1.1002).quote_at(5, 1.1001, 1.1001)
    for side in (BUY, SELL):
        desk.fill_at(6, 1.1001, side)

    answer = report()

    assert answer["slippage"][0]["worst_bps"] == answer["slippage"][0]["mean_bps"] == 0
    assert answer["price_improvement_pct"] == 0


def test_crossed_and_one_sided_quotes_do_not_count(desk):
    desk.quote_at(0, 1.1, 1.1002).quote_at(5, 1.1003, 1.1001).quote_at(6, 0.0, 1.2)
    desk.fill_at(7, 1.1002)

    assert report()["slippage"][0]["mean_bps"] == 0


def test_an_order_that_seems_younger_than_its_fill_has_no_quote_of_its_own(desk):
    desk.quote_every(1, 20).fill_at(10, 1.1001, sent=-3)

    answer = report(detail="full")

    assert "slippage_bps" not in answer["items"][0]
    assert "market_order_latency_ms" not in answer
    assert rows_of(answer, "costs", "part")["spread"]["fills"] == 1  # The quote at the fill is known.


def test_markouts_use_the_quote_in_force_at_their_moment(desk):
    """The old report took the first quote after it, which can be much later."""
    desk.quote_at(0, 1.1, 1.1001).quote_at(4, 1.1005, 1.1006).quote_at(6, 1.1010, 1.1011)
    desk.fill_at(0, 1.1001, BUY)

    markouts = rows_of(report(), "markouts", "seconds")

    assert markouts[1]["mean_bps"] == pytest.approx(-0.45, abs=0.01)  # Half the spread, as nothing has moved yet.
    assert markouts[5]["mean_bps"] == pytest.approx(4.09, abs=0.01)
    assert markouts[30]["mean_bps"] == pytest.approx(8.64, abs=0.01)


def test_a_markout_in_the_future_is_missing(desk):
    desk.now = desk.moment(10)
    desk.quote_every(1, 11).fill_at(8, 1.1001)

    assert {row["seconds"]: row["fills"] for row in report()["markouts"]} == {1: 1, 5: 0, 30: 0}


def test_nearby_fills_share_what_is_read(desk):
    desk.quote_every(1, 120)
    for seconds in range(10, 60):
        desk.fill_at(seconds, 1.1001)

    assert (report()["fills"], len(desk.tick_requests)) == (50, 1)


def test_a_late_markout_reads_only_around_its_moment(desk):
    desk.quote_every(10, 4_000).fill_at(10, 1.1001)

    assert report(markout_seconds=[1, 5, 3_600])["markouts"][-1]["fills"] == 1
    assert len(desk.tick_requests) == 2


def test_the_search_ends_where_the_broker_has_no_more_quotes(desk):
    """The old report asked three times for each of 1,500 fills, with pauses."""
    for hour in range(300):
        desk.fill_at(-3_600 * 0.5 * hour, 1.1001, commission=-0.5)
    desk.quote_every(1, 60)

    before = desk.now
    answer = report(minutes_back=20_000, limit=1_000)

    assert answer["fills"] == 300
    assert answer["fills_without_quote"] == 299
    assert len(desk.tick_requests) <= 12
    assert desk.now == before
    assert rows_of(answer, "costs", "part")["commission_and_fees"]["amount"] == 150


def test_a_slow_terminal_is_not_kept_busy(desk):
    desk.read_seconds = 4.0
    desk.quote_every(30, 40 * 300)
    for chunk in range(40):
        desk.fill_at(300 * chunk + 60, 1.1001)

    answer = report()

    assert 0 < answer["slippage"][0]["measured"] < 5
    assert any("Quotes were read for 15 s and no longer" in warning for warning in answer["warnings"])


def test_a_quote_that_was_not_read_is_not_replaced_by_an_older_one(desk):
    """The price jumps at the start of the next chunk of quotes, for which there is no time left."""
    desk.read_seconds = 16.0
    desk.quote_every(1, 300).quote_at(301, 1.2)
    desk.fill_at(290, 1.1001)

    answer = report()

    assert (answer["fills"], "fills_without_quote" in answer) == (1, False)
    assert {row["seconds"]: row["fills"] for row in answer["markouts"]} == {1: 1, 5: 1, 30: 0}


def test_a_read_that_fails_once_is_tried_again(desk):
    desk.quote_every(1, 60).fill_at(20, 1.1001)
    read, failures = desk.copy_ticks_range, [None]
    desk.copy_ticks_range = lambda *request: failures.pop() if failures else read(*request)

    assert "fills_without_quote" not in report()


def test_a_symbol_that_is_gone_does_not_stop_the_report(desk):
    desk.quote_every(1, 60)
    for seconds in range(20, 40):
        desk.fill_at(seconds, 1.1001, commission=-0.1)
        desk.fill_at(seconds, 70.0, name="CRUDE.SEP", commission=-0.2)

    answer = report()

    assert answer["success"] is True
    assert (answer["fills"], answer["fills_without_quote"], answer["slippage"][0]["measured"]) == (40, 20, 20)
    assert rows_of(answer, "costs", "part")["commission_and_fees"]["amount"] == 6.0
    assert [name for name, *_ in desk.tick_requests] == ["EURUSD"]
    assert any("did not return all quotes of CRUDE.SEP" in warning for warning in answer["warnings"])


def test_a_lost_connection_does(desk, monkeypatch):
    from mtdata.utils.mt5 import MT5ConnectionError

    desk.quote_every(1, 60).fill_at(20, 1.1001)

    def fail(*_args, **_settings):
        raise MT5ConnectionError("The terminal is gone.")

    monkeypatch.setattr("mtdata.analytics.execution_quality.fetch_tick_frame", fail)

    assert (report()["success"], report()["error"]) == (False, "The terminal is gone.")
