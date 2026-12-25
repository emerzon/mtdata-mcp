"""How long a scan takes, and what it says about symbols that it did not reach or could not read."""

import itertools
import math
from types import SimpleNamespace

import pytest

from mtdata.analytics import market_scan as engine
from mtdata.core.symbols import scan as scan_module
from mtdata.shared.error_envelope import normalize_error_payload
from tests._terminal import HOUR

from ._market import ALL, codes, names, rows


@pytest.fixture
def unopened(market):
    """A Market Watch with 40 more symbols, whose bars the terminal has never loaded. Each failed read reports an error."""
    here = market()
    for number in range(40):
        here.add(f"NEW{number:02d}", path="Stocks\\NYSE", price=10.0)
    read = here.copy_rates_from
    here.copy_rates_from = lambda name, *args: None if name.startswith("NEW") else read(name, *args)
    return here


def slow(here, seconds):
    """Let each read of bars take so long."""
    read = here.copy_rates_from

    def copy_rates_from(*args):
        here.wait(seconds)
        return read(*args)

    here.copy_rates_from = copy_rates_from


def test_symbols_without_bars_do_not_hold_up_the_others(unopened):
    """Each of them cost up to 1.5 s, so a group of stocks that was never opened blocked the caller for a minute."""
    before = unopened.now

    answer, leaders = unopened.scan(), unopened.leaders()

    assert unopened.now - before < 5
    assert sorted(names(answer)) == sorted(names(leaders)) == sorted(ALL.split(","))
    [failure] = answer["failed_symbols"]
    assert (failure["count"], len(failure["symbols"]), answer["summary"]["counts"]["skipped_symbols"]) == (40, 10, 40)
    assert "NEW" not in failure["reason"]  # The same reason is told once.
    assert leaders["evaluation_failures"] == {"largest_abs_price_change_pct": [failure]}
    for result in (answer, leaders):
        assert result["partial_failure"] is True and result["ranking_complete"] is False


def test_reasons_are_equal_for_all_symbols_and_can_be_read(market):
    """For F, the share of Ford, "Failed to get rates" became "the symbolailed to get rates"."""
    here = market()
    read = here.copy_rates_from
    for name in ("F", "T"):
        here.add(name, path="Stocks\\NYSE", price=10.0)
    here.copy_rates_from = lambda name, *args: None if name in ("F", "T") else read(name, *args)

    [failure] = here.scan(symbols="F,T,EURUSD")["failed_symbols"]

    assert failure["reason"] == "Failed to get rates for the symbol: (-1, 'Terminal: Call failed')"
    assert failure["symbols"] == ["F", "T"]


def test_bars_that_arrive_during_the_scan_are_used(market):
    """MetaTrader downloads them after the first request. The scan comes back for them at the end."""
    here = market()
    slow(here, 0.1)
    read, asked = here.copy_rates_from, []

    def copy_rates_from(name, *args):
        asked.append(name)
        return None if name == "BTCUSD" and asked.count(name) == 1 else read(name, *args)

    here.copy_rates_from = copy_rates_from

    answer = here.scan(symbols=ALL)

    assert sorted(names(answer)) == sorted(ALL.split(",")) and answer["ranking_complete"] is True
    assert asked.count("BTCUSD") == 2 and asked.count("EURUSD") == 1


def test_a_history_that_grows_during_the_scan_is_read_again(market):
    """MetaTrader can answer with the few bars that it has. They are too few to know what is usual."""
    here = market()
    read, asked = here.copy_rates_from, []

    def copy_rates_from(name, *args):
        asked.append(name)
        return read(name, *args)[-10 if asked.count(name) == 1 else 0:]

    here.copy_rates_from = copy_rates_from

    assert all(row["usual_change_pct"] for row in rows(here.scan(symbols=ALL)))
    assert len(asked) == 8


def test_waiting_for_bars_ends_with_the_time_of_the_scan(unopened):
    """All symbols were reached, so the ranking lacks only those that MetaTrader has no bars of."""
    slow(unopened, 0.2)
    before = unopened.now

    answer = unopened.scan(scan_budget_seconds=10)

    assert 10 <= unopened.now - before < 10.5
    assert "unscanned_symbols" not in answer and answer["failed_symbols"][0]["count"] == 40


def test_however_short_the_time_is_one_symbol_is_read(market, monkeypatch):
    here, ticking = market(), itertools.count()
    symbols = list(here.symbols_get())
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: next(ticking), sleep=here.wait))
    run = engine.scan_symbols(symbols, engine.ScanPlan(), here, budget_seconds=0.5)
    assert (len(run.readings), len(run.unreached)) == (1, 3)


def test_a_scan_stops_when_its_time_is_up(market):
    here = market()
    slow(here, 12.0)

    answer = here.scan(symbols=ALL)
    leaders = here.leaders()

    assert len(names(answer)) == 3 and answer["unscanned_symbols"] == ["BTCUSD"]
    assert (answer["success"], answer["status"], answer["partial"]) == (True, "partial", True)
    assert answer["warning"].startswith("The time of 30 s was up after 3 of 4 symbols.")
    assert "all" not in answer["message"].split()
    assert "--scan-budget-seconds" in answer["remediation"]
    assert leaders["candidate_progress"]["returned"] == 3 and leaders["candidate_page"]["next_offset"] == 3
    assert leaders["ranking_scope"] == "partial_global"
    for result in (answer, leaders):
        assert result["scan_status"] == "time_budget_exhausted" and result["ranking_complete"] is False


def test_no_limit_waits_for_all_symbols(market):
    here = market()
    slow(here, 12.0)
    assert len(names(here.scan(symbols=ALL, scan_budget_seconds=0))) == 4
    assert here.leaders(scan_budget_seconds=0)["ranking_complete"] is True


def test_a_scan_that_ran_out_of_time_says_so_even_if_symbols_failed(unopened):
    """Its status was overwritten, and the advice was to correct missing data instead of allowing more time."""
    slow(unopened, 1.0)

    answer, leaders = unopened.scan(scan_budget_seconds=10), unopened.leaders(scan_budget_seconds=10)

    for result in (answer, leaders):
        assert result["scan_status"] == "time_budget_exhausted" and result["partial"] is True
    assert "--scan-budget-seconds" in leaders["remediation"]
    assert leaders["evaluation_failures"] and answer["failed_symbols"]
    assert len(answer["unscanned_symbols"]) == 34


@pytest.mark.parametrize("arguments", [{}, {"symbols": ALL, "allow_partial": False}])
def test_a_strict_scan_fails_if_symbols_were_not_reached(market, arguments):
    here = market()
    slow(here, 12.0)
    answer = here.scan(**arguments)
    assert answer["success"] is (not arguments)
    if arguments:
        assert (answer["status"], answer["error_code"]) == ("failed", "market_scan_incomplete")
        assert answer["error"].startswith("The time of 30 s was up")


@pytest.mark.parametrize("broken", [["EURUSD"], ["EURUSD", "US500"]])
@pytest.mark.parametrize("allow_partial", [True, False])
def test_symbols_that_cannot_be_judged_make_a_ranking_incomplete(market, broken, allow_partial):
    here = market()
    for name in broken:
        here.bars[name, 16385] = here.bars[name, 16385][:0]

    answer = here.scan(symbols="EURUSD,US500", allow_partial=allow_partial)

    works = allow_partial and len(broken) == 1
    assert (answer["success"], answer["status"]) == (works, "partial" if works else "failed")
    assert answer["ranking_complete"] is False and answer["partial_failure"] is True
    assert answer["message"] == f"Evaluated {2 - len(broken)} symbol(s); {len(broken)} symbol(s) could not be evaluated. Ranking is incomplete."
    assert {"code": "ranking_incomplete", "message": answer["message"]} in answer["warnings"]
    assert answer.get("error_code") == (None if works else "market_scan_incomplete")
    leaders = here.leaders(rank_by="all")
    assert set(leaders["evaluation_failures"]) == {
        "highest_tick_volume", "highest_price_change_pct", "largest_abs_price_change_pct",
    }


def test_a_symbol_that_misses_a_limit_is_no_failure(market):
    answer = market().scan(symbols="EURUSD", min_price_change_pct=99, allow_partial=False)
    assert (answer["success"], answer["status"], answer["ranking_complete"]) == (True, "no_matches", True)


def test_leaders_of_nothing_are_an_error(market):
    here = market()
    here.bars.clear()
    answer = here.leaders()
    assert (answer["success"], answer["error_code"]) == (False, "market_scan_incomplete")
    assert here.leaders(rank_by="spread")["success"] is True


def test_the_window_of_a_scan_is_told(market):
    here = market("2026-12-22 15:30:20")
    slow(here, 0.5)
    window = here.leaders()["sampling_window"]
    assert window["started_at"].startswith("2026-12-22T15:30:20") and window["ended_at"].startswith("2026-12-22T15:30:22")
    assert window["duration_seconds"] == pytest.approx(2.0, abs=0.2)
    assert (window["atomic"], window["comparable"]) == (False, False)


def test_a_jump_of_the_pc_clock_is_no_duration(monkeypatch):
    times = iter([100.0, 40.0])
    monkeypatch.setattr(engine, "broker_now_epoch", lambda: next(times))
    run = engine.scan_symbols([], engine.ScanPlan(), None, budget_seconds=0)
    assert 0 <= run.seconds < 1


@pytest.mark.parametrize("call", ["scan", "leaders", "radar"])
def test_a_wrong_broker_clock_is_named(market, call):
    """Every symbol failed by itself, and nothing told that the clock has to be corrected."""
    here = market()
    here.pc_error = 5 * HOUR
    answer = normalize_error_payload(getattr(here, call)())
    assert (answer["success"], answer["error_code"]) == (False, "mt5_clock_error")
    assert "MT5 keeps" in answer["error"] and "Correct the clock" in answer["remediation"]


def test_a_scan_of_everything_is_bounded(market):
    here = market()
    for number in range(248):
        here.add(f"SYM{number:03d}")
    here.reads.clear()
    answer = here.scan()
    assert answer["error_code"] == "candidate_universe_too_large"
    assert answer["meta"]["stats"] == {"candidate_count": 252, "candidate_cap": 250}
    assert here.reads == []


def test_a_large_catalog_takes_a_few_calls_for_each_symbol(market, monkeypatch):
    """Calls are counted instead of seconds, which depend on what else the computer does."""
    here = market()
    for number in range(600):
        here.add(f"STOCK{number:03d}", path="Stocks\\Test", price=100.0)
    here.quote("STOCK007", 100.0, points=1)
    asked = []
    quote = here.symbol_info_tick
    monkeypatch.setattr(here, "_info", lambda name: vars(here)["symbols"][name])
    monkeypatch.setattr(here, "symbol_info_tick", lambda name: asked.append(name) or quote(name))

    answer = here.leaders(rank_by="spread", category="stocks", universe="all", limit=5, scan_budget_seconds=0)

    assert (answer["ranking_scope"], answer["ranking_complete"], answer["universe_size"]) == ("global", True, 601)
    assert names(answer)[0] == "STOCK007" and len(names(answer)) == 5
    assert len(asked) <= 2 * 601


@pytest.mark.parametrize("failing", [[], ["BTCUSD"]])
def test_a_scan_goes_on_where_it_stopped(market, failing):
    """Symbols that failed count as done, or a scan would never get past them."""
    here = market()
    slow(here, 12.0)
    for name in failing:
        here.bars[name, 16385] = here.bars[name, 16385][:0]

    first = here.leaders(limit=1)
    rest = here.leaders(limit=1, candidate_offset=first["candidate_page"]["next_offset"], scan_budget_seconds=0)

    assert [answer["candidate_page"]["returned"] for answer in (first, rest)] == [3, 1]
    assert ("partial_failure" in first) is bool(failing)
    assert first["candidate_page"]["has_more"] is True and rest["candidate_page"]["next_offset"] is None
    assert all(answer["candidate_page"]["aggregation_required"] for answer in (first, rest))
    assert rest["ranking_scope"] == "candidate_partition" and rest["ranking_complete"] is False


@pytest.mark.parametrize("offset, limit, following", [(0, 5, None), (0, 2, 2), (6, 2, None)])
def test_parts_of_a_catalog(market, offset, limit, following):
    page = market().leaders(candidate_offset=offset, candidate_limit=limit)["candidate_page"]
    assert (page["next_offset"], page["has_more"]) == (following, following is not None)
    assert page["aggregation_required"] is (offset > 0 or limit < 4)
    assert math.isfinite(scan_module._DEFAULT_BUDGET_SECONDS)
