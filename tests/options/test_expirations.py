"""Which expiration is taken, and how long its options still live."""

import datetime as dt

import pytest

from mtdata.services.options_service import (
    get_options_chain,
    get_options_expirations,
    trading_hours,
)

from ._providers import NEW_YORK, answer, contract


def _at(market, text):
    market.now = dt.datetime.fromisoformat(text).replace(tzinfo=NEW_YORK)


def _list(market, symbol, *days, roots=(None,)):
    market.symbol = symbol
    market.chains = {
        day: [contract(side, 100.0, root=root) for root in roots for side in ("call", "put")] for day in days
    }


@pytest.mark.parametrize("now, chosen", [
    ("2026-08-14 15:59", "2026-08-14"), ("2026-08-14 16:00", "2026-08-21"),
    # The market closes at 13:00 on the day after Thanksgiving and on Christmas Eve,
    ("2026-11-27 12:59", "2026-11-27"), ("2026-11-27 13:00", "2026-12-04"),
    ("2026-12-24 13:00", "2026-12-31"),
    # but not before Juneteenth, nor before an Independence Day that is observed on a Friday.
    ("2026-06-18 15:59", "2026-06-18"), ("2026-07-02 15:59", "2026-07-02"),
])
def test_the_next_expiration_still_trades(market, now, chosen):
    _at(market, now)
    today = dt.date.fromisoformat(now[:10])
    _list(market, "AAPL", today.isoformat(), (today + dt.timedelta(days=7)).isoformat())

    result = get_options_chain("AAPL")

    assert result["expiration"] == chosen
    assert result["expiration_status"] == "listed"


def test_vix_options_end_with_the_open_of_their_last_day(market):
    _list(market, "VIX", "2026-12-16", "2026-12-23", roots=["VIX"])

    _at(market, "2026-12-16 09:29")
    assert get_options_chain("VIX")["expiration"] == "2026-12-16"
    _at(market, "2026-12-16 09:30")
    assert get_options_chain("VIX")["expiration"] == "2026-12-23"


def test_monthly_spx_options_leave_before_the_weekly_ones(market):
    _list(market, "SPX", "2026-12-18", roots=["SPX", "SPXW"])

    _at(market, "2026-12-18 09:00")
    chain = get_options_chain("SPX")
    assert {row["contract"][:4]: row["expires_at"] for row in chain["options"]} == {
        "SPX2": "2026-12-18T14:30:00Z", "SPXW": "2026-12-18T21:00:00Z",
    }

    _at(market, "2026-12-18 11:00")
    chain = get_options_chain("SPX")
    assert {row["contract"][:4] for row in chain["options"]} == {"SPXW"}
    assert "2 contracts are left out" in chain["warnings"][0]


def test_a_day_with_settled_options_only_is_an_error(market):
    _list(market, "SPX", "2026-12-18", "2026-12-31", roots=["SPX"])
    _at(market, "2026-12-18 11:00")

    refused = get_options_chain("SPX")

    assert refused["error_code"] == "options_expiration_not_listed"
    assert "settled" in refused["error"]
    assert refused["expirations"] == ["2026-12-18", "2026-12-31"]


@pytest.mark.parametrize("wanted, chosen", [
    ("30d", "2026-12-31"), ("45d", "2027-01-15"), ("1d", "2026-12-04"), ("900d", "2027-01-15"),
    ("10d", "2026-12-04"),  # Seven days before and after: the earlier one
])
def test_a_distance_finds_the_nearest_expiration(market, wanted, chosen):
    _list(market, "AAPL", "2026-12-04", "2026-12-18", "2026-12-31", "2027-01-15")

    assert get_options_chain("AAPL", expiration=wanted)["expiration"] == chosen


def test_near_expirations_can_be_passed_over(market):
    _list(market, "AAPL", "2026-12-04", "2026-12-18")

    assert get_options_chain("AAPL", min_days=7)["expiration"] == "2026-12-18"
    refused = get_options_chain("AAPL", min_days=30)
    assert refused["error_code"] == "options_expiration_not_listed"
    assert refused["error"] == "No listed option on AAPL lives for 30 more days."
    assert refused["expirations"] == ["2026-12-04", "2026-12-18"]


def test_a_symbol_whose_options_have_all_expired_is_an_error(market):
    _list(market, "AAPL", "2026-11-20", "2026-11-27")

    refused = get_options_chain("AAPL")

    assert refused["error_code"] == "options_expiration_not_listed"
    assert refused["error"] == "No listed option on AAPL still trades."


def test_a_day_that_is_over_is_called_expired(market):
    _list(market, "AAPL", "2026-11-30", "2026-12-04")

    chain = get_options_chain("AAPL", expiration="2026-11-30")

    assert chain["expiration_status"] == "expired"
    assert {row["days_to_expiry"] for row in chain["options"]} == {0.0}


@pytest.mark.parametrize("now, days", [
    ("2026-12-01 11:00", 17 + 5 / 24),
    ("2026-12-01 20:00", 17),  # Quotes stood still at 16:00,
    ("2026-12-02 09:00", 17),
    ("2026-12-06 12:00", 14),  # and on a Sunday they are those of Friday.
])
def test_time_to_expiry_counts_from_the_quotes(market, now, days):
    _at(market, now)
    _list(market, "AAPL", "2026-12-18")

    assert get_options_chain("AAPL")["options"][0]["days_to_expiry"] == pytest.approx(days, abs=1e-4)


def test_time_to_expiry_counts_from_the_newest_quote_if_it_is_known(market):
    market.use("tradier", "key")
    _at(market, "2026-12-01 20:00")
    market.chains["2026-12-18"] = [
        contract("call", 230.0, quote_age=4 * 3600.0), contract("call", 240.0, quote_age=5 * 3600.0),
    ]

    assert [row["days_to_expiry"] for row in get_options_chain("AAPL")["options"]] == [17.0, 17.0]


def test_impossible_dates_are_not_listed(market):
    epochs = [True, 0, -1, 1e100, float("nan"), 1.5, "soon", 1_700_000_001, 1_700_000_000]
    market.fails["yahoo"] = answer({"optionChain": {"result": [{"expirationDates": epochs}]}})
    assert get_options_expirations("AAPL")["expirations"] == ["2023-11-14"]

    market.use("tradier", "key")
    days = ["2026-02-29", None, "2027-01-15", "2027-01-15", "20270219", "2026-12-18"]
    market.fails["tradier"] = lambda request: (
        answer({"expirations": {"date": days}}) if request.path.endswith("/expirations") else None
    )
    assert get_options_expirations("AAPL")["expirations"] == ["2026-12-18", "2027-01-15"]


def test_a_single_expiration_of_tradier_comes_without_a_list(market):
    market.use("tradier", "key")
    market.fails["tradier"] = lambda request: (
        answer({"expirations": {"date": "2026-12-18"}}) if request.path.endswith("/expirations") else None
    )

    assert get_options_expirations("AAPL")["expirations"] == ["2026-12-18"]


def test_options_do_not_trade_on_weekends_and_holidays():
    assert trading_hours(dt.date(2026, 12, 25)) is trading_hours(dt.date(2026, 12, 26)) is None
    start, end = trading_hours(dt.date(2026, 12, 24))
    assert (f"{start:%H:%M}", f"{end:%H:%M}") == ("09:30", "13:00")
