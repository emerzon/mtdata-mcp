"""What a backtest request accepts, and what it leaves to the backtest."""

import pytest
from pydantic import ValidationError

from mtdata.forecast.requests import ForecastBacktestRequest

NOON = "2026-08-01T12:00:00Z"
MIDNIGHT = "2026-08-01T00:00:00Z"


def test_a_symbol_is_enough():
    request = ForecastBacktestRequest(symbol="EURUSD")
    assert (request.steps, request.spacing, request.lookback, request.methods) == (None, None, None, None)
    # Costs come from the broker.
    assert (request.spread_bps, request.commission_bps_per_side) == (None, None)
    assert (request.slippage_bps, request.include_financing) == (0.2, True)


@pytest.mark.parametrize("settings", [
    {"steps": 2, "spacing": 1}, {"spacing": 11}, {"steps": 3, "spacing": 11},
])
def test_test_points_must_not_overlap(settings):
    with pytest.raises(ValidationError, match="spacing must be greater than or equal to horizon"):
        ForecastBacktestRequest(symbol="BTCUSD", horizon=12, **settings)
    # A single test point has no neighbour.
    assert ForecastBacktestRequest(symbol="BTCUSD", horizon=12, steps=1, spacing=1).spacing == 1


@pytest.mark.parametrize("settings, field", [
    ({"trade_threshold": -0.01}, "trade_threshold"), ({"steps": 0}, "steps"), ({"steps": 201}, "steps"),
    ({"lookback": 0}, "lookback"), ({"params_per_method": {"theta": 5}}, "params_per_method"),
    ({"method": "theta"}, "methods"), ({"target": "price"}, "quantity"),
])
def test_wrong_settings_are_refused(settings, field):
    with pytest.raises(ValidationError, match=field):
        ForecastBacktestRequest(symbol="EURUSD", **settings)


def test_wanted_test_points_are_kept_in_utc_seconds():
    request = ForecastBacktestRequest(
        symbol="BTCUSD", horizon=12, steps=37, spacing=1, anchors=["2026-08-01T00:00:00.999999+00:00", NOON],
    )
    assert request.anchors == [MIDNIGHT, NOON]
    # They replace steps and spacing, which may then have any value.
    assert (request.steps, request.spacing) == (37, 1)


@pytest.mark.parametrize("anchors, message", [
    (["2026-08-01T00:00:00"], "explicit UTC timezone"),
    (["2026-08-01T00:00:00+01:00"], "must use UTC"),
    ([NOON, MIDNIGHT], "strictly increasing"),
    ([MIDNIGHT, "2026-08-01T00:00:00+00:00"], "must be unique"),
    (["2026-08-01T00:00:00.100Z", "2026-08-01T00:00:00.900Z"], "must be unique"),
    ([], "at least 1 item"),
    ([f"2026-08-{day:02d}T{hour:02d}:00:00Z" for day in range(1, 27) for hour in range(8)], "at most 200 items"),
])
def test_ambiguous_test_points_are_refused(anchors, message):
    with pytest.raises(ValidationError, match=message):
        ForecastBacktestRequest(symbol="BTCUSD", anchors=anchors)


def test_the_schema_explains_what_is_chosen_automatically():
    fields = ForecastBacktestRequest.model_json_schema()["properties"]
    wanted = next(option for option in fields["anchors"]["anyOf"] if option.get("type") == "array")
    assert (wanted["minItems"], wanted["maxItems"]) == (1, 200)
    assert "oldest first" in fields["anchors"]["description"]
    assert "in place of steps, spacing and start" in fields["anchors"]["description"]
    for name in ("steps", "spacing", "lookback", "methods", "spread_bps", "commission_bps_per_side"):
        assert "Omit" in fields[name]["description"], name
