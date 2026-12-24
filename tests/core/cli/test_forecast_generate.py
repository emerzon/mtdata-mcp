"""forecast_generate on the command line: the request that it builds, and what it refuses."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from mtdata.core.cli import api
from mtdata.forecast.requests import ForecastGenerateRequest
from tests.core.cli._program import offer, run


@pytest.fixture
def requests(monkeypatch) -> list[ForecastGenerateRequest]:
    """What a made-up forecast_generate is asked for."""
    received: list[ForecastGenerateRequest] = []

    def forecast_generate(request: ForecastGenerateRequest, **_shared) -> dict:
        received.append(request)
        return {"success": True, "status": "pending"}

    offer(monkeypatch, forecast_generate=forecast_generate)
    return received


def test_a_symbol_is_enough(requests) -> None:
    assert run("forecast_generate", "EURUSD").status == 0
    assert requests[0] == ForecastGenerateRequest(symbol="EURUSD")


@pytest.mark.parametrize(
    ("words", "fields"),
    [
        (["--symbol", "GBPUSD"], {"symbol": "GBPUSD"}),
        (
            [
                "GBPUSD", "--library", "PRETRAINED", "--method", "chronos2", "--timeframe", "d1", "--horizon", "24",
                "--lookback", "200", "--quantity", "Return", "--ci-alpha", "0.1", "--detail", "FULL",
                "--model-cache", "ephemeral",
            ],
            {
                "symbol": "GBPUSD", "library": "pretrained", "method": "chronos2", "timeframe": "D1", "horizon": 24,
                "lookback": 200, "quantity": "return", "ci_alpha": 0.1, "detail": "full", "model_cache": "ephemeral",
            },
        ),
        (["EURUSD", "--method", "sklearn.ensemble.RandomForestRegressor"], {"method": "sklearn.ensemble.RandomForestRegressor"}),
        (["EURUSD", "--detail", "summary"], {"detail": "summary"}),
        (["EURUSD", "--quantity", "volatility", "--proxy", "ABS_RETURN"], {"proxy": "abs_return"}),
        (["EURUSD", "--start", "2026-01-01", "--end", "2026-02-01"], {"start": "2026-01-01", "end": "2026-02-01"}),
        (["EURUSD", "--denoise", "wavelet"], {"denoise": {"method": "wavelet"}}),
        (["EURUSD", "--denoise", "ema", "--denoise-params", "alpha=0.2"], {"denoise": {"method": "ema", "params": {"alpha": 0.2}}}),
        (["EURUSD", "--denoise", "--set", "denoise.method=ema"], {"denoise": {"method": "ema"}}),
        (["EURUSD", "--params", "window_size=64 top_k=20"], {"params": {"window_size": 64, "top_k": 20}}),
        (["EURUSD", "--target-spec", "column=close transform=log"], {"target_spec": {"column": "close", "transform": "log"}}),
        (["EURUSD", "--features", "future_covariates=hour,dow"], {"features": {"future_covariates": "hour,dow"}}),
        # Other commands say params and target_spec. The first names still work here.
        (["EURUSD", "--set", "params.sp=24", "--set", "params.max_epochs=20"], {"params": {"sp": 24, "max_epochs": 20}}),
        (["EURUSD", "--set", "method.sp=24"], {"params": {"sp": 24}}),
        (["EURUSD", "--set", "target.column=open"], {"target_spec": {"column": "open"}}),
    ],
)
def test_options_become_fields_of_the_request(requests, words, fields) -> None:
    ended = run("forecast_generate", *words)

    assert ended.status == 0, ended
    assert {name: getattr(requests[0], name) for name in fields} == fields


def test_a_time_frame_before_the_command_counts(requests) -> None:
    assert run("--timeframe", "D1", "forecast_generate", "EURUSD").status == 0
    assert requests[0].timeframe == "D1"


@pytest.mark.parametrize(
    ("words", "code", "problem"),
    [
        ([], "cli_missing_required", "Missing required argument(s): symbol."),
        (["EURUSD", "--symbol", "GBPUSD"], "cli_invalid_arguments", "either positionally or with --symbol, not both"),
        (["--symbol", "GBPUSD", "EURUSD"], "cli_invalid_arguments", "either positionally or with --symbol, not both"),
        (["EURUSD", "--params", "bad"], "cli_invalid_arguments", "Invalid --params value."),
        (["EURUSD", "--set", "bogus.foo=1"], "cli_invalid_arguments", "Unknown --set section(s): bogus."),
        (["EURUSD", "--set", "params.sp=1", "--set", "method.sp=2"], "cli_invalid_arguments", "method.sp contradicts"),
        (["EURUSD", "--horizon", "0"], "cli_invalid_arguments", "horizon must be between 1 and 500."),
        (["EURUSD", "--timeframe", "M7"], "cli_invalid_arguments", "invalid choice: 'M7'"),
        (["EURUSD", "--verbose"], "cli_invalid_arguments", "--verbose"),
    ],
)
def test_what_does_not_fit_is_a_usage_error(requests, words, code, problem) -> None:
    ended = run("forecast_generate", *words, "--json")

    assert (ended.status, ended.answer["error_code"], requests) == (2, code, [])
    assert problem in ended.answer["error"]
    assert ended.answer["operation"] == "forecast_generate"


@pytest.mark.parametrize("words", [["--async-mode"], ["--async-mode", "true"]])
def test_training_in_the_background_needs_a_process_that_goes_on(requests, words) -> None:
    ended = run("forecast_generate", "EURUSD", *words, "--json")

    assert (ended.status, ended.answer["error_code"], requests) == (2, "cli_background_process_required", [])
    with patch.object(api, "_INTERACTIVE_SHELL_SESSION_DEPTH", 1):
        assert run("forecast_generate", "EURUSD", *words).status == 0
    assert requests[0].async_mode is True


def test_the_help_says_where_to_find_methods_and_models() -> None:
    text = " ".join(run("forecast_generate", "--help").out.split())

    assert "forecast_list_methods names all" in text
    assert "Canonical trained model ID (method/data_scope/params_hash)" in text


def _answer(monkeypatch, answer) -> None:
    def forecast_generate(request: ForecastGenerateRequest, **_shared):
        return answer

    offer(monkeypatch, forecast_generate=forecast_generate)


def test_a_failed_forecast_leaves_with_status_one(monkeypatch) -> None:
    _answer(monkeypatch, {"error": "forecast failed"})

    assert run("forecast_generate", "EURUSD").status == 1


def test_a_text_becomes_an_object_in_json(monkeypatch) -> None:
    _answer(monkeypatch, "text forecast")

    assert run("forecast_generate", "EURUSD", "--json").answer == {"text": "text forecast"}


def test_the_text_shows_the_fields_of_the_answer_and_nothing_else(monkeypatch) -> None:
    _answer(monkeypatch, {
        "forecast_time": ["2026-03-07 18:00"], "forecast_price": [1.17308], "lower_price": [1.1702],
        "upper_price": [1.1729], "method": "arima", "quantity": "price", "detail": "compact", "ci_alpha": 0.05,
        "interval_summary": {"median_width": 0.0027},
    })

    text = run("forecast_generate", "EURUSD").out

    for field in (
        "method: arima", "quantity: price", "detail: compact", "ci_alpha: 0.05", "interval_summary", "forecast_time[1]:",
        "forecast_price[1]:", "lower_price[1]:", "upper_price[1]:",
    ):
        assert field in text
    assert "\nforecast[1]" not in text
    assert "\nci:" not in text
