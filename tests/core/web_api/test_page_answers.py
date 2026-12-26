"""What the page gets from the API. Its own tests read the answers from webui/src/test/answers.json.

If an answer has other fields than before, this test records it anew and fails once. Then run ``npm test`` and
``npm run typecheck`` in webui/, adapt the page if they fail, and commit the file.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.core.trading.use_cases.keys import shared_store
from tests._terminal import utc
from tests.trading._broker import LOST, Broker
from tests.trading.ideas._market import add_bars

from ._broker import local_client

ANSWERS = Path(__file__).parents[3] / "webui" / "src" / "test" / "answers.json"
ORDER = {"symbol": "EURUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.09, "take_profit": 1.12}
CHART = {"symbol": "EURUSD", "timeframe": "H1", "timestamp_format": "epoch", "allow_stale": True}
# Minutes, hours and days, with moves that fit to each other.
BARS = {1: (6_000, 0.00012), 16385: (2_200, 0.001), 16388: (1_200, 0.002), 16408: (400, 0.004)}


def outline(value: Any) -> Any:
    """What the page relies on: names, kinds of values, and words that stand for something, such as probably_open."""
    if isinstance(value, dict):
        return {name: "text" if name.endswith("_id") else outline(item) for name, item in value.items()}
    if isinstance(value, list):
        kinds: list = []
        for kind in map(outline, value):
            if kind not in kinds:
                kinds.append(kind)
        return kinds
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        return value if re.fullmatch(r"[a-z]+(_[a-z]+)*", value) else "text"
    return "number"


@pytest.fixture
def ask(monkeypatch):
    """Ask the API as the page does, on a made-up broker whose clock stands still."""
    shared_store().clear()
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token="secret"))
    client = local_client(headers={"Authorization": "Bearer secret"})

    def _ask(path: str, *, body: Any = None, status: int = 200, key: str = "", **query: Any) -> Any:
        address = f"/api/v1/{path}"
        headers = {"Idempotency-Key": key} if key else {}
        response = client.post(address, json=body, headers=headers) if body else client.get(address, params=query)
        assert response.status_code == status, response.text
        return response.json()

    return _ask


def _with_bars(broker: Broker) -> Broker:
    for timeframe, (count, move) in BARS.items():
        add_bars(broker, timeframe=timeframe, count=count, move=move)
    return broker


def _open_market(broker: Broker, ask: Any) -> dict[str, Any]:
    _with_bars(broker)
    methods = ask("methods")
    return {
        "history": ask("history", limit=120, include_incomplete=False, **CHART),
        "history_live": ask("history", limit=2, include_incomplete=True, **CHART),
        "history_indicators": ask("history", limit=2, include_incomplete=True, indicators="EMA(20), RSI(14)", **CHART),
        "history_looking_ahead": ask(
            "history", limit=2, include_incomplete=True, denoise_method="ema",
            denoise_params=json.dumps({"causality": "zero_phase"}), **CHART,
        ),
        "tick": ask("tick", symbol="EURUSD"),
        "pivots": ask("pivots", symbol="EURUSD", timeframe="D1"),
        "support_resistance": ask("support-resistance", symbol="EURUSD", timeframe="H1"),
        "confluence": ask("confluence", symbol="EURUSD"),
        "volume_profile": ask("volume-profile", symbol="EURUSD", timeframe="H1"),
        "radar": ask("radar", symbols="EURUSD,eurusd,NOSUCH", timeframe="D1"),
        "session_strip": ask("session-strip", symbol="EURUSD"),
        "forecast": ask("forecast/price", body={"symbol": "EURUSD", "horizon": 12, "method": "ensemble"}),
        "volatility": ask("forecast/volatility", body={"symbol": "EURUSD", "horizon": 12}),
        "volatility_methods": {"methods": [
            row for row in ask("volatility/methods")["methods"] if row["method"] in ("adaptive", "theta")
        ]},
        "backtest": ask("backtest", body={"symbol": "EURUSD", "horizon": 3, "steps": 10, "methods": ["theta", "ses"]}),
        "idea_auto": ask("trade-ideas", body={"symbol": "EURUSD"}),
        "idea_long": ask("trade-ideas", body={"symbol": "EURUSD", "direction": "long"}),
        "idea_refused": ask("trade-ideas", body={
            "symbol": "EURUSD", "direction": "long", "stop_loss_pct": 0.01, "take_profit_pct": 0.01,  # The spread is as wide.
        }),
        "methods": {**methods, "methods": [row for row in methods["methods"] if row["method"] in ("ensemble", "holt", "theta")]},
        "tool_details": {name: ask(f"tools/{name}") for name in (
            "trade_place", "forecast_generate", "pivot_compute_points", "support_resistance_levels",
        )},
        "invalid": ask("forecast/price", body={"symbol": "EURUSD", "horizon": 501}, status=422),
        "ready": ask("ready"),
    }


def _without_new_quotes(ask: Any, monkeypatch: Any, name: str, last_quote: str, now: str, bars: int) -> dict[str, Any]:
    broker = _with_bars(Broker(last_quote).add(last_quote=last_quote))
    broker.now = utc(now)
    broker.install(monkeypatch)
    return {
        f"history_{name}": ask("history", limit=bars, include_incomplete=False, **CHART),
        f"tick_{name}": ask("tick", symbol="EURUSD"),
        f"radar_{name}": ask("radar", symbols="EURUSD", timeframe="D1"),
    }


def _orders(broker: Broker, ask: Any) -> dict[str, Any]:
    def place(**changes: Any) -> Any:
        body = {"arguments": {**ORDER, **changes}, "confirm": True}
        return ask("tools/trade_place/invoke", body=body, key="a", status=400 if broker.replies == [10006] else 200)

    answers = {"order_preview": place(dry_run=True)}
    broker.replies = [10006]
    answers["order_refused"] = place(dry_run=False)
    answers["order_filled"] = place(dry_run=False)
    answers["order_repeated"] = place(dry_run=False)
    broker.open(1, 0.2, 1.1025, sl=1.11, tp=1.08)
    answers["exposure"] = ask("exposure", symbol="EURUSD")
    broker.replies = [LOST]
    body = {"arguments": {**ORDER, "dry_run": False}, "confirm": True}
    answers["order_unclear"] = ask("tools/trade_place/invoke", body=body, key="b")
    shared_store().reserve("c")  # The first request with this key has not ended.
    answers["order_running"] = ask("tools/trade_place/invoke", body=body, key="c", status=409)
    return answers


def test_the_page_is_tested_with_the_answers_that_it_gets(monkeypatch, ask):
    broker = Broker().add().install(monkeypatch)
    answers = {**_open_market(broker, ask), **_orders(broker, ask)}
    broker.connected = False
    answers["not_ready"] = ask("ready", status=503)
    # A weekend, and an open market in which nobody trades.
    answers |= _without_new_quotes(ask, monkeypatch, "closed", "2026-12-18 21:59:59", "2026-12-20 12:00", bars=120)
    answers |= _without_new_quotes(ask, monkeypatch, "quiet", "2026-12-22 13:50:00", "2026-12-22 14:00", bars=2)
    recorded = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    changed = [name for name in {**answers, **recorded} if outline(answers.get(name)) != outline(recorded.get(name))]
    if changed:
        # The others stay as they are, with their old times and numbers.
        kept = {name: answer if name in changed else recorded[name] for name, answer in answers.items()}
        lines = ",\n".join(f"{json.dumps(name)}: {json.dumps(answer)}" for name, answer in kept.items())
        ANSWERS.write_text(f"{{\n{lines}\n}}\n", encoding="utf-8", newline="\n")
    assert not changed, "These answers have changed, and answers.json is up to date again. Run the tests of webui/."
