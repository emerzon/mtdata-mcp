"""Yahoo and Tradier on a made-up option market, below the HTTP library: our requests and parsing run unchanged.

Yahoo's fields are those of its public option page. Tradier's come from the source of openbb-tradier 1.5.1, because no live
answer was recorded.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Callable, Dict, List, NamedTuple, Optional
from urllib.parse import parse_qsl, unquote, urlsplit
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter

from mtdata.services import options_service

NEW_YORK = ZoneInfo("America/New_York")


class Request(NamedTuple):
    provider: str
    path: str
    params: Dict[str, str]


def answer(body: Any, status: int = 200, **headers: str) -> requests.Response:
    """An HTTP response. Texts are sent as they are, everything else as JSON."""
    response = requests.Response()
    response.status_code = status
    response.headers.update({name.replace("_", "-"): value for name, value in headers.items()})
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    response.url = "https://provider.example/options?crumb=SESSION"
    return response


def contract(side: str, strike: float, **values: Any) -> Dict[str, Any]:
    """An option with a bid of 1.00 and an ask of 1.10, quoted and traded a few seconds ago."""
    return {
        "side": side, "strike": strike, "bid": 1.0, "ask": 1.1, "last": 1.05, "volume": 50, "open_interest": 400,
        "iv": 0.3, "quote_age": 2.0, "trade_age": 20.0, "root": None, "size": 100, "greeks": {}, **values,
    }


class OptionMarket:
    """One underlier and its chains. Set ``fails`` to break a provider: a response or an exception by provider."""

    def __init__(self, monkeypatch: Any) -> None:
        self.symbol, self.spot, self.spot_age, self.kind = "AAPL", 230.0, 1.0, "stock"
        self.now = dt.datetime(2026, 12, 1, 11, 0, tzinfo=NEW_YORK)  # A Tuesday, 90 minutes after the open.
        self.chains: Dict[str, List[Dict[str, Any]]] = {}
        self.greeks_age = 40 * 60.0
        self.yahoo_quote: Dict[str, Any] = {}
        self.fails: Dict[str, Any] = {}
        self.requests: List[Request] = []
        self.pauses: List[float] = []
        self._monkeypatch = monkeypatch
        monkeypatch.setattr(HTTPAdapter, "send", lambda adapter, request, **options: self._send(request))
        monkeypatch.setattr(options_service._time, "time", lambda: self.now.timestamp())
        monkeypatch.setattr(options_service._time, "sleep", self.pauses.append)
        monkeypatch.setattr(options_service, "_YAHOO_SESSION", None)
        monkeypatch.setattr(options_service, "_YAHOO_CRUMB", None)
        monkeypatch.setattr(options_service, "_YAHOO_LAST_REQUEST_MONOTONIC", 0.0)
        self.use("yahoo")

    def use(self, provider: str, key: Optional[str] = None) -> None:
        for name, value in {"provider": provider, "api_key": key, "base_url": "https://api.tradier.com/v1"}.items():
            self._monkeypatch.setattr(options_service.options_data_config, name, value)

    def asked(self, provider: str) -> List[Request]:
        return [request for request in self.requests if request.provider == provider]

    def _send(self, prepared: requests.PreparedRequest) -> requests.Response:
        parts = urlsplit(prepared.url)
        provider = "tradier" if "tradier.com" in parts.netloc else "yahoo"
        request = Request(provider, unquote(parts.path), dict(parse_qsl(parts.query)))
        self.requests.append(request)
        failure = self.fails.get(provider)
        failure = failure(request) if callable(failure) else failure
        if isinstance(failure, Exception):
            raise failure
        if failure is not None:
            return failure
        reply: Callable[[Request], Any] = self._tradier if provider == "tradier" else self._yahoo
        return answer(reply(request))

    def _seconds_ago(self, age: Optional[float]) -> int:
        return 0 if age is None else int(self.now.timestamp() - age)

    def _code(self, row: Dict[str, Any], expiration: str) -> str:
        day = dt.date.fromisoformat(expiration)
        letter = "C" if row["side"] == "call" else "P"
        return f"{row['root'] or self.symbol}{day:%y%m%d}{letter}{round(row['strike'] * 1000):08d}"

    def _yahoo(self, request: Request) -> Dict[str, Any]:
        def epoch(day: str) -> int:
            return int(dt.datetime.fromisoformat(f"{day}T00:00:00+00:00").timestamp())

        listed = sorted(self.chains)
        if not listed:
            return {"optionChain": {"result": [], "error": None}}
        chosen = next((day for day in listed if str(epoch(day)) == request.params.get("date")), listed[0])
        rows: Dict[str, List[Dict[str, Any]]] = {"call": [], "put": []}
        for row in self.chains[chosen]:
            rows[row["side"]].append({
                "contractSymbol": self._code(row, chosen), "strike": row["strike"], "currency": "USD",
                "lastPrice": row["last"], "change": 0.1, "percentChange": 5.0, "volume": row["volume"],
                "openInterest": row["open_interest"], "bid": row["bid"], "ask": row["ask"],
                "contractSize": "REGULAR" if row["size"] == 100 else row["size"], "expiration": epoch(chosen),
                "lastTradeDate": self._seconds_ago(row["trade_age"]), "impliedVolatility": row["iv"],
                "inTheMoney": (row["strike"] < self.spot) == (row["side"] == "call"),
            })
        quote = {
            "symbol": request.path.rsplit("/", 1)[-1], "quoteType": "INDEX" if self.kind == "index" else "EQUITY",
            "regularMarketPrice": self.spot, "regularMarketTime": self._seconds_ago(self.spot_age), "currency": "USD",
            "marketState": "REGULAR", "exchange": "NMS", "fullExchangeName": "NasdaqGS", "exchangeDataDelayedBy": 0,
            "exchangeTimezoneName": "America/New_York", "quoteSourceName": "Nasdaq Real Time Price", **self.yahoo_quote,
        }
        options = [{"expirationDate": epoch(chosen), "calls": rows["call"], "puts": rows["put"]}]
        result = {"expirationDates": [epoch(day) for day in listed], "quote": quote, "options": options}
        return {"optionChain": {"result": [result], "error": None}}

    def _tradier(self, request: Request) -> Dict[str, Any]:
        def clock(age: Optional[float]) -> int:
            return 1000 * self._seconds_ago(age)

        if request.path.endswith("/expirations"):
            return {"expirations": {"date": sorted(self.chains)} if self.chains else None}
        if request.path.endswith("/quotes"):
            return {"quotes": {"quote": {
                "symbol": request.params["symbols"], "description": "Apple Inc", "exch": "Q", "type": self.kind,
                "last": self.spot, "trade_date": clock(self.spot_age), "bid": self.spot - 0.01, "ask": self.spot + 0.01,
                "bid_date": clock(self.spot_age), "ask_date": clock(self.spot_age),
            }}}
        expiration, rows = request.params["expiration"], []
        updated = dt.datetime.fromtimestamp(self._seconds_ago(self.greeks_age), dt.timezone.utc)
        for row in self.chains[expiration]:
            greeks = {"bid_iv": 0.0, "mid_iv": row["iv"], "ask_iv": 0.0, "smv_vol": 0.0, **row["greeks"]}
            greeks["updated_at"] = f"{updated:%Y-%m-%d %H:%M:%S}"
            rows.append({
                "symbol": self._code(row, expiration), "type": "option", "underlying": request.params["symbol"],
                "root_symbol": row["root"] or self.symbol, "option_type": row["side"], "strike": row["strike"],
                "expiration_date": expiration, "last": row["last"], "change": 0.1, "change_percentage": 5.0,
                "volume": row["volume"], "open_interest": row["open_interest"], "bid": row["bid"], "ask": row["ask"],
                "bid_date": clock(row["quote_age"]), "ask_date": clock(row["quote_age"]),
                "trade_date": clock(row["trade_age"]), "contract_size": row["size"], "greeks": greeks,
            })
        return {"options": {"option": rows}}
