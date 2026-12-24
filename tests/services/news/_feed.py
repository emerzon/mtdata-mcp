"""Made-up providers below the news tool, with a clock that stands still."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from mtdata.core import news as tool
from mtdata.services import unified_news as service
from mtdata.services.finviz import get_economic_calendar
from tests.services.news._file import record, write

NOW = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)  # Wednesday, 10:00 in New York
_BROKER = {
    "EURUSD": ("Forex\\EURUSD", "Euro vs US Dollar", "EUR", "USD"),
    "USDJPY": ("Forex\\USDJPY", "US Dollar vs Japanese Yen", "USD", "JPY"),
    "EURGBP": ("Forex\\EURGBP", "Euro vs Great Britain Pound", "EUR", "GBP"),
    "US500": ("Indices\\US500", "US 500 Index", "USD", "USD"),
    "GER40": ("Indices\\GER40", "Germany 40 Index", "EUR", "EUR"),
    "XAUUSD": ("Metals\\XAUUSD", "Gold vs US Dollar", "XAU", "USD"),
    "BTCUSD": ("Crypto\\BTCUSD", "Bitcoin vs US Dollar", "BTC", "USD"),
    "AAPL.NAS": ("Stock CFD's\\Nasdaq\\AAPL.NAS", "Apple Inc", "USD", "USD"),
}


def ago(minutes: float = 0, **more: float) -> datetime:
    return NOW - timedelta(minutes=minutes, **more)


def headline(
    title: str, minutes: float = 5, *, source: str = "Reuters", link: str = "", date: Any = None
) -> Dict[str, Any]:
    """A row of Finviz. ``date`` replaces the time by a text such as "Dec-01"."""
    link = link or f"https://example.test/{source}/{title}".replace(" ", "-")
    return {"Title": title, "Source": source, "Date": date or ago(minutes).isoformat(), "Link": link}


def release(event: str, date: str, ticker: str = "UNITEDSTANONFAR", importance: int = 3, **more: Any) -> Dict[str, Any]:
    """A row of the calendar. ``date`` is New York time, for example "2026-12-04T08:30:00"."""
    return {
        "calendarId": f"{event} {date}", "ticker": ticker, "event": event, "category": event, "date": date,
        "reference": None, "actual": None, "forecast": None, "previous": None, "importance": importance, "allDay": False,
    } | more  # fmt: skip


def mt5_headline(title: str, minutes: float = 5, *, source: str = "Dow Jones") -> Dict[str, Any]:
    """A headline that the terminal has stored."""
    return {"subject": title, "source": source, "published_at": ago(minutes)}


class Feed:
    """What the providers hold. Tests fill it and ask with ``news``."""

    def __init__(self, monkeypatch: Any, folder: Path) -> None:
        self.monkeypatch = monkeypatch
        self.folder = folder
        self.general: List[Dict[str, Any]] = []
        self.companies: Dict[str, Any] = {}
        self.calendar: List[Dict[str, Any]] = []
        self.mt5: Optional[List[Dict[str, Any]]] = []  # None: there is no news.dat
        self.tables: Dict[str, List[Dict[str, Any]]] = {}
        self.asked: List[tuple] = []
        self.broker = {
            name: SimpleNamespace(name=name, path=path, description=text, currency_base=base, currency_profit=profit)
            for name, (path, text, base, profit) in _BROKER.items()
        }
        replaced = {
            "get_general_news": lambda **_: self._answer("general", items=self.general),
            "get_stock_news": self._company,
            "get_economic_calendar": self._releases,
            "get_forex_performance": lambda: self._answer("forex", pairs=self.tables.get("forex", [])),
            "get_crypto_performance": lambda: self._answer("crypto", coins=self.tables.get("crypto", [])),
            "get_futures_performance": lambda: self._answer("futures", futures=self.tables.get("futures", [])),
            "find_news_file": self._news_file,
            "get_symbol_info_cached": lambda name: self.broker.get(name),
            "ensure_mt5_connection_or_raise": lambda: None,
            "broker_now": lambda: None,
            "resolve_broker_symbol_name": lambda name: name,
            "mt5": SimpleNamespace(symbol_info=lambda name: self.broker.get(name)),
            "_import_ycnbc": self._no_cnbc,
            "_news_aggregator": None,
        }
        for name, value in replaced.items():
            monkeypatch.setattr(service, name, value)
        monkeypatch.setattr("mtdata.services.finviz.api.economic_page", self._week)
        self.set_time(NOW)

    def set_time(self, moment: datetime) -> None:
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return moment.astimezone(tz)

        for module in ("mtdata.core.news", "mtdata.services.unified_news", "mtdata.utils.time"):
            self.monkeypatch.setattr(f"{module}.datetime", Clock)
        self.monkeypatch.setattr("mtdata.services.finviz.dates.finviz_now", lambda: moment)

    def _answer(self, what: str, *details: Any, **rows: Any) -> Dict[str, Any]:
        self.asked.append((what, *details))
        ((key, value),) = rows.items()
        return value if isinstance(value, dict) else {"success": True, key: [dict(row) for row in value]}

    def _company(self, ticker: str, **_: Any) -> Dict[str, Any]:
        self.asked.append(("company", ticker))
        page = self.companies.get(ticker)
        if page is None:
            return {"success": False, "error": f"Finviz has no page for {ticker}.", "error_code": "finviz_symbol_not_found"}
        return page if isinstance(page, dict) else {"success": True, "company": "", "news": [dict(row) for row in page]}

    def _releases(self, **days: str) -> Dict[str, Any]:
        return self.calendar if isinstance(self.calendar, dict) else get_economic_calendar(**days)

    def _week(self, monday: str, sunday: str) -> List[Dict[str, Any]]:
        self.asked.append(("calendar", monday, sunday))
        return [dict(row) for row in self.calendar]

    def _news_file(self) -> Optional[str]:
        if self.mt5 is None:
            return None
        rows = [record(row["published_at"].timestamp(), row["subject"], row["source"]) for row in self.mt5]
        return write(self.folder / "news.dat", rows)

    @staticmethod
    def _no_cnbc() -> None:
        raise ImportError("not installed")

    def news(self, symbol: Optional[str] = None, **options: Any) -> Dict[str, Any]:
        return tool.news.__wrapped__(symbol=symbol, **options)


def titles(answer: Dict[str, Any], bucket: str) -> List[str]:
    return [row["title"] for row in answer.get(bucket, [])]
