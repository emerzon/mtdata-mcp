"""Unified news aggregation service with context-aware relevance ranking."""

from __future__ import annotations

import logging
import math
import re
import threading
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from enum import IntEnum
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
)
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import requests
from cachetools import TTLCache, cached
from holidays import country_holidays

from ..utils.mt5 import (
    broker_now,
    ensure_mt5_connection_or_raise,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
)
from ..utils.time import format_datetime_utc
from .finviz import (
    get_crypto_performance,
    get_economic_calendar,
    get_forex_performance,
    get_futures_performance,
    get_general_news,
    get_stock_news,
)
from .finviz.dates import (
    FINVIZ_CALENDAR_TIMEZONE,
    parse_finviz_date_only_token,
    parse_finviz_datetime,
    parse_finviz_publication_date,
)
from .finviz.utils import (
    RELEASE_REGIONS,
    economic_release_country,
    finviz_calendar_impact,
    finviz_percent_value,
)
from .news_embeddings import get_news_embedding_service
from .news_markets import InstrumentContext, describe_instrument
from .news_service import find_news_file, read_news_file
from .news_text import headline_evidence, normalize_news_text
from .news_words import SHOCK, headline_importance, related_words

logger = logging.getLogger(__name__)

_BUCKET_ROWS = 20
_GENERAL_ROWS_OF_SYMBOL = 5
_IMPACT_ROWS = 3
_RECENT_EVENT_ROWS = 5
_FINVIZ_ROWS = 100
_PUBLISHERS_ADD = re.compile(
    r"^(?:UPDATE|WRAPUP) \d+-|^(?:EXCLUSIVE|BREAKING)\b[:-]?"
    r"|\s[-|]\s(?:Reuters|Bloomberg|CNBC|WSJ|MarketWatch|AP|AFP|Yahoo Finance|Barron's|Dow Jones|FT|Investing\.com)$"
)
_SMALL_WORDS = frozenset("a an and as at by for from in is of on or the to with".split())
_NEGATIONS = frozenset("no not never without deny denie fail unlikely cannot t".split())  # t is from won't and didn't
_NEW_YORK = ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)
# How far back the headlines of the terminal are searched. Few of them are about a symbol, and Monday needs Friday's.
_MT5_DAYS = timedelta(days=4)
# How old a headline without a date counts as.
_UNDATED_HOURS = 24.0
_ORIGINS = {"finviz": "https://finviz.com/", "ycnbc": "https://www.cnbc.com/"}
_CNBC_PAGES = ("latest", "world_economy", "central_banks", "energy")


class NewsPriority(IntEnum):
    """Relative priority assigned to a normalized news item."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


def _article_url(link: Optional[str], provider: str) -> Optional[str]:
    """Complete a link. A relative one belongs to the provider's page that it stands on, not to the publisher."""
    link = str(link or "").strip()
    url = urljoin(_ORIGINS.get(provider, ""), link)
    parts = urlparse(url)
    return url if link and parts.scheme in {"http", "https"} and parts.netloc else None


@dataclass
class NewsItem:
    """Normalized cross-source news representation."""

    title: str
    provider: str
    source: str
    kind: str = "headline"
    published_at: Optional[datetime] = None
    publication_date: Optional[str] = None
    timestamp_precision: Optional[str] = None
    source_timezone: Optional[str] = None
    scheduled_at: Optional[datetime] = None
    url: Optional[str] = None
    summary: Optional[str] = None
    category: Optional[str] = None
    priority: NewsPriority = NewsPriority.MEDIUM
    metadata: Dict[str, Any] = field(default_factory=dict)
    relevance_score: float = 0.0  # uncalibrated lexical rank, not a probability
    importance_score: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.kind == "economic_event"
            and self.scheduled_at is None
            and self.published_at is not None
        ):
            self.scheduled_at = self.published_at
            self.published_at = None
        self.url = _article_url(self.url, self.provider)

    def search_text(self) -> str:
        parts = [self.title, self.summary or "", self.category or "", self.source, self.provider]
        for key in ("search_text", "event_for", "market", "ticker"):
            value = self.metadata.get(key)
            if isinstance(value, str) and value:
                parts.append(value)
        return " ".join(part for part in parts if part)

    def dedupe_key(self) -> str:
        title = " ".join(self.title.casefold().split())
        if self.kind == "economic_event":
            occurrence = self.scheduled_at.astimezone(timezone.utc) if self.scheduled_at else None
            if occurrence and self.timestamp_precision == "date_only":
                schedule = occurrence.date().isoformat()
            else:
                schedule = occurrence.isoformat() if occurrence else ""
            return repr((
                self.kind, title, schedule, self.metadata.get("event_for"),
                self.metadata.get("reference_date") or self.metadata.get("reference"),
                self.metadata.get("calendar_id"),
            ))
        if self.url:
            return self.url.strip().lower()
        return f"{self.provider}:{self.published_at or self.publication_date or ''}:{title}"

    def event_time(self) -> Optional[datetime]:
        return self.scheduled_at if self.kind == "economic_event" else self.published_at

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "title": self.title,
            "provider": self.provider,
            "source": self.source,
            "kind": self.kind,
            "url": self.url,
            "summary": self.summary,
            "category": self.category,
            "priority": self.priority.name,
            "relevance_score": round(float(self.relevance_score), 4),
            "importance_score": round(float(self.importance_score), 4),
        }
        if self.published_at is not None:
            payload["published_at"] = self.published_at.isoformat()
        if self.publication_date is not None:
            payload["publication_date"] = self.publication_date
        if self.timestamp_precision is not None:
            payload["timestamp_precision"] = self.timestamp_precision
        if self.source_timezone is not None:
            payload["source_timezone"] = self.source_timezone
        if self.scheduled_at is not None:
            if self.timestamp_precision == "date_only":
                payload["scheduled_at"] = (
                    self.scheduled_at.astimezone(timezone.utc).date().isoformat()
                )
            else:
                payload["scheduled_at"] = self.scheduled_at.isoformat()
        reference_date = self.metadata.get("reference_date") if self.metadata else None
        if isinstance(reference_date, str) and reference_date.strip():
            payload["reference_date"] = reference_date.strip()
        if self.metadata:
            payload["metadata"] = self.metadata
            impact = self.metadata.get("impact")
            if self.kind == "economic_event" and impact not in (None, ""):
                payload["impact"] = impact
        return payload


class NewsSymbolUnavailableError(ValueError):
    """Raised when an authoritative provider rejects an unknown symbol."""


@dataclass(frozen=True)
class NewsRequest:
    """One question: about which instrument, at what time, and for which window if one is wanted.

    Providers note in ``headlines_since`` from when on they know the headlines, because from before some are missing.
    ``notes`` has what else full detail shows about a provider.
    """

    now: datetime
    context: Optional[InstrumentContext] = None
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    with_prices: bool = False
    headlines_since: Dict[str, datetime] = field(default_factory=dict)
    notes: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def last_moment(self) -> datetime:
        """The end of the window, but not after now: nothing is published later."""
        return min(self.end or self.now, self.now)

    def release_days(self) -> tuple[date, date]:
        """The days in New York whose releases are needed: from the last business day to a week ahead, or the window.

        Finviz sends one calendar week per request, so of a long window only the week on both sides of now is read.
        """
        def day(moment: datetime) -> date:
            return moment.astimezone(_NEW_YORK).date()

        week = timedelta(days=7)
        if self.start is None and self.end is None:
            return country_holidays("US").get_nth_working_day(day(self.now), -1), day(self.now + week)
        first, last = self.last_moment - week, max(self.start or self.now, self.now) + week
        return day(max(self.start or first, first)), day(min(self.end or last, last))

    def events_coverage(self) -> str:
        """Say which releases can be in the answer, so that a missing one is not taken for none."""
        first, last = self.release_days()
        others = sorted(self.context.currencies - {"USD"}) if self.context else []
        missing = f" Releases for {' and '.join(others)} are not covered." if others else ""
        return f"US releases from {first} to {last}.{missing}"


# A part of a provider, and how to load it.
Step = tuple[str, Callable[[], List[NewsItem]]]


class NewsSource(Protocol):
    """A provider of news. It must not keep anything about a request, because several run at once."""

    name: str

    def unavailable_reason(self) -> Optional[str]:
        """Say why the source cannot be asked at present, or return None."""
        ...

    def steps(self, request: NewsRequest) -> Iterable[Step]:
        """Name the parts that a request needs. Each is loaded on its own, so that one failure costs only that part."""
        ...


def new_york_day(day: date) -> tuple[datetime, datetime]:
    """Return the first and the last minute of a day in New York, which is what a bare date of Finviz means."""
    return datetime.combine(day, time(), _NEW_YORK), datetime.combine(day, time(23, 59), _NEW_YORK)


def future_marks(published_at: Optional[datetime], now: datetime) -> Dict[str, Any]:
    """Mark a headline that is stamped more than five minutes ahead. The provider's clock or this computer's is wrong."""
    ahead = int((published_at - now).total_seconds()) if published_at else 0
    return {"timestamp_quality": "future_provider_time", "future_by_seconds": ahead} if ahead > 300 else {}


def _safe_text(value: Any) -> str:
    return str(normalize_news_text(str(value if value is not None else "")) or "").strip()


def _normalize_symbol(symbol: Optional[str]) -> Optional[str]:
    text = _safe_text(symbol).upper()
    return text or None


def _economic_reference_date(
    item: Dict[str, Any],
    scheduled_at: Optional[datetime],
) -> Optional[str]:
    existing = item.get("reference_date")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    match = re.fullmatch(
        r"\s*(\d{1,2})/(\d{1,2})\s*",
        str(item.get("reference") or ""),
    )
    if match is None or scheduled_at is None:
        return None
    try:
        month, day = int(match.group(1)), int(match.group(2))
        event_date = parse_finviz_date_only_token(item.get("date")) or scheduled_at.astimezone(_NEW_YORK).date()
        candidates = [
            datetime(year, month, day).date()
            for year in (event_date.year - 1, event_date.year, event_date.year + 1)
        ]
    except ValueError:
        return None
    return min(
        candidates,
        key=lambda candidate: abs((candidate - event_date).days),
    ).isoformat()


def _connect() -> bool:
    """Connect to the terminal and look at its clock. That decides which news file is read, and what its times mean."""
    with suppress(Exception):
        ensure_mt5_connection_or_raise()
        broker_now()
        return True
    return False


def _classify_instrument(symbol: str) -> InstrumentContext:
    """Tell what a symbol stands for, with the broker's spelling and details if a terminal is there."""
    info = None
    with suppress(Exception):
        info = get_symbol_info_cached(symbol)
        if info is None:
            # MT5 names are case-sensitive: EURUSDm.
            symbol = resolve_broker_symbol_name(symbol)
            info = mt5.symbol_info(symbol)
    return describe_instrument(symbol, info)


def _import_ycnbc() -> tuple[Any, Optional[Any]]:
    from ycnbc import News as YCNBCNews

    stocks_util = None
    try:
        from ycnbc.stocks.stocks_util import StocksUtil
    except Exception:
        try:
            from ycnbc.stocks import StocksUtil  # type: ignore[attr-defined]
        except Exception:
            StocksUtil = None  # type: ignore[assignment]
        stocks_util = StocksUtil
    else:
        stocks_util = StocksUtil

    return YCNBCNews, stocks_util


def _event_is_upcoming(item: NewsItem, now: datetime) -> Optional[bool]:
    if item.kind != "economic_event" or item.scheduled_at is None:
        return None
    if item.timestamp_precision == "date_only":
        today = now.astimezone(_NEW_YORK).date()
        day = item.scheduled_at.date()
        return day > today or (day == today and not item.metadata.get("has_actual"))
    return item.scheduled_at > now


def _matches_event_exposure(item: NewsItem, context: InstrumentContext) -> bool:
    return item.metadata.get("event_for") in context.currencies


def _split_calendar_events(
    items: Iterable[NewsItem], context: Optional[InstrumentContext], now: datetime
) -> tuple[List[NewsItem], List[NewsItem]]:
    upcoming, recent = [], []
    for item in items:
        future = _event_is_upcoming(item, now)
        if future is None or (context is not None and not _matches_event_exposure(item, context)):
            continue
        (upcoming if future else recent).append(item)
    return _rank_upcoming_events(upcoming), _rank_recent_events(recent)


def _published_by(item: NewsItem) -> Optional[datetime]:
    """Return when a headline was out at the latest: with only a date, at the end of that day in New York."""
    return new_york_day(date.fromisoformat(item.publication_date))[1] if item.publication_date else item.published_at


def _points(item: NewsItem, now: datetime) -> float:
    """Rank a headline: points for relevance and importance, less one after 3 hours, two after 9 and three after 21."""
    published_by = _published_by(item)
    hours = max(0.0, (now - published_by).total_seconds() / 3600) if published_by else _UNDATED_HOURS
    return item.relevance_score + item.importance_score - math.log2(1 + hours / 3)


_EVENT_IMPACT_RANK = {"high": 0, "medium": 1, "low": 2}


def _event_impact_rank(item: NewsItem) -> int:
    return _EVENT_IMPACT_RANK.get(item.metadata.get("impact"), 3)


def _rank_upcoming_events(items: List[NewsItem]) -> List[NewsItem]:
    """Put the next release first, then the one with the highest impact, and so on. Those of low impact come last."""
    soon = sorted(items, key=lambda item: (_event_impact_rank(item) > 1, item.scheduled_at))
    big = sorted(items, key=lambda item: (_event_impact_rank(item), item.scheduled_at))
    return list({id(item): item for pair in zip(soon, big) for item in pair}.values())


def _rank_recent_events(items: List[NewsItem]) -> List[NewsItem]:
    """Put the releases of the newest day first, and within a day those with the highest impact."""

    def day(item: NewsItem) -> int:
        if item.timestamp_precision == "date_only":
            return item.scheduled_at.toordinal()
        return item.scheduled_at.astimezone(_NEW_YORK).toordinal()

    return sorted(items, key=lambda item: (-day(item), _event_impact_rank(item), -item.scheduled_at.timestamp()))


def _score_relevance(item: NewsItem, context: InstrumentContext) -> tuple[float, Optional[Dict[str, Any]]]:
    """Rate how close a headline is to the instrument, and say what shows it. 0 means not at all.

    Its own name counts 2 and its market 1, for example the euro and the Fed for EURUSD. On a page of its own, headlines
    without a name are likely to be about it, too, but come last.
    """
    if context.asset_class == "equity":
        ticker = (context.tickers or [context.symbol])[0]
        evidence = item.metadata.get("evidence") or headline_evidence(
            item.title, ticker=ticker, company=context.description or ""
        )
        if evidence:
            return 3.0, {"basis": evidence}
    else:
        own, market = related_words(item.title, context)
        if own or market:
            return 2.0 * bool(own) + bool(market), {"basis": "matched_terms", "terms": own + market}
    if item.kind == "provider_associated":
        return 0.5, {"basis": "own_provider_page"}
    return 0.0, None


def _apply_embedding_rerank(items: List[NewsItem], context: InstrumentContext) -> bool:
    service = get_news_embedding_service()
    if not service.is_available():
        return False

    if len(items) < 2:
        return False

    rerank_count = min(len(items), service.top_n)
    if rerank_count <= 0:
        return False

    rerank_items = items[:rerank_count]
    scores = service.score_documents(context, rerank_items)
    if not scores or not math.isfinite(service.weight) or service.weight <= 0:
        return False

    used = False
    for item in rerank_items:
        score = scores.get(item.dedupe_key())
        if score is None or isinstance(score, bool):
            continue
        try:
            embedding_score = float(score)
        except (TypeError, ValueError, OverflowError):
            continue
        if not -1.0 <= embedding_score <= 1.0:
            continue
        symbolic_score = float(item.relevance_score)
        item.metadata["symbolic_score"] = round(symbolic_score, 4)
        item.metadata["embedding_score"] = round(embedding_score, 4)
        item.metadata["embedding_used"] = True
        final_score = symbolic_score + min(service.weight * embedding_score, 1.25)
        item.relevance_score = final_score
        item.metadata["final_relevance_score"] = round(final_score, 4)
        used = True
    return used


def _story_words(title: str) -> frozenset[str]:
    """Return the words of a headline without small ones, plural endings and what publishers add to it."""
    text = _PUBLISHERS_ADD.sub("", title.replace("U.S.", "US").replace("U.K.", "UK")).casefold()
    words = {word for word in re.findall(r"\w+(?:[.,]\d+)*", text) if word not in _SMALL_WORDS}
    return frozenset(word[:-1] if len(word) > 3 and re.search(r"[^s]s$", word) else word for word in words)


def _day_of(item: NewsItem) -> Optional[str]:
    if item.published_at is None:
        return item.publication_date
    return item.published_at.astimezone(_NEW_YORK).date().isoformat()


def _is_same_story(short: NewsItem, words: frozenset[str], other: NewsItem, other_words: frozenset[str]) -> bool:
    """Tell whether a headline only adds words to a shorter one of the same day.

    A missed double costs a row, a wrong one hides news. So "Fed cuts rates" and "Fed raises rates" are two stories.
    """
    vague = len(words) < 4  # "Market update" can come every hour
    if not words <= other_words or (other_words - words) & _NEGATIONS or vague and words != other_words:
        return False
    if short.published_at is None or other.published_at is None:
        return _day_of(short) == _day_of(other)
    return abs(short.published_at - other.published_at) <= timedelta(minutes=15 if vague else 24 * 60)


def _merge_stories(items: List[NewsItem]) -> List[NewsItem]:
    """List each story once, as the first report of it, and keep the other titles, addresses and publishers with it."""
    stories: List[tuple[frozenset[str], List[NewsItem]]] = []
    by_url: Dict[str, int] = {}
    by_word: Dict[str, List[int]] = {}
    # A shorter title comes first, so that it finds all the longer ones. Its longest word leads to it.
    for words, item in sorted(((_story_words(item.title), item) for item in items), key=lambda pair: len(pair[0])):
        found = by_url.get(item.url or "")
        if found is None:
            near = (number for word in words for number in by_word.get(word, ()))
            found = next(
                (n for n in near if _is_same_story(stories[n][1][0], stories[n][0], item, words)), len(stories)
            )
        if found == len(stories):
            stories.append((words, []))
            by_word.setdefault(max(words, key=len, default=""), []).append(found)
        stories[found][1].append(item)
        if item.url:
            by_url.setdefault(item.url, found)
    place = {id(item): number for number, item in enumerate(items)}
    return sorted((_first_report(reports) for _words, reports in stories), key=lambda item: place[id(item)])


def _first_report(reports: List[NewsItem]) -> NewsItem:
    latest = datetime.max.replace(tzinfo=timezone.utc)
    first = min(reports, key=lambda item: (-item.relevance_score, item.kind == "headline", item.published_at or latest))
    others = {
        "merged_titles": {item.title for item in reports} - {first.title},
        "alternate_urls": {item.url for item in reports if item.url} - {first.url},
    }
    first.metadata |= {key: sorted(values) for key, values in others.items() if values}
    reporters = sorted({(item.provider, item.source) for item in reports})
    if len(reporters) > 1:
        first.metadata["also_reported_by"] = [{"provider": provider, "source": source} for provider, source in reporters]
    return first


def _rate_and_merge(items: List[NewsItem], context: Optional[InstrumentContext] = None) -> List[NewsItem]:
    for item in items:
        item.importance_score = headline_importance(item.title)
        if context is not None:
            item.relevance_score, reason = _score_relevance(item, context)
            if reason:
                item.metadata["match_reason"] = reason
    return _merge_stories(items)


class ProviderError(Exception):
    """A provider did not deliver. ``answer`` is what the function that asked it returned."""

    def __init__(self, answer: Dict[str, Any]) -> None:
        super().__init__(_safe_text(answer.get("error")) or "The provider gave no reason.")
        self.answer = answer


def _rows_of(answer: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    """Return the rows of a provider's answer, or raise ProviderError. An empty page is no error."""
    if answer.get("error_code") == "finviz_no_data":
        return []
    if answer.get("success") is False or answer.get("error"):
        raise ProviderError(answer)
    return answer.get(key) or []


def _failure(provider: str, endpoint: str, exc: Exception) -> Dict[str, Any]:
    answer = exc.answer if isinstance(exc, ProviderError) else {}
    retryable = answer.get("retryable")
    detail = {
        "provider": provider,
        "endpoint": endpoint,
        "error": str(exc) or type(exc).__name__,
        "error_code": answer.get("error_code") or "provider_request_failed",
        # Errors of the network and of files are OSErrors. They may pass.
        "retryable": retryable if isinstance(retryable, bool) else isinstance(exc, OSError),
    }
    return detail | {key: answer[key] for key in ("retry_after_seconds", "remediation") if answer.get(key)}


def _does_not_answer(exc: Exception) -> bool:
    """Tell whether a provider cannot be reached or wants a pause, so that its other pages would only take time."""
    if isinstance(exc, ProviderError):
        return exc.answer.get("error_code") in {
            "finviz_rate_limited", "finviz_timeout", "finviz_connection_error", "finviz_provider_blocked",
        }  # fmt: skip
    return isinstance(exc, (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError))


class YCNBCNewsSource:
    """Optional CNBC scraping source for general and quote-page news."""

    name = "ycnbc"

    def unavailable_reason(self) -> Optional[str]:
        try:
            _import_ycnbc()
        except Exception:
            return "the optional ycnbc package is not installed"
        return None

    def install_hint(self) -> str:
        return 'pip install "mtdata-mcp[news-ycnbc]"'

    def steps(self, request: NewsRequest) -> Iterator[Step]:
        for page in _CNBC_PAGES:
            yield page, lambda page=page: self._page(page, request)
        for symbol in request.context.cnbc_symbols if request.context else ():
            yield f"quote_news_{symbol}", lambda symbol=symbol: self._quote_news(symbol, request.now)

    def _page(self, page: str, request: NewsRequest) -> List[NewsItem]:
        items = self._items(_cnbc_page(page), request.now, category=f"cnbc_{page}")
        _note_reach(request, "ycnbc", items)
        return items

    def _quote_news(self, symbol: str, now: datetime) -> List[NewsItem]:
        _news_cls, stocks_cls = _import_ycnbc()
        rows = stocks_cls().news(symbol) if stocks_cls else []
        return self._items(rows, now, category="quote_news", kind="provider_associated", metadata={"cnbc_symbol": symbol})

    def _items(self, rows: Any, now: datetime, **fields: Any) -> List[NewsItem]:
        if isinstance(rows, dict):  # what the package returns after an HTTP error
            raise ProviderError({"error": _safe_text(rows.get("error")), "retryable": True})
        items = []
        for row in rows or []:
            title = _safe_text(row.get("headline") or row.get("title"))
            if title:
                when = _cnbc_publication_fields(_safe_text(row.get("time") or row.get("posttime")), now)
                link = _safe_text(row.get("link")) or None
                items.append(NewsItem(title=title, provider=self.name, source="CNBC", url=link, **when, **deepcopy(fields)))
        return items


@cached(TTLCache(maxsize=len(_CNBC_PAGES), ttl=180), lock=threading.Lock())
def _cnbc_page(page: str) -> Any:
    """Load one of the general pages of CNBC. They are kept for three minutes."""
    news_cls, _stocks_cls = _import_ycnbc()
    return getattr(news_cls(), page)()


def _cnbc_publication_fields(text: str, now: datetime) -> Dict[str, Any]:
    """Read texts such as "28 Min Ago", "Dec 21, 2026 4:05 PM" and "December 21, 2026". Clock times are New York's."""
    from dateparser.date import DateDataParser

    settings = {
        "RELATIVE_BASE": now.astimezone(_NEW_YORK).replace(tzinfo=None),
        "TIMEZONE": FINVIZ_CALENDAR_TIMEZONE,
        "RETURN_AS_TIMEZONE_AWARE": True,
        "RETURN_TIME_AS_PERIOD": True,
        "PREFER_DATES_FROM": "past",
    }
    found = DateDataParser(languages=["en"], settings=settings).get_date_data(text)
    if found.date_obj is None or text.isdigit():
        return {}
    if found.period == "time" or re.search(r"\d ?h|hour|min|sec|now", text, re.IGNORECASE):
        return {"published_at": found.date_obj.astimezone(timezone.utc)}
    return {
        "publication_date": found.date_obj.date().isoformat(),
        "timestamp_precision": "date",
        "source_timezone": FINVIZ_CALENDAR_TIMEZONE,
    }


def _finviz_publication_fields(value: Any) -> Dict[str, Any]:
    day = parse_finviz_publication_date(value)
    if day is None:
        return {"published_at": parse_finviz_datetime(value, allow_fuzzy=True)}
    return {
        "publication_date": day.isoformat(),
        "timestamp_precision": "date",
        "source_timezone": FINVIZ_CALENDAR_TIMEZONE,
    }


def _note_reach(request: NewsRequest, page: str, items: List[NewsItem]) -> None:
    """Note since when a page knows the headlines. Finviz and CNBC show only their newest ones."""
    since = min((moment for item in items if (moment := _published_by(item))), default=None)
    if since is not None:
        # Of several pages under one name, the one that reaches back least counts.
        request.headlines_since[page] = max(since, request.headlines_since.get(page, since))


class FinvizNewsSource:
    """Headlines, company pages, US releases and prices of Finviz."""

    name = "finviz"

    def unavailable_reason(self) -> Optional[str]:
        return None

    def steps(self, request: NewsRequest) -> Iterator[Step]:
        context = request.context
        yield "general_news", lambda: self._market_news(request)
        if context is not None and context.tickers:
            yield "related_news", lambda: self._company_news(context, request)
        yield "upcoming_events", lambda: self._releases(request)
        if request.with_prices and context is not None and context.finviz_row:
            yield "market_context", lambda: self._market_row(context, request.now)

    def _item(self, row: Dict[str, Any], **fields: Any) -> NewsItem:
        return NewsItem(
            title=_safe_text(row.get("Title")),
            provider=self.name,
            source=_safe_text(row.get("Source")) or "Finviz",
            url=_safe_text(row.get("Link")) or None,
            **_finviz_publication_fields(row.get("Date")),
            **fields,
        )

    def _market_news(self, request: NewsRequest) -> List[NewsItem]:
        rows = _rows_of(get_general_news(news_type="news", limit=_FINVIZ_ROWS, page=1), "items")
        items = [self._item(row, category="market_news") for row in rows]
        _note_reach(request, "finviz", items)
        return items

    def _company_news(self, context: InstrumentContext, request: NewsRequest) -> List[NewsItem]:
        """Read the company's page. Its headlines count as related, those that name the company more than others."""
        for ticker in context.tickers:
            answer = get_stock_news(ticker, limit=_FINVIZ_ROWS, page=1)
            if answer.get("error_code") != "finviz_symbol_not_found":
                break
        else:
            if context.metadata_hints:
                return []  # the broker lists it, but Finviz does not
            raise NewsSymbolUnavailableError(f"Symbol '{context.symbol}' was not found by the equity news provider.")
        rows, company = _rows_of(answer, "news"), answer.get("company") or context.description or ""
        items = []
        for row in rows:
            item = self._item(row, category="symbol_news", metadata={"direct_symbol": ticker})
            evidence = headline_evidence(item.title, ticker=ticker, company=company)
            item.kind = "direct_symbol" if evidence else "provider_associated"
            if evidence:
                item.metadata["evidence"] = evidence
            items.append(item)
        _note_reach(request, f"finviz {ticker}", items)
        request.notes[self.name] = {"ticker": ticker}
        return items

    def _market_row(self, context: InstrumentContext, now: datetime) -> List[NewsItem]:
        """Read the instrument's own row of a performance table."""
        load, key, market = {
            "forex": (get_forex_performance, "pairs", "forex"),
            "crypto": (get_crypto_performance, "coins", "crypto"),
        }.get(context.asset_class, (get_futures_performance, "futures", "futures"))
        row = next((row for row in _rows_of(load(), key) if row.get("Ticker") == context.finviz_row), None)
        if row is None:
            return []
        changes = {"Perf Day": "perf_day_pct", "Perf Week": "perf_week_pct"}
        percents = {column: finviz_percent_value(row.get(column)) for column in changes}
        known = {column: percent for column, percent in percents.items() if percent is not None}
        price = row.get("Price")
        summary = [f"Price: {price:.10g}"] if isinstance(price, (int, float)) else []
        summary += [f"{column}: {percent:.4g}%" for column, percent in known.items()]
        name = row.get("Pair") or row.get("Label") or row.get("Name") or row["Ticker"]
        return [
            NewsItem(
                title=f"{name} market snapshot",
                provider=self.name,
                source=f"Finviz {market.title()}",
                kind="market_snapshot",
                published_at=now,
                summary=", ".join(summary) or None,
                category=market,
                priority=NewsPriority.HIGH,
                metadata={
                    "ticker": row["Ticker"],
                    "market": market,
                    "source_type": "quote_snapshot",
                    "snapshot_time_inferred": True,
                    **{changes[column]: percent for column, percent in known.items()},
                    "units": {changes[column]: "percent (1.0 = 1%)" for column in known},
                },
            )
        ]

    def _releases(self, request: NewsRequest) -> List[NewsItem]:
        first, last = request.release_days()
        answer = get_economic_calendar(date_from=first.isoformat(), date_to=last.isoformat())
        return [self._release(row) for row in _rows_of(answer, "items")]

    def _release(self, row: Dict[str, Any]) -> NewsItem:
        ticker = _safe_text(row.get("ticker"))
        _country, currency = RELEASE_REGIONS[economic_release_country(ticker)]
        impact = finviz_calendar_impact(row.get("importance")) or ""
        day = parse_finviz_date_only_token(row.get("date"))
        if day is not None:
            # Preserve the calendar token for date ordering and serialization.
            scheduled_at = datetime.combine(day, datetime.min.time(), timezone.utc)
        else:
            scheduled_at = parse_finviz_datetime(row.get("date"), allow_fuzzy=True)
        reference_date = _economic_reference_date(row, scheduled_at)
        shown = ["actual", "forecast", "previous", "category"] + ([] if reference_date else ["reference"])
        summary = [f"{key.title()}: {value}" for key in shown if (value := _safe_text(row.get(key)))]
        metadata: Dict[str, Any] = {
            "event_for": currency,
            "raw_event_for": ticker or None,
            "impact": impact,
            "provider_timezone": FINVIZ_CALENDAR_TIMEZONE,
        }
        if reference_date:
            metadata["reference_date"] = reference_date
        elif row.get("reference"):
            metadata["reference"] = row["reference"]
        if row.get("calendarId") is not None:
            metadata["calendar_id"] = row["calendarId"]
        if day is not None:
            metadata["has_actual"] = _safe_text(row.get("actual")).lower() not in {"", "-", "n/a", "none", "null"}
        return NewsItem(
            title=f"{_safe_text(row.get('event')) or 'Economic event'} ({currency})",
            provider=self.name,
            source="Finviz Economic Calendar",
            kind="economic_event",
            scheduled_at=scheduled_at,
            timestamp_precision="date_only" if day else "exact" if scheduled_at else None,
            summary=" | ".join(summary) or None,
            category="economic_calendar",
            metadata=metadata,
        )


class MT5NewsSource:
    """Headlines that the terminal has stored."""

    name = "mt5"

    def unavailable_reason(self) -> Optional[str]:
        return None if find_news_file() else "no news.dat was found in the data folders of MetaTrader 5"

    def steps(self, request: NewsRequest) -> Iterator[Step]:
        yield "general_news", lambda: self._headlines(request)

    def _headlines(self, request: NewsRequest) -> List[NewsItem]:
        records, request.notes[self.name] = read_news_file(find_news_file())
        if records:
            request.headlines_since[self.name] = records[-1].timestamp
        since = request.start or request.last_moment - _MT5_DAYS
        return [
            NewsItem(title=record.subject, provider=self.name, source=record.source, published_at=record.timestamp)
            for record in records
            if record.timestamp >= since
        ]


class NewsAggregator:
    """Aggregates general and instrument-related news across providers.

    One object serves all requests at once, so it and its sources keep nothing about a single request.
    """

    def __init__(self) -> None:
        self._sources: Dict[str, NewsSource] = {
            source.name: source for source in (FinvizNewsSource(), MT5NewsSource(), YCNBCNewsSource())
        }

    def _pin_error(self, pin: str, reason: Optional[str]) -> Dict[str, Any]:
        from .research.errors import source_unavailable_error

        available = [name for name, source in self._sources.items() if source.unavailable_reason() is None]
        payload = source_unavailable_error(capability="news", source=pin, available=available, operation="news")
        if reason:
            payload["error"] = f"News source '{pin}' is unavailable because {reason}."
        if hint := getattr(self._sources.get(pin), "install_hint", None):
            payload["remediation"] = f"Install it with {hint()}, or pass source=auto to use every available adapter."
        if pin == "ycnbc":
            payload["missing_extra"] = "news-ycnbc"
        return payload

    @staticmethod
    def _collect(source: NewsSource, request: NewsRequest) -> tuple[List[NewsItem], Dict[str, Any]]:
        """Load the parts of a source, and report which of them came. If the source does not answer, stop asking."""
        items: List[NewsItem] = []
        succeeded: List[str] = []
        errors: Dict[str, Dict[str, Any]] = {}
        no_answer: Optional[Exception] = None
        for endpoint, load in source.steps(request):
            try:
                if no_answer is not None:
                    raise no_answer
                items += load()
                succeeded.append(endpoint)
            except NewsSymbolUnavailableError:
                raise
            except Exception as exc:
                logger.warning("News source %s failed at %s: %s", source.name, endpoint, exc)
                errors[endpoint] = _failure(source.name, endpoint, exc)
                no_answer = exc if _does_not_answer(exc) else None
        report: Dict[str, Any] = {
            "success": any(endpoint != "market_context" for endpoint in succeeded),  # prices are no news
            "candidates": len(items),
            "endpoints_succeeded": succeeded,
        }
        report |= request.notes.get(source.name, {})
        return items, report | ({"endpoint_errors": errors} if errors else {})

    def fetch_news(
        self,
        symbol: Optional[str] = None,
        source: Optional[str] = None,
        *,
        now: Optional[datetime] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        candidate_filter: Optional[Callable[[NewsItem], bool]] = None,
        with_prices: bool = False,
    ) -> Dict[str, Any]:
        symbol_norm = _normalize_symbol(symbol)
        pin = str(source or "auto").strip().lower()
        pinned = pin not in {"auto", "all", ""}
        connected = (symbol_norm or not pinned or pin == "mt5") and _connect()
        reasons = {name: src.unavailable_reason() for name, src in self._sources.items() if not pinned or name == pin}
        selected = {name: self._sources[name] for name, reason in reasons.items() if reason is None}
        if not selected:
            return self._pin_error(pin, reasons.get(pin))
        skipped = {name: reason for name, reason in reasons.items() if reason is not None}
        context = _classify_instrument(symbol_norm) if symbol_norm else None
        now = now or datetime.now(timezone.utc).replace(microsecond=0)
        request = NewsRequest(now=now, context=context, start=start, end=end, with_prices=with_prices)

        items: List[NewsItem] = []
        source_details: Dict[str, Dict[str, Any]] = {}
        try:
            for name, provider in selected.items():
                found, source_details[name] = self._collect(provider, request)
                items += found
        except NewsSymbolUnavailableError as exc:
            return {
                "success": False,
                "error": str(exc),
                "error_code": "news_symbol_unavailable",
                "symbol": context.symbol if context is not None else symbol_norm,
                "remediation": (
                    "Use symbols_list to verify a broker FX or crypto symbol, or verify the standard US equity ticker used "
                    "by the news provider. Use screener to discover supported equities."
                ),
                "related_tools": ["symbols_list", "screener", "news"],
            }
        failures = {name: details["endpoint_errors"] for name, details in source_details.items() if "endpoint_errors" in details}
        about = {
            "symbol": context.symbol if context is not None else None,
            "instrument": context.to_dict() if context is not None else None,
        }
        if not any(details["success"] for details in source_details.values()):
            return {
                "success": False,
                "error": "All news sources failed",
                "error_code": "all_news_sources_failed",
                "operation": "news",
                "retryable": any(failure["retryable"] for errors in failures.values() for failure in errors.values()),
                "remediation": (
                    "Retry when retryable is true, pin another source, or use "
                    "detail='full' to inspect each failed provider endpoint."
                ),
                "related_tools": ["news", "calendar"],
                **about,
                "sources_attempted": list(selected),
                "source_details": source_details,
                "provider_failures": failures,
            }

        for item in items:
            item.metadata |= future_marks(item.published_at, request.now)
        if candidate_filter is not None:
            items = list(filter(candidate_filter, items))
        buckets, related_candidates = _sort_into_buckets(items, context, request.now)
        if "mt5" in source_details:
            source_details["mt5"]["connected"] = connected
        for name, details in source_details.items():
            details["selected"] = sum(item.provider == name for rows in buckets.values() for item in rows)
        embeddings = get_news_embedding_service()
        payload = {
            "success": True,
            "partial": bool(failures),
            **about,
            "relevance_status": (
                "market_wide"
                if context is None
                else "symbol_matched"
                if buckets["related_news"]
                else "no_symbol_specific_news"
            ),
            "sources_used": list(selected),
            "sources_skipped": skipped,
            "source_details": source_details,
            "matching": {
                "model": "keyword_plus_cosine_similarity",
                "notes": [
                    "Ranks direct symbol mentions, asset-class terms, macro exposures, and text cosine similarity.",
                    "Related news excludes quote snapshots; delayed Finviz performance rows are separated into market_context.",
                    "Impact news highlights high-importance systemic headlines such as war, sanctions, tariffs, and energy shocks.",
                    "Upcoming events surface future economic-calendar items in a dedicated section so they do not get buried by headlines.",
                    "Recent events surface the latest economic releases separately, with actual values when the source provides them.",
                ],
                "embeddings": embeddings.status() if context is not None else {"enabled": embeddings.enabled},
            },
            **{key: [item.to_dict() for item in rows] for key, rows in buckets.items()},
        }
        if start or end:
            since = request.headlines_since.items()
            payload["headlines_since"] = {page: format_datetime_utc(moment) for page, moment in since}
        if context is not None:
            payload["related_candidates"] = related_candidates
        if failures:
            payload |= {
                "status": "partial",
                "provider_failures": failures,
                "warnings": [_failure_text(name, errors) for name, errors in failures.items()],
            }
        if "upcoming_events" in source_details.get("finviz", {}).get("endpoints_succeeded", ()):
            payload["events_coverage"] = request.events_coverage()
        if context is not None and context.asset_class == "equity":
            ticker = request.notes.get("finviz", {}).get("ticker")
            if ticker and ticker != context.symbol:
                payload["finviz_ticker"] = ticker
            if not context.tickers:
                payload["symbol_news_note"] = (
                    "Finviz has company pages for US listings only. "
                    f"A headline counts as news about {context.symbol} if it names the company."
                )
        return payload


def _failure_text(provider: str, errors: Dict[str, Dict[str, Any]]) -> str:
    text = f"{provider} failed {', '.join(sorted(errors))}."
    waits = [error["retry_after_seconds"] for error in errors.values() if error.get("retry_after_seconds")]
    return f"{text} Retry after {max(waits)} seconds." if waits else text


def _sort_into_buckets(
    items: List[NewsItem], context: Optional[InstrumentContext], now: datetime
) -> tuple[Dict[str, List[NewsItem]], int]:
    """Put each story into one bucket, best first: news about the instrument, else shocks, else the rest.

    Also return how many headlines were related, because only the best of them are kept.
    """
    upcoming, recent = _split_calendar_events(items, context, now)
    prices = [item for item in items if item.kind == "market_snapshot"]
    headlines = _rate_and_merge(
        [item for item in items if item.kind not in {"economic_event", "market_snapshot"}], context
    )
    headlines.sort(key=lambda item: _points(item, now), reverse=True)
    related = [item for item in headlines if item.relevance_score > 0]
    # Headlines of a company's page that do not name it come behind those that do.
    related.sort(key=lambda item: item.kind == "provider_associated")
    if context is not None and _apply_embedding_rerank(related, context):
        related.sort(key=lambda item: (item.kind == "provider_associated", -_points(item, now)))
    others = [item for item in headlines if item.relevance_score <= 0]
    shocks = [item for item in others if context is not None and item.importance_score == SHOCK][:_IMPACT_ROWS]
    general = [item for item in others if item not in shocks]
    buckets = {
        "related_news": related[:_BUCKET_ROWS],
        "impact_news": shocks,
        "upcoming_events": upcoming[:_BUCKET_ROWS],
        "recent_events": recent[:_RECENT_EVENT_ROWS],
        "general_news": general[: _BUCKET_ROWS if context is None else _GENERAL_ROWS_OF_SYMBOL],
        "market_context": prices,
    }
    return buckets, len(related)


_news_aggregator: Optional[NewsAggregator] = None


def get_news_aggregator() -> NewsAggregator:
    """Return the shared news aggregator instance."""

    global _news_aggregator
    if _news_aggregator is None:
        _news_aggregator = NewsAggregator()
    return _news_aggregator


def fetch_unified_news(
    symbol: Optional[str] = None,
    source: Optional[str] = None,
    *,
    now: Optional[datetime] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    candidate_filter: Optional[Callable[[NewsItem], bool]] = None,
    with_prices: bool = False,
) -> Dict[str, Any]:
    """Fetch general news and, when requested, instrument-related news.

    With ``start`` and ``end`` the providers are asked for that time. ``candidate_filter`` then decides about each row.
    ``with_prices`` also loads the instrument's row of a Finviz performance page as market_context.
    """
    return get_news_aggregator().fetch_news(
        symbol,
        source,
        now=now,
        start=start,
        end=end,
        candidate_filter=candidate_filter,
        with_prices=with_prices,
    )
