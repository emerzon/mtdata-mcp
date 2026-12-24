"""Unified news aggregation service with context-aware relevance ranking."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from time import monotonic
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    runtime_checkable,
)
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

from ..shared.symbols import normalize_equity_provider_symbol
from ..utils.mt5 import (
    ensure_mt5_connection_or_raise,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
)
from ..utils.time import parse_relative_time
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
from .news_service import get_mt5_news
from .news_text import headline_evidence, normalize_news_text
from .news_words import SHOCK, headline_importance, related_words

logger = logging.getLogger(__name__)

_DEFAULT_BUCKET_SIZE = 20
_DEFAULT_IMPACT_BUCKET_SIZE = 3
_DEFAULT_UPCOMING_BUCKET_SIZE = 20
_DEFAULT_RECENT_EVENTS_SIZE = 5
_CANDIDATE_MULTIPLIER = 5
_PUBLISHERS_ADD = re.compile(
    r"^(?:UPDATE|WRAPUP) \d+-|^(?:EXCLUSIVE|BREAKING)\b[:-]?"
    r"|\s[-|]\s(?:Reuters|Bloomberg|CNBC|WSJ|MarketWatch|AP|AFP|Yahoo Finance|Barron's|Dow Jones|FT|Investing\.com)$"
)
_SMALL_WORDS = frozenset("a an and as at by for from in is of on or the to with".split())
_NEGATIONS = frozenset("no not never without deny denie fail unlikely cannot t".split())  # t is from won't and didn't
# How old a headline without a date counts as.
_UNDATED_HOURS = 24.0
_YCNBC_GENERAL_CACHE_TTL_SECONDS = 180.0
_NEWS_SOURCE_ORIGINS = {
    "cnbc": "https://www.cnbc.com",
    "finviz": "https://finviz.com",
    "marketwatch": "https://www.marketwatch.com",
    "yahoo": "https://finance.yahoo.com",
    "zacks": "https://www.zacks.com",
}
_YCNBC_GENERAL_CATEGORIES = ("latest", "world_economy", "central_banks", "energy")


class NewsPriority(IntEnum):
    """Relative priority assigned to a normalized news item."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


def _normalize_article_url(
    value: Optional[str],
    *,
    source: str,
) -> tuple[Optional[str], Optional[str]]:
    url = str(value or "").strip()
    if not url:
        return None, None
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
        return url, None
    if parsed.scheme or parsed.netloc:
        return None, "invalid_url"

    source_key = str(source or "").strip().lower()
    origin = next(
        (
            candidate_origin
            for candidate_source, candidate_origin in _NEWS_SOURCE_ORIGINS.items()
            if candidate_source in source_key
        ),
        None,
    )
    if origin is None:
        return None, "relative_unresolved"
    return urljoin(origin + "/", url), "relative_resolved"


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
        normalized_url, url_status = _normalize_article_url(
            self.url,
            source=self.source,
        )
        self.url = normalized_url
        if url_status:
            self.metadata.setdefault("url_status", url_status)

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


@runtime_checkable
class NewsSource(Protocol):
    """Protocol for pluggable news providers."""

    name: str

    def is_available(self) -> bool:
        """Return whether the source can currently be queried."""
        ...

    def fetch_general_candidates(self, limit: int) -> List[NewsItem]:
        """Fetch general market headlines or events."""
        ...

    def fetch_related_candidates(self, context: InstrumentContext, limit: int) -> List[NewsItem]:
        """Fetch source-specific candidates related to the given instrument."""
        ...


def _safe_text(value: Any) -> str:
    return str(normalize_news_text(str(value if value is not None else "")) or "").strip()


def _normalize_symbol(symbol: Optional[str]) -> Optional[str]:
    text = _safe_text(symbol).upper()
    return text or None


def _maybe_parse_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None
    text = _safe_text(value)
    if not text:
        return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return None
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            parsed = datetime.strptime(text.replace("Z", "+0000"), fmt)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        from dateutil import parser as date_parser

        parsed = date_parser.parse(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return None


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
        event_date = parse_finviz_date_only_token(item.get("date")) or scheduled_at.astimezone(
            ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)
        ).date()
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


def _parse_published_text(value: str) -> Optional[datetime]:
    parsed = parse_relative_time(value)
    if parsed is not None:
        return parsed
    return _maybe_parse_datetime(value)


def _classify_instrument(symbol: str) -> InstrumentContext:
    """Tell what a symbol stands for, with the broker's spelling and details if a terminal is there."""
    info = None
    with suppress(Exception):
        info = get_symbol_info_cached(symbol)
        if info is None:
            # A command starts without a connection. MT5 names are case-sensitive: EURUSDm.
            ensure_mt5_connection_or_raise()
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
        today = now.astimezone(ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)).date()
        day = item.scheduled_at.date()
        return day > today or (day == today and not item.metadata.get("has_actual"))
    return item.scheduled_at > now


def _matches_event_exposure(item: NewsItem, context: InstrumentContext) -> bool:
    return item.metadata.get("event_for") in context.currencies


def _split_calendar_events(
    items: Iterable[NewsItem], context: Optional[InstrumentContext] = None,
) -> tuple[List[NewsItem], List[NewsItem]]:
    upcoming, recent = [], []
    now = datetime.now(timezone.utc)
    for item in items:
        future = _event_is_upcoming(item, now)
        if future is None or (context is not None and not _matches_event_exposure(item, context)):
            continue
        (upcoming if future else recent).append(item)
    return (
        _rank_upcoming_events(upcoming)[:_DEFAULT_UPCOMING_BUCKET_SIZE],
        _rank_recent_events(recent)[:_DEFAULT_RECENT_EVENTS_SIZE],
    )


def _points(item: NewsItem, now: datetime) -> float:
    """Rank a headline: points for relevance and importance, less one after 3 hours, two after 9 and three after 21."""
    hours = max(0.0, (now - item.published_at).total_seconds() / 3600) if item.published_at else _UNDATED_HOURS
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
        return item.scheduled_at.astimezone(ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)).toordinal()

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
    return item.published_at.astimezone(ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)).date().isoformat()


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
    first = min(reports, key=lambda item: (-item.relevance_score, item.published_at or latest))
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


def _provider_failure_is_retryable(error_code: Any, error: Any) -> bool:
    evidence = f"{_safe_text(error_code)} {_safe_text(error)}".lower()
    return any(
        marker in evidence
        for marker in (
            "429",
            "connection",
            "rate limit",
            "rate_limit",
            "temporar",
            "timeout",
            "timed out",
            "unavailable",
        )
    )


def _provider_failure_detail(
    *,
    provider: str,
    endpoint: str,
    payload: Optional[Dict[str, Any]] = None,
    exc: Optional[BaseException] = None,
) -> Dict[str, Any]:
    if payload is not None:
        error = _safe_text(payload.get("error")) or (
            f"{provider} provider request failed at {endpoint}."
        )
        error_code = _safe_text(payload.get("error_code")) or "provider_request_failed"
        retryable_value = payload.get("retryable")
        retryable = (
            retryable_value
            if isinstance(retryable_value, bool)
            else _provider_failure_is_retryable(error_code, error)
        )
    else:
        error = str(exc) or exc.__class__.__name__ if exc is not None else (
            f"{provider} provider request failed at {endpoint}."
        )
        error_code = "provider_request_failed"
        retryable = (
            isinstance(exc, (TimeoutError, ConnectionError))
            or _provider_failure_is_retryable(exc.__class__.__name__, error)
            if exc is not None
            else False
        )

    detail: Dict[str, Any] = {
        "provider": provider,
        "endpoint": endpoint,
        "error": error,
        "error_code": error_code,
        "retryable": bool(retryable),
    }
    if payload is not None:
        for key in ("retry_after_seconds", "remediation"):
            if payload.get(key) not in (None, ""):
                detail[key] = payload[key]
    return detail


class _EndpointErrorTrackingSource:
    name: str

    def __init__(self) -> None:
        self.endpoint_errors: Dict[str, Dict[str, Any]] = {}
        self.endpoint_attempts: set[str] = set()
        self.endpoint_successes: set[str] = set()

    def reset_endpoint_diagnostics(self) -> None:
        self.endpoint_errors.clear()
        self.endpoint_attempts.clear()
        self.endpoint_successes.clear()

    def _record_endpoint_success(self, endpoint: str) -> None:
        self.endpoint_attempts.add(endpoint)
        self.endpoint_successes.add(endpoint)
        self.endpoint_errors.pop(endpoint, None)

    def _record_endpoint_error(self, endpoint: str, payload: Any) -> None:
        self.endpoint_attempts.add(endpoint)
        if isinstance(payload, dict) and (
            payload.get("success") is False or payload.get("error") not in (None, "")
        ):
            self.endpoint_successes.discard(endpoint)
            self.endpoint_errors[endpoint] = _provider_failure_detail(
                provider=self.name,
                endpoint=endpoint,
                payload=payload,
            )
            return
        self._record_endpoint_success(endpoint)

    def _record_endpoint_exception(self, endpoint: str, exc: BaseException) -> None:
        self.endpoint_attempts.add(endpoint)
        self.endpoint_successes.discard(endpoint)
        self.endpoint_errors[endpoint] = _provider_failure_detail(
            provider=self.name,
            endpoint=endpoint,
            exc=exc,
        )


class YCNBCNewsSource(_EndpointErrorTrackingSource):
    """Optional CNBC scraping source for general and quote-page news."""

    name = "ycnbc"

    def __init__(self) -> None:
        super().__init__()
        self._available: Optional[bool] = None
        self._general_cache: Optional[tuple[float, List[NewsItem]]] = None

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            _import_ycnbc()
        except Exception:
            self._available = False
        else:
            self._available = True
        return self._available

    def unavailable_reason(self) -> Optional[str]:
        if self.is_available():
            return None
        return "the optional ycnbc package is not installed"

    def install_hint(self) -> str:
        return 'pip install "mtdata-mcp[news-ycnbc]"'

    def fetch_general_candidates(self, limit: int) -> List[NewsItem]:
        if not self.is_available():
            return []
        cached = self._general_cache
        if cached is not None and monotonic() - cached[0] <= _YCNBC_GENERAL_CACHE_TTL_SECONDS:
            self._record_endpoint_success("general_news")
            return deepcopy(cached[1][:limit])
        try:
            news_cls, _stocks_cls = _import_ycnbc()
            news_client = news_cls()
            out: List[NewsItem] = []
            rank = 0
            for category in _YCNBC_GENERAL_CATEGORIES:
                fetcher = getattr(news_client, category, None)
                if fetcher is None:
                    continue
                raw_items = fetcher() or []
                if not isinstance(raw_items, list):
                    continue
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    title = _safe_text(item.get("headline") or item.get("title"))
                    url = _safe_text(item.get("link")) or None
                    if not title:
                        continue
                    published_at = _parse_published_text(_safe_text(item.get("time") or item.get("posttime")))
                    tag = _safe_text(item.get("tag"))
                    metadata: Dict[str, Any] = {"source_rank": rank}
                    if tag:
                        metadata["tag"] = tag
                        metadata["search_text"] = tag
                    out.append(
                        NewsItem(
                            title=title,
                            provider=self.name,
                            source="CNBC",
                            kind="headline",
                            published_at=published_at,
                            url=url,
                            category=f"cnbc_{category}",
                            priority=NewsPriority.MEDIUM,
                            metadata=metadata,
                        )
                    )
                    rank += 1
                    if len(out) >= limit:
                        self._general_cache = (monotonic(), out)
                        self._record_endpoint_success("general_news")
                        return deepcopy(out)
            self._general_cache = (monotonic(), out)
            self._record_endpoint_success("general_news")
            return deepcopy(out[:limit])
        except Exception as exc:
            logger.exception("Error fetching YCNBC general candidates")
            self._record_endpoint_exception("general_news", exc)
            return []

    def fetch_related_candidates(self, context: InstrumentContext, limit: int) -> List[NewsItem]:
        if not self.is_available():
            return []
        symbol_candidates = context.cnbc_symbols
        if not symbol_candidates:
            return []
        try:
            _news_cls, stocks_cls = _import_ycnbc()
            if stocks_cls is None:
                return []
            stocks_client = stocks_cls()
            out: List[NewsItem] = []
            rank = 0
            for mapped_symbol in symbol_candidates:
                raw_items = stocks_client.news(mapped_symbol) or []
                if not isinstance(raw_items, list):
                    continue
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    title = _safe_text(item.get("headline") or item.get("title"))
                    url = _safe_text(item.get("link")) or None
                    if not title:
                        continue
                    published_at = _parse_published_text(_safe_text(item.get("posttime") or item.get("time")))
                    out.append(
                        NewsItem(
                            title=title,
                            provider=self.name,
                            source="CNBC Quote News",
                            kind="provider_associated",
                            published_at=published_at,
                            url=url,
                            category="quote_news",
                            priority=NewsPriority.MEDIUM,
                            metadata={
                                "source_rank": rank,
                                "cnbc_symbol": mapped_symbol,
                            },
                        )
                    )
                    rank += 1
                    if len(out) >= limit:
                        self._record_endpoint_success("related_news")
                        return out
            self._record_endpoint_success("related_news")
            return out
        except Exception as exc:
            logger.exception("Error fetching YCNBC related candidates for %s", context.symbol)
            self._record_endpoint_exception("related_news", exc)
            return []


def _finviz_publication_fields(value: Any) -> Dict[str, Any]:
    day = parse_finviz_publication_date(value)
    if day is None:
        return {"published_at": parse_finviz_datetime(value, allow_fuzzy=True)}
    return {
        "publication_date": day.isoformat(),
        "timestamp_precision": "date",
        "source_timezone": FINVIZ_CALENDAR_TIMEZONE,
    }


class FinvizNewsSource(_EndpointErrorTrackingSource):
    """Finviz-backed news provider and market context provider."""

    name = "finviz"

    def __init__(self) -> None:
        super().__init__()

    def is_available(self) -> bool:
        return True

    def fetch_general_candidates(self, limit: int) -> List[NewsItem]:
        try:
            result = get_general_news(news_type="news", limit=limit, page=1)
            self._record_endpoint_error("general_news", result)
            if not result.get("success"):
                return []
            items = result.get("items", [])
            out: List[NewsItem] = []
            for rank, item in enumerate(items):
                out.append(
                    NewsItem(
                        title=_safe_text(item.get("Title")),
                        provider=self.name,
                        source=_safe_text(item.get("Source")) or "Finviz",
                        kind="headline",
                        **_finviz_publication_fields(item.get("Date")),
                        url=_safe_text(item.get("Link")) or None,
                        category="market_news",
                        priority=NewsPriority.MEDIUM,
                        metadata={"source_rank": rank},
                    )
                )
            return out
        except Exception as exc:
            logger.exception("Error fetching Finviz general candidates")
            self._record_endpoint_exception("general_news", exc)
            return []

    def fetch_calendar_candidates(self, limit: int) -> List[NewsItem]:
        """Return market-wide economic events without instrument filtering."""
        # The calendar is already fetched in full. Apply caps after exposure,
        # time and impact selection rather than slicing the earliest releases.
        return self._fetch_economic_candidates()

    def fetch_related_candidates(self, context: InstrumentContext, limit: int) -> List[NewsItem]:
        items: List[NewsItem] = []
        if context.asset_class == "equity":
            items.extend(self._fetch_direct_equity_news(context, limit))
        markets = {
            "crypto": (get_crypto_performance, "coins", "crypto"),
            "forex": (get_forex_performance, "pairs", "forex"),
            "commodity": (get_futures_performance, "futures", "futures"),
            "index": (get_futures_performance, "futures", "futures"),
        }
        if context.asset_class in markets and context.finviz_row:
            fetch, rows_key, market = markets[context.asset_class]
            try:
                payload = fetch()
                self._record_endpoint_error("market_context", payload)
                items.extend(self._market_row(payload, context, rows_key=rows_key, market=market))
            except Exception as exc:
                self._record_endpoint_exception("market_context", exc)
        items.extend(self.fetch_calendar_candidates(limit))
        return items

    def _fetch_direct_equity_news(self, context: InstrumentContext, limit: int) -> List[NewsItem]:
        candidates = context.tickers
        if not candidates:
            return []

        unavailable_candidates = 0
        succeeded = False
        for candidate in candidates:
            try:
                result = get_stock_news(candidate, limit=limit, page=1)
            except Exception as exc:
                logger.exception("Error fetching direct Finviz equity news for %s via %s", context.symbol, candidate)
                self._record_endpoint_exception("related_news", exc)
                continue
            if not result.get("success"):
                if result.get("error_code") == "finviz_symbol_not_found":
                    unavailable_candidates += 1
                    if "related_news" in self.endpoint_errors:
                        continue
                self._record_endpoint_error("related_news", result)
                continue

            succeeded = True
            self._record_endpoint_success("related_news")
            out: List[NewsItem] = []
            for rank, item in enumerate(result.get("news", [])):
                metadata: Dict[str, Any] = {
                    "direct_symbol": candidate,
                    "source_rank": rank,
                }
                if candidate != context.symbol:
                    metadata["source_symbol"] = candidate
                title = _safe_text(item.get("Title"))
                company = result.get("company") or context.description or ""
                evidence = headline_evidence(title, ticker=candidate, company=company)
                if evidence:
                    metadata["evidence"] = evidence
                out.append(
                    NewsItem(
                        title=title,
                        provider=self.name,
                        source=_safe_text(item.get("Source")) or "Finviz",
                        kind="direct_symbol" if evidence else "provider_associated",
                        **_finviz_publication_fields(item.get("Date")),
                        url=_safe_text(item.get("Link")) or None,
                        category="symbol_news",
                        priority=NewsPriority.HIGH,
                        metadata=metadata,
                    )
                )
            if out:
                return out

        if succeeded:
            self._record_endpoint_success("related_news")
        if unavailable_candidates == len(candidates) and not context.metadata_hints:
            raise NewsSymbolUnavailableError(
                f"Symbol '{context.symbol}' was not found by the equity news provider."
            )
        return []

    def _market_row(
        self, payload: Dict[str, Any], context: InstrumentContext, *, rows_key: str, market: str
    ) -> List[NewsItem]:
        """Return the instrument's own row of a performance table."""
        rows = payload.get(rows_key) or []
        row = next((row for row in rows if row.get("Ticker") == context.finviz_row), None)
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
                published_at=datetime.now(timezone.utc),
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

    def _fetch_economic_candidates(self) -> List[NewsItem]:
        try:
            result = get_economic_calendar()
            self._record_endpoint_error("upcoming_events", result)
            if not result.get("success"):
                return []
            out: List[NewsItem] = []
            for rank, item in enumerate(result.get("items", [])):
                release = _safe_text(item.get("event")) or "Economic event"
                raw_event_for = _safe_text(item.get("ticker"))
                _country, event_for = RELEASE_REGIONS[economic_release_country(raw_event_for)]
                impact = finviz_calendar_impact(item.get("importance")) or ""
                day = parse_finviz_date_only_token(item.get("date"))
                if day is not None:
                    # Preserve the calendar token for date ordering and serialization.
                    scheduled_at = datetime.combine(day, datetime.min.time(), timezone.utc)
                    timestamp_precision = "date_only"
                else:
                    scheduled_at = parse_finviz_datetime(item.get("date"), allow_fuzzy=True)
                    timestamp_precision = "exact" if scheduled_at is not None else None
                reference_date = _economic_reference_date(item, scheduled_at)
                summary_parts = []
                for display_key, item_key in (
                    ("Actual", "actual"),
                    ("Forecast", "forecast"),
                    ("Previous", "previous"),
                    ("Category", "category"),
                    ("Reference", "reference"),
                ):
                    if display_key == "Reference" and reference_date:
                        continue
                    value = _safe_text(item.get(item_key))
                    if value:
                        summary_parts.append(f"{display_key}: {value}")
                priority = {
                    "high": NewsPriority.HIGH,
                    "medium": NewsPriority.MEDIUM,
                    "low": NewsPriority.LOW,
                }.get(impact, NewsPriority.MEDIUM)
                metadata: Dict[str, Any] = {
                    "event_for": event_for,
                    "raw_event_for": raw_event_for or None,
                    "impact": impact,
                    "provider_timezone": "America/New_York",
                    "source_rank": rank,
                    "search_text": " ".join(
                        _safe_text(item.get(key))
                        for key in ("event", "ticker", "category", "reference")
                    ),
                }
                if reference_date:
                    metadata["reference_date"] = reference_date
                elif item.get("reference"):
                    metadata["reference"] = item["reference"]
                if item.get("calendarId") is not None:
                    metadata["calendar_id"] = item["calendarId"]
                if day is not None:
                    metadata["has_actual"] = _safe_text(item.get("actual")).lower() not in {
                        "", "-", "n/a", "none", "null",
                    }
                out.append(
                    NewsItem(
                        title=f"{release}{f' ({event_for})' if event_for else ''}",
                        provider=self.name,
                        source="Finviz Economic Calendar",
                        kind="economic_event",
                        scheduled_at=scheduled_at,
                        timestamp_precision=timestamp_precision,
                        summary=" | ".join(summary_parts) or None,
                        category="economic_calendar",
                        priority=priority,
                        metadata=metadata,
                    )
                )
            return out
        except Exception as exc:
            logger.exception("Error fetching Finviz economic candidates")
            self._record_endpoint_exception("upcoming_events", exc)
            return []


class MT5NewsSource(_EndpointErrorTrackingSource):
    """MT5 local news provider."""

    name = "mt5"

    def __init__(self, db_path: Optional[str] = None):
        super().__init__()
        self.db_path = db_path
        self._available: Optional[bool] = None

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            result = get_mt5_news(news_db_path=self.db_path, limit=1)
            self._available = bool(result.get("success"))
        except Exception:
            self._available = False
        return self._available

    def fetch_general_candidates(self, limit: int) -> List[NewsItem]:
        return self._fetch_news(limit=limit, endpoint="general_news")

    def fetch_related_candidates(self, context: InstrumentContext, limit: int) -> List[NewsItem]:
        return self._fetch_news(limit=max(limit, 20), endpoint="related_news")

    def _fetch_news(self, limit: int, *, endpoint: str) -> List[NewsItem]:
        if not self.is_available():
            return []
        try:
            result = get_mt5_news(news_db_path=self.db_path, limit=limit)
            self._record_endpoint_error(endpoint, result)
            if not result.get("success"):
                return []
            out: List[NewsItem] = []
            observed_at = datetime.now(timezone.utc)
            for rank, item in enumerate(result.get("news", [])):
                raw_priority = item.get("priority")
                priority = NewsPriority.HIGH if isinstance(raw_priority, int) and raw_priority > 0 else NewsPriority.MEDIUM
                published_at = _maybe_parse_datetime(item.get("published_at"))
                metadata: Dict[str, Any] = {
                    "relative_time": _safe_text(item.get("relative_time")) or None,
                    "mt5_priority": raw_priority,
                    "flags": item.get("flags"),
                    "source_rank": rank,
                    "search_text": " ".join(
                        _safe_text(item.get(key))
                        for key in ("subject", "category", "source")
                    ),
                }
                if published_at is not None and published_at > observed_at:
                    metadata.update(
                        {
                            "timestamp_anomaly": "future_headline_timestamp",
                            "original_published_at": published_at.isoformat(),
                            "timestamp_adjustment": "clamped_to_observation_time",
                            "relative_time": "just now (source timestamp was ahead)",
                        }
                    )
                    published_at = observed_at
                out.append(
                    NewsItem(
                        title=_safe_text(item.get("subject")),
                        provider=self.name,
                        source=_safe_text(item.get("source") or item.get("category")) or "MT5",
                        kind="headline",
                        published_at=published_at,
                        category=_safe_text(item.get("category")) or None,
                        priority=priority,
                        metadata=metadata,
                    )
                )
            return out
        except Exception as exc:
            logger.exception("Error fetching MT5 news candidates")
            self._record_endpoint_exception(endpoint, exc)
            return []


def _source_endpoint_failures(
    source_details: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    failures: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for provider, details in source_details.items():
        endpoint_errors = details.get("endpoint_errors")
        if isinstance(endpoint_errors, dict) and endpoint_errors:
            failures[provider] = dict(endpoint_errors)
    return failures


def _provider_failures_are_retryable(
    provider_failures: Dict[str, Dict[str, Dict[str, Any]]],
) -> bool:
    return any(
        detail.get("retryable") is True
        for endpoint_errors in provider_failures.values()
        for detail in endpoint_errors.values()
        if isinstance(detail, dict)
    )


class NewsAggregator:
    """Aggregates general and instrument-related news across providers."""

    def __init__(self) -> None:
        self._sources: Dict[str, NewsSource] = {}
        self.register_source(FinvizNewsSource())
        self.register_source(MT5NewsSource())
        self.register_source(YCNBCNewsSource())

    def register_source(self, source: NewsSource) -> None:
        self._sources[source.name] = source

    def fetch_news(  # noqa: C901
        self,
        symbol: Optional[str] = None,
        source: Optional[str] = None,
        *,
        candidate_filter: Optional[Callable[[NewsItem], bool]] = None,
    ) -> Dict[str, Any]:
        bucket_size = _DEFAULT_BUCKET_SIZE
        candidate_limit = bucket_size * _CANDIDATE_MULTIPLIER
        symbol_norm = _normalize_symbol(symbol)
        context = _classify_instrument(symbol_norm) if symbol_norm else None
        embedding_service = get_news_embedding_service()
        selected_sources = {
            name: src for name, src in self._sources.items() if src.is_available()
        }
        pin = str(source or "auto").strip().lower() or "auto"
        if pin not in {"auto", "all", ""}:
            pinned = selected_sources.get(pin)
            if pinned is None:
                from .research.errors import (
                    capability_unsupported_error,
                    source_unavailable_error,
                )

                available = list(selected_sources)
                if pin in self._sources:
                    registered = self._sources[pin]
                    if not registered.is_available():
                        payload = source_unavailable_error(
                            capability="news",
                            source=pin,
                            available=available,
                            operation="news",
                        )
                        reason = getattr(registered, "unavailable_reason", None)
                        detail = reason() if callable(reason) else None
                        hint = getattr(registered, "install_hint", None)
                        install = hint() if callable(hint) else None
                        if detail:
                            payload["error"] = (
                                f"News source '{pin}' is unavailable because {detail}."
                            )
                        if install:
                            payload["remediation"] = (
                                f"Install it with {install}, or pass source=auto "
                                "to use every available adapter."
                            )
                        if pin == "ycnbc":
                            payload["missing_extra"] = "news-ycnbc"
                        return payload
                    return capability_unsupported_error(
                        capability="news",
                        source=pin,
                        available=available,
                        operation="news",
                    )
                return source_unavailable_error(
                    capability="news",
                    source=pin,
                    available=available,
                    operation="news",
                )
            selected_sources = {pin: pinned}
        
        # When a symbol is specified, reduce general news to avoid drowning symbol-relevant news in noise
        general_bucket_size = bucket_size
        if context is not None:
            general_bucket_size = 5
        if not selected_sources:
            return {
                "success": False,
                "error": "No news sources available",
                "general_news": [],
                "related_news": [],
                "market_context": [],
                "impact_news": [],
                "upcoming_events": [],
                "recent_events": [],
            }

        for selected_source in selected_sources.values():
            reset_diagnostics = getattr(
                selected_source,
                "reset_endpoint_diagnostics",
                None,
            )
            if callable(reset_diagnostics):
                reset_diagnostics()

        general_candidates: List[NewsItem] = []
        related_candidates: List[NewsItem] = []
        market_context_candidates: List[NewsItem] = []
        calendar_candidates: List[NewsItem] = []
        source_details: Dict[str, Dict[str, Any]] = {}

        for name, source in selected_sources.items():
            try:
                general_items = source.fetch_general_candidates(candidate_limit)
                general_candidates.extend(general_items)
                related_items: List[NewsItem] = []
                calendar_items: List[NewsItem] = []
                if context is not None:
                    related_items = source.fetch_related_candidates(context, candidate_limit)
                    context_items = [
                        item for item in related_items if item.kind == "market_snapshot"
                    ]
                    news_items = [
                        item for item in related_items if item.kind != "market_snapshot"
                    ]
                    related_candidates.extend(news_items)
                    market_context_candidates.extend(context_items)
                else:
                    news_items = []
                    context_items = []
                    calendar_fetcher = getattr(
                        source,
                        "fetch_calendar_candidates",
                        None,
                    )
                    if callable(calendar_fetcher):
                        calendar_items = calendar_fetcher(candidate_limit)
                        calendar_candidates.extend(calendar_items)
                endpoint_errors = dict(getattr(source, "endpoint_errors", {}) or {})
                endpoint_attempts = set(
                    getattr(source, "endpoint_attempts", set()) or set()
                )
                endpoint_successes = set(
                    getattr(source, "endpoint_successes", set()) or set()
                )
                source_succeeded = (
                    bool(endpoint_successes)
                    if endpoint_attempts
                    else not bool(endpoint_errors)
                    or bool(
                        general_items
                        or news_items
                        or context_items
                        or calendar_items
                    )
                )
                source_details[name] = {
                    "success": source_succeeded,
                    "general_candidates": len(general_items),
                    "related_candidates": len(news_items),
                    "market_context_candidates": len(context_items),
                    "calendar_candidates": len(calendar_items),
                }
                if endpoint_attempts:
                    source_details[name]["endpoints_attempted"] = sorted(
                        endpoint_attempts
                    )
                    source_details[name]["endpoints_succeeded"] = sorted(
                        endpoint_successes
                    )
                if endpoint_errors:
                    source_details[name]["endpoint_errors"] = endpoint_errors
            except NewsSymbolUnavailableError as exc:
                return {
                    "success": False,
                    "error": str(exc),
                    "error_code": "news_symbol_unavailable",
                    "symbol": context.symbol if context is not None else symbol_norm,
                    "remediation": (
                        "Use symbols_list to verify a broker FX or crypto symbol, "
                        "or verify the standard US equity ticker used by the news "
                        "provider. Use screener to discover supported equities."
                    ),
                    "related_tools": [
                        "symbols_list",
                        "screener",
                        "news",
                    ],
                }
            except Exception as exc:
                logger.exception("Error collecting news from %s", name)
                failure = _provider_failure_detail(
                    provider=name,
                    endpoint="collection",
                    exc=exc,
                )
                source_details[name] = {
                    "success": False,
                    "error": failure["error"],
                    "error_code": failure["error_code"],
                    "retryable": failure["retryable"],
                    "endpoint_errors": {"collection": failure},
                }

        endpoint_failures = _source_endpoint_failures(source_details)
        if source_details and not any(details.get("success") for details in source_details.values()):
            return {
                "success": False,
                "error": "All news sources failed",
                "error_code": "all_news_sources_failed",
                "operation": "news",
                "retryable": _provider_failures_are_retryable(endpoint_failures),
                "remediation": (
                    "Retry when retryable is true, pin another source, or use "
                    "detail='full' to inspect each failed provider endpoint."
                ),
                "related_tools": ["news", "calendar"],
                "symbol": context.symbol if context is not None else None,
                "instrument": context.to_dict() if context is not None else None,
                "sources_used": [],
                "sources_attempted": list(selected_sources),
                "source_details": source_details,
                "provider_failures": endpoint_failures,
                "general_news": [],
                "related_news": [],
                "market_context": [],
                "impact_news": [],
                "upcoming_events": [],
                "recent_events": [],
            }

        if candidate_filter is not None:
            general_candidates = list(filter(candidate_filter, general_candidates))
            related_candidates = list(filter(candidate_filter, related_candidates))
            calendar_candidates = list(filter(candidate_filter, calendar_candidates))
            market_context_candidates = list(filter(candidate_filter, market_context_candidates))
        now = datetime.now(timezone.utc)
        # Each story goes into one bucket: news about the instrument, else shocks, else the rest.
        headlines = _rate_and_merge(
            [item for item in related_candidates if item.kind != "economic_event"] + general_candidates, context
        )
        headlines.sort(key=lambda item: _points(item, now), reverse=True)
        related = [item for item in headlines if item.relevance_score > 0]
        # Headlines of a company's page that do not name it come behind those that do.
        related.sort(key=lambda item: item.kind == "provider_associated")
        if context is not None and _apply_embedding_rerank(related, context):
            related.sort(key=lambda item: (item.kind == "provider_associated", -_points(item, now)))
        others = [item for item in headlines if item.relevance_score <= 0]
        shocks = [item for item in others if context is not None and item.importance_score == SHOCK]
        impact_news = shocks[:_DEFAULT_IMPACT_BUCKET_SIZE]
        general_news = [item for item in others if item not in impact_news][:general_bucket_size]
        events = [item for item in related_candidates if item.kind == "economic_event"] + calendar_candidates
        events = list({item.dedupe_key(): item for item in events}.values())
        upcoming_events, recent_events = _split_calendar_events(events, context)

        related_news = related[:bucket_size]
        market_context = market_context_candidates
        selected_general_counts = Counter(item.provider for item in general_news)
        selected_related_counts = Counter(item.provider for item in related_news)
        selected_context_counts = Counter(item.provider for item in market_context)
        selected_impact_counts = Counter(item.provider for item in impact_news)
        selected_upcoming_counts = Counter(item.provider for item in upcoming_events)
        selected_recent_counts = Counter(item.provider for item in recent_events)
        for name, details in source_details.items():
            details["selected_general"] = selected_general_counts.get(name, 0)
            details["selected_related"] = selected_related_counts.get(name, 0)
            details["selected_market_context"] = selected_context_counts.get(name, 0)
            details["selected_impact"] = selected_impact_counts.get(name, 0)
            details["selected_upcoming"] = selected_upcoming_counts.get(name, 0)
            details["selected_recent"] = selected_recent_counts.get(name, 0)
            details["selected_total"] = (
                details["selected_general"]
                + details["selected_related"]
                + details["selected_market_context"]
                + details["selected_impact"]
                + details["selected_upcoming"]
                + details["selected_recent"]
            )
        payload = {
            "success": True,
            "partial": bool(endpoint_failures),
            "symbol": context.symbol if context is not None else None,
            "relevance_status": (
                "market_wide"
                if context is None
                else "symbol_matched"
                if related_news
                else "no_symbol_specific_news"
            ),
            "instrument": context.to_dict() if context is not None else None,
            "sources_used": list(selected_sources.keys()),
            "source_details": source_details,
            "matching": {
                "model": "keyword_plus_cosine_similarity",
                "notes": [
                    "Ranks direct symbol mentions, asset-class terms, macro exposures, and text cosine similarity.",
                    "Reserves up to five newest direct-symbol headlines before relevance-ranked related items.",
                    "Related news excludes quote snapshots; delayed Finviz performance rows are separated into market_context.",
                    "Impact news highlights high-importance systemic headlines such as war, sanctions, tariffs, and energy shocks.",
                    "Upcoming events surface future economic-calendar items in a dedicated section so they do not get buried by headlines.",
                    "Recent events surface the latest economic releases separately, with actual values when the source provides them.",
                ],
                "embeddings": embedding_service.status() if context is not None else {"enabled": embedding_service.enabled},
            },
            "related_news": [item.to_dict() for item in related_news],
            "market_context": [item.to_dict() for item in market_context],
            "general_news": [item.to_dict() for item in general_news],
            "impact_news": [item.to_dict() for item in impact_news],
            "upcoming_events": [item.to_dict() for item in upcoming_events],
            "recent_events": [item.to_dict() for item in recent_events],
        }
        if context is not None:
            payload["related_candidates"] = len(related)
        if endpoint_failures:
            payload["provider_failures"] = endpoint_failures
            warnings_out: List[str] = []
            for provider, errors in endpoint_failures.items():
                if not isinstance(errors, dict):
                    continue
                retry_after_seconds = next(
                    (
                        info.get("retry_after_seconds")
                        for info in errors.values()
                        if isinstance(info, dict)
                        and info.get("retry_after_seconds") not in (None, "")
                    ),
                    None,
                )
                message = f"{provider} failed {', '.join(sorted(errors))}."
                if retry_after_seconds not in (None, ""):
                    message += f" Retry after {retry_after_seconds} seconds."
                warnings_out.append(message)
            if warnings_out:
                payload["warnings"] = warnings_out
            payload["status"] = "partial"
        if context is not None and context.asset_class == "equity":
            provider_symbol = normalize_equity_provider_symbol(context.symbol)
            if provider_symbol and provider_symbol != context.symbol:
                payload["requested_symbol"] = context.symbol
                payload["finviz_ticker"] = provider_symbol
        if context is not None and not related_news and general_news:
            if context.asset_class == "equity":
                payload["symbol_news_note"] = (
                    f"No {context.symbol}-specific related news passed relevance gates; "
                    "general_news remains market-wide. news(view='ticker', "
                    "source='finviz') can provide raw per-ticker headlines for "
                    "supported equities."
                )
            else:
                payload["symbol_news_note"] = (
                    f"No {context.symbol}-specific related news passed relevance gates; "
                    "general, impact, and economic-calendar buckets retain relevant "
                    "market context. Use limit_per_bucket to bound each family."
                )
        if context is None:
            general_news_rows = payload.pop("general_news")
            related_news_rows = payload.pop("related_news")
            payload["general_news"] = general_news_rows
            payload["related_news"] = related_news_rows
        return payload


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
    candidate_filter: Optional[Callable[[NewsItem], bool]] = None,
) -> Dict[str, Any]:
    """Fetch general news and, when requested, instrument-related news."""

    aggregator = get_news_aggregator()
    return aggregator.fetch_news(symbol=symbol, source=source, candidate_filter=candidate_filter)
