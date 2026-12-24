from datetime import datetime, timedelta, timezone

from mtdata.services import unified_news as svc


def test_recurring_releases_do_not_collapse_into_one_story_or_a_headline(monkeypatch):
    rows = [
        {"date": "2026-08-01T12:30:00Z", "reference": "July"},
        {"date": "2026-09-01T12:30:00Z", "reference": "August"},
        {"date": "2026-09-01T08:30:00-04:00", "reference": "August"},
        {"date": "2026-09-01T12:30:00Z", "reference": "July"},
    ]
    monkeypatch.setattr(svc, "get_economic_calendar", lambda **kwargs: {
        "success": True, "items": [dict(row, event="CPI", ticker="USD") for row in rows],
    })
    candidates = svc.FinvizNewsSource().fetch_calendar_candidates(20)
    headline = svc.NewsItem("CPI (USD)", "finviz", "Reuters")
    retained = svc._dedupe_items([*candidates, headline])
    assert len(retained) == 4
    assert len({item.dedupe_key() for item in retained}) == 4
    assert headline in retained


def test_identically_titled_bulletins_require_compatible_publication_times():
    start = datetime(2026, 8, 5, 15, tzinfo=timezone.utc)
    rows = [
        svc.NewsItem("Market update", "mt5", "wire", published_at=start + timedelta(minutes=minutes))
        for minutes in (0, 5, 60)
    ]
    rows.extend(svc.NewsItem("Market update", "finviz", "wire", publication_date=day)
                for day in ("2026-08-01", "2026-08-02"))
    assert svc._dedupe_items(rows) == [rows[0], *rows[2:]]


def test_deduplication_accumulates_all_sources_when_the_preferred_story_changes():
    sources = ["finviz", "ycnbc", "mt5"]
    rows = [
        svc.NewsItem("Rate decision", name, name, url=f"https://example.org/{name}", importance_score=i)
        for i, name in enumerate(sources)
    ]
    [winner] = svc._dedupe_items(rows)
    assert winner.provider == "mt5"
    assert winner.metadata["also_reported_by"] == [
        {"provider": name, "source": name} for name in sorted(sources)
    ]
    assert winner.metadata["alternate_urls"] == [row.url for row in rows[:2]]


def test_direct_symbol_news_preserves_date_precision_and_explicit_midnight(monkeypatch):
    monkeypatch.setattr(svc, "get_stock_news", lambda *args, **kwargs: {"success": True, "news": [
        {"Title": "Closing wrap", "Date": "Aug 19 '26"},
        {"Title": "Overnight news", "Date": "2026-08-19T00:00:00Z"},
    ]})
    context = svc.InstrumentContext("AAPL", "equity", "AAPL", None, (), ())
    day, exact = svc.FinvizNewsSource()._fetch_direct_equity_news(context, 2)
    assert day.published_at is None
    assert day.publication_date == "2026-08-19"
    assert exact.published_at == datetime(2026, 8, 19, tzinfo=timezone.utc)
    assert exact.publication_date is None


def test_yearless_leap_day_is_the_last_observed_leap_day():
    for year in (2026, 2028):
        now = datetime(year, 1, 31, tzinfo=timezone.utc)
        assert svc.parse_finviz_publication_date("Feb-29", now=now).isoformat() == "2024-02-29"


def test_calendar_buckets_follow_the_provider_day_and_do_not_lose_zero_actuals(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 8, 20, 2, tzinfo=timezone.utc)

    monkeypatch.setattr(svc, "datetime", Clock)
    monkeypatch.setattr(svc, "get_economic_calendar", lambda **kw: {
        "success": True, "items": [
            {"event": "Pending", "date": "2026-08-19T00:00:00Z", "ticker": "USD", "actual": "-"},
            {"event": "Reported", "date": "2026-08-19", "ticker": "USD", "actual": 0},
            {"event": "Tomorrow", "date": "2026-08-20T00:00:00+08:00", "ticker": "USD"},
            {"event": "Exact", "date": "2026-08-20T02:00:00Z", "ticker": "USD"},
        ],
    })
    items = svc.FinvizNewsSource().fetch_calendar_candidates(20)
    for context in (None, svc.InstrumentContext("EURUSD", "forex", "EUR", "USD", (), ())):
        upcoming, recent = svc._split_calendar_events(items, context)
        assert [item.title for item in upcoming] == ["Pending (USD)", "Tomorrow (USD)"]
        assert upcoming[1].to_dict()["scheduled_at"] == "2026-08-20"
        assert [item.title for item in recent] == ["Exact (USD)", "Reported (USD)"]
        assert recent[1].summary == "Actual: 0"


def test_relevant_release_after_provider_prefix_enters_impact_ranking(monkeypatch):
    rows = [
        {"date": "2099-04-01T09:00:00Z", "event": f"Survey {i}", "importance": 1, "ticker": "JPY"}
        for i in range(105)
    ]
    rows.append({"date": "2099-04-02T14:00:00Z", "event": "CPI", "importance": 3, "ticker": "USD"})
    monkeypatch.setattr(svc, "get_economic_calendar", lambda: {"success": True, "items": rows})
    monkeypatch.setattr(svc, "get_forex_performance", lambda: {"success": True, "pairs": []})
    context = svc.InstrumentContext("EURUSD", "forex", "EUR", "USD", (), ())
    source = svc.FinvizNewsSource()
    general, _ = svc._split_calendar_events(source.fetch_calendar_candidates(100))
    related, _ = svc._split_calendar_events(source.fetch_related_candidates(context, 100), context)
    assert general[0].title == "CPI (USD)"
    assert [item.title for item in related] == ["CPI (USD)"]


def test_only_measured_cosines_participate_in_reranking(monkeypatch):
    items = [svc.NewsItem(str(i), "wire", "wire", relevance_score=2.0) for i in range(7)]
    scores = {item.dedupe_key(): score for item, score in zip(items, [float("nan"), "bad", True, -1.1, 1.1])}

    class Backend:
        top_n = len(items)
        weight = 1.0

        def is_available(self):
            return True

        def score_documents(self, context, documents):
            return scores

    monkeypatch.setattr(svc, "get_news_embedding_service", Backend)
    context = svc.InstrumentContext("AAPL", "equity", "AAPL", None, (), ())
    assert not svc._apply_embedding_rerank(items, context)
    scores[items[5].dedupe_key()] = 0.0
    assert svc._apply_embedding_rerank(items, context)
    assert [item for item in items if item.metadata.get("embedding_used")] == [items[5]]
    assert all(item.relevance_score == 2 for item in items)


def test_failed_market_context_does_not_discard_the_calendar(monkeypatch):
    def unavailable():
        raise TimeoutError("forex timeout")

    monkeypatch.setattr(svc, "get_forex_performance", unavailable)
    monkeypatch.setattr(svc, "get_economic_calendar", lambda **kw: {"success": True, "items": [
        {"event": "CPI", "date": "2099-01-01T14:00:00Z", "ticker": "USD"},
    ]})
    source = svc.FinvizNewsSource()
    context = svc.InstrumentContext("EURUSD", "forex", "EUR", "USD", (), ())
    assert [item.title for item in source.fetch_related_candidates(context, 10)] == ["CPI (USD)"]
    assert source.endpoint_errors["market_context"]["retryable"] is True


def test_failed_alias_lookup_is_not_evidence_of_an_unknown_symbol(monkeypatch):
    def fetch(candidate, **kw):
        if candidate == "BRK-B":
            raise TimeoutError("timeout")
        return {"success": False, "error": "no page", "error_code": "finviz_symbol_not_found"}

    monkeypatch.setattr(svc, "get_stock_news", fetch)
    context = svc.InstrumentContext("BRK.B", "equity", "BRK", None, (), ())
    for aliases in (["BRK.B", "BRK-B"], ["BRK-B", "BRK.B"]):
        monkeypatch.setattr(svc, "_build_equity_symbol_candidates", lambda context: aliases)
        source = svc.FinvizNewsSource()
        assert source._fetch_direct_equity_news(context, 10) == []
        assert source.endpoint_errors["related_news"]["retryable"] is True


def test_impact_cut_uses_unrounded_scores_and_one_clock(monkeypatch):
    class Wire:
        name = "wire"

        def is_available(self):
            return True

        def fetch_general_candidates(self, limit):
            return []

        def fetch_related_candidates(self, context, limit):
            return [svc.NewsItem("First", "wire", "wire", importance_score=5),
                    svc.NewsItem("Second", "wire", "wire", importance_score=4)]

    clocks = []

    def score(item, context, *, now):
        clocks.append(now)
        return (3.00001 if item.title == "First" else 3.00002), []

    monkeypatch.setattr(svc, "_DEFAULT_IMPACT_BUCKET_SIZE", 1)
    monkeypatch.setattr(svc, "_score_systemic_impact", score)
    monkeypatch.setattr(svc, "_score_then_dedupe_items", lambda items, context=None: list(items))
    monkeypatch.setattr(svc, "_apply_embedding_rerank", lambda *args: False)
    monkeypatch.setattr(svc, "get_symbol_info_cached", lambda symbol: None)
    aggregator = svc.NewsAggregator()
    aggregator._sources = {"wire": Wire()}
    result = aggregator.fetch_news("AAPL")
    assert len(clocks) == 2 and clocks[0] == clocks[1]
    assert result["impact_news"][0]["title"] == "Second"
    assert result["impact_news"][0]["metadata"]["systemic_impact_score"] == 3
