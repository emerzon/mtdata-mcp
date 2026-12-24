"""What the optional language model does to the order of related headlines."""

from types import SimpleNamespace

import pytest

from mtdata.services import unified_news as service
from tests.services.news._feed import headline, titles


@pytest.fixture
def model(monkeypatch):
    """A stand-in for the model. ``likes`` maps words of a title to a similarity; other headlines get 0."""
    likes = {}

    def score(_context, items):
        return {item.dedupe_key(): next((value for word, value in likes.items() if word in item.title), 0.0) for item in items}

    stand_in = SimpleNamespace(
        enabled=True, top_n=5, weight=1.0, is_available=lambda: True, score_documents=score, status=lambda: {"enabled": True}
    )
    monkeypatch.setattr(service, "get_news_embedding_service", lambda: stand_in)
    return likes


def test_a_headline_that_the_model_likes_moves_ahead_of_a_newer_one(feed, model):
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    assert titles(feed.news("NAS100", limit=1), "related_news") == ["Nasdaq futures edge lower"]
    model["rallies"] = 0.95
    assert titles(feed.news("NAS100", limit=1), "related_news") == ["Nasdaq rallies on chip results"]
    answer = feed.news("NAS100", detail="full")
    assert answer["matching"] == {"embeddings": {"enabled": True}}
    (first, second) = answer["related_news"]
    assert second["metadata"]["embedding_used"] is True
    assert second["relevance_score"] == second["metadata"]["final_relevance_score"] == 2.95


@pytest.mark.parametrize("score", [float("nan"), "bad", True, -1.1, 1.1])
def test_a_score_that_is_no_similarity_is_ignored(feed, model, score):
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    model["rallies"] = score
    rows = {row["title"]: row for row in feed.news("NAS100", detail="full")["related_news"]}
    assert "embedding_used" not in rows["Nasdaq rallies on chip results"]["metadata"]
    assert rows["Nasdaq rallies on chip results"]["relevance_score"] == 2.0
    assert rows["Nasdaq futures edge lower"]["metadata"]["embedding_score"] == 0.0
