"""What the optional language model does to the order of related headlines."""

import importlib
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.bootstrap.settings import NewsEmbeddingsConfig, news_embeddings_config
from mtdata.services import unified_news as service
from mtdata.services.news_embeddings import NewsEmbeddingService, format_query_text
from mtdata.services.news_markets import describe_instrument
from mtdata.shared.version import install_command
from tests.services.news._feed import headline, titles


class Model:
    """A stand-in for a SentenceTransformer. ``likes`` maps words of a title to their similarity; other titles get 0."""

    def __init__(self, name="", **_options):
        self.likes, self.queries, self.batches = {}, [], []

    def encode_query(self, texts, **options):
        self.queries += texts
        return self._vectors([1.0 for _ in texts], **options)

    def encode_document(self, texts, **options):
        self.batches.append(texts)
        liked = [next((n for word, n in self.likes.items() if word in text), 0.0) for text in texts]
        return self._vectors(liked, **options)

    @staticmethod
    def _vectors(cosines, *, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings and not show_progress_bar
        return np.array([[cosine, np.sqrt(1 - cosine**2)] for cosine in cosines], dtype=np.float32)


def library(load):
    """A stand-in for the package sentence_transformers."""
    return SimpleNamespace(SentenceTransformer=lambda *_, **__: load())


@pytest.fixture
def model(monkeypatch):
    """The model is on, and its library loads the stand-in."""
    stand_in = Model()
    monkeypatch.setattr(news_embeddings_config, "enabled", True)
    monkeypatch.setitem(sys.modules, "sentence_transformers", library(lambda: stand_in))
    shared = NewsEmbeddingService()
    monkeypatch.setattr(service, "get_news_embedding_service", lambda: shared)
    return stand_in


def test_a_headline_that_the_model_likes_moves_ahead_of_a_newer_one(feed, model):
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    assert titles(feed.news("NAS100", limit=1), "related_news") == ["Nasdaq futures edge lower"]
    model.likes["rallies"] = 0.95
    feed.general[1]["Title"] += " again"  # the vectors of known titles are remembered
    assert titles(feed.news("NAS100", limit=1), "related_news") == ["Nasdaq rallies on chip results again"]
    answer = feed.news("NAS100", detail="full")
    assert answer["matching"]["embeddings"]["loaded"] is True
    (_first, second) = answer["related_news"]
    assert (second["relevance_score"], second["metadata"]["embedding_score"]) == (2.95, 0.95)


def test_the_model_can_bring_a_row_onto_the_page_that_would_not_be_there(feed, model):
    feed.general = [headline(f"Nasdaq story {n}", n) for n in range(40)]
    model.likes["story 39"] = 1.0
    assert "Nasdaq story 39" in titles(feed.news("NAS100"), "related_news")


def test_a_row_that_only_stands_on_the_companys_page_stays_behind_those_that_name_it(feed, model):
    feed.companies["AAPL"] = [headline("Chip makers shine", 1), headline("Apple shares fall", 60 * 20)]
    model.likes["Chip"] = 1.0
    assert titles(feed.news("AAPL.NAS", limit=1), "related_news") == ["Apple shares fall"]


def test_a_headline_that_the_model_dislikes_stays_in_one_bucket(feed, model):
    feed.companies["AAPL"] = [headline("Chip makers shine", 1), headline("Apple shares fall", 60)]
    model.likes["Chip"] = -1.0
    answer = feed.news("AAPL.NAS")
    assert titles(answer, "related_news") == ["Chip makers shine", "Apple shares fall"]
    assert "general_news" not in answer


def test_a_vector_that_is_no_number_gives_no_score(feed, model):
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    model.likes["rallies"] = float("nan")
    rows = {row["title"]: row for row in feed.news("NAS100", detail="full")["related_news"]}
    assert rows["Nasdaq rallies on chip results"]["relevance_score"] == 2.0
    assert "embedding_score" not in rows["Nasdaq rallies on chip results"]["metadata"]
    assert rows["Nasdaq futures edge lower"]["metadata"]["embedding_score"] == 0.0


def test_each_text_is_read_once(model):
    embeddings, euro = NewsEmbeddingService(), describe_instrument("EURUSD")
    first = embeddings.similarities(euro, ["Euro rises", "Euro falls", "Euro rises"])
    assert embeddings.similarities(euro, ["Euro falls", "Fed cuts rates"]) == [0.0, 0.0] and first == [0.0, 0.0, 0.0]
    assert model.batches == [["Euro rises", "Euro falls"], ["Fed cuts rates"]]
    assert model.queries == [format_query_text(euro)]


def test_a_failure_of_the_model_costs_only_its_scores(feed, model, monkeypatch):
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    monkeypatch.setattr(model, "encode_document", lambda *_, **__: 1 / 0)
    answer = feed.news("NAS100", detail="full")
    assert len(answer["related_news"]) == 2
    assert answer["matching"]["embeddings"]["error"] == "The model could not read the headlines: division by zero"


@pytest.mark.parametrize(
    ("package", "error"),
    [
        (None, f"sentence-transformers is not installed. Use {install_command('news-embeddings')}."),
        # An installed library can miss a part of another one.
        (library(lambda: importlib.import_module("no_such_part")), "No module named 'no_such_part'"),
    ],
)
def test_a_model_that_cannot_be_loaded_is_tried_once_and_explained(model, monkeypatch, caplog, package, error):
    monkeypatch.setitem(sys.modules, "sentence_transformers", package)
    embeddings = NewsEmbeddingService()
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert embeddings.similarities(describe_instrument("EURUSD"), ["Euro rises"]) is None
    assert error in embeddings.status()["error"]
    assert len(caplog.records) == 1


def test_the_model_is_off_unless_it_is_wanted(feed, monkeypatch):
    for name in ("ENABLED", "TOP_N"):
        monkeypatch.delenv(f"MTDATA_NEWS_EMBEDDINGS_{name}", raising=False)
    config = NewsEmbeddingsConfig()
    assert (config.enabled, config.top_n) == (False, 50)
    monkeypatch.setitem(sys.modules, "sentence_transformers", library(lambda: pytest.fail("loaded")))
    feed.general = [headline("Nasdaq futures edge lower", 10), headline("Nasdaq rallies on chip results", 60)]
    assert "matching" not in feed.news("NAS100", detail="full")


def test_the_model_reads_what_the_symbol_stands_for():
    text = format_query_text(describe_instrument("NAS100"))
    assert text.startswith("symbol: NAS100 | asset class: index | base asset: NAS | names: Nasdaq, NDX, tech stocks")
