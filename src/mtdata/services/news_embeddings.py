"""An optional language model that helps to rank related news. It is off by default, because it has to be downloaded."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

import numpy as np
from cachetools import LRUCache

from ..bootstrap.settings import news_embeddings_config
from ..shared.version import install_command

if TYPE_CHECKING:
    from .news_markets import InstrumentContext

logger = logging.getLogger(__name__)

_LIBRARY_LOGGERS = ("sentence_transformers", "transformers", "huggingface_hub")


def format_query_text(context: InstrumentContext) -> str:
    """Describe an instrument to the model."""
    parts = {
        "symbol": context.symbol,
        "asset class": context.asset_class,
        "base asset": context.base_asset,
        "quote asset": context.quote_asset,
        "description": context.description,
        "names": ", ".join((*context.names, *context.market_names)),
    }
    return " | ".join(f"{name}: {value}" for name, value in parts.items() if value)


@contextmanager
def _quiet_libraries() -> Iterator[None]:
    """Keep the progress reports of the libraries out of the log."""
    levels = {name: logging.getLogger(name).level for name in _LIBRARY_LOGGERS}
    try:
        for name in levels:
            logging.getLogger(name).setLevel(logging.ERROR)
        yield
    finally:
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)


class NewsEmbeddingService:
    """Loads the model when it is first needed, and remembers the vectors of the last texts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # several requests run at once, but one model serves them all
        self._model: Any = None
        self._tried_to_load = False
        self._error: Optional[str] = None
        self._vectors: LRUCache = LRUCache(maxsize=max(1, news_embeddings_config.cache_size))

    @property
    def enabled(self) -> bool:
        return news_embeddings_config.enabled and news_embeddings_config.weight > 0

    @property
    def top_n(self) -> int:
        return news_embeddings_config.top_n

    @property
    def weight(self) -> float:
        return news_embeddings_config.weight

    def status(self) -> Dict[str, Any]:
        status = {"model": news_embeddings_config.model_name, "loaded": self._model is not None}
        return status | {"top_n": self.top_n, "weight": self.weight} | ({"error": self._error} if self._error else {})

    def similarities(self, context: InstrumentContext, titles: List[str]) -> Optional[List[float]]:
        """Return how close each headline is to the instrument, from -1 to 1, or None if there is no model."""
        with self._lock, _quiet_libraries():
            self._load()
            if self._model is None:
                return None
            try:
                (instrument,) = self._encode("query", [format_query_text(context)])
                return (np.stack(self._encode("document", titles)) @ instrument).tolist()
            except Exception as exc:
                self._error = f"The model could not read the headlines: {exc}"
                logger.warning(self._error)
                return None

    def _load(self) -> None:
        if self._tried_to_load or not self.enabled:
            return
        self._tried_to_load = True
        if token := os.getenv(news_embeddings_config.hf_token_env_var):
            os.environ.setdefault("HF_TOKEN", token)
        name = news_embeddings_config.model_name
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(name, truncate_dim=news_embeddings_config.truncate_dim)
        except Exception as exc:
            self._error = f"The model {name} could not be loaded: {exc}"
            if getattr(exc, "name", None) == "sentence_transformers":
                self._error = f"sentence-transformers is not installed. Use {install_command('news-embeddings')}."
            logger.warning(self._error)

    def _encode(self, kind: str, texts: List[str]) -> List[np.ndarray]:
        """Return a vector of length 1 for each text. Models read a ``query`` in another way than a ``document``."""
        known = {text: self._vectors[kind, text] for text in texts if (kind, text) in self._vectors}
        new = [text for text in dict.fromkeys(texts) if text not in known]
        if new:
            encode = getattr(self._model, f"encode_{kind}")
            known |= zip(new, encode(new, normalize_embeddings=True, show_progress_bar=False), strict=True)
            self._vectors.update({(kind, text): known[text] for text in new})
        return [known[text] for text in texts]


_service: Optional[NewsEmbeddingService] = None


def get_news_embedding_service() -> NewsEmbeddingService:
    """Return the service that all requests share."""
    global _service
    if _service is None:
        _service = NewsEmbeddingService()
    return _service
