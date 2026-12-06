"""RAG retriever: embeds queries and searches Qdrant vector store with PII-safe logging."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from app.llm.base import EmbeddingProvider
from app.rag.vector_store import SearchHit, VectorStore
from app.security import redact_pii

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    hits: list[SearchHit]
    embed_latency_ms: float
    search_latency_ms: float


class Retriever:
    """Retrieves top-k relevant corpus chunks for a user query."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        default_top_k: int = 4,
        default_min_score: float | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._default_top_k = max(1, default_top_k)
        self._default_min_score = default_min_score

    def retrieve_with_timings(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RetrievalOutcome:
        k = max(1, top_k if top_k is not None else self._default_top_k)
        threshold = min_score if min_score is not None else self._default_min_score

        safe_query = redact_pii(query)
        logger.debug("Retrieving top_k=%d min_score=%s query=%s", k, threshold, safe_query)

        t0 = time.perf_counter()
        query_vec = self._embedder.embed_query(query)
        t1 = time.perf_counter()
        hits = self._vector_store.search(query_vector=query_vec, top_k=k, min_score=threshold)
        t2 = time.perf_counter()

        return RetrievalOutcome(
            hits=hits,
            embed_latency_ms=(t1 - t0) * 1000.0,
            search_latency_ms=(t2 - t1) * 1000.0,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        return self.retrieve_with_timings(query=query, top_k=top_k, min_score=min_score).hits
