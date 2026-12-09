"""RAG retriever: embeds queries and searches Qdrant vector store with PII-safe logging."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace

from app.llm.base import EmbeddingProvider
from app.rag.vector_store import SearchHit, VectorStore
from app.security import redact_pii

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "no",
    "not", "of", "on", "or", "pls", "please", "the", "this", "to", "u",
    "was", "what", "whats", "when", "where", "wheres", "which", "who",
    "why", "will", "with", "you", "your",
})


def _stem_token(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 3 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem_token(w) for w in words if w not in _STOP_WORDS and len(w) > 1}


def compute_lexical_boost(
    query: str,
    title: str,
    section: str,
    *,
    per_token: float = 0.03,
    cap: float = 0.06,
) -> float:
    """Compute a capped score bonus for stemmed query tokens matching title or section."""
    if per_token <= 0.0 or cap <= 0.0:
        return 0.0
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    heading_tokens = _tokenize(f"{title} {section}")
    matches = len(q_tokens & heading_tokens)
    return min(cap, matches * per_token)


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
        lexical_boost_per_token: float = 0.0,
        lexical_boost_cap: float = 0.0,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._default_top_k = max(1, default_top_k)
        self._default_min_score = default_min_score
        self._boost_per_token = max(0.0, lexical_boost_per_token)
        self._boost_cap = max(0.0, lexical_boost_cap)

    def retrieve_with_timings(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RetrievalOutcome:
        k = max(1, top_k if top_k is not None else self._default_top_k)
        threshold = min_score if min_score is not None else self._default_min_score
        use_boost = self._boost_per_token > 0.0 and self._boost_cap > 0.0

        safe_query = redact_pii(query)
        logger.debug("Retrieving top_k=%d min_score=%s query=%s", k, threshold, safe_query)

        t0 = time.perf_counter()
        query_vec = self._embedder.embed_query(query)
        t1 = time.perf_counter()
        fetch_k = max(k, k * 2) if use_boost else k
        raw_hits = self._vector_store.search(
            query_vector=query_vec,
            top_k=fetch_k,
            min_score=None if use_boost else threshold,
        )
        if use_boost and raw_hits:
            boosted: list[SearchHit] = []
            for hit in raw_hits:
                bonus = compute_lexical_boost(
                    safe_query,
                    hit.title,
                    hit.section,
                    per_token=self._boost_per_token,
                    cap=self._boost_cap,
                )
                new_score = min(1.0, hit.score + bonus)
                if threshold is not None and new_score < threshold:
                    continue
                boosted.append(replace(hit, score=new_score))
            boosted.sort(key=lambda h: h.score, reverse=True)
            hits = boosted[:k]
        else:
            hits = raw_hits[:k]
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
