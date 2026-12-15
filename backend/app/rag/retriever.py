"""RAG retriever: embeds queries and searches Qdrant vector store with PII-safe logging."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.latency import get_latency_tracker
from app.llm.base import EmbeddingProvider
from app.models import UploadedDocument
from app.rag.vector_store import SearchHit, VectorStore, VectorStoreLockError
from app.security import redact_pii

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "no",
    "not", "of", "on", "or", "pls", "please", "the", "this", "to", "u",
    "was", "what", "whats", "when", "where", "wheres", "which", "who",
    "why", "will", "with", "you", "your",
})


_COMPOUND_SPLITS: dict[str, tuple[str, ...]] = {
    "powerbank": ("power", "bank"),
    "wifi": ("wi", "fi"),
    "pricematch": ("price", "match"),
    "smartwatch": ("smart", "watch"),
    "earbuds": ("ear", "buds"),
}

# Small corpus-derived alias groups (each phrase/token maps to a single canonical concept)
_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("emi", "installment", "installments"),
    ("refund", "refunds", "money back", "moneyback"),
    ("tracking", "track"),
)

_TOKEN_TO_ALIAS_GRP: dict[str, int] = {
    term: idx
    for idx, group in enumerate(_ALIAS_GROUPS)
    for term in group
    if " " not in term
}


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


def _raw_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]


def _tokenize(text: str) -> set[str]:
    return {_stem_token(w) for w in _raw_words(text) if w not in _STOP_WORDS}


def _levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _fuzzy_token_match(a: str, b: str) -> bool:
    """Return True if a and b match within edit distance 1 (>=5 chars) or 2 (>=8 chars)."""
    min_len = min(len(a), len(b))
    if min_len < 5:
        return False
    max_dist = 2 if min_len >= 8 else 1
    if abs(len(a) - len(b)) > max_dist:
        return False
    return _levenshtein(a, b) <= max_dist


def _expand_tokens(text: str) -> tuple[list[str], set[str]]:
    """Extract filtered raw tokens and compound-expanded raw tokens (merged pairs + known splits)."""
    words = _raw_words(text)
    filtered = [w for w in words if w not in _STOP_WORDS]
    expanded: set[str] = set(filtered)
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if w1 not in _STOP_WORDS and w2 not in _STOP_WORDS:
            expanded.add(w1 + w2)
    for w in list(expanded):
        if w in _COMPOUND_SPLITS:
            expanded.update(_COMPOUND_SPLITS[w])
    return filtered, expanded


def _matches_heading(token: str, h_raw: set[str], h_stems: set[str]) -> bool:
    stem = _stem_token(token)
    if stem in h_stems or token in h_raw:
        return True
    if token in _COMPOUND_SPLITS:
        parts = _COMPOUND_SPLITS[token]
        if all(_stem_token(p) in h_stems or p in h_raw for p in parts):
            return True
    for ht in h_raw:
        if _fuzzy_token_match(token, ht):
            return True
    return False


def _text_matches_alias_group(norm_text: str, tokens: set[str], group: tuple[str, ...], *, allow_fuzzy: bool) -> bool:
    for term in group:
        if " " in term:
            if f" {term} " in f" {norm_text} ":
                return True
        else:
            if term in tokens:
                return True
            if allow_fuzzy and len(term) >= 5:
                for tok in tokens:
                    if _fuzzy_token_match(tok, term):
                        return True
    return False


def compute_lexical_boost(
    query: str,
    title: str,
    section: str,
    *,
    per_token: float = 0.03,
    cap: float = 0.06,
) -> float:
    """Compute a capped score bonus with compound, fuzzy, and alias tolerance against title/section."""
    if per_token <= 0.0 or cap <= 0.0:
        return 0.0
    q_filtered, q_expanded = _expand_tokens(query)
    if not q_filtered:
        return 0.0
    heading_text = f"{title} {section}"
    h_filtered, h_expanded = _expand_tokens(heading_text)
    h_stems = {_stem_token(w) for w in h_expanded}

    matched_keys: set[str] = set()

    # 1. Direct, compound-merged, compound-split, and fuzzy token matches
    q_candidates: set[str] = set(q_filtered)
    for i in range(len(q_filtered) - 1):
        q_candidates.add(q_filtered[i] + q_filtered[i + 1])

    for qt in q_candidates:
        if _matches_heading(qt, h_expanded, h_stems):
            grp = _TOKEN_TO_ALIAS_GRP.get(qt) or _TOKEN_TO_ALIAS_GRP.get(_stem_token(qt))
            if grp is not None:
                matched_keys.add(f"alias:{grp}")
            else:
                matched_keys.add(f"tok:{_stem_token(qt)}")

    # 2. Corpus-derived alias group matches (e.g. emi <-> installments, refund <-> money back, tracking <-> track)
    q_norm = " ".join(_raw_words(query))
    h_norm = " ".join(_raw_words(heading_text))
    h_raw_set = set(h_filtered) | h_expanded
    for grp_idx, group in enumerate(_ALIAS_GROUPS):
        key = f"alias:{grp_idx}"
        if key in matched_keys:
            continue
        if _text_matches_alias_group(q_norm, q_expanded, group, allow_fuzzy=True) and _text_matches_alias_group(
            h_norm, h_raw_set, group, allow_fuzzy=False
        ):
            matched_keys.add(key)

    return min(cap, len(matched_keys) * per_token)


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
        default_top_k: int = 6,
        default_min_score: float | None = None,
        lexical_boost_per_token: float = 0.0,
        lexical_boost_cap: float = 0.0,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._default_top_k = max(1, default_top_k)
        self._default_min_score = default_min_score
        self._boost_per_token = max(0.0, lexical_boost_per_token)
        self._boost_cap = max(0.0, lexical_boost_cap)
        self._session_factory = session_factory

    def _filter_unapproved_uploads(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Verify uploaded documents are approved in DB; exclude them if unapproved or check fails."""
        if not hits:
            return hits
        if self._session_factory is None:
            return [h for h in hits if not h.doc_id.startswith("upl_")]

        doc_ids = {h.doc_id for h in hits}
        try:
            with self._session_factory() as db:
                rows = db.execute(
                    select(UploadedDocument.id, UploadedDocument.status).where(
                        UploadedDocument.id.in_(doc_ids)
                    )
                ).all()
            status_by_id = {str(row[0]): str(row[1]) for row in rows}
        except Exception as exc:
            logger.warning(
                "Uploaded document status check failed (%s); excluding uploaded hits",
                type(exc).__name__,
            )
            return [h for h in hits if not h.doc_id.startswith("upl_")]

        filtered: list[SearchHit] = []
        for hit in hits:
            if hit.doc_id in status_by_id:
                if status_by_id[hit.doc_id] == "approved":
                    filtered.append(hit)
            elif hit.doc_id.startswith("upl_"):
                continue
            else:
                filtered.append(hit)
        return filtered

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

        tracker = get_latency_tracker()
        t0 = time.perf_counter()
        try:
            query_vec = self._embedder.embed_query(query)
        except Exception:
            embed_ms = (time.perf_counter() - t0) * 1000.0
            if tracker is not None:
                tracker.record_stage(
                    stage="embedding",
                    duration_ms=embed_ms,
                    status="failure",
                    error_category="embedding_error",
                )
            raise
        t1 = time.perf_counter()
        embed_ms = (t1 - t0) * 1000.0
        if tracker is not None:
            tracker.record_stage(
                stage="embedding",
                duration_ms=embed_ms,
                status="success",
            )

        try:
            fetch_k = max(k, k * 2) if use_boost else k
            raw_hits = self._vector_store.search(
                query_vector=query_vec,
                top_k=fetch_k,
                min_score=None if use_boost else threshold,
            )
            raw_hits = self._filter_unapproved_uploads(raw_hits)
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
        except VectorStoreLockError:
            search_ms = (time.perf_counter() - t1) * 1000.0
            if tracker is not None:
                tracker.record_stage(
                    stage="retrieval",
                    duration_ms=search_ms,
                    status="failure",
                    error_category="vector_store_locked",
                )
            raise
        except Exception:
            search_ms = (time.perf_counter() - t1) * 1000.0
            if tracker is not None:
                tracker.record_stage(
                    stage="retrieval",
                    duration_ms=search_ms,
                    status="failure",
                    error_category="retrieval_error",
                )
            raise
        t2 = time.perf_counter()
        search_ms = (t2 - t1) * 1000.0
        if tracker is not None:
            tracker.record_stage(
                stage="retrieval",
                duration_ms=search_ms,
                status="success",
            )

        return RetrievalOutcome(
            hits=hits,
            embed_latency_ms=embed_ms,
            search_latency_ms=search_ms,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        return self.retrieve_with_timings(query=query, top_k=top_k, min_score=min_score).hits
