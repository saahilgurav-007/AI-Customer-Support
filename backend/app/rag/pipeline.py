"""Two-mode RAG pipeline: retrieval, floor gating, context formatting, and citation validation."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.llm.base import EmbeddingProvider
from app.rag.retriever import Retriever
from app.rag.vector_store import SearchHit, VectorStore, VectorStoreLockError
from app.security import redact_pii

if TYPE_CHECKING:
    from app.traffic import AsyncSlidingWindowLimiter

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True, slots=True)
class SourceRef:
    n: int
    doc_id: str
    title: str
    section: str


@dataclass(frozen=True, slots=True)
class PipelineResult:
    mode: Literal["context", "no_context"]
    top_score: float | None
    sources: list[SourceRef]
    system_prompt: str
    guard_system_prompt: str
    context_block: str | None
    embed_ms: float
    search_ms: float
    embed_calls: int
    retrieval_chunks: int | None
    fallback_reason: str | None = None


def escape_context_text(text: str) -> str:
    """Neutralize angle brackets / tag lookalikes inside untrusted retrieved text."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _escape_attr(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def format_retrieved_context(hits: list[SearchHit]) -> tuple[str, list[SourceRef]]:
    """Format retrieved chunks into <retrieved_context> XML-like blocks and SourceRef list."""
    sources: list[SourceRef] = []
    blocks: list[str] = ["<retrieved_context>"]
    for idx, hit in enumerate(hits, start=1):
        sources.append(
            SourceRef(
                n=idx,
                doc_id=hit.doc_id,
                title=hit.title,
                section=hit.section,
            )
        )
        safe_title = _escape_attr(hit.title)
        safe_section = _escape_attr(hit.section)
        safe_body = escape_context_text(hit.text)
        blocks.append(f'<source id="S{idx}" title="{safe_title}" section="{safe_section}">')
        blocks.append(safe_body)
        blocks.append("</source>")
    blocks.append("</retrieved_context>")
    return "\n".join(blocks), sources


def validate_citations(reply_text: str, sources: list[SourceRef]) -> list[int]:
    """Extract valid [S#] citation numbers that map to retrieved sources, preserving first-seen order."""
    if not sources or not reply_text:
        return []
    valid_nums = {s.n for s in sources}
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_RE.finditer(reply_text):
        num = int(match.group(1))
        if num in valid_nums and num not in seen:
            seen.add(num)
            ordered.append(num)
    return ordered


class RagPipeline:
    """Coordinates retrieval, floor gating, prompt selection, and graceful fallback."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None,
        vector_store: VectorStore | None,
        context_system_prompt: str,
        no_context_system_prompt: str,
        top_k: int = 6,
        floor_score: float = 0.65,
        lexical_boost_per_token: float = 0.0,
        lexical_boost_cap: float = 0.0,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._context_prompt = context_system_prompt
        self._no_context_prompt = no_context_system_prompt
        self._top_k = max(1, top_k)
        self._floor_score = floor_score
        self._retriever = (
            Retriever(
                embedder=embedder,
                vector_store=vector_store,
                default_top_k=self._top_k,
                default_min_score=None,
                lexical_boost_per_token=lexical_boost_per_token,
                lexical_boost_cap=lexical_boost_cap,
            )
            if embedder is not None and vector_store is not None
            else None
        )

    @property
    def can_retrieve(self) -> bool:
        """Return True when both embedder and vector store are available."""
        return self._retriever is not None

    def no_context_result(self, fallback_reason: str | None = None) -> PipelineResult:
        """Return a standard no-context PipelineResult with zero embedding calls."""
        return PipelineResult(
            mode="no_context",
            top_score=None,
            sources=[],
            system_prompt=self._no_context_prompt,
            guard_system_prompt=self._no_context_prompt,
            context_block=None,
            embed_ms=0.0,
            search_ms=0.0,
            embed_calls=0,
            retrieval_chunks=None,
            fallback_reason=fallback_reason,
        )

    async def aprepare_context(
        self,
        query: str,
        *,
        embed_limiter: AsyncSlidingWindowLimiter | None = None,
    ) -> PipelineResult:
        """Async RAG preparation honoring embed_limiter with no-context fallback on wait exceeded."""
        if self._retriever is None:
            return self.prepare_context(query)
        if embed_limiter is not None:
            from app.traffic import LimiterWaitExceeded

            ticket = await embed_limiter.acquire_or_queue()
            if not ticket.allowed:
                logger.warning(
                    "Query embedding rate-limited (estimated wait %.1fs); falling back to no_context mode",
                    ticket.estimated_wait,
                )
                return self.no_context_result(fallback_reason="embed_rate_limited")
            if ticket.queued:
                try:
                    await embed_limiter.wait_for_ticket(ticket)
                except LimiterWaitExceeded:
                    logger.warning(
                        "Query embedding queue max wait exceeded; falling back to no_context mode"
                    )
                    return self.no_context_result(fallback_reason="embed_rate_limited")
        return await asyncio.to_thread(self.prepare_context, query)

    def prepare_context(self, query: str) -> PipelineResult:
        """Redact PII, retrieve chunks, select CONTEXT vs NO-CONTEXT mode with graceful fallback."""
        clean_query = redact_pii(query)
        if self._retriever is None:
            logger.warning("RAG unavailable (embedder or vector_store missing); using no_context mode")
            return PipelineResult(
                mode="no_context",
                top_score=None,
                sources=[],
                system_prompt=self._no_context_prompt,
                guard_system_prompt=self._no_context_prompt,
                context_block=None,
                embed_ms=0.0,
                search_ms=0.0,
                embed_calls=0,
                retrieval_chunks=None,
                fallback_reason="rag_unavailable",
            )

        try:
            outcome = self._retriever.retrieve_with_timings(clean_query, top_k=self._top_k)
        except VectorStoreLockError as exc:
            logger.warning("Vector store locked; falling back to no_context mode: %s", exc)
            return PipelineResult(
                mode="no_context",
                top_score=None,
                sources=[],
                system_prompt=self._no_context_prompt,
                guard_system_prompt=self._no_context_prompt,
                context_block=None,
                embed_ms=0.0,
                search_ms=0.0,
                embed_calls=1,
                retrieval_chunks=None,
                fallback_reason="vector_store_locked",
            )
        except Exception as exc:
            logger.warning(
                "Retrieval failed (%s); falling back to no_context mode",
                type(exc).__name__,
            )
            return PipelineResult(
                mode="no_context",
                top_score=None,
                sources=[],
                system_prompt=self._no_context_prompt,
                guard_system_prompt=self._no_context_prompt,
                context_block=None,
                embed_ms=0.0,
                search_ms=0.0,
                embed_calls=0,
                retrieval_chunks=None,
                fallback_reason="retrieval_error",
            )

        hits = outcome.hits
        top_score = hits[0].score if hits else 0.0
        if hits and top_score >= self._floor_score:
            context_block, sources = format_retrieved_context(hits)
            full_prompt = f"{self._context_prompt.rstrip()}\n\n{context_block}"
            logger.info(
                "RAG decision: mode=context top_score=%.4f doc_ids=%s embed_ms=%.1f search_ms=%.1f",
                top_score,
                [s.doc_id for s in sources],
                outcome.embed_latency_ms,
                outcome.search_latency_ms,
            )
            return PipelineResult(
                mode="context",
                top_score=top_score,
                sources=sources,
                system_prompt=full_prompt,
                guard_system_prompt=self._context_prompt,
                context_block=context_block,
                embed_ms=outcome.embed_latency_ms,
                search_ms=outcome.search_latency_ms,
                embed_calls=1,
                retrieval_chunks=len(hits),
                fallback_reason=None,
            )

        logger.info(
            "RAG decision: mode=no_context top_score=%.4f doc_ids=%s embed_ms=%.1f search_ms=%.1f",
            top_score,
            [h.doc_id for h in hits],
            outcome.embed_latency_ms,
            outcome.search_latency_ms,
        )
        return PipelineResult(
            mode="no_context",
            top_score=top_score,
            sources=[],
            system_prompt=self._no_context_prompt,
            guard_system_prompt=self._no_context_prompt,
            context_block=None,
            embed_ms=outcome.embed_latency_ms,
            search_ms=outcome.search_latency_ms,
            embed_calls=1,
            retrieval_chunks=len(hits),
            fallback_reason=None,
        )
