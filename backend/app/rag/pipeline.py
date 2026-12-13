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
    from sqlalchemy.orm import Session, sessionmaker

    from app.traffic import AsyncSlidingWindowLimiter

logger = logging.getLogger(__name__)

_CITATION_BLOCK_RE = re.compile(
    r"\[(\s*S\d+(?:\s*(?:[,;]|[-–—])\s*S?\d+)*\s*)\]"
)
_CITATION_PART_RE = re.compile(r"^\s*S?(\d+)\s*(?:([-–—])\s*S?(\d+)\s*)?$")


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
    """Format retrieved chunks into <retrieved_context> XML-like blocks and deduplicated SourceRef list."""
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for hit in hits:
        key = (hit.doc_id, hit.title, hit.section)
        grouped.setdefault(key, []).append(escape_context_text(hit.text))

    sources: list[SourceRef] = []
    blocks: list[str] = ["<retrieved_context>"]
    for idx, ((doc_id, title, section), bodies) in enumerate(grouped.items(), start=1):
        sources.append(
            SourceRef(
                n=idx,
                doc_id=doc_id,
                title=title,
                section=section,
            )
        )
        safe_title = _escape_attr(title)
        safe_section = _escape_attr(section)
        blocks.append(f'<source id="S{idx}" title="{safe_title}" section="{safe_section}">')
        blocks.append("\n\n".join(bodies))
        blocks.append("</source>")
    blocks.append("</retrieved_context>")
    return "\n".join(blocks), sources


def extract_citation_numbers(reply_text: str, *, max_range_end: int = 100) -> list[int]:
    """Parse single, adjacent, grouped, and ranged [S#] citation numbers in first-seen order."""
    if not reply_text:
        return []
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_BLOCK_RE.finditer(reply_text):
        inner = match.group(1)
        for raw_part in re.split(r"[,;]", inner):
            part = raw_part.strip()
            if not part:
                continue
            pm = _CITATION_PART_RE.match(part)
            if not pm:
                continue
            start = int(pm.group(1))
            if pm.group(2) is not None and pm.group(3) is not None:
                end = min(int(pm.group(3)), max_range_end)
                if start <= end:
                    for num in range(start, end + 1):
                        if num not in seen:
                            seen.add(num)
                            ordered.append(num)
            else:
                if start not in seen:
                    seen.add(start)
                    ordered.append(start)
    return ordered


def strip_citation_markers(text: str) -> str:
    """Remove all single, grouped, and ranged [S#] citation blocks from text."""
    if not text:
        return ""
    return _CITATION_BLOCK_RE.sub(" ", text)


def validate_citations(reply_text: str, sources: list[SourceRef]) -> list[int]:
    """Extract valid [S#] citation numbers (single, grouped, ranged) matching retrieved sources."""
    if not sources or not reply_text:
        return []
    valid_nums = {s.n for s in sources}
    max_valid = max(valid_nums)
    return [n for n in extract_citation_numbers(reply_text, max_range_end=max_valid) if n in valid_nums]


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
        prompt_mode: Literal["two_mode", "unified"] = "two_mode",
        unified_system_prompt: str | None = None,
        noise_floor_score: float = 0.5696,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        if prompt_mode not in ("two_mode", "unified"):
            raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")
        self._embedder = embedder
        self._vector_store = vector_store
        self._context_prompt = context_system_prompt
        self._no_context_prompt = no_context_system_prompt
        self._prompt_mode: Literal["two_mode", "unified"] = prompt_mode
        self._unified_prompt = (
            unified_system_prompt if unified_system_prompt is not None else context_system_prompt
        )
        self._top_k = max(1, top_k)
        self._floor_score = floor_score
        self._noise_floor_score = noise_floor_score
        self._retriever = (
            Retriever(
                embedder=embedder,
                vector_store=vector_store,
                default_top_k=self._top_k,
                default_min_score=None,
                lexical_boost_per_token=lexical_boost_per_token,
                lexical_boost_cap=lexical_boost_cap,
                session_factory=session_factory,
            )
            if embedder is not None and vector_store is not None
            else None
        )

    @property
    def embedder(self) -> EmbeddingProvider | None:
        return self._embedder

    @property
    def vector_store(self) -> VectorStore | None:
        return self._vector_store

    @property
    def prompt_mode(self) -> Literal["two_mode", "unified"]:
        return self._prompt_mode

    @property
    def can_retrieve(self) -> bool:
        """Return True when both embedder and vector store are available."""
        return self._retriever is not None

    def _no_context_prompts(self) -> tuple[str, str]:
        if self._prompt_mode == "unified":
            base = self._unified_prompt.rstrip()
            return f"{base}\n\n<retrieved_context>\nNO_RELEVANT_DOCUMENTS\n</retrieved_context>", self._unified_prompt
        return self._no_context_prompt, self._no_context_prompt

    def no_context_result(self, fallback_reason: str | None = None) -> PipelineResult:
        """Return a standard no-context PipelineResult with zero embedding calls."""
        sys_prompt, guard_prompt = self._no_context_prompts()
        return PipelineResult(
            mode="no_context",
            top_score=None,
            sources=[],
            system_prompt=sys_prompt,
            guard_system_prompt=guard_prompt,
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
        no_ctx_prompt, no_ctx_guard = self._no_context_prompts()
        if self._retriever is None:
            logger.warning("RAG unavailable (embedder or vector_store missing); using no_context mode")
            return self.no_context_result(fallback_reason="rag_unavailable")

        try:
            outcome = self._retriever.retrieve_with_timings(clean_query, top_k=self._top_k)
        except VectorStoreLockError as exc:
            logger.warning("Vector store locked; falling back to no_context mode: %s", exc)
            return PipelineResult(
                mode="no_context",
                top_score=None,
                sources=[],
                system_prompt=no_ctx_prompt,
                guard_system_prompt=no_ctx_guard,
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
            return self.no_context_result(fallback_reason="retrieval_error")

        hits = outcome.hits
        top_score = hits[0].score if hits else 0.0
        threshold = self._noise_floor_score if self._prompt_mode == "unified" else self._floor_score
        if hits and top_score >= threshold:
            context_block, sources = format_retrieved_context(hits)
            base_prompt = self._unified_prompt if self._prompt_mode == "unified" else self._context_prompt
            full_prompt = f"{base_prompt.rstrip()}\n\n{context_block}"
            logger.info(
                "RAG decision: prompt_mode=%s mode=context top_score=%.4f doc_ids=%s embed_ms=%.1f search_ms=%.1f",
                self._prompt_mode,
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
                guard_system_prompt=base_prompt,
                context_block=context_block,
                embed_ms=outcome.embed_latency_ms,
                search_ms=outcome.search_latency_ms,
                embed_calls=1,
                retrieval_chunks=len(hits),
                fallback_reason=None,
            )

        logger.info(
            "RAG decision: prompt_mode=%s mode=no_context top_score=%.4f doc_ids=%s embed_ms=%.1f search_ms=%.1f",
            self._prompt_mode,
            top_score,
            [h.doc_id for h in hits],
            outcome.embed_latency_ms,
            outcome.search_latency_ms,
        )
        return PipelineResult(
            mode="no_context",
            top_score=top_score,
            sources=[],
            system_prompt=no_ctx_prompt,
            guard_system_prompt=no_ctx_guard,
            context_block=None,
            embed_ms=outcome.embed_latency_ms,
            search_ms=outcome.search_latency_ms,
            embed_calls=1,
            retrieval_chunks=len(hits),
            fallback_reason=None,
        )
