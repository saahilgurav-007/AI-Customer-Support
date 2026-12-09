"""Diagnostic CLI to probe RAG retrieval for a query without printing document text.

Usage:
    python -m app.tools.rag_probe "What's your return policy?"
"""

from __future__ import annotations

import argparse
import sys

from app.config import Settings
from app.llm.gemini import GeminiEmbeddingProvider
from app.logging_config import setup_logging
from app.rag.retriever import Retriever
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.security import redact_pii


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe RAG retrieval for a single query (no document text).")
    parser.add_argument("question", help="Customer question to probe.")
    args = parser.parse_args(argv)

    setup_logging()
    settings = Settings()
    clean_query = redact_pii(args.question)

    try:
        vector_store = LocalQdrantVectorStore(
            path=settings.QDRANT_PATH,
            collection_name=settings.QDRANT_COLLECTION,
        )
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        if vector_store.count() == 0:
            print("ERROR: Vector store index is empty. Run 'python -m app.rag.ingest' first.", file=sys.stderr)
            return 1

        embedder = GeminiEmbeddingProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_EMBED_MODEL,
            output_dimensionality=settings.GEMINI_EMBED_DIM,
        )
        retriever = Retriever(
            embedder=embedder,
            vector_store=vector_store,
            default_top_k=settings.RAG_TOP_K,
            default_min_score=None,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
        )
        outcome = retriever.retrieve_with_timings(clean_query, top_k=settings.RAG_TOP_K)
        hits = outcome.hits
        top_score = hits[0].score if hits else 0.0
        floor_passed = bool(hits and top_score >= settings.RAG_FLOOR_SCORE)
        mode = "context" if floor_passed else "no_context"

        print(f"mode={mode} top_score={top_score:.4f} floor={settings.RAG_FLOOR_SCORE:.4f} floor_passed={floor_passed}")
        print(f"embed_ms={outcome.embed_latency_ms:.1f} search_ms={outcome.search_latency_ms:.1f}")
        print("top_4:")
        for idx, hit in enumerate(hits[:4], start=1):
            print(
                f"  {idx}. doc_id={hit.doc_id} title={hit.title!r} "
                f"section={hit.section!r} score={hit.score:.4f}"
            )
    finally:
        vector_store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
