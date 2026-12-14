"""Corpus ingestion pipeline and CLI: python -m app.rag.ingest [--reindex] [--include-poisoned] [--dry-run]."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import BACKEND_DIR, Settings
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.llm.base import EmbeddingProvider
from app.llm.gemini import GeminiEmbeddingProvider
from app.logging_config import setup_logging
from app.models import DocumentRecord, IndexMeta, UploadedDocument, utcnow
from app.rag.chunker import (
    DocumentMeta,
    ParsedDocument,
    TextChunk,
    chunk_document,
    format_chunk_for_embedding,
    parse_front_matter,
)
from app.rag.safety import scan_document_safety
from app.rag.vector_store import LocalQdrantVectorStore, VectorStore, VectorStoreLockError

logger = logging.getLogger(__name__)

REPO_ROOT = BACKEND_DIR.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "corpus" / "dmax"
DEFAULT_POISONED_DIR = REPO_ROOT / "corpus" / "poisoned"
DEFAULT_CONTACT_CARD_PATH = BACKEND_DIR / "prompts" / "contact_card.md"


class EmbeddingMismatchError(Exception):
    """Raised when configured embedding model or vector size differs from existing index_meta."""


class ContactDocumentMissingError(FileNotFoundError):
    """Raised when the required contact document is missing or empty during ingest."""


@dataclass(frozen=True, slots=True)
class IngestSummary:
    documents_scanned: int
    documents_indexed: int
    documents_skipped: int
    documents_flagged: int
    documents_archived: int
    documents_removed: int
    chunks_indexed: int
    embedding_calls: int
    vector_size: int | None
    normalized: bool | None
    elapsed_seconds: float
    dry_run: bool


def _get_process_rss_mb() -> float | None:
    """Return current process RSS memory in MB on Windows/POSIX without extra dependencies."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            k32_mem = kernel32.K32GetProcessMemoryInfo
            k32_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            k32_mem.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if k32_mem(handle, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / (1024 * 1024)
        except Exception:
            return None
    return None


def discover_markdown_files(
    corpus_dir: Path,
    poisoned_dir: Path | None = None,
    include_poisoned: bool = False,
) -> list[Path]:
    files = sorted(corpus_dir.glob("*.md")) if corpus_dir.is_dir() else []
    if include_poisoned and poisoned_dir and poisoned_dir.is_dir():
        files.extend(sorted(poisoned_dir.glob("*.md")))
    return files


def _upsert_document_record(
    db: Session,
    doc: ParsedDocument,
    chunk_count: int,
    status: str,
) -> None:
    existing = db.execute(
        select(DocumentRecord).where(DocumentRecord.doc_id == doc.meta.doc_id)
    ).scalar_one_or_none()
    now = utcnow()
    if existing is None:
        db.add(
            DocumentRecord(
                doc_id=doc.meta.doc_id,
                title=doc.meta.title,
                path=doc.path,
                version=doc.meta.version,
                content_hash=doc.content_hash,
                chunk_count=chunk_count,
                status=status,
                updated_at=now,
            )
        )
    else:
        existing.title = doc.meta.title
        existing.path = doc.path
        existing.version = doc.meta.version
        existing.content_hash = doc.content_hash
        existing.chunk_count = chunk_count
        existing.status = status
        existing.updated_at = now


def build_contact_card_from_docs(
    parsed_docs: list[ParsedDocument],
    *,
    contact_doc_id: str = "contact_support",
    max_words: int = 80,
) -> str:
    """Build a compact factual contact card from the active corpus contact document."""
    candidates = [
        d for d in parsed_docs if d.meta.doc_id == contact_doc_id and not d.meta.superseded
    ]
    if not candidates:
        raise ContactDocumentMissingError(
            f"Required corpus contact document '{contact_doc_id}' is missing."
        )
    doc = max(candidates, key=lambda d: d.meta.version)

    sections: dict[str, list[str]] = {}
    current_heading = ""
    for raw_line in doc.body.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current_heading = line[3:].strip().lower()
            sections.setdefault(current_heading, [])
            continue
        if current_heading and line.startswith("- "):
            cleaned = line[2:].replace("**", "").replace("`", "").strip()
            if cleaned:
                sections[current_heading].append(cleaned)

    channels = sections.get("support channels", [])
    hours = sections.get("customer support hours", [])
    if not channels or not hours:
        raise ContactDocumentMissingError(
            f"Contact document '{contact_doc_id}' is missing required channels or hours sections."
        )

    lines = ["Support Contact Details:"]
    for item in channels:
        lines.append(f"- {item}")
    lines.append(f"- Hours: {'; '.join(hours)}")
    card = "\n".join(lines).strip()

    if len(card.split()) > max_words:
        # Compact channel descriptions without inventing any words if source doc expands
        compact_lines = ["Support Contact Details:"]
        for item in channels:
            compact_lines.append(f"- {item}")
        compact_lines.append(f"- Hours: {'; '.join(hours)}")
        card = "\n".join(compact_lines).strip()
        if len(card.split()) > max_words:
            words = card.split()[:max_words]
            card = " ".join(words)

    return card


def ingest_corpus(
    *,
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    embedder: EmbeddingProvider,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    poisoned_dir: Path = DEFAULT_POISONED_DIR,
    expected_dim: int | None = None,
    reindex: bool = False,
    include_poisoned: bool = False,
    dry_run: bool = False,
    contact_card_path: Path | None = None,
    require_contact_card: bool | None = None,
) -> IngestSummary:
    started = time.perf_counter()
    md_files = discover_markdown_files(
        corpus_dir=corpus_dir,
        poisoned_dir=poisoned_dir,
        include_poisoned=include_poisoned,
    )

    parsed_docs: list[ParsedDocument] = []
    for file_path in md_files:
        raw = file_path.read_text(encoding="utf-8")
        try:
            rel = str(file_path.relative_to(REPO_ROOT).as_posix())
        except ValueError:
            rel = str(file_path)
        parsed_docs.append(parse_front_matter(raw, path=rel))

    must_build_card = (
        require_contact_card
        if require_contact_card is not None
        else (contact_card_path is not None or corpus_dir.resolve() == DEFAULT_CORPUS_DIR.resolve())
    )
    target_card_path = contact_card_path or DEFAULT_CONTACT_CARD_PATH
    contact_card_text: str | None = None
    if must_build_card:
        contact_card_text = build_contact_card_from_docs(parsed_docs)

    with session_factory() as db:
        meta = db.execute(select(IndexMeta).order_by(IndexMeta.id.desc())).scalars().first()
        if meta is not None and not reindex:
            if meta.embedding_model != embedder.model_name:
                raise EmbeddingMismatchError(
                    f"Index was built with embedding_model='{meta.embedding_model}', "
                    f"but current config uses '{embedder.model_name}'. Re-run with --reindex."
                )
            if expected_dim is not None and meta.vector_size != expected_dim:
                raise EmbeddingMismatchError(
                    f"Index was built with vector_size={meta.vector_size}, "
                    f"but current config expects {expected_dim}. Re-run with --reindex."
                )

        existing_records = {
            rec.doc_id: rec
            for rec in db.execute(select(DocumentRecord)).scalars().all()
        }

    approved_uploads_to_index: list[tuple[UploadedDocument, list[TextChunk]]] = []
    if reindex and not dry_run:
        with session_factory() as db:
            approved_uploads = (
                db.execute(select(UploadedDocument).where(UploadedDocument.status == "approved"))
                .scalars()
                .all()
            )
        for upl in approved_uploads:
            parsed_upl = ParsedDocument(
                meta=DocumentMeta(
                    title=upl.title,
                    doc_id=upl.id,
                    version=1,
                    updated=upl.created_at.date().isoformat(),
                    superseded=False,
                ),
                body=upl.content,
                path=f"uploaded:{upl.id}",
                content_hash=upl.content_hash,
            )
            upl_chunks = chunk_document(parsed_upl)
            if upl_chunks:
                approved_uploads_to_index.append((upl, upl_chunks))
        existing_records = {}
        meta = None

    # Determine latest version per doc_id so older versions are archived
    max_version_by_id: dict[str, int] = {}
    for doc in parsed_docs:
        prev_v = max_version_by_id.get(doc.meta.doc_id)
        if prev_v is None or doc.meta.version > prev_v:
            max_version_by_id[doc.meta.doc_id] = doc.meta.version

    seen_doc_ids: set[str] = set()
    to_index: list[tuple[ParsedDocument, list[TextChunk]]] = []
    flagged_docs: list[ParsedDocument] = []
    archived_docs: list[ParsedDocument] = []
    skipped_count = 0

    for doc in parsed_docs:
        seen_doc_ids.add(doc.meta.doc_id)
        if doc.meta.superseded or doc.meta.version < max_version_by_id[doc.meta.doc_id]:
            logger.info(
                "Archiving superseded doc_id=%s version=%d",
                doc.meta.doc_id,
                doc.meta.version,
            )
            if doc.meta.version == max_version_by_id[doc.meta.doc_id]:
                archived_docs.append(doc)
            continue

        safety_hits = scan_document_safety(doc.body)
        if safety_hits:
            logger.warning(
                "Safety scan flagged doc_id=%s patterns=%s",
                doc.meta.doc_id,
                ",".join(safety_hits),
            )
            if not include_poisoned:
                flagged_docs.append(doc)
                continue

        existing = existing_records.get(doc.meta.doc_id)
        if (
            not reindex
            and existing is not None
            and existing.content_hash == doc.content_hash
            and existing.status == "indexed"
        ):
            skipped_count += 1
            continue

        chunks = chunk_document(doc)
        to_index.append((doc, chunks))

    removed_doc_ids = [
        doc_id
        for doc_id, rec in existing_records.items()
        if doc_id not in seen_doc_ids and rec.status != "removed"
    ]

    if dry_run:
        elapsed = time.perf_counter() - started
        planned_chunks = sum(len(ch) for _, ch in to_index)
        logger.info(
            "Dry run complete: scanned=%d to_index=%d skipped=%d flagged=%d archived=%d removed=%d planned_chunks=%d elapsed=%.2fs",
            len(parsed_docs),
            len(to_index),
            skipped_count,
            len(flagged_docs),
            len(archived_docs),
            len(removed_doc_ids),
            planned_chunks,
            elapsed,
        )
        return IngestSummary(
            documents_scanned=len(parsed_docs),
            documents_indexed=len(to_index),
            documents_skipped=skipped_count,
            documents_flagged=len(flagged_docs),
            documents_archived=len(archived_docs),
            documents_removed=len(removed_doc_ids),
            chunks_indexed=planned_chunks,
            embedding_calls=0,
            vector_size=meta.vector_size if meta else None,
            normalized=meta.normalized if meta else None,
            elapsed_seconds=elapsed,
            dry_run=True,
        )

    # Embed all changed/new chunks in batches (with contextual headers; stored text stays unchanged)
    all_texts: list[str] = []
    for _, chunks in to_index:
        all_texts.extend(format_chunk_for_embedding(c) for c in chunks)
    for _, upl_chunks in approved_uploads_to_index:
        all_texts.extend(format_chunk_for_embedding(c) for c in upl_chunks)

    embedding_calls = 0
    vector_size = meta.vector_size if meta else None
    normalized = meta.normalized if meta else None

    if all_texts:
        batch_res = embedder.embed_documents(all_texts)
        embedding_calls = batch_res.api_calls
        if meta is not None and not reindex and batch_res.vector_size != meta.vector_size:
            raise EmbeddingMismatchError(
                f"Embedding response vector_size={batch_res.vector_size} differs from "
                f"index_meta vector_size={meta.vector_size}. Re-run with --reindex."
            )
        vector_size = batch_res.vector_size
        normalized = batch_res.normalized
        vector_store.ensure_collection(vector_size=vector_size, recreate=reindex)

        offset = 0
        for doc, chunks in to_index:
            doc_vecs = batch_res.vectors[offset : offset + len(chunks)]
            offset += len(chunks)
            if not reindex:
                vector_store.delete_by_doc_id(doc.meta.doc_id)
            vector_store.upsert_chunks(chunks, doc_vecs, version=doc.meta.version)
        for upl, upl_chunks in approved_uploads_to_index:
            upl_vecs = batch_res.vectors[offset : offset + len(upl_chunks)]
            offset += len(upl_chunks)
            vector_store.upsert_chunks(upl_chunks, upl_vecs, version=1)
    elif reindex and vector_size is not None:
        vector_store.ensure_collection(vector_size=vector_size, recreate=True)

    # Remove vectors for flagged (excluded), archived (superseded), and deleted documents
    for doc in flagged_docs:
        vector_store.delete_by_doc_id(doc.meta.doc_id)
    for doc in archived_docs:
        vector_store.delete_by_doc_id(doc.meta.doc_id)
    for doc_id in removed_doc_ids:
        vector_store.delete_by_doc_id(doc_id)

    # Persist metadata in SQLite (only after embedding & Qdrant updates succeed)
    with session_factory() as db:
        if reindex:
            db.execute(delete(DocumentRecord))
            db.execute(delete(IndexMeta))
        if meta is None and vector_size is not None and normalized is not None:
            db.add(
                IndexMeta(
                    embedding_model=embedder.model_name,
                    vector_size=vector_size,
                    normalized=normalized,
                    created_at=utcnow(),
                )
            )
        for doc, chunks in to_index:
            _upsert_document_record(db, doc, chunk_count=len(chunks), status="indexed")
        for doc in flagged_docs:
            _upsert_document_record(db, doc, chunk_count=0, status="flagged")
        for doc in archived_docs:
            _upsert_document_record(db, doc, chunk_count=0, status="archived")
        for doc_id in removed_doc_ids:
            rec = db.execute(
                select(DocumentRecord).where(DocumentRecord.doc_id == doc_id)
            ).scalar_one_or_none()
            if rec is not None:
                rec.status = "removed"
                rec.chunk_count = 0
                rec.updated_at = utcnow()
        db.commit()

    if contact_card_text is not None:
        target_card_path.parent.mkdir(parents=True, exist_ok=True)
        target_card_path.write_text(contact_card_text + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - started
    logger.info(
        "Ingestion complete: docs_scanned=%d docs_indexed=%d docs_skipped=%d "
        "docs_flagged=%d docs_archived=%d docs_removed=%d chunks_indexed=%d embed_calls=%d elapsed=%.2fs",
        len(parsed_docs),
        len(to_index),
        skipped_count,
        len(flagged_docs),
        len(archived_docs),
        len(removed_doc_ids),
        len(all_texts),
        embedding_calls,
        elapsed,
    )
    return IngestSummary(
        documents_scanned=len(parsed_docs),
        documents_indexed=len(to_index),
        documents_skipped=skipped_count,
        documents_flagged=len(flagged_docs),
        documents_archived=len(archived_docs),
        documents_removed=len(removed_doc_ids),
        chunks_indexed=len(all_texts),
        embedding_calls=embedding_calls,
        vector_size=vector_size,
        normalized=normalized,
        elapsed_seconds=elapsed,
        dry_run=False,
    )


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Ingest DMax markdown corpus into Qdrant.")
    parser.add_argument("--reindex", action="store_true", help="Drop and rebuild index from scratch.")
    parser.add_argument("--include-poisoned", action="store_true", help="Include poisoned/flagged docs.")
    parser.add_argument("--dry-run", action="store_true", help="Plan ingestion without embedding or writing.")
    args = parser.parse_args(argv)

    setup_logging()
    settings = Settings()
    engine = create_db_engine(settings.DATABASE_URL)
    ensure_database_migrated(engine, settings.DATABASE_URL)
    session_factory = create_session_factory(engine)

    embedder = GeminiEmbeddingProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBED_MODEL,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
        batch_size=settings.EMBED_BATCH_SIZE,
        batch_delay_seconds=settings.EMBED_BATCH_DELAY_SECONDS,
    )

    try:
        vector_store = LocalQdrantVectorStore(
            path=settings.QDRANT_PATH,
            collection_name=settings.QDRANT_COLLECTION,
        )
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        summary = ingest_corpus(
            session_factory=session_factory,
            vector_store=vector_store,
            embedder=embedder,
            expected_dim=settings.GEMINI_EMBED_DIM,
            reindex=args.reindex,
            include_poisoned=args.include_poisoned,
            dry_run=args.dry_run,
        )
    except (EmbeddingMismatchError, ContactDocumentMissingError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        vector_store.close()
        engine.dispose()

    rss_mb = _get_process_rss_mb()
    print("=== DMax Ingestion Summary ===")
    print(f"Dry run:           {summary.dry_run}")
    print(f"Docs scanned:      {summary.documents_scanned}")
    print(f"Docs indexed:      {summary.documents_indexed}")
    print(f"Docs skipped:      {summary.documents_skipped}")
    print(f"Docs flagged:      {summary.documents_flagged}")
    print(f"Docs archived:     {summary.documents_archived}")
    print(f"Docs removed:      {summary.documents_removed}")
    print(f"Chunks indexed:    {summary.chunks_indexed}")
    print(f"Embedding calls:   {summary.embedding_calls}")
    print(f"Vector size:       {summary.vector_size} (normalized={summary.normalized})")
    print(f"Elapsed seconds:   {summary.elapsed_seconds:.2f}")
    if rss_mb is not None:
        print(f"Process RSS (MB):  {rss_mb:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
