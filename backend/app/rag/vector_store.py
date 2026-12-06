"""Qdrant vector store abstraction (embedded local mode in Phase 2A)."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from portalocker.exceptions import LockException
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.rag.chunker import TextChunk


class VectorStoreLockError(Exception):
    """Raised when local Qdrant storage is locked by another process."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    score: float
    doc_id: str
    title: str
    section: str
    chunk_index: int
    text: str


class VectorStore(ABC):
    """Interface-style vector store so a remote Qdrant URL can replace local mode later."""

    @abstractmethod
    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        raise NotImplementedError

    @abstractmethod
    def upsert_chunks(self, chunks: list[TextChunk], vectors: list[list[float]], version: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


def _point_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"dmax::{doc_id}::{chunk_index}"))


def _is_lock_error(exc: Exception) -> bool:
    if isinstance(exc, (LockException, BlockingIOError)):
        return True
    msg = str(exc).lower()
    return "already accessed" in msg or "lock" in msg


class LocalQdrantVectorStore(VectorStore):
    """Embedded local Qdrant vector store backed by a filesystem folder."""

    def __init__(self, path: str | Path, collection_name: str = "dmax_corpus") -> None:
        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._collection = collection_name
        try:
            self._client = QdrantClient(path=str(self._path))
        except Exception as exc:
            if _is_lock_error(exc):
                raise VectorStoreLockError(
                    f"Qdrant local storage '{self._path}' is locked by another process. "
                    "Stop the backend before ingesting."
                ) from exc
            raise

    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        exists = self._client.collection_exists(self._collection)
        if recreate and exists:
            # Close LocalCollection's SQLite handle before delete_collection so Windows rmtree succeeds
            inner = getattr(self._client, "_client", None)
            cols = getattr(inner, "collections", None)
            if isinstance(cols, dict):
                col_obj = cols.get(self._collection)
                if col_obj is not None and hasattr(col_obj, "close"):
                    col_obj.close()
            self._client.delete_collection(self._collection)
            exists = False
        if not exists:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: list[TextChunk], vectors: list[list[float]], version: int) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return
        points = [
            qmodels.PointStruct(
                id=_point_id(chunk.doc_id, chunk.chunk_index),
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "chunk_index": chunk.chunk_index,
                    "version": version,
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def delete_by_doc_id(self, doc_id: str) -> None:
        if not self._client.collection_exists(self._collection):
            return
        self._client.delete(
            collection_name=self._collection,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="doc_id",
                            match=qmodels.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        if not self._client.collection_exists(self._collection):
            return []
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            score_threshold=min_score,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for pt in response.points:
            payload = pt.payload or {}
            hits.append(
                SearchHit(
                    score=float(pt.score),
                    doc_id=str(payload.get("doc_id", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                )
            )
        return hits

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        res = self._client.count(collection_name=self._collection, exact=True)
        return int(res.count)

    def close(self) -> None:
        self._client.close()
