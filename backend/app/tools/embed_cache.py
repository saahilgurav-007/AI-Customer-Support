"""Disk-backed query embedding cache for eval CLIs so each unique question is embedded once."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import BACKEND_DIR
from app.llm.base import EmbeddingBatchResult, EmbeddingProvider

DEFAULT_EMBED_CACHE_PATH = BACKEND_DIR.parent / "eval" / "results" / "embed_cache.json"


class CachedEmbeddingProvider(EmbeddingProvider):
    """Wraps an EmbeddingProvider and caches query vectors on disk by (model, dim, text)."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        cache_path: Path = DEFAULT_EMBED_CACHE_PATH,
        dim: int | None = None,
    ) -> None:
        self._inner = inner
        self._cache_path = cache_path
        self._dim = dim
        self._cache: dict[str, list[float]] = self._load()
        self.live_calls = 0
        self.cache_hits = 0

    def _load(self) -> dict[str, list[float]]:
        if not self._cache_path.exists():
            return {}
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): [float(x) for x in v] for k, v in raw.items() if isinstance(v, list)}
        except Exception:
            pass
        return {}

    def _save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    def _key(self, text: str) -> str:
        return f"{self._inner.model_name}:{self._dim}:{text}"

    def is_cached(self, text: str) -> bool:
        return self._key(text) in self._cache

    def count_uncached(self, texts: list[str]) -> int:
        seen: set[str] = set()
        uncached = 0
        for t in texts:
            k = self._key(t)
            if k not in self._cache and k not in seen:
                uncached += 1
                seen.add(k)
        return uncached

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        key = self._key(text)
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return list(cached)
        vec = self._inner.embed_query(text)
        self._cache[key] = list(vec)
        self._save()
        self.live_calls += 1
        return list(vec)
