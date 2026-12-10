"""Abstract LLM provider interface and shared stream/error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    id: str | None
    name: str
    args: dict[str, Any]
    raw_part: Any = None


@dataclass(frozen=True, slots=True)
class ToolCallResult:
    call_id: str | None
    name: str
    response: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    tool_results: tuple[ToolCallResult, ...] = ()


@dataclass(frozen=True, slots=True)
class UsageInfo:
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class StreamChunk:
    delta: str = ""
    usage: UsageInfo | None = None
    done: bool = False
    tool_calls: tuple[ToolCallRequest, ...] = ()


class LLMError(Exception):
    """Base error for LLM provider failures."""


class LLMAuthError(LLMError):
    """Raised when provider rejects API credentials (401/403/suspended/invalid). Never retried."""

    code = "auth_failed"


class LLMRateLimitError(LLMError):
    """Raised when provider returns 429 / quota exhausted after retries."""


class LLMSafetyBlockedError(LLMError):
    """Raised when provider blocks response for safety or returns empty output."""

    def __init__(self, reason: str = "safety_or_empty") -> None:
        self.reason = reason
        super().__init__(f"Response blocked or empty: {reason}")


class LLMTimeoutOrNetworkError(LLMError):
    """Raised on provider timeout or network failure."""


class LLMProvider(ABC):
    """Abstract base class for chat streaming LLM providers."""

    @abstractmethod
    def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream response chunks and final usage info."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    vectors: list[list[float]]
    vector_size: int
    normalized: bool
    api_calls: int


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured embedding model identifier."""
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        """Embed a list of document chunks using document task type."""
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query using query task type."""
        raise NotImplementedError
