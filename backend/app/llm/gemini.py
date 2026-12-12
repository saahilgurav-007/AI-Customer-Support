"""Gemini LLMProvider implementation. No other module may import google-genai."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator

from google import genai
from google.genai import errors, types

from app.llm.base import (
    ChatMessage,
    EmbeddingBatchResult,
    EmbeddingProvider,
    LLMAuthError,
    LLMProvider,
    LLMRateLimitError,
    LLMSafetyBlockedError,
    LLMTimeoutOrNetworkError,
    StreamChunk,
    ToolCallRequest,
    ToolSpec,
    UsageInfo,
)
from app.security import register_secret, sanitize_error_text

logger = logging.getLogger(__name__)

_BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
}


_AUTH_ERROR_PHRASES = (
    "401",
    "403",
    "suspended",
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "invalid_api_key",
    "invalid credentials",
    "permission_denied",
    "unauthenticated",
    "unauthorized",
)


def is_auth_error(exc: Exception) -> bool:
    """Return True if exc indicates invalid, revoked, or suspended API credentials."""
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code in (401, 403):
        return True
    msg = str(exc).lower()
    return any(phrase in msg for phrase in _AUTH_ERROR_PHRASES)


def is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        if code == 429:
            return True
        msg = str(exc).upper()
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg:
            return True
    return False


class GeminiProvider(LLMProvider):
    """Google Gemini streaming provider using google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int = 3,
        base_backoff: float = 1.0,
        timeout_seconds: float = 30.0,
        stall_timeout_seconds: float = 30.0,
        total_timeout_seconds: float = 90.0,
    ) -> None:
        register_secret(api_key)
        self._api_key = api_key
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._timeout_seconds = timeout_seconds
        self._stall_timeout_seconds = max(0.001, float(stall_timeout_seconds))
        self._total_timeout_seconds = max(0.001, float(total_timeout_seconds))

    async def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        contents: list[types.Content] = []
        for msg in messages:
            if msg.role == "tool":
                resp_parts = [
                    types.Part.from_function_response(
                        name=tr.name,
                        response=tr.response,
                        id=tr.call_id,
                    )
                    for tr in msg.tool_results
                ]
                if resp_parts:
                    contents.append(types.Content(role="user", parts=resp_parts))
                continue

            if msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    if isinstance(tc.raw_part, types.Part):
                        parts.append(tc.raw_part)
                    else:
                        parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
                if not parts:
                    parts.append(types.Part.from_text(text=""))
                contents.append(types.Content(role="model", parts=parts))
                continue

            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )

        if tools:
            decls = [
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=t.parameters_json_schema,
                )
                for t in tools
            ]
            config = types.GenerateContentConfig(
                system_instruction=system,
                tools=[types.Tool(function_declarations=decls)],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
        else:
            config = types.GenerateContentConfig(
                system_instruction=system,
            )

        attempt = 0
        while True:
            try:
                stream = await asyncio.wait_for(
                    self._client.aio.models.generate_content_stream(
                        model=self._model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self._timeout_seconds,
                )
                break
            except Exception as exc:
                if is_auth_error(exc):
                    raise LLMAuthError(
                        "The AI service rejected the API key. Check backend/.env."
                    ) from None
                if is_rate_limit_error(exc):
                    if attempt < self._max_retries:
                        delay = self._base_backoff * (2**attempt)
                        attempt += 1
                        logger.warning(
                            "Gemini 429/quota on attempt %d/%d, retrying in %.1fs",
                            attempt,
                            self._max_retries,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise LLMRateLimitError(
                        sanitize_error_text("Gemini rate limit / quota exceeded", (self._api_key,))
                    ) from None
                if isinstance(exc, (asyncio.TimeoutError, TimeoutError, OSError, ConnectionError)):
                    raise LLMTimeoutOrNetworkError(
                        sanitize_error_text(
                            f"Gemini request timed out or network failed: {exc}",
                            (self._api_key,),
                        )
                    ) from None
                if isinstance(exc, errors.APIError):
                    raise LLMTimeoutOrNetworkError(
                        sanitize_error_text(
                            f"Gemini API error: {getattr(exc, 'code', 'unknown')}",
                            (self._api_key,),
                        )
                    ) from None
                raise LLMTimeoutOrNetworkError(
                    sanitize_error_text(f"Unexpected Gemini client failure: {exc}", (self._api_key,))
                ) from None

        emitted_text = False
        last_usage: UsageInfo | None = None
        blocked_reason: str | None = None
        collected_tool_calls: list[ToolCallRequest] = []
        stream_start = time.monotonic()
        stream_iter = stream.__aiter__()

        try:
            while True:
                elapsed = time.monotonic() - stream_start
                remaining_total = self._total_timeout_seconds - elapsed
                if remaining_total <= 0:
                    raise TimeoutError(
                        f"Gemini stream exceeded total timeout ({self._total_timeout_seconds:g}s)"
                    )
                wait_timeout = min(self._stall_timeout_seconds, remaining_total)
                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=wait_timeout)
                except StopAsyncIteration:
                    break
                except (asyncio.TimeoutError, TimeoutError):
                    now_elapsed = time.monotonic() - stream_start
                    if now_elapsed >= self._total_timeout_seconds or remaining_total <= self._stall_timeout_seconds:
                        raise TimeoutError(
                            f"Gemini stream exceeded total timeout ({self._total_timeout_seconds:g}s)"
                        ) from None
                    raise TimeoutError(
                        f"Gemini stream stalled (no chunk for {self._stall_timeout_seconds:g}s)"
                    ) from None

                usage_meta = getattr(chunk, "usage_metadata", None)
                if usage_meta is not None:
                    in_tok = getattr(usage_meta, "prompt_token_count", None)
                    out_tok = getattr(usage_meta, "candidates_token_count", None)
                    if in_tok is not None or out_tok is not None:
                        last_usage = UsageInfo(input_tokens=in_tok, output_tokens=out_tok)

                candidates = getattr(chunk, "candidates", None) or []
                handled_parts = False
                for cand in candidates:
                    finish_reason = getattr(cand, "finish_reason", None)
                    if finish_reason is not None:
                        reason_str = str(finish_reason).split(".")[-1].upper()
                        if reason_str in _BLOCKED_FINISH_REASONS:
                            blocked_reason = reason_str
                    content_obj = getattr(cand, "content", None)
                    parts = getattr(content_obj, "parts", None)
                    if parts:
                        handled_parts = True
                        for part in parts:
                            fc = getattr(part, "function_call", None)
                            if fc is not None:
                                fc_name = str(getattr(fc, "name", "") or "")
                                fc_args = dict(getattr(fc, "args", None) or {})
                                fc_id = getattr(fc, "id", None)
                                collected_tool_calls.append(
                                    ToolCallRequest(
                                        id=fc_id,
                                        name=fc_name,
                                        args=fc_args,
                                        raw_part=part,
                                    )
                                )
                                continue
                            part_text = getattr(part, "text", None)
                            is_thought = bool(getattr(part, "thought", False))
                            if isinstance(part_text, str) and part_text and not is_thought:
                                emitted_text = True
                                yield StreamChunk(delta=part_text)

                if not handled_parts:
                    text = getattr(chunk, "text", None)
                    if text:
                        emitted_text = True
                        yield StreamChunk(delta=text)
        except Exception as exc:
            if is_auth_error(exc):
                raise LLMAuthError(
                    "The AI service rejected the API key. Check backend/.env."
                ) from None
            if is_rate_limit_error(exc):
                raise LLMRateLimitError(
                    sanitize_error_text("Gemini rate limit during stream", (self._api_key,))
                ) from None
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError, OSError, ConnectionError)):
                raise LLMTimeoutOrNetworkError(
                    sanitize_error_text(
                        f"Gemini stream timed out or dropped: {exc}",
                        (self._api_key,),
                    )
                ) from None
            raise LLMTimeoutOrNetworkError(
                sanitize_error_text(f"Gemini stream error: {exc}", (self._api_key,))
            ) from None
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

        if blocked_reason is not None:
            raise LLMSafetyBlockedError(reason=blocked_reason)

        if collected_tool_calls:
            yield StreamChunk(
                delta="",
                usage=last_usage,
                done=True,
                tool_calls=tuple(collected_tool_calls),
            )
            return

        if not emitted_text:
            raise LLMSafetyBlockedError(reason="empty_response")

        yield StreamChunk(delta="", usage=last_usage, done=True)


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a vector; required when output_dimensionality truncates embeddings."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return list(vec)
    return [x / norm for x in vec]


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embedding provider using google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: int | None = 768,
        batch_size: int = 20,
        batch_delay_seconds: float = 0.5,
        max_retries: int = 5,
        base_backoff: float = 2.0,
        doc_max_retries: int | None = None,
    ) -> None:
        register_secret(api_key)
        self._api_key = api_key
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._output_dim = output_dimensionality
        self._batch_size = max(1, batch_size)
        self._batch_delay = max(0.0, batch_delay_seconds)
        self._max_retries = max_retries
        self._doc_max_retries = max_retries if doc_max_retries is None else max(0, doc_max_retries)
        self._base_backoff = base_backoff

    @property
    def model_name(self) -> str:
        return self._model

    def _embed_batch(
        self,
        contents: list[str],
        task_type: str,
        *,
        max_retries: int | None = None,
    ) -> list[list[float]]:
        cfg_kwargs: dict[str, object] = {"task_type": task_type}
        if self._output_dim is not None:
            cfg_kwargs["output_dimensionality"] = self._output_dim
        config = types.EmbedContentConfig(**cfg_kwargs)
        retries_allowed = self._max_retries if max_retries is None else max_retries

        attempt = 0
        while True:
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                break
            except Exception as exc:
                if is_auth_error(exc):
                    raise LLMAuthError(
                        "The AI service rejected the API key. Check backend/.env."
                    ) from None
                if is_rate_limit_error(exc) or isinstance(exc, (OSError, ConnectionError, TimeoutError)):
                    if attempt < retries_allowed:
                        delay = self._base_backoff * (2**attempt)
                        attempt += 1
                        logger.warning(
                            "Gemini embed transient error (%s) on attempt %d/%d, retrying in %.1fs",
                            type(exc).__name__,
                            attempt,
                            retries_allowed,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    if is_rate_limit_error(exc):
                        raise LLMRateLimitError(
                            sanitize_error_text("Gemini embedding rate limit / quota exceeded", (self._api_key,))
                        ) from None
                    raise LLMTimeoutOrNetworkError(
                        sanitize_error_text(f"Gemini embedding request failed: {exc}", (self._api_key,))
                    ) from None
                raise LLMTimeoutOrNetworkError(
                    sanitize_error_text(f"Gemini embedding request failed: {exc}", (self._api_key,))
                ) from None

        raw_embeddings = getattr(response, "embeddings", None) or []
        if len(raw_embeddings) != len(contents):
            raise LLMTimeoutOrNetworkError(
                f"Expected {len(contents)} embeddings from Gemini, got {len(raw_embeddings)}"
            )
        vectors: list[list[float]] = []
        for emb in raw_embeddings:
            vals = list(getattr(emb, "values", None) or [])
            if not vals:
                raise LLMTimeoutOrNetworkError("Gemini returned an empty embedding vector")
            if self._output_dim is not None:
                vals = _l2_normalize(vals)
            vectors.append(vals)
        return vectors

    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(
                vectors=[],
                vector_size=0,
                normalized=self._output_dim is not None,
                api_calls=0,
            )

        all_vectors: list[list[float]] = []
        api_calls = 0
        for start in range(0, len(texts), self._batch_size):
            if api_calls > 0 and self._batch_delay > 0:
                time.sleep(self._batch_delay)
            batch = texts[start : start + self._batch_size]
            batch_vecs = self._embed_batch(
                batch,
                task_type="RETRIEVAL_DOCUMENT",
                max_retries=self._doc_max_retries,
            )
            all_vectors.extend(batch_vecs)
            api_calls += 1

        vector_size = len(all_vectors[0])
        return EmbeddingBatchResult(
            vectors=all_vectors,
            vector_size=vector_size,
            normalized=self._output_dim is not None,
            api_calls=api_calls,
        )

    def embed_query(self, text: str) -> list[float]:
        vecs = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vecs[0]

    def embed_queries(self, texts: list[str]) -> EmbeddingBatchResult:
        """Batch-embed search queries using RETRIEVAL_QUERY task type."""
        if not texts:
            return EmbeddingBatchResult(
                vectors=[],
                vector_size=0,
                normalized=self._output_dim is not None,
                api_calls=0,
            )

        all_vectors: list[list[float]] = []
        api_calls = 0
        for start in range(0, len(texts), self._batch_size):
            if api_calls > 0 and self._batch_delay > 0:
                time.sleep(self._batch_delay)
            batch = texts[start : start + self._batch_size]
            batch_vecs = self._embed_batch(batch, task_type="RETRIEVAL_QUERY")
            all_vectors.extend(batch_vecs)
            api_calls += 1

        vector_size = len(all_vectors[0])
        return EmbeddingBatchResult(
            vectors=all_vectors,
            vector_size=vector_size,
            normalized=self._output_dim is not None,
            api_calls=api_calls,
        )
