"""Gemini LLMProvider implementation. No other module may import google-genai."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from google import genai
from google.genai import errors, types

from app.llm.base import (
    ChatMessage,
    LLMProvider,
    LLMRateLimitError,
    LLMSafetyBlockedError,
    LLMTimeoutOrNetworkError,
    StreamChunk,
    UsageInfo,
)

logger = logging.getLogger(__name__)

_BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
}


def _is_rate_limit_error(exc: Exception) -> bool:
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
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._timeout_seconds = timeout_seconds

    async def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[StreamChunk]:
        contents: list[types.Content] = []
        for msg in messages:
            role = "user" if msg.role == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )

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
                if _is_rate_limit_error(exc):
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
                    raise LLMRateLimitError("Gemini rate limit / quota exceeded") from exc
                if isinstance(exc, (asyncio.TimeoutError, TimeoutError, OSError, ConnectionError)):
                    raise LLMTimeoutOrNetworkError("Gemini request timed out or network failed") from exc
                if isinstance(exc, errors.APIError):
                    raise LLMTimeoutOrNetworkError(f"Gemini API error: {getattr(exc, 'code', 'unknown')}") from exc
                raise LLMTimeoutOrNetworkError("Unexpected Gemini client failure") from exc

        emitted_text = False
        last_usage: UsageInfo | None = None
        blocked_reason: str | None = None

        try:
            async for chunk in stream:
                usage_meta = getattr(chunk, "usage_metadata", None)
                if usage_meta is not None:
                    in_tok = getattr(usage_meta, "prompt_token_count", None)
                    out_tok = getattr(usage_meta, "candidates_token_count", None)
                    if in_tok is not None or out_tok is not None:
                        last_usage = UsageInfo(input_tokens=in_tok, output_tokens=out_tok)

                candidates = getattr(chunk, "candidates", None) or []
                for cand in candidates:
                    finish_reason = getattr(cand, "finish_reason", None)
                    if finish_reason is not None:
                        reason_str = str(finish_reason).split(".")[-1].upper()
                        if reason_str in _BLOCKED_FINISH_REASONS:
                            blocked_reason = reason_str

                text = getattr(chunk, "text", None)
                if text:
                    emitted_text = True
                    yield StreamChunk(delta=text)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                raise LLMRateLimitError("Gemini rate limit during stream") from exc
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError, OSError, ConnectionError)):
                raise LLMTimeoutOrNetworkError("Gemini stream timed out or dropped") from exc
            raise LLMTimeoutOrNetworkError("Gemini stream error") from exc

        if blocked_reason is not None:
            raise LLMSafetyBlockedError(reason=blocked_reason)

        if not emitted_text:
            raise LLMSafetyBlockedError(reason="empty_response")

        yield StreamChunk(delta="", usage=last_usage, done=True)
