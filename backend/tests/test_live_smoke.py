"""Live Gemini smoke test (skipped unless RUN_LIVE=1 and GEMINI_API_KEY is set via Settings)."""

from __future__ import annotations

import os
import time

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.llm.base import ChatMessage
from app.llm.gemini import GeminiProvider


def _load_live_settings() -> Settings:
    if os.environ.get("RUN_LIVE") != "1":
        reason = "RUN_LIVE is not '1'"
        print(reason)
        pytest.skip(reason)

    try:
        settings = Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        error_fields = {str(loc) for err in exc.errors() for loc in err.get("loc", ())}
        if "GEMINI_API_KEY" in error_fields:
            reason = "GEMINI_API_KEY is not set in backend/.env"
            print(reason)
            pytest.skip(reason)
        pytest.fail(f"Settings validation failed for required fields: {', '.join(sorted(error_fields))}")

    if not settings.GEMINI_API_KEY.strip():
        reason = "GEMINI_API_KEY is empty in backend/.env"
        print(reason)
        pytest.skip(reason)

    return settings


@pytest.mark.anyio
async def test_live_gemini_smoke():
    settings = _load_live_settings()

    provider = GeminiProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_MODEL,
    )
    t0 = time.monotonic()
    first_token_ms: float | None = None
    parts: list[str] = []
    async for chunk in provider.stream_chat(
        "You are DMax Assistant. Reply in one short sentence.",
        [ChatMessage(role="user", content="Say hello.")],
    ):
        if chunk.delta:
            if first_token_ms is None:
                first_token_ms = (time.monotonic() - t0) * 1000
            parts.append(chunk.delta)

    assert "".join(parts).strip()
    assert first_token_ms is not None
