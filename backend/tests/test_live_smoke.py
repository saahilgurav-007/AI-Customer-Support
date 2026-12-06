"""Live Gemini smoke test (skipped unless RUN_LIVE=1 and GEMINI_API_KEY is set)."""

from __future__ import annotations

import os
import time

import pytest

from app.llm.base import ChatMessage
from app.llm.gemini import GeminiProvider

RUN_LIVE = os.environ.get("RUN_LIVE") == "1" and bool(os.environ.get("GEMINI_API_KEY", "").strip())


@pytest.mark.skipif(not RUN_LIVE, reason="Requires RUN_LIVE=1 and GEMINI_API_KEY")
@pytest.mark.anyio
async def test_live_gemini_smoke():
    model = os.environ.get("GEMINI_MODEL", "").strip()
    assert model, "GEMINI_MODEL must be set for live smoke test"

    provider = GeminiProvider(
        api_key=os.environ["GEMINI_API_KEY"],
        model=model,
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
