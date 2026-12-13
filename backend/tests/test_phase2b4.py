"""Phase 2B.4 tests: global sliding-window limiters, FIFO queueing, queued SSE, embed fallback."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import UsageLog
from app.rag.pipeline import RagPipeline
from app.rag.vector_store import SearchHit
from app.traffic import AsyncSlidingWindowLimiter, LimiterWaitExceeded
from tests.conftest import MockLLMProvider, make_test_settings, run_migrations
from tests.test_phase2b import _StubEmbedder, _StubVectorStore


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        events.append((ev_name, json.loads(data_line)))
    return events


@pytest.mark.anyio
async def test_limiter_blocks_11th_request_queues_and_projects_retry_after():
    now = 0.0
    limiter = AsyncSlidingWindowLimiter(
        rpm=10,
        max_wait_seconds=20.0,
        window_seconds=60.0,
        clock=lambda: now,
    )

    for i in range(10):
        t = await limiter.acquire_or_queue()
        assert t.allowed is True, f"request {i + 1} should pass"
        assert t.queued is False

    # At t=15s, oldest slot frees at t=60s -> wait is 45s > 20s -> fail fast with Retry-After=45
    now = 15.0
    rejected = await limiter.acquire_or_queue()
    assert rejected.allowed is False
    assert rejected.queued is False
    assert rejected.retry_after == 45

    # At t=45s, oldest slot frees at t=60s -> wait is 15s <= 20s -> queued!
    now = 45.0
    queued_ticket = await limiter.acquire_or_queue()
    assert queued_ticket.allowed is True
    assert queued_ticket.queued is True
    assert queued_ticket.estimated_wait == pytest.approx(15.0)
    await limiter.cancel(queued_ticket)


@pytest.mark.anyio
async def test_limiter_is_strictly_fifo():
    limiter = AsyncSlidingWindowLimiter(rpm=1, max_wait_seconds=5.0, window_seconds=0.06)

    first = await limiter.acquire_or_queue()
    assert first.allowed and not first.queued

    order: list[str] = []

    async def worker(name: str) -> None:
        ticket = await limiter.acquire_or_queue()
        assert ticket.allowed and ticket.queued
        await limiter.wait_for_ticket(ticket)
        order.append(name)

    tasks = []
    for label in ("req-1", "req-2", "req-3", "req-4"):
        tasks.append(asyncio.create_task(worker(label)))
        await asyncio.sleep(0.005)

    await asyncio.gather(*tasks)
    assert order == ["req-1", "req-2", "req-3", "req-4"]


@pytest.mark.anyio
async def test_limiter_wait_exceeded_raises_with_accurate_retry_after():
    now = 0.0
    limiter = AsyncSlidingWindowLimiter(
        rpm=2,
        max_wait_seconds=10.0,
        window_seconds=60.0,
        clock=lambda: now,
    )
    await limiter.acquire_or_queue()
    now = 25.0
    await limiter.acquire_or_queue()  # slots at t=0 and t=25

    now = 55.0
    t3 = await limiter.acquire_or_queue()  # wait for t=60 -> 5s <= 10s
    assert t3.allowed and t3.queued

    # Next arrival at t=56 must wait behind t3 for t=25+60=85 -> 29s > 10s
    now = 56.0
    t4 = await limiter.acquire_or_queue()
    assert not t4.allowed
    assert t4.retry_after == 29

    # Test timeout when slot did NOT expire (enqueue within max_wait, then enforce short max_wait)
    limiter2 = AsyncSlidingWindowLimiter(rpm=1, max_wait_seconds=20.0, window_seconds=10.0)
    await limiter2.acquire_or_queue()
    q = await limiter2.acquire_or_queue()
    assert q.allowed and q.queued
    limiter2.max_wait_seconds = 0.02
    with pytest.raises(LimiterWaitExceeded) as exc_info:
        await limiter2.wait_for_ticket(q)
    assert exc_info.value.retry_after >= 9


def test_chat_max_wait_exceeded_returns_429_with_retry_after(tmp_path):
    db_path = tmp_path / "global_429.db"
    cfg = make_test_settings(
        db_path,
        RATE_LIMIT_PER_MIN=100,
        GEMINI_RPM=10,
        GEMINI_QUEUE_MAX_WAIT_SECONDS=5.0,
    )
    run_migrations(cfg.DATABASE_URL)
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider)
    client = TestClient(app)

    t1 = client.post("/api/session").json()["token"]
    t2 = client.post("/api/session").json()["token"]

    # Send 10 requests across two sessions -> all 10 succeed
    for idx in range(10):
        tok = t1 if idx % 2 == 0 else t2
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {tok}"},
            json={"client_message_id": f"g-{idx}", "message": f"hello {idx}"},
        )
        assert res.status_code == 200

    assert len(provider.calls) == 10

    # 11th request arrives within window; wait ~60s > 5s -> fail fast with 429 + Retry-After
    res11 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {t1}"},
        json={"client_message_id": "g-11", "message": "hello 11"},
    )
    assert res11.status_code == 429
    assert "Retry-After" in res11.headers
    retry_after = int(res11.headers["Retry-After"])
    assert 50 <= retry_after <= 60
    assert res11.json()["retry_after"] == retry_after
    assert len(provider.calls) == 10  # provider was NOT called


@pytest.mark.anyio
async def test_queued_sse_event_emitted_and_wait_logged_separately_from_ttft(tmp_path):
    db_path = tmp_path / "queued_sse.db"
    cfg = make_test_settings(
        db_path,
        RATE_LIMIT_PER_MIN=100,
        GEMINI_RPM=1,
        GEMINI_QUEUE_MAX_WAIT_SECONDS=2.0,
    )
    run_migrations(cfg.DATABASE_URL)
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider)
    # Use a 0.6s sliding window so the 2nd request queues and completes quickly
    app.state.traffic.gen_limiter = AsyncSlidingWindowLimiter(
        rpm=1,
        max_wait_seconds=2.0,
        window_seconds=0.6,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        tok = (await client.post("/api/session")).json()["token"]
        headers = {"Authorization": f"Bearer {tok}"}

        r1 = await client.post(
            "/api/chat",
            headers=headers,
            json={"client_message_id": "q-1", "message": "first question"},
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        assert [name for name, _ in ev1] == ["meta", "delta", "delta", "delta", "done"]

        captured_logs: list[str] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured_logs.append(record.getMessage())

        chat_logger = logging.getLogger("app.routers.chat")
        handler = _ListHandler()
        chat_logger.addHandler(handler)
        try:
            r2 = await client.post(
                "/api/chat",
                headers=headers,
                json={"client_message_id": "q-2", "message": "second secret question text"},
            )
        finally:
            chat_logger.removeHandler(handler)
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        names2 = [name for name, _ in ev2]
        assert names2[0] == "meta"
        assert names2[1] == "queued"
        queued_payload = ev2[1][1]
        assert queued_payload["estimated_wait_seconds"] > 0
        assert "delta" in names2
        assert names2[-1] == "done"

    # Verify DB telemetry separates queue_wait_ms from ttft_ms
    with app.state.session_factory() as db:
        rows = db.query(UsageLog).order_by(UsageLog.id.asc()).all()
        assert len(rows) == 2
        assert rows[0].queue_wait_ms == 0
        assert rows[1].queue_wait_ms is not None and rows[1].queue_wait_ms >= 80
        assert rows[1].ttft_ms is not None and rows[1].ttft_ms < rows[1].queue_wait_ms

    # Verify logs include queue_wait_ms and ttft_ms without leaking message text
    completed_logs = [m for m in captured_logs if "Chat completed:" in m]
    assert completed_logs
    assert "queue_wait_ms=" in completed_logs[-1]
    assert "ttft_ms=" in completed_logs[-1]
    assert all("second secret question text" not in m for m in captured_logs)


@pytest.mark.anyio
async def test_embedding_limiter_falls_back_to_no_context(tmp_path):
    db_path = tmp_path / "embed_fallback.db"
    cfg = make_test_settings(
        db_path,
        RATE_LIMIT_PER_MIN=100,
        GEMINI_RPM=100,
        GEMINI_EMBED_RPM=1,
        GEMINI_QUEUE_MAX_WAIT_SECONDS=0.05,
    )
    run_migrations(cfg.DATABASE_URL)
    hit = SearchHit(
        score=0.90,
        doc_id="shipping_policy",
        title="DMax Shipping Policy",
        section="Fees",
        chunk_index=0,
        text="Free shipping over $75.",
    )
    pipeline = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit]),
        context_system_prompt="CTX_SYS",
        no_context_system_prompt="NO_CTX_SYS",
        floor_score=0.68,
    )
    provider = MockLLMProvider()
    provider.chunks_to_emit = ["Free shipping over $75 [S1]."]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=pipeline)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        tok = (await client.post("/api/session")).json()["token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # 1st request uses the 1 embedding slot -> context mode
        r1 = await client.post(
            "/api/chat",
            headers=headers,
            json={"client_message_id": "emb-1", "message": "free shipping?"},
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        assert any(name == "sources" for name, _ in ev1)

        # 2nd request exceeds embed max wait -> falls back to no-context mode cleanly
        r2 = await client.post(
            "/api/chat",
            headers=headers,
            json={"client_message_id": "emb-2", "message": "return policy?"},
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        assert not any(name == "sources" for name, _ in ev2)
        assert any(name == "done" and d["status"] == "complete" for name, d in ev2)

    with app.state.session_factory() as db:
        rows = db.query(UsageLog).order_by(UsageLog.id.asc()).all()
        assert rows[0].mode == "context"
        assert rows[0].embed_calls == 1
        assert rows[1].mode == "no_context"
        assert rows[1].embed_calls == 0
