"""Tests for Phase 5.4 chat request latency baseline instrumentation (mocked providers, no live API calls)."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.latency import ALLOWED_LATENCY_FIELDS, ALLOWED_STAGES
from app.llm.base import EmbeddingBatchResult, EmbeddingProvider, StreamChunk, ToolCallRequest, UsageInfo
from app.main import create_app
from app.models import Product
from app.rag.pipeline import RagPipeline
from app.rag.vector_store import SearchHit, VectorStore, VectorStoreLockError
from tests.conftest import MockLLMProvider, make_test_settings


class _StubEmbedder(EmbeddingProvider):
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    @property
    def model_name(self) -> str:
        return "stub-embed"

    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        return EmbeddingBatchResult(vectors=[[0.1, 0.2] for _ in texts], vector_size=2, normalized=True, api_calls=1)

    def embed_query(self, text: str) -> list[float]:
        if self._fail:
            raise RuntimeError("embedding boom with secret AIzaFakeSecretKey123456789012345")
        return [0.25, 0.75]


class _StubVectorStore(VectorStore):
    def __init__(self, *, fail_exc: Exception | None = None) -> None:
        self._fail_exc = fail_exc

    def ensure_collection(self, vector_size: int) -> None:
        return None

    def upsert_chunks(self, chunks, vectors) -> None:
        return None

    def delete_by_doc_id(self, doc_id: str) -> None:
        return None

    def count(self) -> int:
        return 1

    def close(self) -> None:
        return None

    def search(self, query_vector: list[float], top_k: int = 6, min_score: float | None = None) -> list[SearchHit]:
        if self._fail_exc is not None:
            raise self._fail_exc
        return [
            SearchHit(
                score=0.92,
                doc_id="shipping_policy",
                title="Shipping Policy",
                section="Free Shipping",
                chunk_index=0,
                text="Free standard shipping on orders over Rs 999.",
            )
        ]


def _make_rag(
    *,
    embed_fail: bool = False,
    store_fail_exc: Exception | None = None,
) -> RagPipeline:
    return RagPipeline(
        embedder=_StubEmbedder(fail=embed_fail),
        vector_store=_StubVectorStore(fail_exc=store_fail_exc),
        context_system_prompt="Context prompt [S1]",
        no_context_system_prompt="No context prompt",
        unified_system_prompt="Unified prompt",
        prompt_mode="unified",
        top_k=3,
        floor_score=0.65,
        noise_floor_score=0.5,
    )


def _get_token(client: TestClient) -> str:
    res = client.post("/api/session")
    assert res.status_code == 200
    return res.json()["token"]


def _parse_latency_logs(caplog) -> list[dict]:
    records: list[dict] = []
    for rec in caplog.records:
        if rec.name == "app.latency":
            records.append(json.loads(rec.getMessage()))
    return records


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                data_line = line[6:].strip()
        events.append((ev_name, json.loads(data_line)))
    return events


def test_successful_rag_model_and_total_timings(tmp_path: Path, caplog):
    """Covers embedding, retrieval, model_call, total_request, correlation_id, and unchanged chat response."""
    cfg = make_test_settings(tmp_path / "t1.db")
    provider = MockLLMProvider()
    provider.chunks_to_emit = ["Free shipping applies over Rs 999 [S1]."]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}", "X-Request-ID": "header-secret-should-not-appear"},
            json={"client_message_id": str(uuid.uuid4()), "message": "What is the shipping policy?"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    # Response behaviour preserved
    event_names = [e[0] for e in events]
    assert "meta" in event_names
    assert "delta" in event_names
    assert "sources" in event_names
    assert events[-1][0] == "done"
    assert events[-1][1]["status"] == "complete"
    assert events[-1][1]["cited"] == [1]

    logs = _parse_latency_logs(caplog)
    stages = [r["stage"] for r in logs]
    assert stages == ["embedding", "retrieval", "model_call", "total_request"]

    corr_ids = {r["correlation_id"] for r in logs}
    assert len(corr_ids) == 1
    corr_id = next(iter(corr_ids))
    assert corr_id != "header-secret-should-not-appear"
    uuid.UUID(corr_id)  # valid random UUID

    total_vals = {r["total_duration_ms"] for r in logs}
    assert len(total_vals) == 1
    total_ms = next(iter(total_vals))
    assert isinstance(total_ms, (int, float)) and total_ms >= 0.0

    for r in logs:
        assert set(r.keys()) <= ALLOWED_LATENCY_FIELDS
        assert r["stage"] in ALLOWED_STAGES
        assert r["status"] == "success"
        assert r["error_category"] is None
        assert isinstance(r["duration_ms"], (int, float)) and r["duration_ms"] >= 0.0
        assert isinstance(r["timestamp"], str) and len(r["timestamp"]) > 0


def test_multiple_model_calls_and_multiple_tool_executions(tmp_path: Path, caplog):
    """Covers multiple model invocations and multiple tool executions within one chat request."""
    cfg = make_test_settings(tmp_path / "t2.db")
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(
                delta="",
                tool_calls=(
                    ToolCallRequest(id="tc1", name="check_stock", args={"query": "AeroBook"}),
                    ToolCallRequest(id="tc2", name="check_stock", args={"query": "Pulse"}),
                ),
            ),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=15, output_tokens=8), done=True),
        ],
        [
            StreamChunk(delta="Both products are in stock."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=25, output_tokens=12), done=True),
        ],
    ]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)
    with app.state.session_factory() as db:
        db.add(Product(sku="DMX-LAP-01", name="AeroBook 14", category="laptop", price_cents=7999900, stock_status="in_stock"))
        db.add(Product(sku="DMX-PHN-01", name="Pulse Phone", category="phone", price_cents=3999900, stock_status="in_stock"))
        db.commit()

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Check stock for AeroBook and Pulse"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)
    assert events[-1][0] == "done"
    assert events[-1][1]["status"] == "complete"

    logs = _parse_latency_logs(caplog)
    stages = [r["stage"] for r in logs]
    assert stages == [
        "embedding",
        "retrieval",
        "model_call",
        "tool_execution",
        "tool_execution",
        "model_call",
        "total_request",
    ]
    model_logs = [r for r in logs if r["stage"] == "model_call"]
    assert [m["invocation_index"] for m in model_logs] == [0, 1]
    tool_logs = [r for r in logs if r["stage"] == "tool_execution"]
    assert [t["invocation_index"] for t in tool_logs] == [0, 1]
    assert all(r["status"] == "success" for r in logs)
    assert len({r["correlation_id"] for r in logs}) == 1


def test_failed_embedding_records_failure_and_total(tmp_path: Path, caplog):
    """Covers failed embedding stage + fallback continuation + total request timing."""
    cfg = make_test_settings(tmp_path / "t3.db")
    provider = MockLLMProvider()
    rag = _make_rag(embed_fail=True)
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Hello"},
        )
        assert res.status_code == 200

    logs = _parse_latency_logs(caplog)
    embed_logs = [r for r in logs if r["stage"] == "embedding"]
    assert len(embed_logs) == 1
    assert embed_logs[0]["status"] == "failure"
    assert embed_logs[0]["error_category"] == "embedding_error"
    assert embed_logs[0]["duration_ms"] >= 0.0
    assert not any(r["stage"] == "retrieval" for r in logs)
    assert any(r["stage"] == "total_request" for r in logs)


def test_failed_retrieval_records_failure_and_total(tmp_path: Path, caplog):
    """Covers successful embedding followed by failed retrieval stage."""
    cfg = make_test_settings(tmp_path / "t4.db")
    provider = MockLLMProvider()
    rag = _make_rag(store_fail_exc=VectorStoreLockError("locked with db_pass=supersecret"))
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Hello"},
        )
        assert res.status_code == 200

    logs = _parse_latency_logs(caplog)
    embed_logs = [r for r in logs if r["stage"] == "embedding"]
    ret_logs = [r for r in logs if r["stage"] == "retrieval"]
    assert len(embed_logs) == 1 and embed_logs[0]["status"] == "success"
    assert len(ret_logs) == 1
    assert ret_logs[0]["status"] == "failure"
    assert ret_logs[0]["error_category"] == "vector_store_locked"
    joined_latency = "\n".join(rec.getMessage() for rec in caplog.records if rec.name == "app.latency")
    assert "supersecret" not in joined_latency


def test_failed_model_call_emits_timing_logs(tmp_path: Path, caplog):
    """Covers failed model call and timing logs emitted on request failure."""
    cfg = make_test_settings(tmp_path / "t5.db")
    provider = MockLLMProvider()
    provider.next_behavior = "raise_timeout"
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Help me"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)
    assert events[-1][0] == "done"
    assert events[-1][1]["status"] == "error"

    logs = _parse_latency_logs(caplog)
    model_logs = [r for r in logs if r["stage"] == "model_call"]
    total_logs = [r for r in logs if r["stage"] == "total_request"]
    assert len(model_logs) == 1
    assert model_logs[0]["status"] == "failure"
    assert model_logs[0]["error_category"] == "timeout_or_network"
    assert len(total_logs) == 1
    assert total_logs[0]["status"] == "failure"
    assert total_logs[0]["error_category"] == "timeout_or_network"
    assert total_logs[0]["total_duration_ms"] >= 0.0


def test_failed_tool_execution_records_failure(tmp_path: Path, caplog):
    """Covers failed tool execution (invalid args / tool error) in latency logs."""
    cfg = make_test_settings(tmp_path / "t6.db")
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(
                delta="",
                tool_calls=(
                    ToolCallRequest(id="tc1", name="get_order_status", args={"order_id": "BAD", "pin": "1234"}),
                ),
            ),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=5), done=True),
        ],
        [
            StreamChunk(delta="Please provide a valid order ID."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=15, output_tokens=8), done=True),
        ],
    ]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Check order BAD with pin 1234"},
        )
        assert res.status_code == 200

    logs = _parse_latency_logs(caplog)
    tool_logs = [r for r in logs if r["stage"] == "tool_execution"]
    assert len(tool_logs) == 1
    assert tool_logs[0]["status"] == "failure"
    assert tool_logs[0]["error_category"] == "tool_error"
    assert tool_logs[0]["duration_ms"] >= 0.0


def test_sensitive_data_never_enters_latency_logs(tmp_path: Path, caplog):
    """Proves user text, assistant text, prompts, vectors, PINs, API keys, tokens, headers, and PII are excluded."""
    cfg = make_test_settings(tmp_path / "t7.db")
    provider = MockLLMProvider()
    secret_assistant_reply = "ASSISTANT_SECRET_REPLY_98765"
    provider.scripted_rounds = [
        [
            StreamChunk(
                delta="",
                tool_calls=(
                    ToolCallRequest(
                        id="tc1",
                        name="get_order_status",
                        args={"order_id": "DMX-99999", "pin": "998877", "email": "alice@example.com"},
                    ),
                ),
            ),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=5), done=True),
        ],
        [
            StreamChunk(delta=secret_assistant_reply),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=15, output_tokens=8), done=True),
        ],
    ]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    sensitive_user_msg = (
        "USER_SECRET_TEXT_12345 my pin is 998877 otp 654321 "
        "email alice@example.com phone 9876543210 password=MyDbPassword!"
    )

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={
                "Authorization": f"Bearer {token}",
                "X-Request-ID": "HDR_SENSITIVE_CORR_VALUE",
            },
            json={"client_message_id": str(uuid.uuid4()), "message": sensitive_user_msg},
        )
        assert res.status_code == 200

    latency_records = [rec for rec in caplog.records if rec.name == "app.latency"]
    assert len(latency_records) >= 4
    joined_latency = "\n".join(rec.getMessage() for rec in latency_records)

    forbidden_substrings = [
        "USER_SECRET_TEXT_12345",
        secret_assistant_reply,
        "Unified prompt",
        "0.25",
        "0.75",
        "998877",
        "654321",
        cfg.GEMINI_API_KEY,
        cfg.SESSION_SECRET,
        token,
        "HDR_SENSITIVE_CORR_VALUE",
        "alice@example.com",
        "9876543210",
        "MyDbPassword!",
        "DMX-99999",
    ]
    for secret in forbidden_substrings:
        assert secret not in joined_latency

    for rec in latency_records:
        parsed = json.loads(rec.getMessage())
        assert set(parsed.keys()) <= ALLOWED_LATENCY_FIELDS


def test_safety_blocked_retains_error_category_with_success_status(tmp_path: Path, caplog):
    """Safety-blocked reply must record total_request status='success' and error_category='safety_blocked'."""
    cfg = make_test_settings(tmp_path / "t_safety.db")
    provider = MockLLMProvider()
    provider.next_behavior = "raise_safety"
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Tell me something"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    # User-facing response behaviour unchanged
    delta_texts = [data["text"] for name, data in events if name == "delta"]
    assert len(delta_texts) == 1
    assert "couldn't generate a response" in delta_texts[0]
    assert events[-1][0] == "done"
    assert events[-1][1]["status"] == "complete"

    logs = _parse_latency_logs(caplog)
    model_logs = [r for r in logs if r["stage"] == "model_call"]
    total_logs = [r for r in logs if r["stage"] == "total_request"]
    assert len(model_logs) == 1
    assert model_logs[0]["status"] == "failure"
    assert model_logs[0]["error_category"] == "safety_blocked"
    assert len(total_logs) == 1
    assert total_logs[0]["status"] == "success"
    assert total_logs[0]["error_category"] == "safety_blocked"
    assert total_logs[0]["total_duration_ms"] >= 0.0


def test_replay_stream_emits_total_request_timing(tmp_path: Path, caplog):
    """Idempotent duplicate client_message_id uses replay_stream and records total_request timing."""
    cfg = make_test_settings(tmp_path / "t_replay.db")
    provider = MockLLMProvider()
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)
    msg_id = str(uuid.uuid4())

    with TestClient(app) as client:
        token = _get_token(client)
        first = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": msg_id, "message": "Hello replay"},
        )
        assert first.status_code == 200

        with caplog.at_level(logging.INFO, logger="app.latency"):
            caplog.clear()
            second = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token}"},
                json={"client_message_id": msg_id, "message": "Hello replay"},
            )
            assert second.status_code == 200
            events = _parse_sse(second.text)

    assert events[0][0] == "meta" and events[0][1]["cached"] is True
    assert events[-1][0] == "done" and events[-1][1]["cached"] is True

    logs = _parse_latency_logs(caplog)
    assert [r["stage"] for r in logs] == ["total_request"]
    assert logs[0]["status"] == "success"
    assert logs[0]["error_category"] is None
    assert logs[0]["total_duration_ms"] >= 0.0
    uuid.UUID(logs[0]["correlation_id"])
    assert "Hello replay" not in caplog.text


def test_handoff_stream_emits_rag_and_total_request_timings(tmp_path: Path, caplog):
    """Deterministic safety handoff uses handoff_stream and records embedding, retrieval, and total_request."""
    cfg = make_test_settings(tmp_path / "t_handoff.db")
    provider = MockLLMProvider()
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "client_message_id": str(uuid.uuid4()),
                "message": "My charger is smoking and burning plastic!",
            },
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    assert any(name == "handoff" for name, _ in events)
    assert events[-1][0] == "done" and events[-1][1]["status"] == "complete"

    logs = _parse_latency_logs(caplog)
    assert [r["stage"] for r in logs] == ["embedding", "retrieval", "total_request"]
    assert len({r["correlation_id"] for r in logs}) == 1
    assert all(r["status"] == "success" for r in logs)
    assert all(r["total_duration_ms"] >= 0.0 for r in logs)
    assert "burning plastic" not in "\n".join(r.getMessage() for r in caplog.records if r.name == "app.latency")


def test_rate_limit_early_exit_emits_total_request_failure(tmp_path: Path, caplog):
    """Rate-limit early exit (429) finalizes timing instrumentation with error_category='rate_limit'."""
    cfg = make_test_settings(tmp_path / "t_ratelimit.db", RATE_LIMIT_PER_MIN=1)
    provider = MockLLMProvider()
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    with TestClient(app) as client:
        token = _get_token(client)
        ok_res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "First request"},
        )
        assert ok_res.status_code == 200

        with caplog.at_level(logging.INFO, logger="app.latency"):
            caplog.clear()
            limited_res = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token}"},
                json={"client_message_id": str(uuid.uuid4()), "message": "Second request SECRET_RL_MSG"},
            )
            assert limited_res.status_code == 429

    logs = _parse_latency_logs(caplog)
    assert [r["stage"] for r in logs] == ["total_request"]
    assert logs[0]["status"] == "failure"
    assert logs[0]["error_category"] == "rate_limit"
    assert logs[0]["total_duration_ms"] >= 0.0
    uuid.UUID(logs[0]["correlation_id"])
    assert "SECRET_RL_MSG" not in caplog.text


def test_client_disconnected_and_early_stream_closure(tmp_path: Path, caplog, monkeypatch):
    """Covers client_disconnected mid-stream, early stream closure via aclose(), and idempotent tracker reset."""
    import asyncio
    from fastapi import Request
    from app.latency import LatencyTracker, get_latency_tracker, reset_latency_tracker, set_latency_tracker

    # 1. Explicit idempotent reset & flush check
    tracker = LatencyTracker()
    tok = set_latency_tracker(tracker)
    assert get_latency_tracker() is tracker
    reset_latency_tracker(tok)
    reset_latency_tracker(tok)  # repeated reset must not raise
    assert get_latency_tracker() is None
    first_total = tracker.flush(status="success")
    second_total = tracker.flush(status="success")  # repeated flush is a no-op
    assert first_total >= 0.0 and second_total == 0.0

    # 2. Client disconnect during streaming
    cfg = make_test_settings(tmp_path / "t_disc.db")
    provider = MockLLMProvider()
    provider.chunks_to_emit = ["Part 1 ", "Part 2 ", "Part 3"]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    call_count = 0

    async def _fake_is_disconnected(self) -> bool:
        nonlocal call_count
        call_count += 1
        return call_count >= 2

    monkeypatch.setattr(Request, "is_disconnected", _fake_is_disconnected)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Stream disconnect test"},
        )
        assert res.status_code == 200

    logs = _parse_latency_logs(caplog)
    model_logs = [r for r in logs if r["stage"] == "model_call"]
    total_logs = [r for r in logs if r["stage"] == "total_request"]
    assert len(model_logs) == 1
    assert model_logs[0]["status"] == "failure"
    assert model_logs[0]["error_category"] == "client_disconnected"
    assert len(total_logs) == 1
    assert total_logs[0]["status"] == "failure"
    assert total_logs[0]["error_category"] == "client_disconnected"

    # 3. Explicit early stream closure via aclose() on StreamingResponse.body_iterator
    async def _close_stream_early() -> None:
        from starlette.requests import Request as StarletteRequest
        from app.routers.chat import ChatRequest, chat as chat_endpoint

        caplog.clear()
        monkeypatch.setattr(Request, "is_disconnected", lambda _self: asyncio.sleep(0, result=False))

        with TestClient(app) as client:
            tok2 = _get_token(client)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "headers": [(b"authorization", f"Bearer {tok2}".encode("ascii"))],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
            "app": app,
        }
        req = StarletteRequest(scope)
        body = ChatRequest(client_message_id=str(uuid.uuid4()), message="Close early")
        resp = await chat_endpoint(req, body)
        it = resp.body_iterator
        first_chunk = await it.__anext__()
        assert "meta" in first_chunk
        await it.aclose()
        assert get_latency_tracker() is None

    with caplog.at_level(logging.INFO, logger="app.latency"):
        asyncio.run(_close_stream_early())

    close_logs = _parse_latency_logs(caplog)
    assert any(r["stage"] == "total_request" for r in close_logs)


def test_tool_timeout_records_tool_timeout_failure(tmp_path: Path, caplog, monkeypatch):
    """Tool execution timeout records status='failure' and error_category='tool_timeout'."""
    import time as _time
    import app.store_tools as store_tools

    cfg = make_test_settings(tmp_path / "t_to.db")
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(
                delta="",
                tool_calls=(ToolCallRequest(id="tc1", name="check_stock", args={"query": "AeroBook"}),),
            ),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=5), done=True),
        ],
        [
            StreamChunk(delta="Timed out checking stock."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=12, output_tokens=6), done=True),
        ],
    ]
    rag = _make_rag()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=rag)

    def _slow_sync(**_kwargs):
        _time.sleep(0.15)
        return store_tools.ToolExecutionOutcome(response={"untrusted_data": {"ok": True}})

    monkeypatch.setattr(store_tools, "_execute_sync", _slow_sync)
    monkeypatch.setattr(store_tools, "TOOL_TIMEOUT_SECONDS", 0.02)

    # Also patch execute_tool_call default timeout via wrapper
    orig_exec = store_tools.execute_tool_call

    async def _fast_timeout_exec(**kwargs):
        kwargs["timeout_seconds"] = 0.02
        return await orig_exec(**kwargs)

    import app.routers.chat as chat_mod
    monkeypatch.setattr(chat_mod, "execute_tool_call", _fast_timeout_exec)

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="app.latency"):
        caplog.clear()
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Check AeroBook stock"},
        )
        assert res.status_code == 200

    logs = _parse_latency_logs(caplog)
    tool_logs = [r for r in logs if r["stage"] == "tool_execution"]
    assert len(tool_logs) == 1
    assert tool_logs[0]["status"] == "failure"
    assert tool_logs[0]["error_category"] == "tool_timeout"
    assert tool_logs[0]["duration_ms"] >= 0.0


def test_tool_error_shapes_audit(tmp_path: Path, caplog, monkeypatch):
    """Verifies every supported tool error shape is logged as failure with safe error_category and no leaks."""
    import asyncio
    import pytest
    import app.store_tools as store_tools
    from app.db import create_db_engine, create_session_factory, ensure_database_migrated
    from app.latency import LatencyTracker, reset_latency_tracker, set_latency_tracker
    from app.models import SessionRecord, Ticket

    db_url = f"sqlite:///{tmp_path / 't_shapes.db'}"
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    session_factory = create_session_factory(engine)
    sid = "sess-audit"
    secret = "test-secret-key-32-bytes-minimum!"

    # Shape A: Disallowed tool name
    # Shape B: Structured limit_reached dict (3 tickets/hour)
    # Shape C: Structured top-level {"error": ...}
    # Shape D: Structured {"untrusted_data": {"status": "error"}} and {"untrusted_data": {"ok": False}}
    # Shape E: Unhandled exception raised by _execute_sync
    with session_factory() as db:
        db.add(SessionRecord(id=sid, expires_at=datetime.now(timezone.utc) + timedelta(hours=1)))
        for i in range(3):
            db.add(
                Ticket(
                    ticket_id=f"DMX-T-90000{i}",
                    session_id=sid,
                    category="other",
                    summary_redacted="existing ticket",
                    priority="normal",
                    status="open",
                )
            )
        db.commit()

    async def _run_shapes():
        # A: Disallowed tool
        t1 = LatencyTracker()
        tok1 = set_latency_tracker(t1)
        try:
            out_a = await store_tools.execute_tool_call(
                session_factory=session_factory,
                session_id=sid,
                session_secret=secret,
                call=ToolCallRequest(id="a1", name="drop_database", args={"secret_arg": "LEAK_ARG_A"}),
            )
            assert "error" in out_a.response["untrusted_data"]
            t1.flush(status="success")
        finally:
            reset_latency_tracker(tok1)

        # B: limit_reached from create_support_ticket
        t2 = LatencyTracker()
        tok2 = set_latency_tracker(t2)
        try:
            out_b = await store_tools.execute_tool_call(
                session_factory=session_factory,
                session_id=sid,
                session_secret=secret,
                call=ToolCallRequest(
                    id="b1",
                    name="create_support_ticket",
                    args={"category": "other", "summary": "LEAK_SUMMARY_B need help"},
                ),
            )
            assert out_b.response["untrusted_data"]["status"] == "limit_reached"
            t2.flush(status="success")
        finally:
            reset_latency_tracker(tok2)

        # C & D: Alternate structured error dicts via mocked _execute_sync
        for shape_resp in (
            {"error": "LEAK_TOP_ERROR_C"},
            {"untrusted_data": {"status": "error", "detail": "LEAK_STATUS_D"}},
            {"untrusted_data": {"ok": False, "detail": "LEAK_OK_FALSE_D"}},
        ):
            monkeypatch.setattr(
                store_tools,
                "_execute_sync",
                lambda **_kw: store_tools.ToolExecutionOutcome(response=shape_resp),
            )
            tc = LatencyTracker()
            tokc = set_latency_tracker(tc)
            try:
                await store_tools.execute_tool_call(
                    session_factory=session_factory,
                    session_id=sid,
                    session_secret=secret,
                    call=ToolCallRequest(id="c1", name="check_stock", args={"query": "LEAK_QUERY"}),
                )
                tc.flush(status="success")
            finally:
                reset_latency_tracker(tokc)

        # E: Unhandled exception raised by _execute_sync
        def _boom(**_kw):
            raise RuntimeError("LEAK_EXC_E db_pass=secret123")

        monkeypatch.setattr(store_tools, "_execute_sync", _boom)
        te = LatencyTracker()
        toke = set_latency_tracker(te)
        try:
            with pytest.raises(RuntimeError):
                await store_tools.execute_tool_call(
                    session_factory=session_factory,
                    session_id=sid,
                    session_secret=secret,
                    call=ToolCallRequest(id="e1", name="check_stock", args={"query": "LEAK_QUERY_E"}),
                )
            te.flush(status="failure", error_category="tool_error")
        finally:
            reset_latency_tracker(toke)

    with caplog.at_level(logging.INFO, logger="app.latency"):
        asyncio.run(_run_shapes())

    tool_logs = [r for r in _parse_latency_logs(caplog) if r["stage"] == "tool_execution"]
    assert len(tool_logs) == 6
    for tl in tool_logs:
        assert tl["status"] == "failure"
        assert tl["error_category"] == "tool_error"
        assert tl["duration_ms"] >= 0.0

    joined = "\n".join(rec.getMessage() for rec in caplog.records if rec.name == "app.latency")
    for leak in ("LEAK_ARG_A", "LEAK_SUMMARY_B", "LEAK_TOP_ERROR_C", "LEAK_STATUS_D", "LEAK_OK_FALSE_D", "LEAK_EXC_E", "LEAK_QUERY"):
        assert leak not in joined
