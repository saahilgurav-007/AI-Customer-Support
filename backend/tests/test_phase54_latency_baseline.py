"""Tests for Phase 5.4 chat request latency baseline instrumentation (mocked providers, no live API calls)."""

from __future__ import annotations

import json
import logging
import uuid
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
